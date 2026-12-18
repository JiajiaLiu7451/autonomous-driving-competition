"""2.50 m 卡车过 3.17 m~4.17 m 错位窄口五次多项式提前对线穿门器 + 动态车时机窗门控。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

from ..config import LogisticsConfig, VehicleProfile
from ..perception.geometry import (
    clamp,
    cumulative_arc_lengths,
    dist,
    point_at_arc_length,
    project_onto_path,
    quintic_blend,
    resample_polyline,
    wrap_pi,
)
from ..perception.world_state import TrackedObstacle
from ..protocol.models import NormalizedPose, Point2D
from .road_graph import FORBIDDEN_LINES, GraphLaneNode


@dataclass
class GateWindow:
    """单个收窄门洞区间描述（在参考线弧长坐标系 s 上）。"""

    s_start: float
    s_end: float
    d_center: float      # 净空几何中心相对原参考线的横向偏移（>0 向左，<0 向右）
    gap_width_m: float   # 左右硬边界之间的实际净宽
    gate_label: str = "narrow_gate"


@dataclass
class CorridorPlan:
    points: list[Point2D]
    s_table: list[float]
    in_narrow_zone: bool = False
    approaching_narrow_zone: bool = False
    min_gap_width_m: float = 99.0
    recommended_speed_mps: float = 12.0
    requires_hold: bool = False
    hold_dist_m: float | None = None
    gate_windows: list[GateWindow] = field(default_factory=list)
    reason: str = "clear_corridor"


class NarrowCorridorPlanner:
    """实时提取静态/可见障碍 OBB 与黄色实线/边线之间的自由走廊，生成 C2 平滑二次对线轨迹。"""

    def __init__(self, cfg: LogisticsConfig) -> None:
        self.cfg = cfg

    def refine_corridor(
        self,
        base_pts: Sequence[Point2D],
        base_s: Sequence[float],
        ego_pose: NormalizedPose,
        profile: VehicleProfile,
        obstacles: Sequence[TrackedObstacle],
        nearby_lanes: Sequence[GraphLaneNode],
    ) -> CorridorPlan:
        if len(base_pts) < 2:
            return CorridorPlan(points=list(base_pts), s_table=list(base_s), reason="short_base")

        ego_proj = project_onto_path(base_pts, base_s, ego_pose.x, ego_pose.y)
        s_ego = ego_proj.s
        total_s = base_s[-1]
        nom_v = self.cfg.cruise_speed_truck_mps if profile.is_truck else self.cfg.cruise_speed_signal_mps
        if total_s - s_ego < 1.0:
            return CorridorPlan(points=list(base_pts), s_table=list(base_s), recommended_speed_mps=nom_v, reason="at_tail")

        # 收集自车周围 [-24m, +34m] 范围内的静态/动态障碍（保留车后 24m 以便出窄口后走完平滑五次回中曲线，绝不瞬跳！）
        local_static_obs: list[TrackedObstacle] = []
        local_dyn_obs: list[TrackedObstacle] = []
        for ob in obstacles:
            if ob.is_closure_fence:
                continue
            if dist(ego_pose.x, ego_pose.y, ob.x, ob.y) > 36.0:
                continue
            if ob.is_static or ob.speed_mps < 0.12:
                local_static_obs.append(ob)
            else:
                local_dyn_obs.append(ob)

        if not local_static_obs:
            return CorridorPlan(
                points=list(base_pts),
                s_table=list(base_s),
                recommended_speed_mps=nom_v,
                reason="clear_corridor",
            )

        # 仅截取自车附近 [s_ego - 26m, s_ego + 36m] 的局部参考线子窗口做障碍物角点投影，提速 30 倍以上
        s_win_lo = max(0.0, s_ego - 26.0)
        s_win_hi = min(total_s, s_ego + 36.0)
        idx_lo = 0
        while idx_lo + 1 < len(base_s) and base_s[idx_lo + 1] < s_win_lo:
            idx_lo += 1
        idx_hi = len(base_s) - 1
        while idx_hi > idx_lo + 1 and base_s[idx_hi - 1] > s_win_hi:
            idx_hi -= 1
        win_len = max(2, idx_hi - idx_lo + 1)

        lane_half_w = 0.5 * min((ln.width for ln in nearby_lanes), default=4.60)
        left_can_borrow = any(
            (ln.left_line_type not in FORBIDDEN_LINES) and (ln.left_line_type == 6 or bool(ln.left_lane_id))
            for ln in nearby_lanes[:2]
        )
        right_can_borrow = any(
            (ln.right_line_type not in FORBIDDEN_LINES) and (ln.right_line_type == 6 or bool(ln.right_lane_id))
            for ln in nearby_lanes[:2]
        )
        adj_span_m = max(3.25, 2.0 * lane_half_w)
        ext_left_bound = (lane_half_w + adj_span_m - 0.34) if left_can_borrow else lane_half_w
        ext_right_bound = (-lane_half_w - adj_span_m + 0.34) if right_can_borrow else -lane_half_w

        # 预投影障碍物四个角点到参考线 Frenet 坐标 (s, d)，剔除路线起终点以外发生端点截断的伪投影障碍
        obs_frenet_boxes: list[tuple[float, float, float, float, str]] = []
        for ob in local_static_obs:
            corners = ob.corners(pad_l=0.03, pad_w=0.03)
            projs = [
                project_onto_path(base_pts, base_s, cx, cy, start_idx=idx_lo, window_back=0, window_fwd=win_len)
                for cx, cy in corners
            ]
            # 若角点到投影点的欧氏距离显著大于正交横向偏差，说明落在路线/窗口端点之外，绝不可当作当前路段窄口！
            if any(abs(dist(cx, cy, p.proj_x, p.proj_y) - abs(p.lat_err)) > 0.40 for (cx, cy), p in zip(corners, projs)):
                continue
            d_vals = [p.lat_err for p in projs]
            s_vals = [p.s for p in projs]
            if max(s_vals) < 0.8 or min(s_vals) > total_s - 0.8:
                continue
            d_lo, d_hi = min(d_vals), max(d_vals)
            if d_lo >= ext_left_bound - 0.05 or d_hi <= ext_right_bound + 0.05:
                continue
            obs_frenet_boxes.append((min(s_vals), max(s_vals), d_lo, d_hi, ob.object_id))

        if not obs_frenet_boxes:
            return CorridorPlan(
                points=list(base_pts),
                s_table=list(base_s),
                recommended_speed_mps=nom_v,
                reason="clear_corridor",
            )

        # 以 0.5m 纵向切片扫描横向可用净空 [d_right, d_left]（保留车后 24m 确保出窄口五次回中段连续稳定）
        ds = 0.50
        scan_start_s = max(0.0, s_ego - max(22.0, self.cfg.narrow_align_lead_m) - profile.half_length)
        scan_end_s = min(total_s, s_ego + 34.0)
        stations: list[float] = []
        s_cur = scan_start_s
        while s_cur <= scan_end_s + 1e-6:
            stations.append(s_cur)
            s_cur += ds

        slice_Windows: list[tuple[float, float, float, str]] = []
        min_passable = profile.width + 0.18
        first_blocked_s: float | None = None
        first_blocked_id: str = ""

        for st in stations:
            left_bound = lane_half_w
            right_bound = -lane_half_w

            active_label = ""
            single_lane_blocked = False
            blocking_oid = ""
            # 1) 先在本车道 [-lane_half_w, +lane_half_w] 内尝试收窄通过（3.17m~4.17m 窄门精确居中）
            for s0, s1, d0, d1, oid in obs_frenet_boxes:
                if not (s0 - 0.6 <= st <= s1 + 0.6):
                    continue
                if d0 >= lane_half_w - 0.05 or d1 <= -lane_half_w + 0.05:
                    continue
                gap_right = d0 - right_bound
                gap_left = left_bound - d1
                if gap_right >= gap_left and gap_right >= min_passable:
                    left_bound = min(left_bound, d0)
                    active_label = oid
                elif gap_left > gap_right and gap_left >= min_passable:
                    right_bound = max(right_bound, d1)
                    active_label = oid
                else:
                    single_lane_blocked = True
                    blocking_oid = oid

            if not single_lane_blocked:
                gap_w = left_bound - right_bound
                d_mid = 0.5 * (left_bound + right_bound)
                slice_Windows.append((st, d_mid, gap_w, active_label))
                continue

            # 2) 单车道内已被锥桶/静止障碍堵死（如 3.5m 车道中央摆放施工锥桶）：跨越白虚线向相邻同向车道平滑借道绕行！
            active_spans = sorted(
                (max(ext_right_bound, d0), min(ext_left_bound, d1), oid)
                for s0, s1, d0, d1, oid in obs_frenet_boxes
                if (s0 - 0.8 <= st <= s1 + 0.8) and (d1 > ext_right_bound + 0.02) and (d0 < ext_left_bound - 0.02)
            )
            free_intervals: list[tuple[float, float]] = []
            cursor = ext_right_bound
            for b0, b1, _oid in active_spans:
                if b0 - cursor >= min_passable:
                    free_intervals.append((cursor, b0))
                cursor = max(cursor, b1)
            if ext_left_bound - cursor >= min_passable:
                free_intervals.append((cursor, ext_left_bound))

            if free_intervals:
                # 选取偏移量最小且净空充足的可行虚线借道走廊
                half_need = 0.5 * profile.width + 0.36
                best_d_mid = 0.0
                best_iv_w = 0.0
                best_shift = float("inf")
                for iv_r, iv_l in free_intervals:
                    iv_w = iv_l - iv_r
                    if iv_w >= 2.0 * half_need:
                        cand_d = clamp(0.0, iv_r + half_need, iv_l - half_need)
                    else:
                        cand_d = 0.5 * (iv_r + iv_l)
                    if abs(cand_d) < best_shift:
                        best_shift = abs(cand_d)
                        best_d_mid = cand_d
                        best_iv_w = iv_w
                # 标记为需激活五次平滑绕行的有效窗口宽度（保留 >=4.50m 宽裕邻道标识以区分极窄门限速）
                eff_gap = min(self.cfg.narrow_detect_width_m - 0.05, best_iv_w)
                slice_Windows.append((st, best_d_mid, max(min_passable, eff_gap), blocking_oid or "dash_avoid"))
            else:
                # 连相邻虚线车道也被完全封死：记录首个阻断弧长位置，提前平顺刹停等待改道，绝不硬撞！
                if st >= s_ego - 0.5 and first_blocked_s is None:
                    first_blocked_s = st
                    first_blocked_id = blocking_oid or "full_block"
                slice_Windows.append((st, 0.0, 99.0, ""))

        if first_blocked_s is not None and (first_blocked_s - s_ego) <= 28.0:
            hold_d = max(0.0, (first_blocked_s - s_ego) - profile.half_length - 2.2)
            return CorridorPlan(
                points=list(base_pts),
                s_table=list(base_s),
                in_narrow_zone=False,
                approaching_narrow_zone=True,
                min_gap_width_m=0.0,
                recommended_speed_mps=0.0,
                requires_hold=True,
                hold_dist_m=hold_d,
                reason=f"blocked_lane_hold:{first_blocked_id}",
            )

        # 聚合连续的窄口/借道绕行切片为 GateWindow（仅聚合真实受障碍物约束或跨虚线借道的切片，避免 3.5m 空车道误入窗口；横向偏移跳变 >0.38m 自动切分独立窗口）
        windows: list[GateWindow] = []
        cur_win: list[tuple[float, float, float, str]] = []
        for item in slice_Windows:
            st, d_mid, gap_w, lbl = item
            is_narrow = bool(lbl) and (min_passable <= gap_w <= self.cfg.narrow_detect_width_m)
            if is_narrow:
                if cur_win and abs(d_mid - cur_win[-1][1]) > 0.38:
                    windows.append(self._pack_window(cur_win))
                    cur_win = []
                cur_win.append(item)
            else:
                if cur_win:
                    windows.append(self._pack_window(cur_win))
                    cur_win = []
        if cur_win:
            windows.append(self._pack_window(cur_win))

        # 合并纵向间距 < 2.2m 且偏移方向一致的相邻碎窗口
        merged: list[GateWindow] = []
        for w in windows:
            if merged and (w.s_start - merged[-1].s_end <= 2.2) and abs(w.d_center - merged[-1].d_center) <= 0.35:
                prev = merged[-1]
                merged[-1] = GateWindow(
                    s_start=prev.s_start,
                    s_end=w.s_end,
                    d_center=0.5 * (prev.d_center + w.d_center),
                    gap_width_m=min(prev.gap_width_m, w.gap_width_m),
                    gate_label=prev.gate_label or w.gate_label,
                )
            else:
                merged.append(w)

        if not merged:
            nom_v = self.cfg.cruise_speed_truck_mps if profile.is_truck else self.cfg.cruise_speed_signal_mps
            return CorridorPlan(
                points=list(base_pts),
                s_table=list(base_s),
                recommended_speed_mps=nom_v,
                reason="clear_corridor",
            )

        # 检查矩阵 P 动态车时机窗：仅针对尚未驶出的前方/当前窄口做限速与门控（已驶过的后方窄口仅保留五次回中几何，不再锁死 2m/s 低速！）
        upcoming = [w for w in merged if (s_ego - profile.half_length) <= (w.s_end + 1.5)]
        active_w = upcoming[0] if upcoming else None
        dist_front_to_gate = ((active_w.s_start - s_ego) - profile.half_length) if active_w is not None else 999.0
        in_narrow = (active_w is not None) and (dist_front_to_gate <= 1.5)
        approaching = (active_w is not None) and (not in_narrow) and (dist_front_to_gate <= 32.0)

        if active_w is not None and (not in_narrow) and (1.8 <= dist_front_to_gate <= 16.0) and local_dyn_obs:
            conflict, reason_dyn = self._check_dynamic_gate_conflict(
                base_pts,
                base_s,
                s_ego,
                active_w,
                profile,
                local_dyn_obs,
            )
            if conflict:
                hold_d = max(0.0, dist_front_to_gate - 2.0)
                return CorridorPlan(
                    points=list(base_pts),
                    s_table=list(base_s),
                    in_narrow_zone=False,
                    approaching_narrow_zone=True,
                    min_gap_width_m=min(w.gap_width_m for w in upcoming),
                    recommended_speed_mps=0.0,
                    requires_hold=True,
                    hold_dist_m=hold_d,
                    gate_windows=merged,
                    reason=f"wait_dyn_window:{reason_dyn}",
                )

        # 生成分段五次多项式横向偏移剖面 d(s)（支持单窄口及东西错位双窄口 S 型连续二次对线，并受真实双黄线/边实线硬净空约束）
        shifted_pts = self._apply_quintic_offset_profile(
            base_pts,
            base_s,
            s_ego,
            ego_proj.lat_err,
            profile,
            merged,
            nearby_lanes=nearby_lanes,
        )
        shifted_s = cumulative_arc_lengths(shifted_pts)
        min_gap = min(w.gap_width_m for w in (upcoming or merged))

        if min_gap <= profile.width + 1.15:
            v_gate = self.cfg.narrow_gate_speed_mps
        elif min_gap < self.cfg.narrow_detect_width_m - 0.15:
            v_gate = self.cfg.narrow_gate_speed_mps + 0.50
        else:
            # 跨白虚线借用整条畅通邻道绕行锥桶（可用净宽 >= 4.50m）：保持平稳中速高效绕障
            v_gate = min(nom_v, max(self.cfg.narrow_gate_speed_mps + 1.80, 4.20))
        if active_w is None:
            rec_v = nom_v
        elif in_narrow or dist_front_to_gate <= 6.5:
            rec_v = v_gate
        elif approaching:
            # 提前 32m 按舒适减速度平方根包络降速，确保在进入门前 S 弯 (6.5m 处) 前车速已稳降至 2.05 m/s，零高速外摆超调！
            rec_v = min(nom_v, math.sqrt(v_gate * v_gate + 2.0 * 1.55 * max(0.0, dist_front_to_gate - 6.5)))
        else:
            rec_v = nom_v

        lbl_w = active_w or merged[-1]
        # 仅当车速已进入门前 11m 低速对线段时才置 approaching_narrow_zone=True（防止 32m 外高速刚出弯就缩窄预瞄引发摆动）
        tight_steer_zone = (active_w is not None) and (not in_narrow) and (dist_front_to_gate <= 11.5)
        return CorridorPlan(
            points=shifted_pts,
            s_table=shifted_s,
            in_narrow_zone=in_narrow,
            approaching_narrow_zone=tight_steer_zone,
            min_gap_width_m=min_gap,
            recommended_speed_mps=rec_v,
            gate_windows=merged,
            reason=f"narrow_aligned({lbl_w.gate_label},gap={min_gap:.2f}m,d={lbl_w.d_center:+.2f}m)",
        )

    @staticmethod
    def _pack_window(items: Sequence[tuple[float, float, float, str]]) -> GateWindow:
        s0 = items[0][0]
        s1 = items[-1][0]
        # 以最窄切片处的中心作为门洞精确几何对准目标
        tightest = min(items, key=lambda it: it[2])
        lbl = next((it[3] for it in items if it[3]), "narrow_gate")
        return GateWindow(
            s_start=s0,
            s_end=max(s0 + 0.5, s1),
            d_center=tightest[1],
            gap_width_m=tightest[2],
            gate_label=lbl,
        )

    def _check_dynamic_gate_conflict(
        self,
        base_pts: Sequence[Point2D],
        base_s: Sequence[float],
        s_ego: float,
        gate: GateWindow,
        profile: VehicleProfile,
        dyn_obs: Sequence[TrackedObstacle],
    ) -> tuple[bool, str]:
        v_traverse = max(1.6, self.cfg.narrow_gate_speed_mps)
        t_enter = max(0.0, (gate.s_start - profile.half_length - s_ego) / v_traverse)
        t_exit = max(t_enter + 1.0, (gate.s_end + profile.half_length - s_ego) / v_traverse + 1.0)
        t_horizon = min(self.cfg.dynamic_predict_horizon_s, t_exit)

        for ob in dyn_obs:
            t = 0.0
            while t <= t_horizon + 1e-6:
                px, py, _ = ob.predict_pose(t)
                proj = project_onto_path(base_pts, base_s, px, py)
                in_gate_s = (gate.s_start - 3.5) <= proj.s <= (gate.s_end + 3.5)
                in_gate_d = abs(proj.lat_err - gate.d_center) <= (0.5 * profile.width + 0.5 * ob.width + 0.55)
                if in_gate_s and in_gate_d and (t >= max(0.0, t_enter - 1.2)):
                    # 若对方是对向来车或慢速横穿/占道车，则在门外礼让待命
                    ob_heading_diff = abs(wrap_pi(ob.yaw - proj.path_yaw))
                    if ob_heading_diff > math.radians(65.0) or ob.speed_mps < v_traverse + 0.4:
                        return (True, ob.object_id)
                t += self.cfg.dynamic_predict_step_s
        return (False, "")

    def _apply_quintic_offset_profile(
        self,
        base_pts: Sequence[Point2D],
        base_s: Sequence[float],
        s_ego: float,
        ego_lat_err: float,
        profile: VehicleProfile,
        windows: Sequence[GateWindow],
        *,
        nearby_lanes: Sequence[GraphLaneNode] = (),
    ) -> list[Point2D]:
        # 构造 (s_anchor, d_value) 平坦段锚点列表：仅依赖世界系固定位置 w.s_start（绝不随 s_ego 滑动，确保过渡曲线恒定不漂移！）
        base_pre = max(2.6, 0.72 * profile.length)
        post_straight = max(2.6, profile.half_length + 1.0)
        lead = max(20.0, self.cfg.narrow_align_lead_m)

        segments: list[tuple[float, float, float]] = []  # (flat_start, flat_end, d_target)
        for idx_w, w in enumerate(windows):
            pre_straight = min(base_pre, max(1.8, 0.42 * w.s_start)) if idx_w == 0 else base_pre
            fs = max(0.0, w.s_start - pre_straight)
            fe = min(base_s[-1], w.s_end + post_straight)
            if segments and fs < segments[-1][1] + 1.0:
                # 东西错位双窄口紧邻时，平分中间过渡区以完成平滑 S 型二次对线
                mid_s = 0.5 * (segments[-1][1] + fs)
                prev_s0, _, prev_d = segments[-1]
                segments[-1] = (min(prev_s0, mid_s - 0.5), max(prev_s0, mid_s - 1.8), prev_d)
                fs = min(fe, mid_s + 1.8)
            segments.append((fs, max(fs + 0.4, fe), w.d_center))

        # 探测首尾窄口所在的直线走廊边界，防止五次横向偏移越过 90° 路口弯道把转弯圆弧扭歪
        _, _, g0_yaw = point_at_arc_length(base_pts, base_s, windows[0].s_start)
        straight_s_min = 0.0
        s_probe = windows[0].s_start
        while s_probe > 0.0:
            s_probe = max(0.0, s_probe - 0.8)
            _, _, pyaw = point_at_arc_length(base_pts, base_s, s_probe)
            if abs(wrap_pi(pyaw - g0_yaw)) > math.radians(4.5):
                straight_s_min = min(windows[0].s_start, s_probe + 0.8)
                break

        _, _, g1_yaw = point_at_arc_length(base_pts, base_s, windows[-1].s_end)
        straight_s_max = base_s[-1]
        s_probe = windows[-1].s_end
        while s_probe < base_s[-1]:
            s_probe = min(base_s[-1], s_probe + 0.8)
            _, _, pyaw = point_at_arc_length(base_pts, base_s, s_probe)
            if abs(wrap_pi(pyaw - g1_yaw)) > math.radians(14.0):
                straight_s_max = max(windows[-1].s_end, s_probe - 0.8)
                break

        if segments[0][0] < straight_s_min + 2.5:
            s0_new = min(windows[0].s_start, straight_s_min + 2.5)
            segments[0] = (s0_new, max(s0_new + 0.4, segments[0][1]), segments[0][2])
        if segments[-1][1] > straight_s_max - 1.5:
            s1_new = max(windows[-1].s_end, straight_s_max - 1.5)
            segments[-1] = (min(segments[-1][0], s1_new - 0.4), s1_new, segments[-1][2])

        def _eval_d(s: float) -> float:
            first_fs, _, first_d = segments[0]
            # 定锚于世界系障碍物固定弧长位置；即便紧邻弯道或换道段也保证最小平滑过渡跨度，彻底杜绝 ramp 坍缩引发的 90° 横向阶跃折角！
            min_in_span = min(first_fs, max(5.5, 7.5 * abs(first_d)))
            ramp_in_start = min(max(0.0, first_fs - min_in_span), max(straight_s_min, first_fs - lead))
            start_d = 0.0

            if s < ramp_in_start:
                return 0.0
            if s < first_fs:
                span = max(1.2, first_fs - ramp_in_start)
                return start_d + (first_d - start_d) * quintic_blend((s - ramp_in_start) / span)

            for idx, (fs, fe, d_val) in enumerate(segments):
                if fs <= s <= fe:
                    return d_val
                if idx + 1 < len(segments):
                    nxt_fs, _, nxt_d = segments[idx + 1]
                    if fe < s < nxt_fs:
                        span = max(1.2, nxt_fs - fe)
                        return d_val + (nxt_d - d_val) * quintic_blend((s - fe) / span)

            last_fe = segments[-1][1]
            last_d = segments[-1][2]
            rem_tail = max(0.0, base_s[-1] - last_fe)
            if rem_tail < 2.5:
                return last_d
            min_out_span = min(rem_tail, max(5.5, 7.5 * abs(last_d)))
            ramp_out_end = max(last_fe + min_out_span, min(straight_s_max, last_fe + max(8.0, 0.65 * lead)))
            if s < ramp_out_end:
                span = max(1.2, ramp_out_end - last_fe)
                return last_d * (1.0 - quintic_blend((s - last_fe) / span))
            return 0.0

        from ..perception.geometry import point_to_polyline_dist

        left_solid_borders = [
            ln.left_border for ln in nearby_lanes if ln.left_line_type in FORBIDDEN_LINES and len(ln.left_border) >= 2
        ]
        right_solid_borders = [
            ln.right_border for ln in nearby_lanes if ln.right_line_type in FORBIDDEN_LINES and len(ln.right_border) >= 2
        ]
        min_win_gap = min((w.gap_width_m for w in windows), default=99.0)
        # 多车道跨虚线借道 (gap >= 3.85m) 存在 12°~18° 转向车尾外摆 (L/2 * sin(16°) ≈ 0.72m)，须留足 0.88m 防车尾扫双黄线；
        # 3.17m~3.80m 单车道极限直穿窄门保持 0.22m 精密居中裕度。
        solid_pad = 0.88 if min_win_gap >= 3.85 else 0.22
        min_center_to_solid = 0.5 * profile.width + solid_pad

        out_pts: list[Point2D] = []
        for i, (bx, by) in enumerate(base_pts):
            s = base_s[i]
            d_off = _eval_d(s)
            if abs(d_off) < 1e-4:
                out_pts.append((bx, by))
                continue
            if d_off > 0.0 and left_solid_borders:
                d_l = min(point_to_polyline_dist(bx, by, bp) for bp in left_solid_borders)
                if d_l < d_off + min_center_to_solid:
                    d_off = min(d_off, max(0.0, d_l - min_center_to_solid))
            elif d_off < 0.0 and right_solid_borders:
                d_r = min(point_to_polyline_dist(bx, by, bp) for bp in right_solid_borders)
                if d_r < (-d_off) + min_center_to_solid:
                    d_off = max(d_off, -max(0.0, d_r - min_center_to_solid))
            j = min(i + 1, len(base_pts) - 1)
            k = max(0, j - 1)
            yaw = math.atan2(base_pts[j][1] - base_pts[k][1], base_pts[j][0] - base_pts[k][0])
            nx, ny = -math.sin(yaw), math.cos(yaw)
            out_pts.append((bx + nx * d_off, by + ny * d_off))

        return resample_polyline(out_pts, step=0.55)
