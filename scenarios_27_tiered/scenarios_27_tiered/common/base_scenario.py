"""27 个场景元素公共基类 BaseScenario、统一 IDM 跟驰与冲突时间窗构件、单题运行器与「决赛自动体检诊断助手」。

核心升级：
1. 参考线 `set_path` 一次性构建 `SplineReferencePath`（三次样条 + 急弯走廊最小曲率平滑 + 含摩擦圆两遍速度规划缓存）；
2. 横向投影点（后轴 `rear_x, rear_y`）与纵向裁判点（几何中心 `x, y` / 车头 `front_x, front_y`）严格解耦；
3. 提取公共 **IDM 跟驰模型** `idm_follow_cmd_speed`（按路径切向投影前车速度 + TTC 平滑升级紧急制动）；
4. 提取公共 **路口冲突区时空占用窗口** `check_conflict_time_window`（计算双方进出交点 `[t_in, t_out]` 重叠，告别固定半径盲停）；
5. 修复黄灯物理两难区判据（停得下才停，停不下且能安全过线则平顺通过），并完善 BEV 车道线渲染与按键退出。
"""

from __future__ import annotations

import csv
import math
import os
import time
import traceback
from datetime import datetime
from typing import Any, Sequence

from ..algorithms.curve_speed import compute_curve_speed
from ..config import CFG, TieredConfig, make_config
from .controller import PlanCmd, TieredController
from .geometry import (
    PathProjection,
    Point2D,
    SplineReferencePath,
    clamp,
    corridor_min_curvature_smooth,
    cumulative_arc_lengths,
    dist,
    point_at_arc_length,
    project_onto_path,
    wrap_pi,
)
from .map_topology import MapTopology
from .perception import FrameObservation, PerceivedObject, StructuredPerception


class AutoDiagnoser:
    """【决赛现场调试好帮手】记录本次运行的峰值指标，结束时自动用人话告诉学生该调哪个参数。"""

    def __init__(self, scene_label: str) -> None:
        self.scene_label = scene_label
        self.frames: int = 0
        self.max_speed_mps: float = 0.0
        self.max_abs_acc: float = 0.0
        self.max_pos_acc: float = 0.0
        self.min_neg_acc: float = 0.0
        self.max_raw_pos_acc: float = 0.0
        self.min_raw_neg_acc: float = 0.0
        self.max_lat_err: float = 0.0
        self.last_reason: str = ""
        self.rear_offset_seen: float = 0.0
        self.min_thr_scale: float = 1.0
        self.min_brk_scale: float = 1.0
        self.max_upshift_stall_s: float = 0.0

    def record(self, obs: FrameObservation, cmd: PlanCmd, lon_state: Any = None) -> None:
        self.frames += 1
        self.max_speed_mps = max(self.max_speed_mps, obs.ego.speed)
        raw_a = float(getattr(obs.ego, "accel_lon_raw", obs.ego.accel_lon))
        self.max_abs_acc = max(self.max_abs_acc, abs(obs.ego.accel_lon), abs(raw_a))
        self.max_pos_acc = max(self.max_pos_acc, obs.ego.accel_lon)
        self.min_neg_acc = min(self.min_neg_acc, obs.ego.accel_lon)
        self.max_raw_pos_acc = max(self.max_raw_pos_acc, raw_a)
        self.min_raw_neg_acc = min(self.min_raw_neg_acc, raw_a)
        if cmd.gear == 1 and cmd.mode != "PARK":
            self.max_lat_err = max(self.max_lat_err, abs(cmd.lat_err))
        self.last_reason = cmd.reason
        if obs.ego.rear_offset > self.rear_offset_seen:
            self.rear_offset_seen = obs.ego.rear_offset
        if lon_state is not None:
            self.min_thr_scale = min(self.min_thr_scale, float(getattr(lon_state, "thr_scale", 1.0)))
            self.min_brk_scale = min(self.min_brk_scale, float(getattr(lon_state, "brk_scale", 1.0)))
            self.max_upshift_stall_s = max(
                self.max_upshift_stall_s, float(getattr(lon_state, "upshift_stall_s", 0.0))
            )

    def print_report(self, cfg: TieredConfig) -> None:
        if not cfg.enable_diagnosis or self.frames == 0:
            return
        print("\n" + "=" * 68)
        print(f"【运行自动体检报告】场景={self.scene_label} | 算法档位={cfg.summary_tag()}")
        print(
            f"  最高车速: {self.max_speed_mps * 3.6:5.1f} km/h ({self.max_speed_mps:.2f} m/s)  "
            f"| 纵向a(滤波/瞬时): [{self.min_neg_acc:+.2f},{self.max_pos_acc:+.2f}] / "
            f"[{self.min_raw_neg_acc:+.2f},{self.max_raw_pos_acc:+.2f}] m/s^2  | 最大偏离中心: {self.max_lat_err:.2f} m"
        )
        tips: list[str] = []
        if self.max_upshift_stall_s >= 1.5:
            tips.append(
                f"检测到自动挡升挡卡滞（最长 {self.max_upshift_stall_s:.1f}s，常见于 ~18 km/h 1挡转速墙）："
                "切勿盲目调小 throttle_gain；若仍升不上去可略增 throttle_gain（如 0.22->0.25）并复测。"
            )
        elif self.min_thr_scale < 0.85:
            rec_thr = max(0.14, round(cfg.throttle_gain * self.min_thr_scale, 3))
            tips.append(
                f"检测到平台真实油门偏猛（自适应缩放到 {self.min_thr_scale:.2f}x），"
                f"可酌情微调 tuning_panel.py 的 throttle_gain 至约 {rec_thr}。"
            )
        if self.min_brk_scale < 0.85:
            rec_brk = round(cfg.brake_gain * self.min_brk_scale, 3)
            tips.append(
                f"检测到平台真实刹车偏猛（自适应缩放到 {self.min_brk_scale:.2f}x），"
                f"建议把 tuning_panel.py 的 brake_gain 调小至约 {rec_brk}。"
            )
        if self.max_abs_acc > 4.6:
            tips.append("最大加速度接近/超过 5.0 红线！建议在 tuning_panel.py 调小 throttle_gain/brake_gain 或 max_accel。")
        if self.max_speed_mps > 16.3:
            tips.append("最高车速接近 60 km/h 限速红线！建议调小 tuning_panel.py 里的 cruise_speed。")
        if self.max_lat_err > 0.75:
            tips.append("横向偏离较大（易压线）！建议：1) 核对 steer_sign 正负；2) 调小弯道车速或启用 L3。")
        if self.rear_offset_seen > 0.5:
            tips.append(f"已自动辨识平台 GNSS 位于车辆中心（偏置约 {self.rear_offset_seen:.2f} m），后轴 LQR 与泊车已自动补偿。")
        if not tips:
            tips.append("各项核心安全指标（车速、平顺加速度、偏离中心）均处于满分安全区间！")
        for idx, t in enumerate(tips, 1):
            print(f"  [建议 {idx}] {t}")
        print("=" * 68)


class BaseScenario:
    """所有 27 个单元素场景的统一基类。"""

    SCENARIO_ID: str = "00"
    SCENARIO_NAME: str = "基础场景"
    MAX_BASE_SCORE: int = 100
    KEYWORDS: tuple[str, ...] = ()

    def __init__(self, topology: MapTopology, cfg: TieredConfig | None = None) -> None:
        self.topology = topology
        self.cfg = cfg or CFG
        self.path: list[Point2D] = []
        self.s_table: list[float] = []
        self._spline_ref: SplineReferencePath | None = None
        self._v_profile_cache: dict[tuple[float, float, float], list[float]] = {}
        self._hint_idx: int = 0
        self._rear_hint_idx: int = 0
        self._initialized: bool = False
        self._hold_elapsed: float = 0.0
        self._hold_completed: bool = False
        self._hold_latched: bool = False
        self._red_zone_must_stop: bool = False
        # 连续场景下一子任务预减速锚点（由 TieredDispatcher 根据 static.sub_scenes 注入）
        self.next_sub_scene_cap: tuple[Point2D, float] | None = None

    def reset(self) -> None:
        self.path = []
        self.s_table = []
        self._spline_ref = None
        self._v_profile_cache.clear()
        self._hint_idx = 0
        self._rear_hint_idx = 0
        self._initialized = False
        self._hold_elapsed = 0.0
        self._hold_completed = False
        self._hold_latched = False
        self._red_zone_must_stop = False

    def set_path(self, pts: Sequence[Point2D], allow_corridor_smooth: bool = True) -> None:
        """设置参考路线；在 L3 下自动执行急弯走廊最小曲率平滑并一次性预计算三次样条曲率表。"""
        raw_list = list(pts)
        use_l3_path = self.cfg.curve_level == "L3" or self.cfg.steer_level == "L3"
        if use_l3_path and allow_corridor_smooth and len(raw_list) >= 7:
            p0, p1 = raw_list[0], raw_list[min(3, len(raw_list) - 1)]
            yaw0 = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
            corridor_off = self.topology.max_safe_corridor_offset(p0[0], p0[1], yaw0, self.cfg.default_width)
            raw_list = corridor_min_curvature_smooth(raw_list, max_offset=min(0.50, corridor_off), kappa_thresh=0.11)

        if use_l3_path and len(raw_list) >= 3:
            self._spline_ref = SplineReferencePath(raw_list, ds=0.5)
            self.path = self._spline_ref.pts
            self.s_table = self._spline_ref.s_grid
        else:
            self._spline_ref = None
            self.path = raw_list
            self.s_table = cumulative_arc_lengths(self.path)

        self._v_profile_cache.clear()
        self._hint_idx = 0
        self._rear_hint_idx = 0

    def _get_l3_speed_profile(self, v_top: float, a_lat: float, end_speed: float | None = None) -> list[float] | None:
        if self._spline_ref is None:
            return None
        es_key = -1.0 if end_speed is None else round(end_speed, 2)
        key = (round(v_top, 2), round(a_lat, 2), es_key)
        prof = self._v_profile_cache.get(key)
        if prof is None:
            a_budget = getattr(self.cfg, "total_acc_budget", 3.85)
            prof = self._spline_ref.build_two_pass_speed_profile(
                v_top=v_top,
                a_lat_max=a_lat,
                a_dec_max=self.cfg.comfort_decel * 0.78,
                a_acc_max=self.cfg.max_accel * 0.85,
                a_total_budget=a_budget,
                end_speed=end_speed,
            )
            self._v_profile_cache[key] = prof
        return prof

    def p(self, key: str, default: float) -> float:
        """快捷读取 `tuning_panel.SCENE_OVERRIDES` 中本题的独立微调参数。"""
        return self.cfg.scene_param(self.SCENARIO_ID, key, default)

    def ensure_default_path(
        self,
        msg: Any,
        obs: FrameObservation,
        require_endpoint_lane: bool = False,
        transition_len: float = 24.0,
    ) -> bool:
        if not self._initialized or len(self.path) < 2:
            pts = self.topology.build_primary_path(
                msg=msg,
                ego_x=obs.ego.x,
                ego_y=obs.ego.y,
                ego_yaw=obs.ego.yaw,
                end_point=obs.end_point,
                require_endpoint_lane=require_endpoint_lane,
                transition_len=transition_len,
                lane_change_level=self.cfg.lane_change_level,
                ego_speed=obs.ego.speed,
            )
            if len(pts) >= 2:
                self.set_path(pts)
                self._initialized = True
        return len(self.path) >= 2

    def step(self, msg: Any, obs: FrameObservation) -> PlanCmd:
        if not self.ensure_default_path(msg, obs):
            return PlanCmd(mode="HOLD", target_speed=0.0, reason="no_path")
        return self.track_path_cmd(obs)

    # ------------------------------------------------------------------
    # 复用构件 1：解耦后轴横向投影与几何中心纵向投影的路径跟踪
    # ------------------------------------------------------------------
    def project_ego(self, obs: FrameObservation) -> PathProjection:
        """投影自车几何/裁判中心 (ego.x, ego.y)，用于定点停车、里程与终点判断。"""
        proj = project_onto_path(self.path, self.s_table, obs.ego.x, obs.ego.y, self._hint_idx)
        self._hint_idx = proj.idx
        return proj

    def project_ego_rear(self, obs: FrameObservation) -> PathProjection:
        """投影自车阿克曼后轴中心 (ego.rear_x, ego.rear_y)，专供横向转向（PP/Stanley/LQR）零偏跟踪。"""
        rx = getattr(obs.ego, "rear_x", obs.ego.x)
        ry = getattr(obs.ego, "rear_y", obs.ego.y)
        proj = project_onto_path(self.path, self.s_table, rx, ry, self._rear_hint_idx)
        self._rear_hint_idx = proj.idx
        return proj

    def track_path_cmd(
        self,
        obs: FrameObservation,
        max_speed: float | None = None,
        a_lat_override: float | None = None,
        lookahead_scale: float | None = None,
        stop_dist: float | None = None,
        mode: str = "TRACK",
        reason: str = "track",
        left_blinker: bool = False,
        right_blinker: bool = False,
        use_border_repulsion: bool = True,
    ) -> PlanCmd:
        proj_center = self.project_ego(obs)
        proj_rear = self.project_ego_rear(obs)

        ceiling = self.cfg.hard_speed_ceiling
        scene_max_v = self.p("max_speed", self.cfg.cruise_speed)
        desired_top = max_speed if max_speed is not None else min(scene_max_v, self.cfg.cruise_speed)
        if obs.speed_limit_mps is not None:
            ceiling = min(ceiling, max(1.5, obs.speed_limit_mps - 0.25))
            desired_top = min(desired_top, max(1.5, obs.speed_limit_mps - self.cfg.speed_sign_margin))

        # 连续场景跨关前瞻预减速（如高速直道即将跨入限速/急弯/急停子场景，提前平滑收敛，不撞破 |a|>5）
        if self.next_sub_scene_cap is not None and stop_dist is None:
            nxt_pt, nxt_v = self.next_sub_scene_cap
            d_nxt = dist(obs.ego.x, obs.ego.y, nxt_pt[0], nxt_pt[1])
            if d_nxt <= 48.0 and nxt_v < desired_top:
                v_pre = math.sqrt(nxt_v * nxt_v + 2.0 * (self.cfg.comfort_decel * 0.72) * max(0.0, d_nxt - 3.0))
                desired_top = min(desired_top, v_pre)

        eff_a_lat = a_lat_override if a_lat_override is not None else self.p("a_lat_override", self.cfg.a_lat_max)
        if self.cfg.profile == "sprint":
            eff_a_lat = max(eff_a_lat, self.cfg.a_lat_max * 0.78)

        l3_prof = (
            self._get_l3_speed_profile(min(desired_top, ceiling), eff_a_lat)
            if self.cfg.curve_level == "L3"
            else None
        )
        v_curve, local_k, ff_kappa = compute_curve_speed(
            self.path,
            self.s_table,
            proj_center.s,
            obs.ego.speed,
            self.cfg,
            a_lat_override=eff_a_lat,
            spline_ref=self._spline_ref,
            v_profile=l3_prof,
        )
        v_target = min(desired_top, v_curve, ceiling)

        # 自适应预瞄距离（以后轴里程 proj_rear.s 向前取预瞄点）
        sc_ld = lookahead_scale if lookahead_scale is not None else self.p("lookahead_scale", 1.0)
        eff_ld_scale = sc_ld * self.cfg.lookahead_scale
        ld_base = clamp(
            (self.cfg.lookahead_min + self.cfg.lookahead_gain * obs.ego.speed) * eff_ld_scale,
            2.4,
            self.cfg.lookahead_max,
        )
        if local_k > 0.12:
            ld_base = min(ld_base, clamp(1.35 / local_k, 2.3, 4.5))
        elif local_k > 0.04:
            ld_base = min(ld_base, 6.5)

        if self._spline_ref is not None:
            lx, ly, _, _ = self._spline_ref.query_at_s(proj_rear.s + ld_base)
            _, _, rear_path_yaw, _ = self._spline_ref.query_at_s(proj_rear.s)
        else:
            lx, ly, _ = point_at_arc_length(self.path, self.s_table, proj_rear.s + ld_base)
            rear_path_yaw = proj_rear.path_yaw

        nudge = 0.0
        if use_border_repulsion and self.cfg.steer_level in ("L2", "L3"):
            nudge = self.topology.check_solid_border_repulsion(
                obs.ego.x, obs.ego.y, obs.ego.yaw, obs.ego.width, self.cfg.solid_line_margin, obs.ego.length
            )

        return PlanCmd(
            mode=mode,
            target_speed=v_target,
            speed_ceiling=ceiling,
            lookahead=(lx, ly),
            lat_err=proj_rear.lat_err,
            path_yaw=rear_path_yaw,
            path_curvature=ff_kappa,
            border_nudge=nudge,
            stop_dist=stop_dist,
            gear=1,
            left_blinker=left_blinker,
            right_blinker=right_blinker,
            reason=reason,
        )

    # ------------------------------------------------------------------
    # 复用构件 2：同车道前方障碍车检测 + 切向投影速度 + IDM 智能跟驰模型
    # ------------------------------------------------------------------
    def lead_along_speed(self, ob: PerceivedObject, ref_s: float | None = None) -> float:
        """计算障碍车速度沿本参考线切向的真实纵向分量（避免横穿路口车辆 8m/s 标量速度误导跟车不减速！）。"""
        if len(self.path) < 2:
            return ob.speed
        if ref_s is not None and self._spline_ref is not None:
            _, _, pyaw, _ = self._spline_ref.query_at_s(ref_s)
        else:
            p = project_onto_path(self.path, self.s_table, ob.x, ob.y, self._hint_idx, window_back=10, window_fwd=90)
            pyaw = p.path_yaw
        v_along = ob.vx * math.cos(pyaw) + ob.vy * math.sin(pyaw)
        return max(0.0, v_along)

    def find_lead_in_corridor(
        self,
        obs: FrameObservation,
        corridor_half_w: float = 1.65,
        max_ahead_m: float = 55.0,
    ) -> tuple[PerceivedObject | None, float, float]:
        """返回前方最近同车道障碍：(obj, 净车距 bumper_gap, 中心距 center_dist)。"""
        if len(self.path) < 2:
            return None, float("inf"), float("inf")
        ego_proj = self.project_ego(obs)
        n_pts = len(self.path)
        s_limit = ego_proj.s + max_ahead_m + 15.0
        hi_idx = ego_proj.idx
        while hi_idx < n_pts - 1 and self.s_table[hi_idx] < s_limit:
            hi_idx += 1
        win_fwd = max(15, hi_idx - ego_proj.idx + 2)

        end_x0, end_y0 = self.path[-2]
        end_x1, end_y1 = self.path[-1]
        end_seg = math.hypot(end_x1 - end_x0, end_y1 - end_y0)
        end_ux, end_uy = ((end_x1 - end_x0) / end_seg, (end_y1 - end_y0) / end_seg) if end_seg > 1e-4 else (0.0, 0.0)
        path_end_s = self.s_table[-1]

        best_obj: PerceivedObject | None = None
        best_gap = float("inf")
        best_center_d = float("inf")

        for ob in obs.all_obstacles:
            if math.hypot(ob.x - obs.ego.x, ob.y - obs.ego.y) > max_ahead_m + 5.0:
                continue
            ob_proj = project_onto_path(self.path, self.s_table, ob.x, ob.y, ego_proj.idx, window_back=5, window_fwd=win_fwd)
            ob_s = ob_proj.s
            ob_lat = ob_proj.lat_err
            if end_seg > 1e-4 and ob_proj.s >= path_end_s - 1e-3:
                dx_e = ob.x - end_x1
                dy_e = ob.y - end_y1
                extra_fwd = dx_e * end_ux + dy_e * end_uy
                if extra_fwd > 0.0:
                    ob_s = path_end_s + extra_fwd
                    ob_lat = -dx_e * end_uy + dy_e * end_ux
            ds_center = ob_s - ego_proj.s
            if ds_center <= 0.2 or ds_center > max_ahead_m:
                continue
            if abs(ob_lat - ego_proj.lat_err) > corridor_half_w + 0.45 * ob.width:
                continue
            bumper_gap = ds_center - 0.5 * (obs.ego.length + ob.length)
            if bumper_gap < best_gap:
                best_gap = bumper_gap
                best_center_d = ds_center
                best_obj = ob
        return best_obj, best_gap, best_center_d

    def idm_follow_speed(
        self,
        obs: FrameObservation,
        lead: PerceivedObject,
        gap: float,
        top_v: float,
        min_gap: float | None = None,
    ) -> tuple[float, str]:
        """【L3 公共 IDM 智能跟驰模型 + TTC 平滑紧急增刹】返回 (target_v, mode)。

        公式：
            s*(v, dv) = s0 + max(0, v*T + v*dv / (2*sqrt(a*b)))
            a_idm     = a * [1 - (v/v0)^4 - (s* / max(gap, 0.3))^2]
        自动使用前车沿路径切向速度 `lead_along_speed`；当所需制动减速度 > 2.55 m/s^2 或逼近 5m 红线时自动升级 EMERGENCY！
        """
        v_ego = obs.ego.speed
        v_lead = self.lead_along_speed(lead)
        s0 = max(self.cfg.follow_min_gap + 1.1, min_gap if min_gap is not None else self.cfg.follow_target_gap)

        if self.cfg.speed_level in ("L1", "L2"):
            # L1/L2 保留直观速度差比例包络（但同样使用修复后的切向投影速度 v_lead）
            gap_err = gap - s0
            if gap <= self.cfg.follow_min_gap + 0.45:
                return (0.0 if v_lead < 0.4 else max(0.0, v_lead - 1.8)), "EMERGENCY"
            if gap < s0:
                return clamp(v_lead + 0.90 * gap_err, 0.0, top_v), "FOLLOW"
            v_kin = math.sqrt(max(0.0, v_lead * v_lead + 2.0 * 1.15 * gap_err))
            return clamp(min(v_kin, v_lead + 0.60 * gap_err), 0.0, top_v), "FOLLOW"

        # L3 连续光滑 IDM 模型
        dv = v_ego - v_lead
        t_hw = getattr(self.cfg, "idm_time_headway", 0.85)
        a_max = max(0.8, self.cfg.max_accel)
        b_comf = max(1.2, self.cfg.comfort_decel * 0.85)
        v0 = max(1.0, top_v)

        s_star = s0 + max(0.0, v_ego * t_hw + (v_ego * dv) / (2.0 * math.sqrt(a_max * b_comf)))
        eff_gap = max(0.35, gap)
        a_idm = a_max * (1.0 - (v_ego / v0) ** 4 - (s_star / eff_gap) ** 2)
        a_idm = clamp(a_idm, -self.cfg.emergency_decel, a_max)

        # 检查避免闯入 5.0m 禁区所需的物理最小减速度，逼近时自动切 EMERGENCY 解锁高阶制动力
        safe_margin = max(0.25, gap - (self.cfg.follow_min_gap + 0.35))
        req_dec = (max(0.0, dv) ** 2) / (2.0 * safe_margin) if dv > 0.2 else 0.0
        is_urgent = (gap <= self.cfg.follow_min_gap + 0.55) or (req_dec >= 2.55) or (a_idm <= -2.75)
        mode = "EMERGENCY" if is_urgent else "FOLLOW"

        if v_lead < 0.25 and gap <= s0 + 0.75:
            return 0.0, mode

        # 将连续 IDM 期望加速度平滑转换为速度参考前瞻 (tau_v = 0.65s)，兼具零跳变与精确稳态间距 s*
        v_kin_cap = math.sqrt(max(0.0, v_lead * v_lead + 2.0 * b_comf * max(0.0, gap - s0 * 0.92)))
        v_idm = clamp(v_ego + a_idm * 0.65, 0.0, min(top_v, max(v_lead, v_kin_cap) if gap > s0 else v_kin_cap))
        if gap <= self.cfg.follow_min_gap + 0.45 and v_lead < 0.4:
            v_idm = 0.0
        return v_idm, mode

    # ------------------------------------------------------------------
    # 复用构件 3：路口冲突区时空占用窗口判断 [t_in, t_out]（13 / 17 / 19 / 20 共用）
    # ------------------------------------------------------------------
    def check_conflict_time_window(
        self,
        obs: FrameObservation,
        ego_s: float,
        candidates: Sequence[PerceivedObject],
        max_scan_s: float = 26.0,
        conflict_radius: float = 3.4,
        time_buffer: float = 1.35,
        ignore_same_dir: bool = True,
    ) -> tuple[bool, float]:
        """计算自车与冲突交通参与者进出轨迹交点的占用时间窗 `[t_in, t_out]`：
        若发生时间窗重叠，返回 `(True, 距冲突入口前安全停车距离)`；无重叠则安全放行 `(False, 0.0)`。
        """
        if len(self.path) < 2 or not candidates:
            return False, 0.0

        end_scan_s = min(self.s_table[-1], ego_s + max_scan_s)
        if end_scan_s <= ego_s + 1.0:
            return False, 0.0

        sample_ss: list[float] = []
        sv = ego_s + 2.0
        while sv <= end_scan_s + 1e-3:
            sample_ss.append(min(end_scan_s, sv))
            sv += 1.6
        if not sample_ss:
            return False, 0.0

        sample_pts = [
            (self._spline_ref.query_at_s(s)[:3] if self._spline_ref is not None else point_at_arc_length(self.path, self.s_table, s))
            for s in sample_ss
        ]

        v_ego_eff = max(obs.ego.speed, 2.2)
        earliest_conflict_ds: float | None = None

        for actor in candidates:
            d_now = dist(obs.ego.x, obs.ego.y, actor.x, actor.y)
            if d_now > 44.0 or actor.forward < -3.0:
                continue
            # 排除同向本道前车（交由 IDM 跟驰处理，绝不在丁字路口误当横向冲突急刹！）
            if ignore_same_dir and abs(wrap_pi(actor.yaw - obs.ego.yaw)) < math.radians(38.0):
                ac_proj = project_onto_path(self.path, self.s_table, actor.x, actor.y, self._hint_idx, 5, 70)
                if abs(ac_proj.lat_err) < 2.2:
                    continue

            # 静止障碍若不在本车走廊内直接忽略
            if actor.speed < 0.25:
                ac_proj = project_onto_path(self.path, self.s_table, actor.x, actor.y, self._hint_idx, 5, 70)
                if abs(ac_proj.lat_err) > conflict_radius * 0.75:
                    continue

            # 扫描对手未来 [0, 5.2s] 与本车前方路径点的时空交集
            obs_t_in = float("inf")
            obs_t_out = -1.0
            conf_s_min = float("inf")
            conf_s_max = -1.0

            t_probe = 0.0
            while t_probe <= 5.21:
                px = actor.x + actor.vx * t_probe
                py = actor.y + actor.vy * t_probe
                hit_any = False
                for s_val, (cx, cy, _) in zip(sample_ss, sample_pts):
                    if dist(px, py, cx, cy) <= conflict_radius:
                        hit_any = True
                        if s_val < conf_s_min:
                            conf_s_min = s_val
                        if s_val > conf_s_max:
                            conf_s_max = s_val
                if hit_any:
                    if t_probe < obs_t_in:
                        obs_t_in = t_probe
                    if t_probe > obs_t_out:
                        obs_t_out = t_probe
                t_probe += 0.35

            if obs_t_out < 0.0 or conf_s_min == float("inf"):
                continue

            # 计算自车进入与清空该冲突弧段 [conf_s_min, conf_s_max] 的时间窗
            ds_in = max(0.0, conf_s_min - ego_s - 0.5 * obs.ego.length - 1.0)
            ds_out = max(ds_in + obs.ego.length, conf_s_max - ego_s + 0.5 * obs.ego.length + 1.2)
            if obs.ego.speed < 0.8:
                # 自车静止等待起步：按舒适加速度 a=1.5 m/s^2 估算起步清空冲突点所需时间
                ego_t_in = math.sqrt(2.0 * ds_in / 1.6) if ds_in > 0.1 else 0.0
                ego_t_out = math.sqrt(2.0 * ds_out / 1.45) + 0.35
            else:
                ego_t_in = ds_in / max(obs.ego.speed, 1.8)
                ego_t_out = ds_out / v_ego_eff

            # 时间窗重叠判定
            overlaps = (obs_t_in <= ego_t_out + time_buffer) and (obs_t_out + 0.65 >= ego_t_in)
            if overlaps:
                if earliest_conflict_ds is None or ds_in < earliest_conflict_ds:
                    earliest_conflict_ds = ds_in

        if earliest_conflict_ds is None:
            return False, 0.0

        # 优先锚定在路口停止线前，若已过停止线则锚定在冲突区入口前 1.8m
        if obs.front_to_stop_line is not None and 0.0 <= obs.front_to_stop_line <= earliest_conflict_ds + 3.0:
            stop_d = max(0.0, obs.front_to_stop_line - 1.2)
        else:
            stop_d = max(0.0, earliest_conflict_ds - 1.8)
        return True, stop_d

    def extend_path_to_point(self, pt: Point2D | None, extra_m: float = 2.0) -> None:
        """若目标点位于当前参考线末端更前方，沿末段切向延长参考线，防止投影截断停车目标。"""
        if pt is None or len(self.path) < 2:
            return
        x0, y0 = self.path[-2]
        x1, y1 = self.path[-1]
        seg = math.hypot(x1 - x0, y1 - y0)
        if seg < 1e-4:
            return
        ux, uy = (x1 - x0) / seg, (y1 - y0) / seg
        dx, dy = pt[0] - x1, pt[1] - y1
        fwd = dx * ux + dy * uy
        lat = abs(-dx * uy + dy * ux)
        if fwd > 0.25 and lat <= 2.5:
            ext_len = fwd + max(0.0, extra_m)
            steps = max(2, int(math.ceil(ext_len / 0.8)))
            new_pts = list(self.path)
            for k in range(1, steps + 1):
                d = ext_len * (k / steps)
                new_pts.append((x1 + ux * d, y1 + uy * d))
            self.set_path(new_pts)

    # ------------------------------------------------------------------
    # 复用构件 4：定点停车并锁死 5 秒（02 / 04 / 16 通用）
    # ------------------------------------------------------------------
    def precision_stop_cmd(
        self,
        obs: FrameObservation,
        target_s: float,
        max_approach_speed: float | None = None,
        reason: str = "precision_stop",
    ) -> tuple[PlanCmd, bool]:
        proj = self.project_ego(obs)
        adj_target_s = max(0.0, target_s - self.p("stop_offset_m", 0.0))
        rem_s = adj_target_s - proj.s

        if self._hold_latched and rem_s > 0.45:
            self._hold_latched = False
            self._hold_elapsed = 0.0
            self._hold_completed = False

        if self._hold_completed:
            cmd = self.track_path_cmd(obs, max_speed=0.0, stop_dist=0.0, mode="HOLD", reason=f"{reason}_done")
            cmd.gear = 3
            return cmd, True

        if not self._hold_latched:
            if (abs(rem_s) <= 0.16 and obs.ego.speed < 0.13) or (rem_s < -0.16 and obs.ego.speed < 0.13):
                self._hold_latched = True

        if self._hold_latched:
            if obs.ego.speed < 0.30:
                self._hold_elapsed += obs.dt
            if self._hold_elapsed >= self.cfg.stop_hold_seconds:
                self._hold_completed = True
            cmd = self.track_path_cmd(
                obs, max_speed=0.0, stop_dist=0.0, mode="HOLD", reason=f"{reason}_hold({self._hold_elapsed:.1f}s)"
            )
            cmd.gear = 3
            return cmd, self._hold_completed

        if rem_s < -0.16:
            cmd = self.track_path_cmd(obs, max_speed=0.0, stop_dist=0.0, mode="HOLD", reason=f"{reason}_overshoot_brake")
            return cmd, False

        self._hold_elapsed = 0.0
        cmd = self.track_path_cmd(
            obs,
            max_speed=max_approach_speed,
            stop_dist=max(0.0, rem_s),
            mode="STOP",
            reason=f"{reason}(rem={rem_s:.2f}m)",
        )
        return cmd, False

    # ------------------------------------------------------------------
    # 复用构件 5：红黄灯车头 0~3m 黄金停线判据 + 物理两难区（18 / 19 / 20 / 25）
    # ------------------------------------------------------------------
    def check_signal_stop_distance(self, obs: FrameObservation, turn: str = "straight") -> float | None:
        lt = obs.light
        if not lt.valid:
            return None
        state_map = {
            "straight": (lt.straight, lt.straight_remain),
            "left": (lt.left, lt.left_remain),
            "right": (lt.right, lt.right_remain),
        }
        state, remain_t = state_map.get(turn, (lt.straight, lt.straight_remain))
        if turn == "left" and state == 0 and lt.straight in (1, 2, 3):
            state, remain_t = lt.straight, lt.straight_remain
        front_d = lt.front_to_stop_line
        if front_d is None:
            self._red_zone_must_stop = False
            return None

        if front_d < -0.4:
            self._red_zone_must_stop = False
            return None
        if front_d > 38.0:
            return None

        # 规则防坑：红灯进入 10m 检测区必须停在 0~3m 内完成打卡，即使刚转绿也不抢过线！
        if state == 1 and 0.0 <= front_d <= 10.0:
            self._red_zone_must_stop = True
        if self._red_zone_must_stop and 0.0 <= front_d <= 2.95 and obs.ego.speed < 0.12:
            self._red_zone_must_stop = False

        need_stop = self._red_zone_must_stop
        if state == 1:
            need_stop = True
        elif state == 3:
            # 【修复黄灯两难区反逻辑】按真实舒适制动距离判断：停得在线前就平稳刹停，距线太近且能在黄灯内过线则平顺通过！
            d_phys_stop = obs.ego.speed * 0.18 + (obs.ego.speed ** 2) / max(2.0 * self.cfg.comfort_decel * 1.25, 2.0)
            eta = max(0.0, front_d) / max(obs.ego.speed, 2.0)
            if front_d >= max(1.8, d_phys_stop * 0.85) or (obs.ego.speed < 2.4 and front_d >= 0.7):
                need_stop = True
            elif eta > max(0.8, remain_t - 0.15) and front_d > 2.5:
                need_stop = True
        elif state == 2 and remain_t < self.cfg.yellow_safe_pass_time:
            eta = front_d / max(obs.ego.speed, 1.5)
            d_phys_stop = (obs.ego.speed ** 2) / max(2.0 * self.cfg.comfort_decel, 2.0)
            if eta > remain_t - 0.3 and front_d >= max(3.5, d_phys_stop * 0.75):
                need_stop = True

        if not need_stop:
            return None
        return max(0.0, front_d - self.cfg.red_light_stop_front_gap)


def sim_dt(msg: Any, now: float, prev_wall: float, prev_used: float) -> float:
    """优先用平台仿真时钟 used_time 差分算 dt，防止 TCP 粘包或首帧等待引发微分跳阶。"""
    if prev_used < 0.0:
        return clamp(now - prev_wall, 0.01, 0.04)
    wall_dt = clamp(now - prev_wall, 0.01, 0.20)
    try:
        used = float(getattr(msg.scene_status, "used_time", -1.0))
    except (TypeError, ValueError):
        return wall_dt
    d = used - prev_used
    if 1e-4 < d < 0.5:
        return clamp(d, 0.01, 0.20)
    return clamp(wall_dt, 0.01, 0.05)


def run_single_scenario(scenario_cls: type[BaseScenario], profile: str | None = None) -> int:
    import argparse

    try:
        import metacar  # pyright: ignore[reportMissingImports]
    except ImportError as exc:
        raise RuntimeError(
            "未找到 MetaCar 平台 SDK（metacar 模块）。请在训练平台 Python 环境中运行，或先跑本地离线测试："
            " python3 scenarios_27_tiered/tests/verify_all_levels.py"
        ) from exc

    from .bev_viewer import OptionalBEVViewer

    parser = argparse.ArgumentParser(description=f"运行单一场景：{scenario_cls.SCENARIO_ID} {scenario_cls.SCENARIO_NAME}")
    parser.add_argument("--level", type=int, choices=[1, 2, 3], default=None, help="算法阶梯等级：1=基础易懂 / 2=进阶稳健 / 3=决赛高阶")
    parser.add_argument("--profile", choices=["max_score", "sprint"], default=profile, help="控制速度档位")
    parser.add_argument("--bev", action="store_true", help="开启本地鸟瞰轨迹调试窗口")
    args = parser.parse_args()

    cfg = make_config(level=args.level, profile=args.profile)
    if args.bev:
        cfg.enable_bev = True

    os.makedirs(cfg.log_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(cfg.log_dir, f"s{scenario_cls.SCENARIO_ID}_L{cfg.algo_level}_{ts}.csv")

    label = f"{scenario_cls.SCENARIO_ID} {scenario_cls.SCENARIO_NAME}"
    print(f"[{label}] 等待训练平台连接 | 算法={cfg.summary_tag()} | 档位={cfg.profile}")
    api = metacar.SceneAPI()
    api.connect()
    static = api.get_scene_static_data()

    topology = MapTopology(static)
    perception = StructuredPerception(topology, cfg)
    scenario = scenario_cls(topology, cfg)
    controller = TieredController(cfg)
    viewer = OptionalBEVViewer(enabled=cfg.enable_bev)
    diag = AutoDiagnoser(label)

    prev_t = time.perf_counter()
    prev_used = -1.0
    calibrated_printed = False
    frame_idx = 0

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "frame", "used_t", "dt_ms", "scene", "x", "y", "yaw_deg",
                "ori_x", "ori_y", "pitch", "speed_mps", "acc_lon", "lat_err",
                "mode", "v_target", "thr", "brk", "steer", "gear", "reason",
            ]
        )
        try:
            for msg, _frames in api.main_loop():
                now = time.perf_counter()
                dt = sim_dt(msg, now, prev_t, prev_used)
                prev_t = now
                frame_idx += 1
                try:
                    used_t = float(getattr(msg.scene_status, "used_time", 0.0))
                    if prev_used >= 0.0 and used_t + 0.5 < prev_used:
                        perception.reset()
                        scenario.reset()
                        controller.reset()
                        print("[RESET] 检测到关卡重开，已清空内部状态。")
                    prev_used = used_t

                    obs = perception.update(msg, dt)
                    cmd = scenario.step(msg, obs)
                    vc = controller.compute(obs, cmd, dt, metacar_mod=metacar)
                    api.set_vehicle_control(vc)
                    diag.record(obs, cmd, lon_state=controller.lon_state)

                    if not calibrated_printed and len(scenario.path) >= 2:
                        rx0, ry0 = scenario.path[0]
                        rx1, ry1 = scenario.path[min(5, len(scenario.path) - 1)]
                        route_deg = math.degrees(math.atan2(ry1 - ry0, rx1 - rx0))
                        ego_deg = math.degrees(obs.ego.yaw)
                        diff_deg = math.degrees(wrap_pi(math.radians(ego_deg - route_deg)))
                        print(
                            f"[首帧标定自检] 车头={ego_deg:.1f}°, 路线={route_deg:.1f}°, 夹角差={diff_deg:+.1f}° "
                            f"| 原始ori_x={obs.ego.raw_ori_x:.2f}°, ori_y={obs.ego.raw_ori_y:.2f}°, 有效坡度={obs.ego.pitch_deg:+.1f}°"
                        )
                        calibrated_printed = True

                    if frame_idx % max(1, cfg.log_every) == 0:
                        writer.writerow([
                            frame_idx, f"{obs.used_time:.2f}", f"{dt * 1000.0:.1f}", obs.scene_name,
                            f"{obs.ego.x:.2f}", f"{obs.ego.y:.2f}", f"{math.degrees(obs.ego.yaw):.1f}",
                            f"{obs.ego.raw_ori_x:.2f}", f"{obs.ego.raw_ori_y:.2f}", f"{obs.ego.pitch_deg:.1f}",
                            f"{obs.ego.speed:.2f}", f"{obs.ego.accel_lon:.2f}", f"{cmd.lat_err:.2f}",
                            cmd.mode, f"{cmd.target_speed:.2f}", f"{vc.throttle:.3f}",
                            f"{vc.brake:.3f}", f"{vc.steering:.2f}", int(getattr(vc.gear, "value", vc.gear)), cmd.reason,
                        ])
                    if not viewer.render(obs, scenario.path, cmd, tag=cfg.summary_tag(), topology=topology):
                        print("[BEV] 用户请求退出鸟瞰窗口，已发送刹停指令。")
                        api.set_vehicle_control(metacar.VehicleControl(throttle=0.0, brake=1.0))
                        break
                except Exception:
                    traceback.print_exc()
                    api.set_vehicle_control(metacar.VehicleControl(throttle=0.0, brake=1.0))
        except KeyboardInterrupt:
            print("\n[EXIT] 用户中断运行，已发送刹停保护。")
            try:
                api.set_vehicle_control(metacar.VehicleControl(throttle=0.0, brake=1.0))
            except Exception:
                pass
        finally:
            viewer.close()
            diag.print_report(cfg)
            print(f"[DONE] 运行结束，共 {frame_idx} 帧，日志已保存：{csv_path}")
    return 0
