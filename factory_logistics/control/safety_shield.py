"""零信任安全防护盾（set_vehicle_control 前最后一道独立拦截网，严防三大归零红线与近距物理碰撞）。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

from ..config import LogisticsConfig
from ..perception.geometry import (
    clamp,
    dist,
    obb_corners,
    obb_min_distance,
    obb_overlap,
    point_at_arc_length,
    point_to_segment_dist,
    project_onto_path,
    signed_dist_to_stop_line,
    wrap_pi,
)
from ..perception.world_state import EgoKinematicState, FleetWorldModel
from ..planning.road_graph import RoleIsolatedRoadGraph
from ..protocol.models import VehicleControlCmd
from ..scheduler.task_scheduler import VehicleDirective


@dataclass
class ShieldTriggerEvent:
    sim_time_s: float
    vehicle_id: str
    rule_code: str
    detail: str


class ZeroTrustSafetyShield:
    """不信任上层调度与规划输出，对每帧控制命令执行四项硬物理边界复验：
    1. SIGNAL_MUTEX_ZERO_GUARD: 信号车绝对禁止接近中央路口 6 m 互斥区；
    2. TRUCK_UNAUTHORIZED_MUTEX_GUARD: 未持有 intersection_owner 的运输车严禁越过停止线或进入 6 m 区；
    3. CLOSED_ROAD_ZERO_GUARD: 任何车辆严禁驶入已扫描公开的封闭路段或越过施工围挡；
    4. BOUNDARY_AND_OBB_COLLISION_GUARD: 地图外边界内缩防越界归零 + 前向扫掠 OBB 防碰撞 (-100)。
    """

    def __init__(self, cfg: LogisticsConfig, graph: RoleIsolatedRoadGraph) -> None:
        self.cfg = cfg
        self.graph = graph
        self.triggers: list[ShieldTriggerEvent] = []

    def filter_controls(
        self,
        world: FleetWorldModel,
        raw_controls: Mapping[str, VehicleControlCmd],
        directives: Mapping[str, VehicleDirective],
        blocked_roads: set[str],
        blocked_lanes: set[str],
    ) -> dict[str, VehicleControlCmd]:
        safe_out: dict[str, VehicleControlCmd] = {}
        for vid, cmd in raw_controls.items():
            ego = world.egos.get(vid)
            if ego is None:
                safe_out[vid] = cmd
                continue
            d_obj = directives.get(vid)
            in_narrow = bool(d_obj.in_narrow_corridor) if d_obj is not None else False
            safe_out[vid] = self._verify_single(
                ego,
                cmd,
                world,
                blocked_roads,
                blocked_lanes,
                in_narrow_corridor=in_narrow,
                directive=d_obj,
            )
        return safe_out

    def _log_trigger(self, now_s: float, vid: str, rule_code: str, detail: str) -> None:
        if self.triggers:
            last = self.triggers[-1]
            if last.vehicle_id == vid and last.rule_code == rule_code and (now_s - last.sim_time_s) < 1.0:
                return
        self.triggers.append(ShieldTriggerEvent(sim_time_s=now_s, vehicle_id=vid, rule_code=rule_code, detail=detail))

    @staticmethod
    def _emergency_halt(
        orig: VehicleControlCmd,
        tag: str,
        ego: EgoKinematicState,
        brake_level: float = 0.60,
        *,
        hard_zeroing: bool = False,
    ) -> VehicleControlCmd:
        # 按实测车型满刹增益（信号车 ~7.45m/s²、卡车 ~5.10m/s²）与实时减速度反馈动态限幅，严防常规护盾触发 >5.0m/s² 急刹扣分 (-20)
        v_abs = abs(ego.speed_mps)
        if v_abs <= 0.22:
            eff_brk = 1.0
        else:
            full_brk_mps2 = 5.10 if ego.profile.is_truck else 7.45
            target_decel = (4.85 if v_abs <= 5.5 else 4.65) if hard_zeroing else 4.20
            min_cap = 0.62 if ego.profile.is_truck else 0.44
            max_cap = (0.95 if ego.profile.is_truck else (0.78 if v_abs <= 5.5 else 0.65)) if hard_zeroing else (
                0.80 if ego.profile.is_truck else 0.56
            )
            safe_max_brk = clamp((target_decel - 0.025 * v_abs) / full_brk_mps2, min_cap, max_cap)
            if not hard_zeroing and ego.accel_mps2 < -4.05:
                safe_max_brk = max(0.24, safe_max_brk - (-4.05 - ego.accel_mps2) * 0.14)
            eff_brk = min(safe_max_brk, clamp(brake_level, 0.35, safe_max_brk))
        return VehicleControlCmd(
            throttle=0.0,
            brake=eff_brk,
            steering=orig.steering,
            gear=3 if v_abs <= 0.06 else orig.gear,
            left_blinker_on=orig.left_blinker_on,
            right_blinker_on=orig.right_blinker_on,
            hazard_lights_on=True,
            reason=f"{orig.reason}|{tag}" if orig.reason else tag,
        )

    def _verify_single(
        self,
        ego: EgoKinematicState,
        cmd: VehicleControlCmd,
        world: FleetWorldModel,
        blocked_roads: set[str],
        blocked_lanes: set[str],
        *,
        in_narrow_corridor: bool,
        directive: VehicleDirective | None = None,
    ) -> VehicleControlCmd:
        gear_dir = -1.0 if cmd.gear == 2 else 1.0
        v_signed = ego.speed_mps
        v_along = max(0.0, v_signed * gear_dir)
        # 采用匹配 MetaCar 实景运输车制动减速度 (~2.65 m/s^2) 的保守制动距离包络，防止 8.5m 短进口道晚刹越线
        real_decel = 2.65 if ego.role == "truck" else min(3.55, self.cfg.shield_emergency_decel_mps2)
        stop_dist_need = (v_along * v_along) / (2.0 * max(1.5, real_decel))
        mc = self.graph.mutex_center
        m_rad = self.graph.mutex_radius_m

        # ------------------------------------------------------------------
        # 规则 1：信号车中央互斥区零容忍空气墙（进入即整局 0 分！）
        # ------------------------------------------------------------------
        if ego.role != "truck":
            for arm in world.static_data.junction_arms:
                ln = self.graph.lanes.get(arm.inbound_lane_id)
                if ln is None or arm.stop_line is None or arm.stop_line_center is None or gear_dir < 0:
                    continue
                (sx1, sy1), (sx2, sy2) = arm.stop_line
                sl_c = arm.stop_line_center
                nx_a, ny_a = -math.sin(ln.end_yaw), math.cos(ln.end_yaw)
                lat_to_arm = abs((ego.front_xy[0] - sl_c[0]) * nx_a + (ego.front_xy[1] - sl_c[1]) * ny_a)
                half_span = max(0.5 * ln.width, 0.5 * dist(sx1, sy1, sx2, sy2))
                if (
                    lat_to_arm <= half_span + 0.85
                    and abs(wrap_pi(ego.pose.yaw - ln.end_yaw)) < math.radians(40.0)
                    and point_to_segment_dist(ego.front_xy[0], ego.front_xy[1], sx1, sy1, sx2, sy2) <= max(9.0, stop_dist_need + 3.0)
                ):
                    d_sl = signed_dist_to_stop_line(ego.front_xy[0], ego.front_xy[1], arm.stop_line, ln.end_yaw)
                    if -0.8 <= d_sl <= stop_dist_need + 2.5:
                        self._log_trigger(world.sim_time_s, ego.vehicle_id, "SHIELD_SIGNAL_MUTEX", f"arm_sl={d_sl:.2f}m")
                        return self._emergency_halt(cmd, "SHIELD_SIGNAL_MUTEX", ego, 1.0, hard_zeroing=(d_sl <= 2.2))

            if mc is not None:
                d_mc = dist(ego.center_xy[0], ego.center_xy[1], mc[0], mc[1])
                ang_to_mc = math.atan2(mc[1] - ego.center_xy[1], mc[0] - ego.center_xy[0])
                move_yaw = wrap_pi(ego.pose.yaw + (math.pi if gear_dir < 0 else 0.0))
                closing = math.cos(wrap_pi(ang_to_mc - move_yaw))
                guard_r = max(self.cfg.signal_car_mutex_ban_radius_m, m_rad + ego.profile.half_length + 1.5)
                if closing > 0.30 and d_mc <= guard_r + closing * stop_dist_need:
                    self._log_trigger(world.sim_time_s, ego.vehicle_id, "SHIELD_SIGNAL_MUTEX", f"d_mc={d_mc:.2f}m")
                    return self._emergency_halt(cmd, "SHIELD_SIGNAL_MUTEX", ego, 1.0, hard_zeroing=(d_mc <= guard_r + 1.8))

        # ------------------------------------------------------------------
        # 规则 2：未授权运输车中央互斥区 & 停止线硬门禁（有限线段距离校验，绝不跨图误锁！）
        # ------------------------------------------------------------------
        if ego.role == "truck" and world.task_state.intersection_owner != ego.vehicle_id:
            if mc is not None:
                d_mc = dist(ego.center_xy[0], ego.center_xy[1], mc[0], mc[1])
                ang_to_mc = math.atan2(mc[1] - ego.center_xy[1], mc[0] - ego.center_xy[0])
                move_yaw = wrap_pi(ego.pose.yaw + (math.pi if gear_dir < 0 else 0.0))
                closing = math.cos(wrap_pi(ang_to_mc - move_yaw))
                min_safe_r = m_rad + ego.profile.half_length + 0.90
                if closing > 0.25 and d_mc <= min_safe_r + closing * stop_dist_need:
                    brk = 1.0 if d_mc <= min_safe_r + 0.6 else 0.78
                    self._log_trigger(world.sim_time_s, ego.vehicle_id, "SHIELD_UNAUTH_MUTEX", f"d_mc={d_mc:.2f}m")
                    return self._emergency_halt(cmd, "SHIELD_UNAUTH_MUTEX", ego, brk, hard_zeroing=(d_mc <= min_safe_r + 1.2))

            for arm in world.static_data.junction_arms:
                ln = self.graph.lanes.get(arm.inbound_lane_id)
                if ln is None or arm.stop_line is None or arm.stop_line_center is None or gear_dir < 0:
                    continue
                (sx1, sy1), (sx2, sy2) = arm.stop_line
                sl_c = arm.stop_line_center
                nx_a, ny_a = -math.sin(ln.end_yaw), math.cos(ln.end_yaw)
                lat_to_arm = abs((ego.front_xy[0] - sl_c[0]) * nx_a + (ego.front_xy[1] - sl_c[1]) * ny_a)
                half_span = max(0.5 * ln.width, 0.5 * dist(sx1, sy1, sx2, sy2))
                if (
                    lat_to_arm <= half_span + 0.85
                    and abs(wrap_pi(ego.pose.yaw - ln.end_yaw)) < math.radians(38.0)
                    and point_to_segment_dist(ego.front_xy[0], ego.front_xy[1], sx1, sy1, sx2, sy2) <= max(10.0, stop_dist_need + 2.2)
                ):
                    d_sl = signed_dist_to_stop_line(ego.front_xy[0], ego.front_xy[1], arm.stop_line, ln.end_yaw)
                    if -0.8 <= d_sl <= stop_dist_need + 1.15 and (v_along > 0.05 or cmd.throttle > 0.0):
                        brk = 1.0 if d_sl <= 1.25 else 0.82
                        self._log_trigger(world.sim_time_s, ego.vehicle_id, "SHIELD_STOPLINE_LOCK", f"d_sl={d_sl:.2f}m")
                        return self._emergency_halt(cmd, "SHIELD_STOPLINE_LOCK", ego, brk, hard_zeroing=(d_sl <= 1.5))

        # ------------------------------------------------------------------
        # 规则 2b：红/黄灯停止线兜底防越线拦截 (-50/次)
        # ------------------------------------------------------------------
        if gear_dir > 0 and (v_along > 0.06 or cmd.throttle > 0.0):
            cur_ln = self.graph.find_nearest_lane(
                ego.center_xy[0],
                ego.center_xy[1],
                ego.pose.yaw,
                role=ego.role,
                allow_opposite_fallback=False,
            )
            if cur_ln is not None:
                sig = world.traffic_signal_for_road(cur_ln.road_id)
                if sig is not None and sig.color in ("red", "yellow"):
                    road_obj = next((r for r in world.static_data.roads if r.road_id == cur_ln.road_id), None)
                    sl_pair: tuple[tuple[float, float], tuple[float, float]] | None = None
                    sl_yaw = cur_ln.end_yaw
                    if road_obj is not None and len(road_obj.stop_line) >= 1:
                        p0, p1 = road_obj.stop_line[0], road_obj.stop_line[-1]
                        cand_c = (0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]))
                        pr_sl = project_onto_path(cur_ln.centerline, cur_ln.s_table, cand_c[0], cand_c[1])
                        if not (cur_ln.length_m >= 8.0 and pr_sl.s < min(4.0, 0.35 * cur_ln.length_m)):
                            sl_pair = (p0, p1)
                            sl_yaw = pr_sl.path_yaw
                    if sl_pair is not None:
                        if point_to_segment_dist(ego.front_xy[0], ego.front_xy[1], sl_pair[0][0], sl_pair[0][1], sl_pair[1][0], sl_pair[1][1]) <= 6.5:
                            d_sl = signed_dist_to_stop_line(ego.front_xy[0], ego.front_xy[1], sl_pair, sl_yaw)
                        else:
                            d_sl = 999.0
                    else:
                        end_p = cur_ln.centerline[-1]
                        d_sl = signed_dist_to_stop_line(ego.front_xy[0], ego.front_xy[1], (end_p, end_p), cur_ln.end_yaw)
                    min_light_d = -1.20 if v_along <= 2.5 else 0.05
                    if min_light_d <= d_sl <= min(22.0, stop_dist_need + 1.15):
                        self._log_trigger(world.sim_time_s, ego.vehicle_id, "SHIELD_RED_LIGHT", f"{sig.color}:d_sl={d_sl:.2f}m")
                        return self._emergency_halt(cmd, f"SHIELD_LIGHT({sig.color})", ego, 0.76, hard_zeroing=(d_sl <= 1.0))

        # ------------------------------------------------------------------
        # 规则 3：东段封闭道路与施工围挡硬空气墙（穿越封闭道路即 0 分！）
        # ------------------------------------------------------------------
        move_yaw = wrap_pi(ego.pose.yaw + (math.pi if gear_dir < 0 else 0.0))
        probe_d = max(1.8, stop_dist_need + 1.6)
        tip_x = ego.center_xy[0] + math.cos(move_yaw) * (ego.profile.half_length + probe_d * 0.65)
        tip_y = ego.center_xy[1] + math.sin(move_yaw) * (ego.profile.half_length + probe_d * 0.65)

        if blocked_roads or blocked_lanes:
            for lid, ln in self.graph.lanes.items():
                if ln.road_id not in blocked_roads and lid not in blocked_lanes:
                    continue
                proj_tip = project_onto_path(ln.centerline, ln.s_table, tip_x, tip_y)
                d_tip_to_closed = dist(tip_x, tip_y, proj_tip.proj_x, proj_tip.proj_y)
                heading_into_closed = abs(wrap_pi(move_yaw - proj_tip.path_yaw)) <= math.radians(32.0)
                if heading_into_closed and d_tip_to_closed <= 0.5 * ln.width + 0.25 and 0.8 <= proj_tip.s <= ln.length_m - 0.5:
                    proj_now = project_onto_path(ln.centerline, ln.s_table, ego.center_xy[0], ego.center_xy[1])
                    d_now_to_closed = dist(ego.center_xy[0], ego.center_xy[1], proj_now.proj_x, proj_now.proj_y)
                    if d_tip_to_closed <= d_now_to_closed + 0.15 and (v_along > 0.05 or cmd.throttle > 0.0):
                        close_zero = d_now_to_closed <= 0.5 * ln.width + 1.2
                        brk = 1.0 if close_zero else 0.60
                        self._log_trigger(world.sim_time_s, ego.vehicle_id, "SHIELD_CLOSED_ROAD", f"lane={lid}")
                        return self._emergency_halt(cmd, "SHIELD_CLOSED_ROAD", ego, brk, hard_zeroing=close_zero)

        # ------------------------------------------------------------------
        # 规则 4：场景外边界防越界 (>1.0m 达 1.0s 归零) + 前向扫掠 OBB 防物理碰撞 (-100)
        # ------------------------------------------------------------------
        bounds = world.static_data.map_bounds
        if bounds is not None:
            min_x, max_x, min_y, max_y = bounds
            vx_m = math.cos(move_yaw)
            vy_m = math.sin(move_yaw)
            margin_b = 0.85 + stop_dist_need
            out_x = (ego.center_xy[0] <= min_x + margin_b and vx_m < -0.15) or (
                ego.center_xy[0] >= max_x - margin_b and vx_m > 0.15
            )
            out_y = (ego.center_xy[1] <= min_y + margin_b and vy_m < -0.15) or (
                ego.center_xy[1] >= max_y - margin_b and vy_m > 0.15
            )
            if (out_x or out_y) and (v_along > 0.05 or cmd.throttle > 0.0):
                self._log_trigger(world.sim_time_s, ego.vehicle_id, "SHIELD_MAP_BOUNDARY", f"xy={ego.center_xy}")
                return self._emergency_halt(cmd, "SHIELD_MAP_BOUNDARY", ego, 1.0, hard_zeroing=True)

        if v_along > 0.08 or cmd.throttle > 0.02:
            # 1) 近时域 (0.28s, 0.60s, 0.95s) 按实时转向角扫掠；2) 高速时沿规划参考线扩展至制动距离时域 (<=2.30s)，既避免弯道误刹路侧墙体，又确保 34km/h 遇无路可绕锥桶提前 16m 平顺刹停！
            delta_est = (cmd.steering / max(0.01, 1.0)) * ego.profile.max_steer_rad
            v_probe = max(v_along, 0.9 if cmd.throttle > 0.05 else 0.0)
            static_pad_l = 0.04 if in_narrow_corridor else 0.08
            static_pad_w = 0.03  # 紧贴真实车宽，根除 3.5m 车道正常直行误触平行路缘/中分带死锁！
            ego_now_static_box = obb_corners(
                ego.center_xy[0],
                ego.center_xy[1],
                ego.pose.yaw,
                ego.profile.length + 2.0 * static_pad_l,
                ego.profile.width + 2.0 * static_pad_w,
            )

            probe_poses: list[tuple[float, float, float, float]] = []
            for t_step in (0.28, 0.60, 0.95):
                step_d = v_probe * t_step * gear_dir
                dyaw = (step_d / ego.profile.wheelbase) * math.tan(delta_est)
                p_yaw = wrap_pi(ego.pose.yaw + dyaw)
                mid_yaw = wrap_pi(ego.pose.yaw + 0.5 * dyaw)
                px = ego.center_xy[0] + step_d * math.cos(mid_yaw)
                py = ego.center_xy[1] + step_d * math.sin(mid_yaw)
                probe_poses.append((t_step, px, py, p_yaw))

            if (
                gear_dir > 0
                and v_along > 3.4
                and directive is not None
                and len(directive.path) >= 2
                and len(directive.s_table) == len(directive.path)
            ):
                pr_now = project_onto_path(directive.path, directive.s_table, ego.center_xy[0], ego.center_xy[1])
                t_stop_h = clamp(v_along / 2.85 + 0.35, 1.25, 2.30)
                for t_ext in (1.35, 1.80, t_stop_h):
                    if t_ext > t_stop_h + 1e-3:
                        continue
                    s_q = pr_now.s + v_along * t_ext
                    if s_q <= directive.s_table[-1] - 0.3:
                        qx, qy, qyaw = point_at_arc_length(directive.path, directive.s_table, s_q)
                        probe_poses.append((t_ext, qx, qy, qyaw))

            ego_raw_now = ego.corners
            for t_step, px, py, p_yaw in probe_poses:
                ego_static_box = obb_corners(
                    px,
                    py,
                    p_yaw,
                    ego.profile.length + 2.0 * static_pad_l,
                    ego.profile.width + 2.0 * static_pad_w,
                )
                ego_raw_fut = obb_corners(
                    px,
                    py,
                    p_yaw,
                    ego.profile.length,
                    ego.profile.width,
                )
                bumper_shift = (ego.profile.half_length - 0.35) * gear_dir
                leading_bumper_box = obb_corners(
                    px + math.cos(p_yaw) * bumper_shift,
                    py + math.sin(p_yaw) * bumper_shift,
                    p_yaw,
                    0.75,
                    ego.profile.width,
                )
                ego_dyn_box = obb_corners(
                    px,
                    py,
                    p_yaw,
                    ego.profile.length + 0.50,
                    ego.profile.width + 0.32,
                )

                # 4a) 检查自车队友防互撞
                for oid, other in world.egos.items():
                    if oid == ego.vehicle_id:
                        continue
                    if dist(px, py, other.center_xy[0], other.center_xy[1]) > 18.0:
                        continue
                    now_d = dist(ego.center_xy[0], ego.center_xy[1], other.center_xy[0], other.center_xy[1])
                    approaching_now = dist(px, py, other.center_xy[0], other.center_xy[1]) < now_d - 0.04
                    hit_curr = approaching_now and obb_overlap(ego_dyn_box, other.corners)

                    hit_pred = False
                    if not hit_curr and abs(other.speed_mps) > 0.20 and t_step <= 1.05:
                        ox_p = other.center_xy[0] + math.cos(other.pose.yaw) * other.speed_mps * t_step
                        oy_p = other.center_xy[1] + math.sin(other.pose.yaw) * other.speed_mps * t_step
                        approaching_pred = dist(px, py, ox_p, oy_p) < now_d - 0.04
                        should_yield_sym = (t_step <= 0.32) or (ego.role != "truck" and other.role == "truck") or (
                            ego.role == other.role and ego.vehicle_id > oid
                        )
                        if approaching_pred and should_yield_sym:
                            other_pred_box = obb_corners(
                                ox_p,
                                oy_p,
                                other.pose.yaw,
                                other.profile.length + 0.35,
                                other.profile.width + 0.25,
                            )
                            hit_pred = obb_overlap(ego_dyn_box, other_pred_box)

                    if hit_curr or hit_pred:
                        brk = 0.95 if t_step <= 0.35 else 0.62
                        self._log_trigger(world.sim_time_s, ego.vehicle_id, "SHIELD_EGO_COLLISION", f"vs={oid}")
                        return self._emergency_halt(cmd, f"SHIELD_EGO({oid})", ego, brk, hard_zeroing=(t_step <= 0.35))

                # 4b) 检查静态锥桶/围挡与动态社会车/行人（当前与未来包络采用完全一致膨胀尺寸对比，杜绝平行路缘伪触发！）
                for ob in world.obstacles.values():
                    if dist(px, py, ob.x, ob.y) > 15.0:
                        continue
                    if ob.is_closure_fence:
                        fence_box = ob.corners(pad_l=0.45, pad_w=0.45)
                        if obb_overlap(ego_dyn_box, fence_box):
                            self._log_trigger(world.sim_time_s, ego.vehicle_id, "SHIELD_FENCE", ob.object_id)
                            return self._emergency_halt(cmd, f"SHIELD_FENCE({ob.object_id})", ego, 1.0, hard_zeroing=(t_step <= 0.65))
                    elif ob.is_static:
                        ob_box = ob.corners(pad_l=0.02, pad_w=0.02)
                        ob_raw_box = ob.corners(pad_l=0.0, pad_w=0.0)
                        d_now_ob = obb_min_distance(ego_now_static_box, ob_box)
                        d_fut_ob = obb_min_distance(ego_static_box, ob_box)
                        d_raw_now = obb_min_distance(ego_raw_now, ob_raw_box)
                        d_raw_fut = obb_min_distance(ego_raw_fut, ob_raw_box)
                        closing_clearance = (d_fut_ob < d_now_ob - 0.015) or (d_raw_fut < d_raw_now - 0.012)
                        head_on_contact = (d_raw_now <= 1e-4) and obb_overlap(leading_bumper_box, ob_raw_box)
                        approaching_ob = closing_clearance or head_on_contact
                        if approaching_ob and obb_overlap(ego_static_box, ob_box):
                            brk = 0.90 if t_step <= 0.45 else 0.62
                            self._log_trigger(world.sim_time_s, ego.vehicle_id, "SHIELD_STATIC_OBS", ob.object_id)
                            return self._emergency_halt(cmd, f"SHIELD_OBS({ob.object_id})", ego, brk, hard_zeroing=(t_step <= 0.35))
                    elif t_step <= 1.15:
                        ox, oy, oyaw = ob.predict_pose(t_step)
                        pad_ped = 0.65 if "ped" in ob.category else 0.15
                        ob_pred_box = obb_corners(ox, oy, oyaw, ob.length + pad_ped, ob.width + pad_ped)
                        approaching_dyn = dist(px, py, ox, oy) < dist(ego.center_xy[0], ego.center_xy[1], ob.x, ob.y) - 0.04
                        if approaching_dyn and obb_overlap(ego_dyn_box, ob_pred_box):
                            brk = 0.95 if t_step <= 0.50 else 0.62
                            self._log_trigger(world.sim_time_s, ego.vehicle_id, "SHIELD_DYN_OBS", ob.object_id)
                            return self._emergency_halt(cmd, f"SHIELD_DYN({ob.object_id})", ego, brk, hard_zeroing=(t_step <= 0.35))

        return cmd
