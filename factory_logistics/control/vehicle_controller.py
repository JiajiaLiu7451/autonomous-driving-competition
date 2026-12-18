"""异构底盘横纵向平顺控制器（按单车轴距/宽度自适应 LQR + 曲率前馈 + 四角实线护栏 + ||a||<=3.7m/s² 加速度平滑）。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from ..config import LogisticsConfig, VehicleProfile
from ..perception.geometry import (
    clamp,
    dist,
    point_at_arc_length,
    point_to_polyline_dist,
    project_onto_path,
    signed_curvature,
    wrap_pi,
)
from ..perception.world_state import EgoKinematicState
from ..planning.road_graph import FORBIDDEN_LINES, GraphLaneNode, RoleIsolatedRoadGraph
from ..protocol.models import Point2D, VehicleControlCmd
from ..scheduler.task_scheduler import VehicleDirective

_LQR_CACHE: dict[tuple[int, int, int], tuple[float, float]] = {}


def _solve_lqr_gains(speed_mps: float, wheelbase: float, dt: float = 0.05) -> tuple[float, float]:
    """按车辆轴距、实时车速与真实控制采样周期 dt 在线求解 2x2 离散时间 Riccati 最优反馈增益 (k_lat, k_yaw)。"""
    v_bin = int(round(clamp(abs(speed_mps), 0.5, 16.0) * 2.0))
    wb_bin = int(round(clamp(wheelbase, 1.8, 6.0) * 10.0))
    dt_bin = int(round(clamp(dt, 0.02, 0.25) * 100.0))
    key = (v_bin, wb_bin, dt_bin)
    cached = _LQR_CACHE.get(key)
    if cached is not None:
        return cached

    v = max(0.5, v_bin * 0.5)
    L = max(1.5, wb_bin * 0.1)
    h = max(0.02, dt_bin * 0.01)
    a01 = v * h
    b0 = 0.5 * (v * v) * (h * h) / L
    b1 = (v * h) / L
    q_lat = 2.65
    q_yaw = 4.80
    # 随车速平方及长采样周期 (多车 TCP 7~10Hz, dt~0.13s) 自适应增大控制阻尼权重，根除离散过增益乒乓振荡
    r_eff = 1.30 * (1.0 + 0.038 * v * v + 4.8 * max(0.0, h - 0.05))

    p00, p01, p11 = q_lat, 0.0, q_yaw
    for _ in range(36):
        apa00 = p00
        apa01 = p00 * a01 + p01
        apa11 = a01 * (p00 * a01 + 2.0 * p01) + p11
        pb0 = p00 * b0 + p01 * b1
        pb1 = p01 * b0 + p11 * b1
        atpb0 = pb0
        atpb1 = a01 * pb0 + pb1
        inv_d = 1.0 / max(r_eff + b0 * pb0 + b1 * pb1, 1e-9)
        p00 = q_lat + apa00 - (atpb0 * atpb0) * inv_d
        p01 = apa01 - (atpb0 * atpb1) * inv_d
        p11 = q_yaw + apa11 - (atpb1 * atpb1) * inv_d

    pb0 = p00 * b0 + p01 * b1
    pb1 = p01 * b0 + p11 * b1
    atpb0 = pb0
    atpb1 = a01 * pb0 + pb1
    inv_d = 1.0 / max(r_eff + b0 * pb0 + b1 * pb1, 1e-9)
    res = (atpb0 * inv_d, atpb1 * inv_d)
    _LQR_CACHE[key] = res
    return res


@dataclass
class _CtrlState:
    prev_steer: float = 0.0
    prev_acc_cmd: float = 0.0
    vel_integ: float = 0.0
    active_gear: int = 1
    stuck_accum_s: float = 0.0
    unwedge_phase: int = 0  # 0=正常, 1=挂倒挡向车道中心倒退脱困, 2=脱困完成驻车换回前进挡
    unwedge_timer_s: float = 0.0
    unwedge_cooldown_s: float = 0.0
    unwedge_origin_xy: Point2D = (0.0, 0.0)


class SingleVehicleController:
    """单辆受控车的横纵向解耦平顺控制器（同时支持 2.5m 宽长轴距运输卡车与灵活信号车）。"""

    def __init__(self, profile: VehicleProfile, cfg: LogisticsConfig, steer_sign: float = 1.0) -> None:
        self.profile = profile
        self.cfg = cfg
        self.steer_sign = steer_sign
        self._st = _CtrlState()

    def reset(self) -> None:
        self._st = _CtrlState()

    def _step_unwedge_recovery(
        self,
        ego: EgoKinematicState,
        graph: RoleIsolatedRoadGraph,
        dt: float,
    ) -> VehicleControlCmd:
        """L4 物理顶死倒车脱困状态机：沿最近顺向车道中心线反向纯跟踪倒退 2.0m 回中，根除路缘/墙角顶死 440s 死锁。"""
        self._st.unwedge_timer_s = max(0.0, self._st.unwedge_timer_s - dt)
        backed_m = dist(ego.center_xy[0], ego.center_xy[1], self._st.unwedge_origin_xy[0], self._st.unwedge_origin_xy[1])

        if self._st.unwedge_phase == 1:
            if self._st.unwedge_timer_s <= 0.0 or backed_m >= 2.15:
                self._st.unwedge_phase = 2
                self._st.unwedge_timer_s = 0.36
            else:
                # 先平顺刹停再挂入倒挡 (gear=2)
                if self._st.active_gear != 2:
                    if abs(ego.speed_mps) > 0.08:
                        brk = clamp(abs(ego.speed_mps) * 0.35 + 0.18, 0.18, self._role_safe_brake_cap(abs(ego.speed_mps), ego.accel_mps2))
                        return VehicleControlCmd(
                            throttle=0.0,
                            brake=brk,
                            steering=0.0,
                            gear=self._st.active_gear,
                            hazard_lights_on=True,
                            reason="unwedge_pre_reverse_brake",
                        )
                    self._st.active_gear = 2
                    self._st.vel_integ = 0.0
                    self._st.prev_acc_cmd = 0.0

                cur_ln = graph.find_nearest_lane(
                    ego.center_xy[0],
                    ego.center_xy[1],
                    ego.pose.yaw,
                    role=ego.role,
                    allow_opposite_fallback=False,
                )
                delta = 0.0
                if cur_ln is not None and len(cur_ln.centerline) >= 2:
                    rx, ry = ego.rear_xy
                    pr = project_onto_path(cur_ln.centerline, cur_ln.s_table, rx, ry)
                    s_back = max(0.0, pr.s - 3.0)
                    tx, ty, tan_yaw = point_at_arc_length(cur_ln.centerline, cur_ln.s_table, s_back)
                    # 若已在路段起点 s≈0，沿车道反向切线延伸 3.0m 作为倒退对中锚点
                    if pr.s < 1.2:
                        tx = pr.proj_x - 3.0 * math.cos(tan_yaw)
                        ty = pr.proj_y - 3.0 * math.sin(tan_yaw)
                    rev_heading = wrap_pi(ego.pose.yaw + math.pi)
                    alpha_rev = wrap_pi(math.atan2(ty - ry, tx - rx) - rev_heading)
                    eff_ld = max(1.4, dist(rx, ry, tx, ty))
                    delta_pp = -math.atan2(2.0 * self.profile.wheelbase * math.sin(alpha_rev), eff_ld)
                    e_psi = wrap_pi(rev_heading - wrap_pi(tan_yaw + math.pi))
                    delta = 0.80 * delta_pp + 0.20 * e_psi

                raw_norm = clamp((delta / self.profile.max_steer_rad) * self.steer_sign, -0.85, 0.85)
                max_rate = 3.6 * dt
                st_cmd = clamp(raw_norm, self._st.prev_steer - max_rate, self._st.prev_steer + max_rate)
                self._st.prev_steer = st_cmd
                v_rev = max(0.0, -ego.speed_mps)
                thr = 0.34 if v_rev < 1.05 else 0.0
                brk = 0.0 if v_rev <= 1.25 else 0.16
                return VehicleControlCmd(
                    throttle=thr,
                    brake=brk,
                    steering=st_cmd,
                    gear=2,
                    hazard_lights_on=True,
                    reason=f"unwedge_reverse({backed_m:.2f}m)",
                )

        # Phase 2: 倒退到位后平顺驻停并切回 DRIVE
        if abs(ego.speed_mps) > 0.08 or self._st.unwedge_timer_s > 0.0:
            brk = 1.0 if abs(ego.speed_mps) <= 0.14 else clamp(
                abs(ego.speed_mps) * 0.38 + 0.20,
                0.20,
                self._role_safe_brake_cap(abs(ego.speed_mps), ego.accel_mps2),
            )
            return VehicleControlCmd(
                throttle=0.0,
                brake=brk,
                steering=0.0,
                gear=self._st.active_gear,
                hazard_lights_on=True,
                reason="unwedge_post_reverse_hold",
            )

        self._st.unwedge_phase = 0
        self._st.active_gear = 1
        self._st.prev_steer = 0.0
        self._st.vel_integ = 0.0
        self._st.prev_acc_cmd = 0.0
        self._st.unwedge_cooldown_s = 6.5
        return VehicleControlCmd(
            throttle=0.16,
            brake=0.0,
            steering=0.0,
            gear=1,
            reason="unwedge_resume_drive",
        )

    def compute_control(
        self,
        ego: EgoKinematicState,
        directive: VehicleDirective,
        graph: RoleIsolatedRoadGraph,
        dt: float,
    ) -> VehicleControlCmd:
        eff_dt = clamp(dt, 0.01, 0.25)
        if self._st.unwedge_cooldown_s > 0.0:
            self._st.unwedge_cooldown_s = max(0.0, self._st.unwedge_cooldown_s - eff_dt)

        # 若正处于底层物理顶死倒车脱困周期（且上层未下达立即 HOLD），优先走完 2.0m 倒车回中闭环
        if self._st.unwedge_phase in (1, 2):
            if directive.mode == "HOLD":
                self._st.unwedge_phase = 0
                self._st.stuck_accum_s = 0.0
            else:
                return self._step_unwedge_recovery(ego, graph, eff_dt)

        # 仅当车速已降至 <= 0.14 m/s 时才直接锁死满刹 P 挡；高速收到 HOLD 时走下方 Jerk/减速度限幅平顺刹停，杜绝 >5m/s² 扣分！
        if (
            directive.mode == "HOLD"
            or (directive.stop_dist_m is not None and directive.stop_dist_m <= 0.12)
        ) and abs(ego.speed_mps) <= 0.14:
            self._st.vel_integ = 0.0
            self._st.prev_acc_cmd = 0.0
            self._st.active_gear = 3
            return VehicleControlCmd(
                throttle=0.0,
                brake=1.0,
                steering=self._st.prev_steer * 0.5,
                gear=3,
                reason=directive.reason or "hold_standstill",
            )

        desired_gear = directive.gear if directive.gear in (1, 2, 3) else 1
        # 换向保护：前进 <-> 倒车切换前必须先平顺刹停至 |v| <= 0.08 m/s，杜绝带速挂倒挡冲击 (>5 m/s²)
        if desired_gear in (1, 2) and self._st.active_gear in (1, 2) and desired_gear != self._st.active_gear:
            if abs(ego.speed_mps) > 0.08:
                role_shift_cap = self._role_safe_brake_cap(abs(ego.speed_mps), ego.accel_mps2)
                brk = clamp(abs(ego.speed_mps) * 0.36 + 0.16, 0.18, role_shift_cap)
                return VehicleControlCmd(
                    throttle=0.0,
                    brake=brk,
                    steering=self._st.prev_steer,
                    gear=self._st.active_gear,
                    reason=f"gear_shift_brake|{directive.reason}",
                )
            self._st.active_gear = desired_gear
            self._st.vel_integ = 0.0
            self._st.prev_acc_cmd = 0.0
        elif desired_gear in (1, 2):
            self._st.active_gear = desired_gear

        pts = directive.path
        s_tab = directive.s_table
        if len(pts) < 2 or not s_tab:
            # 退化短路径下严禁开环猛踩 0.68 刹车；且带速滑行刹停期间必须继续跟踪当前顺向车道中心线与实线护栏，杜绝弯中回正方向斜穿双黄线！
            _, brk_smooth = self._compute_longitudinal_pedals(
                ego,
                0.0,
                directive.speed_ceiling_mps,
                directive.stop_dist_m,
                0.0,
                self._st.active_gear,
                eff_dt,
            )
            if abs(ego.speed_mps) > 0.14:
                cur_ln = graph.find_nearest_lane(
                    ego.center_xy[0],
                    ego.center_xy[1],
                    ego.pose.yaw,
                    role=ego.role,
                    allow_opposite_fallback=False,
                )
                if cur_ln is not None and len(cur_ln.centerline) >= 2:
                    steer_hold = self._compute_lateral_steering(
                        ego,
                        directive,
                        cur_ln.centerline,
                        cur_ln.s_table,
                        graph,
                        eff_dt,
                    )
                else:
                    max_rate = 2.8 * eff_dt
                    steer_hold = clamp(0.0, self._st.prev_steer - max_rate, self._st.prev_steer + max_rate)
                    self._st.prev_steer = steer_hold
            else:
                max_rate = 2.8 * eff_dt
                steer_hold = clamp(0.0, self._st.prev_steer - max_rate, self._st.prev_steer + max_rate)
                self._st.prev_steer = steer_hold
            return VehicleControlCmd(
                throttle=0.0,
                brake=1.0 if abs(ego.speed_mps) <= 0.14 else brk_smooth,
                steering=steer_hold,
                gear=3 if abs(ego.speed_mps) <= 0.14 else self._st.active_gear,
                reason=directive.reason or "hold_short_path",
            )

        # 1) 前瞻弯道曲率距离斜坡限速：提前 26m 平顺降速，并保持弯道低速直至车身完全出弯，杜绝弯中给油外摆
        proj_c = project_onto_path(pts, s_tab, ego.center_xy[0], ego.center_xy[1])
        max_k = self._preview_max_curvature(pts, s_tab, proj_c.s, lookahead_m=14.0)
        v_curve_cap = self._compute_curve_speed_cap(
            pts,
            s_tab,
            proj_c.s,
            self.profile.is_truck,
            is_large_map=(len(graph.lanes) >= 150),
        )

        # 出弯大偏差防二次反抽油门门控：仅在驶入直道段 (max_k < 0.032) 且仍残留显著横向/航向偏差时限制提速，不拖慢正常换道与环岛巡航！
        lat_err_abs = abs(proj_c.lat_err)
        yaw_err_abs = abs(wrap_pi(ego.pose.yaw - proj_c.path_yaw))
        v_align_cap = self.cfg.hard_speed_ceiling_mps
        if not directive.in_narrow_corridor and self._st.active_gear == 1 and max_k < 0.032:
            if lat_err_abs >= 1.15 or yaw_err_abs >= math.radians(22.0):
                v_align_cap = 2.35
            elif lat_err_abs >= 0.72 or yaw_err_abs >= math.radians(14.5):
                v_align_cap = 3.65

        v_goal = (
            0.0
            if directive.mode == "HOLD"
            else min(
                directive.target_speed_mps,
                directive.speed_ceiling_mps,
                self.cfg.hard_speed_ceiling_mps,
                v_curve_cap,
                v_align_cap,
            )
        )
        if directive.stop_dist_m is not None:
            if directive.stop_dist_m <= 0.15:
                v_goal = 0.0
            else:
                v_stop_env = math.sqrt(2.0 * 1.55 * max(0.0, directive.stop_dist_m - 0.12))
                if directive.stop_dist_m > 1.25:
                    v_stop_env = max(0.85, v_stop_env)
                v_goal = min(v_goal, v_stop_env)
        v_goal = max(0.0, v_goal)

        # 2) 横向控制（后轴基准离散 LQR + 曲率前馈 + 纯跟踪几何预瞄融合 + 非窄口四角黄实线排斥）
        steer_cmd = self._compute_lateral_steering(ego, directive, pts, s_tab, graph, eff_dt)

        # 3) 纵向控制（摩擦圆加速度预算分配 + Jerk 限斜率 + 平滑踏板映射，严守 |a| < 5.0 m/s²）
        thr_cmd, brk_cmd = self._compute_longitudinal_pedals(
            ego,
            v_goal,
            directive.speed_ceiling_mps,
            directive.stop_dist_m,
            max_k,
            self._st.active_gear,
            eff_dt,
        )

        # 4) 物理顶死检测：前进 TRACK 模式下无停止线/障碍截停、目标车速 >=0.9m/s 且连续 >=2.2s 输出有效油门仍零车速 -> 触发倒车脱困
        if (
            directive.mode == "TRACK"
            and desired_gear == 1
            and self._st.active_gear == 1
            and self._st.unwedge_cooldown_s <= 0.0
            and v_goal >= 0.90
            and (directive.stop_dist_m is None or directive.stop_dist_m > 2.6)
            and thr_cmd >= 0.28
            and brk_cmd <= 0.02
            and abs(ego.speed_mps) <= 0.10
        ):
            self._st.stuck_accum_s += eff_dt
            if self._st.stuck_accum_s >= 2.20:
                self._st.stuck_accum_s = 0.0
                self._st.unwedge_phase = 1
                self._st.unwedge_timer_s = 2.40
                self._st.unwedge_origin_xy = ego.center_xy
                return self._step_unwedge_recovery(ego, graph, eff_dt)
        else:
            self._st.stuck_accum_s = max(0.0, self._st.stuck_accum_s - 1.8 * eff_dt)

        return VehicleControlCmd(
            throttle=thr_cmd,
            brake=brk_cmd,
            steering=steer_cmd,
            gear=self._st.active_gear,
            reason=directive.reason,
        )

    @staticmethod
    def _windowed_curvature(pts: Sequence[Point2D], s_tab: Sequence[float], idx: int, half_span: int = 4) -> float:
        """在 ~4.8m 弧长窗口上估计平滑曲率，彻底消除多段折线圆弧 (steps=8) 在折点处的 0.33m^-1 离散伪曲率尖峰！"""
        n = len(pts)
        if n < 3:
            return 0.0
        i0 = max(0, idx - half_span)
        i2 = min(n - 1, idx + half_span)
        if i2 - i0 < 2:
            return abs(signed_curvature(pts, max(1, min(n - 2, idx))))
        i1 = (i0 + i2) // 2
        if i1 == i0 or i1 == i2:
            return abs(signed_curvature(pts, max(1, min(n - 2, idx))))
        yaw_a = math.atan2(pts[i1][1] - pts[i0][1], pts[i1][0] - pts[i0][0])
        yaw_b = math.atan2(pts[i2][1] - pts[i1][1], pts[i2][0] - pts[i1][0])
        ds = max(0.6, 0.5 * (s_tab[i2] - s_tab[i0]))
        return abs(wrap_pi(yaw_b - yaw_a)) / ds

    def _compute_curve_speed_cap(
        self,
        pts: Sequence[Point2D],
        s_tab: Sequence[float],
        s_now: float,
        is_truck: bool,
        *,
        is_large_map: bool = False,
    ) -> float:
        cap = self.cfg.hard_speed_ceiling_mps
        base_lat_budget = 1.38 if is_truck else min(1.50, self.cfg.a_lat_max_mps2)
        lead_pad = 4.8 if is_truck else 3.6
        preview_d = 24.0 if is_truck else (26.5 if is_large_map else 22.5)
        ramp_dec = 1.75 if is_truck else 2.00
        # 向车后保留 2.4m 曲率保持窗，确保后轴完全驶出急弯前绝不提前解除弯道限速！
        for i in range(1, len(pts) - 1):
            ds = s_tab[i] - s_now
            if ds < -2.4:
                continue
            if ds > preview_d:
                break
            k = self._windowed_curvature(pts, s_tab, i, half_span=4)
            if k <= 0.015:
                continue
            # R <= 8.5m (k >= 0.118) T字极限弯提前 6.4m 降至 <=4.6km/h 入弯；R=8.6~13.8m (k>=0.072) 标准路口弯稳健入弯零切角
            if k >= 0.118:
                a_lat = 0.45 if is_truck else 0.48
                v_floor = 1.22
                eff_lead = max(lead_pad, 6.4)
            elif k >= 0.072:
                a_lat = 1.00 if is_truck else 1.22
                v_floor = 1.92
                eff_lead = lead_pad
            else:
                a_lat = base_lat_budget
                v_floor = 2.15
                eff_lead = lead_pad
            v_corner = max(v_floor, math.sqrt(a_lat / k))
            rem = max(0.0, ds - eff_lead)
            v_allow = math.sqrt(v_corner * v_corner + 2.0 * ramp_dec * rem)
            if v_allow < cap:
                cap = v_allow
        return cap

    @classmethod
    def _preview_max_curvature(cls, pts: Sequence[Point2D], s_tab: Sequence[float], s_now: float, lookahead_m: float) -> float:
        peak = 0.0
        for i in range(1, len(pts) - 1):
            ds = s_tab[i] - s_now
            if ds < -1.0:
                continue
            if ds > lookahead_m:
                break
            k = cls._windowed_curvature(pts, s_tab, i, half_span=4)
            if k > peak:
                peak = k
        return peak

    def _compute_lateral_steering(
        self,
        ego: EgoKinematicState,
        directive: VehicleDirective,
        pts: Sequence[Point2D],
        s_tab: Sequence[float],
        graph: RoleIsolatedRoadGraph,
        dt: float,
    ) -> float:
        rx, ry = ego.rear_xy
        proj_r = project_onto_path(pts, s_tab, rx, ry)
        v_abs = abs(ego.speed_mps)

        if self._st.active_gear == 2:
            # 倒车后轴纯跟踪 + 航向阻尼（窄断头直道倒退限制最大前轮转角 <=0.13rad，根除倒车打满舵导致 2.35m 前悬外扫压实线！）
            is_straight_pocket_rev = "dead_end_pocket_reverse" in (directive.reason or "")
            ld = clamp((3.4 if is_straight_pocket_rev else 2.1) + 0.45 * v_abs, 2.0, 5.5)
            lx, ly, rev_tan_yaw = point_at_arc_length(pts, s_tab, min(s_tab[-1], proj_r.s + ld))
            rev_heading = wrap_pi(ego.pose.yaw + math.pi)
            alpha_rev = wrap_pi(math.atan2(ly - ry, lx - rx) - rev_heading)
            eff_ld = max(1.3, dist(rx, ry, lx, ly))
            delta_pp = -math.atan2(2.0 * self.profile.wheelbase * math.sin(alpha_rev), eff_ld)
            e_psi = wrap_pi(rev_heading - rev_tan_yaw)
            delta = 0.80 * delta_pp + 0.20 * e_psi
            if is_straight_pocket_rev:
                delta = clamp(delta, -0.13, 0.13)
        else:
            # 按前轴前瞻位置 (s_rear + 0.70 * wheelbase) 提取参考曲率前馈
            ff_s = min(s_tab[-1], proj_r.s + 0.70 * self.profile.wheelbase)
            proj_ff = project_onto_path(pts, s_tab, *point_at_arc_length(pts, s_tab, ff_s)[:2])
            k_ahead = 0.5 * (
                signed_curvature(pts, min(len(pts) - 2, proj_r.seg_idx + 1))
                + signed_curvature(pts, min(len(pts) - 2, proj_ff.seg_idx))
            )
            e_psi_raw = wrap_pi(ego.pose.yaw - proj_r.path_yaw)
            peak_k_near = self._preview_max_curvature(pts, s_tab, proj_r.s, 10.5)
            if self.profile.is_truck:
                in_turn_recovery = (
                    abs(k_ahead) >= 0.035
                    or peak_k_near >= 0.045
                    or abs(e_psi_raw) >= math.radians(6.5)
                    or abs(proj_r.lat_err) >= 0.26
                )
            else:
                # 信号车在 R<=19m (平滑曲率 k>=0.052) 转弯且已降速入弯时收紧预瞄并启用中心偏差融合，根除内角切实线与 T 字口入弯滞后！
                in_turn_recovery = (peak_k_near >= 0.13 and v_abs <= 4.8) or (
                    peak_k_near >= 0.052
                    and v_abs <= 7.4
                    and (abs(k_ahead) >= 0.036 or abs(e_psi_raw) >= math.radians(7.0) or abs(proj_r.lat_err) >= 0.28)
                )

            # 离散采样周期安全预瞄下限：确保在多车 7~10Hz (dt~0.135s) 高速巡航时预瞄距离 >= 3.2 帧位移
            ld_floor = 1.65 if (not self.profile.is_truck and peak_k_near >= 0.13) else 2.2
            min_ld_dt = max(ld_floor, v_abs * max(0.38 if self.profile.is_truck else 0.46, 3.2 * dt))

            # 前进挡：窄口穿门与 90° 出入弯提前紧缩预瞄并提高 LQR 比重，杜绝入弯前纯跟踪切内角导致长卡车后内轮压边实线！
            if directive.in_narrow_corridor:
                ld = max(min_ld_dt, clamp(2.3 + 0.38 * v_abs, 2.3, 4.4))
            elif in_turn_recovery:
                ld = max(min_ld_dt, clamp(ld_floor + 0.30 * v_abs, ld_floor, 3.9 if self.profile.is_truck else 4.5))
            else:
                ld = max(min_ld_dt, clamp(2.8 + 0.60 * v_abs, 2.8, 9.4))
                if self.profile.is_truck:
                    ld = max(ld, 3.2)

            lx, ly, _ = point_at_arc_length(pts, s_tab, min(s_tab[-1], proj_r.s + ld))
            eff_ld = max(1.6, dist(rx, ry, lx, ly))
            alpha = wrap_pi(math.atan2(ly - ry, lx - rx) - ego.pose.yaw)
            delta_pp = math.atan2(2.0 * self.profile.wheelbase * math.sin(alpha), eff_ld)
            delta_ff = math.atan(self.profile.wheelbase * k_ahead)

            k_lat, k_yaw = _solve_lqr_gains(v_abs, self.profile.wheelbase, dt)
            # 窄口穿门与大曲率出入弯融合车辆几何中心偏差，防止长车身旋转时车头角越界
            proj_center = project_onto_path(pts, s_tab, ego.center_xy[0], ego.center_xy[1])
            use_center_blend = directive.in_narrow_corridor or in_turn_recovery
            e_y = (0.55 * proj_r.lat_err + 0.45 * proj_center.lat_err) if use_center_blend else proj_r.lat_err
            e_psi = e_psi_raw
            delta_lqr = delta_ff - k_lat * e_y - k_yaw * e_psi

            w_lqr = 0.85 if directive.in_narrow_corridor else (0.82 if in_turn_recovery else 0.56)
            delta = w_lqr * delta_lqr + (1.0 - w_lqr) * delta_pp

            # 常规路段采用 0.36m 护栏裕度；窄口内缩至 0.13m（带横向航向速度阻尼，根除高速双黄线<->外边线乒乓反弹）
            delta += self._compute_solid_border_nudge(ego, graph, in_narrow=directive.in_narrow_corridor)

        raw_norm = clamp((delta / self.profile.max_steer_rad) * self.steer_sign, -1.0, 1.0)
        # 方向盘角速度限幅（低速极限弯提高打满响应速率防 T 字口转向滞后，高速巡航收紧角速度上限防离散抖动）
        rate_gain = 5.4 if v_abs <= 3.6 else (4.2 if (self.profile.is_truck or v_abs <= 6.8) else 3.1)
        max_rate = rate_gain * dt
        slewed = clamp(raw_norm, self._st.prev_steer - max_rate, self._st.prev_steer + max_rate)
        self._st.prev_steer = slewed
        return slewed

    def _compute_solid_border_nudge(
        self,
        ego: EgoKinematicState,
        graph: RoleIsolatedRoadGraph,
        *,
        in_narrow: bool = False,
    ) -> float:
        ln: GraphLaneNode | None = graph.find_nearest_lane(
            ego.center_xy[0],
            ego.center_xy[1],
            ego.pose.yaw,
            role=ego.role,
            allow_opposite_fallback=False,
        )
        if ln is None or len(ego.corners) < 4:
            return 0.0

        margin = 0.13 if in_narrow else max(0.36, self.cfg.solid_line_margin_m)
        gain = 0.42 if in_narrow else 0.46
        cap = 0.22

        # 同时检查当前车道及刚驶离/即将驶入的相邻顺向有界车道，防止长轴距卡车车头已入无标线路口而车尾后内轮擦碰上游边实线尖角！
        check_lanes: list[GraphLaneNode] = [ln]
        ex, ey = ego.center_xy
        pad_b = ego.profile.half_length + 1.5
        for cand in graph.lanes.values():
            if cand.lane_id == ln.lane_id:
                continue
            b0, b1, b2, b3 = cand.bbox
            if ex < b0 - pad_b or ex > b1 + pad_b or ey < b2 - pad_b or ey > b3 + pad_b:
                continue
            # 仅纳入与本车当前航向夹角 <= 24° 的共线进出衔接车道（或真实双黄线/外边实线 type in {1,3} 且夹角 <= 65°），严禁路口内部 45° 虚拟转向连接道产生伪横向推力！
            pr_cand = project_onto_path(cand.centerline, cand.s_table, ex, ey)
            ang_cand = abs(wrap_pi(ego.pose.yaw - pr_cand.path_yaw))
            has_painted_solid = (cand.left_line_type in (1, 3)) or (cand.right_line_type in (1, 3))
            if ang_cand <= math.radians(24.0) or (has_painted_solid and ang_cand <= math.radians(65.0)):
                check_lanes.append(cand)

        left_corners = [ego.corners[0], ego.corners[3]]
        right_corners = [ego.corners[1], ego.corners[2]]
        if not in_narrow and ego.speed_mps > 1.2:
            lead_m = min(1.75, ego.speed_mps * 0.26) if ego.profile.is_truck else min(1.15, ego.speed_mps * 0.16)
            dx = math.cos(ego.pose.yaw) * lead_m
            dy = math.sin(ego.pose.yaw) * lead_m
            left_corners.append((ego.corners[0][0] + dx, ego.corners[0][1] + dy))
            right_corners.append((ego.corners[1][0] + dx, ego.corners[1][1] + dy))

        min_l_clear = float("inf")
        min_r_clear = float("inf")
        solid_types = getattr(graph, "painted_solid_types", FORBIDDEN_LINES)
        for cln in check_lanes:
            if cln.left_line_type in solid_types and len(cln.left_border) >= 2:
                d_l = min(point_to_polyline_dist(cx, cy, cln.left_border) for cx, cy in left_corners) - margin
                if d_l < min_l_clear:
                    min_l_clear = d_l
            if cln.right_line_type in solid_types and len(cln.right_border) >= 2:
                d_r = min(point_to_polyline_dist(cx, cy, cln.right_border) for cx, cy in right_corners) - margin
                if d_r < min_r_clear:
                    min_r_clear = d_r

        pr_ln = project_onto_path(ln.centerline, ln.s_table, ex, ey)
        e_psi_ln = wrap_pi(ego.pose.yaw - pr_ln.path_yaw)
        release_rad = math.radians(5.5 if ego.profile.is_truck else 3.8)

        nudge = 0.0
        if min_l_clear < 0.0:
            raw_l = min(cap, -min_l_clear * gain)
            if e_psi_ln < 0.0:
                # 车头已向右偏离左实线驶回中心：按偏离角线性衰减排斥力，防止车尾擦裕度继续猛推撞向右边界
                raw_l *= clamp(1.0 + e_psi_ln / release_rad, 0.0, 1.0)
            else:
                raw_l = min(cap, raw_l + min(0.06, 0.28 * e_psi_ln))
            nudge -= raw_l
        if min_r_clear < 0.0:
            raw_r = min(cap, -min_r_clear * gain)
            if e_psi_ln > 0.0:
                # 车头已向左偏离右实线驶回中心：按偏离角线性衰减排斥力
                raw_r *= clamp(1.0 - e_psi_ln / release_rad, 0.0, 1.0)
            else:
                raw_r = min(cap, raw_r + min(0.06, 0.28 * (-e_psi_ln)))
            nudge += raw_r
        return nudge

    def _role_safe_brake_cap(self, v_along: float, measured_accel_mps2: float) -> float:
        """基于实测底盘制动标定（信号车满刹≈7.45m/s²、卡车满刹≈5.10m/s²）与实时加速度闭环反馈，严锁 |a| < 4.4 m/s²。"""
        if v_along <= 0.20:
            return 1.0
        full_brk_mps2 = 5.10 if self.profile.is_truck else 7.45
        cap = clamp(
            (4.15 - 0.025 * v_along) / full_brk_mps2,
            0.62 if self.profile.is_truck else 0.42,
            0.78 if self.profile.is_truck else 0.54,
        )
        if measured_accel_mps2 < -4.00:
            cap = max(0.20, cap - (-4.00 - measured_accel_mps2) * 0.14)
        return cap

    def _compute_longitudinal_pedals(
        self,
        ego: EgoKinematicState,
        v_goal: float,
        speed_ceiling: float,
        stop_dist: float | None,
        curvature: float,
        gear: int,
        dt: float,
    ) -> tuple[float, float]:
        gear_dir = -1.0 if gear == 2 else 1.0
        v_along = max(0.0, ego.speed_mps * gear_dir)

        if v_goal <= 0.03 and v_along <= 0.10:
            self._st.vel_integ = 0.0
            self._st.prev_acc_cmd = 0.0
            return (0.0, 1.0)

        err = v_goal - v_along
        self._st.vel_integ = clamp(self._st.vel_integ + err * dt, -1.8, 1.8)
        acc_pi = 1.45 * err + 0.25 * self._st.vel_integ

        if stop_dist is not None and stop_dist > 0.05 and v_along > 0.15:
            a_req = -(v_along * v_along) / (2.0 * max(0.12, stop_dist))
            # 当剩余距离需要 >=1.3 m/s^2 舒适制动时即精确介入 a_req，兼顾远距正常巡航与实景卡车停止线前零过冲！
            if a_req <= -0.52 * self.cfg.comfort_decel_mps2 and a_req < acc_pi:
                acc_pi = a_req

        # 摩擦圆纵向加速度限幅：确保 sqrt(a_lon^2 + a_lat^2) 远低于 5.0 m/s^2 红线
        a_lat_now = v_along * v_along * abs(curvature)
        lon_budget = math.sqrt(max(1.2, 3.85 * 3.85 - min(3.4, a_lat_now) ** 2))
        max_acc = min(self.cfg.max_accel_mps2, lon_budget)
        max_dec = min(self.cfg.max_decel_mps2, lon_budget)

        target_acc = clamp(acc_pi, -max_dec, max_acc)
        # Jerk 斜率限幅 (<= 7.5 m/s^3)，根除油门刹车瞬跳导致的 0.5s 加速度扣分 (-50)
        max_da = 7.5 * dt
        acc_cmd = clamp(target_acc, self._st.prev_acc_cmd - max_da, self._st.prev_acc_cmd + max_da)
        self._st.prev_acc_cmd = acc_cmd

        if acc_cmd >= 0.05:
            thr = clamp(0.08 + acc_cmd * 0.28, 0.0, 0.88)
            brk = 0.0
        elif acc_cmd <= -0.10:
            thr = 0.0
            brk_gain = 0.200 if self.profile.is_truck else 0.136
            dyn_brk_cap = self._role_safe_brake_cap(v_along, ego.accel_mps2)
            brk = clamp((-acc_cmd) * brk_gain, 0.0, dyn_brk_cap)
        else:
            thr, brk = 0.0, 0.0

        # 硬限速防超调护盾（同样严格受控于车型安全制动上限，杜绝驶入 15km/h 限速区瞬踩 >0.65 刹车触发急减速扣分）
        if v_along >= speed_ceiling - 0.18:
            thr = 0.0
            ceil_brk_cap = self._role_safe_brake_cap(v_along, ego.accel_mps2)
            over_gain = 0.36 if self.profile.is_truck else 0.24
            brk = max(brk, clamp((v_along - (speed_ceiling - 0.18)) * over_gain, 0.08, ceil_brk_cap))
        return (thr, brk)


class FleetControllerPool:
    """按 vehicle_id 管理全车队异构控制器实例池。"""

    def __init__(self, cfg: LogisticsConfig, steer_sign: float = 1.0) -> None:
        self.cfg = cfg
        self.steer_sign = steer_sign
        self._controllers: dict[str, SingleVehicleController] = {}

    def compute_all(
        self,
        egos: dict[str, EgoKinematicState],
        directives: dict[str, VehicleDirective],
        graph: RoleIsolatedRoadGraph,
        dt: float,
        *,
        effective_steer_sign: float | None = None,
    ) -> dict[str, VehicleControlCmd]:
        if effective_steer_sign is not None and abs(effective_steer_sign) > 0.1:
            self.steer_sign = -1.0 if effective_steer_sign < 0 else 1.0
        cmds: dict[str, VehicleControlCmd] = {}
        for vid, ego in egos.items():
            ctrl = self._controllers.get(vid)
            if ctrl is None:
                ctrl = SingleVehicleController(ego.profile, self.cfg, steer_sign=self.steer_sign)
                self._controllers[vid] = ctrl
            else:
                ctrl.steer_sign = self.steer_sign
            directive = directives.get(vid)
            if directive is None:
                cmds[vid] = VehicleControlCmd(throttle=0.0, brake=1.0, steering=0.0, gear=3, reason="missing_directive")
            else:
                cmds[vid] = ctrl.compute_control(ego, directive, graph, dt)
        return cmds
