"""L3 专用动力总成非线性逆模型与执行器适配层（PowertrainAdapter）。

设计目的：
- 将真实 MetaCar 平台的底盘物理非线性（1挡静摩擦死区 ~0.0075、1挡超高扭矩增益 ~350 m/s^2、
  ~18 km/h 自动变速箱 1->2 升挡转速墙、坡道换挡防溜与执行器滞后）从 `algorithms/longitudinal.py` 剥离到此独立模块；
- `L1 / L2` 保持纯粹教科书算法直映踏板（课堂对比一眼看清基础算法在非线性/滞后底盘下的真实痛点）；
- `L3` 挂载本适配器，配合在线增益辨识与动态减速度包络，严守 ||a|| <= 5.0 m/s^2 加分红线且不追尾、不溜坡。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .geometry import clamp


@dataclass
class PowertrainState:
    """L3 底盘适配器内部辨识状态。"""

    prev_throttle: float = 0.0
    prev_brake: float = 0.0
    thr_scale: float = 1.0          # 在线辨识油门逆增益修正系数
    brk_scale: float = 1.0          # 在线辨识刹车逆增益修正系数
    expected_acc_lag: float = 0.0   # 一阶滞后期望加速度模型，用于在线 RLS 增益对比
    launch_stuck_s: float = 0.0
    upshift_stall_s: float = 0.0
    high_gain_chassis: bool = False
    normal_chassis: bool = False
    launch_thr_est: float = 0.0068
    recent_peak_thr: float = 0.0
    upshift_pulse_s: float = 0.0
    upshift_coast_s: float = 0.0
    upshift_cd_s: float = 0.0
    in_high_gear: bool = False

    def reset(self) -> None:
        self.prev_throttle = 0.0
        self.prev_brake = 0.0
        self.thr_scale = 1.0
        self.brk_scale = 1.0
        self.expected_acc_lag = 0.0
        self.launch_stuck_s = 0.0
        self.upshift_stall_s = 0.0
        self.high_gain_chassis = False
        self.normal_chassis = False
        self.launch_thr_est = 0.0068
        self.recent_peak_thr = 0.0
        self.upshift_pulse_s = 0.0
        self.upshift_coast_s = 0.0
        self.upshift_cd_s = 0.0
        self.in_high_gear = False

    def soft_reset(self) -> None:
        """连续场景无缝切关：保留已辨识的底盘类型、增益缩放、2挡状态与当前踏板开度。"""
        self.launch_stuck_s = 0.0
        self.upshift_stall_s = 0.0
        self.upshift_pulse_s = 0.0
        self.upshift_coast_s = 0.0
        self.upshift_cd_s = 0.0


def adapt_pedals_L3(
    ego,
    cmd,
    desired_gear: int,
    kin_acc: float,
    raw_thr: float,
    raw_brk: float,
    dt: float,
    cfg,
    pt: PowertrainState,
) -> tuple[float, float]:
    """将 L3 上层控制律输出的期望踏板/加速度映射为适配真实底盘非线性的平滑 (throttle, brake)。"""
    mode_cfg = getattr(cfg, "chassis_mode", "auto")
    if mode_cfg == "high_gain":
        pt.high_gain_chassis = True
        pt.normal_chassis = False
    elif mode_cfg == "linear":
        pt.normal_chassis = True
        pt.high_gain_chassis = False

    gear_dir = -1.0 if desired_gear == 2 else 1.0
    pitch_eff = clamp(ego.pitch_deg, -25.0, 25.0) * gear_dir
    on_slope = abs(ego.pitch_deg) >= 4.5

    acc_meas = float(getattr(ego, "accel_lon", 0.0)) * gear_dir
    acc_raw = float(getattr(ego, "accel_lon_raw", acc_meas)) * gear_dir
    acc_pos = max(acc_meas, acc_raw)
    acc_neg = min(acc_meas, acc_raw)

    ego_signed = float(getattr(ego, "signed_speed", ego.speed * gear_dir))
    v_along_gear = ego_signed * gear_dir

    in_stop_tol = cmd.stop_dist is not None and cmd.stop_dist <= cfg.stop_pos_tol + 0.05
    v_goal = max(0.0, min(cmd.target_speed, cmd.speed_ceiling))
    want_standstill = (cmd.mode == "HOLD") or in_stop_tol or (v_goal <= 0.03)
    lock_v_thresh = 0.09 if (on_slope or pt.high_gain_chassis) else 0.13

    # 1) 坡道 HOLD 滚动过渡保护：禁止重力前馈在驻停滚动末段误给正油门
    if cmd.mode == "HOLD" and ego.speed >= lock_v_thresh:
        raw_thr = 0.0
        if raw_brk <= 0.0:
            raw_brk = 0.06 if (pt.high_gain_chassis and pitch_eff >= 4.5) else 0.18

    # 2) 上坡防倒溜即时托底
    uphill_rollback = (
        on_slope
        and pitch_eff >= 4.5
        and v_along_gear < -0.03
        and cmd.mode not in ("HOLD", "EMERGENCY")
        and not in_stop_tol
    )
    if uphill_rollback:
        raw_brk = 0.0
        raw_thr = max(raw_thr, 0.06)

    # 3) 下坡低速防刹车粘滑颤振（仅在实际速度显著低于目标包络且未超速时松刹滑行，绝不影响超速或驻停制动！）
    v_eff_goal = (
        min(v_goal, math.sqrt(2.0 * 0.75 * max(0.0, cmd.stop_dist - 0.10)))
        if cmd.stop_dist is not None
        else v_goal
    )
    downhill_under_speed = (
        on_slope
        and pitch_eff <= -4.5
        and cmd.mode not in ("HOLD", "EMERGENCY")
        and not in_stop_tol
        and (cmd.stop_dist is None or cmd.stop_dist > 0.16)
        and (v_eff_goal - ego.speed) > 0.14
        and acc_pos < 1.60
    )
    if downhill_under_speed:
        raw_brk = 0.0

    v_gap = v_goal - ego.speed
    want_accel = (raw_thr > 0.04) and (raw_brk <= 0.0) and (cmd.mode not in ("HOLD", "EMERGENCY"))

    # 4) 自动挡 1->2 升挡墙检测与脉冲升挡器（实车 ~4.8 m/s 转速墙）
    is_upshift_stalled = (
        want_accel
        and not on_slope
        and desired_gear == 1
        and 3.5 <= ego.speed <= 5.15
        and v_gap > 1.2
        and acc_meas < 0.30
    )
    if is_upshift_stalled:
        pt.upshift_stall_s += dt
    elif acc_meas > 0.80 or raw_brk > 0.0 or cmd.mode in ("HOLD", "EMERGENCY"):
        pt.upshift_stall_s = 0.0
    else:
        pt.upshift_stall_s = max(0.0, pt.upshift_stall_s - 2.0 * dt)

    if desired_gear != 1:
        pt.in_high_gear = False
    elif pt.high_gain_chassis and ego.speed >= 5.60:
        pt.in_high_gear = True
    elif (
        pt.high_gain_chassis
        and not pt.in_high_gear
        and not on_slope
        and ego.speed < 0.25
        and want_accel
        and pt.launch_stuck_s >= 1.20
        and pt.prev_throttle >= 0.014
        and not (cmd.mode == "STOP" and cmd.stop_dist is not None and cmd.stop_dist <= 1.2)
    ):
        pt.in_high_gear = True
        pt.launch_stuck_s = 0.0
    elif pt.high_gain_chassis and ego.speed < 0.25 and not want_accel:
        pt.in_high_gear = False
    elif pt.in_high_gear and 4.65 <= ego.speed <= 5.05 and pt.upshift_stall_s >= 0.45:
        pt.in_high_gear = False
    elif (
        pt.in_high_gear
        and not on_slope
        and ego.speed < 2.2
        and 0.0015 <= pt.recent_peak_thr <= 0.020
        and acc_pos >= 1.35
    ):
        pt.in_high_gear = False

    pt.upshift_cd_s = max(0.0, pt.upshift_cd_s - dt)
    if (
        pt.high_gain_chassis
        and not pt.in_high_gear
        and not on_slope
        and desired_gear == 1
        and cmd.mode == "TRACK"
        and cmd.stop_dist is None
    ):
        if pt.upshift_pulse_s > 0.0:
            pt.upshift_pulse_s = max(0.0, pt.upshift_pulse_s - dt)
            pt.prev_throttle = 0.0
            pt.prev_brake = 0.0
            return 0.860, 0.0
        if pt.upshift_coast_s > 0.0:
            pt.upshift_coast_s = max(0.0, pt.upshift_coast_s - dt)
            if not (ego.speed >= 5.35 and acc_pos < 2.2):
                pt.prev_throttle = 0.0
                pt.prev_brake = 0.0
                return 0.0, 0.0
            pt.upshift_coast_s = 0.0
        elif (
            pt.upshift_cd_s <= 0.0
            and 4.68 <= ego.speed <= 5.05
            and v_goal >= 7.2
            and pt.upshift_stall_s >= 0.35
        ):
            pt.upshift_pulse_s = 0.055
            pt.upshift_coast_s = 0.65
            pt.upshift_cd_s = 2.5
            pt.upshift_stall_s = 0.0
            pt.prev_throttle = 0.0
            pt.prev_brake = 0.0
            return 0.860, 0.0
    else:
        pt.upshift_pulse_s = 0.0
        pt.upshift_coast_s = 0.0

    # 5) 带一阶执行器滞后模型的在线逆增益自适应（兼容 ±15% 踏板标定偏差）
    tau_est = 0.20
    pt.expected_acc_lag += (kin_acc - pt.expected_acc_lag) * min(1.0, dt / tau_est)
    acc_hi_guard = clamp(cfg.max_accel + 0.70, 2.4, 3.2)
    dec_guard = max(3.3, cfg.comfort_decel + 0.85)

    if pt.prev_throttle > 0.03:
        if acc_meas > acc_hi_guard:
            pt.thr_scale = clamp(pt.thr_scale - 0.35 * (acc_meas - acc_hi_guard) * dt, 0.45, 1.40)
        elif is_upshift_stalled and not pt.high_gain_chassis:
            scale_cap = 1.40 if pt.upshift_stall_s >= 0.45 else 1.05
            pt.thr_scale = min(scale_cap, pt.thr_scale + 0.35 * dt)
        elif not pt.high_gain_chassis and not on_slope and pt.expected_acc_lag > 0.6 and ego.speed > 0.8:
            # 在线 RLS 比例微调：抵消平台油门 -15% 欠标定
            gain_err = pt.expected_acc_lag - acc_meas
            pt.thr_scale = clamp(pt.thr_scale + 0.14 * gain_err * dt, 0.65, 1.32)
        elif acc_meas > 0.80 and pt.thr_scale > 1.0:
            pt.thr_scale = max(1.0, pt.thr_scale - 1.20 * dt)
    elif pt.thr_scale > 1.20 and not want_accel:
        pt.thr_scale = max(1.15, pt.thr_scale - 0.80 * dt)

    if pt.prev_brake > 0.025 and ego.speed > 0.30 and cmd.mode != "HOLD":
        if acc_meas < -dec_guard and cmd.mode != "EMERGENCY":
            pt.brk_scale = clamp(pt.brk_scale - 0.85 * (-dec_guard - acc_meas) * dt, 0.18, 1.15)
        elif not pt.high_gain_chassis and not on_slope and pt.expected_acc_lag < -0.6:
            dec_err = (-pt.expected_acc_lag) - (-acc_meas)
            pt.brk_scale = clamp(pt.brk_scale + 0.10 * dec_err * dt, 0.72, 1.18)

    # 6) 定点停车末段滑行防补油暴冲
    if (
        not on_slope
        and cmd.mode == "STOP"
        and cmd.stop_dist is not None
        and cmd.stop_dist <= 2.2
        and raw_thr > 0.0
    ):
        v_coast_min = clamp(0.18 + 0.22 * cmd.stop_dist, 0.18, 0.62)
        if ego.speed >= v_coast_min:
            raw_thr = 0.0
    elif (
        pt.high_gain_chassis
        and not pt.in_high_gear
        and on_slope
        and pitch_eff >= 4.5
        and cmd.mode == "STOP"
        and cmd.stop_dist is not None
        and cmd.stop_dist <= 1.8
        and raw_thr > 0.0
        and not uphill_rollback
    ):
        g_dec = max(0.8, 9.81 * math.sin(math.radians(pitch_eff)))
        d_coast = (max(0.0, v_along_gear) ** 2) / (2.0 * g_dec)
        if v_along_gear >= 0.30 and d_coast >= max(0.0, cmd.stop_dist - 0.14):
            raw_thr = 0.0

    target_thr = clamp(raw_thr * pt.thr_scale, 0.0, 1.0)
    target_brk = raw_brk if (raw_brk >= 0.98 and ego.speed < 0.25) else clamp(raw_brk * pt.brk_scale, 0.0, 1.0)

    # 7) 快速底盘类型在线辨识（将常规底盘确认从 2.65s 提速至 0.45s，每题省 2.2s，同时 100% 保护实车 0.008 静摩擦破除！）
    pt.recent_peak_thr = max(pt.prev_throttle, pt.recent_peak_thr * max(0.0, 1.0 - 1.2 * dt))
    if (
        not on_slope
        and not pt.normal_chassis
        and 0.0015 <= pt.recent_peak_thr <= 0.045
        and acc_pos >= max(0.28, 22.0 * pt.recent_peak_thr)
        and 0.10 <= ego.speed < 4.5
    ):
        if not pt.high_gain_chassis:
            pt.launch_thr_est = clamp(pt.recent_peak_thr - 0.0003, 0.0018, 0.0085)
        pt.high_gain_chassis = True
    elif (
        not on_slope
        and not pt.high_gain_chassis
        and (
            (pt.prev_throttle >= 0.035 and acc_pos < 12.0 * pt.prev_throttle)
            or (pt.launch_stuck_s >= 0.45 and pt.prev_throttle >= 0.0085 and ego.speed < 0.08 and acc_pos < 0.18)
        )
    ):
        pt.normal_chassis = True

    if not pt.high_gain_chassis:
        if not pt.normal_chassis and want_accel and not on_slope and ego.speed < 0.45:
            pt.launch_stuck_s += dt
        else:
            pt.launch_stuck_s = 0.0
    else:
        is_park_low = (not on_slope) and (cmd.mode == "PARK" or desired_gear == 2)
        rev_cruise_v = (
            clamp(v_goal - 0.12, 0.48, 1.15)
            if (is_park_low and (cmd.stop_dist is None or cmd.stop_dist > 1.6))
            else 0.48
        )
        if not want_accel or ego.speed >= 1.80 or v_gap <= 0.25:
            pt.launch_stuck_s = 0.0
        elif is_park_low:
            if ego.speed >= rev_cruise_v and acc_pos >= 0.25:
                pt.launch_stuck_s = max(0.0, pt.launch_stuck_s - 0.8 * dt)
            elif ego.speed < rev_cruise_v and acc_meas < 0.30 and pt.prev_throttle >= pt.launch_thr_est - 0.0005:
                pt.launch_stuck_s = min(4.5, pt.launch_stuck_s + dt)
        elif not on_slope and ego.speed >= 0.25 and acc_pos >= 0.25:
            pt.launch_stuck_s = 0.0
        elif on_slope and acc_pos >= 0.25 and not uphill_rollback:
            pt.launch_stuck_s = 0.0
        elif (
            (acc_meas < 0.25 if ego.speed < 0.25 else acc_pos < 0.25)
            and (on_slope or pt.prev_throttle >= pt.launch_thr_est - 0.0005)
        ):
            pt.launch_stuck_s += dt

    # 8) 高增益实车分挡位/坡道油门逆包络
    if target_thr > 0.0:
        if pt.high_gain_chassis and on_slope:
            if pitch_eff >= 4.5:
                if pt.in_high_gear:
                    bal_thr_2 = clamp(0.0145 * pitch_eff, 0.07, 0.22)
                    if uphill_rollback:
                        target_thr = min(target_thr, clamp(bal_thr_2 + 0.08, 0.16, 0.32))
                    elif acc_pos >= 3.20:
                        target_thr = 0.0
                    elif acc_pos >= 2.30:
                        target_thr = min(target_thr, bal_thr_2 * 0.70)
                    else:
                        target_thr = min(target_thr, clamp(bal_thr_2 + 0.14, 0.18, 0.34))
                else:
                    uphill_climb = cmd.mode == "TRACK" and cmd.stop_dist is None
                    bal_thr = clamp((0.00132 if uphill_climb else 0.00124) * pitch_eff, 0.006, 0.021)
                    if uphill_rollback:
                        target_thr = min(target_thr, clamp(bal_thr + 0.0024, 0.015, 0.024))
                    elif acc_pos >= 1.80 or acc_meas >= 1.45:
                        if ego.speed < 2.2 and acc_pos < 4.20:
                            target_thr = min(target_thr, bal_thr * (0.96 if uphill_climb else 0.92))
                        else:
                            target_thr = 0.0
                    elif acc_pos >= 0.45:
                        target_thr = min(target_thr, bal_thr * (1.00 if uphill_climb else 0.96))
                    elif ego.speed < 2.2:
                        cap_up = clamp(
                            bal_thr + (0.0012 if uphill_climb else 0.0015) + max(0.0, pt.launch_stuck_s - 0.25) * 0.0016,
                            0.012,
                            0.023,
                        )
                        target_thr = min(target_thr, cap_up)
                    elif ego.speed < 4.5:
                        target_thr = min(target_thr, clamp(bal_thr + 0.018, 0.024, 0.048))
                    else:
                        target_thr = min(target_thr, clamp(bal_thr + 0.032, 0.038, 0.070))
            else:
                if acc_pos >= 2.20:
                    target_thr = 0.0
                elif ego.speed < 2.2:
                    target_thr = min(target_thr, 0.0088)
                elif ego.speed < 4.5:
                    target_thr = min(target_thr, 0.020)
                else:
                    target_thr = min(target_thr, 0.040)
        elif not on_slope and pt.high_gain_chassis and pt.in_high_gear:
            if acc_pos >= 3.15:
                target_thr = 0.0
            elif acc_pos >= 2.65:
                target_thr = min(target_thr, 0.11)
            else:
                target_thr = min(target_thr, 0.22 if ego.speed >= 2.0 else 0.14)
        elif not on_slope and pt.high_gain_chassis:
            thr_engage = pt.launch_thr_est
            thr_sustain = clamp(thr_engage * 0.74, 0.0018, 0.0058)
            park_low_band = (cmd.mode == "PARK" or desired_gear == 2) and (cmd.stop_dist is None or cmd.stop_dist > 1.6)
            if ego.speed < (1.18 if park_low_band else 0.98):
                stop_creep_zone = cmd.mode == "STOP" and cmd.stop_dist is not None and cmd.stop_dist <= 1.2
                park_rev_cruise = (
                    (cmd.mode == "PARK" or desired_gear == 2)
                    and (cmd.stop_dist is None or cmd.stop_dist > 1.2)
                    and ego.speed < (1.16 if park_low_band else 0.95)
                )
                eff_sustain = (
                    max(thr_sustain, clamp(thr_engage + (pt.launch_stuck_s - 0.50) * 0.0020, 0.0040, 0.011))
                    if (not stop_creep_zone and pt.launch_stuck_s > 0.50)
                    else thr_sustain
                )
                hard_cut_low = (acc_meas >= 2.40) or (ego.speed >= 0.20 and acc_pos >= 3.20)
                if hard_cut_low or (stop_creep_zone and acc_pos >= 0.35):
                    target_thr = 0.0
                elif acc_pos >= (1.35 if park_rev_cruise else 0.45):
                    target_thr = min(target_thr, eff_sustain)
                else:
                    park_cap_max = (
                        0.016
                        if (
                            (not stop_creep_zone)
                            and (
                                ((cmd.mode == "PARK" or desired_gear == 2) and ego.speed < (1.16 if park_low_band else 0.95) and pt.launch_stuck_s > 0.30)
                                or (ego.speed < 0.40 and pt.launch_stuck_s > 0.70)
                            )
                        )
                        else 0.0088
                    )
                    cap_low = clamp(thr_engage + max(0.0, pt.launch_stuck_s - 0.20) * 0.0024, 0.0018, park_cap_max)
                    target_thr = min(target_thr, cap_low)
            elif ego.speed < 2.2:
                if acc_pos >= 3.30:
                    target_thr = 0.0
                elif acc_pos >= 0.55:
                    target_thr = min(target_thr, thr_sustain)
                else:
                    t_lin = clamp((ego.speed - 1.75) / 0.45, 0.0, 1.0)
                    base_cap = thr_engage + 0.0005 * t_lin
                    stall_boost = max(0.0, pt.launch_stuck_s - 0.40) * 0.0016 if ego.speed < 1.80 else 0.0
                    target_thr = min(target_thr, min(0.0088, base_cap + stall_boost))
            elif ego.speed < 4.5:
                if acc_pos >= 2.40:
                    target_thr = min(target_thr, thr_sustain)
                else:
                    t_lin = (ego.speed - 2.2) / 2.3
                    v22_cap = min(0.0088, thr_engage + 0.0005)
                    target_thr = min(target_thr, v22_cap + (0.022 - v22_cap) * t_lin)
            elif ego.speed < 5.3:
                t_lin = (ego.speed - 4.5) / 0.8
                target_thr = min(target_thr, 0.022 + 0.043 * t_lin)
            else:
                target_thr = min(target_thr, 0.14)
        elif not on_slope and not pt.normal_chassis and ego.speed < 0.45:
            # 快速未知底盘静止探测（0.45s 完成辨识，不拖延常规底盘起步）
            if pt.launch_stuck_s < 0.45:
                launch_cap = clamp(0.0032 + pt.launch_stuck_s * 0.014, 0.0032, 0.0095)
            else:
                launch_cap = clamp(0.015 + (pt.launch_stuck_s - 0.45) * 0.85, 0.015, 0.55)
            target_thr = min(target_thr, launch_cap)

    # 9) 【修复实车日志 174142.csv S15 高速追尾 Bug】动态减速度上限：
    # 常规舒适制动上限 0.064 (~-2.85 m/s^2)；当规划层请求紧迫减速 (kin_acc <= -2.5) 或 EMERGENCY 时，
    # 按摩擦圆余量平滑放开至 0.098 (~-4.25 m/s^2)，既防高速追尾又死保 ||a|| <= 5.0 加分！
    if (
        pt.high_gain_chassis
        and (ego.speed > lock_v_thresh or not want_standstill)
        and target_brk > 0.0
    ):
        cur_k = abs(getattr(cmd, "path_curvature", 0.0))
        a_lat_now = min(4.2, (ego.speed ** 2) * cur_k)
        a_lon_room = math.sqrt(max(1.0, 4.45 ** 2 - a_lat_now ** 2))
        if on_slope:
            brk_cap = (0.022 if ego.speed < 1.5 else 0.032) if pitch_eff >= 4.5 else 0.135
        elif cmd.mode == "EMERGENCY" or kin_acc <= -2.55:
            # 按所需减速度平滑扩容至 0.098~0.112（同时受弯道摩擦圆约束）
            urgent_cap = clamp((-kin_acc) / 42.0, 0.064, 0.110 if cmd.mode == "EMERGENCY" else 0.096)
            fc_cap = clamp(a_lon_room / 43.0, 0.032, 0.110)
            brk_cap = min(urgent_cap, fc_cap)
        else:
            brk_cap = 0.058 if ego.speed < 1.5 else 0.064
            if cur_k > 0.12:
                brk_cap = min(brk_cap, 0.026)
            elif cur_k > 0.08:
                brk_cap = min(brk_cap, 0.044)
            elif cur_k > 0.035:
                brk_cap = min(brk_cap, 0.054)
        target_brk = min(target_brk, brk_cap)

    # 10) 实测加速度实时闭环回缩与踏板斜率平滑
    acc_ctrl_pos = acc_pos if pt.high_gain_chassis else acc_meas
    acc_ctrl_neg = acc_neg if pt.high_gain_chassis else acc_meas
    acc_hold = (cfg.max_accel - 0.15) if (not on_slope and ego.speed < 4.5) else (cfg.max_accel + 0.15)
    acc_pull = cfg.max_accel + 0.40

    if target_thr > 0.0 and not uphill_rollback and (not on_slope or pt.high_gain_chassis) and acc_ctrl_pos > acc_pull:
        damp = clamp(1.0 - (acc_ctrl_pos - acc_pull) * 0.42, 0.15, 1.0)
        if pt.high_gain_chassis and not on_slope and ego.speed < 2.2 and acc_ctrl_pos < 3.40:
            sustain_keep = clamp(pt.launch_thr_est * 0.74, 0.0012, 0.0058)
            target_thr = max(min(target_thr, sustain_keep), target_thr * damp)
        else:
            target_thr *= damp

    dec_limit_active = 4.15 if (cmd.mode == "EMERGENCY" or kin_acc <= -2.6) else (cfg.comfort_decel + 0.35)
    if (
        target_brk > 0.0
        and (not on_slope or pt.high_gain_chassis)
        and ego.speed > 0.25
        and acc_ctrl_neg < -dec_limit_active
    ):
        excess_dec = (-acc_ctrl_neg) - dec_limit_active
        pull_brk = clamp(excess_dec * 0.45 * dt, 0.0, 0.12)
        target_brk = min(target_brk, max(0.0 if (on_slope and pitch_eff >= 4.5) else 0.015, pt.prev_brake - pull_brk))

    if target_brk > 0.0:
        thr = 0.0
        if cmd.mode == "EMERGENCY" or kin_acc <= -2.8:
            up_rate = 1.65 if pt.high_gain_chassis else 4.0
        elif on_slope and pt.high_gain_chassis:
            up_rate = 0.42
        elif on_slope:
            up_rate = 2.6
        elif pt.high_gain_chassis and ego.speed < 2.5:
            up_rate = 0.34
        elif ego.speed < 2.5:
            up_rate = 0.65
        else:
            up_rate = 1.15
        if acc_ctrl_neg < -dec_limit_active:
            up_rate = 0.0
        brk = clamp(target_brk, max(0.0, pt.prev_brake - 4.0 * dt), min(1.0, pt.prev_brake + up_rate * dt))
    elif target_thr > 0.0:
        brk = 0.0
        if on_slope and pt.high_gain_chassis:
            if pitch_eff >= 4.5 and pt.in_high_gear:
                bal_fast_2 = clamp(0.0135 * pitch_eff, 0.06, 0.20)
                thr_up = 0.80 if pt.prev_throttle < bal_fast_2 else 0.25
            elif pitch_eff >= 4.5 and pt.prev_throttle < clamp(0.00128 * pitch_eff, 0.006, 0.019):
                thr_up = 0.30
            else:
                thr_up = 0.018 if ego.speed < 2.2 else 0.12
        elif on_slope:
            thr_up = 2.6
        elif pt.upshift_stall_s >= 0.45:
            thr_up = 0.20
        elif pt.high_gain_chassis and pt.in_high_gear:
            thr_up = 0.08 if ego.speed < 2.2 else 0.35
        elif pt.high_gain_chassis and ego.speed < 2.2:
            thr_fast_ceil = max(clamp(pt.launch_thr_est * 0.74, 0.0012, 0.0058), pt.launch_thr_est - 0.0008)
            thr_up = 0.028 if pt.prev_throttle < thr_fast_ceil else 0.0036
        elif pt.high_gain_chassis and ego.speed < 4.5:
            thr_up = 0.048
        elif pt.high_gain_chassis and ego.speed < 5.3:
            thr_up = 0.11
        elif not pt.normal_chassis and ego.speed < 0.45 and pt.launch_stuck_s < 0.45:
            thr_up = 0.032
        elif ego.speed < 1.5:
            thr_up = 0.55
        else:
            thr_up = 1.25
        if ((not on_slope and acc_ctrl_pos >= acc_hold) or acc_ctrl_pos > acc_hi_guard) and not uphill_rollback:
            thr_up = 0.0
        thr_down = 12.0 if (pt.high_gain_chassis and acc_ctrl_pos > acc_pull) else 4.0
        thr = clamp(target_thr, max(0.0, pt.prev_throttle - thr_down * dt), min(1.0, pt.prev_throttle + thr_up * dt))
    else:
        thr_down = 12.0 if (pt.high_gain_chassis and acc_ctrl_pos > acc_pull) else 4.0
        thr = max(0.0, pt.prev_throttle - thr_down * dt)
        brk = max(0.0, pt.prev_brake - 4.0 * dt)

    pt.prev_throttle = thr
    pt.prev_brake = brk
    return thr, brk
