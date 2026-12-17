"""==================== 算法模块 2：纵向油门刹车与定点停车（L1 -> L2 -> L3 真正三阶解耦） ====================

本文件把「怎么控速、怎么定点停车、怎么抗坡道和执行器滞后」彻底解耦为干净的 3 个阶梯（无满屏底盘魔法数）：
- L1 基础直觉版（纯比例 P 控制 + 高中物理刹车公式 v = sqrt(2*a*d) + 线性坡度近似）：
    直映踏板，不挂载底盘适配器，让学生在压力测试中真实看到纯比例控制在坡道与标定误差下的稳态偏差。
- L2 进阶稳健版（减速前馈 + 反算抗饱和 PI + 连续重力 g*sin(坡角) + Jerk 平滑）：
    加入反算抗饱和积分（Back-Calculation Anti-Windup，不在坡道误清零积分）与连续重力前馈，直映踏板。
- L3 决赛高阶版（连续闭环必要减速度 a_req = -v^2/(2d) + 摩擦圆纵向限幅 + 3D 地图坡度前瞻 + PowertrainAdapter）：
    引入连续必要减速度闭环、弯道摩擦圆 ||a||<=5 预算分配，并独占挂载 `common/powertrain.py` 底盘逆动力学适配层！
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from ..common.geometry import clamp
from ..common.powertrain import PowertrainState, adapt_pedals_L3


@dataclass
class LongitudinalState:
    """纵向控制器跨帧状态（诊断属性与 PowertrainState 对齐）。"""

    integ: float = 0.0
    prev_err: float = 0.0
    prev_acc_cmd: float = 0.0
    last_gear: int = 1
    prev_brake_cmd: float = 0.0
    pt: PowertrainState = field(default_factory=PowertrainState)

    @property
    def thr_scale(self) -> float:
        return self.pt.thr_scale

    @property
    def brk_scale(self) -> float:
        return self.pt.brk_scale

    @property
    def upshift_stall_s(self) -> float:
        return self.pt.upshift_stall_s

    def reset(self) -> None:
        self.integ = 0.0
        self.prev_err = 0.0
        self.prev_acc_cmd = 0.0
        self.last_gear = 1
        self.prev_brake_cmd = 0.0
        self.pt.reset()

    def soft_reset(self) -> None:
        """连续场景切关时清零速度误差积分，保留 L3 底盘在线辨识参数与踏板连续性。"""
        self.integ = 0.0
        self.prev_err = 0.0
        self.pt.soft_reset()


def _cruise_brake_deadband(cmd, ego_speed: float) -> float:
    """巡航跟线保留滑行死区，轻微超调先松油滑行，不让油门刹车高频交替抽搐。"""
    if cmd.mode == "TRACK" and cmd.stop_dist is None and ego_speed < cmd.speed_ceiling - 0.45:
        return 0.50
    return 0.05


def _map_acc_to_pedals(
    act_acc: float,
    ego_speed: float,
    v_ref: float,
    speed_ceiling: float,
    gravity_comp: float,
    cfg,
    brake_deadband: float = 0.05,
) -> tuple[float, float]:
    """把期望执行器加速度线性映射为 (throttle, brake)。
    【关键修复】硬限速护盾采用 `max(brk, ceil_brk)`，绝不削弱 STOP/HOLD/下坡泊车请求的更大制动力（根除 S24 倒溜失控）！
    """
    if v_ref <= 0.03 and ego_speed < 0.12:
        thr, brk = 0.0, 1.0
    elif act_acc >= 0.03:
        thr, brk = clamp(act_acc * cfg.throttle_gain, 0.0, 1.0), 0.0
    elif act_acc <= -brake_deadband:
        eff_dec = -act_acc - max(0.0, brake_deadband - 0.05) * 0.5
        thr, brk = 0.0, clamp(max(0.0, eff_dec) * cfg.brake_gain, 0.0, 1.0)
    else:
        thr, brk = 0.0, 0.0

    # 硬限速防超调护盾：只收油并取更大刹车，绝不把正在刹停的满刹压低到 0.50！
    if ego_speed >= speed_ceiling - 0.14:
        over = ego_speed - (speed_ceiling - 0.14)
        ceil_brk = clamp(over * 0.35 + max(0.0, -gravity_comp * cfg.brake_gain), 0.0, 0.85)
        thr = 0.0
        brk = max(brk, ceil_brk)
    elif ego_speed >= speed_ceiling - 0.30 and thr > 0.0:
        fade = clamp((speed_ceiling - 0.14 - ego_speed) / 0.16, 0.0, 1.0)
        thr *= fade

    return thr, brk


# ==============================================================================
# 【L1 基础易懂版】：纯比例 P 控制 + 高中物理刹车公式 v = sqrt(2*a*d)（直映踏板）
# ==============================================================================
def compute_longitudinal_L1(ego, cmd, dt: float, cfg, state: LongitudinalState) -> tuple[float, float, float]:
    """【原理一句话】套 v = sqrt(2*a*d) 算接近停车点的目标速度，再用 a = kp * (v_ref - v) 直映油门刹车。"""
    base_v = max(0.0, min(cmd.target_speed, cmd.speed_ceiling))
    v_ref = base_v

    if cmd.mode == "HOLD" or (cmd.stop_dist is not None and cmd.stop_dist <= cfg.stop_pos_tol + 0.02):
        v_ref = 0.0
    elif cmd.stop_dist is not None:
        d_rem = max(0.0, cmd.stop_dist)
        if d_rem <= 1.2:
            v_stop = 0.08 + 0.75 * max(0.0, d_rem - cfg.stop_pos_tol)
        else:
            v_join = 0.08 + 0.75 * (1.2 - cfg.stop_pos_tol)
            v_stop = math.sqrt(v_join * v_join + 2.0 * 1.15 * (d_rem - 1.2))
        v_ref = min(base_v, v_stop)

    err = v_ref - ego.speed
    raw_acc = cfg.kp_v * err
    if cmd.mode == "HOLD" and ego.speed >= 0.08:
        raw_acc = min(raw_acc, -1.8)
    elif cmd.stop_dist is not None and v_ref < base_v and ego.speed > v_ref + 0.08 and ego.speed > 0.25:
        raw_acc -= 0.45

    max_dec = cfg.emergency_decel if cmd.mode == "EMERGENCY" else cfg.comfort_decel
    kin_acc = clamp(raw_acc, -max_dec, cfg.max_accel)
    state.prev_acc_cmd = kin_acc

    # 简易线性坡度近似（0.17 ≈ g*pi/180）
    gear_dir = -1.0 if cmd.gear == 2 else 1.0
    gravity_comp = (0.17 * clamp(ego.pitch_deg, -25.0, 25.0)) * gear_dir
    act_acc = kin_acc + gravity_comp

    thr, brk = _map_acc_to_pedals(
        act_acc, ego.speed, v_ref, cmd.speed_ceiling, gravity_comp, cfg,
        brake_deadband=_cruise_brake_deadband(cmd, ego.speed),
    )
    return thr, brk, kin_acc


# ==============================================================================
# 【L2 进阶稳健版】：减速前馈 + 反算抗饱和 PI + 连续重力 g*sin(pitch) + Jerk 限幅（直映踏板）
# ==============================================================================
def compute_longitudinal_L2(ego, cmd, dt: float, cfg, state: LongitudinalState) -> tuple[float, float, float]:
    """【为什么升 L2？】加入运动学减速度前馈 + 标准反算抗饱和（Back-Calculation）PI + 精确正弦坡道补偿。"""
    base_v = max(0.0, min(cmd.target_speed, cmd.speed_ceiling))
    v_ref = base_v
    ff_acc = 0.0

    in_stop_tol = cmd.stop_dist is not None and cmd.stop_dist <= cfg.stop_pos_tol
    if cmd.mode == "HOLD" or in_stop_tol:
        v_ref = 0.0
        ff_acc = -1.80
    elif cmd.stop_dist is not None:
        d_rem = max(0.0, cmd.stop_dist)
        tol = cfg.stop_pos_tol
        if d_rem <= 1.20:
            v_stop = 0.10 + 0.85 * max(0.0, d_rem - tol)
            if v_stop <= base_v:
                v_ref = v_stop
                ff_acc = -0.85 * ego.speed * min(1.0, (ego.speed / max(v_stop, 0.15)) ** 2)
        else:
            v_join = 0.10 + 0.85 * (1.20 - tol)
            v_stop = math.sqrt(v_join * v_join + 2.0 * 1.35 * (d_rem - 1.20))
            if v_stop <= base_v:
                v_ref = v_stop
                ff_acc = -1.35 * min(1.0, (ego.speed / max(v_stop, 0.30)) ** 2)

    err = v_ref - ego.speed
    max_dec = cfg.emergency_decel if cmd.mode == "EMERGENCY" else cfg.comfort_decel * 1.20

    # 标准反算抗饱和（Back-Calculation Anti-Windup）：限幅饱和时不盲目累加积分，且绝不在坡道过零误清稳态补偿积分！
    unsat_acc = ff_acc + cfg.kp_v * err + cfg.ki_v * state.integ
    sat_acc = clamp(unsat_acc, -max_dec, cfg.max_accel)
    aw_corr = (sat_acc - unsat_acc) * 0.85
    state.integ = clamp(state.integ + (err + aw_corr) * dt, -3.5, 3.5)
    state.prev_err = err

    max_da = cfg.max_jerk * dt
    kin_acc = clamp(sat_acc, state.prev_acc_cmd - max_da, state.prev_acc_cmd + max_da)
    state.prev_acc_cmd = kin_acc

    gear_dir = -1.0 if cmd.gear == 2 else 1.0
    pitch_deg = clamp(ego.pitch_deg, -25.0, 25.0)
    gravity_comp = 9.81 * math.sin(math.radians(pitch_deg)) * gear_dir
    act_acc = kin_acc + gravity_comp

    thr, brk = _map_acc_to_pedals(
        act_acc, ego.speed, v_ref, cmd.speed_ceiling, gravity_comp, cfg,
        brake_deadband=_cruise_brake_deadband(cmd, ego.speed),
    )
    return thr, brk, kin_acc


# ==============================================================================
# 【L3 决赛高阶版】：连续必要减速度 a_req = -v^2/(2d) + 摩擦圆限幅 + 3D 坡道前瞻 + PowertrainAdapter
# ==============================================================================
def compute_longitudinal_L3(ego, cmd, dt: float, cfg, state: LongitudinalState) -> tuple[float, float, float]:
    """【为什么升 L3？】
    1. 定点停车直接跟踪连续闭环必要减速度 `a_req = -v^2 / (2*d_eff)`，天然抵消执行器滞后与增益偏差；
    2. 纵横摩擦圆联合约束：`a_lon^2 + a_lat^2 <= total_acc_budget^2 (< 5.0^2)`，弯道高速也不丢 +10 平顺分；
    3. 融合 3D 静态地图坡度前瞻 + 反算抗饱和 PID，并输出给 `PowertrainAdapter` 精确驱动非线性实车底盘！
    """
    base_v = max(0.0, min(cmd.target_speed, cmd.speed_ceiling))
    v_ref = base_v
    ff_acc = 0.0

    # 1) 摩擦圆分配当前允许的最大纵向加减速度
    cur_k = abs(getattr(cmd, "path_curvature", 0.0))
    a_budget = getattr(cfg, "total_acc_budget", 3.90)
    a_lat_now = min(a_budget * 0.90, (ego.speed ** 2) * cur_k)
    a_lon_fc = math.sqrt(max(0.65, a_budget ** 2 - a_lat_now ** 2))
    max_acc_eff = min(cfg.max_accel, a_lon_fc)
    max_dec_eff = cfg.emergency_decel if cmd.mode == "EMERGENCY" else min(cfg.comfort_decel * 1.25, max(1.4, a_lon_fc))

    # 2) 连续闭环必要减速度停车器 a_req = -v^2 / (2 * d_eff)
    in_stop_tol = cmd.stop_dist is not None and cmd.stop_dist <= cfg.stop_pos_tol
    if cmd.mode == "HOLD" or in_stop_tol:
        v_ref = 0.0
        ff_acc = -2.00
    elif cmd.stop_dist is not None:
        lag_margin = min(0.52, ego.speed * cfg.long_lag_comp_s * 0.42) if cmd.stop_dist > 1.05 else 0.0
        d_rem = max(0.0, cmd.stop_dist - lag_margin)
        tol = min(cfg.stop_pos_tol, 0.03)
        # 连续光滑速度包络（末段 0.9m 有限时间线性收敛至 0，远端按 1.35 m/s^2 C1 相切衔接）
        d_lin = 0.90
        k_lin = 0.92
        v_join = 0.08 + k_lin * (d_lin - tol)
        if d_rem <= d_lin:
            v_stop = 0.08 + k_lin * max(0.0, d_rem - tol)
        else:
            v_stop = math.sqrt(v_join * v_join + 2.0 * 1.35 * (d_rem - d_lin))

        if v_stop <= base_v:
            v_ref = v_stop
            # 真实闭环必要减速度 a_req = -v^2 / (2*d)（车速偏快时自动加大前馈，偏慢时自动减小）
            a_req = -(ego.speed * ego.speed) / (2.0 * max(d_rem, 0.08))
            ff_acc = clamp(a_req, -max_dec_eff, 0.0)

    # 3) 反算抗饱和 PID（保留坡道与增益失配稳态积分）
    err = v_ref - ego.speed
    deriv = clamp((err - state.prev_err) / max(dt, 0.02), -8.0, 8.0)
    state.prev_err = err

    unsat_acc = ff_acc + cfg.kp_v * err + cfg.ki_v * state.integ + cfg.kd_v * deriv
    sat_acc = clamp(unsat_acc, -max_dec_eff, max_acc_eff)
    aw_corr = (sat_acc - unsat_acc) * 0.90
    state.integ = clamp(state.integ + (err + aw_corr) * dt, -3.5, 3.5)

    max_da = cfg.max_jerk * dt
    kin_acc = clamp(sat_acc, state.prev_acc_cmd - max_da, state.prev_acc_cmd + max_da)
    state.prev_acc_cmd = kin_acc

    # 4) 融合当前实测坡角与静态 3D 地图前瞻坡角（消除进出坡道滞后）
    gear_dir = -1.0 if cmd.gear == 2 else 1.0
    map_p = getattr(ego, "map_pitch_ahead_deg", None)
    eff_pitch_deg = (
        clamp(0.70 * ego.pitch_deg + 0.30 * map_p, -25.0, 25.0)
        if (map_p is not None and abs(map_p) >= 2.0)
        else clamp(ego.pitch_deg, -25.0, 25.0)
    )
    gravity_comp = 9.81 * math.sin(math.radians(eff_pitch_deg)) * gear_dir
    act_acc = kin_acc + gravity_comp

    # 下坡倒车纯刹车闭环调制（如 S24 15° 斜坡平行泊车：重力已提供 2.54 m/s^2 后退驱动，油门恒 0 靠刹车精确控速）
    if cmd.gear == 2 and (eff_pitch_deg * gear_dir) <= -4.5 and act_acc < 0.0:
        raw_thr = 0.0
        raw_brk = clamp((-act_acc) * cfg.brake_gain, 0.0, 1.0)
    else:
        raw_thr, raw_brk = _map_acc_to_pedals(
            act_acc, ego.speed, v_ref, cmd.speed_ceiling, gravity_comp, cfg,
            brake_deadband=_cruise_brake_deadband(cmd, ego.speed),
        )

    thr, brk = adapt_pedals_L3(ego, cmd, cmd.gear, kin_acc, raw_thr, raw_brk, dt, cfg, state.pt)
    return thr, brk, kin_acc


# ==============================================================================
# 统一调度入口（仅含基础物理换挡停稳与驻车锁死；底盘非线性适配由 L3 独占）
# ==============================================================================
def compute_longitudinal(ego, cmd, dt: float, cfg, state: LongitudinalState) -> tuple[float, float, int]:
    """返回 (throttle, brake, actual_gear_int)。"""
    dt = max(dt, 1e-3)
    desired_gear = cmd.gear
    is_l3 = cfg.speed_level == "L3"
    pt = state.pt

    # 1) 换挡零速安全互锁（防止行驶中直接 D<->R 变速箱反拖冲击）
    on_slope = abs(ego.pitch_deg) >= 4.5
    if desired_gear == 3 and cmd.mode == "HOLD":
        shift_v_lim = 0.25 if state.prev_brake_cmd >= 0.90 else (0.11 if (is_l3 and pt.high_gain_chassis and not on_slope) else 0.16)
    else:
        shift_v_lim = 0.05 if (is_l3 and pt.high_gain_chassis) else 0.18

    if desired_gear != state.last_gear and ego.speed > shift_v_lim:
        if is_l3 and pt.high_gain_chassis and on_slope:
            last_dir = -1.0 if state.last_gear == 2 else 1.0
            uphill_shift = (ego.pitch_deg * last_dir) >= 4.5
            brk_target, brk_rate = (0.030, 0.28) if uphill_shift else (0.13, 0.40)
        elif is_l3 and pt.high_gain_chassis:
            brk_target, brk_rate = 0.075, 0.35
        else:
            brk_target, brk_rate = 0.50, 2.4
        brk = clamp(brk_target, 0.0, state.prev_brake_cmd + brk_rate * dt)
        state.prev_brake_cmd = brk
        pt.prev_throttle = 0.0
        pt.prev_brake = brk
        return 0.0, brk, state.last_gear

    if desired_gear != state.last_gear:
        state.integ = 0.0
        state.prev_err = 0.0
        state.prev_acc_cmd = 0.0
        brk_init = 1.0 if (desired_gear == 3 and cmd.mode == "HOLD") else 0.0
        state.prev_brake_cmd = brk_init
        pt.prev_throttle = 0.0
        pt.prev_brake = brk_init
        pt.launch_stuck_s = 0.0
        pt.upshift_stall_s = 0.0
        if desired_gear != 1:
            pt.in_high_gear = False
        state.last_gear = desired_gear

    # 2) 静止驻停锁死保护
    in_stop_tol = cmd.stop_dist is not None and cmd.stop_dist <= cfg.stop_pos_tol + 0.05
    v_goal = max(0.0, min(cmd.target_speed, cmd.speed_ceiling))
    want_standstill = (cmd.mode == "HOLD") or in_stop_tol or (v_goal <= 0.03)
    lock_v_thresh = 0.09 if (on_slope or (is_l3 and pt.high_gain_chassis)) else 0.13
    already_locked = want_standstill and (state.last_gear == 3 or state.prev_brake_cmd >= 0.95) and ego.speed < 0.38
    if already_locked or (want_standstill and ego.speed < lock_v_thresh):
        state.integ = 0.0
        state.prev_acc_cmd = 0.0
        state.prev_brake_cmd = 1.0
        pt.prev_throttle = 0.0
        pt.prev_brake = 1.0
        pt.launch_stuck_s = 0.0
        pt.upshift_stall_s = 0.0
        lock_gear = 3 if (is_l3 and pt.high_gain_chassis) else desired_gear
        if lock_gear == 3:
            pt.in_high_gear = False
        state.last_gear = lock_gear
        return 0.0, 1.0, lock_gear

    # 3) 按配置调用真正独立的 L1 / L2 / L3 控制律
    if cfg.speed_level == "L1":
        thr, brk, _ = compute_longitudinal_L1(ego, cmd, dt, cfg, state)
    elif cfg.speed_level == "L2":
        thr, brk, _ = compute_longitudinal_L2(ego, cmd, dt, cfg, state)
    else:
        thr, brk, _ = compute_longitudinal_L3(ego, cmd, dt, cfg, state)

    state.prev_brake_cmd = brk
    return thr, brk, desired_gear
