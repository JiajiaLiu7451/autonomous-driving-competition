"""==================== 算法模块 1：横向转向控制（L1 -> L2 -> L3 阶梯对比） ====================

本文件把「怎么打方向盘」统一建立在**阿克曼后轴运动学基准点 `(rear_x, rear_y)`** 上，拆为 3 个清晰等级：
- L1 基础直觉版（后轴纯跟踪 Pure Pursuit）：
    盯着前方预瞄点，1 个三角公式 `delta = atan(2*L*sin(alpha)/ld)` 全搞定！
- L2 进阶稳健版（纯跟踪几何基角 + 完整 Stanley 航向/横向纠偏 + 车身四角实线护栏）：
    同时利用「横向偏离 lat_err」与「航向误差 heading_err」做阻尼纠偏，解决长弯稳态漂移与变道超调。
- L3 决赛高阶版（车速调度离散 LQR + 样条曲率前馈 + main_vehicle.steering 真实转角滞后预测）：
    在线预解离散代数 Riccati 方程（DARE）获取最优反馈增益 `[k_y(v), k_psi(v)]`，配合三次样条曲率前馈 `atan(L*kappa)`
    与平台原生 `main_vehicle.steering` 真实执行器反馈预测延迟后的后轴误差，前进与倒车统一一套最优控制框架！
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..common.geometry import clamp, dist, wrap_pi

# 车速调度的离散 LQR 增益缓存表: key -> (k_lat, k_yaw)
_LQR_GAIN_CACHE: dict[tuple[float, float, float, int], tuple[float, float]] = {}


@dataclass
class LateralState:
    """保存上一帧转向指令与离线一阶执行器转角估计（当平台未填充 steering 反馈时自动启用）。"""

    prev_steer: float = 0.0
    est_delta_act: float = 0.0

    def reset(self) -> None:
        self.prev_steer = 0.0
        self.est_delta_act = 0.0


def _rear_xy(ego) -> tuple[float, float]:
    """统一获取车辆后轴中心世界坐标。"""
    if hasattr(ego, "rear_x") and hasattr(ego, "rear_y"):
        return float(ego.rear_x), float(ego.rear_y)
    d_rear = float(getattr(ego, "rear_offset", 0.0))
    return ego.x - d_rear * math.cos(ego.yaw), ego.y - d_rear * math.sin(ego.yaw)


def solve_kinematic_lqr_gains(
    speed_mps: float,
    wheelbase: float,
    q_lat: float = 2.60,
    q_yaw: float = 4.20,
    r_steer: float = 1.15,
) -> tuple[float, float]:
    """纯标准库求解后轴运动学误差系统 x = [e_y, e_psi]^T 的离散时间 LQR 最优反馈增益 (k_lat, k_yaw)。

    连续误差方程（围绕参考曲率前馈 delta_ff = atan(L*kappa) 线性化）：
        de_y / dt   = v * e_psi
        de_psi / dt = (v / L) * (delta - delta_ff)
    零阶保持离散化 (步长 h = 0.04s) 后迭代 2x2 对称 Riccati 方程 36 步收敛至机器精度。
    """
    v_bin = int(round(clamp(abs(speed_mps), 0.5, 18.0) * 2.0))
    key = (round(q_lat, 2), round(q_yaw, 2), round(r_steer, 2), v_bin)
    cached = _LQR_GAIN_CACHE.get(key)
    if cached is not None:
        return cached

    v = max(0.5, v_bin * 0.5)
    L = max(1.0, wheelbase)
    h = 0.04
    a01 = v * h
    b0 = 0.5 * (v * v) * (h * h) / L
    b1 = (v * h) / L
    # 高速自动温和增大控制权重 R(v)，兼顾低速急弯紧贴与 55km/h 巡航丝滑不画龙
    r_eff = max(0.1, r_steer * (1.0 + 0.022 * v * v))

    p00, p01, p11 = q_lat, 0.0, q_yaw
    for _ in range(36):
        # A^T * P * A
        apa00 = p00
        apa01 = p00 * a01 + p01
        apa11 = a01 * (p00 * a01 + 2.0 * p01) + p11
        # P * B
        pb0 = p00 * b0 + p01 * b1
        pb1 = p01 * b0 + p11 * b1
        # A^T * (P * B)
        atpb0 = pb0
        atpb1 = a01 * pb0 + pb1
        denom = r_eff + b0 * pb0 + b1 * pb1
        inv_d = 1.0 / max(denom, 1e-9)
        p00 = q_lat + apa00 - (atpb0 * atpb0) * inv_d
        p01 = apa01 - (atpb0 * atpb1) * inv_d
        p11 = q_yaw + apa11 - (atpb1 * atpb1) * inv_d

    pb0 = p00 * b0 + p01 * b1
    pb1 = p01 * b0 + p11 * b1
    atpb0 = pb0
    atpb1 = a01 * pb0 + pb1
    inv_d = 1.0 / max(r_eff + b0 * pb0 + b1 * pb1, 1e-9)
    k_lat = atpb0 * inv_d
    k_yaw = atpb1 * inv_d
    res = (k_lat, k_yaw)
    _LQR_GAIN_CACHE[key] = res
    return res


# ==============================================================================
# 【L1 基础易懂版】：统一后轴纯跟踪（Pure Pursuit）
# ==============================================================================
def compute_steer_L1(ego, cmd, cfg) -> float:
    """【原理一句话】以后轴 (rx, ry) 为基准盯着前方预瞄点 (lx, ly)，套纯跟踪三角公式。"""
    lx, ly = cmd.lookahead
    rx, ry = _rear_xy(ego)
    if cmd.gear == 2:
        ld = max(dist(rx, ry, lx, ly), 1.35)
        rev_heading = wrap_pi(ego.yaw + math.pi)
        alpha_rev = wrap_pi(math.atan2(ly - ry, lx - rx) - rev_heading)
        delta = -math.atan2(2.0 * cfg.wheelbase * math.sin(alpha_rev), ld)
    else:
        ld = max(dist(rx, ry, lx, ly), 1.50)
        alpha = wrap_pi(math.atan2(ly - ry, lx - rx) - ego.yaw)
        delta = math.atan2(2.0 * cfg.wheelbase * math.sin(alpha), ld)

    return clamp((delta / cfg.max_steer_rad) * cfg.steer_sign, -1.0, 1.0)


# ==============================================================================
# 【L2 进阶稳健版】：纯跟踪 + 完整 Stanley（横向偏离 + 航向误差阻尼）+ 四角实线护栏
# ==============================================================================
def compute_steer_L2(ego, cmd, cfg) -> float:
    """【为什么从 L1 升级到 L2？】
    补齐完整 Stanley 的两项反馈：
    1. 横向偏离纠偏 `atan(-k * lat_err / (v + 2.0))`：消除长弧 U 弯/环弯切内线稳态误差；
    2. 航向误差阻尼 `k_h * wrap_pi(path_yaw - ego.yaw)`：抑制连续 S 弯和变道收尾时的航向超调摆动；
    3. 叠加车身四角实线边界排斥角 `border_nudge`。
    """
    lx, ly = cmd.lookahead
    rx, ry = _rear_xy(ego)

    if cmd.gear == 2:
        ld = max(dist(rx, ry, lx, ly), 1.25)
        rev_heading = wrap_pi(ego.yaw + math.pi)
        alpha_rev = wrap_pi(math.atan2(ly - ry, lx - rx) - rev_heading)
        delta_pp = -math.atan2(2.0 * cfg.wheelbase * math.sin(alpha_rev), ld)
        if cmd.has_rev_ref:
            epsi_rev = wrap_pi(rev_heading - cmd.path_yaw)
            lat_rev = math.atan2(0.75 * cmd.lat_err, ego.speed + 1.2)
            delta = 0.78 * delta_pp + 0.22 * clamp(0.65 * epsi_rev + lat_rev, -cfg.max_steer_rad, cfg.max_steer_rad)
        else:
            delta = delta_pp
        return clamp((delta / cfg.max_steer_rad) * cfg.steer_sign, -1.0, 1.0)

    ld = max(dist(rx, ry, lx, ly), 1.25)
    alpha = wrap_pi(math.atan2(ly - ry, lx - rx) - ego.yaw)
    delta_pp = math.atan2(2.0 * cfg.wheelbase * math.sin(alpha), ld)

    heading_err = wrap_pi(cmd.path_yaw - ego.yaw)
    lat_corr = math.atan2(-cfg.stanley_k * cmd.lat_err, ego.speed + 2.0)
    # 进急弯预打轮阶段（后轴尚在直道但预瞄已入弯，heading_err 与 alpha 异号）不压制入弯角；出弯/换道收尾同号时全额阻尼防超调
    k_head = 0.0 if (heading_err * alpha < -0.002 and abs(alpha) > 0.10) else (getattr(cfg, "stanley_heading_gain", 0.65) * 0.35)

    delta = delta_pp + k_head * heading_err + 0.55 * lat_corr + cmd.border_nudge
    return clamp((delta / cfg.max_steer_rad) * cfg.steer_sign, -1.0, 1.0)


# ==============================================================================
# 【L3 决赛高阶版】：车速调度离散 LQR + 样条曲率前馈 + 真实转角反馈滞后预测
# ==============================================================================
def compute_steer_L3(ego, cmd, dt: float, cfg, state: LateralState) -> float:
    """【为什么从 L2 升级到 L3？】
    1. 优先读取平台原生 `main_vehicle.steering` 真实前轮反馈（无反馈时自动启用一阶执行器状态观测器），
       向前积分预测 `steer_predict_dt` 后的后轴位姿与误差 `(e_y_pred, e_psi_pred)`，精准抵消转向滞后；
    2. 样条解析曲率前馈 `delta_ff = atan(L * kappa)` 直接给出零稳态误差的理论阿克曼前轮转角；
    3. 离散 LQR 最优状态反馈 `-k_lat(v)*e_y - k_yaw(v)*e_psi` 替代人工硬凑的混合权重，弯道与泊车共用一套理论最优律！
    """
    lx, ly = cmd.lookahead
    rx, ry = _rear_xy(ego)

    # 1) 获取真实当前前轮物理转角 delta_act (rad)
    if getattr(ego, "has_steer_feedback", False):
        delta_act = float(ego.actual_steering) * cfg.max_steer_rad * cfg.steer_sign
        state.est_delta_act = delta_act
    else:
        cmd_prev_delta = state.prev_steer * cfg.max_steer_rad * cfg.steer_sign
        tau_s = max(0.03, cfg.steer_predict_dt)
        state.est_delta_act += (cmd_prev_delta - state.est_delta_act) * min(1.0, max(dt, 1e-3) / tau_s)
        delta_act = state.est_delta_act

    k_lat, k_yaw = solve_kinematic_lqr_gains(
        ego.speed,
        cfg.wheelbase,
        q_lat=getattr(cfg, "lqr_q_lat", 2.60),
        q_yaw=getattr(cfg, "lqr_q_yaw", 4.20),
        r_steer=getattr(cfg, "lqr_r_steer", 1.15),
    )

    if cmd.gear == 2:
        # 倒车后轴滞后预测 + 预瞄曲率前馈 + LQR 误差反馈
        t_pred = clamp(cfg.steer_predict_dt * 0.70, 0.03, 0.10)
        v_rev = -ego.speed
        yaw_p = wrap_pi(ego.yaw + (v_rev / cfg.wheelbase) * math.tan(delta_act) * t_pred)
        mid_yaw = wrap_pi(ego.yaw + 0.5 * wrap_pi(yaw_p - ego.yaw))
        rx_p = rx + v_rev * math.cos(mid_yaw) * t_pred
        ry_p = ry + v_rev * math.sin(mid_yaw) * t_pred

        ld = max(dist(rx_p, ry_p, lx, ly), 1.30)
        rev_heading = wrap_pi(yaw_p + math.pi)
        alpha_rev = wrap_pi(math.atan2(ly - ry_p, lx - rx_p) - rev_heading)
        delta_pp = -math.atan2(2.0 * cfg.wheelbase * math.sin(alpha_rev), ld)

        if cmd.has_rev_ref:
            rev_path_yaw = wrap_pi(cmd.path_yaw)
            epsi_now = wrap_pi(wrap_pi(ego.yaw + math.pi) - rev_path_yaw)
            epsi_p = wrap_pi(rev_heading - rev_path_yaw)
            ey_p = cmd.lat_err + ego.speed * math.sin(0.5 * (epsi_now + epsi_p)) * t_pred
            # 倒车时方向盘左打(delta>0)使车尾朝向角顺时针减小，反馈符号与前进挡相反
            delta_fb = clamp(0.65 * k_lat * ey_p + 0.55 * k_yaw * epsi_p, -0.35, 0.35)
            delta = delta_pp + 0.45 * delta_fb
        else:
            delta = delta_pp
        return clamp((delta / cfg.max_steer_rad) * cfg.steer_sign, -1.0, 1.0)

    # 前进挡高阶 LQR 控制：
    # 2) 用真实前轮转角 delta_act 前向预测 pred_dt 后的后轴位姿与横向/航向误差
    pred_dt = clamp(cfg.steer_predict_dt * 0.80, 0.03, 0.12) if ego.speed > 1.2 else 0.03
    dyaw_ego = (ego.speed / cfg.wheelbase) * math.tan(delta_act) * pred_dt
    yaw_p = wrap_pi(ego.yaw + dyaw_ego)
    mid_yaw = wrap_pi(ego.yaw + 0.5 * dyaw_ego)
    rx_p = rx + ego.speed * math.cos(mid_yaw) * pred_dt
    ry_p = ry + ego.speed * math.sin(mid_yaw) * pred_dt

    # 3) 预瞄弦曲率与三次样条解析曲率融合前馈（兼容单模块混合测试 --level 1 --steer L3）
    ld = max(dist(rx_p, ry_p, lx, ly), 1.35)
    alpha_p = wrap_pi(math.atan2(ly - ry_p, lx - rx_p) - yaw_p)
    kappa_chord = 2.0 * math.sin(alpha_p) / ld
    if abs(cmd.path_curvature) > 1e-5:
        kappa_ref = clamp(0.75 * cmd.path_curvature + 0.25 * kappa_chord, -0.38, 0.38)
    else:
        kappa_ref = clamp(kappa_chord, -0.38, 0.38)
    delta_ff = math.atan(cfg.wheelbase * kappa_ref)

    # 4) 预测时刻的路径切向角变化与误差向量 [ey_p, epsi_p]
    epsi_now = wrap_pi(ego.yaw - cmd.path_yaw)
    path_yaw_p = wrap_pi(cmd.path_yaw + ego.speed * cmd.path_curvature * pred_dt)
    epsi_p = wrap_pi(yaw_p - path_yaw_p)
    ey_p = cmd.lat_err + ego.speed * math.sin(0.5 * (epsi_now + epsi_p)) * pred_dt

    # 5) LQR 状态反馈 + 样条曲率前馈 + 车身四角实线护栏（大横向偏差时用软饱和防猛打轮）
    ey_eff = math.copysign(1.4 * math.tanh(abs(ey_p) / 1.4), ey_p)
    delta_lqr = delta_ff - k_lat * ey_eff - k_yaw * epsi_p + cmd.border_nudge
    return clamp((delta_lqr / cfg.max_steer_rad) * cfg.steer_sign, -1.0, 1.0)


# ==============================================================================
# 统一调度入口（自动读取 cfg.steer_level，施加方向盘最大角速度限幅）
# ==============================================================================
def compute_steering(ego, cmd, dt: float, cfg, state: LateralState) -> float:
    """按配置选择 L1 / L2 / L3 转向算法，并施加方向盘最大转速限幅。"""
    if cmd.direct_steer is not None:
        raw_steer = clamp(cmd.direct_steer * cfg.steer_sign, -1.0, 1.0)
    elif cfg.steer_level == "L1":
        raw_steer = compute_steer_L1(ego, cmd, cfg)
    elif cfg.steer_level == "L2":
        raw_steer = compute_steer_L2(ego, cmd, cfg)
    else:
        raw_steer = compute_steer_L3(ego, cmd, dt, cfg, state)

    max_ds = cfg.max_steer_rate * max(dt, 1e-3)
    steering = clamp(raw_steer, state.prev_steer - max_ds, state.prev_steer + max_ds)
    state.prev_steer = steering
    return steering
