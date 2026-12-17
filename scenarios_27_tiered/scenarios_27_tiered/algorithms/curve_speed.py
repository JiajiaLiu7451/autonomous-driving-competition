"""==================== 算法模块 3：弯道降速与全局速度剖面规划（L1 -> L2 -> L3 阶梯对比） ====================

本文件把「前面有弯道应该开多快」拆成 3 个清晰等级：
- L1 基础直觉版（折线拐角查表降速）：
    看前方路线拐了多少度，查 `tuning_panel.py` 的 4 行表格限速，再按 `v = sqrt(v_弯^2 + 2*a*距离)` 提前减速。
- L2 进阶稳健版（三点外接圆曲率扫描）：
    扫描前方窗口内最大曲率 `kappa = 1/R`，连续计算过弯极速 `v = sqrt(a_lat / kappa)`。
- L3 决赛高阶版（三次样条固定网格 + 前向/后向两遍速度规划 + 纵横摩擦圆 ||a||<=5 联合约束）：
    在 `set_path` 时一次性对整条样条参考线做后向制动遍 + 前向加速遍，并施加摩擦圆 `a_lat^2 + a_lon^2 <= a_budget^2`：
    1) 彻底消灭移动网格扫折线导致的 `v_target` 单帧 5m/s 锯齿跳变（实车每帧查询 O(1)）；
    2) 不再被单个尖峰曲率拖慢全程，竞速档出弯提速更快且严保 +10 平顺加分；
    3) 同步输出样条解析有符号曲率 `ff_kappa` 给 L3 横向 LQR 做阿克曼曲率前馈！
"""

from __future__ import annotations

import math
from typing import Sequence

from ..common.geometry import (
    Point2D,
    SplineReferencePath,
    clamp,
    corner_angle_deg,
    point_at_arc_length,
    signed_curvature,
    three_point_curvature,
)


def max_curvature_ahead(
    path: Sequence[Point2D],
    s_table: Sequence[float],
    cur_s: float,
    lookahead_m: float = 26.0,
    chord_m: float = 2.4,
) -> tuple[float, float]:
    """扫描前方 lookahead_m 范围内的最大曲率及距离 (max_kappa, dist_to_peak)。"""
    if len(path) < 3 or not s_table:
        return 0.0, 0.0
    max_k = 0.0
    peak_ds = 0.0
    end_s = min(s_table[-1] - chord_m, cur_s + lookahead_m)
    probe_s = max(chord_m, cur_s)
    while probe_s <= end_s + 1e-6:
        p0 = point_at_arc_length(path, s_table, max(0.0, probe_s - chord_m))[:2]
        p1 = point_at_arc_length(path, s_table, probe_s)[:2]
        p2 = point_at_arc_length(path, s_table, min(s_table[-1], probe_s + chord_m))[:2]
        k = three_point_curvature(p0, p1, p2)
        if k > max_k:
            max_k = k
            peak_ds = max(0.0, probe_s - cur_s)
        probe_s += 1.2
    return max_k, peak_ds


# ==============================================================================
# 【L1 基础易懂版】：折线拐角查表降速
# ==============================================================================
def compute_curve_speed_L1(
    path: Sequence[Point2D],
    s_table: Sequence[float],
    cur_s: float,
    cfg,
    a_lat_override: float | None = None,
    scan_ahead_m: float = 24.0,
) -> tuple[float, float, float]:
    """每隔 1.6m 往前量一段折线拐角，查 `tuning_panel.py` 的 4 行表格限速。"""
    if len(path) < 3 or not s_table:
        return cfg.cruise_speed, 0.0, 0.0

    a_lat = a_lat_override if a_lat_override is not None else cfg.a_lat_max
    scale = math.sqrt(max(0.5, a_lat / 1.45))

    worst_deg = 0.0
    worst_ds = 0.0
    local_deg = 0.0
    chord = 2.4
    end_s = min(s_table[-1] - chord, cur_s + scan_ahead_m)
    probe_s = max(chord, cur_s)
    while probe_s <= end_s + 1e-6:
        p0 = point_at_arc_length(path, s_table, max(0.0, probe_s - chord))[:2]
        p1 = point_at_arc_length(path, s_table, probe_s)[:2]
        p2 = point_at_arc_length(path, s_table, min(s_table[-1], probe_s + chord))[:2]
        ang_deg = corner_angle_deg(p0, p1, p2)
        ds = max(0.0, probe_s - cur_s)
        if ang_deg > worst_deg:
            worst_deg = ang_deg
            worst_ds = ds
        if ds <= 10.0 and ang_deg > local_deg:
            local_deg = ang_deg
        probe_s += 1.6

    v_corner = cfg.cruise_speed
    for min_deg, speed_mps, _desc in cfg.l1_corner_table:
        if worst_deg >= min_deg:
            v_corner = max(1.85, speed_mps * scale)
            break

    dec_pre = cfg.comfort_decel * 0.68
    v_allow = math.sqrt(v_corner * v_corner + 2.0 * dec_pre * max(0.0, worst_ds - 2.0))
    local_k_approx = math.radians(local_deg) / max(chord, 1.0)
    return min(cfg.cruise_speed, v_allow), local_k_approx, 0.0


# ==============================================================================
# 【L2 进阶稳健版】：三点外接圆曲率扫描 + 提前减速包络
# ==============================================================================
def compute_curve_speed_L2(
    path: Sequence[Point2D],
    s_table: Sequence[float],
    cur_s: float,
    cfg,
    a_lat_override: float | None = None,
    scan_ahead_m: float = 26.0,
    ego_speed: float = 0.0,
) -> tuple[float, float, float]:
    """用圆周向心加速度公式 `v = sqrt(a_lat_max / max_kappa)` 连续计算弯道限速。"""
    a_lat = a_lat_override if a_lat_override is not None else cfg.a_lat_max
    eff_scan = max(scan_ahead_m, min(52.0, (ego_speed * ego_speed) / 4.2 + 6.0)) if ego_speed > 10.0 else scan_ahead_m
    max_k, ds_to_peak = max_curvature_ahead(path, s_table, cur_s, lookahead_m=eff_scan)
    local_k, _ = max_curvature_ahead(path, s_table, cur_s, lookahead_m=10.0)
    if max_k < 1e-3:
        return cfg.cruise_speed, local_k, 0.0
    if max_k > 0.14:
        a_lat = min(a_lat, 1.12)
    v_corner = max(1.85, math.sqrt(a_lat / max_k))
    dec_pre = cfg.comfort_decel * 0.66
    v_allow = math.sqrt(v_corner * v_corner + 2.0 * dec_pre * max(0.0, ds_to_peak - 2.2))
    return min(cfg.cruise_speed, v_allow), local_k, 0.0


# ==============================================================================
# 【L3 决赛高阶版】：一次性样条两遍速度剖面（含摩擦圆）O(1) 查表 + 解析有符号曲率前馈
# ==============================================================================
def compute_curve_speed_L3(
    path: Sequence[Point2D],
    s_table: Sequence[float],
    cur_s: float,
    ego_speed: float,
    cfg,
    a_lat_override: float | None = None,
    scan_ahead_m: float = 28.0,
    spline_ref: SplineReferencePath | None = None,
    v_profile: Sequence[float] | None = None,
) -> tuple[float, float, float]:
    """优先使用 `SplineReferencePath` 预计算的含摩擦圆两遍速度剖面（每帧 O(1) 无跳变）；无样条缓存时平滑回退。"""
    if spline_ref is not None and v_profile is not None and len(v_profile) == len(spline_ref.pts) and len(v_profile) >= 2:
        n = len(v_profile)
        # 1) 提前一个纵向执行器滞后距离读取两遍速度剖面，确保入弯前刹车已完全建立
        s_vel = clamp(cur_s + max(0.4, ego_speed * 0.18), 0.0, spline_ref.total_s)
        idx = int(clamp(s_vel / spline_ref.ds, 0, n - 2))
        while idx < n - 2 and spline_ref.s_grid[idx + 1] < s_vel:
            idx += 1
        seg = max(1e-6, spline_ref.s_grid[idx + 1] - spline_ref.s_grid[idx])
        r = clamp((s_vel - spline_ref.s_grid[idx]) / seg, 0.0, 1.0)
        v_prof_at_s = v_profile[idx] + (v_profile[idx + 1] - v_profile[idx]) * r

        # 2) 前方 10m 局部最大曲率（自适应预瞄距离用，固定网格切片无抖动）
        i0 = int(clamp(cur_s / spline_ref.ds, 0, n - 1))
        i1 = int(clamp((cur_s + 10.0) / spline_ref.ds, i0, n - 1))
        local_k = 0.0
        for j in range(i0, i1 + 1):
            ak = abs(spline_ref.kappas[j])
            if ak > local_k:
                local_k = ak

        # 3) 预测前视点处的样条解析有符号曲率（供 L3 横向 LQR 阿克曼前馈 delta_ff = atan(L*kappa)）
        s_ff = clamp(cur_s + max(0.7, ego_speed * cfg.steer_predict_dt), 0.0, spline_ref.total_s)
        _, _, _, ff_kappa = spline_ref.query_at_s(s_ff)
        return min(cfg.cruise_speed, v_prof_at_s), local_k, ff_kappa

    # 回退分支（供未构造 SplineReferencePath 的独立脚本直接调用）
    a_lat = a_lat_override if a_lat_override is not None else cfg.a_lat_max
    eff_scan = max(scan_ahead_m, min(52.0, (ego_speed * ego_speed) / 4.2 + 6.0)) if ego_speed > 10.0 else scan_ahead_m
    max_k, ds_to_peak = max_curvature_ahead(path, s_table, cur_s, lookahead_m=eff_scan)
    local_k, _ = max_curvature_ahead(path, s_table, cur_s, lookahead_m=10.0)

    s_ff = min(s_table[-1] - 1.5, cur_s + max(0.6, ego_speed * cfg.steer_predict_dt)) if s_table else 0.0
    chord_ff = 2.0 if local_k > 0.10 else 3.0
    if len(path) >= 3 and s_table and s_table[-1] > 2.0 * chord_ff:
        s_mid = max(chord_ff, min(s_table[-1] - chord_ff, s_ff))
        p0 = point_at_arc_length(path, s_table, s_mid - chord_ff)[:2]
        p1 = point_at_arc_length(path, s_table, s_mid)[:2]
        p2 = point_at_arc_length(path, s_table, s_mid + chord_ff)[:2]
        ff_kappa = signed_curvature(p0, p1, p2)
    else:
        ff_kappa = 0.0

    if max_k < 1e-3:
        return cfg.cruise_speed, local_k, ff_kappa
    if max_k > 0.16:
        a_lat = min(a_lat, 1.15)
    v_corner = max(1.85, math.sqrt(a_lat / max_k))
    dec_pre = cfg.comfort_decel * 0.70
    lag_dist = ego_speed * 0.18
    v_allow = math.sqrt(v_corner * v_corner + 2.0 * dec_pre * max(0.0, ds_to_peak - 1.8 - lag_dist))
    return min(cfg.cruise_speed, v_allow), local_k, ff_kappa


# ==============================================================================
# 统一调度入口
# ==============================================================================
def compute_curve_speed(
    path: Sequence[Point2D],
    s_table: Sequence[float],
    cur_s: float,
    ego_speed: float,
    cfg,
    a_lat_override: float | None = None,
    spline_ref: SplineReferencePath | None = None,
    v_profile: Sequence[float] | None = None,
) -> tuple[float, float, float]:
    """返回 (弯道允许车速 v_curve, 局部最大曲率 local_k, 有符号前馈曲率 ff_kappa)。"""
    if cfg.curve_level == "L1":
        return compute_curve_speed_L1(path, s_table, cur_s, cfg, a_lat_override=a_lat_override)
    if cfg.curve_level == "L2":
        return compute_curve_speed_L2(path, s_table, cur_s, cfg, a_lat_override=a_lat_override, ego_speed=ego_speed)
    return compute_curve_speed_L3(
        path,
        s_table,
        cur_s,
        ego_speed,
        cfg,
        a_lat_override=a_lat_override,
        spline_ref=spline_ref,
        v_profile=v_profile,
    )
