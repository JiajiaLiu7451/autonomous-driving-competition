"""==================== 算法模块 4：换道轨迹生成与动态间隙选优（L1 -> L2 -> L3 阶梯对比） ====================

本文件把「从当前位姿切入隔壁目标车道」拆成 3 个清晰等级（供 10/11/12/14/15/26/27 共用）：
- L1 基础直觉版（线性斜插过渡）：
    往前走 L 米，横向偏移均匀线性归零——用小学生比例就能手算！
- L2 进阶稳健版（余弦 S 型平滑曲线）：
    用 `0.5 * (1 + cos(pi * tau))` 平滑过渡，收尾与目标车道自然平行相切。
- L3 决赛高阶版（Frenet 五次多项式候选轨迹束 + 初始航向 d'_0 精确匹配 + RSS 动态制动安全间隙）：
    1) 精确匹配自车当前横向偏差 `d0` 与航向斜率 `d'_0 = tan(yaw_ego - yaw_lane)`，起点零折角；
    2) 换道长度随车速自适应放大 `L_min(v) = v * sqrt(5.77 * |d0| / a_lat_max)`，杜绝高速猛打轮甩尾；
    3) 多候选过渡长度采样 + 动态 OBB 时空碰撞筛查 + RSS 纵向制动距离判空，彻底根除高速切入慢车必撞区！
"""

from __future__ import annotations

import math
from typing import Any, Sequence

from ..common.geometry import (
    Point2D,
    clamp,
    cumulative_arc_lengths,
    dist,
    obb_corners,
    obb_overlap,
    point_at_arc_length,
    project_onto_path,
    resample_polyline,
    wrap_pi,
)


def _blend_L1_linear(tau: float) -> float:
    """【L1 线性过渡】tau 从 0 变到 1，剩余横向偏移比例从 1 均匀直线降到 0。"""
    return 1.0 - tau


def _blend_L2_cosine(tau: float) -> float:
    """【L2 余弦 S 型曲线】起点/终点斜率均为 0。"""
    return 0.5 * (1.0 + math.cos(math.pi * tau))


def _eval_frenet_quintic(u: float, L: float, d0: float, dp0: float) -> float:
    """【L3 带初始航向斜率匹配 d'(0)=dp0 的精确五次多项式】
    满足边界条件：d(0)=d0, d'(0)=dp0, d''(0)=0 且 d(L)=0, d'(L)=0, d''(L)=0。
    """
    L_eff = max(1.0, L)
    u_c = clamp(u, 0.0, L_eff)
    inv_L = 1.0 / L_eff
    t = u_c * inv_L
    t2 = t * t
    t3 = t2 * t
    t4 = t3 * t
    t5 = t4 * t
    # 归一化形式: d(u) = d0*(1 - 10*t^3 + 15*t^4 - 6*t^5) + (dp0*L)*(t - 6*t^3 + 8*t^4 - 3*t^5)
    h0 = 1.0 - 10.0 * t3 + 15.0 * t4 - 6.0 * t5
    h1 = t - 6.0 * t3 + 8.0 * t4 - 3.0 * t5
    return d0 * h0 + (dp0 * L_eff) * h1


def min_kinematic_lane_change_len(
    lat_shift_m: float,
    ego_speed: float,
    a_lat_max: float = 1.65,
    floor_len: float = 10.0,
) -> float:
    """根据五次多项式峰值横向加速度 `a_peak ≈ 5.77 * |W| * v^2 / L^2 <= a_lat_max` 计算车速自适应最短换道长度。"""
    w = max(0.4, abs(lat_shift_m))
    v = max(0.0, ego_speed)
    l_dyn = v * math.sqrt(5.7735 * w / max(0.75, a_lat_max))
    return max(floor_len, l_dyn)


def check_rss_lane_change_gap(
    ego: Any,
    target_lane: Sequence[Point2D],
    vehicles: Sequence[Any],
    a_dec_comfort: float = 2.80,
    react_time_s: float = 0.42,
    min_standstill_gap: float = 7.2,
) -> bool:
    """【RSS 动态制动安全间隙模型】判断目标车道前后车辆是否留有物理可刹停的纵向安全裕度。

    彻底替代固定 `[-10m, +22m]` 盲框（例如 15.3 m/s 切入 3 m/s 慢车后方需 >=45m 制动净距，22m 必追尾！）。
    """
    if len(target_lane) < 2:
        return False
    s_tab = cumulative_arc_lengths(target_lane)
    ego_p = project_onto_path(target_lane, s_tab, ego.x, ego.y, 0, 0, len(target_lane))
    v_ego = float(getattr(ego, "speed", 0.0))
    half_ego = 0.5 * float(getattr(ego, "length", 4.6))

    for v in vehicles:
        vp = project_onto_path(target_lane, s_tab, v.x, v.y, 0, 0, len(target_lane))
        # 是否占据目标车道走廊（含正在切入目标道的邻车）
        if abs(vp.lat_err) > 1.95:
            continue
        ds_center = vp.s - ego_p.s
        net_gap = abs(ds_center) - (half_ego + 0.5 * float(getattr(v, "length", 4.5)))
        v_along = max(0.0, v.vx * math.cos(vp.path_yaw) + v.vy * math.sin(vp.path_yaw))

        if ds_center >= 0.0:
            # 目标道前车：自车切入后若比前车快，必须留够反应距离 + 相对速度平方制动差
            closing_brake = max(0.0, (v_ego * v_ego - v_along * v_along) / (2.0 * max(1.2, a_dec_comfort)))
            req_fwd = min_standstill_gap + v_ego * react_time_s * (1.0 if v_ego > v_along + 0.5 else 0.35) + closing_brake
            if net_gap < req_fwd:
                return False
        else:
            # 目标道后车：后车若比自车快，不得逼迫后车急刹
            rear_brake = max(0.0, (v_along * v_along - v_ego * v_ego) / (2.0 * max(1.2, a_dec_comfort * 0.90)))
            req_rear = min_standstill_gap + v_along * react_time_s * (1.0 if v_along > v_ego + 0.5 else 0.30) + rear_brake
            if net_gap < req_rear:
                return False
    return True


def _build_single_frenet_candidate(
    ego_x: float,
    ego_y: float,
    target_pts: Sequence[Point2D],
    t_s: Sequence[float],
    s0: float,
    d0: float,
    dp0: float,
    level: str,
    L: float,
    step: float,
) -> list[Point2D]:
    out: list[Point2D] = []
    ds = 0.0
    while ds <= L + 1e-6:
        u = min(ds, L)
        if level == "L1":
            d = d0 * _blend_L1_linear(u / max(L, 1e-3))
        elif level == "L2":
            d = d0 * _blend_L2_cosine(u / max(L, 1e-3))
        else:
            d = _eval_frenet_quintic(u, L, d0, dp0)
        rx, ry, ryaw = point_at_arc_length(target_pts, t_s, s0 + u)
        nx, ny = -math.sin(ryaw), math.cos(ryaw)
        out.append((rx + nx * d, ry + ny * d))
        ds += step

    s_after = s0 + L + step
    while s_after <= t_s[-1]:
        rx, ry, _ = point_at_arc_length(target_pts, t_s, s_after)
        out.append((rx, ry))
        s_after += step
    if out and dist(out[-1][0], out[-1][1], target_pts[-1][0], target_pts[-1][1]) > 0.2:
        out.append(target_pts[-1])
    return resample_polyline(out, step=step)


def build_lane_change_path(
    ego_x: float,
    ego_y: float,
    target_lane: Sequence[Point2D],
    level: str = "L1",
    transition_len: float = 24.0,
    step: float = 0.8,
    ego_yaw: float | None = None,
    ego_speed: float = 0.0,
    a_lat_max: float = 1.65,
    max_avail_s: float | None = None,
) -> list[Point2D]:
    """根据所选等级（L1 线性 / L2 余弦 / L3 车速与航向自适应 Frenet 五次多项式）生成换道拼接轨迹。"""
    target_pts = resample_polyline(target_lane, step=step)
    if len(target_pts) < 2:
        return list(target_pts)

    t_s = cumulative_arc_lengths(target_pts)
    proj = project_onto_path(target_pts, t_s, ego_x, ego_y, 0, window_back=0, window_fwd=len(target_pts))
    s0 = proj.s
    d0 = proj.lat_err

    dp0 = 0.0
    if level == "L3" and ego_yaw is not None:
        yaw_diff = clamp(wrap_pi(ego_yaw - proj.path_yaw), -0.52, 0.52)
        dp0 = math.tan(yaw_diff)

    total_avail = max(t_s[-1] - s0, 1.0)
    upper_s = total_avail * 0.88 if max_avail_s is None else min(total_avail * 0.92, max(8.0, max_avail_s))

    req_len = transition_len
    if level == "L3" and ego_speed > 1.0:
        # 车速越快自动拉长五次多项式过渡距离，但严格受终点前可用距离 upper_s 约束
        l_kin = min_kinematic_lane_change_len(d0, ego_speed, a_lat_max=a_lat_max, floor_len=8.0)
        req_len = max(transition_len, l_kin)

    L = clamp(req_len, 7.6, max(7.6, upper_s))
    return _build_single_frenet_candidate(ego_x, ego_y, target_pts, t_s, s0, d0, dp0, level, L, step)


def plan_frenet_lane_change_bundle(
    ego: Any,
    target_lane: Sequence[Point2D],
    vehicles: Sequence[Any],
    level: str = "L3",
    nominal_len: float = 22.0,
    max_avail_s: float | None = None,
    a_lat_max: float = 1.65,
    step: float = 0.8,
) -> tuple[list[Point2D] | None, float]:
    """【L3 Frenet 五次多项式候选轨迹束规划器（Werling 多长度采样 + 时空 OBB 碰撞评分）】

    返回 `(最优无碰撞轨迹, 推荐换道最高车速)`；若目标车道当前不满足 RSS 安全间隙或全部候选均发生时空干涉，返回 `(None, 0.0)`。
    """
    target_pts = resample_polyline(target_lane, step=step)
    if len(target_pts) < 2:
        return None, 0.0

    # 1) L1/L2 或无周围车时快速通道
    if not check_rss_lane_change_gap(ego, target_pts, vehicles):
        return None, 0.0

    t_s = cumulative_arc_lengths(target_pts)
    proj = project_onto_path(target_pts, t_s, ego.x, ego.y, 0, 0, len(target_pts))
    s0, d0 = proj.s, proj.lat_err
    total_avail = max(t_s[-1] - s0, 1.0)
    upper_s = total_avail * 0.88 if max_avail_s is None else min(total_avail * 0.92, max(7.8, max_avail_s))

    v_ego = max(2.5, float(getattr(ego, "speed", 0.0)))
    # 若剩余可用换道距离较短，反解不超横向加速度上限的最大允许换道车速
    v_safe_for_space = math.sqrt(max(9.0, a_lat_max * (upper_s ** 2) / (5.7735 * max(abs(d0), 0.5))))

    if level != "L3":
        path = build_lane_change_path(
            ego.x, ego.y, target_pts, level=level, transition_len=nominal_len, step=step, max_avail_s=max_avail_s
        )
        return path, v_safe_for_space

    dp0 = math.tan(clamp(wrap_pi(ego.yaw - proj.path_yaw), -0.52, 0.52))
    l_kin = min_kinematic_lane_change_len(d0, ego.speed, a_lat_max=a_lat_max, floor_len=8.5)
    l_base = clamp(max(nominal_len, l_kin), 8.0, max(8.0, upper_s))

    # 2) 生成多条不同过渡长度 L_k 的 Frenet 五次多项式候选束，做 3.6s 动态 OBB 碰撞校验与 Jerk-效率评分
    scales = (0.85, 1.00, 1.18, 1.40)
    cand_lengths: list[float] = []
    for sc in scales:
        lk = clamp(l_base * sc, 7.8, max(7.8, upper_s))
        if not any(abs(lk - prev) < 0.9 for prev in cand_lengths):
            cand_lengths.append(lk)

    near_vehs = [v for v in vehicles if dist(ego.x, ego.y, v.x, v.y) <= 55.0]
    ego_l = float(getattr(ego, "length", 4.6))
    ego_w = float(getattr(ego, "width", 1.92))

    best_path: list[Point2D] | None = None
    best_cost = float("inf")

    for lk in cand_lengths:
        cand_pts = _build_single_frenet_candidate(ego.x, ego.y, target_pts, t_s, s0, d0, dp0, "L3", lk, step)
        cand_s = cumulative_arc_lengths(cand_pts)
        collided = False
        min_clear = 30.0

        if near_vehs and len(cand_pts) >= 2:
            v_sim = min(v_ego, v_safe_for_space)
            t_sim = 0.4
            while t_sim <= 3.61:
                ex, ey, eyaw = point_at_arc_length(cand_pts, cand_s, min(cand_s[-1], v_sim * t_sim))
                ego_poly = obb_corners(ex, ey, eyaw, ego_l, ego_w, margin=0.30)
                for ob in near_vehs:
                    ox = ob.x + ob.vx * t_sim
                    oy = ob.y + ob.vy * t_sim
                    d_c = dist(ex, ey, ox, oy)
                    if d_c < min_clear:
                        min_clear = d_c
                    if d_c <= 6.2:
                        ob_poly = obb_corners(ox, oy, ob.yaw, ob.length, ob.width, margin=0.20)
                        if obb_overlap(ego_poly, ob_poly):
                            collided = True
                            break
                if collided:
                    break
                t_sim += 0.45

        if collided:
            continue

        # 代价函数：横向 Jerk 平滑项 + 机动耗时项 + 障碍物安全远离奖励
        t_dur = lk / max(v_ego, 3.0)
        jerk_cost = 18.0 * (d0 * d0) / max(t_dur ** 5, 0.5)
        time_cost = 1.25 * t_dur
        prox_cost = 12.0 / max(1.5, min_clear)
        total_cost = jerk_cost + time_cost + prox_cost
        if total_cost < best_cost:
            best_cost = total_cost
            best_path = cand_pts

    if best_path is None:
        return None, 0.0
    return best_path, v_safe_for_space
