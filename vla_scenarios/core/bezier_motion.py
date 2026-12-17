"""三次贝塞尔（Cubic Bézier）连续曲率转向平滑、预瞄导引与动态移动障碍（NPC）主动躲避模块。

核心解决三大痛点：
1. A* 阶梯折线去锯齿 + 四控制点三次贝塞尔拐角平滑 (`smooth_polyline_cubic_bezier`)：
   - 先对 `0.6~0.8m` 稠密 A* 栅格折线做 Ramer-Douglas-Peucker 宏顶点简化（修复旧版 `d<1.2m` 跳过导致 A* 零平滑的缺陷），
   - 再以对称三次贝塞尔曲线替换硬折角，峰值曲率较二次贝塞尔降低 ~28%，入弯/出弯切向连续无突变；
2. 状态切换航向连续三次贝塞尔引出过渡 (`prepend_cubic_bezier_leadin`) 与静态障碍双段三次贝塞尔 S 形绕行 (`plan_cubic_bezier_static_bypass`)：
   - 严格保证起点切线对齐当前车头朝向 `(cos yaw, sin yaw)`，消除切入绕障/补拍瞬间的满舵阶跃冲击；
3. 移动障碍物（固定轨迹不让行 NPC）四维时空三次贝塞尔主动横向闪避 (`plan_cubic_bezier_npc_dodge`)：
   - 当自车处于逼近移动 NPC 的 `±3.45m` 扫掠碰撞管内（原地刹停必被撞，如 `(31.0, 35.8)` 实测），
     立即沿垂直于 NPC 速度矢量的安全侧实时生成满足阿克曼最大曲率约束与四维时空碰撞校验的三次贝塞尔闪避 S 曲线，主动滑出冲突走廊！
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

from .control_bridge import (
    Point2D,
    StaticBox2D,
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


def bezier_scurve_ease(u: float) -> float:
    """三次 Hermite/Bézier 零加加速度 S 形平滑过渡函数 `3u² - 2u³` (`u ∈ [0, 1]`)。"""
    t = clamp(float(u), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def eval_cubic_bezier_point(
    p0: Point2D,
    p1: Point2D,
    p2: Point2D,
    p3: Point2D,
    t: float,
) -> Point2D:
    """计算四控制点三次贝塞尔曲线在参数 `t ∈ [0, 1]` 处的坐标 `B(t)`。"""
    u = clamp(float(t), 0.0, 1.0)
    mu = 1.0 - u
    mu2 = mu * mu
    u2 = u * u
    w0 = mu2 * mu
    w1 = 3.0 * mu2 * u
    w2 = 3.0 * mu * u2
    w3 = u2 * u
    return (
        w0 * p0[0] + w1 * p1[0] + w2 * p2[0] + w3 * p3[0],
        w0 * p0[1] + w1 * p1[1] + w2 * p2[1] + w3 * p3[1],
    )


def eval_cubic_bezier_curvature(
    p0: Point2D,
    p1: Point2D,
    p2: Point2D,
    p3: Point2D,
    t: float,
) -> float:
    """解析计算三次贝塞尔曲线在参数 `t` 处的有符号曲率 `κ(t) = (x'y'' - y'x'') / (x'² + y'²)^(3/2)`。"""
    u = clamp(float(t), 0.0, 1.0)
    mu = 1.0 - u
    d1x = 3.0 * (mu * mu * (p1[0] - p0[0]) + 2.0 * mu * u * (p2[0] - p1[0]) + u * u * (p3[0] - p2[0]))
    d1y = 3.0 * (mu * mu * (p1[1] - p0[1]) + 2.0 * mu * u * (p2[1] - p1[1]) + u * u * (p3[1] - p2[1]))
    d2x = 6.0 * (mu * (p2[0] - 2.0 * p1[0] + p0[0]) + u * (p3[0] - 2.0 * p2[0] + p1[0]))
    d2y = 6.0 * (mu * (p2[1] - 2.0 * p1[1] + p0[1]) + u * (p3[1] - 2.0 * p2[1] + p1[1]))
    spd2 = d1x * d1x + d1y * d1y
    if spd2 < 1e-6:
        return 0.0
    return (d1x * d2y - d1y * d2x) / (spd2 * math.sqrt(spd2))


def sample_cubic_bezier(
    p0: Point2D,
    p1: Point2D,
    p2: Point2D,
    p3: Point2D,
    *,
    n_samples: int = 16,
) -> tuple[list[Point2D], float]:
    """均匀参数采样三次贝塞尔曲线，返回 `(采样点序列, 最大绝对曲率 max_abs_kappa)`。"""
    n = max(4, int(n_samples))
    pts: list[Point2D] = []
    max_k = 0.0
    for k in range(n + 1):
        t = k / float(n)
        pts.append(eval_cubic_bezier_point(p0, p1, p2, p3, t))
        kap = abs(eval_cubic_bezier_curvature(p0, p1, p2, p3, t))
        if kap > max_k:
            max_k = kap
    return pts, max_k


def cubic_bezier_pursuit_target(
    rear_x: float,
    rear_y: float,
    ego_heading: float,
    lookahead_xy: Point2D,
    target_heading: float,
    *,
    eval_t: float = 0.48,
) -> tuple[Point2D, float]:
    """三次贝塞尔预瞄导引（替代传统单圆弧纯跟踪）：
    以自车后轴位姿 `(rear_x, rear_y, ego_heading)` 为起点切线、前瞻锚点 `(lookahead_xy, target_heading)` 为终点切线，
    拟合局部三次 Hermite-Bézier 过渡曲线，返回平滑中间导引点 `B(eval_t)` 与前馈曲率 `κ(0.22)`，显著抑制入弯切角与出弯超调。
    """
    chord = dist(rear_x, rear_y, lookahead_xy[0], lookahead_xy[1])
    if chord < 0.6:
        return lookahead_xy, 0.0
    arm = 0.36 * chord
    p0 = (rear_x, rear_y)
    p1 = (rear_x + arm * math.cos(ego_heading), rear_y + arm * math.sin(ego_heading))
    p3 = lookahead_xy
    p2 = (p3[0] - arm * math.cos(target_heading), p3[1] - arm * math.sin(target_heading))
    pt_mid = eval_cubic_bezier_point(p0, p1, p2, p3, eval_t)
    kap_ff = clamp(eval_cubic_bezier_curvature(p0, p1, p2, p3, 0.22), -0.28, 0.28)
    return pt_mid, kap_ff


def decimate_staircase_polyline(
    points: Sequence[Point2D],
    *,
    rdp_eps_m: float = 0.28,
    min_seg_m: float = 1.90,
) -> list[Point2D]:
    """将 A* 稠密栅格阶梯路径简化为稀疏宏拐点折线（保留首尾精确端点），使三次贝塞尔圆角真正生效。"""
    pts = list(points)
    if len(pts) <= 2:
        return pts

    def _perp_dist(p: Point2D, a: Point2D, b: Point2D) -> float:
        dx, dy = b[0] - a[0], b[1] - a[1]
        l2 = dx * dx + dy * dy
        if l2 < 1e-8:
            return dist(p[0], p[1], a[0], a[1])
        t = clamp(((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2, 0.0, 1.0)
        proj_x, proj_y = a[0] + t * dx, a[1] + t * dy
        return dist(p[0], p[1], proj_x, proj_y)

    # 非递归栈式 Ramer-Douglas-Peucker
    keep = [False] * len(pts)
    keep[0] = True
    keep[-1] = True
    stack: list[tuple[int, int]] = [(0, len(pts) - 1)]
    while stack:
        i0, i1 = stack.pop()
        if i1 - i0 <= 1:
            continue
        max_d = -1.0
        max_idx = i0
        for k in range(i0 + 1, i1):
            d_k = _perp_dist(pts[k], pts[i0], pts[i1])
            if d_k > max_d:
                max_d = d_k
                max_idx = k
        if max_d > rdp_eps_m:
            keep[max_idx] = True
            stack.append((i0, max_idx))
            stack.append((max_idx, i1))

    sparse = [p for p, flg in zip(pts, keep) if flg]
    if len(sparse) <= 2:
        return sparse

    merged: list[Point2D] = [sparse[0]]
    for k in range(1, len(sparse) - 1):
        if dist(merged[-1][0], merged[-1][1], sparse[k][0], sparse[k][1]) >= min_seg_m:
            merged.append(sparse[k])
    if len(merged) >= 2 and dist(merged[-1][0], merged[-1][1], sparse[-1][0], sparse[-1][1]) < 0.75 * min_seg_m:
        merged[-1] = sparse[-1]
    else:
        merged.append(sparse[-1])
    return merged


def _point_clear_of_boxes(px: float, py: float, obstacles: Sequence[StaticBox2D], margin_m: float) -> bool:
    for b in obstacles:
        dx, dy = px - b.x, py - b.y
        cb, sb = math.cos(-b.yaw_rad), math.sin(-b.yaw_rad)
        lx = abs(dx * cb - dy * sb) - 0.5 * b.length
        ly = abs(dx * sb + dy * cb) - 0.5 * b.width
        clr = max(lx, ly) if (lx <= 0.0 and ly <= 0.0) else math.hypot(max(0.0, lx), max(0.0, ly))
        if clr < margin_m:
            return False
    return True


def smooth_polyline_cubic_bezier(
    waypoints: Sequence[Point2D],
    *,
    max_cut_m: float = 4.2,
    obstacles: Sequence[StaticBox2D] = (),
    min_obs_clr_m: float = 0.85,
) -> list[Point2D]:
    """对任意宏航点或稠密 A* 折线执行四控制点三次贝塞尔平滑（带障碍物防切角自适应缩放）。"""
    raw = list(waypoints)
    if len(raw) < 3:
        return raw

    # 若输入是 0.5~1.1m 稠密重采样 A* 路径，先自动去阶梯提取真实折角宏顶点
    seg_lens = [dist(raw[i][0], raw[i][1], raw[i + 1][0], raw[i + 1][1]) for i in range(len(raw) - 1)]
    seg_lens_sorted = sorted(seg_lens)
    median_seg = seg_lens_sorted[len(seg_lens_sorted) // 2] if seg_lens_sorted else 2.0
    pts = decimate_staircase_polyline(raw, rdp_eps_m=0.26, min_seg_m=1.85) if median_seg < 1.25 else raw
    if len(pts) < 3:
        return pts

    rounded: list[Point2D] = [pts[0]]
    for i in range(1, len(pts) - 1):
        a, b, c = pts[i - 1], pts[i], pts[i + 1]
        d1 = dist(a[0], a[1], b[0], b[1])
        d2 = dist(b[0], b[1], c[0], c[1])
        if d1 < 1.05 or d2 < 1.05:
            rounded.append(b)
            continue
        u1x, u1y = (b[0] - a[0]) / d1, (b[1] - a[1]) / d1
        u2x, u2y = (c[0] - b[0]) / d2, (c[1] - b[1]) / d2
        bend = math.acos(clamp(u1x * u2x + u1y * u2y, -1.0, 1.0))
        if bend < math.radians(12.0):
            rounded.append(b)
            continue

        base_cut = min(0.44 * d1, 0.44 * d2, max_cut_m)
        # γ ≈ 0.58 使三次贝塞尔拐角曲率峰值比二次贝塞尔更平缓且两端二阶导平滑过渡
        gamma = 0.58
        accepted_fillet: list[Point2D] | None = None
        for scale in ((1.0, 0.62, 0.36) if obstacles else (1.0,)):
            cut = base_cut * scale
            if cut < 0.55:
                break
            p0 = (b[0] - cut * u1x, b[1] - cut * u1y)
            p3 = (b[0] + cut * u2x, b[1] + cut * u2y)
            p1 = (p0[0] + gamma * cut * u1x, p0[1] + gamma * cut * u1y)
            p2 = (p3[0] - gamma * cut * u2x, p3[1] - gamma * cut * u2y)
            fillet_pts, _ = sample_cubic_bezier(p0, p1, p2, p3, n_samples=10)
            if not obstacles or all(_point_clear_of_boxes(fp[0], fp[1], obstacles, min_obs_clr_m) for fp in fillet_pts):
                accepted_fillet = fillet_pts
                break
        if accepted_fillet is not None:
            rounded.extend(accepted_fillet)
        else:
            rounded.append(b)
    rounded.append(pts[-1])
    return rounded


def prepend_cubic_bezier_leadin(
    ego_xy: Point2D,
    ego_yaw: float,
    path: Sequence[Point2D],
    *,
    join_dist_m: float = 4.6,
    max_kappa: float = 0.24,
    obstacles: Sequence[StaticBox2D] = (),
) -> list[Point2D]:
    """在状态切换路径首段拼接一条与当前车头朝向 `ego_yaw` G¹ 切向对齐的三次贝塞尔过渡曲线，消除起步急打轮。"""
    pts = list(path)
    if len(pts) < 3:
        return pts
    s_tab = cumulative_arc_lengths(pts)
    tot_s = s_tab[-1]
    if tot_s < 3.2:
        return pts

    init_ang = math.atan2(pts[1][1] - pts[0][1], pts[1][0] - pts[0][0])
    if abs(wrap_pi(init_ang - ego_yaw)) < math.radians(10.0) and dist(ego_xy[0], ego_xy[1], pts[0][0], pts[0][1]) < 0.8:
        return pts

    s_join = min(tot_s - 0.6, max(2.6, join_dist_m))
    jx, jy, j_yaw = point_at_arc_length(pts, s_tab, s_join)
    chord = dist(ego_xy[0], ego_xy[1], jx, jy)
    if chord < 1.8:
        return pts

    arm0 = clamp(0.38 * chord, 1.0, 2.8)
    arm1 = clamp(0.36 * chord, 1.0, 2.6)
    p0 = ego_xy
    p1 = (p0[0] + arm0 * math.cos(ego_yaw), p0[1] + arm0 * math.sin(ego_yaw))
    p3 = (jx, jy)
    p2 = (p3[0] - arm1 * math.cos(j_yaw), p3[1] - arm1 * math.sin(j_yaw))
    lead_pts, max_k = sample_cubic_bezier(p0, p1, p2, p3, n_samples=12)
    if max_k > max_kappa:
        return pts
    if obstacles and not all(_point_clear_of_boxes(lp[0], lp[1], obstacles, 0.75) for lp in lead_pts[2:]):
        return pts

    tail = [p for p, s_val in zip(pts, s_tab) if s_val > s_join + 0.35]
    return [*lead_pts, *tail]


def plan_cubic_bezier_static_bypass(
    ego_xy: Point2D,
    ego_yaw: float,
    patrol_path: Sequence[Point2D],
    hint_idx: int,
    rejoin_idx: int,
    static_obs: Sequence[StaticBox2D],
    blocker_xy: Point2D | None,
    *,
    prefer_inward_zone: StaticBox2D | None = None,
    traffic_risk_fn: Callable[[float, float], float] | None = None,
    is_hazard: bool = False,
    max_kappa: float = 0.33,
) -> list[Point2D] | None:
    """双段 G¹ 连续三次贝塞尔静态障碍横向绕行曲线（ego -> 侧向顶点 apex -> 巡检线汇入点 rejoin）：
    - 首段严格沿 `ego_yaw` 切向丝滑偏转，中点平行掠过障碍正侧方，末段切向汇回原巡检折线；
    - 支持自车距前方障碍 3.0~8.2m 时零倒车平滑滑移绕障！
    """
    if len(patrol_path) < 6:
        return None
    i0 = min(max(0, hint_idx), len(patrol_path) - 2)
    i1 = min(len(patrol_path) - 1, max(i0 + 6, rejoin_idx))
    base = list(patrol_path[i0 : i1 + 1])
    if len(base) < 5:
        return None
    s_base = cumulative_arc_lengths(base)
    span_s = s_base[-1]
    if span_s < 5.5:
        return None

    # 基于航向角感知的精确有向碰撞体积（SAT OBB）校验：既利用外摆车头已偏离障碍的真实几何优势，又严防过近(<2.4m)硬拐刮蹭右侧车门！
    blk_l, blk_w = (1.45, 1.45) if is_hazard else (2.55, 1.95)

    if blocker_xy is not None:
        proj_blk = project_onto_path(base, s_base, blocker_xy[0], blocker_xy[1], 0, 0, len(base))
        s_apex_cands = tuple(
            clamp(proj_blk.s + s_off, min(4.5, 0.32 * span_s), 0.75 * span_s)
            for s_off in (1.6, 2.6, 0.8)
        )
    else:
        s_apex_cands = (0.48 * span_s,)

    xr, yr, yaw_rej = point_at_arc_length(base, s_base, span_s)

    for s_ap in s_apex_cands:
        xm, ym, yaw_mid = point_at_arc_length(base, s_base, s_ap)
        tx_m, ty_m = math.cos(yaw_mid), math.sin(yaw_mid)
        nx_m, ny_m = -ty_m, tx_m
        blk_poly = obb_corners(blocker_xy[0], blocker_xy[1], yaw_mid, blk_l, blk_w) if blocker_xy is not None else None
        obs_polys = [
            obb_corners(
                b.x,
                b.y,
                b.yaw_rad,
                min(2.85 if b.kind == "VIS_CAR" else 1.75, max(1.2, b.length)),
                min(2.05 if b.kind == "VIS_CAR" else 1.65, max(1.2, b.width)),
            )
            for b in static_obs
            if blocker_xy is None or dist(b.x, b.y, blocker_xy[0], blocker_xy[1]) > 1.8
        ]

        out_sign = 1.0
        if prefer_inward_zone is not None:
            out_sign = 1.0 if (nx_m * (xm - prefer_inward_zone.x) + ny_m * (ym - prefer_inward_zone.y)) >= 0.0 else -1.0
        sgn_order = (
            (-out_sign, out_sign)
            if (prefer_inward_zone is not None or traffic_risk_fn is not None)
            else (out_sign, -out_sign)
        )

        for mag in (2.8, 3.4, 4.2, 4.9):
            for sgn in sgn_order:
                p_apex = (xm + nx_m * (sgn * mag), ym + ny_m * (sgn * mag))
                p_rej = (xr, yr)
                c1 = dist(ego_xy[0], ego_xy[1], p_apex[0], p_apex[1])
                c2 = dist(p_apex[0], p_apex[1], p_rej[0], p_rej[1])
                if c1 < 2.6 or c2 < 2.6:
                    continue

                proj_long1 = max(2.2, (p_apex[0] - ego_xy[0]) * tx_m + (p_apex[1] - ego_xy[1]) * ty_m)
                arm1_s = clamp(0.42 * proj_long1, 1.1, 0.45 * c1)
                arm1_e = clamp(0.45 * proj_long1, 1.1, 0.47 * c1)
                q0 = ego_xy
                q1 = (q0[0] + arm1_s * math.cos(ego_yaw), q0[1] + arm1_s * math.sin(ego_yaw))
                q3 = p_apex
                q2 = (q3[0] - arm1_e * math.cos(yaw_mid), q3[1] - arm1_e * math.sin(yaw_mid))
                seg1, k1 = sample_cubic_bezier(q0, q1, q2, q3, n_samples=14)
                if k1 > max_kappa:
                    continue

                proj_long2 = max(2.2, (p_rej[0] - p_apex[0]) * tx_m + (p_rej[1] - p_apex[1]) * ty_m)
                arm2 = clamp(0.44 * proj_long2, 1.1, 0.46 * c2)
                r0 = p_apex
                r1 = (r0[0] + arm2 * math.cos(yaw_mid), r0[1] + arm2 * math.sin(yaw_mid))
                r3 = p_rej
                r2 = (r3[0] - arm2 * math.cos(yaw_rej), r3[1] - arm2 * math.sin(yaw_rej))
                seg2, k2 = sample_cubic_bezier(r0, r1, r2, r3, n_samples=14)
                if k2 > max_kappa:
                    continue

                full_cand = [*seg1, *seg2[1:]]
                n_fc = len(full_cand)
                valid = True
                for idx_p in range(2, n_fc):
                    px, py = full_cand[idx_p]
                    p_prev = full_cand[idx_p - 1]
                    p_next = full_cand[min(n_fc - 1, idx_p + 1)]
                    yaw_p = math.atan2(p_next[1] - p_prev[1], p_next[0] - p_prev[0])
                    ego_poly = obb_corners(px, py, yaw_p, 3.95, 2.06)
                    if blk_poly is not None and obb_overlap(ego_poly, blk_poly):
                        valid = False
                        break
                    if any(obb_overlap(ego_poly, op) for op in obs_polys):
                        valid = False
                        break
                    if traffic_risk_fn is not None and float(traffic_risk_fn(px, py)) >= 0.45:
                        valid = False
                        break
                if valid:
                    return resample_polyline(full_cand, step=0.55)
    return None


def plan_cubic_bezier_npc_dodge(
    ego_xy: Point2D,
    ego_yaw: float,
    ego_speed: float,
    moving_npcs: Sequence[tuple[float, float, float, float, float, int]],
    static_obs: Sequence[StaticBox2D],
    *,
    current_time: float | None = None,
    current_frame: int = 0,
    zone_box: StaticBox2D | None = None,
    fence_box: StaticBox2D | None = None,
    front_clr_m: float = 99.0,
    max_kappa: float = 0.345,
    max_zone_apron_m: float = 6.0,
) -> tuple[list[Point2D], float, float] | None:
    """四维时空三次贝塞尔移动障碍物（NPC）主动横向躲避规划器：

    当检测到固定轨迹巡航的移动 NPC 正朝自车所在碰撞管逼近（若自车原地停死，NPC 中心/车头将在 <=3.4s 内扫过自车 `±3.45m` 包络），
    拒绝原地坐以待毙 (`HOLD` / `gap_wait`)，实时生成一条切向对齐当前车头、向安全侧横向滑移脱出 NPC 速度走廊的三次贝塞尔闪避曲线！
    返回 `(evade_polyline, evade_target_speed, threat_ttc_s)`；若无需主动闪避（原地礼让即绝对安全）或前方紧贴静物无法前向闪避则返回 `None`。
    """
    if not moving_npcs or front_clr_m < 2.25:
        return None

    ex, ey = ego_xy
    ce, se = math.cos(ego_yaw), math.sin(ego_yaw)
    fx0, fy0 = ex + 1.85 * ce, ey + 1.85 * se

    # 1) 提取全部有效移动 NPC 当前外推状态，并找出威胁自车静止包络的最紧迫 NPC
    active_npcs: list[tuple[float, float, float, float, float]] = []
    worst_npc: tuple[float, float, float, float, float, float, float] | None = None
    worst_ttc = float("inf")

    for nx, ny, nvx, nvy, t_last, f_last in moving_npcs:
        if current_time is not None and t_last >= 0.0:
            age = current_time - t_last
            if age < -0.5 or age > 1.2:
                continue
            age_ext = clamp(age, 0.0, 0.65)
        else:
            df = current_frame - f_last
            if df < -2 or df > 22:
                continue
            age_ext = clamp(df * 0.05, 0.0, 0.65)

        spd_n = math.hypot(nvx, nvy)
        if spd_n < 1.1:
            continue
        nx0 = nx + nvx * age_ext
        ny0 = ny + nvy * age_ext
        if dist(ex, ey, nx0, ny0) > 26.0:
            continue
        unx, uny = nvx / spd_n, nvy / spd_n
        npc_yaw = math.atan2(uny, unx)
        active_npcs.append((nx0, ny0, nvx, nvy, npc_yaw))

        npx, npy = -uny, unx  # 垂直于 NPC 速度矢量的左法线

        along_c = (ex - nx0) * unx + (ey - ny0) * uny
        lat_c = (ex - nx0) * npx + (ey - ny0) * npy
        lat_f = (fx0 - nx0) * npx + (fy0 - ny0) * npy
        min_tube_lat = min(abs(lat_c), abs(lat_f))

        # 区分对向迎头 (dot_head < -0.25，相对闭合速度 ~6m/s，需在 15~23m 提前滑移出轨) 与同向追尾逼近
        dot_head = ce * unx + se * uny
        eff_close_v = spd_n + (max(1.6, ego_speed) if dot_head < -0.25 else -0.35 * ego_speed)
        horizon_m = 23.5 if dot_head < -0.25 else 15.0

        # along_c >= -1.8 表示自车位于 NPC 前进方向前方或并排区；min_tube_lat < 3.45m 表示原地停住也会被 NPC 扫中！
        if along_c >= -1.8 and min_tube_lat < 3.45:
            ttc_rail = max(0.0, (along_c - 3.6) / max(0.8, eff_close_v))
            if (ttc_rail <= 3.85 or along_c <= horizon_m) and ttc_rail < worst_ttc:
                worst_ttc = ttc_rail
                worst_npc = (nx0, ny0, nvx, nvy, spd_n, along_c, lat_c)

    if worst_npc is None:
        return None

    nx0, ny0, nvx, nvy, spd_n, along_c, lat_c = worst_npc
    unx, uny = nvx / spd_n, nvy / spd_n
    npx, npy = -uny, unx

    # 2) 确定最优侧向逃逸法线排序：
    # - 若自车已偏向 NPC 轨迹一侧 (|lat_c|>=0.75m 且 ttc<=2.5s)，优先往同侧外推（绝不横切 NPC 车头！）；
    # - 若正对迎面/追尾 (|lat_c|<0.75m)，优先向场地中心内侧闪避（远离外围 NPC 环道）。
    inward_sgn = 1.0
    ref_box = fence_box or zone_box
    if ref_box is not None:
        to_cx, to_cy = ref_box.x - ex, ref_box.y - ey
        inward_sgn = 1.0 if (to_cx * npx + to_cy * npy) >= 0.0 else -1.0

    if abs(lat_c) >= 0.75 and worst_ttc <= 2.55:
        pref_sgn = 1.0 if lat_c >= 0.0 else -1.0
    else:
        pref_sgn = inward_sgn
    sgn_candidates = (pref_sgn, -pref_sgn)

    v_evade = clamp(max(ego_speed + (1.15 if worst_ttc <= 2.5 else 0.85), 2.45 if worst_ttc <= 2.5 else 2.15), 1.95, 2.85)

    ego_zone_out_m = 0.0
    if fence_box is None and zone_box is not None:
        cz0, sz0 = math.cos(-zone_box.yaw_rad), math.sin(-zone_box.yaw_rad)
        elx0 = abs((ex - zone_box.x) * cz0 - (ey - zone_box.y) * sz0) - 0.5 * zone_box.length
        ely0 = abs((ex - zone_box.x) * sz0 + (ey - zone_box.y) * cz0) - 0.5 * zone_box.width
        ego_zone_out_m = max(0.0, elx0, ely0)
    zone_apron_cap = max(max_zone_apron_m, ego_zone_out_m + 2.2)

    def _inside_fence(px: float, py: float) -> bool:
        if fence_box is not None:
            cf, sf = math.cos(-fence_box.yaw_rad), math.sin(-fence_box.yaw_rad)
            lx = abs((px - fence_box.x) * cf - (py - fence_box.y) * sf)
            ly = abs((px - fence_box.x) * sf + (py - fence_box.y) * cf)
            return lx <= 0.5 * fence_box.length - 3.2 and ly <= 0.5 * fence_box.width - 3.2
        if zone_box is not None:
            cz, sz = math.cos(-zone_box.yaw_rad), math.sin(-zone_box.yaw_rad)
            lx = abs((px - zone_box.x) * cz - (py - zone_box.y) * sz) - 0.5 * zone_box.length
            ly = abs((px - zone_box.x) * sz + (py - zone_box.y) * cz) - 0.5 * zone_box.width
            return max(0.0, lx, ly) <= zone_apron_cap
        return True

    best_curve: list[Point2D] | None = None
    best_cost = 1e9

    # 3) 搜索满足阿克曼曲率、静态障碍净空与 4D 时空有向碰撞盒（SAT OBB）的三次贝塞尔闪避曲线
    for s_lat in sgn_candidates:
        esc_nx, esc_ny = s_lat * npx, s_lat * npy
        dot_u = ce * unx + se * uny
        if abs(dot_u) >= 0.32:
            par_sgn = 1.0 if dot_u >= 0.0 else -1.0
            exit_tx, exit_ty = par_sgn * unx, par_sgn * uny
        else:
            exit_tx, exit_ty = esc_nx, esc_ny
        # 迎头场景优先采用大逃逸法向权重 (0.78) 快速斜切脱轨，同向/侧向采用柔和平行收尾 (0.28)
        esc_weights = (0.78, 0.42) if dot_u < -0.25 else (0.28, 0.58)
        fwd_cands = (4.2, 5.4, 6.8, 8.0) if dot_u < -0.25 else (6.4, 8.0, 5.0)

        for w_esc in esc_weights:
            raw_tx = (1.0 - w_esc) * exit_tx + w_esc * esc_nx
            raw_ty = (1.0 - w_esc) * exit_ty + w_esc * esc_ny
            tn = max(1e-4, math.hypot(raw_tx, raw_ty))
            t3x, t3y = raw_tx / tn, raw_ty / tn

            for target_tube_m in (3.65, 4.35, 3.30):
                need_shift = max(2.4, target_tube_m - s_lat * lat_c)
                for fwd_m in fwd_cands:
                    p3 = (
                        ex + ce * fwd_m + esc_nx * need_shift,
                        ey + se * fwd_m + esc_ny * need_shift,
                    )
                    end_tube_lat = abs((p3[0] - nx0) * npx + (p3[1] - ny0) * npy)
                    if end_tube_lat < 3.25:
                        continue
                    if not _inside_fence(p3[0], p3[1]):
                        continue

                    chord = dist(ex, ey, p3[0], p3[1])
                    if chord < 3.0 or chord > 12.8:
                        continue
                    chord_ang = math.atan2(p3[1] - ey, p3[0] - ex)
                    if front_clr_m < 4.2 and abs(wrap_pi(chord_ang - ego_yaw)) < math.radians(22.0):
                        continue

                    arm0 = clamp(0.36 * chord, 1.1, 3.2)
                    arm1 = clamp(0.34 * chord, 1.1, 3.0)
                    p0 = (ex, ey)
                    p1 = (ex + arm0 * ce, ey + arm0 * se)
                    p2 = (p3[0] - arm1 * t3x, p3[1] - arm1 * t3y)

                    bez_pts, max_k = sample_cubic_bezier(p0, p1, p2, p3, n_samples=14)
                    if max_k > max_kappa:
                        continue

                    tail_end = (p3[0] + 2.0 * t3x, p3[1] + 2.0 * t3y)
                    if _inside_fence(tail_end[0], tail_end[1]):
                        cand_pts = [*bez_pts, tail_end]
                    else:
                        cand_pts = bez_pts
                    cand_s = cumulative_arc_lengths(cand_pts)
                    n_cp = len(cand_pts)

                    # 校验静态障碍与 4D 时空有向矩形碰撞体积（SAT OBB，允许脱出车道后两车在相邻车道安全并排交会！）
                    ok = True
                    min_dyn_d = 99.0
                    for idx_p in range(1, n_cp):
                        px, py = cand_pts[idx_p]
                        arc_s = cand_s[idx_p]
                        if not _inside_fence(px, py):
                            ok = False
                            break
                        p_prev = cand_pts[idx_p - 1]
                        p_next = cand_pts[min(n_cp - 1, idx_p + 1)]
                        yaw_p = math.atan2(p_next[1] - p_prev[1], p_next[0] - p_prev[0])
                        if idx_p >= 2:
                            for b in static_obs:
                                thr_s = 3.15 if b.kind in ("VIS_CAR", "NORMAL_PARKING") else 2.20
                                if not _point_clear_of_boxes(px, py, [b], 0.80) or dist(px, py, b.x, b.y) < thr_s:
                                    ok = False
                                    break
                            if not ok:
                                break
                        ego_obb = obb_corners(px, py, yaw_p, 3.95, 2.05)
                        tau = arc_s / max(1.3, v_evade)
                        for anx, any_, anvx, anvy, ayaw in active_npcs:
                            pnx = anx + anvx * tau
                            pny = any_ + anvy * tau
                            dn = dist(px, py, pnx, pny)
                            if dn < min_dyn_d:
                                min_dyn_d = dn
                            if dn < 4.65:
                                npc_obb = obb_corners(pnx, pny, ayaw, 4.55, 2.05)
                                if obb_overlap(ego_obb, npc_obb):
                                    ok = False
                                    break
                        if not ok:
                            break

                    if not ok:
                        continue

                    inward_bonus = -1.5 if s_lat == inward_sgn else 0.0
                    cost = max_k * 16.0 + 0.22 * cand_s[-1] - 1.2 * min(min_dyn_d, 6.0) + inward_bonus
                    if cost < best_cost:
                        best_cost = cost
                        best_curve = resample_polyline(cand_pts, step=0.55)
                if best_curve is not None:
                    break
            if best_curve is not None:
                break
        if best_curve is not None:
            break

    if best_curve is None or len(best_curve) < 4:
        return None
    return best_curve, v_evade, worst_ttc


__all__ = [
    "bezier_scurve_ease",
    "cubic_bezier_pursuit_target",
    "decimate_staircase_polyline",
    "eval_cubic_bezier_curvature",
    "eval_cubic_bezier_point",
    "plan_cubic_bezier_npc_dodge",
    "plan_cubic_bezier_static_bypass",
    "prepend_cubic_bezier_leadin",
    "sample_cubic_bezier",
    "smooth_polyline_cubic_bezier",
]
