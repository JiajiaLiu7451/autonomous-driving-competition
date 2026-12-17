"""自包含二维几何、Frenet 弧长投影、分离轴 OBB 净空与五次平滑曲线算子。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from ..config import VehicleProfile
from ..protocol.models import NormalizedPose, Point2D


def clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def wrap_pi(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def dist(x1: float, y1: float, x2: float, y2: float) -> float:
    return math.hypot(x2 - x1, y2 - y1)


def quintic_blend(u: float) -> float:
    """C2 连续五次多项式插值 s(u) = 10u^3 - 15u^4 + 6u^5, u in [0, 1]。"""
    t = clamp(u, 0.0, 1.0)
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))


def quintic_derivative(u: float) -> float:
    """ds/du = 30u^2 - 60u^3 + 30u^4。"""
    if u <= 0.0 or u >= 1.0:
        return 0.0
    return 30.0 * u * u * (1.0 - 2.0 * u + u * u)


def polygon_centroid(poly: Sequence[Point2D]) -> Point2D | None:
    if not poly:
        return None
    n = len(poly)
    return (sum(p[0] for p in poly) / n, sum(p[1] for p in poly) / n)


def point_in_polygon(px: float, py: float, poly: Sequence[Point2D]) -> bool:
    """射线法判定点是否在任意简单多边形内部（含边界微容差）。"""
    n = len(poly)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        intersect = ((yi > py) != (yj > py)) and (
            px < (xj - xi) * (py - yi) / ((yj - yi) if abs(yj - yi) > 1e-12 else 1e-12) + xi
        )
        if intersect:
            inside = not inside
        j = i
    return inside


def cumulative_arc_lengths(pts: Sequence[Point2D]) -> list[float]:
    if not pts:
        return []
    out = [0.0]
    acc = 0.0
    for i in range(1, len(pts)):
        acc += dist(pts[i - 1][0], pts[i - 1][1], pts[i][0], pts[i][1])
        out.append(acc)
    return out


def resample_polyline(pts: Sequence[Point2D], step: float = 0.60) -> list[Point2D]:
    """将折线按固定弧长重采样，自动剔除重复退化点。"""
    if len(pts) < 2:
        return list(pts)
    clean: list[Point2D] = [pts[0]]
    for p in pts[1:]:
        if dist(clean[-1][0], clean[-1][1], p[0], p[1]) > 1e-3:
            clean.append(p)
    if len(clean) < 2:
        return list(pts[:2])
    s_tab = cumulative_arc_lengths(clean)
    total = s_tab[-1]
    if total <= step:
        return clean
    step = max(0.20, float(step))
    n_steps = max(2, int(math.ceil(total / step)))
    ds = total / n_steps
    res: list[Point2D] = []
    seg = 0
    for k in range(n_steps + 1):
        target_s = min(total, k * ds)
        while seg + 1 < len(s_tab) - 1 and s_tab[seg + 1] < target_s:
            seg += 1
        s0, s1 = s_tab[seg], s_tab[seg + 1]
        ratio = 0.0 if s1 - s0 < 1e-9 else clamp((target_s - s0) / (s1 - s0), 0.0, 1.0)
        x = clean[seg][0] + (clean[seg + 1][0] - clean[seg][0]) * ratio
        y = clean[seg][1] + (clean[seg + 1][1] - clean[seg][1]) * ratio
        res.append((x, y))
    return res


def point_at_arc_length(pts: Sequence[Point2D], s_table: Sequence[float], s_query: float) -> tuple[float, float, float]:
    """按弧长插值返回 `(x, y, tangent_yaw)`。"""
    if not pts:
        return (0.0, 0.0, 0.0)
    if len(pts) == 1:
        return (pts[0][0], pts[0][1], 0.0)
    s = clamp(s_query, 0.0, s_table[-1])
    lo, hi = 0, len(s_table) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if s_table[mid] <= s:
            lo = mid
        else:
            hi = mid
    ds = max(1e-9, s_table[hi] - s_table[lo])
    r = clamp((s - s_table[lo]) / ds, 0.0, 1.0)
    x = pts[lo][0] + (pts[hi][0] - pts[lo][0]) * r
    y = pts[lo][1] + (pts[hi][1] - pts[lo][1]) * r
    yaw = math.atan2(pts[hi][1] - pts[lo][1], pts[hi][0] - pts[lo][0])
    return (x, y, yaw)


def signed_curvature(pts: Sequence[Point2D], idx: int) -> float:
    """三点外接圆曲率（左转为正，右转为负）。"""
    n = len(pts)
    if n < 3:
        return 0.0
    i1 = max(1, min(n - 2, idx))
    p0, p1, p2 = pts[i1 - 1], pts[i1], pts[i1 + 1]
    ax, ay = p1[0] - p0[0], p1[1] - p0[1]
    bx, by = p2[0] - p1[0], p2[1] - p1[1]
    cx, cy = p2[0] - p0[0], p2[1] - p0[1]
    la = math.hypot(ax, ay)
    lb = math.hypot(bx, by)
    lc = math.hypot(cx, cy)
    denom = la * lb * lc
    if denom < 1e-6:
        return 0.0
    cross = ax * by - ay * bx
    return clamp(2.0 * cross / denom, -0.5, 0.5)


@dataclass
class PathProjection:
    s: float
    lat_err: float     # >0 在路径前进方向左侧，<0 在右侧
    path_yaw: float
    proj_x: float
    proj_y: float
    seg_idx: int


def project_onto_path(
    pts: Sequence[Point2D],
    s_table: Sequence[float],
    x: float,
    y: float,
    start_idx: int = 0,
    window_back: int = 0,
    window_fwd: int | None = None,
) -> PathProjection:
    """将点 `(x, y)` 正交投影到折线上，返回弧长、有符号横向偏差及切向角。"""
    n = len(pts)
    if n == 0:
        return PathProjection(0.0, 0.0, 0.0, x, y, 0)
    if n == 1:
        return PathProjection(0.0, dist(x, y, pts[0][0], pts[0][1]), 0.0, pts[0][0], pts[0][1], 0)

    i_min = 0 if window_fwd is None else max(0, start_idx - max(0, window_back))
    i_max = (n - 1) if window_fwd is None else min(n - 1, start_idx + max(1, window_fwd))

    best_d2 = float("inf")
    best_px, best_py = pts[0]
    best_idx = 0
    best_t = 0.0

    for i in range(i_min, i_max):
        p0 = pts[i]
        p1 = pts[i + 1]
        x0, y0 = p0[0], p0[1]
        dx = p1[0] - x0
        dy = p1[1] - y0
        seg_len2 = dx * dx + dy * dy
        if seg_len2 < 1e-12:
            continue
        t = ((x - x0) * dx + (y - y0) * dy) / seg_len2
        if t <= 0.0:
            t = 0.0
            px, py = x0, y0
        elif t >= 1.0:
            t = 1.0
            px, py = p1[0], p1[1]
        else:
            px = x0 + t * dx
            py = y0 + t * dy
        ex = x - px
        ey = y - py
        d2 = ex * ex + ey * ey
        if d2 < best_d2:
            best_d2 = d2
            best_px = px
            best_py = py
            best_idx = i
            best_t = t

    if not math.isfinite(best_d2):
        return PathProjection(0.0, 0.0, 0.0, best_px, best_py, 0)

    bx0, by0 = pts[best_idx]
    bx1, by1 = pts[best_idx + 1]
    bdx, bdy = bx1 - bx0, by1 - by0
    seg_len = math.hypot(bdx, bdy)
    if seg_len < 1e-9:
        return PathProjection(s_table[best_idx], 0.0, 0.0, best_px, best_py, best_idx)
    best_s = s_table[best_idx] + best_t * seg_len
    best_yaw = math.atan2(bdy, bdx)
    bex, bey = x - best_px, y - best_py
    best_lat = (-bdy * bex + bdx * bey) / seg_len

    return PathProjection(
        s=best_s,
        lat_err=best_lat,
        path_yaw=best_yaw,
        proj_x=best_px,
        proj_y=best_py,
        seg_idx=best_idx,
    )


def point_to_segment_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / l2
    if t <= 0.0:
        return math.hypot(px - ax, py - ay)
    if t >= 1.0:
        return math.hypot(px - bx, py - by)
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def point_to_polyline_dist(px: float, py: float, pts: Sequence[Point2D]) -> float:
    n = len(pts)
    if n == 0:
        return float("inf")
    if n == 1:
        return math.hypot(px - pts[0][0], py - pts[0][1])
    best_d2 = float("inf")
    for i in range(n - 1):
        p0 = pts[i]
        p1 = pts[i + 1]
        ax, ay = p0[0], p0[1]
        dx = p1[0] - ax
        dy = p1[1] - ay
        l2 = dx * dx + dy * dy
        if l2 < 1e-12:
            ex, ey = px - ax, py - ay
        else:
            t = ((px - ax) * dx + (py - ay) * dy) / l2
            if t <= 0.0:
                ex, ey = px - ax, py - ay
            elif t >= 1.0:
                ex, ey = px - p1[0], py - p1[1]
            else:
                ex = px - (ax + t * dx)
                ey = py - (ay + t * dy)
        d2 = ex * ex + ey * ey
        if d2 < best_d2:
            best_d2 = d2
    return math.sqrt(best_d2)


def signed_dist_to_stop_line(
    front_x: float,
    front_y: float,
    stop_line: tuple[Point2D, Point2D],
    approach_yaw: float,
) -> float:
    """计算车头沿进近方向距停止线的有符号距离（>0 表示尚在停止线前未越线，<0 表示已越过停止线）。"""
    (x1, y1), (x2, y2) = stop_line
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    ux, uy = math.cos(approach_yaw), math.sin(approach_yaw)
    return (cx - front_x) * ux + (cy - front_y) * uy


def obb_corners(cx: float, cy: float, yaw: float, length: float, width: float) -> list[Point2D]:
    """返回二维旋转矩形四个角点：[左前(0), 右前(1), 右后(2), 左后(3)]。"""
    c, s = math.cos(yaw), math.sin(yaw)
    hl, hw = 0.5 * length, 0.5 * width
    lx, ly = hl * c, hl * s
    wx, wy = -hw * s, hw * c
    return [
        (cx + lx + wx, cy + ly + wy),  # FL
        (cx + lx - wx, cy + ly - wy),  # FR
        (cx - lx - wx, cy - ly - wy),  # RR
        (cx - lx + wx, cy - ly + wy),  # RL
    ]


def obb_overlap(poly_a: Sequence[Point2D], poly_b: Sequence[Point2D]) -> bool:
    """分离轴定理（SAT）判定两个凸多边形/OBB 是否相交。"""
    for poly in (poly_a, poly_b):
        n = len(poly)
        for i in range(n):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % n]
            nx, ny = -(y2 - y1), (x2 - x1)
            norm = math.hypot(nx, ny)
            if norm < 1e-9:
                continue
            min_a = min(nx * px + ny * py for px, py in poly_a)
            max_a = max(nx * px + ny * py for px, py in poly_a)
            min_b = min(nx * px + ny * py for px, py in poly_b)
            max_b = max(nx * px + ny * py for px, py in poly_b)
            if max_a < min_b or max_b < min_a:
                return False
    return True


def obb_min_distance(poly_a: Sequence[Point2D], poly_b: Sequence[Point2D]) -> float:
    """计算两个 OBB 之间的最小欧氏净空距离（重叠时返回 0.0）。"""
    if obb_overlap(poly_a, poly_b):
        return 0.0
    best = float("inf")
    na, nb = len(poly_a), len(poly_b)
    for px, py in poly_a:
        for j in range(nb):
            ax, ay = poly_b[j]
            bx, by = poly_b[(j + 1) % nb]
            d = point_to_segment_dist(px, py, ax, ay, bx, by)
            if d < best:
                best = d
    for px, py in poly_b:
        for i in range(na):
            ax, ay = poly_a[i]
            bx, by = poly_a[(i + 1) % na]
            d = point_to_segment_dist(px, py, ax, ay, bx, by)
            if d < best:
                best = d
    return best


def compute_vehicle_reference_points(
    pose: NormalizedPose,
    profile: VehicleProfile,
) -> tuple[Point2D, Point2D, Point2D]:
    """按车辆定位模式与异构车长解耦返回 `(rear_xy, center_xy, front_xy)`。"""
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    if profile.gnss_ref_mode == "rear":
        rx, ry = pose.x, pose.y
        cx = rx + profile.center_to_rear_m * c
        cy = ry + profile.center_to_rear_m * s
    else:
        cx, cy = pose.x, pose.y
        rx = cx - profile.center_to_rear_m * c
        ry = cy - profile.center_to_rear_m * s
    fx = cx + profile.half_length * c
    fy = cy + profile.half_length * s
    return ((rx, ry), (cx, cy), (fx, fy))
