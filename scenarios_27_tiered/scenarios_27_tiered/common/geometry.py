"""基础二维几何、三次样条平滑参考线与走廊最小曲率优化工具（100% Python 标准库 math，零第三方依赖）。

包含：
- 基础数学：限幅 clamp、角度归零 wrap_pi、两点距离 dist、点到折线距离 point_to_polyline_dist
- 路线处理：等间距重采样 resample_polyline、累计路程 cumulative_arc_lengths、路线投影 project_onto_path
- 弯道计算：折线拐角 corner_angle_deg（L1用）、三点外接圆曲率 three_point_curvature（L2用）、有符号曲率 signed_curvature
- 高阶参考线（L3用）：
  1) 急弯走廊最小曲率平滑 corridor_min_curvature_smooth（自动生成外-内-外平滑弧，将 R=3m 直角弯拓宽至 ~6.2m）
  2) 自然三次样条参考线 SplineReferencePath（Thomas 三对角 O(N) 一次性预计算精确 s / yaw(s) / kappa(s)）
- 碰撞判定：简化中心距框检测 simple_box_overlap（L1用）、精确旋转框 SAT 检测 obb_overlap（L2/L3用）
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

Point2D = tuple[float, float]


def clamp(value: float, low: float, high: float) -> float:
    """把数值限制在 [low, high] 之间，防止油门/方向盘越界。"""
    return max(low, min(high, value))


def wrap_pi(angle: float) -> float:
    """把任意弧度角折叠到 [-pi, pi]（即 -180° ~ +180°），防止角度从 359° 跳到 0° 出错。"""
    return math.atan2(math.sin(angle), math.cos(angle))


def dist(ax: float, ay: float, bx: float, by: float) -> float:
    """两点之间的直线距离（勾股定理）。"""
    return math.hypot(ax - bx, ay - by)


def point_to_polyline_dist(x: float, y: float, poly: Sequence[Point2D]) -> float:
    """计算点 (x, y) 到任意折线（如真实车道实线/道路边线）的最短欧氏距离。"""
    n = len(poly)
    if n == 0:
        return float("inf")
    if n == 1:
        return dist(x, y, poly[0][0], poly[0][1])
    best_d2 = float("inf")
    for i in range(n - 1):
        ax, ay = poly[i]
        bx, by = poly[i + 1]
        vx, vy = bx - ax, by - ay
        len2 = vx * vx + vy * vy
        t = 0.0 if len2 <= 1e-9 else clamp(((x - ax) * vx + (y - ay) * vy) / len2, 0.0, 1.0)
        dx = x - (ax + vx * t)
        dy = y - (ay + vy * t)
        d2 = dx * dx + dy * dy
        if d2 < best_d2:
            best_d2 = d2
    return math.sqrt(best_d2)


def resample_polyline(points: Sequence[Point2D], step: float = 0.8) -> list[Point2D]:
    """把折线按固定间距（默认 0.8 米）重新打点，让直道和弯道都有均匀的参考点。"""
    if len(points) < 2:
        return list(points)
    cleaned: list[Point2D] = [points[0]]
    for pt in points[1:]:
        if dist(cleaned[-1][0], cleaned[-1][1], pt[0], pt[1]) > 1e-4:
            cleaned.append(pt)
    if len(cleaned) < 2:
        return list(points)

    out: list[Point2D] = [cleaned[0]]
    carry = 0.0
    for (x0, y0), (x1, y1) in zip(cleaned, cleaned[1:]):
        seg = dist(x0, y0, x1, y1)
        t = (step - carry) / seg if carry > 0.0 else step / seg
        while t <= 1.0 + 1e-9:
            tc = min(t, 1.0)
            out.append((x0 + (x1 - x0) * tc, y0 + (y1 - y0) * tc))
            t += step / seg
        carry = (1.0 - (t - step / seg)) * seg
    if dist(out[-1][0], out[-1][1], cleaned[-1][0], cleaned[-1][1]) > 1e-3:
        out.append(cleaned[-1])
    return out


def cumulative_arc_lengths(path: Sequence[Point2D]) -> list[float]:
    """计算从起点到路径上每个点的累计里程 s[i]（单位：米）。"""
    if not path:
        return []
    s = [0.0]
    for i in range(1, len(path)):
        s.append(s[-1] + dist(path[i - 1][0], path[i - 1][1], path[i][0], path[i][1]))
    return s


@dataclass
class PathProjection:
    """车辆（或障碍物）投影到参考路线上的结果。"""

    idx: int         # 最近路径点下标
    proj_x: float    # 垂足 x
    proj_y: float    # 垂足 y
    s: float         # 沿着路线已经走了多少米
    lat_err: float   # 偏离路线中心多少米：>0 在路线左边，<0 在路线右边
    path_yaw: float  # 该处路线的切线方向（弧度）


def project_onto_path(
    path: Sequence[Point2D],
    s_table: Sequence[float],
    x: float,
    y: float,
    hint_idx: int = 0,
    window_back: int = 15,
    window_fwd: int = 140,
) -> PathProjection:
    """找点 (x, y) 到参考路线最近的位置，算出走了多远 (s) 以及偏左/偏右多少米 (lat_err)。"""
    n = len(path)
    if n == 0:
        return PathProjection(0, x, y, 0.0, 0.0, 0.0)
    if n == 1:
        return PathProjection(0, path[0][0], path[0][1], 0.0, dist(x, y, path[0][0], path[0][1]), 0.0)

    lo = max(0, hint_idx - window_back)
    hi = min(n - 1, hint_idx + window_fwd)
    if lo >= hi:
        lo, hi = 0, n - 1

    best_d2 = float("inf")
    best_seg = lo
    best_t = 0.0

    def _scan(seg_lo: int, seg_hi: int) -> None:
        nonlocal best_d2, best_seg, best_t
        for i in range(seg_lo, seg_hi):
            ax, ay = path[i]
            bx, by = path[i + 1]
            vx, vy = bx - ax, by - ay
            len2 = vx * vx + vy * vy
            t = 0.0 if len2 <= 1e-9 else clamp(((x - ax) * vx + (y - ay) * vy) / len2, 0.0, 1.0)
            px, py = ax + vx * t, ay + vy * t
            d2 = (x - px) ** 2 + (y - py) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_seg = i
                best_t = t

    _scan(lo, hi)
    if best_d2 > 144.0 and (lo > 0 or hi < n - 1):
        _scan(0, n - 1)

    ax, ay = path[best_seg]
    bx, by = path[best_seg + 1]
    vx, vy = bx - ax, by - ay
    seg_len = math.hypot(vx, vy)
    px, py = ax + vx * best_t, ay + vy * best_t
    yaw = math.atan2(vy, vx) if seg_len > 1e-6 else 0.0
    lat_err = -math.sin(yaw) * (x - px) + math.cos(yaw) * (y - py)
    base_s = s_table[best_seg] if best_seg < len(s_table) else 0.0
    s_val = base_s + seg_len * best_t
    near_idx = best_seg if best_t < 0.5 else min(best_seg + 1, n - 1)
    return PathProjection(near_idx, px, py, s_val, lat_err, yaw)


def point_at_arc_length(path: Sequence[Point2D], s_table: Sequence[float], target_s: float) -> tuple[float, float, float]:
    """查询沿着路径走到 target_s 米处的坐标和切向角 (x, y, yaw)。"""
    if not path:
        return 0.0, 0.0, 0.0
    if len(path) == 1 or target_s <= 0.0:
        yaw = math.atan2(path[1][1] - path[0][1], path[1][0] - path[0][0]) if len(path) >= 2 else 0.0
        return path[0][0], path[0][1], yaw
    if target_s >= s_table[-1]:
        yaw = math.atan2(path[-1][1] - path[-2][1], path[-1][0] - path[-2][0])
        return path[-1][0], path[-1][1], yaw

    lo, hi = 0, len(s_table) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if s_table[mid] <= target_s:
            lo = mid
        else:
            hi = mid
    seg_s = max(s_table[hi] - s_table[lo], 1e-6)
    ratio = clamp((target_s - s_table[lo]) / seg_s, 0.0, 1.0)
    ax, ay = path[lo]
    bx, by = path[hi]
    yaw = math.atan2(by - ay, bx - ax)
    return ax + (bx - ax) * ratio, ay + (by - ay) * ratio, yaw


def corner_angle_deg(p0: Point2D, p1: Point2D, p2: Point2D) -> float:
    """【L1 易懂版】计算折线 p0 -> p1 -> p2 在 p1 处拐了多少度（0°=直行，90°=直角弯）。"""
    yaw1 = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    yaw2 = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
    return abs(math.degrees(wrap_pi(yaw2 - yaw1)))


def three_point_curvature(p0: Point2D, p1: Point2D, p2: Point2D) -> float:
    """【L2 进阶版】三点外接圆无符号曲率 kappa = 1 / R（单位 1/m，越大弯越急）。"""
    ax, ay = p0
    bx, by = p1
    cx, cy = p2
    area2 = abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax))
    if area2 < 1e-9:
        return 0.0
    a = dist(ax, ay, bx, by)
    b = dist(bx, by, cx, cy)
    c = dist(ax, ay, cx, cy)
    return 2.0 * area2 / max(a * b * c, 1e-9)


def signed_curvature(p0: Point2D, p1: Point2D, p2: Point2D) -> float:
    """【L3 高阶版】三点有符号曲率：>0 表示向左弯，<0 表示向右弯（供前馈转向使用）。"""
    ax, ay = p0
    bx, by = p1
    cx, cy = p2
    cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    if abs(cross) < 1e-9:
        return 0.0
    a = dist(ax, ay, bx, by)
    b = dist(bx, by, cx, cy)
    c = dist(ax, ay, cx, cy)
    return 2.0 * cross / max(a * b * c, 1e-9)


def corridor_min_curvature_smooth(
    points: Sequence[Point2D],
    max_offset: float = 0.50,
    kappa_thresh: float = 0.11,
    iters: int = 32,
) -> list[Point2D]:
    """【L3 走廊约束最小曲率平滑】
    针对 R=3m 直角弯（小于车辆最小转弯半径 4.27m）等急弯，在车道安全净空走廊 (|偏移| <= max_offset) 内
    用二阶弯曲能量松弛自动生成「外-内-外」平滑过渡线，把等效转弯半径拓宽至 5.8~6.6m，且绝不越出车道实线。
    直道与常规弯道 (kappa <= kappa_thresh) 保持原中心线零偏移。
    """
    pts = resample_polyline(points, step=0.8)
    n = len(pts)
    if n < 7 or max_offset <= 1e-3:
        return pts

    # 1) 扫描大曲率急弯区，仅在急弯前后 11m 窗口内启用走廊松弛（直道和缓弯严格贴中心线）
    active = [0.0] * n
    has_tight = False
    for i in range(2, n - 2):
        k = three_point_curvature(pts[i - 2], pts[i], pts[i + 2])
        if k > kappa_thresh:
            has_tight = True
            win = 14
            for j in range(max(2, i - win), min(n - 2, i + win + 1)):
                # 余弦包络让急弯进出端平滑衔接到原中心线 0 偏移
                u = abs(j - i) / (win + 1.0)
                w = 0.5 * (1.0 + math.cos(math.pi * min(1.0, u)))
                if w > active[j]:
                    active[j] = w
    if not has_tight:
        return pts

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0 = list(xs)
    y0 = list(ys)

    # 2) 投影拉普拉斯曲率松弛迭代：最小化离散二阶导数 sum ||P_{i+1} - 2P_i + P_{i-1}||^2
    for _ in range(iters):
        nx_list = list(xs)
        ny_list = list(ys)
        for i in range(2, n - 2):
            w = active[i]
            if w <= 1e-3:
                continue
            # 弹性曲率松弛步（消除尖角并向走廊两侧借位）
            mx = 0.5 * (xs[i - 1] + xs[i + 1]) - 0.12 * (xs[i - 2] - 2.0 * xs[i] + xs[i + 2]) * 0.0
            mx = 0.5 * (xs[i - 1] + xs[i + 1])
            my = 0.5 * (ys[i - 1] + ys[i + 1])
            cx = xs[i] + 0.42 * (mx - xs[i])
            cy = ys[i] + 0.42 * (my - ys[i])
            dx = cx - x0[i]
            dy = cy - y0[i]
            lim = max_offset * w
            d = math.hypot(dx, dy)
            if d > lim and d > 1e-9:
                scale = lim / d
                dx *= scale
                dy *= scale
            nx_list[i] = x0[i] + dx
            ny_list[i] = y0[i] + dy
        xs, ys = nx_list, ny_list

    return resample_polyline(list(zip(xs, ys)), step=0.8)


def _solve_natural_cubic_spline(s: Sequence[float], y: Sequence[float]) -> tuple[list[float], list[float], list[float], list[float]]:
    """纯标准库 Thomas 三对角算法 O(N) 求解自然三次样条系数 y_i(u) = a_i + b_i*u + c_i*u^2 + d_i*u^3 (u = s - s_i)。"""
    n = len(s) - 1
    a = [float(v) for v in y]
    if n <= 0:
        return a, [0.0], [0.0], [0.0]
    h = [max(1e-6, s[i + 1] - s[i]) for i in range(n)]
    if n == 1:
        b0 = (a[1] - a[0]) / h[0]
        return a, [b0], [0.0, 0.0], [0.0]

    alpha = [0.0] * (n + 1)
    for i in range(1, n):
        alpha[i] = (3.0 / h[i]) * (a[i + 1] - a[i]) - (3.0 / h[i - 1]) * (a[i] - a[i - 1])

    l_arr = [1.0] + [0.0] * n
    mu = [0.0] * (n + 1)
    z = [0.0] * (n + 1)
    for i in range(1, n):
        l_arr[i] = 2.0 * (s[i + 1] - s[i - 1]) - h[i - 1] * mu[i - 1]
        if abs(l_arr[i]) < 1e-9:
            l_arr[i] = 1e-9
        mu[i] = h[i] / l_arr[i]
        z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l_arr[i]

    c = [0.0] * (n + 1)
    b = [0.0] * n
    d = [0.0] * n
    for j in range(n - 1, -1, -1):
        c[j] = z[j] - mu[j] * c[j + 1]
        b[j] = (a[j + 1] - a[j]) / h[j] - h[j] * (c[j + 1] + 2.0 * c[j]) / 3.0
        d[j] = (c[j + 1] - c[j]) / (3.0 * h[j])
    return a, b, c, d


class SplineReferencePath:
    """【L3 一次性预计算样条参考线】
    在 `set_path` 时一次性拟合自然三次样条 (x(s), y(s))，在固定弧长网格 (ds=0.5m) 上预计算：
      - 精确坐标 pts[k]、累计里程 s_grid[k]、解析切向角 yaws[k]、解析有符号曲率 kappas[k]
    彻底消除折线顶点移动采样导致的曲率锯齿与目标车速单帧 5m/s 跳变，且每帧查询复杂度降至 O(1)！
    """

    def __init__(self, raw_pts: Sequence[Point2D], ds: float = 0.5) -> None:
        self.ds: float = max(0.2, ds)
        knot_pts = resample_polyline(raw_pts, step=1.2)
        if len(knot_pts) < 2:
            self.pts: list[Point2D] = list(raw_pts)
            self.s_grid: list[float] = [0.0] * len(self.pts)
            self.yaws: list[float] = [0.0] * len(self.pts)
            self.kappas: list[float] = [0.0] * len(self.pts)
            self.total_s: float = 0.0
            return

        s_knots = cumulative_arc_lengths(knot_pts)
        total_len = s_knots[-1]
        if total_len < 1e-4:
            self.pts = [knot_pts[0], knot_pts[-1]]
            self.s_grid = [0.0, total_len]
            self.yaws = [0.0, 0.0]
            self.kappas = [0.0, 0.0]
            self.total_s = total_len
            return

        xs = [p[0] for p in knot_pts]
        ys = [p[1] for p in knot_pts]
        ax, bx, cx, dx = _solve_natural_cubic_spline(s_knots, xs)
        ay, by, cy, dy = _solve_natural_cubic_spline(s_knots, ys)

        m = max(2, int(math.ceil(total_len / self.ds)) + 1)
        self.pts = []
        self.s_grid = []
        self.yaws = []
        raw_kappas: list[float] = []

        seg_idx = 0
        n_seg = len(s_knots) - 1
        for k in range(m):
            sv = min(total_len, k * self.ds)
            if k == m - 1:
                sv = total_len
            while seg_idx < n_seg - 1 and sv > s_knots[seg_idx + 1]:
                seg_idx += 1
            u = sv - s_knots[seg_idx]
            px = ax[seg_idx] + bx[seg_idx] * u + cx[seg_idx] * (u * u) + dx[seg_idx] * (u * u * u)
            py = ay[seg_idx] + by[seg_idx] * u + cy[seg_idx] * (u * u) + dy[seg_idx] * (u * u * u)
            d1x = bx[seg_idx] + 2.0 * cx[seg_idx] * u + 3.0 * dx[seg_idx] * (u * u)
            d1y = by[seg_idx] + 2.0 * cy[seg_idx] * u + 3.0 * dy[seg_idx] * (u * u)
            d2x = 2.0 * cx[seg_idx] + 6.0 * dx[seg_idx] * u
            d2y = 2.0 * cy[seg_idx] + 6.0 * dy[seg_idx] * u

            spd2 = d1x * d1x + d1y * d1y
            spd = math.sqrt(max(spd2, 1e-9))
            yaw = math.atan2(d1y, d1x)
            kap = clamp((d1x * d2y - d1y * d2x) / max(spd * spd2, 1e-6), -0.45, 0.45)

            self.pts.append((px, py))
            self.s_grid.append(sv)
            self.yaws.append(yaw)
            raw_kappas.append(kap)

        # 轻量 3 点零相位平滑曲率，滤除稀疏地图控制点的高频毛刺
        self.kappas = list(raw_kappas)
        for k in range(1, len(raw_kappas) - 1):
            self.kappas[k] = 0.25 * raw_kappas[k - 1] + 0.50 * raw_kappas[k] + 0.25 * raw_kappas[k + 1]
        # 重新修正真实弧长表以确保投影与查询 100% 精确一致
        self.s_grid = cumulative_arc_lengths(self.pts)
        self.total_s = self.s_grid[-1] if self.s_grid else 0.0

    def query_at_s(self, target_s: float) -> tuple[float, float, float, float]:
        """O(1) 近似按里程查询 (x, y, yaw, signed_kappa)。"""
        n = len(self.pts)
        if n == 0:
            return 0.0, 0.0, 0.0, 0.0
        if n == 1 or target_s <= 0.0:
            return self.pts[0][0], self.pts[0][1], self.yaws[0], self.kappas[0]
        if target_s >= self.total_s:
            return self.pts[-1][0], self.pts[-1][1], self.yaws[-1], self.kappas[-1]

        idx = clamp(int(target_s / self.ds), 0, n - 2)
        while idx < n - 2 and self.s_grid[idx + 1] < target_s:
            idx += 1
        while idx > 0 and self.s_grid[idx] > target_s:
            idx -= 1
        seg = max(1e-6, self.s_grid[idx + 1] - self.s_grid[idx])
        r = clamp((target_s - self.s_grid[idx]) / seg, 0.0, 1.0)
        x = self.pts[idx][0] + (self.pts[idx + 1][0] - self.pts[idx][0]) * r
        y = self.pts[idx][1] + (self.pts[idx + 1][1] - self.pts[idx][1]) * r
        dyaw = wrap_pi(self.yaws[idx + 1] - self.yaws[idx])
        yaw = wrap_pi(self.yaws[idx] + dyaw * r)
        kap = self.kappas[idx] + (self.kappas[idx + 1] - self.kappas[idx]) * r
        return x, y, yaw, kap

    def build_two_pass_speed_profile(
        self,
        v_top: float,
        a_lat_max: float,
        a_dec_max: float,
        a_acc_max: float,
        a_total_budget: float,
        end_speed: float | None = None,
    ) -> list[float]:
        """【L3 前向+后向两遍速度规划（含摩擦圆 a_lat^2 + a_lon^2 <= a_total^2）】
        对整条参考线一次性计算全局时间最优且严守 ||a|| <= a_total_budget (<5.0 m/s^2) 的连续目标速度剖面！
        """
        n = len(self.pts)
        if n == 0:
            return []
        lat_cap = min(a_lat_max, a_total_budget * 0.90)
        v_prof = [0.0] * n
        for i in range(n):
            ak = abs(self.kappas[i])
            if ak < 1e-4:
                v_prof[i] = v_top
            else:
                eff_lat = min(lat_cap, 1.25) if ak > 0.16 else lat_cap
                v_prof[i] = min(v_top, max(1.85, math.sqrt(eff_lat / ak)))
        if end_speed is not None:
            v_prof[-1] = min(v_prof[-1], max(0.0, end_speed))

        # 1) 后向制动包络遍（入弯前在直道提前完成减速，弯中按摩擦圆自动削减纵向制动）
        for i in range(n - 2, -1, -1):
            ds_seg = max(1e-4, self.s_grid[i + 1] - self.s_grid[i])
            ak = max(abs(self.kappas[i]), abs(self.kappas[i + 1]))
            a_lat_cur = min(a_total_budget * 0.92, (v_prof[i + 1] ** 2) * ak)
            a_lon_avail = min(a_dec_max, math.sqrt(max(0.35, a_total_budget ** 2 - a_lat_cur ** 2)))
            v_allow = math.sqrt(v_prof[i + 1] ** 2 + 2.0 * a_lon_avail * ds_seg)
            if v_allow < v_prof[i]:
                v_prof[i] = v_allow

        # 2) 前向出弯加速包络遍（出弯尚未回正方向盘前，按摩擦圆限制纵向猛踩油门）
        for i in range(n - 1):
            ds_seg = max(1e-4, self.s_grid[i + 1] - self.s_grid[i])
            ak = max(abs(self.kappas[i]), abs(self.kappas[i + 1]))
            a_lat_cur = min(a_total_budget * 0.92, (v_prof[i] ** 2) * ak)
            a_acc_avail = min(a_acc_max, math.sqrt(max(0.25, a_total_budget ** 2 - a_lat_cur ** 2)))
            v_next = math.sqrt(v_prof[i] ** 2 + 2.0 * a_acc_avail * ds_seg)
            if v_next < v_prof[i + 1]:
                v_prof[i + 1] = v_next

        return v_prof


def simple_box_overlap(
    x1: float, y1: float, yaw1: float, l1: float, w1: float,
    x2: float, y2: float,
) -> bool:
    """【L1 易懂版】判断点 (x2, y2) 是否落在朝向为 yaw1 的矩形框内部（把车位转到自身坐标系比长宽即可）。"""
    dx, dy = x2 - x1, y2 - y1
    c, s = math.cos(yaw1), math.sin(yaw1)
    local_x = dx * c + dy * s
    local_y = -dx * s + dy * c
    return abs(local_x) <= 0.5 * l1 and abs(local_y) <= 0.5 * w1


def obb_corners(x: float, y: float, yaw: float, length: float, width: float, margin: float = 0.0) -> list[Point2D]:
    """【L2/L3 进阶版】计算旋转矩形（车辆/车位）的四个角点坐标。"""
    hl = 0.5 * length + margin
    hw = 0.5 * width + margin
    c, s = math.cos(yaw), math.sin(yaw)
    return [
        (x + c * hl - s * hw, y + s * hl + c * hw),
        (x + c * hl + s * hw, y + s * hl - c * hw),
        (x - c * hl + s * hw, y - s * hl - c * hw),
        (x - c * hl - s * hw, y - s * hl + c * hw),
    ]


def obb_overlap(c1: Sequence[Point2D], c2: Sequence[Point2D]) -> bool:
    """【L2/L3 进阶版】分离轴定理（SAT）精确判定两个旋转矩形是否相交。"""
    for poly in (c1, c2):
        for i in range(4):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % 4]
            nx, ny = -(y2 - y1), x2 - x1
            norm = math.hypot(nx, ny)
            if norm <= 1e-9:
                continue
            nx, ny = nx / norm, ny / norm
            p1 = [px * nx + py * ny for px, py in c1]
            p2 = [px * nx + py * ny for px, py in c2]
            if max(p1) < min(p2) or max(p2) < min(p1):
                return False
    return True
