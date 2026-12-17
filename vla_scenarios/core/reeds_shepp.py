"""Reeds-Shepp 最小转弯半径运动学最短路径规划器（借鉴 PythonRobotics / Apollo OpenSpace）。

专为 VLA 任务 2.1 任意朝向规范泊车（垂直/平行/斜列）与 2.2/2.3 狭小空间零碰撞调头提供
严格满足最小转弯半径 R_min 的解析曲率曲线（支持前进 + 倒车换向段）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

Point2D = tuple[float, float]


@dataclass(frozen=True)
class ReedsSheppPath:
    """单条 Reeds-Shepp 解析曲线及其离散采样点。"""

    lengths: tuple[float, ...]          # 归一化弧长（>0 前进，<0 倒车）
    ctypes: tuple[str, ...]             # 每段类型: 'L' | 'R' | 'S'
    total_length_m: float               # 物理总弧长 (m)
    xs: tuple[float, ...]
    ys: tuple[float, ...]
    yaws: tuple[float, ...]
    directions: tuple[int, ...]         # +1 前进，-1 倒车

    @property
    def num_cusps(self) -> int:
        cusps = 0
        for a, b in zip(self.directions, self.directions[1:]):
            if a * b < 0:
                cusps += 1
        return cusps


def _mod2pi(x: float) -> float:
    v = x % (2.0 * math.pi)
    if v < -math.pi:
        v += 2.0 * math.pi
    elif v > math.pi:
        v -= 2.0 * math.pi
    return v


def _polar(x: float, y: float) -> tuple[float, float]:
    return math.hypot(x, y), math.atan2(y, x)


def _LSL(x: float, y: float, phi: float):
    u, t = _polar(x - math.sin(phi), y - 1.0 + math.cos(phi))
    if t >= 0.0:
        v = _mod2pi(phi - t)
        if v >= 0.0:
            return True, t, u, v
    return False, 0.0, 0.0, 0.0


def _LSR(x: float, y: float, phi: float):
    u1, t1 = _polar(x + math.sin(phi), y - 1.0 - math.cos(phi))
    u1_sq = u1 * u1
    if u1_sq >= 4.0:
        u = math.sqrt(u1_sq - 4.0)
        theta = math.atan2(2.0, u)
        t = _mod2pi(t1 + theta)
        v = _mod2pi(t - phi)
        if t >= 0.0 and v >= 0.0:
            return True, t, u, v
    return False, 0.0, 0.0, 0.0


def _LRL(x: float, y: float, phi: float):
    u1, t1 = _polar(x - math.sin(phi), y - 1.0 + math.cos(phi))
    if u1 <= 4.0:
        u = -2.0 * math.asin(0.25 * u1)
        t = _mod2pi(t1 + 0.5 * u + math.pi)
        v = _mod2pi(phi - t + u)
        if t >= 0.0 and u <= 0.0:
            return True, t, u, v
    return False, 0.0, 0.0, 0.0


def _LRLRn(x: float, y: float, phi: float):
    xi = x + math.sin(phi)
    eta = y - 1.0 - math.cos(phi)
    rho = 0.25 * (2.0 + math.hypot(xi, eta))
    if rho <= 1.0:
        u = math.acos(rho)
        t, v = _calc_tau_omega(u, -u, xi, eta, phi)
        if t >= 0.0 and v <= 0.0:
            return True, t, u, v
    return False, 0.0, 0.0, 0.0


def _LRLRp(x: float, y: float, phi: float):
    xi = x + math.sin(phi)
    eta = y - 1.0 - math.cos(phi)
    rho = (20.0 - xi * xi - eta * eta) / 16.0
    if 0.0 <= rho <= 1.0:
        u = -math.acos(rho)
        if u >= -0.5 * math.pi:
            t, v = _calc_tau_omega(u, u, xi, eta, phi)
            if t >= 0.0 and v >= 0.0:
                return True, t, u, v
    return False, 0.0, 0.0, 0.0


def _calc_tau_omega(u: float, v: float, xi: float, eta: float, phi: float) -> tuple[float, float]:
    delta = _mod2pi(u - v)
    A = math.sin(u) - math.sin(delta)
    B = math.cos(u) - math.cos(delta) - 1.0
    t1 = math.atan2(eta * A - xi * B, xi * A + eta * B)
    t2 = 2.0 * (math.cos(delta) - math.cos(v) - math.cos(u)) + 3.0
    tau = _mod2pi(t1 + math.pi) if t2 < 0.0 else _mod2pi(t1)
    omega = _mod2pi(tau - u + v - phi)
    return tau, omega


def _LRSL(x: float, y: float, phi: float):
    xi = x - math.sin(phi)
    eta = y - 1.0 + math.cos(phi)
    rho, theta = _polar(xi, eta)
    if rho >= 2.0:
        r = math.sqrt(rho * rho - 4.0)
        u = 2.0 - r
        t = _mod2pi(theta + math.atan2(r, -2.0))
        v = _mod2pi(phi - 0.5 * math.pi - t)
        if t >= 0.0 and u <= 0.0 and v <= 0.0:
            return True, t, u, v
    return False, 0.0, 0.0, 0.0


def _LRSR(x: float, y: float, phi: float):
    xi = x + math.sin(phi)
    eta = y - 1.0 - math.cos(phi)
    rho, theta = _polar(-eta, xi)
    if rho >= 2.0:
        t = theta
        u = 2.0 - rho
        v = _mod2pi(t + 0.5 * math.pi - phi)
        if t >= 0.0 and u <= 0.0 and v <= 0.0:
            return True, t, u, v
    return False, 0.0, 0.0, 0.0


def _LRSLR(x: float, y: float, phi: float):
    xi = x + math.sin(phi)
    eta = y - 1.0 - math.cos(phi)
    rho, _ = _polar(xi, eta)
    if rho >= 2.0:
        u = 4.0 - math.sqrt(max(0.0, rho * rho - 4.0))
        if u <= 0.0:
            t = _mod2pi(math.atan2((4.0 - u) * xi - 2.0 * eta, -2.0 * xi + (u - 4.0) * eta))
            v = _mod2pi(t - phi)
            if t >= 0.0 and v >= 0.0:
                return True, t, u, v
    return False, 0.0, 0.0, 0.0


def _generate_candidate_words(x: float, y: float, phi: float) -> list[tuple[tuple[float, ...], tuple[str, ...]]]:
    cands: list[tuple[tuple[float, ...], tuple[str, ...]]] = []

    def _add(lengths: Sequence[float], ctypes: Sequence[str]) -> None:
        if any(math.isnan(v) or math.isinf(v) for v in lengths):
            return
        cands.append((tuple(float(v) for v in lengths), tuple(ctypes)))

    def _apply_sym(fn, base_types: tuple[str, ...], *, extra_len: Callable[[float, float, float], tuple[float, ...]] | None = None):
        ref_types = tuple("R" if c == "L" else ("L" if c == "R" else "S") for c in base_types)
        for sx, sy, sp, neg, ctypes in (
            (1.0, 1.0, 1.0, 1.0, base_types),
            (-1.0, 1.0, -1.0, -1.0, base_types),
            (1.0, -1.0, -1.0, 1.0, ref_types),
            (-1.0, -1.0, 1.0, -1.0, ref_types),
        ):
            ok, t, u, v = fn(sx * x, sy * y, sp * phi)
            if ok:
                raw_l = extra_len(t, u, v) if extra_len is not None else (t, u, v)
                _add([neg * val for val in raw_l], ctypes)

    _apply_sym(_LSL, ("L", "S", "L"))
    _apply_sym(_LSR, ("L", "S", "R"))
    _apply_sym(_LRL, ("L", "R", "L"))
    _apply_sym(_LRLRn, ("L", "R", "L", "R"), extra_len=lambda t, u, v: (t, u, -u, v))
    _apply_sym(_LRLRp, ("L", "R", "L", "R"), extra_len=lambda t, u, v: (t, u, u, v))
    _apply_sym(_LRSL, ("L", "R", "S", "L"), extra_len=lambda t, u, v: (t, -0.5 * math.pi, u, v))
    _apply_sym(_LRSR, ("L", "R", "S", "R"), extra_len=lambda t, u, v: (t, -0.5 * math.pi, u, v))
    _apply_sym(_LRSLR, ("L", "R", "S", "L", "R"), extra_len=lambda t, u, v: (t, -0.5 * math.pi, u, -0.5 * math.pi, v))
    # Time-flipped CCSC (LSRL / RSRL)
    xb = x * math.cos(phi) + y * math.sin(phi)
    yb = x * math.sin(phi) - y * math.cos(phi)
    for fn, base_types in ((_LRSL, ("L", "S", "R", "L")), (_LRSR, ("R", "S", "R", "L"))):
        ref_types = tuple("R" if c == "L" else ("L" if c == "R" else "S") for c in base_types)
        for sx, sy, sp, neg, ctypes in (
            (1.0, 1.0, 1.0, 1.0, base_types),
            (-1.0, 1.0, -1.0, -1.0, base_types),
            (1.0, -1.0, -1.0, 1.0, ref_types),
            (-1.0, -1.0, 1.0, -1.0, ref_types),
        ):
            ok, t, u, v = fn(sx * xb, sy * yb, sp * phi)
            if ok:
                raw_l = (v, u, -0.5 * math.pi, t)
                _add([neg * val for val in raw_l], ctypes)
    return cands


def _sample_rs_word(
    sx: float,
    sy: float,
    syaw: float,
    lengths: Sequence[float],
    ctypes: Sequence[str],
    min_radius_m: float,
    step_m: float = 0.45,
) -> ReedsSheppPath:
    max_c = 1.0 / max(0.5, min_radius_m)
    xs: list[float] = [sx]
    ys: list[float] = [sy]
    yaws: list[float] = [syaw]
    dirs: list[int] = [1 if (lengths and lengths[0] >= 0.0) else -1]

    cx, cy, cyaw = sx, sy, syaw
    total_len = 0.0
    for seg_l, ctype in zip(lengths, ctypes):
        phys_l = seg_l * min_radius_m
        if abs(phys_l) < 1e-4:
            continue
        d = 1 if phys_l >= 0.0 else -1
        total_len += abs(phys_l)
        n_steps = max(1, int(math.ceil(abs(phys_l) / max(0.10, step_m))))
        ds = phys_l / float(n_steps)
        for _ in range(n_steps):
            if ctype == "S":
                cx += ds * math.cos(cyaw)
                cy += ds * math.sin(cyaw)
            elif ctype == "L":
                dtheta = ds * max_c
                cx += min_radius_m * (math.sin(cyaw + dtheta) - math.sin(cyaw))
                cy -= min_radius_m * (math.cos(cyaw + dtheta) - math.cos(cyaw))
                cyaw = _mod2pi(cyaw + dtheta)
            else:  # 'R'
                dtheta = -ds * max_c
                cx -= min_radius_m * (math.sin(cyaw + dtheta) - math.sin(cyaw))
                cy += min_radius_m * (math.cos(cyaw + dtheta) - math.cos(cyaw))
                cyaw = _mod2pi(cyaw + dtheta)
            xs.append(cx)
            ys.append(cy)
            yaws.append(cyaw)
            dirs.append(d)

    return ReedsSheppPath(
        lengths=tuple(lengths),
        ctypes=tuple(ctypes),
        total_length_m=total_len,
        xs=tuple(xs),
        ys=tuple(ys),
        yaws=tuple(yaws),
        directions=tuple(dirs),
    )


def plan_reeds_shepp_paths(
    start: tuple[float, float, float],
    goal: tuple[float, float, float],
    *,
    min_radius_m: float = 5.5,
    step_m: float = 0.45,
    allow_reverse: bool = True,
    reverse_penalty: float = 1.6,
    cusp_penalty_m: float = 4.5,
    is_collision_free: Callable[[ReedsSheppPath], bool] | None = None,
) -> list[ReedsSheppPath]:
    """生成从 `start=(x,y,yaw)` 到 `goal=(x,y,yaw)` 按综合代价排序的 Reeds-Shepp 候选路径。"""
    sx, sy, syaw = start
    gx, gy, gyaw = goal
    dx = gx - sx
    dy = gy - sy
    c, s = math.cos(syaw), math.sin(syaw)
    lx = (dx * c + dy * s) / max(0.5, min_radius_m)
    ly = (-dx * s + dy * c) / max(0.5, min_radius_m)
    phi = _mod2pi(gyaw - syaw)

    raw_words = _generate_candidate_words(lx, ly, phi)
    scored: list[tuple[float, ReedsSheppPath]] = []
    for lengths, ctypes in raw_words:
        if not allow_reverse and any(v < -1e-4 for v in lengths):
            continue
        path = _sample_rs_word(sx, sy, syaw, lengths, ctypes, min_radius_m=min_radius_m, step_m=step_m)
        if not path.xs:
            continue
        # 校验终点收敛精度（过滤数值退化分支）
        if math.hypot(path.xs[-1] - gx, path.ys[-1] - gy) > 0.35 or abs(_mod2pi(path.yaws[-1] - gyaw)) > 0.15:
            continue
        if is_collision_free is not None and not is_collision_free(path):
            continue
        rev_len = sum(abs(v) * min_radius_m for v in lengths if v < 0.0)
        fwd_len = path.total_length_m - rev_len
        cost = fwd_len + reverse_penalty * rev_len + cusp_penalty_m * path.num_cusps
        scored.append((cost, path))

    scored.sort(key=lambda item: item[0])
    return [p for _, p in scored]


def split_rs_segments(path: ReedsSheppPath) -> list[tuple[int, list[Point2D]]]:
    """将 Reeds-Shepp 路径按前进 (+1) / 倒车 (-1) 换向点切分为有序折线段，便于底盘顺序跟踪。"""
    if len(path.xs) < 2:
        return []
    segs: list[tuple[int, list[Point2D]]] = []
    cur_dir = path.directions[1] if len(path.directions) > 1 else path.directions[0]
    cur_pts: list[Point2D] = [(path.xs[0], path.ys[0])]
    for i in range(1, len(path.xs)):
        d = path.directions[i]
        pt = (path.xs[i], path.ys[i])
        if d != cur_dir and len(cur_pts) >= 2:
            segs.append((cur_dir, cur_pts))
            cur_dir = d
            cur_pts = [cur_pts[-1], pt]
        else:
            cur_pts.append(pt)
    if len(cur_pts) >= 2:
        segs.append((cur_dir, cur_pts))
    return segs
