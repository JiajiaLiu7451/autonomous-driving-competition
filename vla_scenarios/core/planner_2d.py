"""VLA 园区二维全局路径规划器（膨胀占用栅格 + 8 邻域加权 A* + 碰撞复验视线拉直 + 等弧长重采样）。

关键安全设计：
1. 绝不在搜索失败时静默退回“穿楼直线”，而是显式返回 `ok=False` 与原因；
2. 直线直连与视线拉直均使用真实车身宽度膨胀后的 OBB 扫掠校验，杜绝切楼角刮蹭 (-100)；
3. A* 代价叠加密贴墙惩罚与转弯惩罚，自动让路径沿通道中央平滑绕行。
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

from .control_bridge import StaticBox2D, dist, obb_corners, obb_overlap, resample_polyline

Point2D = tuple[float, float]


@dataclass
class PlanResult:
    ok: bool
    points: list[Point2D] = field(default_factory=list)
    used_astar: bool = False
    start_adjusted: bool = False
    goal_adjusted: bool = False
    reason: str = ""


class CampusPlanner2D:
    """面向 VLA 园区建筑与静态障碍物的纯标准库 2D 全局路径规划器。"""

    def __init__(
        self,
        buildings: Sequence[StaticBox2D],
        *,
        resolution: float = 0.80,
        inflate_m: float = 1.65,
        soft_buffer_m: float = 1.40,
        world_pad_m: float = 20.0,
    ) -> None:
        self.resolution = max(0.35, float(resolution))
        self.inflate_m = max(0.8, float(inflate_m))
        self.soft_buffer_m = max(0.0, float(soft_buffer_m))
        self.world_pad_m = max(8.0, float(world_pad_m))
        self.buildings = list(buildings)

    def _collect_obstacle_polys(
        self,
        extra_boxes: Sequence[StaticBox2D],
        pad_m: float,
    ) -> list[tuple[float, float, float, list[Point2D]]]:
        polys: list[tuple[float, float, float, list[Point2D]]] = []
        for box in (*self.buildings, *extra_boxes):
            eff_l = max(0.4, box.length + 2.0 * pad_m)
            eff_w = max(0.4, box.width + 2.0 * pad_m)
            rad = 0.5 * math.hypot(eff_l, eff_w)
            poly = obb_corners(box.x, box.y, box.yaw_rad, eff_l, eff_w)
            polys.append((box.x, box.y, rad, poly))
        return polys

    @staticmethod
    def _point_in_poly(px: float, py: float, poly: Sequence[Point2D]) -> bool:
        sign = 0
        n = len(poly)
        for i in range(n):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % n]
            cross = (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)
            if abs(cross) <= 1e-6:
                continue
            cur = 1 if cross > 0 else -1
            if sign == 0:
                sign = cur
            elif sign != cur:
                return False
        return True

    def _point_collides(
        self,
        x: float,
        y: float,
        obs_polys: Sequence[tuple[float, float, float, list[Point2D]]],
    ) -> bool:
        for ox, oy, orad, poly in obs_polys:
            if abs(x - ox) > orad or abs(y - oy) > orad:
                continue
            if self._point_in_poly(x, y, poly):
                return True
        return False

    def _segment_free(
        self,
        a: Point2D,
        b: Point2D,
        obs_polys: Sequence[tuple[float, float, float, list[Point2D]]],
        step_m: float = 0.45,
    ) -> bool:
        seg_len = dist(a[0], a[1], b[0], b[1])
        if seg_len < 1e-3:
            return not self._point_collides(a[0], a[1], obs_polys)
        # 快速线段包络 + 细步采样 + 车身 OBB 扫掠双重保险
        steps = max(2, int(math.ceil(seg_len / step_m)))
        for k in range(steps + 1):
            t = k / steps
            px = a[0] + (b[0] - a[0]) * t
            py = a[1] + (b[1] - a[1]) * t
            if self._point_collides(px, py, obs_polys):
                return False
        # 校验真实车身宽度走廊（防止细长角点穿缝）
        yaw = math.atan2(b[1] - a[1], b[0] - a[0])
        mid_x, mid_y = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
        seg_box = obb_corners(mid_x, mid_y, yaw, seg_len, 0.30)
        seg_r = 0.5 * seg_len + 0.5
        for ox, oy, orad, poly in obs_polys:
            if dist(mid_x, mid_y, ox, oy) > seg_r + orad:
                continue
            if obb_overlap(seg_box, poly):
                return False
        return True

    def _snap_to_free(
        self,
        pt: Point2D,
        obs_polys: Sequence[tuple[float, float, float, list[Point2D]]],
        max_radius_m: float = 8.0,
    ) -> tuple[Point2D | None, bool]:
        if not self._point_collides(pt[0], pt[1], obs_polys):
            return pt, False
        step_r = max(0.4, self.resolution * 0.75)
        r = step_r
        while r <= max_radius_m + 1e-6:
            n_ang = max(12, int(round(2.0 * math.pi * r / step_r)))
            for k in range(n_ang):
                ang = (2.0 * math.pi * k) / n_ang
                cand = (pt[0] + r * math.cos(ang), pt[1] + r * math.sin(ang))
                if not self._point_collides(cand[0], cand[1], obs_polys):
                    return cand, True
            r += step_r
        return None, True

    def _shortcut_path(
        self,
        raw_pts: Sequence[Point2D],
        obs_polys: Sequence[tuple[float, float, float, list[Point2D]]],
        soft_cost_fn: Callable[[float, float], float] | None = None,
    ) -> list[Point2D]:
        if len(raw_pts) <= 2:
            return list(raw_pts)
        out: list[Point2D] = [raw_pts[0]]
        i = 0
        n = len(raw_pts)
        while i < n - 1:
            chosen = i + 1
            for j in range(n - 1, i + 1, -1):
                if not self._segment_free(raw_pts[i], raw_pts[j], obs_polys):
                    continue
                if soft_cost_fn is not None and j > i + 1:
                    # 视线拉直不得抄近道闯入已学高风险 NPC 走廊
                    seg_d = dist(raw_pts[i][0], raw_pts[i][1], raw_pts[j][0], raw_pts[j][1])
                    steps = max(2, int(math.ceil(seg_d / 0.8)))
                    high_risk = False
                    for k in range(1, steps):
                        t = k / float(steps)
                        mx = raw_pts[i][0] + (raw_pts[j][0] - raw_pts[i][0]) * t
                        my = raw_pts[i][1] + (raw_pts[j][1] - raw_pts[i][1]) * t
                        if soft_cost_fn(mx, my) > 0.25:
                            high_risk = True
                            break
                    if high_risk:
                        continue
                chosen = j
                break
            out.append(raw_pts[chosen])
            i = chosen
        return out

    def plan(
        self,
        start: Point2D,
        goal: Point2D,
        *,
        extra_obstacles: Sequence[StaticBox2D] = (),
        resample_step: float = 0.60,
        max_nodes: int = 50000,
        max_goal_snap_m: float = 8.0,
        soft_cost_fn: Callable[[float, float], float] | None = None,
        soft_cost_weight: float = 7.0,
    ) -> PlanResult:
        """规划从 `start` 到 `goal` 的无碰撞园区路径（可选叠加动态 NPC 走廊软代价层）。"""
        hard_polys = self._collect_obstacle_polys(extra_obstacles, self.inflate_m)
        soft_polys = (
            self._collect_obstacle_polys(extra_obstacles, self.inflate_m + self.soft_buffer_m)
            if self.soft_buffer_m > 0.1
            else []
        )

        s_free, s_adj = self._snap_to_free(start, hard_polys)
        if s_free is None:
            return PlanResult(ok=False, reason="start_trapped_in_obstacle")
        g_free, g_adj = self._snap_to_free(goal, hard_polys, max_radius_m=max_goal_snap_m)
        if g_free is None:
            return PlanResult(ok=False, reason="goal_trapped_in_obstacle")

        # 1) 优先直线直达（严格全段碰撞复验；若启用 NPC 软代价层且直线穿行高风险 NPC 走廊，则交由 A* 绕行安全内区）
        direct_low_risk = True
        if soft_cost_fn is not None:
            seg_d = dist(s_free[0], s_free[1], g_free[0], g_free[1])
            steps = max(2, int(math.ceil(seg_d / 0.8)))
            for k in range(1, steps):
                t = k / float(steps)
                mx = s_free[0] + (g_free[0] - s_free[0]) * t
                my = s_free[1] + (g_free[1] - s_free[1]) * t
                if soft_cost_fn(mx, my) > 0.25:
                    direct_low_risk = False
                    break
        if direct_low_risk and self._segment_free(s_free, g_free, hard_polys):
            pts = resample_polyline([s_free, g_free], step=resample_step)
            return PlanResult(
                ok=True,
                points=pts,
                used_astar=False,
                start_adjusted=s_adj,
                goal_adjusted=g_adj,
                reason="direct_line",
            )

        # 2) 构建紧致边界 8 邻域 A* 栅格
        xs = [s_free[0], g_free[0]]
        ys = [s_free[1], g_free[1]]
        for ox, oy, orad, _ in hard_polys:
            xs.extend((ox - orad, ox + orad))
            ys.extend((oy - orad, oy + orad))
        min_x = min(xs) - self.world_pad_m
        max_x = max(xs) + self.world_pad_m
        min_y = min(ys) - self.world_pad_m
        max_y = max(ys) + self.world_pad_m
        res = self.resolution
        nx = max(4, int(math.ceil((max_x - min_x) / res)) + 1)
        ny = max(4, int(math.ceil((max_y - min_y) / res)) + 1)

        def _to_grid(p: Point2D) -> tuple[int, int]:
            return (
                max(0, min(nx - 1, int(round((p[0] - min_x) / res)))),
                max(0, min(ny - 1, int(round((p[1] - min_y) / res)))),
            )

        def _to_world(ix: int, iy: int) -> Point2D:
            return (min_x + ix * res, min_y + iy * res)

        sg = _to_grid(s_free)
        gg = _to_grid(g_free)

        # 懒缓存栅格占用与贴墙软惩罚（只评估实际触及的格子，极快）
        cell_state: dict[tuple[int, int], int] = {}  # 0=free, 1=soft_near_wall, 2=blocked

        def _query_cell(ix: int, iy: int) -> int:
            key = (ix, iy)
            val = cell_state.get(key)
            if val is not None:
                return val
            wx, wy = _to_world(ix, iy)
            if self._point_collides(wx, wy, hard_polys):
                val = 2
            elif soft_polys and self._point_collides(wx, wy, soft_polys):
                val = 1
            else:
                val = 0
            cell_state[key] = val
            return val

        cell_state[sg] = 0
        cell_state[gg] = 0

        # 8 邻域位移
        dirs = (
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, math.sqrt(2.0)), (1, -1, math.sqrt(2.0)),
            (-1, 1, math.sqrt(2.0)), (-1, -1, math.sqrt(2.0)),
        )

        # 反向局部连通性快检（<0.2ms）：若终点落在被多车/阻挡盒围死的孤立死角口袋内，最多探 96 格即可立判不可达，
        # 彻底根除无围栏开放场地正向 A* 从外部向无限平面洪泛 50000 节点冻结主控制循环 4.2 秒！
        if sg != gg:
            pocket_q: list[tuple[int, int]] = [gg]
            pocket_seen: set[tuple[int, int]] = {gg}
            q_head = 0
            reached_start = False
            while q_head < len(pocket_q) and len(pocket_seen) < 96:
                cx_p, cy_p = pocket_q[q_head]
                q_head += 1
                if (cx_p, cy_p) == sg:
                    reached_start = True
                    break
                for dx, dy, _ in dirs:
                    nx_p, ny_p = cx_p + dx, cy_p + dy
                    if not (0 <= nx_p < nx and 0 <= ny_p < ny) or (nx_p, ny_p) in pocket_seen:
                        continue
                    if _query_cell(nx_p, ny_p) == 2:
                        continue
                    if dx != 0 and dy != 0:
                        if _query_cell(cx_p + dx, cy_p) == 2 or _query_cell(cx_p, cy_p + dy) == 2:
                            continue
                    pocket_seen.add((nx_p, ny_p))
                    pocket_q.append((nx_p, ny_p))
            if (not reached_start) and q_head >= len(pocket_q) and len(pocket_seen) < 96:
                return PlanResult(
                    ok=False,
                    used_astar=True,
                    start_adjusted=s_adj,
                    goal_adjusted=g_adj,
                    reason=f"goal_enclosed_pocket(cells={len(pocket_seen)})",
                )

        def _h(a: tuple[int, int], b: tuple[int, int]) -> float:
            dx = abs(a[0] - b[0])
            dy = abs(a[1] - b[1])
            return (dx + dy) + (math.sqrt(2.0) - 2.0) * min(dx, dy)

        open_heap: list[tuple[float, float, tuple[int, int]]] = [(_h(sg, gg), 0.0, sg)]
        g_score: dict[tuple[int, int], float] = {sg: 0.0}
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        closed: set[tuple[int, int]] = set()
        expanded = 0

        found = False
        while open_heap and expanded < max_nodes:
            _, cur_g, cur = heapq.heappop(open_heap)
            if cur in closed:
                continue
            closed.add(cur)
            expanded += 1
            if cur == gg:
                found = True
                break

            parent = came_from.get(cur)
            prev_dir = (cur[0] - parent[0], cur[1] - parent[1]) if parent is not None else None

            for dx, dy, step_cost in dirs:
                nx_i, ny_i = cur[0] + dx, cur[1] + dy
                if not (0 <= nx_i < nx and 0 <= ny_i < ny):
                    continue
                nxt = (nx_i, ny_i)
                if nxt in closed:
                    continue
                st = _query_cell(nx_i, ny_i)
                if st == 2:
                    continue
                # 对角步不允许擦过双障碍角缝
                if dx != 0 and dy != 0:
                    if _query_cell(cur[0] + dx, cur[1]) == 2 or _query_cell(cur[0], cur[1] + dy) == 2:
                        continue
                turn_pen = 0.12 if (prev_dir is not None and (dx, dy) != prev_dir) else 0.0
                wall_pen = 0.45 if st == 1 else 0.0
                traffic_pen = 0.0
                if soft_cost_fn is not None:
                    wx_n, wy_n = _to_world(nx_i, ny_i)
                    traffic_pen = soft_cost_fn(wx_n, wy_n) * soft_cost_weight * step_cost
                tentative = cur_g + step_cost + turn_pen + wall_pen + traffic_pen
                if tentative < g_score.get(nxt, float("inf")):
                    g_score[nxt] = tentative
                    came_from[nxt] = cur
                    heapq.heappush(open_heap, (tentative + _h(nxt, gg), tentative, nxt))

        if not found:
            return PlanResult(
                ok=False,
                used_astar=True,
                start_adjusted=s_adj,
                goal_adjusted=g_adj,
                reason=f"astar_no_path(expanded={expanded})",
            )

        # 还原折线 + 碰撞复验视线拉直 + 重采样
        chain: list[Point2D] = [g_free]
        node = gg
        while node in came_from:
            node = came_from[node]
            if node != sg:
                chain.append(_to_world(node[0], node[1]))
        chain.append(s_free)
        chain.reverse()

        shortcut = self._shortcut_path(chain, hard_polys, soft_cost_fn=soft_cost_fn)
        dense = resample_polyline(shortcut, step=resample_step)
        return PlanResult(
            ok=True,
            points=dense,
            used_astar=True,
            start_adjusted=s_adj,
            goal_adjusted=g_adj,
            reason=f"astar_ok(expanded={expanded},pts={len(dense)})",
        )
