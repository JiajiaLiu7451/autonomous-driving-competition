"""高精地图与车道拓扑解析器（对接 MetaCar Python API V0.4.0，含车道有向图最短路路由与真实边线四角护栏）。

功能：
1. 读取静态路网 `static.roads`、`static.sub_scenes` 与三维 `static.route`（含坡度高程 z 前瞻）；
2. 构建车道级有向拓扑图（Road + Lane Graph），通过 Dijkstra 最短路精确引导多岔路/路口车道拼接直达 `end_point`；
3. 变道/超车/汇入/切出时，自动调用 `algorithms/lane_change.py` 按当前等级（L1线性 / L2余弦 / L3 Frenet五次多项式）生成换道路径；
4. 提供车身四角 OBB 对真实 `BorderInfo.path_points` 实线折线的防压线边界排斥（L2/L3 启用）。
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Any, Sequence

from ..algorithms.lane_change import build_lane_change_path
from .geometry import (
    Point2D,
    clamp,
    cumulative_arc_lengths,
    dist,
    obb_corners,
    point_to_polyline_dist,
    project_onto_path,
    resample_polyline,
    wrap_pi,
)

# MetaCar V0.4.0 LineType 枚举底层值
LINE_MIDDLE = 1       # 双黄中线（压线扣分）
LINE_SIDE = 2         # 道路边线（压线扣分）
LINE_SOLID = 3        # 单实线（压线扣分）
LINE_STOP = 4         # 停止线
LINE_ZEBRA = 5        # 斑马线
LINE_DASH = 6         # 虚线（允许跨越变道）
FORBIDDEN_LINES = {LINE_MIDDLE, LINE_SIDE, LINE_SOLID}


def _enum_int(val: Any, default: int = 0) -> int:
    if val is None:
        return default
    raw = getattr(val, "value", val)
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


@dataclass
class LaneRecord:
    lane_id: str
    road_id: str
    width: float
    centerline: list[Point2D]
    s_table: list[float]
    left_lane_id: str = ""
    right_lane_id: str = ""
    left_line_type: int = 0
    right_line_type: int = 0
    left_border_pts: list[Point2D] = field(default_factory=list)
    right_border_pts: list[Point2D] = field(default_factory=list)
    predecessor_road_ids: list[str] = field(default_factory=list)
    successor_road_ids: list[str] = field(default_factory=list)
    traffic_sign_type: int = 0
    bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


@dataclass
class StopLineSegment:
    road_id: str
    p1: Point2D
    p2: Point2D
    center: Point2D
    approach_yaw: float | None = None


@dataclass
class SubSceneRecord:
    """连续场景静态子任务预告（来自 SceneStaticData.sub_scenes）。"""

    name: str
    start_point: Point2D | None = None
    end_point: Point2D | None = None


class MapTopology:
    """静态道路、三维高程、子场景序列与车道有向图拓扑查询器。"""

    def __init__(self, static_data: Any) -> None:
        self.static = static_data
        self.lanes: dict[str, LaneRecord] = {}
        self.road_lanes: dict[str, list[LaneRecord]] = {}
        self.stop_lines: list[StopLineSegment] = []
        self.sub_scenes: list[SubSceneRecord] = []
        self.route_pts: list[Point2D] = []
        self._route_raw_2d: list[Point2D] = []
        self._route_raw_s: list[float] = []
        self._route_raw_z: list[float] = []
        self._has_3d_route: bool = False
        self._forward_adj: dict[str, list[tuple[str, float]]] = {}
        self._lane_cache: tuple[float, float, float | None, LaneRecord | None] | None = None
        self._parse_static(static_data)

    def _parse_static(self, static_data: Any) -> None:
        raw_route = getattr(static_data, "route", None) or []
        if len(raw_route) >= 2:
            pts_2d = [(float(p.x), float(p.y)) for p in raw_route]
            zs = [float(getattr(p, "z", 0.0) or 0.0) for p in raw_route]
            self.route_pts = resample_polyline(pts_2d, step=0.8)
            # 保存带高程 z 的原始折线用于坡道静态提前前瞻
            dedup_2d: list[Point2D] = [pts_2d[0]]
            dedup_z: list[float] = [zs[0]]
            for pt, zv in zip(pts_2d[1:], zs[1:]):
                if dist(dedup_2d[-1][0], dedup_2d[-1][1], pt[0], pt[1]) > 1e-3:
                    dedup_2d.append(pt)
                    dedup_z.append(zv)
            if len(dedup_2d) >= 2:
                self._route_raw_2d = dedup_2d
                self._route_raw_s = cumulative_arc_lengths(dedup_2d)
                self._route_raw_z = dedup_z
                self._has_3d_route = (max(dedup_z) - min(dedup_z)) > 0.35

        for sc in getattr(static_data, "sub_scenes", None) or []:
            nm = str(getattr(sc, "name", "") or "").strip()
            sp_raw = getattr(sc, "start_point", None)
            ep_raw = getattr(sc, "end_point", None)
            sp = (float(sp_raw.x), float(sp_raw.y)) if sp_raw is not None else None
            ep = (float(ep_raw.x), float(ep_raw.y)) if ep_raw is not None else None
            if nm or sp is not None or ep is not None:
                self.sub_scenes.append(SubSceneRecord(name=nm, start_point=sp, end_point=ep))

        for road in getattr(static_data, "roads", None) or []:
            road_id = str(getattr(road, "id", ""))
            pred_ids = [str(p) for p in (getattr(road, "predecessor_ids", None) or [])]
            succ_ids = [str(s) for s in (getattr(road, "successor_ids", None) or [])]
            sign_type = _enum_int(getattr(road, "traffic_sign_type", 0), default=0)

            sl = getattr(road, "stop_line", None) or []
            if len(sl) >= 2:
                p1 = (float(sl[0].x), float(sl[0].y))
                p2 = (float(sl[-1].x), float(sl[-1].y))
                cx = sum(float(p.x) for p in sl) / len(sl)
                cy = sum(float(p.y) for p in sl) / len(sl)
                self.stop_lines.append(StopLineSegment(road_id=road_id, p1=p1, p2=p2, center=(cx, cy)))
            elif len(sl) == 1:
                p1 = (float(sl[0].x), float(sl[0].y))
                self.stop_lines.append(StopLineSegment(road_id=road_id, p1=p1, p2=p1, center=p1))

            driving_type = _enum_int(getattr(road, "driving_type", 1), default=1)
            if driving_type not in (0, 1):
                continue

            bucket: list[LaneRecord] = []
            for lane in getattr(road, "lanes", None) or []:
                pts_raw = getattr(lane, "path_points", None) or []
                if len(pts_raw) < 2:
                    continue
                center = resample_polyline([(float(p.x), float(p.y)) for p in pts_raw], step=1.0)
                xs = [p[0] for p in center]
                ys = [p[1] for p in center]
                lb = getattr(lane, "left_border", None)
                rb = getattr(lane, "right_border", None)
                rec = LaneRecord(
                    lane_id=str(getattr(lane, "id", "")),
                    road_id=road_id,
                    width=float(getattr(lane, "width", 3.5) or 3.5),
                    centerline=center,
                    s_table=cumulative_arc_lengths(center),
                    left_lane_id=str(getattr(lane, "left_lane_id", "") or ""),
                    right_lane_id=str(getattr(lane, "right_lane_id", "") or ""),
                    left_line_type=_enum_int(getattr(lb, "type", 0)),
                    right_line_type=_enum_int(getattr(rb, "type", 0)),
                    left_border_pts=[(float(p.x), float(p.y)) for p in (getattr(lb, "path_points", None) or [])],
                    right_border_pts=[(float(p.x), float(p.y)) for p in (getattr(rb, "path_points", None) or [])],
                    predecessor_road_ids=pred_ids,
                    successor_road_ids=succ_ids,
                    traffic_sign_type=sign_type,
                    bbox=(min(xs), max(xs), min(ys), max(ys)),
                )
                self.lanes[rec.lane_id] = rec
                bucket.append(rec)
            if bucket:
                self.road_lanes[road_id] = bucket

        # 为每条停止线绑定 approach_yaw，并剔除位于“出口道起点”的伪停止线
        filtered_stop_lines: list[StopLineSegment] = []
        for seg in self.stop_lines:
            cand_lanes = self.road_lanes.get(seg.road_id) or []
            best_d = float("inf")
            best_yaw: float | None = None
            is_exit_start = False
            for ln in cand_lanes:
                if len(ln.centerline) < 2:
                    continue
                proj = project_onto_path(
                    ln.centerline, ln.s_table, seg.center[0], seg.center[1], 0, 0, len(ln.centerline)
                )
                d = math.hypot(seg.center[0] - proj.proj_x, seg.center[1] - proj.proj_y)
                if d < best_d:
                    best_d = d
                    best_yaw = proj.path_yaw
                    total_s = ln.s_table[-1]
                    is_exit_start = total_s >= 8.0 and proj.s < min(4.0, 0.35 * total_s)
            if is_exit_start:
                continue
            if best_yaw is None:
                for ln in self.lanes.values():
                    if len(ln.centerline) < 2:
                        continue
                    ex, ey = ln.centerline[-1]
                    d = math.hypot(seg.center[0] - ex, seg.center[1] - ey)
                    if d < best_d and d <= 10.0:
                        best_d = d
                        best_yaw = math.atan2(ey - ln.centerline[-2][1], ex - ln.centerline[-2][0])
            seg.approach_yaw = best_yaw
            filtered_stop_lines.append(seg)
        self.stop_lines = filtered_stop_lines
        self._build_lane_graph()

    def _build_lane_graph(self) -> None:
        """预构建车道级前向衔接有向图，供多岔路 Dijkstra 全局路由 O(E log V) 查询。"""
        self._forward_adj.clear()
        all_rids = list(self.road_lanes.keys())
        for lid, cur in self.lanes.items():
            if len(cur.centerline) < 2:
                continue
            end_x, end_y = cur.centerline[-1]
            prev_x, prev_y = cur.centerline[-2]
            cur_end_yaw = math.atan2(end_y - prev_y, end_x - prev_x)
            cand_roads = cur.successor_road_ids if cur.successor_road_ids else all_rids
            edges: list[tuple[str, float]] = []
            for rid in cand_roads:
                for cand in self.road_lanes.get(rid, []):
                    if cand.lane_id == lid or len(cand.centerline) < 2:
                        continue
                    g = dist(end_x, end_y, cand.centerline[0][0], cand.centerline[0][1])
                    if g >= 7.5:
                        continue
                    cand_yaw = math.atan2(
                        cand.centerline[1][1] - cand.centerline[0][1],
                        cand.centerline[1][0] - cand.centerline[0][0],
                    )
                    ang_diff = abs(wrap_pi(cand_yaw - cur_end_yaw))
                    if ang_diff > math.radians(78.0):
                        continue
                    # 衔接边代价 = 后继车道长度 + 衔接间隙与转角平滑惩罚
                    edge_cost = max(1.0, cand.s_table[-1]) + g * 2.0 + ang_diff * 3.0
                    edges.append((cand.lane_id, edge_cost))
            edges.sort(key=lambda it: it[1])
            self._forward_adj[lid] = edges

    def preview_route_pitch_deg(self, x: float, y: float, ahead_m: float = 3.0) -> float | None:
        """从三维静态路线 `route[i].z` 前瞻前方坡度角（度），无 3D 高程时返回 None。"""
        if not self._has_3d_route or len(self._route_raw_2d) < 2:
            return None
        proj = project_onto_path(
            self._route_raw_2d, self._route_raw_s, x, y, 0, window_back=0, window_fwd=len(self._route_raw_2d)
        )
        if dist(x, y, proj.proj_x, proj.proj_y) > 12.0:
            return None
        s0 = clamp(proj.s, 0.0, self._route_raw_s[-1])
        s1 = clamp(proj.s + max(1.5, ahead_m), 0.0, self._route_raw_s[-1])
        if s1 - s0 < 0.8:
            s0 = clamp(s1 - 2.0, 0.0, self._route_raw_s[-1])
        if s1 - s0 < 0.5:
            return None

        def _interp_z(sv: float) -> float:
            lo, hi = 0, len(self._route_raw_s) - 1
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if self._route_raw_s[mid] <= sv:
                    lo = mid
                else:
                    hi = mid
            ds = max(1e-6, self._route_raw_s[hi] - self._route_raw_s[lo])
            r = clamp((sv - self._route_raw_s[lo]) / ds, 0.0, 1.0)
            return self._route_raw_z[lo] + (self._route_raw_z[hi] - self._route_raw_z[lo]) * r

        dz = _interp_z(s1) - _interp_z(s0)
        return clamp(math.degrees(math.atan2(dz, s1 - s0)), -25.0, 25.0)

    def find_nearest_lane(self, x: float, y: float, yaw: float | None = None) -> LaneRecord | None:
        cache = self._lane_cache
        if cache is not None and abs(x - cache[0]) < 1e-4 and abs(y - cache[1]) < 1e-4 and yaw == cache[2]:
            return cache[3]

        def _search(pad: float | None) -> LaneRecord | None:
            best: LaneRecord | None = None
            best_score = float("inf")
            for lane in self.lanes.values():
                if pad is not None:
                    min_x, max_x, min_y, max_y = lane.bbox
                    if x < min_x - pad or x > max_x + pad or y < min_y - pad or y > max_y + pad:
                        continue
                proj = project_onto_path(lane.centerline, lane.s_table, x, y, 0, window_back=0, window_fwd=len(lane.centerline))
                d = abs(proj.lat_err) + math.hypot(x - proj.proj_x, y - proj.proj_y) * 0.5
                if yaw is not None:
                    ang_diff = abs(wrap_pi(yaw - proj.path_yaw))
                    if ang_diff > math.radians(105.0):
                        continue
                    d += ang_diff * 1.2
                if d < best_score:
                    best_score = d
                    best = lane
            return best

        res = _search(25.0)
        if res is None:
            res = _search(None)
        self._lane_cache = (x, y, yaw, res)
        return res

    def stitch_lane_chain(
        self,
        start_lane: LaneRecord,
        max_hops: int = 6,
        goal_pt: Point2D | None = None,
    ) -> list[Point2D]:
        """拼接车道中心线链：若给定 `goal_pt`，优先用车道有向图 Dijkstra 搜索通向目标分支的最优路径。"""
        if goal_pt is not None and len(self.lanes) > 1:
            routed = self._dijkstra_lane_chain(start_lane, goal_pt, max_hops=max_hops + 4)
            if len(routed) >= 2:
                return routed

        pts = list(start_lane.centerline)
        cur = start_lane
        visited = {cur.lane_id}
        for _ in range(max_hops):
            edges = self._forward_adj.get(cur.lane_id) or []
            best_next: LaneRecord | None = None
            for nxt_id, _cost in edges:
                if nxt_id not in visited and nxt_id in self.lanes:
                    best_next = self.lanes[nxt_id]
                    break
            if best_next is None:
                break
            visited.add(best_next.lane_id)
            pts.extend(best_next.centerline)
            cur = best_next
        return resample_polyline(pts, step=0.8)

    def _dijkstra_lane_chain(
        self,
        start_lane: LaneRecord,
        goal_pt: Point2D,
        max_hops: int = 10,
    ) -> list[Point2D]:
        """在车道前向有向图上搜索使终点误差最小的前向连通车道序列（解决多分支路口贪心选错岔道）。"""
        gx, gy = goal_pt
        pq: list[tuple[float, int, str]] = [(0.0, 0, start_lane.lane_id)]
        best_cost: dict[str, float] = {start_lane.lane_id: 0.0}
        parent: dict[str, str | None] = {start_lane.lane_id: None}

        best_goal_lid: str | None = None
        best_goal_err = float("inf")

        while pq:
            cost, hops, lid = heapq.heappop(pq)
            if cost > best_cost.get(lid, float("inf")) + 1e-6:
                continue
            ln = self.lanes[lid]
            proj = project_onto_path(ln.centerline, ln.s_table, gx, gy, 0, 0, len(ln.centerline))
            d_goal = dist(gx, gy, proj.proj_x, proj.proj_y)
            if d_goal < best_goal_err:
                best_goal_err = d_goal
                best_goal_lid = lid
                if d_goal <= 1.8:
                    break
            if hops >= max_hops:
                continue
            for nxt_id, e_cost in self._forward_adj.get(lid, []):
                nc = cost + e_cost
                if nc + 1e-6 < best_cost.get(nxt_id, float("inf")):
                    best_cost[nxt_id] = nc
                    parent[nxt_id] = lid
                    heapq.heappush(pq, (nc, hops + 1, nxt_id))

        if best_goal_lid is None or best_goal_err > 5.0:
            return []

        chain_ids: list[str] = []
        cur_id: str | None = best_goal_lid
        while cur_id is not None:
            chain_ids.append(cur_id)
            cur_id = parent.get(cur_id)
        chain_ids.reverse()

        pts: list[Point2D] = []
        for lid in chain_ids:
            pts.extend(self.lanes[lid].centerline)
        # 若最后一条车道还有后续直通段，再顺延 1 跳防终点前预瞄截断
        tail_edges = self._forward_adj.get(chain_ids[-1], [])
        for nxt_id, _ in tail_edges:
            if nxt_id not in chain_ids:
                pts.extend(self.lanes[nxt_id].centerline)
                break
        return resample_polyline(pts, step=0.8)

    def is_left_line_forbidden(self, x: float, y: float, yaw: float) -> bool:
        """检查自车当前所在车道的左边界是否为严禁跨越的实线/双黄线/道路边线。"""
        cur = self.find_nearest_lane(x, y, yaw)
        return cur is not None and cur.left_line_type in FORBIDDEN_LINES

    def is_right_line_forbidden(self, x: float, y: float, yaw: float) -> bool:
        """检查自车当前所在车道的右边界是否为严禁跨越的实线/道路边线。"""
        cur = self.find_nearest_lane(x, y, yaw)
        return cur is not None and cur.right_line_type in FORBIDDEN_LINES

    def get_left_high_speed_lane(self, x: float, y: float, yaw: float) -> LaneRecord | None:
        """查找左侧相邻同向高速车道（14/15 超车用，严守禁止越实线与禁止右侧超车规则）。"""
        cur = self.find_nearest_lane(x, y, yaw)
        if cur is None or cur.left_line_type in FORBIDDEN_LINES:
            return None
        if cur.left_lane_id and cur.left_lane_id in self.lanes:
            cand = self.lanes[cur.left_lane_id]
            proj = project_onto_path(cand.centerline, cand.s_table, x, y, 0, 0, len(cand.centerline))
            if abs(wrap_pi(yaw - proj.path_yaw)) < math.radians(75.0):
                return cand
        best: LaneRecord | None = None
        best_lat = float("inf")
        for lane in self.lanes.values():
            if lane.lane_id == cur.lane_id:
                continue
            min_x, max_x, min_y, max_y = lane.bbox
            if x < min_x - 15.0 or x > max_x + 15.0 or y < min_y - 15.0 or y > max_y + 15.0:
                continue
            proj = project_onto_path(lane.centerline, lane.s_table, x, y, 0, 0, len(lane.centerline))
            lat_to_lane = -proj.lat_err
            ang = abs(wrap_pi(yaw - proj.path_yaw))
            if 2.0 <= lat_to_lane <= 5.5 and ang < math.radians(45.0) and lat_to_lane < best_lat:
                best_lat = lat_to_lane
                best = lane
        return best

    def path_passes_point(self, pts: Sequence[Point2D], pt: Point2D | None, tol: float = 1.8) -> bool:
        """判定参考线是否经过指定点（兼容单题与长路线连续场景）。"""
        if pt is None or len(pts) < 2:
            return False
        s_tab = cumulative_arc_lengths(pts)
        proj = project_onto_path(pts, s_tab, pt[0], pt[1], 0, 0, len(pts))
        return dist(proj.proj_x, proj.proj_y, pt[0], pt[1]) <= tol and abs(proj.lat_err) <= tol

    def build_primary_path(
        self,
        msg: Any,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        end_point: Point2D | None,
        require_endpoint_lane: bool = False,
        transition_len: float = 24.0,
        lane_change_level: str = "L1",
        ego_speed: float = 0.0,
    ) -> list[Point2D]:
        """构建通往终点的参考线；若终点在隔壁车道则按所选等级（L1/L2/L3）拼接换道轨迹。"""
        base = list(self.route_pts)
        if len(base) < 2:
            traj = getattr(msg, "trajectory", None) or []
            if len(traj) >= 2:
                base = resample_polyline([(float(p.x), float(p.y)) for p in traj], step=0.8)
        if len(base) < 2:
            cur_lane = self.find_nearest_lane(ego_x, ego_y, ego_yaw)
            if cur_lane is not None:
                base = self.stitch_lane_chain(cur_lane, goal_pt=end_point)

        if end_point is not None and require_endpoint_lane:
            if len(base) < 2:
                need_replan = True
                ep_proj = None
                s_tab: list[float] = []
            else:
                s_tab = cumulative_arc_lengths(base)
                ep_proj = project_onto_path(base, s_tab, end_point[0], end_point[1], 0, 0, len(base))
                d_ep_to_base = dist(ep_proj.proj_x, ep_proj.proj_y, end_point[0], end_point[1])
                need_replan = (d_ep_to_base > 1.5) or (abs(ep_proj.lat_err) > 1.4)
            if not need_replan and ep_proj is not None and len(base) >= 2:
                ego_proj = project_onto_path(base, s_tab, ego_x, ego_y, 0, 0, len(base))
                if abs(ego_proj.lat_err) > 0.75:
                    rem_s = ep_proj.s - ego_proj.s
                    eff_len = clamp(transition_len, 8.0, max(8.0, rem_s - 2.5)) if rem_s > 6.0 else min(transition_len, 10.0)
                    return build_lane_change_path(
                        ego_x,
                        ego_y,
                        base,
                        level=lane_change_level,
                        transition_len=eff_len,
                        ego_yaw=ego_yaw,
                        ego_speed=ego_speed,
                    )
            if need_replan:
                # 先尝试从当前车道通过 Dijkstra 有向图直接路由至终点分支（如丁字路口/匝道分流）
                cur_lane = self.find_nearest_lane(ego_x, ego_y, ego_yaw)
                if cur_lane is not None:
                    graph_pts = self._dijkstra_lane_chain(cur_lane, end_point, max_hops=10)
                    if len(graph_pts) >= 2 and self.path_passes_point(graph_pts, end_point, tol=1.8):
                        return graph_pts

                rem_ep = dist(ego_x, ego_y, end_point[0], end_point[1])
                eff_len = clamp(transition_len, 8.0, max(8.0, rem_ep - 3.0)) if rem_ep > 8.0 else min(transition_len, 10.0)
                target_lane = self.find_nearest_lane(end_point[0], end_point[1], ego_yaw)
                if target_lane is None:
                    target_lane = self.find_nearest_lane(end_point[0], end_point[1], None)
                if target_lane is not None:
                    chained = self.stitch_lane_chain(target_lane, goal_pt=end_point)
                    return build_lane_change_path(
                        ego_x,
                        ego_y,
                        chained,
                        level=lane_change_level,
                        transition_len=eff_len,
                        ego_yaw=ego_yaw,
                        ego_speed=ego_speed,
                    )
                if len(base) >= 2:
                    s_tab = cumulative_arc_lengths(base)
                    ep_proj = project_onto_path(base, s_tab, end_point[0], end_point[1], 0, 0, len(base))
                    shift = ep_proj.lat_err
                    shifted: list[Point2D] = []
                    for i in range(len(base)):
                        j = min(i + 1, len(base) - 1)
                        k = max(0, j - 1)
                        yaw_i = math.atan2(base[j][1] - base[k][1], base[j][0] - base[k][0])
                        shifted.append((base[i][0] - math.sin(yaw_i) * shift, base[i][1] + math.cos(yaw_i) * shift))
                    return build_lane_change_path(
                        ego_x,
                        ego_y,
                        shifted,
                        level=lane_change_level,
                        transition_len=eff_len,
                        ego_yaw=ego_yaw,
                        ego_speed=ego_speed,
                    )
        return base

    def max_safe_corridor_offset(self, ego_x: float, ego_y: float, ego_yaw: float, ego_width: float = 1.92) -> float:
        """查询当前道路在不触碰实线前提下允许的最大参考线借位偏移量（供 L3 急弯最小曲率平滑使用）。"""
        lane = self.find_nearest_lane(ego_x, ego_y, ego_yaw)
        w = lane.width if lane is not None else 3.6
        return clamp(0.5 * w - 0.5 * ego_width - 0.30, 0.25, 0.72)

    def check_solid_border_repulsion(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        ego_width: float,
        margin: float,
        ego_length: float = 4.60,
    ) -> float:
        """检查车身【四个角点】离左右实线/边线（优先真实 BorderInfo.path_points 折线）的距离，过近时给出柔和拉回角。"""
        lane = self.find_nearest_lane(ego_x, ego_y, ego_yaw)
        if lane is None:
            return 0.0

        corners = obb_corners(ego_x, ego_y, ego_yaw, ego_length, ego_width)
        # corners 顺序: [左前(0), 右前(1), 右后(2), 左后(3)]
        left_corners = (corners[0], corners[3])
        right_corners = (corners[1], corners[2])
        half_lane = 0.5 * lane.width

        min_left_clear = float("inf")
        if lane.left_line_type in FORBIDDEN_LINES:
            if len(lane.left_border_pts) >= 2:
                for cx, cy in left_corners:
                    p = project_onto_path(lane.centerline, lane.s_table, cx, cy, 0, 0, len(lane.centerline))
                    if p.lat_err >= half_lane:
                        clear = -(p.lat_err - half_lane) - margin
                    else:
                        clear = point_to_polyline_dist(cx, cy, lane.left_border_pts) - margin
                    min_left_clear = min(min_left_clear, clear)
            else:
                for cx, cy in left_corners:
                    p = project_onto_path(lane.centerline, lane.s_table, cx, cy, 0, 0, len(lane.centerline))
                    min_left_clear = min(min_left_clear, half_lane - p.lat_err - margin)

        min_right_clear = float("inf")
        if lane.right_line_type in FORBIDDEN_LINES:
            if len(lane.right_border_pts) >= 2:
                for cx, cy in right_corners:
                    p = project_onto_path(lane.centerline, lane.s_table, cx, cy, 0, 0, len(lane.centerline))
                    if -p.lat_err >= half_lane:
                        clear = -(-p.lat_err - half_lane) - margin
                    else:
                        clear = point_to_polyline_dist(cx, cy, lane.right_border_pts) - margin
                    min_right_clear = min(min_right_clear, clear)
            else:
                for cx, cy in right_corners:
                    p = project_onto_path(lane.centerline, lane.s_table, cx, cy, 0, 0, len(lane.centerline))
                    min_right_clear = min(min_right_clear, half_lane - (-p.lat_err) - margin)

        nudge = 0.0
        if min_left_clear < 0.0:
            nudge -= min(0.18, -min_left_clear * 0.30)
        if min_right_clear < 0.0:
            nudge += min(0.18, -min_right_clear * 0.30)
        return nudge
