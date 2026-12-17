"""角色隔离道路拓扑图（信号车永久断连中央 6 m 互斥区，封路后毫秒级整图重算路由）。"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence, Set

from ..config import LogisticsConfig
from ..perception.geometry import (
    clamp,
    cumulative_arc_lengths,
    dist,
    point_at_arc_length,
    point_to_polyline_dist,
    project_onto_path,
    quintic_blend,
    resample_polyline,
    wrap_pi,
)
from ..protocol.models import NormalizedJunctionArm, NormalizedStaticData, Point2D

LINE_MIDDLE = 1
LINE_SIDE = 2
LINE_SOLID = 3
LINE_DASH = 6
FORBIDDEN_LINES = frozenset({LINE_MIDDLE, LINE_SIDE, LINE_SOLID})


@dataclass
class GraphLaneNode:
    lane_id: str
    road_id: str
    width: float
    centerline: list[Point2D]
    s_table: list[float]
    length_m: float
    start_yaw: float
    end_yaw: float
    left_lane_id: str = ""
    right_lane_id: str = ""
    left_line_type: int = LINE_SIDE
    right_line_type: int = LINE_SIDE
    left_border: list[Point2D] = field(default_factory=list)
    right_border: list[Point2D] = field(default_factory=list)
    is_roundabout: bool = False
    speed_limit_mps: float | None = None
    touches_central_mutex: bool = False
    bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    min_curve_radius_m: float = 999.0
    is_signalized_approach: bool = False


@dataclass
class GraphEdge:
    target_lane_id: str
    base_cost_s: float
    is_lane_change: bool = False
    crosses_central_mutex: bool = False
    connector_pts: list[Point2D] = field(default_factory=list)
    truck_extra_cost_s: float = 0.0


@dataclass
class RoutePlan:
    ok: bool
    points: list[Point2D] = field(default_factory=list)
    s_table: list[float] = field(default_factory=list)
    lane_ids: list[str] = field(default_factory=list)
    road_ids: list[str] = field(default_factory=list)
    total_length_m: float = 0.0
    estimated_time_s: float = float("inf")
    passes_central_mutex: bool = False
    reason: str = ""


class RoleIsolatedRoadGraph:
    """支持按角色物理隔离互斥区与运行时动态封路断边的车道有向图。"""

    def __init__(self, static_data: NormalizedStaticData, cfg: LogisticsConfig) -> None:
        self.static = static_data
        self.cfg = cfg
        self.lanes: dict[str, GraphLaneNode] = {}
        self.road_to_lanes: dict[str, list[str]] = {}
        self.adj: dict[str, list[GraphEdge]] = {}
        self.junction_arms_by_inbound: dict[str, NormalizedJunctionArm] = {}
        self.mutex_center: Point2D | None = static_data.mutex_center
        self.mutex_radius_m: float = max(cfg.mutex_zone_radius_m, static_data.mutex_radius_m)
        self._chain_cache: dict[
            tuple[str, str, bool, bool, bool, bool, frozenset[str], frozenset[str], tuple[tuple[str, int], ...]],
            tuple[bool, float, list[str], list[GraphEdge | None]],
        ] = {}
        self._dist_row_cache: dict[
            tuple[str, bool, bool, frozenset[str], frozenset[str], tuple[tuple[str, int], ...]],
            dict[str, float],
        ] = {}
        self._coverage_tour_cache: dict[
            tuple[bool, frozenset[str], frozenset[str]],
            list[Point2D],
        ] = {}
        self.giant_scc_truck: set[str] = set()
        self.giant_scc_signal: set[str] = set()
        self.sink_trap_lanes_truck: set[str] = set()
        self.sink_trap_lanes_signal: set[str] = set()

        self._build_nodes()
        self._build_edges()
        self._compute_scc_and_traps()

    @staticmethod
    def _estimate_min_curve_radius(pts: Sequence[Point2D], s_tab: Sequence[float], syaw: float, eyaw: float) -> float:
        """精确估算车道中心线最小曲率半径（用于拦截 R_min=9.44m 运输车误入 R=5.2m 窄实线弯辅道）。"""
        length_m = s_tab[-1] if s_tab else 0.0
        if length_m < 1.5 or len(pts) < 3:
            return 999.0
        min_r = 999.0
        total_dyaw = abs(wrap_pi(eyaw - syaw))
        if total_dyaw >= 0.30:
            min_r = min(min_r, length_m / total_dyaw)
        win = 4
        if len(pts) >= win + 2:
            for i in range(len(pts) - win - 1):
                y0 = math.atan2(pts[i + 1][1] - pts[i][1], pts[i + 1][0] - pts[i][0])
                y1 = math.atan2(pts[i + win + 1][1] - pts[i + win][1], pts[i + win + 1][0] - pts[i + win][0])
                dy = abs(wrap_pi(y1 - y0))
                ds = max(0.5, s_tab[i + win] - s_tab[i])
                if dy >= 0.24:
                    min_r = min(min_r, ds / dy)
        return max(1.5, min_r)

    def _build_nodes(self) -> None:
        for arm in self.static.junction_arms:
            if arm.inbound_lane_id:
                self.junction_arms_by_inbound[arm.inbound_lane_id] = arm
        signalized_rids = {app.road_id for app in self.static.traffic_signal_approaches if app.road_id}

        for road in self.static.roads:
            bucket: list[str] = []
            is_sig_app = (road.road_id in signalized_rids) or (len(road.stop_line) > 0)
            for ln in road.lanes:
                if len(ln.centerline) < 2:
                    continue
                pts = resample_polyline(ln.centerline, step=1.25)
                if len(pts) < 2:
                    continue
                s_tab = cumulative_arc_lengths(pts)
                syaw = math.atan2(pts[1][1] - pts[0][1], pts[1][0] - pts[0][0])
                eyaw = math.atan2(pts[-1][1] - pts[-2][1], pts[-1][0] - pts[-2][0])
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]

                # 若未提供显式左右边线折线，按车道半宽自动合成用于实线排斥与窄口边界约束
                lb = list(ln.left_border)
                rb = list(ln.right_border)
                hw = 0.5 * ln.width
                if len(lb) < 2 or len(rb) < 2:
                    synth_l: list[Point2D] = []
                    synth_r: list[Point2D] = []
                    for idx, (px, py) in enumerate(pts):
                        j = min(idx + 1, len(pts) - 1)
                        k = max(0, j - 1)
                        ty = math.atan2(pts[j][1] - pts[k][1], pts[j][0] - pts[k][0])
                        nx, ny = -math.sin(ty), math.cos(ty)
                        synth_l.append((px + nx * hw, py + ny * hw))
                        synth_r.append((px - nx * hw, py - ny * hw))
                    if len(lb) < 2:
                        lb = synth_l
                    if len(rb) < 2:
                        rb = synth_r

                touches_mutex = False
                if self.mutex_center is not None:
                    d_mc = point_to_polyline_dist(self.mutex_center[0], self.mutex_center[1], pts)
                    # 仅对真正穿入中央 6m 互斥控制区内部的车道置 touches_mutex=True（x>=7m 的出口道不属于禁区，确保卡车 release 后在出口道正常导航）
                    if d_mc <= self.mutex_radius_m - 0.15:
                        touches_mutex = True

                min_r = self._estimate_min_curve_radius(pts, s_tab, syaw, eyaw)
                node = GraphLaneNode(
                    lane_id=ln.lane_id,
                    road_id=road.road_id,
                    width=ln.width,
                    centerline=pts,
                    s_table=s_tab,
                    length_m=max(0.5, s_tab[-1]),
                    start_yaw=syaw,
                    end_yaw=eyaw,
                    left_lane_id=ln.left_lane_id,
                    right_lane_id=ln.right_lane_id,
                    left_line_type=ln.left_line_type,
                    right_line_type=ln.right_line_type,
                    left_border=lb,
                    right_border=rb,
                    is_roundabout=road.is_roundabout,
                    speed_limit_mps=road.speed_limit_mps,
                    touches_central_mutex=touches_mutex,
                    bbox=(min(xs), max(xs), min(ys), max(ys)),
                    min_curve_radius_m=min_r,
                    is_signalized_approach=is_sig_app,
                )
                self.lanes[ln.lane_id] = node
                bucket.append(ln.lane_id)
            if bucket:
                self.road_to_lanes[road.road_id] = bucket

    @staticmethod
    def _build_hermite_connector(p0: Point2D, yaw0: float, p1: Point2D, yaw1: float, steps: int = 16) -> list[Point2D]:
        chord = dist(p0[0], p0[1], p1[0], p1[1])
        if chord < 0.4:
            return [p0, p1]
        dpsi = min(math.radians(115.0), abs(wrap_pi(yaw1 - yaw0)))
        # 圆弧精确三次 Hermite 切向量模长 + 大转角出口延迟外摆 (buttonhook)：防止 4.05m 长轴距卡车后内轮切路口边实线尖角
        scale = chord / max(0.55, math.cos(0.25 * dpsi) ** 2)
        s0 = scale * (1.22 if dpsi >= math.radians(45.0) else 1.0)
        s1 = scale * (1.06 if dpsi >= math.radians(45.0) else 1.0)
        t0x, t0y = math.cos(yaw0) * s0, math.sin(yaw0) * s0
        t1x, t1y = math.cos(yaw1) * s1, math.sin(yaw1) * s1
        pts: list[Point2D] = []
        for k in range(steps + 1):
            u = k / steps
            u2 = u * u
            u3 = u2 * u
            h00 = 2.0 * u3 - 3.0 * u2 + 1.0
            h10 = u3 - 2.0 * u2 + u
            h01 = -2.0 * u3 + 3.0 * u2
            h11 = u3 - u2
            x = h00 * p0[0] + h10 * t0x + h01 * p1[0] + h11 * t1x
            y = h00 * p0[1] + h10 * t0y + h01 * p1[1] + h11 * t1y
            pts.append((x, y))
        return pts

    def _discover_parallel_sibling_lane(self, cur: GraphLaneNode, want_left: bool) -> str:
        """当静态地图未填充 leftLane/rightLane ID 但边线为虚线时，按几何平行度自动发现相邻同向车道。"""
        if len(cur.centerline) < 2:
            return ""
        mid_idx = len(cur.centerline) // 2
        mx, my = cur.centerline[mid_idx]
        j = min(mid_idx + 1, len(cur.centerline) - 1)
        k = max(0, j - 1)
        cur_yaw = math.atan2(cur.centerline[j][1] - cur.centerline[k][1], cur.centerline[j][0] - cur.centerline[k][0])
        best_id = ""
        best_lat = float("inf")

        # 优先在同 road_id 下查找，其次在包围盒重叠的平行同向车道中查找
        cand_pool = list(self.road_to_lanes.get(cur.road_id, []))
        for lid, ln in self.lanes.items():
            if lid == cur.lane_id or lid in cand_pool:
                continue
            if (
                ln.bbox[1] < cur.bbox[0] - 6.0
                or ln.bbox[0] > cur.bbox[1] + 6.0
                or ln.bbox[3] < cur.bbox[2] - 6.0
                or ln.bbox[2] > cur.bbox[3] + 6.0
            ):
                continue
            cand_pool.append(lid)

        for lid in cand_pool:
            if lid == cur.lane_id:
                continue
            cand = self.lanes[lid]
            if cand.length_m < 3.5:
                continue
            proj = project_onto_path(cand.centerline, cand.s_table, mx, my)
            d_euc = dist(mx, my, proj.proj_x, proj.proj_y)
            if abs(d_euc - abs(proj.lat_err)) > 0.6:
                continue
            if abs(wrap_pi(cur_yaw - proj.path_yaw)) > math.radians(22.0):
                continue
            # proj.lat_err > 0 表示 cur 中点在 cand 左侧 => cand 在 cur 右侧；反之 cand 在 cur 左侧
            signed_to_cand = -proj.lat_err
            if want_left and (2.0 <= signed_to_cand <= 5.4) and signed_to_cand < best_lat:
                best_lat = signed_to_cand
                best_id = lid
            elif (not want_left) and (-5.4 <= signed_to_cand <= -2.0) and abs(signed_to_cand) < best_lat:
                best_lat = abs(signed_to_cand)
                best_id = lid
        return best_id

    def _build_edges(self) -> None:
        self.adj = {lid: [] for lid in self.lanes}
        road_succ_map: dict[str, list[str]] = {r.road_id: list(r.successor_ids) for r in self.static.roads}
        # 双向对齐 predecessor/successor：防止路口内部转向连接道仅单向登记 predecessor 导致上游断路
        for r in self.static.roads:
            for pid in r.predecessor_ids:
                if pid in road_succ_map and r.road_id not in road_succ_map[pid]:
                    road_succ_map[pid].append(r.road_id)
        all_road_ids = list(self.road_to_lanes.keys())

        # 1) 道路间前向拓扑连接
        for lid, cur in self.lanes.items():
            end_pt = cur.centerline[-1]
            nom_v = self.cfg.roundabout_speed_mps if cur.is_roundabout else 8.0
            explicit_rids = road_succ_map.get(cur.road_id) or []
            explicit_set = set(explicit_rids)
            cand_rids = list(explicit_rids) if explicit_rids else list(all_road_ids)
            # 若上游仅填写了部分 successor_ids，仅允许补充“严格顺向共线”的微缝断路，严禁把路口四角 2.47m 的横向反向入端拼成 17 点穿墙幽灵弯！
            if explicit_rids:
                ce_x, ce_y = math.cos(cur.end_yaw), math.sin(cur.end_yaw)
                for rid in all_road_ids:
                    if rid == cur.road_id or rid in explicit_set:
                        continue
                    for n_lid in self.road_to_lanes.get(rid, []):
                        n_ln = self.lanes[n_lid]
                        dx_s = n_ln.centerline[0][0] - end_pt[0]
                        dy_s = n_ln.centerline[0][1] - end_pt[1]
                        gap_s = math.hypot(dx_s, dy_s)
                        if gap_s > 2.6:
                            continue
                        lon_s = dx_s * ce_x + dy_s * ce_y
                        lat_s = abs(-dx_s * ce_y + dy_s * ce_x)
                        ang_s = abs(wrap_pi(n_ln.start_yaw - cur.end_yaw))
                        if lon_s >= -0.25 and lat_s <= 1.15 and ang_s <= math.radians(24.0):
                            cand_rids.append(rid)
                            break
            seen_targets: set[str] = set()
            sibling_lids = [sl for sl in self.road_to_lanes.get(cur.road_id, []) if sl != lid]
            deferred_cross_edges: list[GraphEdge] = []

            for rid in cand_rids:
                r_lanes = [nl for nl in self.road_to_lanes.get(rid, []) if nl != lid and nl not in seen_targets]
                if not r_lanes:
                    continue
                is_exp_rid = rid in explicit_set
                min_gap_on_rid = min(
                    dist(end_pt[0], end_pt[1], self.lanes[nl].centerline[0][0], self.lanes[nl].centerline[0][1])
                    for nl in r_lanes
                )
                # 若同后继 road（含三车道环岛入口！）存在近距直接衔接车道 (min_gap <= 3.6m)，严格按最近车道对齐接入，严禁从入口跨越两根环道直跳最内圈！
                has_seamless = min_gap_on_rid <= 3.6
                for nxt_lid in r_lanes:
                    nxt = self.lanes[nxt_lid]
                    start_pt = nxt.centerline[0]
                    gap = dist(end_pt[0], end_pt[1], start_pt[0], start_pt[1])
                    if has_seamless and gap > max(2.6, min_gap_on_rid + 1.55):
                        continue
                    max_gap = 56.0 if is_exp_rid else (11.0 if not explicit_rids else 2.6)
                    if gap > max_gap:
                        continue
                    # 几何防反向钩连：非显式后继边（如无 successor_ids 的简化地图）目标起点不得位于当前末端后方
                    if not is_exp_rid:
                        dx_g = start_pt[0] - end_pt[0]
                        dy_g = start_pt[1] - end_pt[1]
                        lon_g = dx_g * math.cos(cur.end_yaw) + dy_g * math.sin(cur.end_yaw)
                        if lon_g < -0.35:
                            continue
                    ang = abs(wrap_pi(nxt.start_yaw - cur.end_yaw))
                    # 阿克曼车辆最小转弯直径约束：剔除平行对向车道原地 180° 折返边，统一走 90° 路口平滑转向
                    if ang > math.radians(118.0):
                        continue

                    # 检查目标出口/转向连接道是否已被同路段隔壁车道（如三车道环岛最外圈 108 -> 出口 95）近距独占：若是，禁止从内圈跨越外道 90° 强切出岛！
                    claimed_by_sibling = False
                    if gap > 2.4 and sibling_lids:
                        for sib_id in sibling_lids:
                            sib = self.lanes[sib_id]
                            sib_gap = dist(sib.centerline[-1][0], sib.centerline[-1][1], start_pt[0], start_pt[1])
                            if sib_gap <= 3.6 and gap > sib_gap + 1.55:
                                claimed_by_sibling = True
                                break

                    conn = self._build_hermite_connector(end_pt, cur.end_yaw, start_pt, nxt.start_yaw)
                    crosses_mutex = cur.touches_central_mutex or nxt.touches_central_mutex
                    if self.mutex_center is not None and not crosses_mutex:
                        if point_to_polyline_dist(self.mutex_center[0], self.mutex_center[1], conn) <= self.mutex_radius_m - 0.10:
                            crosses_mutex = True

                    turn_penalty_s = ang * 1.4
                    sig_wait_pen_s = 2.4 if (nxt.is_signalized_approach and not cur.is_signalized_approach) else 0.0
                    tight_sig_pen_s = 2.2 if nxt.min_curve_radius_m < 7.8 else 0.0
                    # 实测运输车物理最小转弯半径 R_min≈9.44m：在 R<7.5m 且仅 3.5m 宽的外围紧弯（如 Road 308/317）物理必压外侧边线，对卡车施加高额不可达绕行惩罚！
                    truck_curve_pen_s = 0.0
                    if not nxt.is_roundabout:
                        if nxt.min_curve_radius_m < 7.5 and nxt.width <= 4.1:
                            truck_curve_pen_s = 165.0
                        elif nxt.min_curve_radius_m < 9.3 and nxt.width <= 3.8:
                            truck_curve_pen_s = (9.3 - nxt.min_curve_radius_m) * 11.0
                    travel_s = (gap + nxt.length_m) / max(2.0, nom_v) + turn_penalty_s + sig_wait_pen_s + tight_sig_pen_s
                    edge_obj = GraphEdge(
                        target_lane_id=nxt_lid,
                        base_cost_s=travel_s + (6.0 if claimed_by_sibling else 0.0),
                        is_lane_change=False,
                        crosses_central_mutex=crosses_mutex,
                        connector_pts=conn,
                        truck_extra_cost_s=truck_curve_pen_s,
                    )
                    if claimed_by_sibling:
                        deferred_cross_edges.append(edge_obj)
                    else:
                        self.adj[lid].append(edge_obj)
                        seen_targets.add(nxt_lid)

            # 兜底：仅当某进口车道自身没有任何前向出边且无法虚线换道时，才保留最低代价的兜底跨接边防人工断头
            has_dashed_sibling = (cur.left_line_type not in FORBIDDEN_LINES) or (cur.right_line_type not in FORBIDDEN_LINES)
            if not self.adj[lid] and not has_dashed_sibling and deferred_cross_edges:
                deferred_cross_edges.sort(key=lambda e: e.base_cost_s)
                self.adj[lid].append(deferred_cross_edges[0])

            # 2) 同道路相邻车道虚线换道边（严禁跨实线/黄线/边线换道；对 <14m 路口短进口道施加高换道惩罚，强制在上游 >=25m 长直道提前变道，同时自动规避双变单断头外道）
            lc_cost_s = 2.2 if cur.length_m >= 14.5 else (13.5 if cur.length_m >= 9.5 else 26.0)
            if cur.left_line_type not in FORBIDDEN_LINES:
                if not cur.left_lane_id or cur.left_lane_id not in self.lanes:
                    cur.left_lane_id = self._discover_parallel_sibling_lane(cur, want_left=True)
                if cur.left_lane_id and cur.left_lane_id in self.lanes:
                    self.adj[lid].append(
                        GraphEdge(
                            target_lane_id=cur.left_lane_id,
                            base_cost_s=lc_cost_s,
                            is_lane_change=True,
                            crosses_central_mutex=cur.touches_central_mutex or self.lanes[cur.left_lane_id].touches_central_mutex,
                        )
                    )
            if cur.right_line_type not in FORBIDDEN_LINES:
                if not cur.right_lane_id or cur.right_lane_id not in self.lanes:
                    cur.right_lane_id = self._discover_parallel_sibling_lane(cur, want_left=False)
                if cur.right_lane_id and cur.right_lane_id in self.lanes:
                    self.adj[lid].append(
                        GraphEdge(
                            target_lane_id=cur.right_lane_id,
                            base_cost_s=lc_cost_s,
                            is_lane_change=True,
                            crosses_central_mutex=cur.touches_central_mutex or self.lanes[cur.right_lane_id].touches_central_mutex,
                        )
                    )

        # 3) 显式处理 junction_arms 规定的中央路口/中央三车道环岛通道（仅对运输车开放，crosses_central_mutex=True）
        for arm in self.static.junction_arms:
            in_id = arm.inbound_lane_id
            out_id = arm.exit_lane_id
            if in_id in self.lanes and out_id in self.lanes:
                # 若路网中已存在从入口车道经中央环岛环线通往对侧出口车道的拓扑路径，绝不注入横穿中央花坛的直线捷径！
                if self._has_topological_path(in_id, out_id, max_hops=10):
                    for e in self.adj.get(in_id, ()):
                        e.crosses_central_mutex = True
                    continue
                cur = self.lanes[in_id]
                nxt = self.lanes[out_id]
                existing = next((e for e in self.adj[in_id] if e.target_lane_id == out_id), None)
                conn = self._build_hermite_connector(cur.centerline[-1], cur.end_yaw, nxt.centerline[0], nxt.start_yaw)
                gap = dist(cur.centerline[-1][0], cur.centerline[-1][1], nxt.centerline[0][0], nxt.centerline[0][1])
                cost_s = (gap + nxt.length_m) / max(2.5, self.cfg.junction_cross_speed_mps)
                if existing is not None:
                    existing.crosses_central_mutex = True
                    existing.connector_pts = conn
                    existing.base_cost_s = min(existing.base_cost_s, cost_s)
                else:
                    self.adj[in_id].append(
                        GraphEdge(
                            target_lane_id=out_id,
                            base_cost_s=cost_s,
                            is_lane_change=False,
                            crosses_central_mutex=True,
                            connector_pts=conn,
                        )
                    )

    def _compute_scc_and_traps(self) -> None:
        """运行 Tarjan 强连通分量与反向可达性分析，识别主干循环路网与有进无出的死胡同陷阱分支。"""
        self.giant_scc_truck, self.sink_trap_lanes_truck = self._analyze_role_scc(is_signal=False)
        self.giant_scc_signal, self.sink_trap_lanes_signal = self._analyze_role_scc(is_signal=True)

    def _analyze_role_scc(self, is_signal: bool) -> tuple[set[str], set[str]]:
        valid_nodes = [
            lid for lid, ln in self.lanes.items() if not (is_signal and ln.touches_central_mutex)
        ]
        if not valid_nodes:
            return (set(), set())
        valid_set = set(valid_nodes)

        index_counter = 0
        indices: dict[str, int] = {}
        lowlink: dict[str, int] = {}
        stack: list[str] = []
        on_stack: set[str] = set()
        sccs: list[set[str]] = []

        # 迭代式 Tarjan 避免 522+ 道路深图触发 Python 递归栈上限
        for root in valid_nodes:
            if root in indices:
                continue
            call_stack: list[tuple[str, int, list[str]]] = []
            indices[root] = lowlink[root] = index_counter
            index_counter += 1
            stack.append(root)
            on_stack.add(root)
            nbrs = [
                e.target_lane_id
                for e in self.adj.get(root, ())
                if e.target_lane_id in valid_set and not (is_signal and e.crosses_central_mutex)
            ]
            call_stack.append((root, 0, nbrs))

            while call_stack:
                u, idx, u_nbrs = call_stack[-1]
                if idx < len(u_nbrs):
                    call_stack[-1] = (u, idx + 1, u_nbrs)
                    w = u_nbrs[idx]
                    if w not in indices:
                        indices[w] = lowlink[w] = index_counter
                        index_counter += 1
                        stack.append(w)
                        on_stack.add(w)
                        w_nbrs = [
                            e.target_lane_id
                            for e in self.adj.get(w, ())
                            if e.target_lane_id in valid_set and not (is_signal and e.crosses_central_mutex)
                        ]
                        call_stack.append((w, 0, w_nbrs))
                    elif w in on_stack:
                        lowlink[u] = min(lowlink[u], indices[w])
                else:
                    call_stack.pop()
                    if call_stack:
                        parent_u = call_stack[-1][0]
                        lowlink[parent_u] = min(lowlink[parent_u], lowlink[u])
                    if lowlink[u] == indices[u]:
                        comp: set[str] = set()
                        while True:
                            w = stack.pop()
                            on_stack.discard(w)
                            comp.add(w)
                            if w == u:
                                break
                        sccs.append(comp)

        sccs.sort(key=len, reverse=True)
        largest = sccs[0] if sccs else set()
        # 兼容无环单向微型单元测试走廊：若全图最大 SCC 仅为单节点，则不设死胡同剪枝
        if len(largest) <= 1:
            return (set(valid_set), set())

        # 所有规模 >= 2 的非平凡环路均属于合法可持续循环路网；仅有进无出（无法返回任何环路）的单向末梢才是真正的死胡同陷阱！
        all_cycle_nodes: set[str] = set()
        for comp in sccs:
            if len(comp) >= 2:
                all_cycle_nodes.update(comp)

        rev_adj: dict[str, list[str]] = {lid: [] for lid in valid_set}
        for u in valid_set:
            for e in self.adj.get(u, ()):
                if e.target_lane_id in valid_set and not (is_signal and e.crosses_central_mutex):
                    rev_adj[e.target_lane_id].append(u)

        can_return: set[str] = set(all_cycle_nodes)
        q = list(all_cycle_nodes)
        head = 0
        while head < len(q):
            cur = q[head]
            head += 1
            for prev in rev_adj.get(cur, ()):
                if prev not in can_return:
                    can_return.add(prev)
                    q.append(prev)

        sink_traps = valid_set - can_return
        return (all_cycle_nodes, sink_traps)

    @staticmethod
    def _penalty_signature(congestion_penalty_s: Mapping[str, float] | None) -> tuple[tuple[str, int], ...]:
        if not congestion_penalty_s:
            return ()
        return tuple(sorted((k, int(round(v * 2.0))) for k, v in congestion_penalty_s.items() if v > 0.25))

    def _get_dist_row(
        self,
        start_lid: str,
        ban_mutex: bool,
        blocked_roads: Set[str],
        blocked_lanes: Set[str],
        congestion_penalty_s: Mapping[str, float] | None = None,
        *,
        is_truck: bool = False,
    ) -> dict[str, float]:
        """计算并缓存从 start_lid 出发到全图所有可达车道的最短通行时间行向量 (物理车型曲率约束 is_truck 与禁入互斥区权限 ban_mutex 正交解耦)。"""
        pen_sig = self._penalty_signature(congestion_penalty_s)
        key = (start_lid, ban_mutex, is_truck, frozenset(blocked_roads), frozenset(blocked_lanes), pen_sig)
        cached = self._dist_row_cache.get(key)
        if cached is not None:
            return cached
        if len(self._dist_row_cache) > 4096:
            self._dist_row_cache.clear()

        dist_map: dict[str, float] = {start_lid: 0.0}
        pq: list[tuple[float, str]] = [(0.0, start_lid)]
        while pq:
            g, u = heapq.heappop(pq)
            if g > dist_map.get(u, float("inf")) + 1e-6:
                continue
            for edge in self.adj.get(u, ()):
                v = edge.target_lane_id
                nxt = self.lanes[v]
                if nxt.road_id in blocked_roads or v in blocked_lanes:
                    continue
                if ban_mutex and (edge.crosses_central_mutex or nxt.touches_central_mutex):
                    continue
                extra = congestion_penalty_s.get(v, 0.0) if congestion_penalty_s else 0.0
                if is_truck:
                    extra += edge.truck_extra_cost_s
                if u == start_lid and (not edge.is_lane_change) and congestion_penalty_s:
                    extra += congestion_penalty_s.get(start_lid, 0.0)
                ng = g + edge.base_cost_s + extra
                if ng + 1e-6 < dist_map.get(v, float("inf")):
                    dist_map[v] = ng
                    heapq.heappush(pq, (ng, v))

        self._dist_row_cache[key] = dist_map
        return dist_map

    def is_lane_reachable(
        self,
        role: str,
        start_lid: str,
        goal_lid: str,
        *,
        blocked_roads: Set[str] = frozenset(),
        blocked_lanes: Set[str] = frozenset(),
        forbid_central_mutex: bool = False,
    ) -> bool:
        if start_lid == goal_lid:
            return True
        is_trk = role == "truck"
        ban_mutex = (not is_trk) or forbid_central_mutex
        row = self._get_dist_row(start_lid, ban_mutex, blocked_roads, blocked_lanes, is_truck=is_trk)
        return goal_lid in row

    def build_30m_coverage_tour(
        self,
        role: str = "signal",
        *,
        blocked_roads: Set[str] = frozenset(),
        blocked_lanes: Set[str] = frozenset(),
        cover_radius_m: float = 25.5,
    ) -> list[Point2D]:
        """构建覆盖全图非禁区车道的 30m 视野贪心集合覆盖锚点集，并按有向图最短通行时间串成平滑闭合巡检环。"""
        is_signal = role != "truck"
        b_roads = frozenset(blocked_roads)
        b_lanes = frozenset(blocked_lanes)
        cache_key = (is_signal, b_roads, b_lanes)
        if cache_key in self._coverage_tour_cache:
            return list(self._coverage_tour_cache[cache_key])

        giant_scc = self.giant_scc_signal if is_signal else self.giant_scc_truck
        sink_traps = self.sink_trap_lanes_signal if is_signal else self.sink_trap_lanes_truck

        # 1) 待覆盖的全图道路采样点宇宙 U（包含支路中点以便路过支路口时即可扫出隐藏泊位/信号，但不要求驶入死胡同）
        universe_pts: list[Point2D] = []
        for ln in self.lanes.values():
            if ln.road_id in b_roads or ln.lane_id in b_lanes or ln.touches_central_mutex:
                continue
            if is_signal and self.mutex_center is not None:
                mid = ln.centerline[len(ln.centerline) // 2]
                if dist(mid[0], mid[1], self.mutex_center[0], self.mutex_center[1]) <= self.mutex_radius_m + 2.0:
                    continue
            n_pts = len(ln.centerline)
            if ln.length_m > 36.0 and n_pts >= 5:
                universe_pts.append(ln.centerline[n_pts // 4])
                universe_pts.append(ln.centerline[n_pts // 2])
                universe_pts.append(ln.centerline[(3 * n_pts) // 4])
            else:
                universe_pts.append(ln.centerline[n_pts // 2])

        if not universe_pts:
            self._coverage_tour_cache[cache_key] = []
            return []

        # 2) 候选驻点集合 A：在有环路网上严格限制在主干强连通分量 giant_scc 内；在无环微型测试走廊上保留所有非断头/可达路段
        is_cyclic_map = len(giant_scc) > 1 and any(
            any(e.target_lane_id in giant_scc for e in self.adj.get(lid, ()))
            and any(lid in (ee.target_lane_id for ee in self.adj.get(other, ())) for other in giant_scc if other != lid)
            for lid in list(giant_scc)[:8]
        )
        candidates: list[tuple[Point2D, str, bool]] = []
        active_scc = [
            lid
            for lid in (giant_scc or set(self.lanes.keys()))
            if lid in self.lanes
            and lid not in sink_traps
            and lid not in b_lanes
            and self.lanes[lid].road_id not in b_roads
            and not (is_signal and self.lanes[lid].touches_central_mutex)
            and (not is_cyclic_map or len(self.adj.get(lid, ())) > 0)
        ]
        # 若有环路网在动态封路后原 giant_scc 出现局部切断，仅在主循环核规模 >= 4 时收敛至主连通核
        if is_cyclic_map and len(active_scc) >= 4:
            seed_lid = max(active_scc, key=lambda lid: self.lanes[lid].length_m)
            seed_row = self._get_dist_row(seed_lid, is_signal, b_roads, b_lanes, is_truck=(not is_signal))
            mutual = [
                lid
                for lid in active_scc
                if lid in seed_row and seed_lid in self._get_dist_row(lid, is_signal, b_roads, b_lanes, is_truck=(not is_signal))
            ]
            if len(mutual) >= 4:
                active_scc = mutual

        has_long_arterials = is_cyclic_map and sum(1 for lid in active_scc if self.lanes[lid].length_m >= 18.0) >= 12
        for lid in active_scc:
            ln = self.lanes[lid]
            # 巡检驻点优先选在 >=18m 的平直主干道上，避免把巡检锚点钉在 6.8m 路口口袋道或急弯连接道内引发频繁急转
            if has_long_arterials and (ln.length_m < 16.0 or ln.min_curve_radius_m < 12.0):
                continue
            if (not is_signal) and ln.min_curve_radius_m < 9.8:
                continue
            n_pts = len(ln.centerline)
            sample_indices = [n_pts // 2]
            if ln.length_m >= 42.0 and n_pts >= 7:
                sample_indices = [n_pts // 4, n_pts // 2, (3 * n_pts) // 4]
            for idx in sample_indices:
                pt = ln.centerline[idx]
                if is_signal and self.mutex_center is not None:
                    if dist(pt[0], pt[1], self.mutex_center[0], self.mutex_center[1]) <= self.cfg.signal_car_mutex_ban_radius_m + 3.0:
                        continue
                candidates.append((pt, lid, ln.is_roundabout))
        if not candidates:
            for lid in active_scc:
                ln = self.lanes[lid]
                pt = ln.centerline[len(ln.centerline) // 2]
                if is_signal and self.mutex_center is not None:
                    if dist(pt[0], pt[1], self.mutex_center[0], self.mutex_center[1]) <= self.cfg.signal_car_mutex_ban_radius_m + 3.0:
                        continue
                candidates.append((pt, lid, ln.is_roundabout))

        if not candidates:
            self._coverage_tour_cache[cache_key] = []
            return []

        # 3) 构建观测覆盖位掩码 I_a 并运行贪心集合覆盖 (Greedy Set-Cover)
        r_sq = cover_radius_m * cover_radius_m
        masks: list[int] = []
        for pt, _lid, _is_rb in candidates:
            px, py = pt
            m = 0
            for u_idx, (ux, uy) in enumerate(universe_pts):
                dx, dy = px - ux, py - uy
                if dx * dx + dy * dy <= r_sq:
                    m |= 1 << u_idx
            masks.append(m)

        uncovered = (1 << len(universe_pts)) - 1
        selected_indices: list[int] = []
        used: set[int] = set()
        while uncovered and len(selected_indices) < 80:
            best_i = -1
            best_gain = 0
            best_tie = -1e9
            for i, m in enumerate(masks):
                if i in used:
                    continue
                gain = (m & uncovered).bit_count()
                if gain <= 0:
                    continue
                pt_i, lid_i, is_rb = candidates[i]
                min_sep = (
                    min(dist(pt_i[0], pt_i[1], candidates[j][0][0], candidates[j][0][1]) for j in selected_indices)
                    if selected_indices
                    else 30.0
                )
                tie = min(min_sep, 35.0) * 0.1 + self.lanes[lid_i].length_m * 0.01 - (1.5 if is_rb else 0.0)
                if gain > best_gain or (gain == best_gain and tie > best_tie):
                    best_gain = gain
                    best_tie = tie
                    best_i = i
            if best_i < 0:
                break
            used.add(best_i)
            selected_indices.append(best_i)
            uncovered &= ~masks[best_i]

        if len(selected_indices) <= 1:
            tour_pts = [candidates[i][0] for i in selected_indices]
            self._coverage_tour_cache[cache_key] = tour_pts
            return list(tour_pts)

        # 4) 按有向图真实通行时间 D[u][v] 最近邻串接 + 有向循环移位平滑化（顺车流无掉头巡检环）
        def _leg_cost(i_from: int, i_to: int) -> float:
            p_a, lid_a, _ = candidates[i_from]
            p_b, lid_b, _ = candidates[i_to]
            if lid_a == lid_b:
                sa = project_onto_path(self.lanes[lid_a].centerline, self.lanes[lid_a].s_table, p_a[0], p_a[1]).s
                sb = project_onto_path(self.lanes[lid_b].centerline, self.lanes[lid_b].s_table, p_b[0], p_b[1]).s
                if sb >= sa:
                    return (sb - sa) / 7.5
            row = self._get_dist_row(lid_a, is_signal, b_roads, b_lanes, is_truck=(not is_signal))
            c = row.get(lid_b, float("inf"))
            return c if math.isfinite(c) else (dist(p_a[0], p_a[1], p_b[0], p_b[1]) / 2.0 + 120.0)

        rem = list(selected_indices[1:])
        ordered = [selected_indices[0]]
        while rem:
            cur_i = ordered[-1]
            nxt_i = min(rem, key=lambda j: _leg_cost(cur_i, j))
            ordered.append(nxt_i)
            rem.remove(nxt_i)

        # 有向 Or-opt 单点重插局部平滑优化：在不反转有向单行流的前提下消除跨象限折返跳点，缩短 25%~35% 全图巡检时间
        n_ord = len(ordered)
        if n_ord >= 4:
            for _pass in range(3):
                improved = False
                for pos in range(n_ord):
                    node_v = ordered[pos]
                    prev_v = ordered[(pos - 1) % n_ord]
                    next_v = ordered[(pos + 1) % n_ord]
                    remove_saving = _leg_cost(prev_v, node_v) + _leg_cost(node_v, next_v) - _leg_cost(prev_v, next_v)
                    if remove_saving <= 0.8:
                        continue
                    best_ins = -1
                    best_net = 0.5
                    for ins in range(n_ord):
                        if ins == pos or (ins + 1) % n_ord == pos:
                            continue
                        u_a = ordered[ins]
                        u_b = ordered[(ins + 1) % n_ord]
                        ins_add = _leg_cost(u_a, node_v) + _leg_cost(node_v, u_b) - _leg_cost(u_a, u_b)
                        if remove_saving - ins_add > best_net:
                            best_net = remove_saving - ins_add
                            best_ins = ins
                    if best_ins >= 0:
                        target_after = ordered[best_ins]
                        ordered.pop(pos)
                        new_idx = ordered.index(target_after) + 1
                        ordered.insert(new_idx, node_v)
                        improved = True
                        break
                if not improved:
                    break

        tour_pts = [candidates[i][0] for i in ordered]
        self._coverage_tour_cache[cache_key] = tour_pts
        return list(tour_pts)

    def _has_topological_path(self, start_lid: str, goal_lid: str, max_hops: int = 10) -> bool:
        if start_lid == goal_lid:
            return True
        frontier = [(start_lid, 0)]
        seen = {start_lid}
        while frontier:
            lid, depth = frontier.pop(0)
            if depth >= max_hops:
                continue
            for edge in self.adj.get(lid, ()):
                if edge.target_lane_id == goal_lid:
                    return True
                if edge.target_lane_id not in seen:
                    seen.add(edge.target_lane_id)
                    frontier.append((edge.target_lane_id, depth + 1))
        return False

    def find_nearest_lane(
        self,
        x: float,
        y: float,
        yaw: float | None = None,
        *,
        role: str = "truck",
        blocked_roads: Set[str] = frozenset(),
        blocked_lanes: Set[str] = frozenset(),
        allow_opposite_fallback: bool = True,
    ) -> GraphLaneNode | None:
        is_signal = role != "truck"
        sink_traps = self.sink_trap_lanes_signal if is_signal else self.sink_trap_lanes_truck

        def _scan(pad: float | None) -> GraphLaneNode | None:
            best: GraphLaneNode | None = None
            best_score = float("inf")
            for ln in self.lanes.values():
                if pad is not None:
                    min_x, max_x, min_y, max_y = ln.bbox
                    if x < min_x - pad or x > max_x + pad or y < min_y - pad or y > max_y + pad:
                        continue
                if ln.road_id in blocked_roads or ln.lane_id in blocked_lanes:
                    continue
                if is_signal and ln.touches_central_mutex:
                    continue
                proj = project_onto_path(ln.centerline, ln.s_table, x, y)
                d_lat = dist(x, y, proj.proj_x, proj.proj_y)
                p_start = ln.centerline[0]
                p_end = ln.centerline[-1]
                ds_start = (x - p_start[0]) * math.cos(ln.start_yaw) + (y - p_start[1]) * math.sin(ln.start_yaw)
                ds_end = (x - p_end[0]) * math.cos(ln.end_yaw) + (y - p_end[1]) * math.sin(ln.end_yaw)
                overhang = max(0.0, -ds_start, ds_end)
                score = d_lat
                if yaw is not None:
                    is_trap_or_dead = (len(self.adj.get(ln.lane_id, ())) == 0) or (ln.lane_id in sink_traps)
                    if is_trap_or_dead and (overhang > 0.65 or d_lat > 0.5 * ln.width + 0.35):
                        score += 16.0
                    ang = abs(wrap_pi(yaw - proj.path_yaw))
                    if ang > math.radians(100.0):
                        if not allow_opposite_fallback:
                            continue
                        score += 18.0 + ang * 4.0
                    else:
                        score += ang * (2.8 if overhang > 0.5 else 1.8)
                if score < best_score:
                    best_score = score
                    best = ln
            return best

        hit = _scan(18.0)
        return hit if hit is not None else _scan(None)

    def find_candidate_lanes(
        self,
        x: float,
        y: float,
        yaw: float | None = None,
        *,
        role: str = "truck",
        blocked_roads: Set[str] = frozenset(),
        blocked_lanes: Set[str] = frozenset(),
        max_dist_m: float = 5.5,
        top_k: int = 5,
    ) -> list[GraphLaneNode]:
        """检索路口重叠连接道或并行相邻候选车道（解决 OpenDRIVE 多连接道在同一点分叉导致单起点选道断路）。"""
        is_signal = role != "truck"
        sink_traps = self.sink_trap_lanes_signal if is_signal else self.sink_trap_lanes_truck
        scored: list[tuple[float, GraphLaneNode]] = []
        pad = max_dist_m + 3.0
        for ln in self.lanes.values():
            min_x, max_x, min_y, max_y = ln.bbox
            if x < min_x - pad or x > max_x + pad or y < min_y - pad or y > max_y + pad:
                continue
            if ln.road_id in blocked_roads or ln.lane_id in blocked_lanes:
                continue
            if is_signal and ln.touches_central_mutex:
                continue
            proj = project_onto_path(ln.centerline, ln.s_table, x, y)
            d_lat = dist(x, y, proj.proj_x, proj.proj_y)
            if d_lat > max_dist_m:
                continue
            score = d_lat
            if yaw is not None:
                ang = abs(wrap_pi(yaw - proj.path_yaw))
                if ang > math.radians(65.0):
                    continue
                score += ang * 2.0
            if (len(self.adj.get(ln.lane_id, ())) == 0) or (ln.lane_id in sink_traps):
                score += 6.0
            scored.append((score, ln))
        scored.sort(key=lambda item: item[0])
        return [ln for _, ln in scored[:top_k]]

    def _search_lane_chain(
        self,
        start_lid: str,
        goal_lid: str,
        ban_mutex: bool,
        blocked_roads: Set[str],
        blocked_lanes: Set[str],
        congestion_penalty_s: Mapping[str, float] | None = None,
        *,
        is_truck: bool = False,
        must_leave_start_road: bool = False,
        allow_trap_traverse: bool = False,
    ) -> tuple[bool, float, list[str], list[GraphEdge | None]]:
        pen_sig = self._penalty_signature(congestion_penalty_s)
        cache_key = (
            start_lid,
            goal_lid,
            ban_mutex,
            is_truck,
            must_leave_start_road,
            allow_trap_traverse,
            frozenset(blocked_roads),
            frozenset(blocked_lanes),
            pen_sig,
        )
        if cache_key in self._chain_cache:
            return self._chain_cache[cache_key]
        if len(self._chain_cache) > 8192:
            self._chain_cache.clear()

        sink_traps = self.sink_trap_lanes_signal if ban_mutex else self.sink_trap_lanes_truck
        forbid_traps = (not allow_trap_traverse) and (start_lid not in sink_traps) and (goal_lid not in sink_traps)
        start_rid = self.lanes[start_lid].road_id

        goal_xy = self.lanes[goal_lid].centerline[-1]
        max_v = self.cfg.cruise_speed_truck_mps if is_truck else self.cfg.cruise_speed_signal_mps
        start_state = (start_lid, False)
        g_score: dict[tuple[str, bool], float] = {start_state: 0.0}
        parent: dict[tuple[str, bool], tuple[tuple[str, bool] | None, GraphEdge | None]] = {start_state: (None, None)}

        def _heuristic(lid: str) -> float:
            end_p = self.lanes[lid].centerline[-1]
            return dist(end_p[0], end_p[1], goal_xy[0], goal_xy[1]) / max(3.0, max_v * 1.15)

        pq: list[tuple[float, float, str, bool]] = [(_heuristic(start_lid), 0.0, start_lid, False)]
        goal_state: tuple[str, bool] | None = None

        while pq:
            _f, g, lid, left_road = heapq.heappop(pq)
            st = (lid, left_road)
            if g > g_score.get(st, float("inf")) + 1e-6:
                continue
            if lid == goal_lid and ((not must_leave_start_road) or left_road):
                goal_state = st
                break
            for edge in self.adj.get(lid, ()):
                nlid = edge.target_lane_id
                nxt = self.lanes[nlid]
                if nxt.road_id in blocked_roads or nlid in blocked_lanes:
                    continue
                if forbid_traps and nlid in sink_traps:
                    continue
                if ban_mutex and (edge.crosses_central_mutex or nxt.touches_central_mutex):
                    continue
                nxt_left = left_road or (nxt.road_id != start_rid) or (not edge.is_lane_change and nlid != lid and nxt.road_id != start_rid)
                extra = congestion_penalty_s.get(nlid, 0.0) if congestion_penalty_s else 0.0
                if is_truck:
                    extra += edge.truck_extra_cost_s
                if lid == start_lid and (not left_road) and (not edge.is_lane_change) and congestion_penalty_s:
                    extra += congestion_penalty_s.get(start_lid, 0.0)
                ng = g + edge.base_cost_s + extra
                nst = (nlid, nxt_left)
                if ng + 1e-6 < g_score.get(nst, float("inf")):
                    g_score[nst] = ng
                    parent[nst] = (st, edge)
                    heapq.heappush(pq, (ng + _heuristic(nlid), ng, nlid, nxt_left))

        if goal_state is None:
            res: tuple[bool, float, list[str], list[GraphEdge | None]] = (False, float("inf"), [], [])
            self._chain_cache[cache_key] = res
            return res

        chain_lids: list[str] = []
        chain_edges: list[GraphEdge | None] = []
        cur_st: tuple[str, bool] | None = goal_state
        while cur_st is not None:
            prev_st, via_edge = parent[cur_st]
            chain_lids.append(cur_st[0])
            chain_edges.append(via_edge)
            cur_st = prev_st
        chain_lids.reverse()
        chain_edges.reverse()
        res = (True, g_score[goal_state], chain_lids, chain_edges)
        self._chain_cache[cache_key] = res
        return res

    def plan_route(
        self,
        role: str,
        start_xy: Point2D,
        start_yaw: float | None,
        goal_xy: Point2D,
        *,
        blocked_roads: Set[str] = frozenset(),
        blocked_lanes: Set[str] = frozenset(),
        congestion_penalty_s: Mapping[str, float] | None = None,
        forbid_central_mutex: bool = False,
    ) -> RoutePlan:
        """在角色隔离有向图上使用 A* 搜索通往目标的最优无禁区车道链并拼接平滑参考轨迹。"""
        is_trk = role == "truck"
        is_signal = (not is_trk) or forbid_central_mutex

        if not self.lanes:
            pts = resample_polyline([start_xy, goal_xy], step=0.6)
            s_tab = cumulative_arc_lengths(pts)
            length = s_tab[-1] if s_tab else dist(start_xy[0], start_xy[1], goal_xy[0], goal_xy[1])
            return RoutePlan(
                ok=True,
                points=pts,
                s_table=s_tab,
                total_length_m=length,
                estimated_time_s=length / 6.0,
                reason="direct_empty_map_fallback",
            )

        start_lane = self.find_nearest_lane(
            start_xy[0],
            start_xy[1],
            start_yaw,
            role="signal" if is_signal else "truck",
            blocked_roads=blocked_roads,
            blocked_lanes=blocked_lanes,
        )
        goal_lane = self.find_nearest_lane(
            goal_xy[0],
            goal_xy[1],
            None,
            role="signal" if is_signal else "truck",
            blocked_roads=blocked_roads,
            blocked_lanes=blocked_lanes,
        )
        if start_lane is None or goal_lane is None:
            return RoutePlan(ok=False, reason="no_accessible_start_or_goal_lane")

        start_proj = project_onto_path(start_lane.centerline, start_lane.s_table, start_xy[0], start_xy[1])
        goal_proj = project_onto_path(goal_lane.centerline, goal_lane.s_table, goal_xy[0], goal_xy[1])

        # 同车道且目标在自车前方：直接截取当前车道段并平滑收尾至 goal_xy
        if start_lane.lane_id == goal_lane.lane_id and goal_proj.s >= start_proj.s - 1.5:
            pts = self._slice_and_blend_single_lane(start_lane, start_xy, start_proj.s, goal_xy, goal_proj.s)
            s_tab = cumulative_arc_lengths(pts)
            length = s_tab[-1] if s_tab else 0.0
            nom_v = self.cfg.cruise_speed_truck_mps if role == "truck" else self.cfg.cruise_speed_signal_mps
            return RoutePlan(
                ok=len(pts) >= 2,
                points=pts,
                s_table=s_tab,
                lane_ids=[start_lane.lane_id],
                road_ids=[start_lane.road_id],
                total_length_m=length,
                estimated_time_s=length / max(2.0, nom_v),
                passes_central_mutex=start_lane.touches_central_mutex,
                reason="same_lane_forward",
            )

        max_v = self.cfg.cruise_speed_signal_mps if role != "truck" else self.cfg.cruise_speed_truck_mps
        rem_start_s = max(0.0, start_lane.length_m - start_proj.s) / max(2.0, max_v)
        same_road_behind = (
            start_lane.road_id == goal_lane.road_id
            and (
                goal_proj.s < start_proj.s - 1.5
                if start_lane.lane_id == goal_lane.lane_id
                else goal_proj.s < start_proj.s + 14.0
            )
        )
        reached, chain_cost_s, chain_lids, chain_edges = self._search_lane_chain(
            start_lane.lane_id,
            goal_lane.lane_id,
            is_signal,
            blocked_roads,
            blocked_lanes,
            congestion_penalty_s,
            is_truck=is_trk,
            must_leave_start_road=same_road_behind,
        )

        # 多候选起终点容错重搜：若车辆正处于路口多虚拟连接道重叠区 (如左转/直行/右转连接道共起点)，自动尝试重叠连通分支
        if not reached:
            eff_role = "signal" if is_signal else "truck"
            s_cands = self.find_candidate_lanes(
                start_xy[0],
                start_xy[1],
                start_yaw,
                role=eff_role,
                blocked_roads=blocked_roads,
                blocked_lanes=blocked_lanes,
                max_dist_m=4.6,
                top_k=5,
            ) or [start_lane]
            g_cands = self.find_candidate_lanes(
                goal_xy[0],
                goal_xy[1],
                None,
                role=eff_role,
                blocked_roads=blocked_roads,
                blocked_lanes=blocked_lanes,
                max_dist_m=9.5,
                top_k=5,
            ) or [goal_lane]

            for allow_traps in (False, True):
                best_alt_score = float("inf")
                best_alt: tuple[GraphLaneNode, GraphLaneNode, Any, Any, float, list[str], list[GraphEdge | None]] | None = None
                for s_ln in s_cands:
                    s_pr = project_onto_path(s_ln.centerline, s_ln.s_table, start_xy[0], start_xy[1])
                    d_s = dist(start_xy[0], start_xy[1], s_pr.proj_x, s_pr.proj_y)
                    for g_ln in g_cands:
                        if not allow_traps and s_ln.lane_id == start_lane.lane_id and g_ln.lane_id == goal_lane.lane_id:
                            continue
                        g_pr = project_onto_path(g_ln.centerline, g_ln.s_table, goal_xy[0], goal_xy[1])
                        d_g = dist(goal_xy[0], goal_xy[1], g_pr.proj_x, g_pr.proj_y)
                        if s_ln.lane_id == g_ln.lane_id and g_pr.s >= s_pr.s - 1.5:
                            pts = self._slice_and_blend_single_lane(s_ln, start_xy, s_pr.s, goal_xy, g_pr.s)
                            s_tab = cumulative_arc_lengths(pts)
                            if len(pts) >= 2:
                                length = s_tab[-1] if s_tab else 0.0
                                return RoutePlan(
                                    ok=True,
                                    points=pts,
                                    s_table=s_tab,
                                    lane_ids=[s_ln.lane_id],
                                    road_ids=[s_ln.road_id],
                                    total_length_m=length,
                                    estimated_time_s=length / max(2.0, max_v),
                                    passes_central_mutex=s_ln.touches_central_mutex,
                                    reason="same_lane_candidate_forward",
                                )
                        sr_behind = (
                            s_ln.road_id == g_ln.road_id
                            and (g_pr.s < s_pr.s - 1.5 if s_ln.lane_id == g_ln.lane_id else g_pr.s < s_pr.s + 14.0)
                        )
                        ok_alt, cost_alt, lids_alt, edges_alt = self._search_lane_chain(
                            s_ln.lane_id,
                            g_ln.lane_id,
                            is_signal,
                            blocked_roads,
                            blocked_lanes,
                            congestion_penalty_s,
                            is_truck=is_trk,
                            must_leave_start_road=sr_behind,
                            allow_trap_traverse=allow_traps,
                        )
                        if ok_alt:
                            alt_score = cost_alt + 1.8 * d_s + 0.9 * d_g
                            if alt_score < best_alt_score:
                                best_alt_score = alt_score
                                best_alt = (s_ln, g_ln, s_pr, g_pr, cost_alt, lids_alt, edges_alt)
                if best_alt is not None:
                    start_lane, goal_lane, start_proj, goal_proj, chain_cost_s, chain_lids, chain_edges = best_alt
                    rem_start_s = max(0.0, start_lane.length_m - start_proj.s) / max(2.0, max_v)
                    reached = True
                    break

        if not reached:
            return RoutePlan(ok=False, reason=f"no_route_{start_lane.lane_id}_to_{goal_lane.lane_id}")

        pts, passes_mutex = self._stitch_chain_polyline(
            chain_lids,
            chain_edges,
            start_xy,
            start_proj.s,
            goal_xy,
            goal_proj.s,
        )
        s_tab = cumulative_arc_lengths(pts)
        length = s_tab[-1] if s_tab else 0.0
        rids: list[str] = []
        for lid in chain_lids:
            rid = self.lanes[lid].road_id
            if not rids or rids[-1] != rid:
                rids.append(rid)

        return RoutePlan(
            ok=len(pts) >= 2,
            points=pts,
            s_table=s_tab,
            lane_ids=chain_lids,
            road_ids=rids,
            total_length_m=length,
            estimated_time_s=rem_start_s + chain_cost_s,
            passes_central_mutex=passes_mutex,
            reason="routed",
        )

    @staticmethod
    def _curve_anti_offtrack_bias_m(lane: GraphLaneNode, s: float) -> float:
        """在右转内侧实线 + 外侧虚线（如 L=6, R=3 右转专用辅道）上施加平滑阿克曼外摆偏置，抵消后内轮切角与纯跟踪弦矢距。"""
        if lane.min_curve_radius_m > 18.5 or lane.length_m < 6.0:
            return 0.0
        dyaw = wrap_pi(lane.end_yaw - lane.start_yaw)
        if abs(dyaw) < 0.35:
            return 0.0
        u = clamp(s / max(1.0, lane.length_m), 0.0, 1.0)
        bell = math.sin(math.pi * u)
        # 右转 (dyaw < 0): 右侧为弯心内侧，若右侧为实线而左侧为虚线则向左 (+lat) 借 0.56m 防右后轮压边线
        if dyaw < -0.35 and (lane.right_line_type in FORBIDDEN_LINES) and (lane.left_line_type == LINE_DASH):
            return 0.56 * bell
        # 左转 (dyaw > 0): 左侧为弯心内侧，若左侧为实线而右侧为虚线则向右 (-lat) 借 0.56m
        if dyaw > 0.35 and (lane.left_line_type in FORBIDDEN_LINES) and (lane.right_line_type == LINE_DASH):
            return -0.56 * bell
        return 0.0

    def _slice_and_blend_single_lane(
        self,
        lane: GraphLaneNode,
        start_xy: Point2D,
        s0: float,
        goal_xy: Point2D,
        s1: float,
    ) -> list[Point2D]:
        # 始终输出固定的世界系车道中心线（向车后保留 18m 基准段，确保刚切换任务就紧邻窄口时仍有充足的五次平滑对线引道）
        s_begin = clamp(max(0.0, s0 - 18.0), 0.0, lane.length_m)
        s_end = clamp(max(s_begin + 1.2, s1 + 2.5), 0.0, lane.length_m)
        span = max(1.0, s_end - s_begin)
        n_steps = max(3, int(math.ceil(span / 0.60)))

        raw_pts: list[Point2D] = []
        for k in range(n_steps + 1):
            s = s_begin + span * (k / n_steps)
            bx, by, byaw = point_at_arc_length(lane.centerline, lane.s_table, s)
            bias = self._curve_anti_offtrack_bias_m(lane, s)
            if abs(bias) > 1e-4:
                bx += -math.sin(byaw) * bias
                by += math.cos(byaw) * bias
            raw_pts.append((bx, by))
        return resample_polyline(raw_pts, step=0.60)

    def _stitch_chain_polyline(
        self,
        chain_lids: Sequence[str],
        chain_edges: Sequence[GraphEdge | None],
        start_xy: Point2D,
        start_s: float,
        goal_xy: Point2D,
        goal_s: float,
    ) -> tuple[list[Point2D], bool]:
        pts: list[Point2D] = []
        passes_mutex = False
        n = len(chain_lids)

        for idx, lid in enumerate(chain_lids):
            ln = self.lanes[lid]
            if ln.touches_central_mutex:
                passes_mutex = True
            via_edge = chain_edges[idx]
            if via_edge is not None and via_edge.crosses_central_mutex:
                passes_mutex = True

            if via_edge is not None and via_edge.is_lane_change and pts:
                cur_tail = pts[-1]
                proj = project_onto_path(ln.centerline, ln.s_table, cur_tail[0], cur_tail[1])
                avail_lc = max(3.5, ln.length_m - proj.s - 0.4)
                span_lc = min(avail_lc, 24.0 if avail_lc >= 24.0 else max(12.0, avail_lc))
                lc_end_s = min(ln.length_m, proj.s + span_lc)
                if idx == n - 1:
                    lc_end_s = min(ln.length_m, max(proj.s + min(16.0, avail_lc), goal_s))
                # 若短进口口袋道 (如 6.8m 右转专用道) 紧接内侧实线右转弯，换道终点保留 +0.52m 外侧偏置，根除俯冲压右边线！
                lat_target = 0.0
                if idx + 1 < n and ln.length_m < 14.5:
                    aft_ln = self.lanes[chain_lids[idx + 1]]
                    aft_dyaw = wrap_pi(aft_ln.end_yaw - aft_ln.start_yaw)
                    if aft_dyaw < -0.35 and (ln.right_line_type in FORBIDDEN_LINES) and (ln.left_line_type == LINE_DASH):
                        lat_target = 0.52
                    elif aft_dyaw > 0.35 and (ln.left_line_type in FORBIDDEN_LINES) and (ln.right_line_type == LINE_DASH):
                        lat_target = -0.52
                steps = 18
                for k in range(1, steps + 1):
                    u = k / steps
                    s_cur = proj.s + (lc_end_s - proj.s) * u
                    bx, by, byaw = point_at_arc_length(ln.centerline, ln.s_table, s_cur)
                    lat = proj.lat_err + (lat_target - proj.lat_err) * quintic_blend(u)
                    nx, ny = -math.sin(byaw), math.cos(byaw)
                    pts.append((bx + nx * lat, by + ny * lat))
                s_from = lc_end_s
            else:
                need_fillet = False
                if idx > 0 and via_edge is not None and not via_edge.is_lane_change:
                    prev_ln = self.lanes[chain_lids[idx - 1]]
                    dx_p = ln.centerline[0][0] - prev_ln.centerline[-1][0]
                    dy_p = ln.centerline[0][1] - prev_ln.centerline[-1][1]
                    lon_p = dx_p * math.cos(prev_ln.end_yaw) + dy_p * math.sin(prev_ln.end_yaw)
                    ang_p = abs(wrap_pi(ln.start_yaw - prev_ln.end_yaw))
                    if lon_p < 0.85 and ang_p > 0.45 and math.hypot(dx_p, dy_p) <= 6.5:
                        need_fillet = True
                if need_fillet and pts:
                    s_from = min(7.5, 0.34 * ln.length_m)
                    ex, ey, eyaw = point_at_arc_length(ln.centerline, ln.s_table, s_from)
                    if len(pts) >= 2:
                        pyaw0 = math.atan2(pts[-1][1] - pts[-2][1], pts[-1][0] - pts[-2][0])
                    else:
                        pyaw0 = self.lanes[chain_lids[idx - 1]].end_yaw
                    fillet = self._build_hermite_connector(pts[-1], pyaw0, (ex, ey), eyaw, steps=14)
                    pts.extend(fillet[1:])
                else:
                    if via_edge is not None and via_edge.connector_pts:
                        pts.extend(via_edge.connector_pts[1:] if pts else via_edge.connector_pts)
                    s_from = max(0.0, start_s - 18.0) if idx == 0 else 0.0

            next_is_lc = (idx + 1 < n) and (chain_edges[idx + 1] is not None) and bool(chain_edges[idx + 1].is_lane_change)
            next_needs_fillet = False
            if (idx + 1 < n) and not next_is_lc:
                nxt_ln = self.lanes[chain_lids[idx + 1]]
                dx_n = nxt_ln.centerline[0][0] - ln.centerline[-1][0]
                dy_n = nxt_ln.centerline[0][1] - ln.centerline[-1][1]
                lon_n = dx_n * math.cos(ln.end_yaw) + dy_n * math.sin(ln.end_yaw)
                ang_n = abs(wrap_pi(nxt_ln.start_yaw - ln.end_yaw))
                if lon_n < 0.85 and ang_n > 0.45 and math.hypot(dx_n, dy_n) <= 6.5:
                    next_needs_fillet = True

            if next_is_lc:
                # 紧接着需要虚线换道：短口袋道 (<14m) 提前在 0.35m 立即发起五次平滑换道，充分利用全段纵向空间
                anchor_s = start_s if idx == 0 else s_from
                lead_s = 0.35 if ln.length_m < 14.5 else 2.0
                tail_buf = 0.6 if ln.length_m < 14.5 else 2.0
                s_to = min(max(0.4, ln.length_m - tail_buf), max(s_from + 0.5, anchor_s + lead_s))
            elif next_needs_fillet:
                trim_tail = min(7.5, 0.34 * ln.length_m)
                s_to = max(s_from + 0.8, ln.length_m - trim_tail)
            elif idx == n - 1:
                s_to = min(ln.length_m, goal_s + 2.0)
            else:
                s_to = ln.length_m

            for i, p in enumerate(ln.centerline):
                s_i = ln.s_table[i]
                if s_from <= s_i <= s_to:
                    bias = self._curve_anti_offtrack_bias_m(ln, s_i)
                    if abs(bias) > 1e-4:
                        _, _, pyaw = point_at_arc_length(ln.centerline, ln.s_table, s_i)
                        pts.append((p[0] - math.sin(pyaw) * bias, p[1] + math.cos(pyaw) * bias))
                    else:
                        pts.append(p)
            if next_is_lc or next_needs_fillet:
                tx, ty, _ = point_at_arc_length(ln.centerline, ln.s_table, s_to)
                if not pts or dist(pts[-1][0], pts[-1][1], tx, ty) > 0.15:
                    pts.append((tx, ty))
            elif idx < n - 1 and (not pts or dist(pts[-1][0], pts[-1][1], ln.centerline[-1][0], ln.centerline[-1][1]) > 0.2):
                pts.append(ln.centerline[-1])

        if len(pts) < 2:
            pts = [start_xy, goal_xy]
        return (resample_polyline(pts, step=0.60), passes_mutex)

    def estimate_eta(
        self,
        role: str,
        start_xy: Point2D,
        start_yaw: float | None,
        goal_xy: Point2D,
        *,
        blocked_roads: Set[str] = frozenset(),
        blocked_lanes: Set[str] = frozenset(),
        congestion_penalty_s: Mapping[str, float] | None = None,
        forbid_central_mutex: bool = False,
    ) -> float:
        """零重采样快速估算图上最短通行时间（供每帧构建 V x T 代价矩阵 C 使用，O(1) 命中缓存）。"""
        is_trk = role == "truck"
        is_signal = (not is_trk) or forbid_central_mutex
        if not self.lanes:
            return dist(start_xy[0], start_xy[1], goal_xy[0], goal_xy[1]) / 6.0
        start_lane = self.find_nearest_lane(
            start_xy[0],
            start_xy[1],
            start_yaw,
            role="signal" if is_signal else "truck",
            blocked_roads=blocked_roads,
            blocked_lanes=blocked_lanes,
        )
        goal_lane = self.find_nearest_lane(
            goal_xy[0],
            goal_xy[1],
            None,
            role="signal" if is_signal else "truck",
            blocked_roads=blocked_roads,
            blocked_lanes=blocked_lanes,
        )
        if start_lane is None or goal_lane is None:
            return float("inf")
        start_proj = project_onto_path(start_lane.centerline, start_lane.s_table, start_xy[0], start_xy[1])
        goal_proj = project_onto_path(goal_lane.centerline, goal_lane.s_table, goal_xy[0], goal_xy[1])
        max_v = self.cfg.cruise_speed_truck_mps if is_trk else self.cfg.cruise_speed_signal_mps
        if start_lane.lane_id == goal_lane.lane_id and goal_proj.s >= start_proj.s - 1.5:
            return max(0.0, goal_proj.s - start_proj.s) / max(2.0, max_v)
        same_road_behind = (
            start_lane.road_id == goal_lane.road_id
            and (
                goal_proj.s < start_proj.s - 1.5
                if start_lane.lane_id == goal_lane.lane_id
                else goal_proj.s < start_proj.s + 14.0
            )
        )
        if same_road_behind:
            ok_loop, chain_cost_s, _, _ = self._search_lane_chain(
                start_lane.lane_id,
                goal_lane.lane_id,
                is_signal,
                blocked_roads,
                blocked_lanes,
                congestion_penalty_s,
                is_truck=is_trk,
                must_leave_start_road=True,
            )
            if not ok_loop:
                return float("inf")
        else:
            row = self._get_dist_row(start_lane.lane_id, is_signal, blocked_roads, blocked_lanes, congestion_penalty_s, is_truck=is_trk)
            chain_cost_s = row.get(goal_lane.lane_id, float("inf"))
            if not math.isfinite(chain_cost_s):
                return float("inf")
        rem_start_s = max(0.0, start_lane.length_m - start_proj.s) / max(2.0, max_v)
        tail_trim_s = max(0.0, goal_lane.length_m - goal_proj.s) / max(2.0, max_v)
        return max(0.1, rem_start_s + chain_cost_s - tail_trim_s)

    def find_safe_standoff_point(
        self,
        role: str,
        target_xy: Point2D,
        desired_dist_m: float,
        min_dist_m: float,
        max_dist_m: float,
        *,
        blocked_roads: Set[str] = frozenset(),
        blocked_lanes: Set[str] = frozenset(),
        avoid_points: Sequence[Point2D] = (),
        avoid_radius_m: float = 9.0,
        avoid_lane_ids: Set[str] = frozenset(),
        from_xy: Point2D | None = None,
        from_yaw: float | None = None,
    ) -> Point2D | None:
        """在合法可通行主干道路上寻找距离目标 `[min_dist_m, max_dist_m]`（贴近 `desired_dist_m`）且真实可达的安全驻点。"""
        is_signal = role != "truck"
        sink_traps = self.sink_trap_lanes_signal if is_signal else self.sink_trap_lanes_truck
        reachable_lids: dict[str, float] | None = None
        from_ln: GraphLaneNode | None = None
        from_s: float = 0.0
        if from_xy is not None:
            from_ln = self.find_nearest_lane(
                from_xy[0],
                from_xy[1],
                from_yaw,
                role="signal" if is_signal else "truck",
                blocked_roads=blocked_roads,
                blocked_lanes=blocked_lanes,
            )
            if from_ln is not None:
                from_s = project_onto_path(from_ln.centerline, from_ln.s_table, from_xy[0], from_xy[1]).s
                reachable_lids = self._get_dist_row(from_ln.lane_id, is_signal, blocked_roads, blocked_lanes, is_truck=(role == "truck"))

        best_pt: Point2D | None = None
        best_cost = float("inf")

        for ln in self.lanes.values():
            if ln.road_id in blocked_roads or ln.lane_id in blocked_lanes:
                continue
            if is_signal and ln.touches_central_mutex:
                continue
            if reachable_lids is not None and ln.lane_id not in reachable_lids:
                continue
            is_dead_or_trap = (len(self.adj.get(ln.lane_id, ())) == 0) or (ln.lane_id in sink_traps)
            lane_busy_pen = 14.0 if ln.lane_id in avoid_lane_ids else 0.0
            lane_eta_s = reachable_lids.get(ln.lane_id, 0.0) if reachable_lids is not None else 0.0
            for idx in range(0, len(ln.centerline), 2):
                pt = ln.centerline[idx]
                d = dist(pt[0], pt[1], target_xy[0], target_xy[1])
                if not (min_dist_m <= d <= max_dist_m):
                    continue
                if is_signal and self.mutex_center is not None:
                    if dist(pt[0], pt[1], self.mutex_center[0], self.mutex_center[1]) <= self.cfg.signal_car_mutex_ban_radius_m + 3.0:
                        continue
                too_close_avoid = any(dist(pt[0], pt[1], ap[0], ap[1]) < avoid_radius_m for ap in avoid_points)
                if too_close_avoid:
                    continue
                s_pt = ln.s_table[idx] if idx < len(ln.s_table) else 0.0
                if ln.length_m >= 16.0:
                    edge_clear = min(s_pt, max(0.0, ln.length_m - s_pt))
                    mouth_pen = max(0.0, 6.5 - edge_clear) * 1.35
                else:
                    mouth_pen = 0.0
                eta_pen = lane_eta_s * 0.32
                if from_ln is not None and ln.road_id == from_ln.road_id:
                    min_fwd_s = (from_s - 1.5) if ln.lane_id == from_ln.lane_id else (from_s + 14.0)
                    if s_pt < min_fwd_s:
                        eta_pen += 55.0
                cost = (
                    abs(d - desired_dist_m)
                    + (3.5 if ln.is_roundabout else 0.0)
                    + (65.0 if is_dead_or_trap else 0.0)
                    + lane_busy_pen
                    + mouth_pen
                    + eta_pen
                )
                if cost < best_cost:
                    best_cost = cost
                    best_pt = pt
        return best_pt
