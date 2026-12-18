"""双档多车协同调度与轨迹指令合成器（保底 safe_v1 稳拿 700 分，冲刺 sprint_v23 瓶颈指派压缩 makespan 抢 1300 + 时间分）。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence

from ..config import LogisticsConfig
from ..perception.geometry import (
    clamp,
    cumulative_arc_lengths,
    dist,
    point_at_arc_length,
    point_in_polygon,
    point_to_polyline_dist,
    point_to_segment_dist,
    project_onto_path,
    resample_polyline,
    signed_dist_to_stop_line,
    wrap_pi,
)
from ..perception.world_state import EgoKinematicState, FleetWorldModel
from ..planning.berth_docking import AdaptiveBerthDocker
from ..planning.narrow_corridor import NarrowCorridorPlanner
from ..planning.road_graph import RoleIsolatedRoadGraph, RoutePlan
from ..protocol.client import MultiAgentSession
from ..protocol.models import NormalizedJunctionArm, NormalizedObservation, Point2D
from .interaction_fsm import InteractionFSM
from .matrices import CandidateTask, SixMatrixEngine, solve_bottleneck_assignment


@dataclass
class VehicleDirective:
    """调度+规划层输出给单车控制层的标准运动指令。"""

    vehicle_id: str
    task_kind: str
    target_object_id: str
    mode: str = "TRACK"  # "TRACK" | "STOP" | "HOLD" | "REVERSE"
    path: list[Point2D] = field(default_factory=list)
    s_table: list[float] = field(default_factory=list)
    target_speed_mps: float = 0.0
    speed_ceiling_mps: float = 14.5
    stop_dist_m: float | None = None
    gear: int = 1
    in_narrow_corridor: bool = False
    docking_ready: bool = False
    reason: str = ""


class TaskScheduler:
    """统一驱动感知融合 -> 六矩阵更新 -> 动作交互 -> 双档任务分配 -> 局部窄口/信号灯/跟驰规划。"""

    def __init__(
        self,
        world: FleetWorldModel,
        graph: RoleIsolatedRoadGraph,
        cfg: LogisticsConfig,
    ) -> None:
        self.world = world
        self.graph = graph
        self.cfg = cfg
        self.matrices = SixMatrixEngine(graph, cfg)
        self.corridor_planner = NarrowCorridorPlanner(cfg)
        self.berth_docker = AdaptiveBerthDocker(cfg)
        self.fsm = InteractionFSM(cfg, graph, self.matrices, self.berth_docker)

        self.active_strategy: str = self._select_strategy()
        self.locked_berth_by_truck: dict[str, str] = {}  # truck_id -> berth_id
        self.last_directives: dict[str, VehicleDirective] = {}
        self._stalled_penalties: dict[tuple[str, str], float] = {}
        self._prev_task_by_vehicle: dict[str, str] = {}
        # 激活路由滞回缓存: vid -> (task_id, goal_xy, forbid_mutex, blocked_roads, blocked_lanes, RoutePlan)
        self._locked_routes: dict[
            str,
            tuple[str, Point2D, bool, frozenset[str], frozenset[str], Any],
        ] = {}
        # 全图 30m 盲区主动前沿巡检账本（覆盖 lv0 未知位置信号点 A/B/C、动态路障与待公开泊位）
        self._patrol_nodes: list[Point2D] = []
        self._patrol_node_lanes: list[str] = []
        self._node_visited_at_s: dict[int, float] = {}
        self._visited_patrol_coords: list[tuple[float, float, float]] = []
        self._explore_epoch_s: float = 0.0
        self._last_explore_stage: tuple[int, int, int] = (-1, -1, -1)
        self._locked_frontier_by_vid: dict[tuple[str, str], tuple[int, float]] = {}
        self._last_patrol_idx_by_vid: dict[str, int] = {}
        self._unreachable_goals_by_vid: dict[tuple[str, int, int], float] = {}
        self._static_block_since_by_vid: dict[str, tuple[str, float]] = {}

    def _select_strategy(self) -> str:
        s = self.cfg.strategy.lower()
        if s in ("safe_v1", "v1"):
            return "safe_v1"
        if s in ("sprint_v23", "v2", "v3", "sprint"):
            return "sprint_v23"
        # auto: 1 运输车（v1 基础版）自动进保底确定性编排；>=2 运输车（v2/v3）自动进并行瓶颈指派冲刺档
        if len(self.world.truck_ids) <= 1:
            return "safe_v1"
        return "sprint_v23"

    def step(
        self,
        session: MultiAgentSession,
        observations: Mapping[str, NormalizedObservation],
    ) -> dict[str, VehicleDirective]:
        """完成一轮全车队协同交互与单车运动规划指令生成。"""
        self.active_strategy = self._select_strategy()
        self.matrices.refresh(self.world)

        # 0) 合法红绿灯/互斥线前/动态窗驻停豁免卡死计时（彻底根除队友等红灯 8s 触发误抢单与路口中央折返！）
        for vid, prev_d in self.last_directives.items():
            ego_w = self.world.egos.get(vid)
            if ego_w is not None and any(
                tag in prev_d.reason
                for tag in ("red_yellow_stop", "halt_for_mutex_entry", "owner_wait_green", "wait_dyn_window", "yield_roundabout")
            ):
                ego_w.stall_anchor_xy = ego_w.center_xy
                ego_w.stall_since_s = self.world.sim_time_s
                ego_w.stalled_duration_s = 0.0

        self._update_exploration_coverage()

        # 1) 先执行当前帧已满足空间距离的现场信号确认、观测上报与动态路障扫描
        self.fsm.step_opportunistic_interactions(session, self.world, observations)

        # 2) 更新卡车 <-> D/E 泊位最优配对锁
        self._update_truck_berth_matching()

        # 3) 执行仅限运输车的中央路口 request_entry / release 与泊位 deliver
        prev_dock_ready = {vid: d.docking_ready for vid, d in self.last_directives.items()}
        self.fsm.step_truck_junction_and_delivery(
            session,
            self.world,
            self.locked_berth_by_truck,
            prev_dock_ready,
        )

        # 4) 按策略档位为每辆车分配本帧高层任务
        assignments = (
            self._assign_safe_v1()
            if self.active_strategy == "safe_v1"
            else self._assign_sprint_v23()
        )

        # 5) 为每辆车生成融合角色拓扑路由、3.17m 窄口对线、红绿灯/限速区与车队防互撞的运动指令
        directives: dict[str, VehicleDirective] = {}
        for vid, ego in self.world.egos.items():
            cand = assignments.get(vid)
            directives[vid] = self._build_vehicle_directive(ego, cand, assignments)

        self.last_directives = directives
        return directives

    def _update_truck_berth_matching(self) -> None:
        """为所有未完成交付的运输车做一对一泊位锁定配对（v1 单泊位直锁，v2/v3 二分瓶颈最小 makespan 配对）。"""
        undelivered_berths = [b for b in self.world.berths.values() if not b.is_delivered and b.anchor is not None]
        free_trucks = [
            vid
            for vid in self.world.truck_ids
            if vid not in self.world.delivered_berth_by_truck and vid in self.world.egos
        ]
        # 清理已交付的旧锁
        for vid in list(self.locked_berth_by_truck.keys()):
            bid = self.locked_berth_by_truck[vid]
            if vid in self.world.delivered_berth_by_truck or (bid in self.world.berths and self.world.berths[bid].is_delivered):
                del self.locked_berth_by_truck[vid]

        if not free_trucks or not undelivered_berths:
            return

        if len(free_trucks) == 1 or len(undelivered_berths) == 1:
            self.locked_berth_by_truck[free_trucks[0]] = undelivered_berths[0].object_id
            return

        # 2x2 (或多卡车 x 多泊位) 最小 makespan 配对；一旦两车均已过路口则固定锁死不再跳变防折返
        all_crossed = all(v in self.world.completed_junction_trucks for v in free_trucks)
        if all_crossed and all(v in self.locked_berth_by_truck for v in free_trucks):
            distinct_targets = {self.locked_berth_by_truck[v] for v in free_trucks}
            if len(distinct_targets) == len(free_trucks):
                return

        cost_mat: list[list[float]] = []
        for vid in free_trucks:
            ego = self.world.egos[vid]
            row: list[float] = []
            for berth in undelivered_berths:
                assert berth.anchor is not None
                eta = self.graph.estimate_eta(
                    "truck",
                    ego.center_xy,
                    ego.pose.yaw,
                    berth.anchor,
                    blocked_roads=self.matrices.effective_blocked_roads,
                    blocked_lanes=self.matrices.effective_blocked_lanes,
                    congestion_penalty_s=self.matrices.congestion_penalty_s,
                )
                if not math.isfinite(eta):
                    eta = dist(ego.center_xy[0], ego.center_xy[1], berth.anchor[0], berth.anchor[1]) / 3.5
                row.append(eta)
            cost_mat.append(row)

        matched = solve_bottleneck_assignment(cost_mat)
        for ti, bi in matched.items():
            self.locked_berth_by_truck[free_trucks[ti]] = undelivered_berths[bi].object_id

    def _is_scan_completed(self) -> bool:
        if (self.world.roadblock is not None and self.world.roadblock.scanned) or self.world.task_state.roadblock_scanned:
            return True
        if self.world.has_roadblock_objective or self.world.roadblock is not None or self.world.task_state.roadblock_active:
            return False
        return True

    def _safe_roadblock_scan_goal(
        self,
        role: str,
        slot_idx: int = 0,
        ego: EgoKinematicState | None = None,
        claimed_pts: Sequence[Point2D] = (),
    ) -> Point2D | None:
        rb = self.world.roadblock
        anchor: Point2D | None = rb.anchor if rb is not None else None
        b_roads = self.matrices.effective_blocked_roads
        b_lanes = self.matrices.effective_blocked_lanes
        from_xy = ego.center_xy if ego is not None else None
        from_yaw = ego.pose.yaw if ego is not None else None

        if anchor is None:
            can_prestage_rb = self.world.task_state.all_signals_verified or (
                self.world.task_state.verified_signal_count >= max(1, self.world.task_state.total_signal_count - 1)
                and self.world.active_signal is not None
                and self.world.active_signal.anchor is not None
            )
            if not (can_prestage_rb and not self._is_scan_completed()):
                return None
            # 双端封闭口外围探测（如实景东口 ob_close_c3/c4 与西口 ob_close_c1/c2）：优先探测远端/靠近必经点 O 的东口，若三信号已齐备且抵近 16m 仍未见路障则立即切另一端！
            if self.world.closure_hint_points:
                mouths = self._extract_closure_mouth_anchors()
                probed_empty: set[int] = getattr(self, "_probed_empty_mouths", set())
                if not hasattr(self, "_probed_empty_mouths"):
                    self._probed_empty_mouths = probed_empty
                if self.world.task_state.all_signals_verified:
                    for m_idx, m_xy in enumerate(mouths):
                        if any(dist(e.center_xy[0], e.center_xy[1], m_xy[0], m_xy[1]) <= 15.5 for e in self.world.egos.values()):
                            probed_empty.add(m_idx)
                active_mouths = [m_xy for idx, m_xy in enumerate(mouths) if idx not in probed_empty] or mouths
                chosen_hint = active_mouths[slot_idx % len(active_mouths)]
                is_prestage = not self.world.task_state.all_signals_verified
                pt_hint = self.graph.find_safe_standoff_point(
                    role,
                    chosen_hint,
                    desired_dist_m=22.0 if is_prestage else 10.5,
                    min_dist_m=15.5 if is_prestage else 4.8,
                    max_dist_m=27.5 if is_prestage else 19.5,
                    blocked_roads=b_roads,
                    blocked_lanes=b_lanes,
                    from_xy=None if is_prestage else from_xy,
                    from_yaw=None if is_prestage else from_yaw,
                )
                if pt_hint is not None:
                    return pt_hint
            if ego is not None:
                return self._next_frontier_patrol_goal(
                    ego,
                    "find_roadblock",
                    claimed_pts=claimed_pts,
                    prefer_warehouse=True,
                )
            return self._patrol_discovery_goal(slot_idx=slot_idx)

        pt = self.graph.find_safe_standoff_point(
            role,
            anchor,
            desired_dist_m=7.2,
            min_dist_m=4.2,
            max_dist_m=8.9,
            blocked_roads=b_roads,
            blocked_lanes=b_lanes,
            from_xy=from_xy,
            from_yaw=from_yaw,
        )
        return pt or anchor

    def _extract_closure_mouth_anchors(self) -> list[Point2D]:
        pts = list(self.world.closure_hint_points)
        if len(pts) <= 1:
            return pts
        cp_o = self.world.checkpoint_o.anchor if (self.world.checkpoint_o and self.world.checkpoint_o.anchor) else None
        mc = self.graph.mutex_center
        if cp_o is not None:
            p_primary = min(pts, key=lambda p: dist(p[0], p[1], cp_o[0], cp_o[1]))
        elif mc is not None:
            # 实景扫码点位于远离中央环岛的东口外 (y=-308.33 vs 西口 y=-275.0)，优先探测远端东口，其次探测近端西口
            p_primary = max(pts, key=lambda p: dist(p[0], p[1], mc[0], mc[1]))
        else:
            p_primary = pts[0]
        p_opposite = max(pts, key=lambda p: dist(p[0], p[1], p_primary[0], p_primary[1]))
        near_p1 = [p for p in pts if dist(p[0], p[1], p_primary[0], p_primary[1]) <= 9.0]
        c1 = (sum(p[0] for p in near_p1) / len(near_p1), sum(p[1] for p in near_p1) / len(near_p1))
        if dist(c1[0], c1[1], p_opposite[0], p_opposite[1]) < 10.0:
            return [c1]
        near_p2 = [p for p in pts if dist(p[0], p[1], p_opposite[0], p_opposite[1]) <= 9.0]
        c2 = (sum(p[0] for p in near_p2) / len(near_p2), sum(p[1] for p in near_p2) / len(near_p2))
        return [c1, c2]

    def _active_truck_lane_ids(self) -> set[str]:
        """提取所有未完成交付运输车当前及前方锁定路由的车道集合，供信号车协观选点与空闲避让使用。"""
        busy: set[str] = set()
        for t_vid in self.world.truck_ids:
            if t_vid in self.world.delivered_berth_by_truck or t_vid not in self.world.egos:
                continue
            t_ego = self.world.egos[t_vid]
            cur_ln = self.graph.find_nearest_lane(t_ego.center_xy[0], t_ego.center_xy[1], t_ego.pose.yaw, role="truck")
            if cur_ln is not None:
                busy.add(cur_ln.lane_id)
            entry = self._locked_routes.get(t_vid)
            if entry is not None and entry[5].ok and len(entry[5].points) >= 2:
                rt = entry[5]
                pr_t = project_onto_path(rt.points, rt.s_table, t_ego.center_xy[0], t_ego.center_xy[1])
                sink_traps = self.graph.sink_trap_lanes_truck
                for lid in rt.lane_ids:
                    if lid == rt.lane_ids[-1] or lid in sink_traps or len(self.graph.adj.get(lid, ())) == 0:
                        busy.add(lid)
                        continue
                    ln_obj = self.graph.lanes.get(lid)
                    if ln_obj is None:
                        continue
                    mid_xy = ln_obj.centerline[len(ln_obj.centerline) // 2]
                    pr_m = project_onto_path(rt.points, rt.s_table, mid_xy[0], mid_xy[1])
                    if -6.0 <= (pr_m.s - pr_t.s) <= 58.0:
                        busy.add(lid)
            elif entry is not None:
                busy.update(entry[5].lane_ids)
        return busy

    def _is_on_dead_end_lane(self, ego: EgoKinematicState) -> bool:
        ln = self.graph.find_nearest_lane(ego.center_xy[0], ego.center_xy[1], ego.pose.yaw, role=ego.role)
        if ln is None:
            return False
        sink_traps = self.graph.sink_trap_lanes_signal if ego.role != "truck" else self.graph.sink_trap_lanes_truck
        if len(self.graph.adj.get(ln.lane_id, ())) > 0 and ln.lane_id not in sink_traps:
            return False
        proj = project_onto_path(ln.centerline, ln.s_table, ego.center_xy[0], ego.center_xy[1])
        d_lat = dist(ego.center_xy[0], ego.center_xy[1], proj.proj_x, proj.proj_y)
        return proj.s >= 0.6 and d_lat <= 0.5 * ln.width + 0.55

    def _is_blocking_any_active_truck(self, s_ego: EgoKinematicState) -> bool:
        """判定信号车当前位置是否挡在某辆未交付运输车的前方路由走廊上。"""
        if self._is_on_dead_end_lane(s_ego):
            return True
        for t_vid in self.world.truck_ids:
            if t_vid in self.world.delivered_berth_by_truck or t_vid not in self.world.egos:
                continue
            t_ego = self.world.egos[t_vid]
            entry = self._locked_routes.get(t_vid)
            if entry is not None and entry[5].ok and len(entry[5].points) >= 2:
                r_pts, r_s = entry[5].points, entry[5].s_table
                pr_t = project_onto_path(r_pts, r_s, t_ego.center_xy[0], t_ego.center_xy[1])
                pr_s = project_onto_path(r_pts, r_s, s_ego.center_xy[0], s_ego.center_xy[1])
                d_lat = dist(s_ego.center_xy[0], s_ego.center_xy[1], pr_s.proj_x, pr_s.proj_y)
                if d_lat <= 3.1 and -2.0 <= (pr_s.s - pr_t.s) <= 52.0:
                    return True
            elif dist(s_ego.center_xy[0], s_ego.center_xy[1], t_ego.center_xy[0], t_ego.center_xy[1]) <= 16.0:
                return True
        return False

    def _safe_berth_co_observe_goal(
        self,
        role: str,
        berth_anchor: Point2D,
        *,
        avoid_points: Sequence[Point2D] = (),
        avoid_lane_ids: set[str] | None = None,
        ego: EgoKinematicState | None = None,
    ) -> Point2D:
        busy_lanes = avoid_lane_ids if avoid_lane_ids is not None else self._active_truck_lane_ids()
        from_xy = ego.center_xy if ego is not None else None
        from_yaw = ego.pose.yaw if ego is not None else None
        # 若信号车当前（或前方平顺刹停点）已处于有效 30m 观测圈安全带 [10.5m, 28.0m] 内且不阻塞任何卡车/死胡同，沿当前车道前方制动距离锚定驻点，绝不把驻点设在车尾后方触发绕城一圈！
        if ego is not None and not self._is_blocking_any_active_truck(ego):
            lock_map: dict[tuple[str, int, int], Point2D] = getattr(self, "_co_obs_hold_lock", {})
            if not hasattr(self, "_co_obs_hold_lock"):
                self._co_obs_hold_lock = lock_map
            b_lock_key = (ego.vehicle_id, int(round(berth_anchor[0])), int(round(berth_anchor[1])))
            cur_ln = self.graph.find_nearest_lane(ego.center_xy[0], ego.center_xy[1], ego.pose.yaw, role=role)
            prev_hold = lock_map.get(b_lock_key)
            if (
                prev_hold is not None
                and cur_ln is not None
                and cur_ln.lane_id not in busy_lanes
                and (10.0 <= dist(prev_hold[0], prev_hold[1], berth_anchor[0], berth_anchor[1]) <= 28.8)
                and not any(dist(prev_hold[0], prev_hold[1], ax, ay) < 9.5 for ax, ay in avoid_points)
            ):
                pr_now = project_onto_path(cur_ln.centerline, cur_ln.s_table, ego.center_xy[0], ego.center_xy[1])
                pr_hold = project_onto_path(cur_ln.centerline, cur_ln.s_table, prev_hold[0], prev_hold[1])
                if dist(ego.center_xy[0], ego.center_xy[1], prev_hold[0], prev_hold[1]) <= 2.4 or pr_hold.s >= pr_now.s - 1.2:
                    return prev_hold
            d_now = dist(ego.center_xy[0], ego.center_xy[1], berth_anchor[0], berth_anchor[1])
            if 10.5 <= d_now <= 28.5 and cur_ln is not None and cur_ln.lane_id not in busy_lanes:
                pr_now = project_onto_path(cur_ln.centerline, cur_ln.s_table, ego.center_xy[0], ego.center_xy[1])
                brake_d = (ego.speed_mps * ego.speed_mps) / (2.0 * 1.85) + (1.2 if ego.speed_mps > 0.6 else 0.0)
                s_hold = min(cur_ln.length_m - 1.0, pr_now.s + brake_d)
                hx, hy, _ = point_at_arc_length(cur_ln.centerline, cur_ln.s_table, max(0.0, s_hold))
                if (10.0 <= dist(hx, hy, berth_anchor[0], berth_anchor[1]) <= 28.8) and not any(
                    dist(hx, hy, ax, ay) < 9.5 for ax, ay in avoid_points
                ):
                    lock_map[b_lock_key] = (hx, hy)
                    return (hx, hy)
                if ego.speed_mps <= 1.8 and not any(
                    dist(ego.center_xy[0], ego.center_xy[1], ax, ay) < 9.5 for ax, ay in avoid_points
                ):
                    lock_map[b_lock_key] = ego.center_xy
                    return ego.center_xy
        # 严格控制在 [11.5m, 28.4m]（贴近 19.5m，兼容对侧 27.2m 双向主干道非阻塞驻点）并按有向图 ETA 就近选道，杜绝绕全图 1.4km 导致观测窗口过期！
        pt = self.graph.find_safe_standoff_point(
            role,
            berth_anchor,
            desired_dist_m=19.5,
            min_dist_m=11.5,
            max_dist_m=28.4,
            blocked_roads=self.matrices.effective_blocked_roads,
            blocked_lanes=self.matrices.effective_blocked_lanes,
            avoid_points=avoid_points,
            avoid_radius_m=9.5,
            avoid_lane_ids=busy_lanes,
            from_xy=from_xy,
            from_yaw=from_yaw,
        )
        if pt is None:
            pt = self.graph.find_safe_standoff_point(
                role,
                berth_anchor,
                desired_dist_m=21.0,
                min_dist_m=8.0,
                max_dist_m=28.8,
                blocked_roads=self.matrices.effective_blocked_roads,
                blocked_lanes=self.matrices.effective_blocked_lanes,
                avoid_points=avoid_points,
                avoid_radius_m=7.5,
                from_xy=from_xy,
                from_yaw=from_yaw,
            )
        return pt or berth_anchor

    def _ensure_patrol_grid(self) -> None:
        if not self.graph.lanes:
            return
        b_roads = frozenset(self.matrices.effective_blocked_roads)
        b_lanes = frozenset(self.matrices.effective_blocked_lanes)
        grid_sig = (b_roads, b_lanes)
        if self._patrol_nodes and getattr(self, "_patrol_grid_sig", None) == grid_sig:
            return
        self._patrol_grid_sig = grid_sig
        self._patrol_nodes.clear()
        self._patrol_node_lanes.clear()
        if len(self.graph.lanes) >= 150:
            self._node_visited_at_s.clear()

        tour = self.graph.build_30m_coverage_tour("signal", blocked_roads=b_roads, blocked_lanes=b_lanes)
        if not tour:
            tour = self.graph.build_30m_coverage_tour("truck", blocked_roads=b_roads, blocked_lanes=b_lanes)
        for pt in tour:
            ln = self.graph.find_nearest_lane(pt[0], pt[1], None, role="signal", blocked_roads=b_roads, blocked_lanes=b_lanes)
            if ln is None:
                ln = self.graph.find_nearest_lane(pt[0], pt[1], None, role="truck", blocked_roads=b_roads, blocked_lanes=b_lanes)
            if ln is not None:
                self._patrol_nodes.append(pt)
                self._patrol_node_lanes.append(ln.lane_id)
        if len(self.graph.lanes) >= 150:
            visit_r = 18.5
            for idx, (nx, ny) in enumerate(self._patrol_nodes):
                best_ts = -1e6
                for vx, vy, vts in self._visited_patrol_coords:
                    if vts > best_ts and dist(nx, ny, vx, vy) <= visit_r:
                        best_ts = vts
                if best_ts > -1e5:
                    self._node_visited_at_s[idx] = best_ts

    def _update_exploration_coverage(self) -> None:
        self._ensure_patrol_grid()
        if not self._patrol_nodes:
            return
        is_large_522 = len(self.graph.lanes) >= 150
        sig_stage = (
            (1 if self.world.task_state.all_signals_verified else 0)
            if is_large_522
            else self.world.task_state.verified_signal_count
        )
        stage = (
            sig_stage,
            1 if self._is_scan_completed() else 0,
            0 if is_large_522 else len(self.world.berths),
        )
        if stage != self._last_explore_stage:
            self._last_explore_stage = stage
            self._explore_epoch_s = self.world.sim_time_s
            self._locked_frontier_by_vid.clear()

        now_s = self.world.sim_time_s
        visit_r = 18.5 if is_large_522 else 24.5
        for ego in self.world.egos.values():
            ex, ey = ego.center_xy
            if not self._visited_patrol_coords or all(
                dist(ex, ey, vx, vy) > 6.0 or (now_s - vts) > 2.0
                for vx, vy, vts in self._visited_patrol_coords[-8:]
            ):
                self._visited_patrol_coords.append((ex, ey, now_s))
            for idx, (nx, ny) in enumerate(self._patrol_nodes):
                if dist(ex, ey, nx, ny) <= visit_r:
                    self._node_visited_at_s[idx] = now_s
                    if is_large_522:
                        self._last_patrol_idx_by_vid[ego.vehicle_id] = idx

    def _next_frontier_patrol_goal(
        self,
        ego: EgoKinematicState,
        purpose_key: str,
        *,
        claimed_pts: Sequence[Point2D] = (),
        prefer_warehouse: bool = False,
        arterial_only: bool = False,
    ) -> Point2D | None:
        """为 lv0 未知坐标目标（信号 A/B/C、动态路障或待公开泊位）分配带滞回锁的多车不重叠 30m 覆盖前沿路点。"""
        self._ensure_patrol_grid()
        if not self._patrol_nodes:
            return None

        b_roads = self.matrices.effective_blocked_roads
        b_lanes = self.matrices.effective_blocked_lanes
        now_s = self.world.sim_time_s
        forbid_mutex = (ego.role != "truck") or (self.world.task_state.intersection_owner != ego.vehicle_id)
        eff_role = "signal" if forbid_mutex else ego.role
        ego_ln = self.graph.find_nearest_lane(
            ego.center_xy[0],
            ego.center_xy[1],
            ego.pose.yaw,
            role=eff_role,
            blocked_roads=b_roads,
            blocked_lanes=b_lanes,
        )
        mc = self.graph.mutex_center
        plaza_scc = (
            self.graph.get_truck_plaza_scc(b_roads, b_lanes)
            if (arterial_only and len(self.graph.lanes) >= 150)
            else set()
        )
        valid_indices = [
            i
            for i, lid in enumerate(self._patrol_node_lanes)
            if lid in self.graph.lanes
            and self.graph.lanes[lid].road_id not in b_roads
            and lid not in b_lanes
            and not (forbid_mutex and self.graph.lanes[lid].touches_central_mutex)
            and (
                not arterial_only
                or (
                    self.graph.lanes[lid].length_m >= 24.0
                    and self.graph.lanes[lid].min_curve_radius_m >= 12.5
                    and (not plaza_scc or lid in plaza_scc)
                )
            )
            and self._unreachable_goals_by_vid.get(
                (ego.vehicle_id, int(round(self._patrol_nodes[i][0])), int(round(self._patrol_nodes[i][1]))),
                -1.0,
            )
            <= now_s
            and (
                ego_ln is None
                or self.graph.is_lane_reachable(
                    ego.role,
                    ego_ln.lane_id,
                    lid,
                    blocked_roads=b_roads,
                    blocked_lanes=b_lanes,
                    forbid_central_mutex=forbid_mutex,
                )
            )
        ]
        if not valid_indices:
            valid_indices = [
                i
                for i, lid in enumerate(self._patrol_node_lanes)
                if lid in self.graph.lanes
                and self.graph.lanes[lid].road_id not in b_roads
                and lid not in b_lanes
                and not (forbid_mutex and self.graph.lanes[lid].touches_central_mutex)
            ]
        if not valid_indices:
            return None

        is_large_522_f = len(self.graph.lanes) >= 150
        reach_tol_m = 18.0 if is_large_522_f else 10.0
        lock_ttl_s = 110.0 if is_large_522_f else 32.0
        lock_key = (ego.vehicle_id, purpose_key)
        locked = self._locked_frontier_by_vid.get(lock_key)
        if locked is not None:
            l_idx, l_since = locked
            if (
                l_idx in valid_indices
                and (now_s - l_since) <= lock_ttl_s
                and (not is_large_522_f or ego.stalled_duration_s < 7.5)
                and self._node_visited_at_s.get(l_idx, -1e6) < self._explore_epoch_s
                and dist(ego.center_xy[0], ego.center_xy[1], self._patrol_nodes[l_idx][0], self._patrol_nodes[l_idx][1]) > reach_tol_m
            ):
                return self._patrol_nodes[l_idx]

        unvisited = [i for i in valid_indices if self._node_visited_at_s.get(i, -1e6) < self._explore_epoch_s]
        if not unvisited:
            self._explore_epoch_s = now_s
            unvisited = valid_indices

        mc = self.graph.mutex_center
        spawns = list(self.world.spawn_positions.values()) or [e.center_xy for e in self.world.egos.values()]
        ux, uy, ref_x, ref_y = 0.0, 0.0, 0.0, 0.0
        if prefer_warehouse and mc is not None and spawns:
            sx = sum(p[0] for p in spawns) / len(spawns)
            sy = sum(p[1] for p in spawns) / len(spawns)
            dx, dy = mc[0] - sx, mc[1] - sy
            norm = math.hypot(dx, dy)
            if norm > 5.0:
                ux, uy = dx / norm, dy / norm
            ref_x, ref_y = mc

        is_large_map = len(self.graph.lanes) >= 150
        other_explorers = [
            (o_ego.center_xy, o_ego.role)
            for oid, o_ego in self.world.egos.items()
            if oid != ego.vehicle_id
            and oid not in self.world.delivered_berth_by_truck
            and not (o_ego.role == "truck" and abs(o_ego.speed_mps) < 0.35)
        ]

        best_idx = unvisited[0]
        best_cost = float("inf")
        n_total_tour = max(1, len(self._patrol_nodes))
        prev_tour_idx = self._last_patrol_idx_by_vid.get(ego.vehicle_id)

        for idx in unvisited:
            px, py = self._patrol_nodes[idx]
            d_self = dist(ego.center_xy[0], ego.center_xy[1], px, py)
            if d_self < reach_tol_m and len(unvisited) > 1:
                continue
            eta_s = self.graph.estimate_eta(
                ego.role,
                ego.center_xy,
                ego.pose.yaw,
                (px, py),
                blocked_roads=b_roads,
                blocked_lanes=b_lanes,
                forbid_central_mutex=forbid_mutex,
            )
            if not math.isfinite(eta_s):
                continue
            claim_pen = 0.0
            if claimed_pts:
                repulse_r = 95.0 if prefer_warehouse else 165.0
                min_dc = min(dist(px, py, cx, cy) for cx, cy in claimed_pts)
                if min_dc < repulse_r:
                    claim_pen += (repulse_r - min_dc) * (0.45 if prefer_warehouse else 0.85)
            if other_explorers and not prefer_warehouse:
                in_truck_inner_box = mc is None or (abs(px - mc[0]) <= 90.0 and abs(py - mc[1]) <= 112.0)
                eff_others = [
                    oxy
                    for oxy, orole in other_explorers
                    if not (is_large_map and orole == "truck" and not in_truck_inner_box)
                ]
                if eff_others:
                    min_do = min(dist(px, py, ox, oy) for ox, oy in eff_others)
                    # Voronoi 多车空间分片排斥（522 道路大图内圈卡车绝不排斥外环信号点，防止外环东区饥饿！）
                    if min_do < d_self + 18.0:
                        claim_pen += (d_self + 18.0 - min_do) * 0.52

            # 有向 Or-opt 回路连续性偏置（522 道路大图严格顺应 Or-opt 有向 TSP 回路减少跨区折返）
            tour_order_pen = 0.0
            if is_large_522_f and prev_tour_idx is not None and n_total_tour >= 6:
                cyc_step = (idx - prev_tour_idx) % n_total_tour
                if cyc_step > 0:
                    tour_order_pen = min(26.0, (cyc_step - 1) * 1.35)
            elif is_large_map and prev_tour_idx is not None and n_total_tour >= 6:
                cyc_step = (idx - prev_tour_idx) % n_total_tour
                if cyc_step > 0:
                    tour_order_pen = min(9.5, (cyc_step - 1) * 0.35)

            wh_bonus = ((px - ref_x) * ux + (py - ref_y) * uy) * 0.24 if prefer_warehouse else 0.0
            cost = eta_s + claim_pen + tour_order_pen - wh_bonus
            if cost < best_cost:
                best_cost = cost
                best_idx = idx

        self._locked_frontier_by_vid[lock_key] = (best_idx, now_s)
        if not is_large_522_f:
            self._last_patrol_idx_by_vid[ego.vehicle_id] = best_idx
        return self._patrol_nodes[best_idx]

    def _patrol_discovery_goal(self, slot_idx: int = 0) -> Point2D | None:
        """当平台处于‘指定泊位待公开’或待扫描目标尚未进入 30m 视野时，按‘出生区 -> 中央环岛 -> 对侧仓区’向量自适应生成巡检点（零坐标系方向假设）！"""
        b_roads = self.matrices.effective_blocked_roads
        b_lanes = self.matrices.effective_blocked_lanes
        tour = self.graph.build_30m_coverage_tour("signal", blocked_roads=b_roads, blocked_lanes=b_lanes)
        cands: list[Point2D] = list(tour)
        if not cands:
            sink_traps = self.graph.sink_trap_lanes_signal
            for ln in self.graph.lanes.values():
                if ln.touches_central_mutex or ln.road_id in b_roads or ln.lane_id in b_lanes:
                    continue
                if len(self.graph.adj.get(ln.lane_id, ())) == 0 or ln.lane_id in sink_traps:
                    continue
                cands.append(ln.centerline[len(ln.centerline) // 2])
        if not cands:
            return None

        mc = self.graph.mutex_center
        spawns = list(self.world.spawn_positions.values()) or [e.center_xy for e in self.world.egos.values()]
        ux, uy = 1.0, 0.0
        ref_x, ref_y = 0.0, 0.0
        if mc is not None and spawns:
            sx = sum(p[0] for p in spawns) / len(spawns)
            sy = sum(p[1] for p in spawns) / len(spawns)
            dx, dy = mc[0] - sx, mc[1] - sy
            norm = math.hypot(dx, dy)
            if norm > 5.0:
                ux, uy = dx / norm, dy / norm
            ref_x, ref_y = mc
        cands.sort(key=lambda p: (p[0] - ref_x) * ux + (p[1] - ref_y) * uy, reverse=True)

        waypoints: list[Point2D] = []
        pool_limit = max(36, len(cands) // 2)
        for pt in cands[:pool_limit]:
            if mc is not None and dist(pt[0], pt[1], mc[0], mc[1]) < self.graph.mutex_radius_m + 8.0:
                continue
            if all(dist(pt[0], pt[1], wp[0], wp[1]) >= 28.0 for wp in waypoints):
                waypoints.append(pt)
            if len(waypoints) >= 6:
                break
        if not waypoints:
            return cands[0]
        bucket = (int(self.world.sim_time_s // 18.0) + slot_idx) % len(waypoints)
        return waypoints[bucket]

    def _safe_off_branch_retreat_goal(self, ego: EgoKinematicState) -> Point2D | None:
        """当信号车处于死胡同泊位支线或挡在运输车前方路由上时，主动驶向最近的非卡车贯通车道腾出走廊！"""
        avoid = [b.anchor for b in self.world.berths.values() if b.anchor is not None]
        busy_lanes = self._active_truck_lane_ids()
        sink_traps = self.graph.sink_trap_lanes_signal if ego.role != "truck" else self.graph.sink_trap_lanes_truck
        ego_ln = self.graph.find_nearest_lane(ego.center_xy[0], ego.center_xy[1], ego.pose.yaw, role=ego.role)
        best_pt: Point2D | None = None
        best_score = float("inf")
        for ln in self.graph.lanes.values():
            if ln.touches_central_mutex:
                continue
            if ln.road_id in self.matrices.effective_blocked_roads or ln.lane_id in self.matrices.effective_blocked_lanes:
                continue
            if len(self.graph.adj.get(ln.lane_id, ())) == 0 or ln.lane_id in sink_traps:
                continue
            if ego_ln is not None and not self.graph.is_lane_reachable(
                ego.role,
                ego_ln.lane_id,
                ln.lane_id,
                blocked_roads=self.matrices.effective_blocked_roads,
                blocked_lanes=self.matrices.effective_blocked_lanes,
            ):
                continue
            mid_pt = ln.centerline[len(ln.centerline) // 2]
            if any(dist(mid_pt[0], mid_pt[1], ax, ay) < 18.0 for ax, ay in avoid):
                continue
            if self.graph.mutex_center is not None and dist(
                mid_pt[0], mid_pt[1], self.graph.mutex_center[0], self.graph.mutex_center[1]
            ) < 18.0:
                continue
            d_self = dist(ego.center_xy[0], ego.center_xy[1], mid_pt[0], mid_pt[1])
            if d_self < 6.0:
                continue
            score = d_self + (45.0 if ln.lane_id in busy_lanes else 0.0)
            if score < best_score:
                best_score = score
                best_pt = mid_pt
        return best_pt

    def _select_best_inbound_arm_for_truck(self, ego: EgoKinematicState) -> NormalizedJunctionArm | None:
        arms = self.world.static_data.junction_arms
        if not arms:
            return None
        if ego.vehicle_id in self.matrices.locked_junction_arm_by_truck:
            return self.matrices.locked_junction_arm_by_truck[ego.vehicle_id]

        # 若该卡车已配对东侧泊位（D/E），优先选向东驶出的入口臂（如西进口 W -> 东出口 E），否则选 ETA 最短的合法入口臂
        berth_id = self.locked_berth_by_truck.get(ego.vehicle_id, "")
        berth_anchor = self.world.berths[berth_id].anchor if berth_id in self.world.berths else None

        best_arm: NormalizedJunctionArm | None = None
        best_cost = float("inf")
        other_locked_arm_keys = {
            (a.arm, a.inbound_lane_id)
            for oid, a in self.matrices.locked_junction_arm_by_truck.items()
            if oid != ego.vehicle_id and oid not in self.world.completed_junction_trucks
        }
        for arm in arms:
            sl_c = arm.stop_line_center
            if sl_c is None:
                continue
            c_in = self.graph.estimate_eta(
                "truck",
                ego.center_xy,
                ego.pose.yaw,
                sl_c,
                blocked_roads=self.matrices.effective_blocked_roads,
                blocked_lanes=self.matrices.effective_blocked_lanes,
            )
            if not math.isfinite(c_in):
                c_in = dist(ego.center_xy[0], ego.center_xy[1], sl_c[0], sl_c[1]) / 4.0 + 30.0
            c_out = 0.0
            if berth_anchor is not None and arm.exit_lane_id in self.graph.lanes:
                ex_pt = self.graph.lanes[arm.exit_lane_id].centerline[-1]
                c_out = self.graph.estimate_eta(
                    "truck",
                    ex_pt,
                    None,
                    berth_anchor,
                    blocked_roads=self.matrices.effective_blocked_roads,
                    blocked_lanes=self.matrices.effective_blocked_lanes,
                )
                if not math.isfinite(c_out):
                    c_out = dist(ex_pt[0], ex_pt[1], berth_anchor[0], berth_anchor[1]) / 4.0
            # 多卡车并行分流：若另一辆未过环岛卡车已锁定该入口臂（或距该入口臂明显更近），施加软排队惩罚引导本车走相邻空闲进口臂
            busy_arm_pen = 0.0
            if len(arms) >= 2:
                if (arm.arm, arm.inbound_lane_id) in other_locked_arm_keys:
                    busy_arm_pen = 13.5
                else:
                    d_me = dist(ego.center_xy[0], ego.center_xy[1], sl_c[0], sl_c[1])
                    for oid in self.world.truck_ids:
                        if oid == ego.vehicle_id or oid in self.world.completed_junction_trucks or oid not in self.world.egos:
                            continue
                        o_ego = self.world.egos[oid]
                        if dist(o_ego.center_xy[0], o_ego.center_xy[1], sl_c[0], sl_c[1]) + 8.0 < d_me:
                            busy_arm_pen = 10.5
                            break
            total = c_in + 0.45 * c_out + busy_arm_pen
            if total < best_cost:
                best_cost = total
                best_arm = arm
        return best_arm

    def _assign_safe_v1(self) -> dict[str, CandidateTask]:
        """保底 v1（1 运输 + 1 信号，700 分）确定性安全编排：信号车专职外围信号/扫描/远端协观后避让驻停，卡车稳步过路口与交付。"""
        out: dict[str, CandidateTask] = {}
        trucks = [self.world.egos[v] for v in self.world.truck_ids if v in self.world.egos]
        signals = [self.world.egos[v] for v in self.world.signal_car_ids if v in self.world.egos]
        active_sig = self.world.active_signal
        rb = self.world.roadblock
        scan_done = self._is_scan_completed()
        claimed_frontiers: list[Point2D] = []

        # 1) 信号车分工：开放信号（含 lv0 全图盲区主动前沿巡检）-> 路障扫描 -> 必经点 O -> 泊位外围协观/待公开仓区巡检 -> 安全驻停让道
        for s_ego in signals:
            assigned: CandidateTask | None = None
            if active_sig is not None:
                if active_sig.anchor is not None:
                    d_sig_car = dist(s_ego.center_xy[0], s_ego.center_xy[1], active_sig.anchor[0], active_sig.anchor[1])
                    truck_much_closer = (len(self.graph.lanes) < 150) and any(
                        dist(t.center_xy[0], t.center_xy[1], active_sig.anchor[0], active_sig.anchor[1]) <= 26.0
                        and dist(t.center_xy[0], t.center_xy[1], active_sig.anchor[0], active_sig.anchor[1]) + 14.0 < d_sig_car
                        for t in trucks
                    )
                    if not truck_much_closer or s_ego.stalled_duration_s < self.cfg.stall_reassign_timeout_s:
                        assigned = CandidateTask(
                            task_id=f"sig_{active_sig.object_id}",
                            kind="SIGNAL_ACTIVE",
                            target_object_id=active_sig.object_id,
                            goal_xy=active_sig.anchor,
                            allowed_roles=("signal", "truck"),
                        )
                else:
                    patrol_pt = self._next_frontier_patrol_goal(
                        s_ego,
                        f"find_sig_{active_sig.object_id}",
                        claimed_pts=claimed_frontiers,
                    )
                    if patrol_pt is not None:
                        claimed_frontiers.append(patrol_pt)
                        assigned = CandidateTask(
                            task_id=f"explore_sig_{active_sig.object_id}_{s_ego.vehicle_id}",
                            kind="SIGNAL_ACTIVE",
                            target_object_id=active_sig.object_id,
                            goal_xy=patrol_pt,
                            allowed_roles=("signal", "truck"),
                        )

            if assigned is None and (not scan_done):
                rb_goal = self._safe_roadblock_scan_goal("signal", slot_idx=0, ego=s_ego, claimed_pts=claimed_frontiers)
                if rb_goal is not None:
                    claimed_frontiers.append(rb_goal)
                    assigned = CandidateTask(
                        task_id="scan_rb",
                        kind="SCAN_RB",
                        target_object_id=rb.object_id if rb is not None else "roadblock_pending",
                        goal_xy=rb_goal,
                        allowed_roles=("signal", "truck"),
                    )

            # 必经点 O（实测 v1 同样包含必经点 O！在封路扫描完成后沿绕行通道稳拿 300 分，杜绝误穿封闭区）
            cp_o = self.world.checkpoint_o
            if assigned is None and scan_done and cp_o is not None and (not cp_o.completed) and cp_o.anchor is not None:
                assigned = CandidateTask(
                    task_id="checkpoint_o",
                    kind="CHECKPOINT_O",
                    target_object_id=cp_o.object_id,
                    goal_xy=cp_o.anchor,
                    allowed_roles=("signal", "truck"),
                )

            if assigned is None:
                # v1 单泊位协同观测：信号车在外围非阻塞贯通道 19.5m 驻点持续保鲜观测凭证；若‘指定泊位待公开’则前沿遍历仓区发现泊位！
                for bid, berth in self.world.berths.items():
                    if not berth.is_delivered and not berth.is_exact:
                        if berth.anchor is None:
                            disc_pt = self._next_frontier_patrol_goal(
                                s_ego,
                                f"discover_berth_{bid}",
                                claimed_pts=claimed_frontiers,
                                prefer_warehouse=True,
                            ) or self._patrol_discovery_goal(0)
                            if disc_pt is not None:
                                claimed_frontiers.append(disc_pt)
                                assigned = CandidateTask(
                                    task_id=f"discover_{bid}_{s_ego.vehicle_id}",
                                    kind="CO_OBS_BERTH",
                                    target_object_id=bid,
                                    goal_xy=disc_pt,
                                    allowed_roles=("signal",),
                                )
                                break
                            continue
                        if self._is_on_dead_end_lane(s_ego):
                            retreat = self._safe_off_branch_retreat_goal(s_ego)
                            if retreat is not None:
                                assigned = CandidateTask(
                                    task_id=f"retreat_{bid}",
                                    kind="CO_OBS_BERTH",
                                    target_object_id=bid,
                                    goal_xy=retreat,
                                    allowed_roles=("signal",),
                                )
                                break
                        obs_goal = self._safe_berth_co_observe_goal("signal", berth.anchor, ego=s_ego)
                        assigned = CandidateTask(
                            task_id=f"co_obs_{bid}",
                            kind="CO_OBS_BERTH",
                            target_object_id=bid,
                            goal_xy=obs_goal,
                            allowed_roles=("signal",),
                        )
                        break

                if assigned is None and len(self.world.berths) < max(1, self.world.expected_berth_count):
                    disc_pt = self._next_frontier_patrol_goal(
                        s_ego,
                        "discover_pending_berth",
                        claimed_pts=claimed_frontiers,
                        prefer_warehouse=True,
                    ) or self._patrol_discovery_goal(0)
                    if disc_pt is not None:
                        claimed_frontiers.append(disc_pt)
                        assigned = CandidateTask(
                            task_id=f"discover_pending_berth_{s_ego.vehicle_id}",
                            kind="CO_OBS_BERTH",
                            target_object_id="",
                            goal_xy=disc_pt,
                            allowed_roles=("signal",),
                        )

            # 若所有信号/扫描/协观均已完成（如 Berth_D 已 exact），确保信号车绝不停在运输车前方路由上挡道
            if assigned is None and self._is_blocking_any_active_truck(s_ego):
                retreat = self._safe_off_branch_retreat_goal(s_ego)
                if retreat is not None:
                    assigned = CandidateTask(
                        task_id=f"clear_corridor_{s_ego.vehicle_id}",
                        kind="CO_OBS_BERTH",
                        target_object_id="",
                        goal_xy=retreat,
                        allowed_roles=("signal",),
                    )

            if assigned is not None:
                out[s_ego.vehicle_id] = assigned

        # 2) 运输车分工：顺路近距信号/盲区协同搜索 -> 路口线前待命/互斥通过 -> 泊位精确停靠交付（若待公开则过岛后协同巡检仓区）
        for t_ego in trucks:
            vid = t_ego.vehicle_id
            cp_o_trk = self.world.checkpoint_o
            sig_reachable_o = any(
                t.kind == "CHECKPOINT_O"
                and s_vid in self.world.egos
                and self.world.egos[s_vid].stalled_duration_s < 12.0
                for s_vid, t in out.items()
            )
            if vid in self.world.delivered_berth_by_truck:
                if (
                    scan_done
                    and cp_o_trk is not None
                    and (not cp_o_trk.completed)
                    and cp_o_trk.anchor is not None
                    and not sig_reachable_o
                ):
                    out[vid] = CandidateTask(
                        task_id="checkpoint_o",
                        kind="CHECKPOINT_O",
                        target_object_id=cp_o_trk.object_id,
                        goal_xy=cp_o_trk.anchor,
                        allowed_roles=("truck", "signal"),
                    )
                continue

            if active_sig is not None:
                if active_sig.anchor is not None:
                    d_sig = dist(t_ego.center_xy[0], t_ego.center_xy[1], active_sig.anchor[0], active_sig.anchor[1])
                    d_sig_car = min(
                        (dist(s.center_xy[0], s.center_xy[1], active_sig.anchor[0], active_sig.anchor[1]) for s in signals),
                        default=999.0,
                    )
                    no_signal_car = len(signals) == 0 or all(
                        s.stalled_duration_s >= self.cfg.stall_reassign_timeout_s for s in signals
                    )
                    on_outer_tjunc_rim = (
                        len(self.graph.lanes) >= 150
                        and not no_signal_car
                        and d_sig > 10.0
                    )
                    if (not on_outer_tjunc_rim) and (
                        d_sig <= 9.0 or (d_sig <= 26.0 and d_sig + 14.0 < d_sig_car) or no_signal_car
                    ):
                        out[vid] = CandidateTask(
                            task_id=f"sig_{active_sig.object_id}",
                            kind="SIGNAL_ACTIVE",
                            target_object_id=active_sig.object_id,
                            goal_xy=active_sig.anchor,
                        )
                        continue
                    # 522 道路大图上卡车直赴中央环岛停止线零压线预占位待命（扫码完 0s 空窗过岛），信号车独享无干扰高速巡检！
                    early_preposition_cap = 0 if len(self.graph.lanes) >= 150 else 3
                    has_blind_upcoming = any((not s.verified) and s.anchor is None for s in self.world.upcoming_signals)
                    if has_blind_upcoming and self.world.task_state.verified_signal_count < early_preposition_cap:
                        patrol_pt = self._next_frontier_patrol_goal(
                            t_ego,
                            f"pre_find_sig_{active_sig.object_id}",
                            claimed_pts=claimed_frontiers,
                            arterial_only=(len(signals) > 0 and len(self.graph.lanes) >= 150),
                        )
                        if patrol_pt is not None:
                            claimed_frontiers.append(patrol_pt)
                            out[vid] = CandidateTask(
                                task_id=f"pre_explore_sig_{active_sig.object_id}_{vid}",
                                kind="SIGNAL_ACTIVE",
                                target_object_id=active_sig.object_id,
                                goal_xy=patrol_pt,
                            )
                            continue
                else:
                    # 522 道路大图上有健康信号车在线时，卡车直接赴中央环岛进口停止线零压线预占位待命！
                    has_healthy_sig_car = len(signals) > 0 and any(
                        s.stalled_duration_s < self.cfg.stall_reassign_timeout_s for s in signals
                    )
                    early_preposition_cap = 0 if len(self.graph.lanes) >= 150 else 3
                    if (not has_healthy_sig_car) or self.world.task_state.verified_signal_count < early_preposition_cap:
                        patrol_pt = self._next_frontier_patrol_goal(
                            t_ego,
                            f"find_sig_{active_sig.object_id}",
                            claimed_pts=claimed_frontiers,
                            arterial_only=(has_healthy_sig_car and len(self.graph.lanes) >= 150),
                        )
                        if patrol_pt is not None:
                            claimed_frontiers.append(patrol_pt)
                            out[vid] = CandidateTask(
                                task_id=f"explore_sig_{active_sig.object_id}_{vid}",
                                kind="SIGNAL_ACTIVE",
                                target_object_id=active_sig.object_id,
                                goal_xy=patrol_pt,
                            )
                            continue

            if (not scan_done) and len(signals) == 0:
                rb_goal = self._safe_roadblock_scan_goal("truck", slot_idx=1, ego=t_ego, claimed_pts=claimed_frontiers)
                if rb_goal is not None:
                    out[vid] = CandidateTask(
                        task_id="scan_rb",
                        kind="SCAN_RB",
                        target_object_id=rb.object_id if rb is not None else "roadblock_pending",
                        goal_xy=rb_goal,
                    )
                    continue

            if vid not in self.world.completed_junction_trucks:
                arm = self._select_best_inbound_arm_for_truck(t_ego)
                goal_xy = self._junction_goal_for_truck(t_ego, arm)
                if goal_xy is not None:
                    out[vid] = CandidateTask(
                        task_id=f"junction_{vid}",
                        kind="JUNCTION_CROSS",
                        target_object_id=self.world.intersection_id,
                        goal_xy=goal_xy,
                        allowed_roles=("truck",),
                        exclusive_vehicle_id=vid,
                    )
                    continue

            # 若无信号车或信号车在封闭口死胡同正向不可达且必经点 O 尚未完成，卡车过完环岛顺路拿下必经点 O
            cp_o = self.world.checkpoint_o
            if scan_done and cp_o is not None and (not cp_o.completed) and cp_o.anchor is not None:
                if not sig_reachable_o:
                    out[vid] = CandidateTask(
                        task_id="checkpoint_o",
                        kind="CHECKPOINT_O",
                        target_object_id=cp_o.object_id,
                        goal_xy=cp_o.anchor,
                        allowed_roles=("truck", "signal"),
                    )
                    continue

            bid = self.locked_berth_by_truck.get(vid, "")
            if bid and bid in self.world.berths and self.world.berths[bid].anchor is not None:
                berth = self.world.berths[bid]
                assert berth.anchor is not None
                out[vid] = CandidateTask(
                    task_id=f"deliver_{bid}",
                    kind="BERTH_DELIVER",
                    target_object_id=bid,
                    goal_xy=berth.anchor,
                    allowed_roles=("truck",),
                    exclusive_vehicle_id=vid,
                )
            elif vid in self.world.completed_junction_trucks:
                has_healthy_sig_car = len(signals) > 0 and any(
                    s.stalled_duration_s < self.cfg.stall_reassign_timeout_s for s in signals
                )
                if len(self.graph.lanes) < 150 or not has_healthy_sig_car:
                    # 已完成环岛通行但目标泊位仍处于‘指定泊位待公开’：与信号车分区遍历仓区加速触发泊位公开与第二份观测！
                    disc_pt = self._next_frontier_patrol_goal(
                        t_ego,
                        "discover_pending_berth_truck",
                        claimed_pts=claimed_frontiers,
                        prefer_warehouse=True,
                    )
                    if disc_pt is not None:
                        claimed_frontiers.append(disc_pt)
                        out[vid] = CandidateTask(
                            task_id=f"discover_pending_berth_{vid}",
                            kind="CO_OBS_BERTH",
                            target_object_id=bid,
                            goal_xy=disc_pt,
                            allowed_roles=("truck",),
                            exclusive_vehicle_id=vid,
                        )

        return out

    def _assign_sprint_v23(self) -> dict[str, CandidateTask]:
        """冲刺 v2/v3（2 运输 + 2/3 信号，1300 分 + 时间分）在线矩阵瓶颈指派流水线。"""
        candidates: list[CandidateTask] = []
        active_sig = self.world.active_signal
        upcoming_sigs = self.world.upcoming_signals
        rb = self.world.roadblock
        scan_done = self._is_scan_completed()

        # 1) 信息链与辅助解锁候选任务：前期 lv0 盲扫阶段采用「1 预占位卡车 + 其余探索卡车 + 全体信号车」流水线重叠：
        # 距环岛最近的 1 辆卡车提前到停止线待命实现扫码完 0s 空窗过岛，其余卡车与信号车四象限分片扫街！
        info_roles: tuple[str, ...] = ("signal",) if len(self.world.signal_car_ids) >= 2 else ("signal", "truck")
        sprint_claimed_frontiers: list[Point2D] = []
        free_pre_junction_trucks = [
            self.world.egos[v]
            for v in self.world.truck_ids
            if v in self.world.egos
            and v not in self.world.delivered_berth_by_truck
            and v not in self.world.completed_junction_trucks
        ]
        staging_truck_id: str = getattr(self, "_locked_staging_truck_id", "")
        free_pre_ids = {te.vehicle_id for te in free_pre_junction_trucks}
        if staging_truck_id not in free_pre_ids:
            staging_truck_id = ""
        if not staging_truck_id and len(free_pre_junction_trucks) >= 2:
            mc_ref = self.graph.mutex_center or (0.0, 0.0)
            staging_truck_id = min(
                free_pre_junction_trucks,
                key=lambda te: self.graph.estimate_eta(
                    "truck",
                    te.center_xy,
                    te.pose.yaw,
                    mc_ref,
                    blocked_roads=self.matrices.effective_blocked_roads,
                    blocked_lanes=self.matrices.effective_blocked_lanes,
                ),
            ).vehicle_id
            self._locked_staging_truck_id = staging_truck_id
        elif len(free_pre_junction_trucks) < 2:
            staging_truck_id = ""
        scout_truck_pool = [te for te in free_pre_junction_trucks if te.vehicle_id != staging_truck_id]

        if active_sig is not None:
            if active_sig.anchor is not None:
                sprint_claimed_frontiers.append(active_sig.anchor)
                candidates.append(
                    CandidateTask(
                        task_id=f"sig_active_{active_sig.object_id}",
                        kind="SIGNAL_ACTIVE",
                        target_object_id=active_sig.object_id,
                        goal_xy=active_sig.anchor,
                        allowed_roles=("signal", "truck"),
                        preferred_role="signal",
                        priority_bonus_s=18.0,
                    )
                )
            else:
                sig_egos = [self.world.egos[v] for v in self.world.signal_car_ids if v in self.world.egos]
                sweep_cap = (
                    max(1, self.world.task_state.total_signal_count - 1)
                    if len(self.graph.lanes) >= 150
                    else self.world.task_state.total_signal_count
                )
                early_blind_sweep = self.world.task_state.verified_signal_count < sweep_cap
                sweep_trucks = scout_truck_pool if early_blind_sweep else []
                explore_egos = (sig_egos + sweep_trucks) or list(self.world.egos.values())
                for s_idx, s_ego in enumerate(explore_egos):
                    f_pt = self._next_frontier_patrol_goal(
                        s_ego,
                        f"find_sig_{active_sig.object_id}",
                        claimed_pts=sprint_claimed_frontiers,
                    )
                    if f_pt is not None:
                        sprint_claimed_frontiers.append(f_pt)
                        is_truck_helper = s_ego.role == "truck"
                        candidates.append(
                            CandidateTask(
                                task_id=f"sig_explore_{active_sig.object_id}_{s_ego.vehicle_id}",
                                kind="SIGNAL_ACTIVE",
                                target_object_id=active_sig.object_id,
                                goal_xy=f_pt,
                                allowed_roles=("signal", "truck") if is_truck_helper else info_roles,
                                preferred_role=s_ego.role,
                                exclusive_vehicle_id=s_ego.vehicle_id,
                                priority_bonus_s=12.5 if is_truck_helper else (18.0 - s_idx * 1.5),
                            )
                        )
        sig_egos_all = [self.world.egos[v] for v in self.world.signal_car_ids if v in self.world.egos]
        for idx, usig in enumerate(upcoming_sigs[:2]):
            if usig.anchor is not None:
                sprint_claimed_frontiers.append(usig.anchor)
                candidates.append(
                    CandidateTask(
                        task_id=f"sig_pre_{usig.object_id}",
                        kind="SIGNAL_PRESTAGE",
                        target_object_id=usig.object_id,
                        goal_xy=usig.anchor,
                        allowed_roles=("signal",),
                        preferred_role="signal",
                        priority_bonus_s=10.0 - idx * 3.0,
                    )
                )
            elif active_sig is not None and active_sig.anchor is not None:
                # 当前开放信号位置已知时，派其余空闲信号车 + 非预占位侦察卡车继续搜索未知信号 B/C！
                sweep_cap_u = (
                    max(1, self.world.task_state.total_signal_count - 1)
                    if len(self.graph.lanes) >= 150
                    else self.world.task_state.total_signal_count
                )
                early_pre_sweep = self.world.task_state.verified_signal_count < sweep_cap_u
                pre_trucks = scout_truck_pool if (early_pre_sweep and idx == 0) else []
                for s_ego in sig_egos_all + pre_trucks:
                    is_t_pre = s_ego.role == "truck"
                    f_pt = self._next_frontier_patrol_goal(
                        s_ego,
                        f"pre_find_sig_{usig.object_id}",
                        claimed_pts=sprint_claimed_frontiers,
                    )
                    if f_pt is not None:
                        sprint_claimed_frontiers.append(f_pt)
                        candidates.append(
                            CandidateTask(
                                task_id=f"sig_pre_explore_{usig.object_id}_{s_ego.vehicle_id}",
                                kind="SIGNAL_ACTIVE" if is_t_pre else "SIGNAL_PRESTAGE",
                                target_object_id=usig.object_id,
                                goal_xy=f_pt,
                                allowed_roles=("signal", "truck") if is_t_pre else ("signal",),
                                preferred_role=s_ego.role,
                                exclusive_vehicle_id=s_ego.vehicle_id,
                                priority_bonus_s=12.5 if is_t_pre else (11.0 - idx * 2.0),
                            )
                        )

        if not scan_done:
            rb_bonus = 20.0 if self.world.task_state.all_signals_verified else (
                16.5 if self.world.task_state.verified_signal_count >= max(1, self.world.task_state.total_signal_count - 1) else 3.0
            )
            if self.world.task_state.all_signals_verified and (rb is None or rb.anchor is None) and len(sig_egos_all) >= 2:
                for s_idx, rb_ego in enumerate(sig_egos_all):
                    rb_goal = self._safe_roadblock_scan_goal(
                        "signal",
                        slot_idx=s_idx,
                        ego=rb_ego,
                        claimed_pts=sprint_claimed_frontiers,
                    )
                    if rb_goal is not None:
                        sprint_claimed_frontiers.append(rb_goal)
                        candidates.append(
                            CandidateTask(
                                task_id=f"scan_rb_{rb_ego.vehicle_id}",
                                kind="SCAN_RB",
                                target_object_id=rb.object_id if rb is not None else "roadblock_pending",
                                goal_xy=rb_goal,
                                allowed_roles=info_roles,
                                preferred_role="signal",
                                exclusive_vehicle_id=rb_ego.vehicle_id,
                                priority_bonus_s=rb_bonus - s_idx * 1.0,
                            )
                        )
            else:
                rb_ego = next((self.world.egos[v] for v in self.world.signal_car_ids if v in self.world.egos), None)
                rb_goal = self._safe_roadblock_scan_goal("signal", slot_idx=0, ego=rb_ego, claimed_pts=sprint_claimed_frontiers)
                if rb_goal is not None:
                    sprint_claimed_frontiers.append(rb_goal)
                    candidates.append(
                        CandidateTask(
                            task_id="scan_rb",
                            kind="SCAN_RB",
                            target_object_id=rb.object_id if rb is not None else "roadblock_pending",
                            goal_xy=rb_goal,
                            allowed_roles=info_roles,
                            preferred_role="signal",
                            priority_bonus_s=rb_bonus,
                        )
                    )

        # 必经点 O（300 分：在三信号全部确认后与卡车过环岛完全并行执行，绝不抢占前期盲区信号关键路径！）
        cp_o = self.world.checkpoint_o
        if self.world.task_state.all_signals_verified and cp_o is not None and (not cp_o.completed) and cp_o.anchor is not None:
            candidates.append(
                CandidateTask(
                    task_id="checkpoint_o",
                    kind="CHECKPOINT_O",
                    target_object_id=cp_o.object_id,
                    goal_xy=cp_o.anchor,
                    allowed_roles=("signal", "truck"),
                    preferred_role="signal",
                    priority_bonus_s=18.0,
                )
            )

        # D / E 双泊位外围协同补观测任务：仅在关键盲区前置信息（未知信号/未知路障）已探明后才驻点协观，严禁在盲扫阶段原地挂机浪费信号车运力！
        has_blind_critical_info = (
            (active_sig is not None and active_sig.anchor is None)
            or any((not u.verified) and u.anchor is None for u in upcoming_sigs)
            or (self.world.task_state.all_signals_verified and (not scan_done) and (rb is None or rb.anchor is None))
        )
        busy_truck_lanes = self._active_truck_lane_ids()
        allocated_obs_pts: list[Point2D] = []
        used_ref_sigs: set[str] = set()
        n_unexact_berths = sum(
            1 for b in self.world.berths.values() if not b.is_delivered and not b.is_exact
        )
        one_sig_per_berth = (
            len(self.world.truck_ids) >= 2
            and len(sig_egos_all) >= 2
            and n_unexact_berths >= len(sig_egos_all)
        )
        allow_co_obs = (
            self.world.task_state.all_signals_verified or len(sig_egos_all) >= 3
        ) and (not has_blind_critical_info)
        for bid, berth in (list(self.world.berths.items()) if allow_co_obs else []):
            if berth.is_delivered or berth.is_exact:
                continue
            bonus = 16.0 if self.world.task_state.all_signals_verified else 4.0
            n_slots = 1 if one_sig_per_berth else min(2, max(1, len(sig_egos_all)))
            if berth.anchor is None:
                for slot_idx in range(n_slots):
                    s_ego = sig_egos_all[slot_idx % len(sig_egos_all)] if sig_egos_all else None
                    disc_pt = (
                        self._next_frontier_patrol_goal(
                            s_ego,
                            f"discover_berth_{bid}_{slot_idx}",
                            claimed_pts=sprint_claimed_frontiers + allocated_obs_pts,
                            prefer_warehouse=True,
                        )
                        if s_ego is not None
                        else None
                    ) or self._patrol_discovery_goal(slot_idx)
                    if disc_pt is None:
                        continue
                    allocated_obs_pts.append(disc_pt)
                    candidates.append(
                        CandidateTask(
                            task_id=f"co_obs_{bid}_{slot_idx}",
                            kind="CO_OBS_BERTH",
                            target_object_id=bid,
                            goal_xy=disc_pt,
                            allowed_roles=("signal",),
                            preferred_role="signal",
                            priority_bonus_s=bonus - slot_idx * 2.5,
                        )
                    )
            else:
                avail_sigs = [s for s in sig_egos_all if s.vehicle_id not in used_ref_sigs] or list(sig_egos_all)
                sig_goal_pairs: list[tuple[float, EgoKinematicState, Point2D]] = []
                for s_cand in avail_sigs:
                    g_cand = self._safe_berth_co_observe_goal(
                        "signal",
                        berth.anchor,
                        avoid_points=allocated_obs_pts,
                        avoid_lane_ids=busy_truck_lanes,
                        ego=s_cand,
                    )
                    eta_cand = self.graph.estimate_eta(
                        "signal",
                        s_cand.center_xy,
                        s_cand.pose.yaw,
                        g_cand,
                        blocked_roads=self.matrices.effective_blocked_roads,
                        blocked_lanes=self.matrices.effective_blocked_lanes,
                    )
                    sig_goal_pairs.append((eta_cand, s_cand, g_cand))
                sig_goal_pairs.sort(key=lambda item: item[0])
                ranked_sigs = [item[1] for item in sig_goal_pairs]
                for slot_idx in range(n_slots):
                    ref_sig = ranked_sigs[slot_idx % len(ranked_sigs)] if ranked_sigs else None
                    if ref_sig is not None:
                        used_ref_sigs.add(ref_sig.vehicle_id)
                    obs_goal = self._safe_berth_co_observe_goal(
                        "signal",
                        berth.anchor,
                        avoid_points=allocated_obs_pts,
                        avoid_lane_ids=busy_truck_lanes,
                        ego=ref_sig,
                    )
                    allocated_obs_pts.append(obs_goal)
                    candidates.append(
                        CandidateTask(
                            task_id=f"co_obs_{bid}_{slot_idx}",
                            kind="CO_OBS_BERTH",
                            target_object_id=bid,
                            goal_xy=obs_goal,
                            allowed_roles=("signal",),
                            preferred_role="signal",
                            priority_bonus_s=bonus - slot_idx * 2.5,
                        )
                    )

        if allow_co_obs and len(self.world.berths) < max(1, self.world.expected_berth_count):
            for slot_idx, s_ego in enumerate(sig_egos_all[:2]):
                disc_pt = self._next_frontier_patrol_goal(
                    s_ego,
                    f"discover_pending_berth_{slot_idx}",
                    claimed_pts=sprint_claimed_frontiers + allocated_obs_pts,
                    prefer_warehouse=True,
                ) or self._patrol_discovery_goal(slot_idx)
                if disc_pt is not None:
                    sprint_claimed_frontiers.append(disc_pt)
                    candidates.append(
                        CandidateTask(
                            task_id=f"discover_pending_{s_ego.vehicle_id}",
                            kind="CO_OBS_BERTH",
                            target_object_id="",
                            goal_xy=disc_pt,
                            allowed_roles=("signal",),
                            preferred_role="signal",
                            exclusive_vehicle_id=s_ego.vehicle_id,
                            priority_bonus_s=15.0 - slot_idx * 2.0,
                        )
                    )

        # 对误入死胡同泊位支线或已完成观测后挡在运输车前方的信号车，生成主动让道任务
        for vid in self.world.signal_car_ids:
            s_ego = self.world.egos.get(vid)
            if s_ego is None:
                continue
            if self._is_on_dead_end_lane(s_ego):
                retreat = self._safe_off_branch_retreat_goal(s_ego)
                if retreat is not None:
                    candidates.append(
                        CandidateTask(
                            task_id=f"retreat_{vid}_deadend",
                            kind="CO_OBS_BERTH",
                            target_object_id="",
                            goal_xy=retreat,
                            allowed_roles=("signal",),
                            exclusive_vehicle_id=vid,
                            priority_bonus_s=24.0,
                        )
                    )

        # 2) 运输车专属主干任务（lv0 全盲前期若仍有未知信号且已确认 < total-1，全力参与四象限扫街揭晓信号/泊位，随后回归环岛预占位 -> 并行交付）
        any_blind_signal = any((not s.verified) and s.anchor is None for s in self.world.signals)
        truck_helping_blind_sweep = (
            any_blind_signal
            and self.world.task_state.verified_signal_count < max(1, self.world.task_state.total_signal_count - 1)
        )
        truck_disc_claimed: list[Point2D] = []
        for vid in self.world.truck_ids:
            t_ego = self.world.egos.get(vid)
            if t_ego is None or vid in self.world.delivered_berth_by_truck:
                continue
            if vid not in self.world.completed_junction_trucks:
                if truck_helping_blind_sweep and any(
                    c.exclusive_vehicle_id == vid and c.kind == "SIGNAL_ACTIVE" for c in candidates
                ):
                    continue
                arm = self._select_best_inbound_arm_for_truck(t_ego)
                j_goal = self._junction_goal_for_truck(t_ego, arm)
                if j_goal is not None:
                    candidates.append(
                        CandidateTask(
                            task_id=f"junction_{vid}",
                            kind="JUNCTION_CROSS",
                            target_object_id=self.world.intersection_id,
                            goal_xy=j_goal,
                            allowed_roles=("truck",),
                            exclusive_vehicle_id=vid,
                            priority_bonus_s=15.0 if scan_done else 9.0,
                        )
                    )
            else:
                bid = self.locked_berth_by_truck.get(vid, "")
                if bid and bid in self.world.berths and self.world.berths[bid].anchor is not None:
                    berth = self.world.berths[bid]
                    assert berth.anchor is not None
                    candidates.append(
                        CandidateTask(
                            task_id=f"deliver_{vid}_{bid}",
                            kind="BERTH_DELIVER",
                            target_object_id=bid,
                            goal_xy=berth.anchor,
                            allowed_roles=("truck",),
                            exclusive_vehicle_id=vid,
                            priority_bonus_s=22.0,
                        )
                    )
                else:
                    # 已完成环岛通行但目标泊位仍处于待公开盲区：卡车直接向南深入仓区（不与信号车互斥排斥，反而促成双车 30m 协同揭晓！）
                    disc_pt = self._next_frontier_patrol_goal(
                        t_ego,
                        "discover_pending_berth_truck",
                        claimed_pts=truck_disc_claimed,
                        prefer_warehouse=True,
                    )
                    if disc_pt is not None:
                        truck_disc_claimed.append(disc_pt)
                        candidates.append(
                            CandidateTask(
                                task_id=f"discover_berth_truck_{vid}",
                                kind="CO_OBS_BERTH",
                                target_object_id=bid,
                                goal_xy=disc_pt,
                                allowed_roles=("truck",),
                                exclusive_vehicle_id=vid,
                                priority_bonus_s=18.0,
                            )
                        )

        # 3) 卡死超时惩罚更新：若某辆信号车执行同一任务卡死超过 8s，抬高该 (车, 任务) 代价迫使瓶颈指派自动换车兜底
        for vid, ego in self.world.egos.items():
            prev_tid = self._prev_task_by_vehicle.get(vid, "")
            if prev_tid and ego.role == "signal" and ego.stalled_duration_s >= self.cfg.stall_reassign_timeout_s:
                self._stalled_penalties[(vid, prev_tid)] = 120.0
            elif ego.stalled_duration_s < 1.0 and prev_tid:
                self._stalled_penalties.pop((vid, prev_tid), None)

        active_vehicles = [
            ego
            for vid, ego in self.world.egos.items()
            if vid not in self.world.delivered_berth_by_truck
        ]

        # 两阶段分层瓶颈指派：
        # Pass 1 先锁定所有已解锁的关键路径任务（当前开放信号、三信号齐备后的路障扫描、支线撤离让道、卡车过路口/交付），绝不因 0.05s 预占位饥饿！
        critical_kinds = {"SIGNAL_ACTIVE", "JUNCTION_CROSS", "BERTH_DELIVER"}
        critical_tasks = [
            t
            for t in candidates
            if t.kind in critical_kinds
            or (t.kind == "SCAN_RB" and self.world.task_state.all_signals_verified)
            or t.task_id.startswith("retreat_")
        ]
        secondary_tasks = [t for t in candidates if t not in critical_tasks]

        assigned = self.matrices.build_cost_matrix_and_assign(
            active_vehicles,
            critical_tasks,
            self.world,
            stalled_penalties=self._stalled_penalties,
        )
        rem_vehicles = [ego for ego in active_vehicles if ego.vehicle_id not in assigned]
        if rem_vehicles and secondary_tasks:
            sec_assigned = self.matrices.build_cost_matrix_and_assign(
                rem_vehicles,
                secondary_tasks,
                self.world,
                stalled_penalties=self._stalled_penalties,
            )
            assigned.update(sec_assigned)

        # 兜底清道：任何无任务的空闲信号车若正停在未交付卡车的前方路由车道上，自动前移腾出走廊防堵路
        for ego in active_vehicles:
            if ego.role == "signal" and ego.vehicle_id not in assigned and self._is_blocking_any_active_truck(ego):
                retreat = self._safe_off_branch_retreat_goal(ego)
                if retreat is not None:
                    assigned[ego.vehicle_id] = CandidateTask(
                        task_id=f"clear_corridor_{ego.vehicle_id}",
                        kind="CO_OBS_BERTH",
                        target_object_id="",
                        goal_xy=retreat,
                        allowed_roles=("signal",),
                        exclusive_vehicle_id=ego.vehicle_id,
                    )

        self._prev_task_by_vehicle = {vid: t.task_id for vid, t in assigned.items()}
        return assigned

    def _active_route_lanes(self, ego: EgoKinematicState, lane_ids: Sequence[str]) -> list[str]:
        """从整条缓存路由车道链中定位自车当前所在位置，返回当前及前方即将驶入的车道子序列。"""
        if len(lane_ids) <= 1:
            return list(lane_ids)
        best_idx = 0
        best_score = float("inf")
        for idx, lid in enumerate(lane_ids):
            ln = self.graph.lanes.get(lid)
            if ln is None:
                continue
            pr = project_onto_path(ln.centerline, ln.s_table, ego.center_xy[0], ego.center_xy[1])
            d_euc = dist(ego.center_xy[0], ego.center_xy[1], pr.proj_x, pr.proj_y)
            ang = abs(wrap_pi(ego.pose.yaw - pr.path_yaw))
            score = d_euc + ang * 2.2
            if score < best_score:
                best_score = score
                best_idx = idx
        return list(lane_ids[best_idx:])

    def _junction_goal_for_truck(
        self,
        ego: EgoKinematicState,
        arm: NormalizedJunctionArm | None,
    ) -> Point2D | None:
        """根据本车当前是否已拿到中央路口 owner 或进近票据，动态返回线前待命点或对侧出口脱离点。"""
        vid = ego.vehicle_id
        if self.world.task_state.intersection_owner == vid:
            locked = self.matrices.locked_junction_arm_by_truck.get(vid) or arm
            if locked is not None and locked.exit_lane_id in self.graph.lanes:
                ex_ln = self.graph.lanes[locked.exit_lane_id]
                # 若出口连接道仅为 ~6.4m 短引道，将脱离目标延伸至其直连下游主干道 10m 处，确保整车平顺驶出互斥圆零卡顿触发 release！
                if ex_ln.length_m < 10.0:
                    for e_out in self.graph.adj.get(locked.exit_lane_id, ()):
                        if not e_out.is_lane_change and e_out.target_lane_id in self.graph.lanes:
                            succ_ln = self.graph.lanes[e_out.target_lane_id]
                            tx, ty, _ = point_at_arc_length(succ_ln.centerline, succ_ln.s_table, min(succ_ln.length_m, 10.0))
                            return (tx, ty)
                return ex_ln.centerline[-1]

        if arm is None:
            return self.graph.mutex_center

        in_ln = self.graph.lanes.get(arm.inbound_lane_id)
        if in_ln is None:
            return arm.stop_line_center

        # 若另一辆卡车正持有进近票据（尤其对向卡车即将从本侧窄口驶出），本车退后在入口道前段安全预占位防窄口顶牛
        if not self.matrices.holds_central_ticket(vid):
            idx = min(len(in_ln.centerline) - 1, max(0, int(len(in_ln.centerline) * 0.30)))
            return in_ln.centerline[idx]

        return arm.stop_line_center or in_ln.centerline[-1]

    def _build_safe_glide_route(
        self,
        ego: EgoKinematicState,
        *,
        forbid_mutex: bool,
        b_roads: frozenset[str],
        b_lanes: frozenset[str],
    ) -> tuple[RoutePlan | None, float | None]:
        """当瞬时重规划目标不可达时，生成沿当前合法顺向车道继续平顺前行的兜底轨迹，彻底根除车道中央急刹驻停被 NPC 追尾！"""
        eff_role = "signal" if forbid_mutex else ego.role
        cur_ln = self.graph.find_nearest_lane(
            ego.center_xy[0],
            ego.center_xy[1],
            ego.pose.yaw,
            role=eff_role,
            blocked_roads=b_roads,
            blocked_lanes=b_lanes,
            allow_opposite_fallback=False,
        )
        if cur_ln is None or len(cur_ln.centerline) < 2:
            return (None, None)

        pr = project_onto_path(cur_ln.centerline, cur_ln.s_table, ego.center_xy[0], ego.center_xy[1])
        s_begin = clamp(max(0.0, pr.s - 8.0), 0.0, cur_ln.length_m)
        span = max(0.8, cur_ln.length_m - s_begin)
        n_cur = max(2, int(math.ceil(span / 1.0)))
        raw_pts: list[Point2D] = [
            point_at_arc_length(cur_ln.centerline, cur_ln.s_table, s_begin + span * (k / n_cur))[:2]
            for k in range(n_cur + 1)
        ]
        lids = [cur_ln.lane_id]
        sink_traps = self.graph.sink_trap_lanes_signal if forbid_mutex else self.graph.sink_trap_lanes_truck

        curr_id = cur_ln.lane_id
        for _ in range(2):
            best_nxt: str | None = None
            best_edge_score = float("inf")
            for edge in self.graph.adj.get(curr_id, ()):
                if edge.is_lane_change:
                    continue
                nlid = edge.target_lane_id
                if nlid in lids:
                    continue
                nxt = self.graph.lanes.get(nlid)
                if nxt is None or nxt.road_id in b_roads or nlid in b_lanes:
                    continue
                if forbid_mutex and (edge.crosses_central_mutex or nxt.touches_central_mutex):
                    continue
                sc = self.matrices.congestion_penalty_s.get(nlid, 0.0)
                if nlid in sink_traps or len(self.graph.adj.get(nlid, ())) == 0:
                    sc += 50.0
                if sc < best_edge_score:
                    best_edge_score = sc
                    best_nxt = nlid
            if best_nxt is None:
                break
            lids.append(best_nxt)
            for pt in self.graph.lanes[best_nxt].centerline:
                if dist(raw_pts[-1][0], raw_pts[-1][1], pt[0], pt[1]) >= 0.40:
                    raw_pts.append(pt)
            curr_id = best_nxt

        pts = resample_polyline(raw_pts, step=0.60)
        s_tab = cumulative_arc_lengths(pts)
        if len(pts) < 2 or not s_tab or s_tab[-1] < 1.5:
            return (None, None)

        rids: list[str] = []
        for lid in lids:
            rid = self.graph.lanes[lid].road_id
            if not rids or rids[-1] != rid:
                rids.append(rid)

        last_has_open_out = any(
            (not e.is_lane_change)
            and self.graph.lanes[e.target_lane_id].road_id not in b_roads
            and e.target_lane_id not in b_lanes
            and not (forbid_mutex and (e.crosses_central_mutex or self.graph.lanes[e.target_lane_id].touches_central_mutex))
            for e in self.graph.adj.get(lids[-1], ())
            if e.target_lane_id in self.graph.lanes
        )
        dead_stop: float | None = None
        if len(lids) == 1:
            dead_stop = max(0.0, cur_ln.length_m - pr.s - 2.8)
        elif len(self.graph.lanes) >= 150 and (not last_has_open_out and s_tab[-1] <= 34.0):
            dead_stop = max(0.0, s_tab[-1] - 2.8)

        return (
            RoutePlan(
                ok=True,
                points=pts,
                s_table=s_tab,
                lane_ids=lids,
                road_ids=rids,
                total_length_m=s_tab[-1],
                estimated_time_s=s_tab[-1] / 3.2,
                passes_central_mutex=False,
                reason="safe_glide_fallback",
            ),
            dead_stop,
        )

    def _build_vehicle_directive(
        self,
        ego: EgoKinematicState,
        task: CandidateTask | None,
        all_assignments: Mapping[str, CandidateTask],
    ) -> VehicleDirective:
        vid = ego.vehicle_id

        # 1) 无任务空闲车或已交付完毕且无兜底必经点任务的卡车：原地/就近安全驻停挂 P 挡，绝不乱逛抢道
        if task is None or (vid in self.world.delivered_berth_by_truck and task.kind != "CHECKPOINT_O"):
            return VehicleDirective(
                vehicle_id=vid,
                task_kind="IDLE_PARK",
                target_object_id="",
                mode="HOLD",
                path=[ego.center_xy],
                s_table=[0.0],
                target_speed_mps=0.0,
                stop_dist_m=0.0,
                gear=3 if abs(ego.speed_mps) < 0.08 else 1,
                reason="idle_or_completed_hold",
            )

        # 2) 若运输车已进入泊位支线并基本对正（或距泊位 <=10.5m），交由 AdaptiveBerthDocker 接管顺向/倒库停靠；严禁在主干道垂直转入泊位窄巷前提前斜切墙角！
        if task.kind == "BERTH_DELIVER" and task.target_object_id in self.world.berths:
            berth = self.world.berths[task.target_object_id]
            b_anc = berth.anchor
            d_berth = dist(ego.center_xy[0], ego.center_xy[1], b_anc[0], b_anc[1]) if b_anc is not None else 999.0
            yaw_aligned = True
            if berth.yaw is not None:
                yaw_aligned = min(
                    abs(wrap_pi(ego.pose.yaw - berth.yaw)),
                    abs(wrap_pi(ego.pose.yaw + math.pi - berth.yaw)),
                ) <= math.radians(38.0)
            if d_berth <= 10.5 or (d_berth <= 18.5 and yaw_aligned):
                dock_cmd = self.berth_docker.plan_docking(ego, berth, list(self.world.obstacles.values()))
            else:
                dock_cmd = None
            if dock_cmd is not None:
                return VehicleDirective(
                    vehicle_id=vid,
                    task_kind=task.kind,
                    target_object_id=task.target_object_id,
                    mode="HOLD" if dock_cmd.mode == "HOLD_DELIVER" else ("REVERSE" if dock_cmd.gear == 2 else "STOP"),
                    path=dock_cmd.path,
                    s_table=dock_cmd.s_table,
                    target_speed_mps=dock_cmd.target_speed_mps,
                    speed_ceiling_mps=self.cfg.hard_speed_ceiling_mps,
                    stop_dist_m=dock_cmd.stop_dist_m,
                    gear=dock_cmd.gear,
                    docking_ready=dock_cmd.ready_for_deliver,
                    reason=dock_cmd.reason,
                )

        # 3) 角色隔离拓扑图全局路由（带激活路由滞回锁定，彻底根除路口转弯圆弧中途误吸附到横向死胡同车道！）
        forbid_mutex = (ego.role != "truck") or (
            task.kind != "JUNCTION_CROSS"
            and self.world.task_state.intersection_owner != vid
        )
        b_roads = frozenset(self.matrices.effective_blocked_roads)
        b_lanes = frozenset(self.matrices.effective_blocked_lanes)

        route = None
        cached_entry = self._locked_routes.get(vid)
        if cached_entry is not None:
            c_tid, c_goal, c_forbid, c_broads, c_blanes, c_route = cached_entry
            if (
                c_tid == task.task_id
                and dist(c_goal[0], c_goal[1], task.goal_xy[0], task.goal_xy[1]) <= 1.2
                and c_forbid == forbid_mutex
                and c_broads == b_roads
                and c_blanes == b_lanes
                and c_route.ok
                and len(c_route.points) >= 2
            ):
                pr_chk = project_onto_path(c_route.points, c_route.s_table, ego.center_xy[0], ego.center_xy[1])
                act_lids_chk = self._active_route_lanes(ego, c_route.lane_ids)
                newly_congested = any(
                    self.matrices.congestion_penalty_s.get(lid, 0.0) >= 18.0
                    and (
                        (self.graph.lanes[lid].left_lane_id in self.graph.lanes)
                        or (self.graph.lanes[lid].right_lane_id in self.graph.lanes)
                    )
                    for lid in act_lids_chk[:2]
                    if lid in self.graph.lanes
                )
                if (
                    not newly_congested
                    and dist(ego.center_xy[0], ego.center_xy[1], pr_chk.proj_x, pr_chk.proj_y) <= 4.2
                    and (
                        c_route.s_table[-1] - pr_chk.s >= 1.2
                        or dist(ego.center_xy[0], ego.center_xy[1], task.goal_xy[0], task.goal_xy[1]) <= 5.0
                    )
                ):
                    route = c_route

        if route is None:
            route = self.graph.plan_route(
                ego.role,
                ego.center_xy,
                ego.pose.yaw,
                task.goal_xy,
                blocked_roads=b_roads,
                blocked_lanes=b_lanes,
                congestion_penalty_s=self.matrices.congestion_penalty_s,
                forbid_central_mutex=forbid_mutex,
            )
            if not route.ok and ego.role == "truck" and task.kind == "BERTH_DELIVER":
                forbid_mutex = False
                route = self.graph.plan_route(
                    ego.role,
                    ego.center_xy,
                    ego.pose.yaw,
                    task.goal_xy,
                    blocked_roads=b_roads,
                    blocked_lanes=b_lanes,
                    congestion_penalty_s=self.matrices.congestion_penalty_s,
                    forbid_central_mutex=False,
                )
            if route.ok and len(route.points) >= 2:
                self._locked_routes[vid] = (task.task_id, task.goal_xy, forbid_mutex, b_roads, b_lanes, route)

        is_glide_fallback = False
        glide_dead_end_stop_m: float | None = None
        if not route.ok or len(route.points) < 2:
            # 立即解除失效前沿锁并拉黑该不可达目标 25s，防止连续帧死锁在车道中央被动态 NPC 追尾！
            for k_lock in [k for k in self._locked_frontier_by_vid if k[0] == vid]:
                self._locked_frontier_by_vid.pop(k_lock, None)
            self._locked_routes.pop(vid, None)
            self._unreachable_goals_by_vid[
                (vid, int(round(task.goal_xy[0])), int(round(task.goal_xy[1])))
            ] = self.world.sim_time_s + 25.0
            self._stalled_penalties[(vid, task.task_id)] = 150.0

            glide_route, dead_stop = self._build_safe_glide_route(
                ego,
                forbid_mutex=forbid_mutex,
                b_roads=b_roads,
                b_lanes=b_lanes,
            )
            if glide_route is not None and len(glide_route.points) >= 2:
                route = glide_route
                is_glide_fallback = True
                glide_dead_end_stop_m = dead_stop
            else:
                return VehicleDirective(
                    vehicle_id=vid,
                    task_kind=task.kind,
                    target_object_id=task.target_object_id,
                    mode="HOLD",
                    path=[ego.center_xy],
                    s_table=[0.0],
                    target_speed_mps=0.0,
                    stop_dist_m=0.0,
                    gear=1,
                    reason=f"route_blocked_hold:{route.reason}",
                )

        # 4) 截取自车前后 [-28m, +68m] 战术窗口送入窄口规划与横向/护盾控制（1.5km 长路由单帧投影耗时降低 6x，同时保留精确全局剩余里程）
        active_lane_ids = self._active_route_lanes(ego, route.lane_ids)
        nearby_lanes = [self.graph.lanes[lid] for lid in active_lane_ids[:4] if lid in self.graph.lanes]
        win_pts = route.points
        win_s = route.s_table
        tail_rem_m = 0.0
        if len(route.points) > 165:
            pr_full = project_onto_path(route.points, route.s_table, ego.center_xy[0], ego.center_xy[1])
            s_lo = max(0.0, pr_full.s - 28.0)
            s_hi = min(route.s_table[-1], pr_full.s + 68.0)
            i0 = 0
            while i0 + 1 < len(route.s_table) and route.s_table[i0 + 1] < s_lo:
                i0 += 1
            i1 = len(route.s_table) - 1
            while i1 > i0 + 2 and route.s_table[i1 - 1] > s_hi:
                i1 -= 1
            if i1 - i0 >= 2:
                base_s0 = route.s_table[i0]
                win_pts = route.points[i0 : i1 + 1]
                win_s = [sv - base_s0 for sv in route.s_table[i0 : i1 + 1]]
                tail_rem_m = max(0.0, route.s_table[-1] - route.s_table[i1])

        corridor = self.corridor_planner.refine_corridor(
            win_pts,
            win_s,
            ego.pose,
            ego.profile,
            list(self.world.obstacles.values()),
            nearby_lanes,
        )
        pts = corridor.points
        s_tab = corridor.s_table
        ego_proj = project_onto_path(pts, s_tab, ego.center_xy[0], ego.center_xy[1])
        rem_path_m = max(0.0, s_tab[-1] - ego_proj.s) + tail_rem_m

        v_target = corridor.recommended_speed_mps
        if (
            len(self.graph.lanes) >= 150
            and not (corridor.in_narrow_zone or corridor.approaching_narrow_zone)
            and not corridor.requires_hold
        ):
            if (not ego.profile.is_truck) and v_target >= self.cfg.cruise_speed_signal_mps - 0.05:
                # 仅提高干线直道最高巡航速度至 13.2m/s (47.5km/h<<60km/h)，弯道曲率限速完全保持 0 压线标定！
                v_target = min(13.20, ego.profile.max_speed_mps, self.cfg.hard_speed_ceiling_mps)
            elif ego.profile.is_truck and v_target >= self.cfg.cruise_speed_truck_mps - 0.05:
                v_target = min(11.40, ego.profile.max_speed_mps, self.cfg.hard_speed_ceiling_mps)
        mode = "TRACK"
        stop_dist: float | None = None
        reasons: list[str] = [task.kind, corridor.reason]
        if is_glide_fallback:
            # 若车辆刚在 522 道路封闭口短断头通道链 (如 Lane 416->177 面向封闭路 157 扫码完毕) 内正向无出口，严格沿断头直道轴线直线倒退脱出至开放广场
            if len(self.graph.lanes) >= 150 and glide_dead_end_stop_m is not None and route.lane_ids:
                if (
                    task.kind == "CHECKPOINT_O"
                    and dist(ego.center_xy[0], ego.center_xy[1], task.goal_xy[0], task.goal_xy[1])
                    <= self.cfg.checkpoint_o_radius_m
                ):
                    return VehicleDirective(
                        vehicle_id=vid,
                        task_kind=task.kind,
                        target_object_id=task.target_object_id,
                        mode="HOLD",
                        path=[ego.center_xy],
                        s_table=[0.0],
                        target_speed_mps=0.0,
                        stop_dist_m=0.0,
                        gear=3 if abs(ego.speed_mps) < 0.08 else 2,
                        reason=f"{task.kind}|checkpoint_o_reverse_hold",
                    )
                tail_ln = self.graph.lanes.get(route.lane_ids[-1])
                if tail_ln is not None and route.total_length_m <= 36.0 and len(tail_ln.centerline) >= 2:
                    pr_tail = project_onto_path(tail_ln.centerline, tail_ln.s_table, ego.center_xy[0], ego.center_xy[1])
                    yaw_misalign = abs(wrap_pi(ego.pose.yaw - tail_ln.start_yaw))
                    # 若刚从路口右转/左转弯弧切入断头道尚未拉直车身 (偏角 >7.5° 或偏离中心 >0.32m) 且前方仍有 >=3.6m 余量，先前进拉直居中再直线倒退，根除斜车身倒车前悬扫实线！
                    if (yaw_misalign > math.radians(7.5) or abs(pr_tail.lat_err) > 0.32) and (tail_ln.length_m - pr_tail.s) >= 3.6:
                        fwd_pts = resample_polyline(tail_ln.centerline, step=0.50)
                        fwd_s = cumulative_arc_lengths(fwd_pts)
                        rem_align = max(0.8, tail_ln.length_m - pr_tail.s - 2.4)
                        return VehicleDirective(
                            vehicle_id=vid,
                            task_kind=task.kind,
                            target_object_id=task.target_object_id,
                            mode="STOP",
                            path=fwd_pts,
                            s_table=fwd_s,
                            target_speed_mps=1.45,
                            speed_ceiling_mps=self.cfg.hard_speed_ceiling_mps,
                            stop_dist_m=rem_align,
                            gear=1,
                            in_narrow_corridor=True,
                            docking_ready=False,
                            reason=f"{task.kind}|dead_end_pre_reverse_align",
                        )
                    p_end = tail_ln.centerline[-1]
                    p_beg = tail_ln.centerline[0]
                    ax_yaw = tail_ln.start_yaw
                    ext_pt = (
                        p_beg[0] - math.cos(ax_yaw) * 11.5,
                        p_beg[1] - math.sin(ax_yaw) * 11.5,
                    )
                    rev_raw = [p_end, p_beg, ext_pt]
                    rev_pts = resample_polyline(rev_raw, step=0.50)
                    rev_s = cumulative_arc_lengths(rev_pts)
                    if len(rev_pts) >= 2 and rev_s and rev_s[-1] >= 2.0:
                        return VehicleDirective(
                            vehicle_id=vid,
                            task_kind=task.kind,
                            target_object_id=task.target_object_id,
                            mode="REVERSE",
                            path=rev_pts,
                            s_table=rev_s,
                            target_speed_mps=1.40,
                            speed_ceiling_mps=self.cfg.hard_speed_ceiling_mps,
                            stop_dist_m=None,
                            gear=2,
                            in_narrow_corridor=False,
                            docking_ready=False,
                            reason=f"{task.kind}|dead_end_pocket_reverse",
                        )
            v_target = min(v_target, 3.20)
            reasons.append("glide_replan")
            if glide_dead_end_stop_m is not None:
                mode = "STOP"
                stop_dist = glide_dead_end_stop_m
                if glide_dead_end_stop_m <= 0.8:
                    v_target = 0.0

        if corridor.requires_hold:
            mode = "STOP"
            v_target = 0.0
            stop_dist = corridor.hold_dist_m if corridor.hold_dist_m is not None else 0.0
            # 若静态路障彻底封死当前单车道 (blocked_lane_hold) 持续 >= 1.8s，自动将该受阻车道写入动态封锁集并解锁重规划绕行！
            if "blocked_lane_hold:" in corridor.reason and active_lane_ids:
                blk_lid = active_lane_ids[0]
                for lid_c in active_lane_ids[:3]:
                    ln_c = self.graph.lanes.get(lid_c)
                    if ln_c is not None and any(
                        ob.is_static and dist(ob.x, ob.y, ln_c.centerline[len(ln_c.centerline) // 2][0], ln_c.centerline[len(ln_c.centerline) // 2][1]) <= ln_c.length_m * 0.6 + 6.0
                        for ob in self.world.obstacles.values()
                    ):
                        blk_lid = lid_c
                        break
                prev_blk = self._static_block_since_by_vid.get(vid)
                if prev_blk is None or prev_blk[0] != blk_lid:
                    self._static_block_since_by_vid[vid] = (blk_lid, self.world.sim_time_s)
                elif (self.world.sim_time_s - prev_blk[1]) >= 1.8 and abs(ego.speed_mps) <= 0.35:
                    self.world.blocked_lane_ids.add(blk_lid)
                    self._locked_routes.pop(vid, None)
                    for k_lock in [k for k in self._locked_frontier_by_vid if k[0] == vid]:
                        self._locked_frontier_by_vid.pop(k_lock, None)
        else:
            self._static_block_since_by_vid.pop(vid, None)

        # 5) 环岛限速与进岛让行时机窗（仅在已进入环岛或距环岛入口 <= 16m 时才切换环岛限速，避免上游 145m 长直道全程低速）
        in_roundabout = False
        if active_lane_ids:
            l0 = self.graph.lanes.get(active_lane_ids[0])
            if l0 is not None and l0.is_roundabout:
                in_roundabout = True
            elif len(active_lane_ids) >= 2 and l0 is not None:
                l1 = self.graph.lanes.get(active_lane_ids[1])
                if l1 is not None and l1.is_roundabout:
                    pr_l0 = project_onto_path(l0.centerline, l0.s_table, ego.center_xy[0], ego.center_xy[1])
                    in_roundabout = (l0.length_m - pr_l0.s) <= 16.0
        if in_roundabout:
            v_target = min(v_target, self.cfg.roundabout_speed_mps)
        yield_rb, rb_stop_d = self.matrices.check_roundabout_entry_yield(ego, self.world, active_lane_ids)
        if yield_rb:
            mode = "STOP"
            stop_dist = rb_stop_d if stop_dist is None else min(stop_dist, rb_stop_d)
            v_target = min(v_target, 1.5 if rb_stop_d > 3.5 else 0.0)
            reasons.append("yield_roundabout")

        # 6) 15 km/h 限速区 + 前方 22.5m 预减速斜坡（区内严守 <= 3.85 m/s = 13.86 km/h < 15.5 km/h）
        zone_cap = self._compute_speed_zone_cap(ego, pts, s_tab, ego_proj.s)
        if zone_cap < v_target:
            v_target = zone_cap
            reasons.append(f"speed_zone({zone_cap * 3.6:.1f}kmh)")

        # 7) 全路径前瞻信号灯与中央互斥停止线控制
        stopline_cap, sl_stop_d, sl_reason = self._check_stopline_and_signal(
            ego,
            task,
            active_lane_ids,
            pts,
            s_tab,
            ego_proj.s,
        )
        if sl_stop_d is not None:
            mode = "STOP" if sl_stop_d > 0.35 else "HOLD"
            stop_dist = sl_stop_d if stop_dist is None else min(stop_dist, sl_stop_d)
            v_target = min(v_target, stopline_cap)
            reasons.append(sl_reason)
            # 红黄灯或中央互斥待命在停止线前 16m 内时，截断下游转弯圆弧并沿进口车道切向直行锁定，彻底根除纯跟踪预瞄提前拐弯蠕行闯红灯！
            if sl_stop_d <= 16.0 and len(pts) >= 3:
                s_cut = min(s_tab[-1], ego_proj.s + ego.profile.half_length + sl_stop_d + 1.55)
                pts, s_tab = self._straighten_path_at_stopline(pts, s_tab, ego_proj.s, s_cut, active_lane_ids)

        # 8) 任务终点精确驻停包络（现场信号 <=2.5m、扫描驻点、必经点 O 保持 0.75s、协观驻点、泊位粗定位待命）
        goal_stop_d, goal_v_cap, goal_mode = self._compute_task_terminal_envelope(ego, task, rem_path_m)
        if goal_stop_d is not None:
            stop_dist = goal_stop_d if stop_dist is None else min(stop_dist, goal_stop_d)
            v_target = min(v_target, goal_v_cap)
            if goal_mode == "HOLD":
                mode = "HOLD"
            elif mode == "TRACK":
                mode = "STOP"

        # 9) 多辆自车同车道跟驰与交叉路口优先级礼让（利用全局位姿零盲区防自车互撞 -100）
        fleet_v_cap, fleet_stop_d, fleet_reason = self._check_fleet_and_npc_spacing(
            ego,
            task,
            pts,
            s_tab,
            ego_proj.s,
            all_assignments,
        )
        if fleet_v_cap < v_target:
            v_target = fleet_v_cap
            reasons.append(fleet_reason)
        if fleet_stop_d is not None:
            stop_dist = fleet_stop_d if stop_dist is None else min(stop_dist, fleet_stop_d)
            if v_target <= 0.05:
                mode = "HOLD" if (stop_dist <= 0.6) else "STOP"

        return VehicleDirective(
            vehicle_id=vid,
            task_kind=task.kind,
            target_object_id=task.target_object_id,
            mode=mode,
            path=pts,
            s_table=s_tab,
            target_speed_mps=max(0.0, min(v_target, self.cfg.hard_speed_ceiling_mps)),
            speed_ceiling_mps=min(ego.profile.max_speed_mps, self.cfg.hard_speed_ceiling_mps),
            stop_dist_m=stop_dist,
            gear=3 if (mode == "HOLD" and abs(ego.speed_mps) < 0.06) else 1,
            in_narrow_corridor=corridor.in_narrow_zone or corridor.approaching_narrow_zone,
            docking_ready=False,
            reason="|".join(r for r in reasons if r),
        )

    def _compute_speed_zone_cap(
        self,
        ego: EgoKinematicState,
        pts: Sequence[Point2D],
        s_tab: Sequence[float],
        s_ego: float,
    ) -> float:
        cap = self.cfg.hard_speed_ceiling_mps
        # 检查当前及前方即将驶入车道的道路级限速 (如 RoadInfo.trafficSign == SPEED_LIMIT_SIGN 15km/h)
        cur_ln = self.graph.find_nearest_lane(ego.center_xy[0], ego.center_xy[1], ego.pose.yaw, role=ego.role)
        if cur_ln is not None and cur_ln.speed_limit_mps is not None:
            cap = min(cap, max(2.4, cur_ln.speed_limit_mps - 0.32))
        entry = self._locked_routes.get(ego.vehicle_id)
        if entry is not None and entry[5].ok:
            for lid in self._active_route_lanes(ego, entry[5].lane_ids)[:4]:
                ln_ahead = self.graph.lanes.get(lid)
                if ln_ahead is None or ln_ahead.speed_limit_mps is None:
                    continue
                lim_a = min(self.cfg.speed_zone_limit_mps, max(2.4, ln_ahead.speed_limit_mps - 0.32))
                p0 = ln_ahead.centerline[0]
                pr_a = project_onto_path(pts, s_tab, p0[0], p0[1])
                ds_a = pr_a.s - s_ego - ego.profile.half_length - 2.2
                if ds_a <= 0.5:
                    cap = min(cap, lim_a)
                elif ds_a <= 26.0:
                    cap = min(cap, math.sqrt(lim_a * lim_a + 2.0 * 1.35 * ds_a))

        # 检查所有静态 15 km/h 限速区与视觉/雷达在线捕获的 SpeedLimit|15 限速牌区域
        all_zones = list(self.world.static_data.speed_zones) + list(self.world.dynamic_speed_zones.values())
        for zone in all_zones:
            if not zone.polygon:
                continue
            z_lim = min(self.cfg.speed_zone_limit_mps, max(2.2, zone.limit_mps - 0.30))
            if point_in_polygon(ego.center_xy[0], ego.center_xy[1], zone.polygon) or point_in_polygon(
                ego.front_xy[0], ego.front_xy[1], zone.polygon
            ):
                cap = min(cap, z_lim)
                continue

            warn_d = max(self.cfg.zone_entry_warning_m, zone.warning_m + 2.0)
            # 3a) 直接检查车头距多边形边界欧氏距离（防止任务重指派瞬间或长步长弦切角漏判）
            closed_poly = list(zone.polygon) + [zone.polygon[0]]
            d_poly = min(
                point_to_polyline_dist(ego.front_xy[0], ego.front_xy[1], closed_poly),
                point_to_polyline_dist(ego.center_xy[0], ego.center_xy[1], closed_poly),
            )
            if d_poly <= warn_d + 6.0:
                zcx = sum(p[0] for p in zone.polygon) / len(zone.polygon)
                zcy = sum(p[1] for p in zone.polygon) / len(zone.polygon)
                ang_to_z = math.atan2(zcy - ego.center_xy[1], zcx - ego.center_xy[0])
                if d_poly <= 6.5 or math.cos(wrap_pi(ang_to_z - ego.pose.yaw)) > 0.05:
                    rem_euc = max(0.0, d_poly - 6.5)
                    cap = min(cap, math.sqrt(z_lim * z_lim + 2.0 * 1.15 * rem_euc))

            # 3b) 沿前瞻参考路径曲线弧长精确扫描
            for i, (px, py) in enumerate(pts):
                ds = s_tab[i] - s_ego
                if ds < 0.0:
                    continue
                if ds > warn_d + 8.0:
                    break
                if point_in_polygon(px, py, zone.polygon):
                    # 确保在抵达限速区边界前 6.5m 时目标车速已稳降至 z_lim，消除纵向踏板跟踪滞后
                    rem = max(0.0, ds - ego.profile.half_length - 6.5)
                    v_ramp = math.sqrt(z_lim * z_lim + 2.0 * 1.15 * rem)
                    cap = min(cap, v_ramp)
                    break
        return cap

    def _check_stopline_and_signal(
        self,
        ego: EgoKinematicState,
        task: CandidateTask,
        active_lane_ids: Sequence[str],
        pts: Sequence[Point2D],
        s_tab: Sequence[float],
        s_ego: float,
    ) -> tuple[float, float | None, str]:
        """处理全图多路段前瞻红黄灯控停止线（含绿灯尾段防闯黄灯），以及运输车在中央互斥路口未获 owner 前的强制线前停稳。"""
        vid = ego.vehicle_id
        owner = self.world.task_state.intersection_owner

        # 1) 中央路口入口臂控制（沿完整前瞻参考线提前 42m 识别停止线，彻底解决 8.5m 短进口道晚刹滑过互斥停止线归零问题！）
        for arm in self.world.static_data.junction_arms:
            if arm.stop_line is None:
                continue
            ln = self.graph.lanes.get(arm.inbound_lane_id)
            if ln is None:
                continue
            sl_c = arm.stop_line_center
            if sl_c is None:
                continue
            (sx1, sy1), (sx2, sy2) = arm.stop_line
            pr_rt = project_onto_path(pts, s_tab, sl_c[0], sl_c[1])
            on_active_chain = arm.inbound_lane_id in active_lane_ids[:7]
            if not on_active_chain:
                if dist(sl_c[0], sl_c[1], pr_rt.proj_x, pr_rt.proj_y) > 4.5:
                    continue
                if abs(wrap_pi(ln.end_yaw - pr_rt.path_yaw)) > math.radians(32.0):
                    continue
            elif dist(sl_c[0], sl_c[1], pr_rt.proj_x, pr_rt.proj_y) > 8.0:
                continue

            d_sl = pr_rt.s - s_ego - ego.profile.half_length
            if abs(d_sl) <= 12.0 and point_to_segment_dist(ego.front_xy[0], ego.front_xy[1], sx1, sy1, sx2, sy2) <= 7.0:
                d_sl = signed_dist_to_stop_line(ego.front_xy[0], ego.front_xy[1], arm.stop_line, ln.end_yaw)
            if d_sl < -1.5 or d_sl > 42.0:
                continue

            # 即使已取得中央路口 owner，只要尚未越过停止线 (d_sl >= 0) 且该进口红绿灯为红/黄灯，同样必须等绿灯再进岛！
            arm_sig = self.world.traffic_signal_for_road(arm.inbound_road_id)
            if owner == vid:
                if d_sl >= -0.4 and arm_sig is not None and arm_sig.color in ("red", "yellow"):
                    target_stop = max(0.0, d_sl - 1.65)
                    v_env = math.sqrt(2.0 * 1.45 * target_stop) if target_stop > 0.14 else 0.0
                    return (v_env, target_stop, f"owner_wait_green({arm_sig.color})")
                return (self.cfg.junction_cross_speed_mps, None, "owner_crossing")

            # 未获 owner（或尚在等待扫描/绿灯/前车释放）：提前 42m 平顺减速，在停止线前 1.85m 完全停稳！
            target_stop = max(0.0, d_sl - 1.85)
            v_env = math.sqrt(2.0 * 1.45 * target_stop) if target_stop > 0.15 else 0.0
            return (v_env, target_stop, "halt_for_mutex_entry")

        # 2) 普通灯控道路多路段前瞻（扫描当前及前方 42m 内所有途经车道，彻底根除缓存路由漏检下游红绿灯与绿灯末尾闯黄灯 -50！）
        cand_lids: list[str] = list(active_lane_ids[:6])
        cur_near = self.graph.find_nearest_lane(
            ego.center_xy[0],
            ego.center_xy[1],
            ego.pose.yaw,
            role=ego.role,
            allow_opposite_fallback=False,
        )
        if cur_near is not None and cur_near.lane_id not in cand_lids:
            cand_lids.insert(0, cur_near.lane_id)

        road_map = {r.road_id: r for r in self.world.static_data.roads}
        seen_rids: set[str] = set()
        best_sl_d: float | None = None
        best_color = ""

        for lid in cand_lids:
            ln = self.graph.lanes.get(lid)
            if ln is None or ln.road_id in seen_rids:
                continue
            seen_rids.add(ln.road_id)
            sig = self.world.traffic_signal_for_road(ln.road_id)
            if sig is None:
                continue

            road_obj = road_map.get(ln.road_id)
            sl_pair: tuple[Point2D, Point2D] | None = None
            sl_center: Point2D = ln.centerline[-1]
            sl_yaw: float = ln.end_yaw
            if road_obj is not None and len(road_obj.stop_line) >= 1:
                p0, p1 = road_obj.stop_line[0], road_obj.stop_line[-1]
                cand_c = (0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]))
                pr_ln = project_onto_path(ln.centerline, ln.s_table, cand_c[0], cand_c[1])
                # 剔除 MetaCar 地图部分出口道起点 (s < 35% 路段长) 的伪停止线
                is_exit_pseudo = ln.length_m >= 8.0 and pr_ln.s < min(4.0, 0.35 * ln.length_m)
                if not is_exit_pseudo and dist(cand_c[0], cand_c[1], pr_ln.proj_x, pr_ln.proj_y) <= 8.0:
                    sl_pair = (p0, p1)
                    sl_center = cand_c
                    sl_yaw = pr_ln.path_yaw

            # 将停止线中心投影到当前真实行驶参考轨迹 (pts, s_tab) 上求精确纵向距离
            pr_rt = project_onto_path(pts, s_tab, sl_center[0], sl_center[1])
            if dist(sl_center[0], sl_center[1], pr_rt.proj_x, pr_rt.proj_y) > 6.5:
                continue
            d_sl = pr_rt.s - s_ego - ego.profile.half_length
            if sl_pair is not None and abs(d_sl) <= 12.0:
                if point_to_segment_dist(ego.front_xy[0], ego.front_xy[1], sl_pair[0][0], sl_pair[0][1], sl_pair[1][0], sl_pair[1][1]) <= 6.5:
                    d_sl = signed_dist_to_stop_line(ego.front_xy[0], ego.front_xy[1], sl_pair, sl_yaw)

            min_hold_d = -1.65 if ego.speed_mps <= 3.0 else -0.45
            if d_sl < min_hold_d or d_sl > 52.0:
                continue

            tta = max(0.0, d_sl) / max(1.6, ego.speed_mps)
            comf_stop_d = (ego.speed_mps * ego.speed_mps) / (2.0 * 2.50)
            # 官方规则“黄灯或红灯越过停止线”均扣 50 分：绿灯剩余时间不足以在变黄前越线时即提前平顺制动（利用剩余绿灯时长提供的额外缓冲距离）
            avail_green_stop_d = d_sl + max(0.0, sig.seconds_until_change) * max(1.5, 0.5 * ego.speed_mps)
            must_stop = (sig.color in ("red", "yellow")) or (
                sig.color == "green"
                and sig.seconds_until_change < (tta + 1.35)
                and (avail_green_stop_d >= max(1.8, comf_stop_d * 0.72) or ego.speed_mps <= 3.0)
            )
            if must_stop and (best_sl_d is None or d_sl < best_sl_d):
                best_sl_d = d_sl
                best_color = sig.color

        if best_sl_d is not None:
            target_stop = max(0.0, best_sl_d - 1.80)
            v_env = math.sqrt(2.0 * 1.45 * target_stop) if target_stop > 0.16 else 0.0
            return (v_env, target_stop, f"red_yellow_stop({best_color})")

        return (self.cfg.hard_speed_ceiling_mps, None, "")

    def _straighten_path_at_stopline(
        self,
        pts: Sequence[Point2D],
        s_tab: Sequence[float],
        s_ego: float,
        s_cut: float,
        active_lane_ids: Sequence[str],
    ) -> tuple[list[Point2D], list[float]]:
        from ..perception.geometry import cumulative_arc_lengths, point_at_arc_length

        kept: list[Point2D] = [pts[i] for i in range(len(pts)) if s_tab[i] <= s_cut - 0.10]
        anchor_s = clamp(s_cut - 0.4, min(s_ego, s_cut), s_tab[-1])
        ax, ay, ayaw = point_at_arc_length(pts, s_tab, anchor_s)
        if active_lane_ids and active_lane_ids[0] in self.graph.lanes:
            in_ln = self.graph.lanes[active_lane_ids[0]]
            if abs(wrap_pi(in_ln.end_yaw - ayaw)) <= math.radians(40.0):
                ayaw = in_ln.end_yaw
        kept.append((ax, ay))
        for step_m in (1.5, 3.0, 4.5, 6.0):
            kept.append((ax + math.cos(ayaw) * step_m, ay + math.sin(ayaw) * step_m))
        if len(kept) < 2:
            return (list(pts), list(s_tab))
        return (kept, cumulative_arc_lengths(kept))

    def _compute_task_terminal_envelope(
        self,
        ego: EgoKinematicState,
        task: CandidateTask,
        rem_path_m: float,
    ) -> tuple[float | None, float, str]:
        if any(tag in task.task_id for tag in ("explore_", "pre_explore_", "discover_")):
            # 盲区前沿飞掠巡检点并非真实停靠交互目标：保持巡航速度平顺掠过并无缝切换下一前沿点，杜绝 60+ 巡检点逐个刹停！
            return (None, self.cfg.hard_speed_ceiling_mps, "TRACK")
        d_goal = dist(ego.center_xy[0], ego.center_xy[1], task.goal_xy[0], task.goal_xy[1])
        d_eff = min(rem_path_m, d_goal) if rem_path_m > 0.5 else d_goal

        if task.kind in ("SIGNAL_ACTIVE", "SIGNAL_PRESTAGE"):
            # 驶入信号点 2.55m 内平顺停稳读取 key_visible 提交（路侧/中分带信号点需走到纵向最近投影点，不提前 1.5m 截停）
            if d_goal <= self.cfg.signal_interact_radius_m:
                return (0.0, 0.0, "HOLD")
            if d_eff <= 20.0:
                stop_d = max(0.0, rem_path_m - 0.15) if rem_path_m > 0.2 else max(0.0, d_goal - 1.2)
                v_env = max(1.6, math.sqrt(2.0 * 1.80 * stop_d)) if stop_d > 0.8 else math.sqrt(2.0 * 1.50 * stop_d)
                return (stop_d, v_env, "STOP")

        elif task.kind == "SCAN_RB":
            rb = self.world.roadblock
            d_rb = dist(ego.center_xy[0], ego.center_xy[1], rb.anchor[0], rb.anchor[1]) if (rb and rb.anchor) else d_goal
            if d_rb <= self.cfg.scan_interact_radius_m:
                return (0.0, 0.0, "HOLD")
            if d_eff <= 20.0:
                stop_d = max(0.0, rem_path_m - 0.25)
                v_env = max(1.6, math.sqrt(2.0 * 1.80 * stop_d)) if stop_d > 0.8 else math.sqrt(2.0 * 1.50 * stop_d)
                return (stop_d, v_env, "STOP")

        elif task.kind == "CHECKPOINT_O":
            # 必经点 O 要求进入 3m 范围并保持 >= 0.5s：进 2.2m 圈后稳停满 0.75s 自动拿 300 分
            if d_goal <= self.cfg.checkpoint_o_radius_m:
                return (0.0, 0.0, "HOLD")
            if d_eff <= 18.0:
                stop_d = max(0.0, rem_path_m - 0.20)
                v_env = max(1.6, math.sqrt(2.0 * 1.80 * stop_d)) if stop_d > 0.8 else math.sqrt(2.0 * 1.50 * stop_d)
                return (stop_d, v_env, "STOP")

        elif task.kind == "CO_OBS_BERTH":
            if d_goal <= 2.5:
                return (0.0, 0.0, "HOLD")
            if d_eff <= 16.0:
                stop_d = max(0.0, d_eff - 1.0)
                v_env = max(1.6, math.sqrt(2.0 * 1.80 * stop_d)) if stop_d > 0.8 else math.sqrt(2.0 * 1.50 * stop_d)
                return (stop_d, v_env, "STOP")

        elif task.kind == "JUNCTION_CROSS":
            # 若尚在预占位等待前车释放票据，则在预占位点平稳驻停
            if self.world.task_state.intersection_owner != ego.vehicle_id and not self.matrices.holds_central_ticket(ego.vehicle_id):
                if d_goal <= 2.5:
                    return (0.0, 0.0, "HOLD")
                if d_eff <= 18.0:
                    stop_d = max(0.0, d_eff - 1.2)
                    return (stop_d, math.sqrt(2.0 * 1.50 * stop_d), "STOP")

        elif task.kind == "BERTH_DELIVER":
            # 若泊位尚未收敛至精确等级，卡车在粗定位外围 14m 平稳降速待命；已精确解锁则在 34m 外提前平顺减速衔接 AdaptiveBerthDocker，杜绝干线高速冲过泊位！
            berth = self.world.berths.get(task.target_object_id)
            if berth is not None and not berth.is_exact:
                if d_goal <= 14.0:
                    return (0.0, 0.0, "HOLD")
                if d_eff <= 28.0:
                    stop_d = max(0.0, d_eff - 13.0)
                    return (stop_d, math.sqrt(2.0 * 1.45 * stop_d), "STOP")
            elif len(self.graph.lanes) >= 150 and berth is not None and berth.is_exact and d_eff <= 34.0:
                stop_d = max(0.0, rem_path_m - 0.15) if rem_path_m > 0.2 else max(0.0, d_goal - 0.15)
                v_env = max(1.65, math.sqrt(2.0 * 1.75 * stop_d)) if stop_d > 0.8 else math.sqrt(2.0 * 1.45 * stop_d)
                return (stop_d, v_env, "STOP")

        return (None, self.cfg.hard_speed_ceiling_mps, "TRACK")

    def _check_fleet_and_npc_spacing(
        self,
        ego: EgoKinematicState,
        task: CandidateTask,
        pts: Sequence[Point2D],
        s_tab: Sequence[float],
        s_ego: float,
        all_assignments: Mapping[str, CandidateTask],
    ) -> tuple[float, float | None, str]:
        """同走廊前车 IDM 跟驰 + 车队内部交叉轨迹按优先级礼让。"""
        v_cap = self.cfg.hard_speed_ceiling_mps
        stop_d: float | None = None
        reason = ""
        my_rank = self.matrices.vehicle_priority_rank(ego.vehicle_id, self.world, task.kind)

        # 1) 检查自车队友：同道跟驰或轨迹交叉低优先级让行
        for other_id, other in self.world.egos.items():
            if other_id == ego.vehicle_id:
                continue
            d_c = dist(ego.center_xy[0], ego.center_xy[1], other.center_xy[0], other.center_xy[1])
            if d_c > 32.0:
                continue
            proj_o = project_onto_path(pts, s_tab, other.center_xy[0], other.center_xy[1])
            ds = proj_o.s - s_ego - (ego.profile.half_length + other.profile.half_length)
            d_o_ortho = dist(other.center_xy[0], other.center_xy[1], proj_o.proj_x, proj_o.proj_y)
            same_corridor = d_o_ortho <= 0.5 * (ego.profile.width + other.profile.width) + 0.85

            if same_corridor and proj_o.s > s_ego + 0.5:
                heading_diff = abs(wrap_pi(other.pose.yaw - proj_o.path_yaw))
                if heading_diff <= math.radians(70.0):
                    # 同向跟驰
                    gap = max(0.0, ds)
                    desired_gap = self.cfg.ego_follow_min_gap_m + ego.speed_mps * self.cfg.ego_follow_time_headway_s
                    if gap <= self.cfg.ego_follow_min_gap_m * 0.65:
                        v_cap = 0.0
                        stop_d = max(0.0, gap - 1.5)
                        reason = f"follow_halt({other_id})"
                    elif gap < desired_gap + 6.0:
                        v_follow = max(0.0, other.speed_mps + 0.45 * (gap - desired_gap))
                        if v_follow < v_cap:
                            v_cap = v_follow
                            stop_d = max(0.0, gap - 2.5)
                            reason = f"follow_ego({other_id})"
                else:
                    # 对向相遇：低优先级自车提前驻停让高优先级自车绕过或先过窄段
                    other_kind = all_assignments[other_id].kind if other_id in all_assignments else ""
                    other_rank = self.matrices.vehicle_priority_rank(other_id, self.world, other_kind)
                    if my_rank > other_rank and ds <= 18.0:
                        v_cap = 0.0
                        stop_d = max(0.0, ds - 3.0)
                        reason = f"yield_oncoming_ego({other_id})"

            elif d_c <= 24.0:
                # 交叉路口汇合冲突检查：同时检验对方当前位置与前向 1.8s 预测轨迹是否横穿本车前向 18m 走廊
                other_kind = all_assignments[other_id].kind if other_id in all_assignments else ""
                other_rank = self.matrices.vehicle_priority_rank(other_id, self.world, other_kind)
                if my_rank > other_rank:
                    fwd_slice = [pts[i] for i in range(len(pts)) if s_ego <= s_tab[i] <= s_ego + 18.0]
                    if len(fwd_slice) >= 2:
                        conflict_s: float | None = None
                        for t_p in (0.0, 0.6, 1.2, 1.8):
                            ox_p = other.center_xy[0] + math.cos(other.pose.yaw) * other.speed_mps * t_p
                            oy_p = other.center_xy[1] + math.sin(other.pose.yaw) * other.speed_mps * t_p
                            if point_to_polyline_dist(ox_p, oy_p, fwd_slice) <= 4.6:
                                pr_conf = project_onto_path(pts, s_tab, ox_p, oy_p)
                                ds_conf = max(0.0, pr_conf.s - s_ego)
                                conflict_s = ds_conf if conflict_s is None else min(conflict_s, ds_conf)
                        if conflict_s is not None:
                            yield_stop = max(0.0, min(conflict_s, d_c) - 5.5)
                            v_yield = 0.0 if yield_stop <= 1.8 else math.sqrt(2.0 * 1.60 * (yield_stop - 1.0))
                            if v_yield < v_cap:
                                v_cap = v_yield
                                stop_d = yield_stop if stop_d is None else min(stop_d, yield_stop)
                                reason = f"yield_cross_ego({other_id})"

        # 2) 检查 30m 内动态社会车与行人跟驰/礼让
        for ob in self.world.obstacles.values():
            if ob.is_static:
                continue
            d_ob = dist(ego.center_xy[0], ego.center_xy[1], ob.x, ob.y)
            if d_ob > 28.0:
                continue
            proj_ob = project_onto_path(pts, s_tab, ob.x, ob.y)
            if proj_ob.s <= s_ego - 0.5:
                continue
            lat_thresh = 0.5 * (ego.profile.width + ob.width) + (1.25 if "ped" in ob.category else 0.70)
            if dist(ob.x, ob.y, proj_ob.proj_x, proj_ob.proj_y) <= lat_thresh:
                gap = max(0.0, proj_ob.s - s_ego - ego.profile.half_length - 0.5 * ob.length)
                if "ped" in ob.category or abs(wrap_pi(ob.yaw - proj_ob.path_yaw)) > math.radians(65.0):
                    # 横穿行人或横向动态车
                    if gap <= 12.0:
                        v_ped = 0.0 if gap <= 5.5 else math.sqrt(2.0 * 1.5 * (gap - 4.5))
                        if v_ped < v_cap:
                            v_cap = v_ped
                            stop_d = max(0.0, gap - 4.2)
                            reason = f"yield_npc({ob.object_id})"
                else:
                    # 同向动态前车跟驰
                    desired_gap = 6.0 + ego.speed_mps * 1.35
                    if gap <= 4.2:
                        v_cap = 0.0
                        stop_d = max(0.0, gap - 1.5)
                        reason = f"follow_npc_stop({ob.object_id})"
                    elif gap < desired_gap + 5.0:
                        vf = max(0.0, ob.speed_mps + 0.45 * (gap - desired_gap))
                        if vf < v_cap:
                            v_cap = vf
                            reason = f"follow_npc({ob.object_id})"

        return (v_cap, stop_d, reason)
