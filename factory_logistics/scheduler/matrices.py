"""HTML 6.3 六大在线矩阵建模引擎（A 拓扑 / O 占用 / C 代价瓶颈指派 / I 观测信息收敛 / M 互斥段锁 / P 时序预测）。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence

from ..config import LogisticsConfig
from ..perception.geometry import dist, project_onto_path, wrap_pi
from ..perception.world_state import EgoKinematicState, FleetWorldModel
from ..planning.road_graph import RoleIsolatedRoadGraph
from ..protocol.models import NormalizedJunctionArm, Point2D

INF = 1e9


@dataclass
class CandidateTask:
    task_id: str
    kind: str  # "SIGNAL_ACTIVE"|"SIGNAL_PRESTAGE"|"SCAN_RB"|"CHECKPOINT_O"|"CO_OBS_BERTH"|"JUNCTION_CROSS"|"BERTH_DELIVER"
    target_object_id: str
    goal_xy: Point2D
    allowed_roles: tuple[str, ...] = ("truck", "signal")
    preferred_role: str = ""
    priority_bonus_s: float = 0.0
    exclusive_vehicle_id: str = ""


@dataclass
class BerthInfoRecord:
    """矩阵 I 单泊位观测收敛记录（含时间窗有效性与跨车去重）。"""

    berth_id: str
    # vehicle_id -> last_granted_sim_time_s
    contributors_post_signal: dict[str, float] = field(default_factory=dict)
    contributors_pre_signal: dict[str, float] = field(default_factory=dict)

    def prune_expired(self, now_s: float, window_ttl_s: float) -> None:
        expired = [vid for vid, ts in self.contributors_post_signal.items() if now_s - ts > window_ttl_s]
        for vid in expired:
            del self.contributors_post_signal[vid]

    def record_submission(self, vehicle_id: str, now_s: float, all_signals_verified: bool) -> None:
        if all_signals_verified:
            self.contributors_post_signal[vehicle_id] = now_s
        else:
            self.contributors_pre_signal[vehicle_id] = now_s


def _max_bipartite_matching(adj: Sequence[Sequence[int]], n_right: int) -> dict[int, int]:
    """增广路求解二分图最大基数匹配，返回 `left_idx -> right_idx`。"""
    match_r = [-1] * n_right

    def _dfs(u: int, visited: list[bool]) -> bool:
        for v in adj[u]:
            if visited[v]:
                continue
            visited[v] = True
            if match_r[v] == -1 or _dfs(match_r[v], visited):
                match_r[v] = u
                return True
        return False

    for u in range(len(adj)):
        visited = [False] * n_right
        _dfs(u, visited)

    return {u: v for v, u in enumerate(match_r) if u != -1}


def _min_cost_max_matching(cost_matrix: Sequence[Sequence[float]], cap_tau: float) -> dict[int, int]:
    """在所有边权 `<= cap_tau` 的可行子图上求最大基数下的最小总代价指派（纯标准库实现，V<=8, T<=16 耗时 <0.05ms）。"""
    n_l = len(cost_matrix)
    n_r = len(cost_matrix[0]) if n_l > 0 else 0
    if n_l == 0 or n_r == 0:
        return {}

    # 构造带大常数偏移的方阵最小权完美匹配（Hungarian / Jonker-Volgenant 势能最短增广路）
    adj = [[j for j in range(n_r) if cost_matrix[i][j] <= cap_tau] for i in range(n_l)]
    card_match = _max_bipartite_matching(adj, n_r)
    target_k = len(card_match)
    if target_k == 0:
        return {}

    # N = max(n_l, n_r) + n_l（允许无法匹配的左节点以固定惩罚走虚拟槽位，精确锁定匹配基数为 target_k）
    n_dim = n_l + n_r
    unmatched_cost = 1e6
    forbidden_cost = 1e11

    mat: list[list[float]] = []
    for i in range(n_l):
        row: list[float] = []
        for j in range(n_r):
            c = cost_matrix[i][j]
            row.append(c if c <= cap_tau else forbidden_cost)
        for d in range(n_l):
            row.append(unmatched_cost if d == i else forbidden_cost)
        mat.append(row)

    # 标准 1-based Hungarian 势能法（行数 n_l <= 列数 n_dim）
    u = [0.0] * (n_l + 1)
    v = [0.0] * (n_dim + 1)
    p = [0] * (n_dim + 1)
    way = [0] * (n_dim + 1)

    for i in range(1, n_l + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (n_dim + 1)
        used = [False] * (n_dim + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            row_vals = mat[i0 - 1]
            for j in range(1, n_dim + 1):
                if not used[j]:
                    cur = row_vals[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_dim + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    result: dict[int, int] = {}
    for j in range(1, n_r + 1):
        if p[j] != 0:
            i_idx = p[j] - 1
            j_idx = j - 1
            if cost_matrix[i_idx][j_idx] <= cap_tau:
                result[i_idx] = j_idx
    return result if len(result) >= target_k else card_match


def solve_bottleneck_assignment(cost_matrix: Sequence[Sequence[float]]) -> dict[int, int]:
    """二分瓶颈指派（Makespan 最小化）：先求最大可匹配任务数 k_max 下的最小瓶颈阈值 tau*，再在 tau* 内求总代价最小匹配。"""
    n_l = len(cost_matrix)
    n_r = len(cost_matrix[0]) if n_l > 0 else 0
    if n_l == 0 or n_r == 0:
        return {}

    finite_vals = sorted({
        c
        for row in cost_matrix
        for c in row
        if c < INF * 0.5 and math.isfinite(c)
    })
    if not finite_vals:
        return {}

    full_adj = [[j for j in range(n_r) if cost_matrix[i][j] <= finite_vals[-1]] for i in range(n_l)]
    k_max = len(_max_bipartite_matching(full_adj, n_r))
    if k_max == 0:
        return {}

    lo, hi = 0, len(finite_vals) - 1
    best_tau = finite_vals[-1]
    while lo <= hi:
        mid = (lo + hi) // 2
        tau = finite_vals[mid]
        adj = [[j for j in range(n_r) if cost_matrix[i][j] <= tau] for i in range(n_l)]
        if len(_max_bipartite_matching(adj, n_r)) >= k_max:
            best_tau = tau
            hi = mid - 1
        else:
            lo = mid + 1

    return _min_cost_max_matching(cost_matrix, best_tau + 1e-6)


class SixMatrixEngine:
    """实时维护 A(拓扑) / O(占用) / C(代价) / I(观测收敛) / M(互斥段锁) / P(时序预测) 六大矩阵。"""

    def __init__(self, road_graph: RoleIsolatedRoadGraph, cfg: LogisticsConfig) -> None:
        self.graph = road_graph
        self.cfg = cfg

        # A / O: 动态封路与拥堵边权修正（带静态障碍物车道影响缓存，避免 522 道路每帧重复投影 OBB）
        self.visual_blocked_roads: set[str] = set()
        self.visual_blocked_lanes: set[str] = set()
        self.congestion_penalty_s: dict[str, float] = {}
        self._static_ob_effect_cache: dict[
            tuple[str, int, int],
            tuple[list[str], dict[str, float]],
        ] = {}

        # I: 各泊位观测信息收敛账本
        self.berth_info: dict[str, BerthInfoRecord] = {}

        # M: 中央路口预进近单票据锁与窄口段锁（防止对向卡车在错位窄口顶牛死锁）
        self.central_approach_ticket_holder: str = ""
        self.locked_junction_arm_by_truck: dict[str, NormalizedJunctionArm] = {}
        self.narrow_segment_locks: dict[str, str] = {}  # segment_key -> vehicle_id

        # C: 最新一轮代价矩阵快照（供 BEV 调试与审计展示）
        self.last_cost_matrix: list[list[float]] = []
        self.last_vehicle_order: list[str] = []
        self.last_task_order: list[str] = []

    @property
    def effective_blocked_roads(self) -> set[str]:
        return set(self.visual_blocked_roads)

    @property
    def effective_blocked_lanes(self) -> set[str]:
        return set(self.visual_blocked_lanes)

    def refresh(self, world: FleetWorldModel) -> None:
        """每帧根据最新观测与任务状态增量刷新 A / O / I / M 矩阵。"""
        # 1) 更新 A & O: 合并官方扫描公开的封闭道路 + 视觉发现的施工围挡/单车道锥桶占道代价
        self.visual_blocked_roads = set(world.blocked_road_ids)
        self.visual_blocked_lanes = set(world.blocked_lane_ids)
        self.congestion_penalty_s.clear()

        for ob in world.obstacles.values():
            if ob.is_closure_fence or ob.is_closure_anchor:
                ln = self.graph.find_nearest_lane(ob.x, ob.y, None, role="truck")
                if ln is not None:
                    proj = project_onto_path(ln.centerline, ln.s_table, ob.x, ob.y)
                    d_euc = dist(ob.x, ob.y, proj.proj_x, proj.proj_y)
                    if d_euc <= 0.5 * ln.width + 0.5 * ob.width + 0.35:
                        self.visual_blocked_lanes.add(ln.lane_id)
                        if ob.is_closure_anchor:
                            # 封闭区警示锥桶所在道路全段禁行，杜绝扫描前误闯封闭区触发归零
                            self.visual_blocked_roads.add(ln.road_id)
                        sibling_lids = self.graph.road_to_lanes.get(ln.road_id, [])
                        if sibling_lids and all(sl in self.visual_blocked_lanes for sl in sibling_lids):
                            self.visual_blocked_roads.add(ln.road_id)
                continue

            if ob.is_static:
                s_key = (ob.object_id, int(round(ob.x * 10.0)), int(round(ob.y * 10.0)))
                cached_eff = self._static_ob_effect_cache.get(s_key)
                if cached_eff is None:
                    b_lids: list[str] = []
                    p_lids: dict[str, float] = {}
                    ob_reach = 0.5 * max(ob.length, ob.width) + 4.5
                    ob_pts = ob.corners(pad_l=0.05, pad_w=0.05)
                    for ln in self.graph.lanes.values():
                        b0, b1, b2, b3 = ln.bbox
                        if ob.x < b0 - ob_reach or ob.x > b1 + ob_reach or ob.y < b2 - ob_reach or ob.y > b3 + ob_reach:
                            continue
                        c_projs = [project_onto_path(ln.centerline, ln.s_table, cx, cy) for cx, cy in ob_pts]
                        if any(abs(dist(cx, cy, pr.proj_x, pr.proj_y) - abs(pr.lat_err)) > 0.65 for (cx, cy), pr in zip(ob_pts, c_projs)):
                            continue
                        half_w = 0.5 * ln.width
                        d_lo = min(pr.lat_err for pr in c_projs)
                        d_hi = max(pr.lat_err for pr in c_projs)
                        if d_lo >= half_w - 0.08 or d_hi <= -half_w + 0.08:
                            continue
                        rem_single = max(d_lo - (-half_w), half_w - d_hi)
                        if rem_single < 2.68:
                            has_dash_sib = bool(
                                (ln.left_lane_id and ln.left_lane_id in self.graph.lanes)
                                or (ln.right_lane_id and ln.right_lane_id in self.graph.lanes)
                            )
                            if has_dash_sib:
                                pen = 14.0 if rem_single < 1.85 else 10.0
                                p_lids[ln.lane_id] = p_lids.get(ln.lane_id, 0.0) + pen
                            elif rem_single < 1.95:
                                b_lids.append(ln.lane_id)
                    cached_eff = (b_lids, p_lids)
                    self._static_ob_effect_cache[s_key] = cached_eff
                for bl in cached_eff[0]:
                    self.visual_blocked_lanes.add(bl)
                for pl, pv in cached_eff[1].items():
                    self.congestion_penalty_s[pl] = self.congestion_penalty_s.get(pl, 0.0) + pv
                continue

            # 2) 动态社会车拥堵附加耗时
            ln = self.graph.find_nearest_lane(ob.x, ob.y, ob.yaw, role="truck")
            if ln is not None:
                proj = project_onto_path(ln.centerline, ln.s_table, ob.x, ob.y)
                if dist(ob.x, ob.y, proj.proj_x, proj.proj_y) <= 0.5 * ln.width + 0.8:
                    self.congestion_penalty_s[ln.lane_id] = self.congestion_penalty_s.get(ln.lane_id, 0.0) + 2.5

        # 3) 更新 I: 维护泊位时间窗观测账本
        for bid in world.berths:
            rec = self.berth_info.get(bid)
            if rec is None:
                rec = BerthInfoRecord(berth_id=bid)
                self.berth_info[bid] = rec
            rec.prune_expired(world.sim_time_s, self.cfg.observation_window_ttl_s)

        # 4) 更新 M: 维护中央路口进近单票据锁（owner 绝对优先；未获 owner 前支持队首抢占防同进口道优先级反转死锁！）
        owner = world.task_state.intersection_owner
        pending_trucks = [
            vid
            for vid in world.truck_ids
            if vid not in world.completed_junction_trucks and vid in world.egos
        ]
        mc = self.graph.mutex_center

        if owner:
            self.central_approach_ticket_holder = owner
        else:
            if self.central_approach_ticket_holder:
                holder = self.central_approach_ticket_holder
                if holder in world.completed_junction_trucks:
                    ego_h = world.egos.get(holder)
                    if ego_h is None or mc is None or dist(ego_h.center_xy[0], ego_h.center_xy[1], mc[0], mc[1]) >= 14.5:
                        self.central_approach_ticket_holder = ""
                elif holder not in world.egos:
                    self.central_approach_ticket_holder = ""
                elif mc is not None and pending_trucks:
                    # 队首防死锁晋升：若另一辆待过岛卡车已排在当前持票卡车更靠近环岛进口的位置（领先 >3.5m），立即移交进近票据！
                    d_holder = dist(world.egos[holder].center_xy[0], world.egos[holder].center_xy[1], mc[0], mc[1])
                    closest_v = min(
                        pending_trucks,
                        key=lambda v: dist(world.egos[v].center_xy[0], world.egos[v].center_xy[1], mc[0], mc[1]),
                    )
                    d_closest = dist(world.egos[closest_v].center_xy[0], world.egos[closest_v].center_xy[1], mc[0], mc[1])
                    if closest_v != holder and d_closest + 3.5 < d_holder:
                        self.central_approach_ticket_holder = closest_v

            if not self.central_approach_ticket_holder and pending_trucks:
                if mc is not None:
                    pending_trucks.sort(key=lambda v: dist(world.egos[v].center_xy[0], world.egos[v].center_xy[1], mc[0], mc[1]))
                self.central_approach_ticket_holder = pending_trucks[0]

    def holds_central_ticket(self, vehicle_id: str) -> bool:
        return (not self.central_approach_ticket_holder) or (self.central_approach_ticket_holder == vehicle_id)

    def vehicle_priority_rank(self, vid: str, world: FleetWorldModel, assigned_kind: str = "") -> tuple[int, str]:
        """数值越小路权越高：持互斥锁过路口卡车(0) > 持进近票据卡车(1) > 运输卡车(2) > 执行关键任务信号车(3) > 协观/空闲车(4)。"""
        if world.task_state.intersection_owner == vid:
            return (0, vid)
        ego = world.egos.get(vid)
        if ego is not None and ego.role == "truck":
            if self.central_approach_ticket_holder == vid and vid not in world.completed_junction_trucks:
                return (1, vid)
            return (2, vid)
        if assigned_kind in ("SIGNAL_ACTIVE", "SCAN_RB", "CHECKPOINT_O"):
            return (3, vid)
        return (4, vid)

    def build_cost_matrix_and_assign(
        self,
        vehicles: Sequence[EgoKinematicState],
        tasks: Sequence[CandidateTask],
        world: FleetWorldModel,
        *,
        stalled_penalties: Mapping[tuple[str, str], float] | None = None,
    ) -> dict[str, CandidateTask]:
        """构造 V x T 代价矩阵 C 并执行瓶颈指派（Makespan 最小化 + 总耗时最小平局择优）。"""
        if not vehicles or not tasks:
            self.last_cost_matrix = []
            return {}

        cost_mat: list[list[float]] = []
        for ego in vehicles:
            row: list[float] = []
            for task in tasks:
                if ego.role not in task.allowed_roles:
                    row.append(INF)
                    continue
                if task.exclusive_vehicle_id and task.exclusive_vehicle_id != ego.vehicle_id:
                    row.append(INF)
                    continue
                forbid_m = (ego.role != "truck") or (
                    task.kind not in ("JUNCTION_CROSS", "BERTH_DELIVER")
                    and world.task_state.intersection_owner != ego.vehicle_id
                )
                eta = self.graph.estimate_eta(
                    ego.role,
                    ego.center_xy,
                    ego.pose.yaw,
                    task.goal_xy,
                    blocked_roads=self.visual_blocked_roads,
                    blocked_lanes=self.visual_blocked_lanes,
                    congestion_penalty_s=self.congestion_penalty_s,
                    forbid_central_mutex=forbid_m,
                )
                if not math.isfinite(eta):
                    # 若目标位于路侧停车坪外侧微偏点，退回欧氏距离/保守速度估算
                    d_euc = dist(ego.center_xy[0], ego.center_xy[1], task.goal_xy[0], task.goal_xy[1])
                    eta = d_euc / 4.0 + 12.0
                role_bias = -2.0 if (task.preferred_role and ego.role == task.preferred_role) else 0.0
                if (
                    task.preferred_role == "signal"
                    and ego.role == "truck"
                    and not task.exclusive_vehicle_id
                    and len(world.signal_car_ids) >= 2
                ):
                    # 多信号车阵容下，仅当运输车顺路且比所有信号车快 >=22s（且尚未在环岛进口就位或已过岛）时才顺带确认信号/扫码
                    mc_pt = self.graph.mutex_center
                    near_mutex = mc_pt is not None and dist(
                        ego.center_xy[0], ego.center_xy[1], mc_pt[0], mc_pt[1]
                    ) <= self.graph.mutex_radius_m + 18.0
                    if ego.vehicle_id in world.completed_junction_trucks or near_mutex:
                        role_bias += 90.0
                    else:
                        role_bias += 22.0
                stall_pen = stalled_penalties.get((ego.vehicle_id, task.task_id), 0.0) if stalled_penalties else 0.0
                total_c = max(0.05, eta + role_bias - task.priority_bonus_s + stall_pen)
                row.append(total_c)
            cost_mat.append(row)

        self.last_cost_matrix = cost_mat
        self.last_vehicle_order = [v.vehicle_id for v in vehicles]
        self.last_task_order = [t.task_id for t in tasks]

        matched_idx = solve_bottleneck_assignment(cost_mat)
        return {vehicles[v_i].vehicle_id: tasks[t_i] for v_i, t_i in matched_idx.items()}

    def check_roundabout_entry_yield(
        self,
        ego: EgoKinematicState,
        world: FleetWorldModel,
        route_lane_ids: Sequence[str],
    ) -> tuple[bool, float]:
        """矩阵 P 环岛让行时机窗判定：即将进入环岛车道且岛内左前方 18m 有绕行车辆时线前减速礼让。"""
        if not route_lane_ids:
            return (False, 0.0)
        cur_ln = self.graph.lanes.get(route_lane_ids[0])
        if cur_ln is None or cur_ln.is_roundabout:
            return (False, 0.0)
        entering_rb = any(
            (lid in self.graph.lanes and self.graph.lanes[lid].is_roundabout)
            for lid in route_lane_ids[1:3]
        )
        if not entering_rb:
            return (False, 0.0)

        end_pt = cur_ln.centerline[-1]
        d_entry = dist(ego.front_xy[0], ego.front_xy[1], end_pt[0], end_pt[1])
        if d_entry > 14.0:
            return (False, 0.0)

        # 检查岛内动态社会车与更高优先级自车
        for ob in world.obstacles.values():
            if ob.is_static or ob.speed_mps < 0.5:
                continue
            d_ob = dist(end_pt[0], end_pt[1], ob.x, ob.y)
            if d_ob <= 16.0:
                px, py, _ = ob.predict_pose(1.8)
                if dist(end_pt[0], end_pt[1], px, py) < d_ob and dist(end_pt[0], end_pt[1], px, py) <= 9.0:
                    return (True, max(0.5, d_entry - 1.2))

        for other_id, other in world.egos.items():
            if other_id == ego.vehicle_id or other.speed_mps < 0.4:
                continue
            other_ln = self.graph.find_nearest_lane(other.center_xy[0], other.center_xy[1], other.pose.yaw, role=other.role)
            if other_ln is not None and other_ln.is_roundabout:
                if dist(end_pt[0], end_pt[1], other.center_xy[0], other.center_xy[1]) <= 13.0:
                    return (True, max(0.5, d_entry - 1.5))

        return (False, 0.0)
