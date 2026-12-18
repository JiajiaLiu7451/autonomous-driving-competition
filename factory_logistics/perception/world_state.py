"""多车世界状态融合层：动态发现任务对象（零硬编码坐标）、异构车辆运动学滤波与跨车障碍物跟踪。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence

from ..config import LogisticsConfig, VehicleProfile
from ..protocol.models import (
    NormalizedEvent,
    NormalizedObservation,
    NormalizedObstacle,
    NormalizedPose,
    NormalizedSharedObject,
    NormalizedSpeedZone,
    NormalizedStaticData,
    NormalizedTaskDefinition,
    NormalizedTaskState,
    NormalizedTrafficSignal,
    NormalizedVehicleState,
    Point2D,
)
from .geometry import (
    clamp,
    compute_vehicle_reference_points,
    dist,
    obb_corners,
    polygon_centroid,
    project_onto_path,
    wrap_pi,
)


@dataclass
class EgoKinematicState:
    """单辆受控自车的滤波状态与任务进度跟踪器。"""

    vehicle_id: str
    role: str
    profile: VehicleProfile
    pose: NormalizedPose = field(default_factory=NormalizedPose)
    rear_xy: Point2D = (0.0, 0.0)
    center_xy: Point2D = (0.0, 0.0)
    front_xy: Point2D = (0.0, 0.0)
    speed_mps: float = 0.0
    accel_mps2: float = 0.0
    raw_state: str = "Moving"
    corners: list[Point2D] = field(default_factory=list)

    # 卡死检测与必经点 O 保持计时
    stall_anchor_xy: Point2D | None = None
    stall_since_s: float = 0.0
    stalled_duration_s: float = 0.0
    checkpoint_o_enter_s: float | None = None
    checkpoint_o_dwell_s: float = 0.0

    # 1D [v, a] 轻量滤波与坐标系运动极性在线标定内部缓存
    _prev_v: float | None = None
    _calib_origin_xy: Point2D | None = None


@dataclass
class TrackedObstacle:
    """跨车融合后的静态/动态障碍物状态（支撑矩阵 O 与矩阵 P）。"""

    object_id: str
    category: str
    x: float
    y: float
    yaw: float
    length: float
    width: float
    vx: float
    vy: float
    speed_mps: float
    is_static: bool
    is_closure_fence: bool
    is_closure_anchor: bool
    last_seen_s: float
    observed_by: set[str] = field(default_factory=set)

    def corners(self, pad_l: float = 0.0, pad_w: float = 0.0) -> list[Point2D]:
        return obb_corners(
            self.x,
            self.y,
            self.yaw,
            max(0.25, self.length + 2.0 * pad_l),
            max(0.25, self.width + 2.0 * pad_w),
        )

    def predict_pose(self, horizon_s: float) -> tuple[float, float, float]:
        if self.is_static or self.speed_mps < 0.08 or horizon_s <= 0.0:
            return (self.x, self.y, self.yaw)
        return (self.x + self.vx * horizon_s, self.y + self.vy * horizon_s, self.yaw)


@dataclass
class SignalTarget:
    object_id: str
    order_index: int
    verified: bool = False
    position: Point2D | None = None
    uncertainty_region: list[Point2D] = field(default_factory=list)
    key_hints_by_vehicle: dict[str, str] = field(default_factory=dict)  # vehicle_id -> hint (仅当 key_visible)

    @property
    def anchor(self) -> Point2D | None:
        return self.position or polygon_centroid(self.uncertainty_region)


@dataclass
class RoadblockTarget:
    object_id: str
    active: bool = False
    scanned: bool = False
    position: Point2D | None = None
    uncertainty_region: list[Point2D] = field(default_factory=list)
    closed_road_ids: list[str] = field(default_factory=list)
    closed_lane_ids: list[str] = field(default_factory=list)
    visible_by_vehicles: dict[str, float] = field(default_factory=dict)  # vehicle_id -> distance_m

    @property
    def anchor(self) -> Point2D | None:
        return self.position or polygon_centroid(self.uncertainty_region)


@dataclass
class BerthTarget:
    object_id: str
    information_level: str = "coarse"
    information_level_index: int = 0
    valid_observations: int = 0
    required_observations: int = 2
    position: Point2D | None = None
    yaw: float | None = None
    uncertainty_region: list[Point2D] = field(default_factory=list)
    delivered_by: str = ""
    auto_exact_without_obs: bool = False
    # vehicle_id -> (observation_token, observed_at_seconds)
    fresh_tokens: dict[str, tuple[str, float]] = field(default_factory=dict)

    @property
    def is_exact(self) -> bool:
        lvl = self.information_level.lower()
        if lvl in ("exact", "precise", "lv3", "unlocked", "public", "confirmed"):
            return True
        if self.auto_exact_without_obs and self.position is not None:
            return True
        if self.required_observations > 0 and self.valid_observations >= self.required_observations and self.position is not None:
            return True
        return False

    @property
    def is_delivered(self) -> bool:
        return bool(self.delivered_by)

    @property
    def anchor(self) -> Point2D | None:
        return self.position or polygon_centroid(self.uncertainty_region)


@dataclass
class CheckpointTarget:
    object_id: str
    position: Point2D | None = None
    uncertainty_region: list[Point2D] = field(default_factory=list)
    completed: bool = False

    @property
    def anchor(self) -> Point2D | None:
        return self.position or polygon_centroid(self.uncertainty_region)


class FleetWorldModel:
    """统一的多车感知与任务状态融合中心（只读 API 模型，绝不写死任何固定坐标或车名）。"""

    def __init__(
        self,
        task_def: NormalizedTaskDefinition,
        static_data: NormalizedStaticData,
        cfg: LogisticsConfig,
    ) -> None:
        self.task_def = task_def
        self.static_data = static_data
        self.cfg = cfg

        self.sim_time_s: float = 0.0
        self.frame_index: int = 0
        self.last_event_seq: int = 0

        self.profiles: dict[str, VehicleProfile] = {}
        self.egos: dict[str, EgoKinematicState] = {}
        self.obstacles: dict[str, TrackedObstacle] = {}
        self.traffic_signals_by_road: dict[str, NormalizedTrafficSignal] = {}
        self.traffic_signals_by_group: dict[str, NormalizedTrafficSignal] = {}

        # 任务目标动态注册表
        self.signals: list[SignalTarget] = []
        self.roadblock: RoadblockTarget | None = None
        self.berths: dict[str, BerthTarget] = {}
        self.checkpoint_o: CheckpointTarget | None = None
        self.intersection_id: str = "Intersection_Center"

        # 任务完成账本（由 TaskState + interact 返回 + get_events 联合交叉确认）
        self.task_state: NormalizedTaskState = NormalizedTaskState()
        self.blocked_road_ids: set[str] = set()
        self.blocked_lane_ids: set[str] = set()
        self.completed_junction_trucks: set[str] = set()
        self.delivered_berth_by_truck: dict[str, str] = {}  # truck_id -> berth_id
        self.confirmed_signal_ids: set[str] = set()
        self.event_history: list[NormalizedEvent] = []
        self.dynamic_speed_zones: dict[str, NormalizedSpeedZone] = {}
        self.ignored_obstacle_ids: set[str] = set()
        self.spawn_positions: dict[str, Point2D] = {}
        self.closure_hint_points: list[Point2D] = []
        self.has_roadblock_objective: bool = False
        self.expected_berth_count: int = 0

        # 左/右手坐标系航向与转向极性自动标定（兼容 MetaCar 左手系 ori_z=-1/-1 与右手系 +1/+1）
        cs = (static_data.coordinate_system or task_def.coordinate_system or "").lower()
        if abs(cfg.yaw_sign) > 0.1:
            self.effective_yaw_sign: float = -1.0 if cfg.yaw_sign < 0 else 1.0
            self._yaw_sign_locked: bool = True
        elif any(k in cs for k in ("left", "unity", "ue", "lhs")):
            self.effective_yaw_sign = -1.0
            self._yaw_sign_locked = False
        else:
            self.effective_yaw_sign = 1.0
            self._yaw_sign_locked = False

        if abs(cfg.steer_sign) > 0.1:
            self.effective_steer_sign: float = -1.0 if cfg.steer_sign < 0 else 1.0
            self._steer_sign_locked: bool = True
        else:
            self.effective_steer_sign = self.effective_yaw_sign
            self._steer_sign_locked = False
        self._spawn_lane_calibrated: bool = False

        self._init_profiles_and_static()
        self._init_targets_from_task()

    @property
    def requires_berth_observation_report(self) -> bool:
        return (not self.task_def.allowed_actions) or ("report_observation" in self.task_def.allowed_actions)

    @property
    def truck_ids(self) -> list[str]:
        return [vid for vid, p in self.profiles.items() if p.is_truck]

    @property
    def signal_car_ids(self) -> list[str]:
        return [vid for vid, p in self.profiles.items() if not p.is_truck]

    @property
    def active_signal(self) -> SignalTarget | None:
        for sig in self.signals:
            if not sig.verified:
                return sig
        return None

    @property
    def upcoming_signals(self) -> list[SignalTarget]:
        rem = [s for s in self.signals if not s.verified]
        return rem[1:] if len(rem) > 1 else []

    def _init_profiles_and_static(self) -> None:
        raw_vehicles = list(self.static_data.vehicles) or list(self.task_def.vehicles)
        for i, rv in enumerate(raw_vehicles):
            prof = VehicleProfile.from_static_vehicle(rv, default_id=f"veh_{i}")
            self.profiles[prof.vehicle_id] = prof
        self.cfg.vehicle_profiles = dict(self.profiles)

        if self.static_data.junction_arms:
            jid = self.static_data.junction_arms[0].junction_id
            if jid:
                self.intersection_id = jid

        for sobj in self.static_data.static_objects:
            syaw = (
                wrap_pi(math.radians(self.effective_yaw_sign * sobj.raw_ori_z_deg))
                if sobj.raw_ori_z_deg is not None
                else sobj.yaw
            )
            if sobj.speed_limit_mps is not None:
                self._register_speed_sign_zone(sobj.object_id, sobj.x, sobj.y, sobj.speed_limit_mps, syaw)
            if sobj.is_non_collidable:
                continue
            if sobj.is_closure_fence or sobj.is_closure_anchor:
                self.closure_hint_points.append((sobj.x, sobj.y))
                self.has_roadblock_objective = True
            self.obstacles[sobj.object_id] = TrackedObstacle(
                object_id=sobj.object_id,
                category=sobj.category,
                x=sobj.x,
                y=sobj.y,
                yaw=syaw,
                length=sobj.length,
                width=sobj.width,
                vx=0.0,
                vy=0.0,
                speed_mps=0.0,
                is_static=True,
                is_closure_fence=sobj.is_closure_fence,
                is_closure_anchor=sobj.is_closure_anchor,
                last_seen_s=0.0,
            )

    def _register_speed_sign_zone(
        self,
        sign_id: str,
        sx: float,
        sy: float,
        limit_mps: float,
        yaw: float | None = None,
    ) -> None:
        zid = f"dyn_sign_{sign_id}"
        if zid in self.dynamic_speed_zones:
            return
        if yaw is not None and abs(yaw) > 1e-6:
            # 沿限速牌朝向覆盖路牌前后共 42m x 18m 走廊，防止驶过路牌后提前恢复高速触发区内超速
            cx = sx + 12.0 * math.cos(yaw)
            cy = sy + 12.0 * math.sin(yaw)
            poly = obb_corners(cx, cy, yaw, 42.0, 18.0)
        else:
            poly = [
                (sx - 14.0, sy - 14.0),
                (sx + 14.0, sy - 14.0),
                (sx + 14.0, sy + 14.0),
                (sx - 14.0, sy + 14.0),
            ]
        self.dynamic_speed_zones[zid] = NormalizedSpeedZone(
            zone_id=zid,
            polygon=poly,
            limit_mps=limit_mps,
            warning_m=24.0,
        )

    def _classify_shared_kind(self, obj: NormalizedSharedObject) -> str:
        t = obj.object_type.lower()
        oid = obj.object_id.lower()
        disp = obj.display_name.lower()
        if obj.parking_area_id or obj.slot:
            return "berth"
        if any(k in t for k in ("berth", "destination", "parking", "dock", "delivery", "bay", "slot", "unload")):
            return "berth"
        if any(k in t for k in ("signal", "beacon", "key")):
            return "signal"
        if any(k in t for k in ("roadblock", "block", "scan", "closure")):
            return "roadblock"
        if any(k in t for k in ("checkpoint", "waypoint", "must_pass")):
            return "checkpoint"
        if any(k in t for k in ("intersection", "junction", "mutex", "roundabout")):
            return "intersection"
        if any(k in disp for k in ("泊位", "车位", "月台", "交付")):
            return "berth"
        if any(k in disp for k in ("信号", "验证码", "铭牌")):
            return "signal"
        if any(k in disp for k in ("路障", "扫描", "封路")):
            return "roadblock"
        if any(k in disp for k in ("必经",)):
            return "checkpoint"
        if any(k in disp for k in ("环岛", "中央路口", "互斥")):
            return "intersection"
        if oid in ("a", "b", "c") or "signal" in oid or "beacon" in oid:
            return "signal"
        if "roadblock" in oid or oid == "f":
            return "roadblock"
        if oid in ("d", "e") or "berth" in oid or "dest" in oid:
            return "berth"
        if oid == "o" or "checkpoint" in oid:
            return "checkpoint"
        return t

    def _signal_sort_key(self, oid: str, order_idx: int) -> tuple[int, str]:
        low = oid.lower()
        for rank, tag in enumerate(("signal_a", "beacon_a", "_a", "a")):
            if low == tag or low.endswith(f"_{tag[-1]}"):
                return (rank if len(tag) == 1 else 0, oid)
        if low.endswith("b"):
            return (1, oid)
        if low.endswith("c"):
            return (2, oid)
        return (10 + order_idx, oid)

    def _init_targets_from_task(self) -> None:
        sig_map: dict[str, SignalTarget] = {}
        for idx, sh in enumerate(self.task_def.shared_task_objects):
            kind = self._classify_shared_kind(sh)
            if kind == "signal":
                sig_map[sh.object_id] = SignalTarget(
                    object_id=sh.object_id,
                    order_index=sh.order_index if sh.order_index else idx,
                    position=sh.position,
                    uncertainty_region=list(sh.uncertainty_region),
                )
            elif kind == "roadblock":
                self.roadblock = RoadblockTarget(
                    object_id=sh.object_id,
                    position=sh.position,
                    uncertainty_region=list(sh.uncertainty_region),
                    closed_road_ids=list(sh.road_ids),
                    closed_lane_ids=list(sh.lane_ids),
                )
            elif kind == "berth":
                no_obs_req = not self.requires_berth_observation_report
                self.berths[sh.object_id] = BerthTarget(
                    object_id=sh.object_id,
                    information_level=sh.information_level,
                    information_level_index=sh.information_level_index,
                    valid_observations=sh.valid_observations,
                    required_observations=0 if no_obs_req else sh.required_observations,
                    position=sh.position,
                    yaw=sh.yaw,
                    uncertainty_region=list(sh.uncertainty_region),
                    auto_exact_without_obs=no_obs_req,
                )
            elif kind == "checkpoint":
                self.checkpoint_o = CheckpointTarget(
                    object_id=sh.object_id,
                    position=sh.position,
                    uncertainty_region=list(sh.uncertainty_region),
                )
            elif kind == "intersection":
                self.intersection_id = sh.object_id

        # 补充从 objectives 中统计本局是否包含封路扫描及预期泊位交付总数（当‘指定泊位待公开’尚未出现在 shared_task_objects 时绝不漏巡检，也不注入伪 ID）
        berth_obj_count = 0
        for idx, obj in enumerate(self.task_def.objectives):
            ot = obj.objective_type.lower()
            oid = obj.object_id or obj.objective_id
            has_explicit_oid = bool(obj.object_id and obj.object_id != obj.objective_id)
            if ("signal" in ot or "key" in ot) and has_explicit_oid and oid not in sig_map:
                sig_map[oid] = SignalTarget(object_id=oid, order_index=obj.order_index or idx)
            elif "scan" in ot or "roadblock" in ot or "closure" in ot:
                self.has_roadblock_objective = True
                if self.roadblock is None and has_explicit_oid:
                    self.roadblock = RoadblockTarget(object_id=oid)
            elif any(k in ot for k in ("berth", "deliver", "park", "destination", "unload")):
                berth_obj_count += 1
                if has_explicit_oid and oid not in self.berths:
                    no_obs_req = not self.requires_berth_observation_report
                    self.berths[oid] = BerthTarget(
                        object_id=oid,
                        required_observations=0 if no_obs_req else 2,
                        auto_exact_without_obs=no_obs_req,
                    )
            elif ("checkpoint" in ot or "must_pass" in ot or oid.upper() == "O") and self.checkpoint_o is None:
                if has_explicit_oid or oid.upper() == "O":
                    self.checkpoint_o = CheckpointTarget(object_id=oid)
            elif "intersection" in ot or "junction" in ot:
                if oid and "center" in oid.lower():
                    self.intersection_id = oid

        if (
            self.roadblock is not None
            or self.closure_hint_points
            or ("scan" in self.task_def.allowed_actions and not self.task_def.objectives and len(sig_map) >= 1)
        ):
            self.has_roadblock_objective = True
        self.expected_berth_count = max(len(self.berths), berth_obj_count, 1)
        self.signals = sorted(sig_map.values(), key=lambda s: self._signal_sort_key(s.object_id, s.order_index))

    def update(
        self,
        sim_time_s: float,
        dt: float,
        vehicle_states: Sequence[NormalizedVehicleState],
        task_state: NormalizedTaskState,
        observations: Mapping[str, NormalizedObservation],
        new_events: Sequence[NormalizedEvent] = (),
    ) -> None:
        """执行一帧全车队感知、任务进度与动态障碍物增量融合。"""
        eff_dt = clamp(dt, 0.01, 0.50)
        if task_state.elapsed_seconds > 0.0:
            self.sim_time_s = task_state.elapsed_seconds
        else:
            self.sim_time_s = sim_time_s
        self.frame_index += 1
        self.task_state = task_state

        for ev in new_events:
            self.last_event_seq = max(self.last_event_seq, ev.sequence)
            self.event_history.append(ev)
            self._ingest_event(ev)

        self._update_egos(vehicle_states, eff_dt)
        self._sync_shared_objects(task_state)
        self._fuse_observations(observations, eff_dt)
        self._update_checkpoint_o_dwell(eff_dt)

    def _ingest_event(self, ev: NormalizedEvent) -> None:
        et = ev.event_type.lower()
        msg = ev.message.lower()
        if ("checkpoint" in et or "checkpoint" in msg or ev.object_id.upper() == "O") and (
            "complete" in et or "score" in et or "pass" in msg or "到达" in ev.message or "完成" in ev.message
        ):
            if self.checkpoint_o is not None:
                self.checkpoint_o.completed = True
        if ("release" in et or "junction_complete" in et) and ev.vehicle_id:
            self.completed_junction_trucks.add(ev.vehicle_id)
        if ("deliver" in et) and ("success" in et or "complete" in et or "granted" in msg or "成功" in ev.message):
            if ev.vehicle_id and ev.object_id:
                self.delivered_berth_by_truck[ev.vehicle_id] = ev.object_id
                if ev.object_id in self.berths:
                    self.berths[ev.object_id].delivered_by = ev.vehicle_id

    def _apply_yaw_sign_to_static_obstacles(self) -> None:
        for sobj in self.static_data.static_objects:
            if sobj.raw_ori_z_deg is not None and sobj.object_id in self.obstacles:
                self.obstacles[sobj.object_id].yaw = wrap_pi(
                    math.radians(self.effective_yaw_sign * sobj.raw_ori_z_deg)
                )

    def _maybe_calibrate_yaw_sign_at_spawn(self, vehicle_states: Sequence[NormalizedVehicleState]) -> None:
        if self._yaw_sign_locked or self._spawn_lane_calibrated or not self.static_data.roads:
            return
        self._spawn_lane_calibrated = True
        err_pos = 0.0
        err_neg = 0.0
        votes = 0
        for vs in vehicle_states:
            deg = vs.pose.raw_ori_z_deg
            if deg is None or abs(math.sin(math.radians(deg))) < 0.22:
                continue
            best_d = float("inf")
            best_lyaw: float | None = None
            for road in self.static_data.roads:
                for ln in road.lanes:
                    if len(ln.centerline) < 2:
                        continue
                    s_tab = [0.0]
                    for k in range(1, len(ln.centerline)):
                        s_tab.append(s_tab[-1] + dist(ln.centerline[k - 1][0], ln.centerline[k - 1][1], ln.centerline[k][0], ln.centerline[k][1]))
                    pr = project_onto_path(ln.centerline, s_tab, vs.pose.x, vs.pose.y)
                    d = dist(vs.pose.x, vs.pose.y, pr.proj_x, pr.proj_y)
                    if d < best_d:
                        best_d = d
                        best_lyaw = pr.path_yaw
            if best_lyaw is not None and best_d <= 3.5:
                y_plus = wrap_pi(math.radians(deg))
                y_minus = wrap_pi(math.radians(-deg))
                err_pos += abs(wrap_pi(y_plus - best_lyaw))
                err_neg += abs(wrap_pi(y_minus - best_lyaw))
                votes += 1
        if votes > 0 and err_neg + 0.35 < err_pos:
            self.effective_yaw_sign = -1.0
            if not self._steer_sign_locked:
                self.effective_steer_sign = -1.0
            self._apply_yaw_sign_to_static_obstacles()
            print(f"[标定自检] 出生车道航向对齐识别为左手镜像系 -> yaw_sign=-1.0, steer_sign={self.effective_steer_sign:+.1f}", flush=True)
        elif votes > 0 and err_pos + 0.35 < err_neg:
            self.effective_yaw_sign = 1.0
            if not self._steer_sign_locked:
                self.effective_steer_sign = 1.0
            self._apply_yaw_sign_to_static_obstacles()

    def _update_egos(self, vehicle_states: Sequence[NormalizedVehicleState], dt: float) -> None:
        self._maybe_calibrate_yaw_sign_at_spawn(vehicle_states)
        for vs in vehicle_states:
            vid = vs.vehicle_id
            prof = self.profiles.get(vid)
            if prof is None:
                prof = VehicleProfile(
                    vehicle_id=vid,
                    role=vs.role,
                    length=6.80 if vs.role == "truck" else 4.60,
                    width=2.50 if vs.role == "truck" else 1.92,
                    wheelbase=4.20 if vs.role == "truck" else 2.80,
                )
                self.profiles[vid] = prof

            ego = self.egos.get(vid)
            if ego is None:
                ego = EgoKinematicState(vehicle_id=vid, role=prof.role, profile=prof)
                self.egos[vid] = ego

            # 若位姿源自 PoseGnss.ori_z（角度），在第一辆车前进位移 >= 0.38m 时用真实位移向量终极锁定左/右手极性
            eff_pose = vs.pose
            if eff_pose.raw_ori_z_deg is not None:
                if ego._calib_origin_xy is None:
                    ego._calib_origin_xy = (eff_pose.x, eff_pose.y)
                elif (not self._yaw_sign_locked) and vs.speed_mps > 0.25:
                    dx_m = eff_pose.x - ego._calib_origin_xy[0]
                    dy_m = eff_pose.y - ego._calib_origin_xy[1]
                    moved_m = math.hypot(dx_m, dy_m)
                    if moved_m >= 0.38:
                        true_yaw = math.atan2(dy_m, dx_m)
                        deg_now = eff_pose.raw_ori_z_deg
                        if abs(math.sin(true_yaw)) > 0.20 or abs(math.sin(math.radians(deg_now))) > 0.20:
                            e_plus = abs(wrap_pi(true_yaw - math.radians(deg_now)))
                            e_minus = abs(wrap_pi(true_yaw - math.radians(-deg_now)))
                            if e_minus + 0.35 < e_plus:
                                self.effective_yaw_sign = -1.0
                                self._yaw_sign_locked = True
                                if not self._steer_sign_locked:
                                    self.effective_steer_sign = -1.0
                                self._apply_yaw_sign_to_static_obstacles()
                                print(
                                    f"[标定自检] 运动位移终极锁定左手镜像系 ({vid}) -> yaw_sign=-1.0, steer_sign={self.effective_steer_sign:+.1f}",
                                    flush=True,
                                )
                            elif e_plus + 0.35 < e_minus:
                                self.effective_yaw_sign = 1.0
                                self._yaw_sign_locked = True
                                if not self._steer_sign_locked:
                                    self.effective_steer_sign = 1.0
                                self._apply_yaw_sign_to_static_obstacles()
                        ego._calib_origin_xy = (eff_pose.x, eff_pose.y)

                eff_pose = NormalizedPose(
                    x=eff_pose.x,
                    y=eff_pose.y,
                    z=eff_pose.z,
                    yaw=wrap_pi(math.radians(self.effective_yaw_sign * eff_pose.raw_ori_z_deg)),
                    raw_ori_z_deg=eff_pose.raw_ori_z_deg,
                    vel_xy=eff_pose.vel_xy,
                )

            prev_v = ego._prev_v if ego._prev_v is not None else vs.speed_mps
            raw_acc = clamp((vs.speed_mps - prev_v) / max(0.02, dt), -12.0, 12.0)
            ego.accel_mps2 = 0.72 * ego.accel_mps2 + 0.28 * raw_acc
            ego._prev_v = vs.speed_mps

            ego.pose = eff_pose
            ego.speed_mps = vs.speed_mps
            ego.raw_state = vs.state
            ego.rear_xy, ego.center_xy, ego.front_xy = compute_vehicle_reference_points(eff_pose, prof)
            ego.corners = obb_corners(ego.center_xy[0], ego.center_xy[1], eff_pose.yaw, prof.length, prof.width)
            if vid not in self.spawn_positions:
                self.spawn_positions[vid] = ego.center_xy

            if ego.stall_anchor_xy is None:
                ego.stall_anchor_xy = ego.center_xy
                ego.stall_since_s = self.sim_time_s
                ego.stalled_duration_s = 0.0
            else:
                moved = dist(ego.center_xy[0], ego.center_xy[1], ego.stall_anchor_xy[0], ego.stall_anchor_xy[1])
                if moved >= self.cfg.stall_disp_thresh_m:
                    ego.stall_anchor_xy = ego.center_xy
                    ego.stall_since_s = self.sim_time_s
                    ego.stalled_duration_s = 0.0
                else:
                    ego.stalled_duration_s = max(0.0, self.sim_time_s - ego.stall_since_s)

    def _ingest_shared_object(self, sh: NormalizedSharedObject, ts: NormalizedTaskState | None = None) -> None:
        kind = self._classify_shared_kind(sh)
        rb_active_flag = ts.roadblock_active if ts is not None else False
        rb_scanned_flag = ts.roadblock_scanned if ts is not None else False
        if kind == "signal":
            sig = next((s for s in self.signals if s.object_id == sh.object_id), None)
            if sig is None:
                sig = SignalTarget(object_id=sh.object_id, order_index=len(self.signals))
                self.signals.append(sig)
                self.signals.sort(key=lambda s: self._signal_sort_key(s.object_id, s.order_index))
            if sh.position is not None:
                sig.position = sh.position
            if sh.uncertainty_region:
                sig.uncertainty_region = list(sh.uncertainty_region)
            if sh.state.lower() in ("verified", "confirmed", "completed", "done"):
                sig.verified = True
                self.confirmed_signal_ids.add(sig.object_id)
        elif kind == "roadblock":
            self.has_roadblock_objective = True
            if self.roadblock is None:
                self.roadblock = RoadblockTarget(object_id=sh.object_id)
            if sh.position is not None:
                self.roadblock.position = sh.position
            if sh.uncertainty_region:
                self.roadblock.uncertainty_region = list(sh.uncertainty_region)
            self.roadblock.active = self.roadblock.active or rb_active_flag or sh.state.lower() in ("active", "scanned", "blocked")
            if sh.road_ids:
                self.roadblock.closed_road_ids = list(sh.road_ids)
                self.blocked_road_ids.update(sh.road_ids)
            if sh.lane_ids:
                self.roadblock.closed_lane_ids = list(sh.lane_ids)
                self.blocked_lane_ids.update(sh.lane_ids)
            if rb_scanned_flag or sh.state.lower() in ("scanned", "blocked", "completed", "done") or sh.road_ids:
                self.roadblock.scanned = True
        elif kind == "berth":
            no_obs_req = not self.requires_berth_observation_report
            berth = self.berths.get(sh.object_id)
            if berth is None:
                berth = BerthTarget(
                    object_id=sh.object_id,
                    required_observations=0 if no_obs_req else 2,
                    auto_exact_without_obs=no_obs_req,
                )
                self.berths[sh.object_id] = berth
            elif no_obs_req:
                berth.auto_exact_without_obs = True
                if sh.required_observations <= 0:
                    berth.required_observations = 0
            if sh.information_level:
                berth.information_level = sh.information_level
            elif sh.state.lower() in ("unlocked", "exact", "precise", "public", "confirmed"):
                berth.information_level = "lv3"
            if sh.information_level_index > berth.information_level_index or not berth.position:
                berth.information_level_index = max(berth.information_level_index, sh.information_level_index)
            berth.valid_observations = max(berth.valid_observations, sh.valid_observations)
            if sh.required_observations > 0:
                berth.required_observations = sh.required_observations
                if sh.required_observations >= 1:
                    berth.auto_exact_without_obs = False
            if sh.position is not None:
                berth.position = sh.position
            if sh.yaw is not None:
                berth.yaw = sh.yaw
            if sh.uncertainty_region:
                berth.uncertainty_region = list(sh.uncertainty_region)
            if sh.state.lower() in ("delivered", "completed", "done") and not berth.delivered_by:
                berth.delivered_by = "completed"
        elif kind == "checkpoint":
            if self.checkpoint_o is None:
                self.checkpoint_o = CheckpointTarget(object_id=sh.object_id)
            if sh.position is not None:
                self.checkpoint_o.position = sh.position
            if sh.uncertainty_region:
                self.checkpoint_o.uncertainty_region = list(sh.uncertainty_region)
            if sh.state.lower() in ("completed", "passed", "done", "verified"):
                self.checkpoint_o.completed = True

    def _sync_shared_objects(self, ts: NormalizedTaskState) -> None:
        for vid in ts.completed_junction_vehicles:
            self.completed_junction_trucks.add(vid)
        for bid, vid in ts.delivered_berths.items():
            self.delivered_berth_by_truck[vid] = bid
            if bid in self.berths:
                self.berths[bid].delivered_by = vid
        if ts.checkpoint_o_completed and self.checkpoint_o is not None:
            self.checkpoint_o.completed = True

        for sh in ts.shared_task_objects:
            self._ingest_shared_object(sh, ts)

        # 按 verified_signal_count 与顺序规则同步前 N 个信号的完成态
        for idx, sig in enumerate(self.signals):
            if idx < ts.verified_signal_count or sig.object_id in self.confirmed_signal_ids:
                sig.verified = True
        if self.roadblock is not None and ts.all_signals_verified:
            self.roadblock.active = ts.roadblock_active or True
        if ts.total_destination_count > 0:
            self.expected_berth_count = max(self.expected_berth_count, ts.total_destination_count, len(self.berths))
        else:
            self.expected_berth_count = max(self.expected_berth_count, len(self.berths))
        if ts.roadblock_active or self.roadblock is not None:
            self.has_roadblock_objective = True

    def _fuse_observations(self, observations: Mapping[str, NormalizedObservation], dt: float) -> None:
        for sig in self.signals:
            sig.key_hints_by_vehicle.clear()
        if self.roadblock is not None:
            self.roadblock.visible_by_vehicles.clear()
        for berth in self.berths.values():
            berth.fresh_tokens.clear()

        ego_centers = [e.center_xy for e in self.egos.values()]

        for vid, obs in observations.items():
            for sh in obs.shared_task_objects:
                self._ingest_shared_object(sh, self.task_state)
            self.expected_berth_count = max(self.expected_berth_count, len(self.berths))
            for ts_sig in obs.traffic_signals:
                if ts_sig.road_id:
                    self.traffic_signals_by_road[ts_sig.road_id] = ts_sig
                if ts_sig.signal_group:
                    self.traffic_signals_by_group[ts_sig.signal_group] = ts_sig

            for vobj in obs.visible_objects:
                ot = vobj.object_type.lower()
                oid = vobj.object_id
                # 1) 信号点匹配
                sig = next((s for s in self.signals if s.object_id == oid), None)
                if sig is None and ("signal" in ot or "beacon" in ot):
                    sig = SignalTarget(object_id=oid, order_index=len(self.signals), position=vobj.position)
                    self.signals.append(sig)
                    self.signals.sort(key=lambda s: self._signal_sort_key(s.object_id, s.order_index))
                if sig is not None:
                    if vobj.numeric_id > 0:
                        self.ignored_obstacle_ids.add(str(vobj.numeric_id))
                    if vobj.position is not None:
                        sig.position = vobj.position
                    if vobj.state.lower() == "key_visible" and vobj.hint:
                        sig.key_hints_by_vehicle[vid] = vobj.hint
                    continue

                # 2) 动态路障匹配
                if "roadblock" in ot or (self.roadblock is not None and oid == self.roadblock.object_id):
                    if self.roadblock is None:
                        self.roadblock = RoadblockTarget(object_id=oid)
                    if vobj.position is not None:
                        self.roadblock.position = vobj.position
                    d_rb = vobj.distance_m
                    if d_rb <= 0.0 and vobj.position is not None and vid in self.egos:
                        ec = self.egos[vid].center_xy
                        d_rb = dist(ec[0], ec[1], vobj.position[0], vobj.position[1])
                    self.roadblock.visible_by_vehicles[vid] = d_rb
                    # 同时将动态路障本体写入障碍物表防撞 (-100)
                    if vobj.position is not None:
                        self._upsert_obstacle(
                            NormalizedObstacle(
                                object_id=f"rb_body_{oid}",
                                category="roadblock_vehicle",
                                x=vobj.position[0],
                                y=vobj.position[1],
                                yaw=vobj.yaw,
                                length=min(1.5, vobj.length) if vobj.length > 0.1 else 1.4,
                                width=min(1.2, vobj.width) if vobj.width > 0.1 else 1.1,
                                is_static=True,
                            ),
                            vid=vid,
                            dt=dt,
                            ego_centers=ego_centers,
                        )
                    continue

                # 3) 泊位匹配（兼容 object_type="destination"/"berth" 或携带 observation_token 的目标）
                if oid in self.berths or any(k in ot for k in ("berth", "destination", "dock", "bay", "slot")):
                    if vobj.numeric_id > 0:
                        self.ignored_obstacle_ids.add(str(vobj.numeric_id))
                    no_obs_req = not self.requires_berth_observation_report
                    berth = self.berths.get(oid)
                    if berth is None:
                        berth = BerthTarget(
                            object_id=oid,
                            required_observations=0 if no_obs_req else 2,
                            auto_exact_without_obs=no_obs_req,
                        )
                        self.berths[oid] = berth
                    elif no_obs_req and berth.required_observations <= 0:
                        berth.auto_exact_without_obs = True
                    if vobj.state.lower() in ("unlocked", "exact", "precise", "lv3", "public", "confirmed"):
                        berth.information_level = "lv3"
                    if vobj.position is not None and (berth.is_exact or no_obs_req):
                        berth.position = vobj.position
                    elif vobj.position is not None and berth.position is None:
                        berth.position = vobj.position
                    if vobj.yaw is not None and abs(vobj.yaw) > 1e-9 and (berth.yaw is None or berth.is_exact or no_obs_req):
                        berth.yaw = vobj.yaw
                    elif vobj.yaw is not None and berth.yaw is None:
                        berth.yaw = vobj.yaw
                    if vobj.uncertainty_region:
                        berth.uncertainty_region = list(vobj.uncertainty_region)
                    if vobj.observation_token:
                        t_obs = vobj.observed_at_seconds if vobj.observed_at_seconds > 0 else self.sim_time_s
                        berth.fresh_tokens[vid] = (vobj.observation_token, t_obs)
                    continue

                # 4) 必经点 O 匹配
                if (
                    (self.checkpoint_o is not None and oid == self.checkpoint_o.object_id)
                    or any(k in ot for k in ("checkpoint", "waypoint", "must_pass"))
                    or oid.lower() == "o"
                ):
                    if vobj.numeric_id > 0:
                        self.ignored_obstacle_ids.add(str(vobj.numeric_id))
                    if self.checkpoint_o is None:
                        self.checkpoint_o = CheckpointTarget(object_id=oid)
                    if vobj.position is not None:
                        self.checkpoint_o.position = vobj.position
                    continue

                # 4b) 动态发现的厂区限速区对象（如 fac_l0_limit / fac_l2_limit）：加入忽略障碍表防 SDK 误注入静态墙，并注册 15km/h 限速多边形
                is_speed_zone_obj = (
                    any(k in ot for k in ("speed", "limit", "zone"))
                    or "_limit" in oid.lower()
                    or oid.lower().endswith("limit")
                    or "限速" in vobj.display_name
                )
                if is_speed_zone_obj:
                    if vobj.numeric_id > 0:
                        self.ignored_obstacle_ids.add(str(vobj.numeric_id))
                    lim_mps = 15.0 / 3.6
                    for txt in (vobj.display_name, vobj.hint, vobj.object_type, oid):
                        if "20" in txt and "15" not in txt:
                            lim_mps = 20.0 / 3.6
                        elif "15" in txt:
                            lim_mps = 15.0 / 3.6
                    poly = list(vobj.uncertainty_region)
                    if len(poly) < 3 and vobj.position is not None:
                        eff_l = max(22.0, vobj.length + 4.0)
                        eff_w = max(14.0, vobj.width + 4.0)
                        poly = obb_corners(vobj.position[0], vobj.position[1], vobj.yaw, eff_l, eff_w)
                    if len(poly) >= 3:
                        self.dynamic_speed_zones[f"vis_zone_{oid}"] = NormalizedSpeedZone(
                            zone_id=f"vis_zone_{oid}",
                            polygon=poly,
                            limit_mps=lim_mps,
                            warning_m=24.0,
                        )
                    continue

                # 5) 停放车辆或可见实体障碍物（HTML 4.2 注：停放车辆仅在 visible_objects 返回）
                if vobj.position is not None and any(
                    k in ot for k in ("parked", "vehicle", "obstacle", "cone", "fence", "barrier", "truck", "car", "bike", "pedestrian")
                ):
                    self._upsert_obstacle(
                        NormalizedObstacle(
                            object_id=oid,
                            category=ot,
                            x=vobj.position[0],
                            y=vobj.position[1],
                            yaw=vobj.yaw,
                            length=vobj.length,
                            width=vobj.width,
                            is_static=("parked" in ot or "cone" in ot or "fence" in ot or "static" in ot),
                        ),
                        vid=vid,
                        dt=dt,
                        ego_centers=ego_centers,
                    )

            for raw_obs in obs.obstacles:
                if raw_obs.raw_ori_z_deg is not None:
                    raw_obs.yaw = wrap_pi(math.radians(self.effective_yaw_sign * raw_obs.raw_ori_z_deg))
                if raw_obs.speed_limit_mps is not None:
                    self._register_speed_sign_zone(
                        raw_obs.object_id,
                        raw_obs.x,
                        raw_obs.y,
                        raw_obs.speed_limit_mps,
                        raw_obs.yaw,
                    )
                if raw_obs.is_non_collidable or raw_obs.object_id in self.ignored_obstacle_ids:
                    continue
                self._upsert_obstacle(raw_obs, vid=vid, dt=dt, ego_centers=ego_centers)

        # 清理离开所有自车 30m 视野超过 3.0s 的过期动态障碍物（保留静态障碍与围挡锚点）
        stale_ids = [
            oid
            for oid, tr in self.obstacles.items()
            if (not tr.is_static) and (self.sim_time_s - tr.last_seen_s > 3.0)
        ]
        for oid in stale_ids:
            del self.obstacles[oid]

    def _upsert_obstacle(
        self,
        obs: NormalizedObstacle,
        vid: str,
        dt: float,
        ego_centers: Sequence[Point2D],
    ) -> None:
        if obs.object_id in self.egos:
            return
        # 防止把自车队友误当作无 ID 未知社会车重复建框
        for ecx, ecy in ego_centers:
            if dist(obs.x, obs.y, ecx, ecy) < 1.15:
                return

        prev = self.obstacles.get(obs.object_id)
        if prev is None:
            self.obstacles[obs.object_id] = TrackedObstacle(
                object_id=obs.object_id,
                category=obs.category,
                x=obs.x,
                y=obs.y,
                yaw=obs.yaw,
                length=obs.length,
                width=obs.width,
                vx=obs.vx,
                vy=obs.vy,
                speed_mps=obs.speed_mps,
                is_static=obs.is_static,
                is_closure_fence=obs.is_closure_fence,
                is_closure_anchor=obs.is_closure_anchor,
                last_seen_s=self.sim_time_s,
                observed_by={vid},
            )
            return

        dt_seen = self.sim_time_s - prev.last_seen_s
        if (not obs.is_static) and 0.015 <= dt_seen <= 0.60:
            est_vx = (obs.x - prev.x) / dt_seen
            est_vy = (obs.y - prev.y) / dt_seen
            if obs.speed_mps > 0.05:
                vx = 0.55 * obs.vx + 0.45 * prev.vx
                vy = 0.55 * obs.vy + 0.45 * prev.vy
            else:
                vx = 0.50 * est_vx + 0.50 * prev.vx
                vy = 0.50 * est_vy + 0.50 * prev.vy
            spd = math.hypot(vx, vy)
        else:
            vx, vy, spd = obs.vx, obs.vy, obs.speed_mps

        prev.x = obs.x
        prev.y = obs.y
        prev.yaw = wrap_pi(obs.yaw)
        prev.length = max(prev.length, obs.length)
        prev.width = max(prev.width, obs.width)
        prev.vx = vx
        prev.vy = vy
        prev.speed_mps = spd
        prev.is_static = obs.is_static and spd < 0.10
        prev.is_closure_fence = prev.is_closure_fence or obs.is_closure_fence
        prev.is_closure_anchor = prev.is_closure_anchor or obs.is_closure_anchor
        prev.last_seen_s = self.sim_time_s
        prev.observed_by.add(vid)

    def _update_checkpoint_o_dwell(self, dt: float) -> None:
        cp = self.checkpoint_o
        if cp is None or cp.completed or cp.position is None:
            return
        ox, oy = cp.position
        for ego in self.egos.values():
            d = dist(ego.center_xy[0], ego.center_xy[1], ox, oy)
            if d <= 2.85:
                if ego.checkpoint_o_enter_s is None:
                    ego.checkpoint_o_enter_s = self.sim_time_s
                ego.checkpoint_o_dwell_s += dt
                if ego.checkpoint_o_dwell_s >= 0.55:
                    cp.completed = True
            else:
                ego.checkpoint_o_enter_s = None
                ego.checkpoint_o_dwell_s = 0.0

    def mark_signal_verified(self, object_id: str) -> None:
        self.confirmed_signal_ids.add(object_id)
        for sig in self.signals:
            if sig.object_id == object_id:
                sig.verified = True

    def mark_roadblock_scanned(self, closed_roads: Sequence[str] = (), closed_lanes: Sequence[str] = ()) -> None:
        if self.roadblock is not None:
            self.roadblock.scanned = True
            if closed_roads:
                self.roadblock.closed_road_ids = list(closed_roads)
            if closed_lanes:
                self.roadblock.closed_lane_ids = list(closed_lanes)
        self.blocked_road_ids.update(closed_roads)
        self.blocked_lane_ids.update(closed_lanes)

    def mark_junction_released(self, truck_id: str) -> None:
        self.completed_junction_trucks.add(truck_id)

    def mark_berth_delivered(self, truck_id: str, berth_id: str) -> None:
        self.delivered_berth_by_truck[truck_id] = berth_id
        if berth_id in self.berths:
            self.berths[berth_id].delivered_by = truck_id

    def traffic_signal_for_road(self, road_id: str) -> NormalizedTrafficSignal | None:
        if road_id in self.traffic_signals_by_road:
            return self.traffic_signals_by_road[road_id]
        for app in self.static_data.traffic_signal_approaches:
            if app.road_id == road_id and app.signal_group in self.traffic_signals_by_group:
                return self.traffic_signals_by_group[app.signal_group]
        return None
