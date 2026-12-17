"""metacar-multiagent 0.1.4 归一化数据模型（兼容官方 SDK 对象、JSON 字典与字段别名）。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from ..config import normalize_role

Point2D = tuple[float, float]


def _get(obj: Any, *keys: str, default: Any = None) -> Any:
    """按优先级依次尝试读取字典键或对象属性，忽略 None。"""
    if obj is None:
        return default
    is_dict = isinstance(obj, dict)
    for k in keys:
        val = obj.get(k, None) if is_dict else getattr(obj, k, None)
        if val is not None:
            return val
    return default


def _as_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    raw = getattr(val, "value", val)
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def _as_int(val: Any, default: int = 0) -> int:
    if val is None:
        return default
    raw = getattr(val, "value", val)
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


def _as_str(val: Any, default: str = "") -> str:
    if val is None:
        return default
    raw = getattr(val, "value", val)
    return str(raw)


def _wrap_pi(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def extract_point2d(raw: Any) -> Point2D | None:
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        return (float(raw[0]), float(raw[1]))
    x = _get(raw, "x", "pos_x", "lon")
    y = _get(raw, "y", "pos_y", "lat")
    if x is None or y is None:
        return None
    return (float(x), float(y))


def extract_polygon(raw: Any) -> list[Point2D]:
    if not raw:
        return []
    shape = _as_str(_get(raw, "shape", default="")).strip().lower()
    if shape in ("none", "empty", "null", "unknown"):
        return []
    # 兼容 metacar_multiagent.ScenarioUncertaintyRegion (minimum/maximum/center/radius_m/diameter_m)
    p_min = extract_point2d(_get(raw, "minimum"))
    p_max = extract_point2d(_get(raw, "maximum"))
    if p_min is not None and p_max is not None:
        x0, x1 = min(p_min[0], p_max[0]), max(p_min[0], p_max[0])
        y0, y1 = min(p_min[1], p_max[1]), max(p_min[1], p_max[1])
        if x1 - x0 > 1e-3 or y1 - y0 > 1e-3:
            return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    p_ctr = extract_point2d(_get(raw, "center"))
    if p_ctr is not None:
        rad = _as_float(_get(raw, "radius_m", "radius"), 0.0)
        if rad <= 0.0:
            rad = 0.5 * _as_float(_get(raw, "diameter_m", "diameter"), 0.0)
        # 仅当半径 > 0 时才生成有效不确定框；严禁把 lv0 空默认 Vec3(0,0,0)+radius=0 伪造为原点 [-5..5] 方框！
        if rad > 1e-3:
            fr = max(1.0, rad)
            cx, cy = p_ctr
            return [(cx - fr, cy - fr), (cx + fr, cy - fr), (cx + fr, cy + fr), (cx - fr, cy + fr)]
    if isinstance(raw, dict):
        pts_raw = _get(raw, "points", "polygon", "vertices", "corners")
        if pts_raw:
            out = [p for p in (extract_point2d(it) for it in pts_raw) if p is not None]
            if out:
                return out
        cx = _get(raw, "center_x", "x")
        cy = _get(raw, "center_y", "y")
        r = _get(raw, "radius", "radius_m", "half_extent")
        if cx is not None and cy is not None and r is not None:
            fx, fy, fr = float(cx), float(cy), max(0.5, float(r))
            return [(fx - fr, fy - fr), (fx + fr, fy - fr), (fx + fr, fy + fr), (fx - fr, fy + fr)]
        min_x, max_x = _get(raw, "min_x"), _get(raw, "max_x")
        min_y, max_y = _get(raw, "min_y"), _get(raw, "max_y")
        if None not in (min_x, max_x, min_y, max_y):
            x0, x1, y0, y1 = float(min_x), float(max_x), float(min_y), float(max_y)
            return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        return []
    if isinstance(raw, (list, tuple)):
        return [p for p in (extract_point2d(it) for it in raw) if p is not None]
    pts_attr = getattr(raw, "points", None) or getattr(raw, "vertices", None)
    if pts_attr:
        return [p for p in (extract_point2d(it) for it in pts_attr) if p is not None]
    return []


def _parse_speed_limit_tag_mps(extra: str) -> float | None:
    """解析 MetaCar ObstacleInfo.extra_info 中的 'SpeedLimit|15' 限速标签 (km/h -> m/s)。"""
    if not extra or "speedlimit" not in extra.lower():
        return None
    parts = extra.replace(":", "|").split("|")
    for tok in reversed(parts):
        try:
            kmh = float(tok.strip())
            if kmh > 0.0:
                return kmh / 3.6 if kmh > 8.0 else kmh
        except ValueError:
            continue
    return None


@dataclass
class NormalizedPose:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    yaw: float = 0.0  # 统一弧度 [-pi, pi]
    raw_ori_z_deg: float | None = None  # 若源自 PoseGnss.ori_z（角度），保留原始值供左/右手系自动标定
    vel_xy: Point2D | None = None

    @property
    def xy(self) -> Point2D:
        return (self.x, self.y)

    @classmethod
    def from_raw(cls, raw: Any, yaw_sign: float = 1.0) -> "NormalizedPose":
        if raw is None:
            return cls()
        if isinstance(raw, (list, tuple)) and len(raw) >= 2:
            yaw = float(raw[2]) if len(raw) >= 3 else 0.0
            return cls(x=float(raw[0]), y=float(raw[1]), yaw=_wrap_pi(yaw))
        x = _as_float(_get(raw, "x", "pos_x"), 0.0)
        y = _as_float(_get(raw, "y", "pos_y"), 0.0)
        z = _as_float(_get(raw, "z", "pos_z"), 0.0)
        vx = _get(raw, "vel_x", "vx")
        vy = _get(raw, "vel_y", "vy")
        vel_xy = (_as_float(vx), _as_float(vy)) if (vx is not None and vy is not None) else None
        yaw_rad = _get(raw, "yaw", "yaw_rad", "heading", "theta")
        raw_deg: float | None = None
        if yaw_rad is not None:
            yaw = _wrap_pi(_as_float(yaw_rad, 0.0))
        else:
            deg = _get(raw, "ori_z", "yaw_deg", "heading_deg")
            if deg is not None:
                raw_deg = _as_float(deg, 0.0)
                yaw = _wrap_pi(math.radians(yaw_sign * raw_deg))
            else:
                yaw = 0.0
        return cls(x=x, y=y, z=z, yaw=yaw, raw_ori_z_deg=raw_deg, vel_xy=vel_xy)

    def to_dict(self) -> dict[str, float]:
        return {"x": self.x, "y": self.y, "z": self.z, "yaw": self.yaw}


@dataclass
class VehicleControlCmd:
    """标准化单车控制输出（自动映射为 SDK 控制对象或 JSON 负载）。"""

    throttle: float = 0.0
    brake: float = 0.0
    steering: float = 0.0
    gear: int = 1  # 0=NEUTRAL, 1=DRIVE, 2=REVERSE, 3=PARKING
    left_blinker_on: bool = False
    right_blinker_on: bool = False
    hazard_lights_on: bool = False
    reason: str = ""

    @property
    def gear_name(self) -> str:
        return {0: "NEUTRAL", 1: "DRIVE", 2: "REVERSE", 3: "PARKING"}.get(int(self.gear), "DRIVE")

    def to_dict(self) -> dict[str, Any]:
        return {
            "throttle": float(max(0.0, min(1.0, self.throttle))),
            "brake": float(max(0.0, min(1.0, self.brake))),
            "steering": float(max(-1.0, min(1.0, self.steering))),
            "gear": self.gear_name,
            "gear_code": int(self.gear),
            "left_blinker_on": bool(self.left_blinker_on),
            "right_blinker_on": bool(self.right_blinker_on),
            "hazard_lights_on": bool(self.hazard_lights_on),
        }


@dataclass
class NormalizedTaskObjective:
    objective_id: str
    objective_type: str
    required_role: str = "any"
    status: str = "pending"
    object_id: str = ""
    order_index: int = 0
    score: int = 0

    @classmethod
    def from_raw(cls, raw: Any, idx: int = 0) -> "NormalizedTaskObjective":
        oid = _as_str(_get(raw, "objective_id", "id", default=f"obj_{idx}"))
        otype = _as_str(_get(raw, "objective_type", "type", default="generic")).lower()
        rrole = _as_str(_get(raw, "required_role", "role", default="any")).lower()
        status = _as_str(_get(raw, "status", "state", default="pending")).lower()
        target_obj = _as_str(_get(raw, "object_id", "target_id", default=oid))
        order_idx = _as_int(_get(raw, "order_index", "order", "sequence"), idx)
        score = _as_int(_get(raw, "score", "points"), 0)
        return cls(
            objective_id=oid,
            objective_type=otype,
            required_role=rrole,
            status=status,
            object_id=target_obj,
            order_index=order_idx,
            score=score,
        )


@dataclass
class NormalizedSharedObject:
    object_id: str
    object_type: str  # "signal" | "roadblock" | "berth" | "intersection" | "checkpoint"
    state: str = ""
    information_level: str = "coarse"
    information_level_index: int = 0
    required_observations: int = 2
    valid_observations: int = 0
    position: Point2D | None = None
    yaw: float | None = None
    uncertainty_region: list[Point2D] = field(default_factory=list)
    road_ids: list[str] = field(default_factory=list)
    lane_ids: list[str] = field(default_factory=list)
    parking_area_id: str = ""
    slot: str = ""
    display_name: str = ""
    order_index: int = 0

    @property
    def is_exact(self) -> bool:
        lvl = self.information_level.lower()
        if lvl in ("exact", "precise", "lv2", "lv3", "unlocked", "public", "confirmed"):
            return True
        if self.information_level_index >= 2 and (
            self.required_observations <= 0 or self.valid_observations >= self.required_observations
        ):
            return True
        if self.required_observations > 0 and self.valid_observations >= self.required_observations and self.position is not None:
            return True
        return False

    @property
    def estimated_anchor(self) -> Point2D | None:
        if self.position is not None:
            return self.position
        if self.uncertainty_region:
            sx = sum(p[0] for p in self.uncertainty_region) / len(self.uncertainty_region)
            sy = sum(p[1] for p in self.uncertainty_region) / len(self.uncertainty_region)
            return (sx, sy)
        return None

    @classmethod
    def from_raw(cls, raw: Any, idx: int = 0) -> "NormalizedSharedObject":
        oid = _as_str(_get(raw, "object_id", "id", default=f"shared_{idx}"))
        otype = _as_str(_get(raw, "object_type", "type", default="unknown")).lower()
        state = _as_str(_get(raw, "state", "status", default=""))
        info_lvl = _as_str(_get(raw, "information_level", "precision_level", default="coarse"))
        info_idx = _as_int(_get(raw, "information_level_index", "level_index"), 0)
        req_obs = _as_int(_get(raw, "required_observation_count", "required_observations", "required"), 2)
        val_obs = _as_int(_get(raw, "valid_observation_count", "valid_observations", "valid_observation"), 0)
        pos = extract_point2d(_get(raw, "position", "pose", "center"))
        yaw_raw = _get(raw, "yaw", "heading")
        yaw: float | None = None
        if yaw_raw is not None:
            yaw = _as_float(yaw_raw)
        else:
            ori_vec = _get(raw, "orientation")
            if ori_vec is not None and _get(ori_vec, "z") is not None:
                oz = _as_float(_get(ori_vec, "z"), 0.0)
                unit = _as_str(_get(raw, "orientation_unit"), "degrees").lower()
                yaw = math.radians(oz) if "deg" in unit else oz
        uncert = extract_polygon(_get(raw, "uncertainty_region", "region"))
        rids = [str(r) for r in (_get(raw, "road_ids", default=[]) or [])]
        lids = [str(l) for l in (_get(raw, "lane_ids", default=[]) or [])]
        p_area = _as_str(_get(raw, "parking_area_id", default=""))
        slot_val = _get(raw, "slot", "slot_id", "slot_number")
        slot = _as_str(slot_val, "") if (slot_val is not None and str(slot_val) != "0") else ""
        disp = _as_str(_get(raw, "display_name", "name", default=""))
        order_idx = _as_int(_get(raw, "order_index", "order"), idx)
        return cls(
            object_id=oid,
            object_type=otype,
            state=state,
            information_level=info_lvl,
            information_level_index=info_idx,
            required_observations=req_obs,
            valid_observations=val_obs,
            position=pos,
            yaw=yaw,
            uncertainty_region=uncert,
            road_ids=rids,
            lane_ids=lids,
            parking_area_id=p_area,
            slot=slot,
            display_name=disp,
            order_index=order_idx,
        )


@dataclass
class NormalizedTaskDefinition:
    scenario_id: str = "factory_warehouse"
    name: str = ""
    instance_seed: int | str = 0
    api_version: str = "0.1.4"
    coordinate_system: str = ""
    control_mode: str = "vehicle_control"
    allowed_actions: tuple[str, ...] = (
        "submit_key",
        "report_observation",
        "scan",
        "request_entry",
        "release",
        "deliver",
    )
    objectives: list[NormalizedTaskObjective] = field(default_factory=list)
    shared_task_objects: list[NormalizedSharedObject] = field(default_factory=list)
    vehicles: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_raw(cls, raw: Any) -> "NormalizedTaskDefinition":
        if raw is None:
            return cls()
        acts = _get(raw, "allowed_actions")
        allowed = tuple(str(a) for a in acts) if acts else cls.allowed_actions
        objs_raw = _get(raw, "objectives", default=[]) or []
        shared_raw = _get(raw, "shared_task_objects", default=[]) or []
        vehs_raw = _get(raw, "vehicles", default=[]) or []
        vehs: list[dict[str, Any]] = []
        for i, v in enumerate(vehs_raw):
            if isinstance(v, dict):
                vehs.append(dict(v))
            else:
                vehs.append({
                    "vehicle_id": _as_str(_get(v, "vehicle_id", "id", default=f"veh_{i}")),
                    "display_name": _as_str(_get(v, "display_name", default="")),
                    "role": _as_str(_get(v, "role", "vehicle_type", default="")),
                    "length": _get(v, "length_m", "length"),
                    "width": _get(v, "width_m", "width"),
                    "height": _get(v, "height_m", "height"),
                    "max_speed": _get(v, "maximum_speed_mps", "max_speed", "max_speed_mps"),
                })
        return cls(
            scenario_id=_as_str(_get(raw, "scenario_id", "id", default="factory_warehouse")),
            name=_as_str(_get(raw, "scenario_name", "name", default="")),
            instance_seed=_get(raw, "instance_seed", "seed", default=0),
            api_version=_as_str(_get(raw, "api_version", default="0.1.4")),
            coordinate_system=_as_str(_get(raw, "coordinate_system", default="")),
            control_mode=_as_str(_get(raw, "control_mode", default="vehicle_control")),
            allowed_actions=allowed,
            objectives=[NormalizedTaskObjective.from_raw(o, i) for i, o in enumerate(objs_raw)],
            shared_task_objects=[NormalizedSharedObject.from_raw(o, i) for i, o in enumerate(shared_raw)],
            vehicles=vehs,
        )


@dataclass
class NormalizedLane:
    lane_id: str
    road_id: str
    width: float = 3.75
    centerline: list[Point2D] = field(default_factory=list)
    left_lane_id: str = ""
    right_lane_id: str = ""
    left_line_type: int = 2   # 1=黄实线, 2=边线, 3=单实线, 6=虚线
    right_line_type: int = 2
    left_border: list[Point2D] = field(default_factory=list)
    right_border: list[Point2D] = field(default_factory=list)

    @classmethod
    def from_raw(cls, raw: Any, road_id: str, idx: int = 0) -> "NormalizedLane":
        lid = _as_str(_get(raw, "lane_id", "id", default=f"{road_id}_L{idx}"))
        width = _as_float(_get(raw, "width"), 3.75)
        pts_raw = _get(raw, "centerline", "path_points", "pathPoint", "points", default=[]) or []
        pts = [p for p in (extract_point2d(it) for it in pts_raw) if p is not None]
        lb_obj = _get(raw, "left_border", "LeftBorder")
        rb_obj = _get(raw, "right_border", "RightBorder")
        if isinstance(lb_obj, (list, tuple)):
            lb_pts = [p for p in (extract_point2d(it) for it in lb_obj) if p is not None]
            l_type = _as_int(_get(raw, "left_line_type"), 2)
        else:
            lb_pts = [
                p
                for p in (
                    extract_point2d(it)
                    for it in (_get(lb_obj, "path_points", "pathPoint", "points", default=[]) or [])
                )
                if p is not None
            ]
            l_type = _as_int(_get(raw, "left_line_type", default=_get(lb_obj, "type", "borderType", default=2)), 2)

        if isinstance(rb_obj, (list, tuple)):
            rb_pts = [p for p in (extract_point2d(it) for it in rb_obj) if p is not None]
            r_type = _as_int(_get(raw, "right_line_type"), 2)
        else:
            rb_pts = [
                p
                for p in (
                    extract_point2d(it)
                    for it in (_get(rb_obj, "path_points", "pathPoint", "points", default=[]) or [])
                )
                if p is not None
            ]
            r_type = _as_int(_get(raw, "right_line_type", default=_get(rb_obj, "type", "borderType", default=2)), 2)

        return cls(
            lane_id=lid,
            road_id=road_id,
            width=max(2.0, width),
            centerline=pts,
            left_lane_id=_as_str(_get(raw, "left_lane_id", "leftLane", default="")),
            right_lane_id=_as_str(_get(raw, "right_lane_id", "rightLane", default="")),
            left_line_type=l_type,
            right_line_type=r_type,
            left_border=lb_pts,
            right_border=rb_pts,
        )


@dataclass
class NormalizedRoad:
    road_id: str
    lanes: list[NormalizedLane] = field(default_factory=list)
    predecessor_ids: list[str] = field(default_factory=list)
    successor_ids: list[str] = field(default_factory=list)
    stop_line: list[Point2D] = field(default_factory=list)
    speed_limit_mps: float | None = None
    is_roundabout: bool = False
    driving_type: int = 1
    traffic_sign_type: int = 0

    @classmethod
    def from_raw(cls, raw: Any, idx: int = 0) -> "NormalizedRoad":
        rid = _as_str(_get(raw, "road_id", "id", default=f"road_{idx}"))
        lanes_raw = _get(raw, "lanes", "laneData", default=[]) or []
        lanes = [NormalizedLane.from_raw(ln, rid, i) for i, ln in enumerate(lanes_raw)]
        preds = [str(x) for x in (_get(raw, "predecessor_ids", "predecessor", default=[]) or [])]
        succs = [str(x) for x in (_get(raw, "successor_ids", "successor", default=[]) or [])]
        sl_raw = _get(raw, "stop_line", "stopLine", default=[]) or []
        sl = [p for p in (extract_point2d(it) for it in sl_raw) if p is not None]
        drv_type = _as_int(_get(raw, "driving_type", "drivingType"), 1)
        sign_type = _as_int(_get(raw, "traffic_sign_type", "trafficSign"), 0)
        spd = _get(raw, "speed_limit_mps", "speed_limit")
        spd_mps: float | None = None
        if spd is not None:
            v = _as_float(spd)
            if v > 0:
                spd_mps = v / 3.6 if v > 25.0 else v
        elif sign_type == 1:
            # MetaCar RoadInfo.traffic_sign_type == TrafficSignType.SPEED_LIMIT_SIGN (1) -> 厂仓 15 km/h 限速路段
            spd_mps = 15.0 / 3.6
        is_rb = bool(_get(raw, "is_roundabout", default=False)) or ("rb" in rid.lower() or "roundabout" in rid.lower())
        return cls(
            road_id=rid,
            lanes=lanes,
            predecessor_ids=preds,
            successor_ids=succs,
            stop_line=sl,
            speed_limit_mps=spd_mps,
            is_roundabout=is_rb,
            driving_type=drv_type,
            traffic_sign_type=sign_type,
        )


@dataclass
class NormalizedJunctionArm:
    arm: str  # "N" | "S" | "E" | "W"
    inbound_road_id: str
    inbound_lane_id: str
    stop_line: tuple[Point2D, Point2D] | None
    exit_road_id: str
    exit_lane_id: str
    opposite_arm: str
    junction_id: str = "Intersection_Center"

    @property
    def stop_line_center(self) -> Point2D | None:
        if self.stop_line is None:
            return None
        (x1, y1), (x2, y2) = self.stop_line
        return (0.5 * (x1 + x2), 0.5 * (y1 + y2))

    @classmethod
    def from_raw(cls, raw: Any) -> "NormalizedJunctionArm":
        arm = _as_str(_get(raw, "arm", default="W")).upper()
        opp_default = {"W": "E", "E": "W", "N": "S", "S": "N"}.get(arm, "")
        sl_raw = _get(raw, "stop_line", default=[]) or []
        pts = [p for p in (extract_point2d(it) for it in sl_raw) if p is not None]
        sl_pair = (pts[0], pts[-1]) if len(pts) >= 2 else ((pts[0], pts[0]) if len(pts) == 1 else None)
        return cls(
            arm=arm,
            inbound_road_id=_as_str(_get(raw, "inbound_road_id", default="")),
            inbound_lane_id=_as_str(_get(raw, "inbound_lane_id", default="")),
            stop_line=sl_pair,
            exit_road_id=_as_str(_get(raw, "exit_road_id", default="")),
            exit_lane_id=_as_str(_get(raw, "exit_lane_id", default="")),
            opposite_arm=_as_str(_get(raw, "opposite_arm", default=opp_default)).upper(),
            junction_id=_as_str(_get(raw, "junction_id", "object_id", default="Intersection_Center")),
        )


@dataclass
class NormalizedTrafficSignalApproach:
    approach_id: str
    road_id: str
    signal_group: str  # "NS" | "EW"

    @classmethod
    def from_raw(cls, raw: Any, idx: int = 0) -> "NormalizedTrafficSignalApproach":
        return cls(
            approach_id=_as_str(_get(raw, "approach_id", "id", default=f"app_{idx}")),
            road_id=_as_str(_get(raw, "road_id", default="")),
            signal_group=_as_str(_get(raw, "signal_group", default="EW")).upper(),
        )


@dataclass
class NormalizedObstacle:
    object_id: str
    category: str  # "cone" | "fence" | "barrier" | "vehicle" | "bike" | "pedestrian" | "speed_sign" | "static"
    x: float
    y: float
    yaw: float = 0.0
    length: float = 1.0
    width: float = 1.0
    vx: float = 0.0
    vy: float = 0.0
    speed_mps: float = 0.0
    is_static: bool = False
    extra_info: str = ""
    raw_ori_z_deg: float | None = None
    is_non_collidable: bool = False
    speed_limit_mps: float | None = None

    @property
    def is_closure_fence(self) -> bool:
        cat = self.category.lower()
        oid = self.object_id.lower()
        return ("fence" in cat) or ("fence" in oid) or ("close_fence" in oid) or ("围挡" in self.extra_info)

    @property
    def is_closure_anchor(self) -> bool:
        oid = self.object_id.lower()
        ext = self.extra_info.lower()
        return self.is_closure_fence or ("ob_close" in oid) or ("closed" in oid) or ("封闭" in ext)

    @classmethod
    def from_raw(cls, raw: Any, idx: int = 0, default_static: bool = False) -> "NormalizedObstacle":
        oid = _as_str(_get(raw, "object_id", "id", default=f"obs_{idx}"))
        raw_type_obj = _get(raw, "category", "object_type", "type", default="static")
        type_num: int | None = None
        enum_v = getattr(raw_type_obj, "value", raw_type_obj)
        if isinstance(enum_v, int) and not isinstance(enum_v, bool):
            type_num = int(enum_v)
        cat = _as_str(raw_type_obj, "static").lower()

        extra = _as_str(_get(raw, "extra_info", "display_name", "label", "hint", default=""))
        non_collidable = False
        spd_lim: float | None = None

        # 映射 MetaCar V0.4.0 ObstacleType 整数枚举 (4=行人, 6/18/19/20/22=车辆, 7/29=静态路障, 8/17/21/27=非机动车, 26=限速牌, 30=车位线)
        if type_num is not None:
            if type_num == 26:
                cat = "speed_sign"
                non_collidable = True
                spd_lim = _parse_speed_limit_tag_mps(extra) or (15.0 / 3.6)
            elif type_num in (12, 13, 15, 30):
                cat = "ground_or_sign_marker"
                non_collidable = True
            elif type_num == 4:
                cat = "pedestrian"
            elif type_num in (8, 17, 21, 27):
                cat = "bike"
            elif type_num in (6, 18, 19, 20, 22):
                cat = "vehicle"
            elif type_num in (7, 29):
                cat = "barrier"

        raw_ori_deg: float | None = None
        pose_obj = _get(raw, "pose", "position")
        if pose_obj is not None and (
            _get(pose_obj, "yaw", "ori_z") is not None or not hasattr(raw, "orientation_degrees")
        ):
            pose = NormalizedPose.from_raw(pose_obj)
            x, y, yaw = pose.x, pose.y, pose.yaw
            raw_ori_deg = pose.raw_ori_z_deg
            # StaticObjectInfo: position 为 Vector3，航向在 orientation_degrees.z
            ori_deg_vec = _get(raw, "orientation_degrees")
            if ori_deg_vec is not None and _get(ori_deg_vec, "z") is not None:
                raw_ori_deg = _as_float(_get(ori_deg_vec, "z"), 0.0)
                yaw = _wrap_pi(math.radians(raw_ori_deg))
        else:
            pt = extract_point2d(pose_obj) if pose_obj is not None else None
            x = pt[0] if pt is not None else _as_float(_get(raw, "x", "pos_x"), 0.0)
            y = pt[1] if pt is not None else _as_float(_get(raw, "y", "pos_y"), 0.0)
            yaw_r = _get(raw, "yaw", "heading")
            if yaw_r is not None:
                yaw = _as_float(yaw_r)
            else:
                ori_deg_vec = _get(raw, "orientation_degrees")
                if ori_deg_vec is not None and _get(ori_deg_vec, "z") is not None:
                    raw_ori_deg = _as_float(_get(ori_deg_vec, "z"), 0.0)
                elif _get(raw, "ori_z", "yaw_deg") is not None:
                    raw_ori_deg = _as_float(_get(raw, "ori_z", "yaw_deg"), 0.0)
                yaw = math.radians(raw_ori_deg) if raw_ori_deg is not None else 0.0

        vel_obj = _get(raw, "velocity")
        vx = _as_float(_get(raw, "vx", "vel_x", default=_get(vel_obj, "x", "vx")), 0.0)
        vy = _as_float(_get(raw, "vy", "vel_y", default=_get(vel_obj, "y", "vy")), 0.0)
        spd = _get(raw, "speed_mps", "speed")
        speed_mps = _as_float(spd, math.hypot(vx, vy))
        if speed_mps > 1e-3 and abs(vx) < 1e-4 and abs(vy) < 1e-4:
            vx = speed_mps * math.cos(yaw)
            vy = speed_mps * math.sin(yaw)

        def_l = 0.7 if "cone" in cat or " cone" in oid else (4.5 if "veh" in cat or "truck" in cat or "suv" in cat else 1.5)
        def_w = 0.7 if "cone" in cat or " cone" in oid else (2.0 if "veh" in cat or "truck" in cat or "suv" in cat else 1.0)
        length = max(0.3, _as_float(_get(raw, "length_m", "length"), def_l))
        width = max(0.3, _as_float(_get(raw, "width_m", "width"), def_w))
        if type_num is not None and type_num in (4, 6, 8, 17, 18, 19, 20, 21, 22):
            is_static = False
        elif type_num is not None and type_num in (7, 27, 29):
            is_static = True
        else:
            is_static = bool(_get(raw, "is_static", default=(default_static or speed_mps < 0.05)))
        if oid in ("", "0", "None"):
            if is_static:
                oid = f"obs_s_{int(round(x * 2.0))}_{int(round(y * 2.0))}"
            else:
                oid = f"obs_d_{idx}_{int(round(x))}_{int(round(y))}"
        return cls(
            object_id=oid,
            category=cat,
            x=x,
            y=y,
            yaw=_wrap_pi(yaw),
            length=length,
            width=width,
            vx=vx,
            vy=vy,
            speed_mps=speed_mps,
            is_static=is_static,
            extra_info=extra,
            raw_ori_z_deg=raw_ori_deg,
            is_non_collidable=non_collidable,
            speed_limit_mps=spd_lim,
        )


@dataclass
class NormalizedSpeedZone:
    zone_id: str
    polygon: list[Point2D]
    limit_mps: float = 4.16  # 15 km/h = 4.167 m/s
    warning_m: float = 20.0

    @classmethod
    def from_raw(cls, raw: Any, idx: int = 0) -> "NormalizedSpeedZone":
        zid = _as_str(_get(raw, "zone_id", "id", default=f"speed_zone_{idx}"))
        poly = extract_polygon(_get(raw, "polygon", "region", "bounds", default=raw))
        lim = _as_float(_get(raw, "limit_mps", "speed_limit_mps"), 0.0)
        if lim <= 0.0:
            kmh = _as_float(_get(raw, "limit_kmh", "speed_limit_kmh", "speed_limit"), 15.0)
            lim = kmh / 3.6 if kmh > 10.0 else kmh
        warn_m = _as_float(_get(raw, "zone_entry_warning_m", "warning_m"), 20.0)
        return cls(zone_id=zid, polygon=poly, limit_mps=lim, warning_m=warn_m)


@dataclass
class NormalizedStaticData:
    roads: list[NormalizedRoad] = field(default_factory=list)
    junction_arms: list[NormalizedJunctionArm] = field(default_factory=list)
    traffic_signal_approaches: list[NormalizedTrafficSignalApproach] = field(default_factory=list)
    static_objects: list[NormalizedObstacle] = field(default_factory=list)
    vehicles: list[dict[str, Any]] = field(default_factory=list)
    speed_zones: list[NormalizedSpeedZone] = field(default_factory=list)
    map_bounds: tuple[float, float, float, float] | None = None  # (min_x, max_x, min_y, max_y)
    mutex_center: Point2D | None = None
    mutex_radius_m: float = 6.0
    coordinate_system: str = ""

    @classmethod
    def from_raw(cls, raw: Any) -> "NormalizedStaticData":
        if raw is None:
            return cls()
        roads: list[NormalizedRoad] = []
        for i, r in enumerate(_get(raw, "roads", default=[]) or []):
            # 过滤人行道/非机动车道 (DrivingType: 1=机动车允许，2=非机动车，3=行人)
            drv = _as_int(_get(r, "driving_type", "drivingType"), 1)
            if drv not in (0, 1):
                continue
            roads.append(NormalizedRoad.from_raw(r, i))
        arms = [NormalizedJunctionArm.from_raw(a) for a in (_get(raw, "junction_arms", default=[]) or [])]
        approaches = [
            NormalizedTrafficSignalApproach.from_raw(a, i)
            for i, a in enumerate(_get(raw, "traffic_signal_approaches", default=[]) or [])
        ]
        s_objs = [
            NormalizedObstacle.from_raw(o, i, default_static=True)
            for i, o in enumerate(_get(raw, "static_objects", default=[]) or [])
        ]
        vehs: list[dict[str, Any]] = []
        for i, v in enumerate(_get(raw, "vehicles", default=[]) or []):
            if isinstance(v, dict):
                vehs.append(dict(v))
            else:
                vehs.append({
                    "vehicle_id": _as_str(_get(v, "vehicle_id", "id", default=f"veh_{i}")),
                    "display_name": _as_str(_get(v, "display_name", default="")),
                    "role": _as_str(_get(v, "role", "vehicle_type", default="")),
                    "length": _get(v, "length_m", "length"),
                    "width": _get(v, "width_m", "width"),
                    "height": _get(v, "height_m", "height"),
                    "max_speed": _get(v, "maximum_speed_mps", "max_speed", "max_speed_mps"),
                })
        zones = [
            NormalizedSpeedZone.from_raw(z, i)
            for i, z in enumerate(_get(raw, "speed_zones", "speed_limit_zones", default=[]) or [])
        ]
        bounds_raw = _get(raw, "map_bounds", "bounds")
        bounds: tuple[float, float, float, float] | None = None
        if isinstance(bounds_raw, (list, tuple)) and len(bounds_raw) >= 4:
            bounds = (float(bounds_raw[0]), float(bounds_raw[1]), float(bounds_raw[2]), float(bounds_raw[3]))
        elif isinstance(bounds_raw, dict):
            bounds = (
                _as_float(bounds_raw.get("min_x"), -500.0),
                _as_float(bounds_raw.get("max_x"), 500.0),
                _as_float(bounds_raw.get("min_y"), -500.0),
                _as_float(bounds_raw.get("max_y"), 500.0),
            )
        elif roads:
            all_xs = [pt[0] for rd in roads for ln in rd.lanes for pt in ln.centerline]
            all_ys = [pt[1] for rd in roads for ln in rd.lanes for pt in ln.centerline]
            if all_xs and all_ys:
                bounds = (min(all_xs) - 18.0, max(all_xs) + 18.0, min(all_ys) - 18.0, max(all_ys) + 18.0)

        m_center = extract_point2d(_get(raw, "mutex_center", "intersection_center"))
        sl_centers = [a.stop_line_center for a in arms if a.stop_line_center is not None]
        if m_center is None and sl_centers:
            m_center = (
                sum(p[0] for p in sl_centers) / len(sl_centers),
                sum(p[1] for p in sl_centers) / len(sl_centers),
            )
        explicit_rad = _get(raw, "mutex_radius_m")
        if explicit_rad is not None:
            m_rad = max(6.0, _as_float(explicit_rad, 6.0))
        elif m_center is not None and sl_centers:
            # 适配真实厂仓中央三车道大环岛：四入口停止线以内整个中央环岛控制区均为互斥禁区！
            min_sl_d = min(math.hypot(c[0] - m_center[0], c[1] - m_center[1]) for c in sl_centers)
            m_rad = max(6.0, min_sl_d - 1.0)
        else:
            m_rad = 6.0
        coord_sys = _as_str(_get(raw, "coordinate_system", default=""))
        return cls(
            roads=roads,
            junction_arms=arms,
            traffic_signal_approaches=approaches,
            static_objects=s_objs,
            vehicles=vehs,
            speed_zones=zones,
            map_bounds=bounds,
            mutex_center=m_center,
            mutex_radius_m=m_rad,
            coordinate_system=coord_sys,
        )


@dataclass
class NormalizedTaskState:
    phase: str = "init"
    verified_signal_count: int = 0
    total_signal_count: int = 3
    roadblock_active: bool = False
    roadblock_scanned: bool = False
    unlocked_destination_count: int = 0
    total_destination_count: int = 0
    intersection_owner: str = ""
    instance_seed: int | str = 0
    shared_task_objects: list[NormalizedSharedObject] = field(default_factory=list)
    completed_junction_vehicles: list[str] = field(default_factory=list)
    delivered_berths: dict[str, str] = field(default_factory=dict)  # berth_id -> vehicle_id
    checkpoint_o_completed: bool = False
    elapsed_seconds: float = 0.0
    finished: bool = False
    zeroed: bool = False
    zero_reason: str = ""

    @property
    def all_signals_verified(self) -> bool:
        return self.total_signal_count > 0 and self.verified_signal_count >= self.total_signal_count

    @classmethod
    def from_raw(cls, raw: Any) -> "NormalizedTaskState":
        if raw is None:
            return cls()
        verified = _as_int(_get(raw, "verified_signal_count", "verified"), 0)
        total_sig = _as_int(_get(raw, "total_signal_count", "total_signal"), 3)
        rb_active = bool(_get(raw, "roadblock_active", default=False))
        shared = [
            NormalizedSharedObject.from_raw(o, i)
            for i, o in enumerate(_get(raw, "shared_task_objects", default=[]) or [])
        ]
        rb_scanned = bool(_get(raw, "roadblock_scanned", default=False))
        if not rb_scanned:
            for obj in shared:
                if obj.object_type == "roadblock" and (
                    obj.state.lower() in ("scanned", "blocked", "completed", "done") or len(obj.road_ids) > 0
                ):
                    rb_scanned = True
                    break
        unlocked = _as_int(_get(raw, "unlocked_destination_count", "unlocked"), 0)
        total_dest = _as_int(_get(raw, "total_destination_count", "total_destination"), 0)
        comp_junc = [str(v) for v in (_get(raw, "completed_junction_vehicles", default=[]) or [])]
        deliv_raw = _get(raw, "delivered_berths", default={}) or {}
        deliv = {str(k): str(v) for k, v in deliv_raw.items()} if isinstance(deliv_raw, dict) else {}
        return cls(
            phase=_as_str(_get(raw, "phase", default="active")),
            verified_signal_count=verified,
            total_signal_count=total_sig,
            roadblock_active=rb_active,
            roadblock_scanned=rb_scanned,
            unlocked_destination_count=unlocked,
            total_destination_count=total_dest,
            intersection_owner=_as_str(_get(raw, "intersection_owner", default="")),
            instance_seed=_get(raw, "instance_seed", default=0),
            shared_task_objects=shared,
            completed_junction_vehicles=comp_junc,
            delivered_berths=deliv,
            checkpoint_o_completed=bool(_get(raw, "checkpoint_o_completed", default=False)),
            elapsed_seconds=_as_float(_get(raw, "elapsed_seconds", "sim_time"), 0.0),
            finished=bool(_get(raw, "finished", "is_finished", default=False)),
            zeroed=bool(_get(raw, "zeroed", "is_zeroed", default=False)),
            zero_reason=_as_str(_get(raw, "zero_reason", default="")),
        )


@dataclass
class NormalizedVehicleState:
    vehicle_id: str
    role: str = "truck"
    pose: NormalizedPose = field(default_factory=NormalizedPose)
    speed_mps: float = 0.0
    state: str = "Moving"
    control: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_raw(cls, raw: Any, default_role: str = "truck") -> "NormalizedVehicleState":
        vid = _as_str(_get(raw, "vehicle_id", "id", default="veh_0"))
        raw_role = _get(raw, "role", "vehicle_type")
        disp = _as_str(_get(raw, "display_name", default=""))
        role = normalize_role(raw_role, vid, display_name=disp, default_role=default_role)
        pose_raw = _get(raw, "pose", "position", default=raw)
        pose = NormalizedPose.from_raw(pose_raw)
        spd = _as_float(_get(raw, "speed_mps", "speed"), 0.0)
        st = _as_str(_get(raw, "state", "status", default="Moving"))
        ctrl_raw = _get(raw, "control", default={})
        ctrl = dict(ctrl_raw) if isinstance(ctrl_raw, dict) else {}
        return cls(vehicle_id=vid, role=role, pose=pose, speed_mps=spd, state=st, control=ctrl)


@dataclass
class NormalizedObservedObject:
    object_id: str
    object_type: str  # "signal" | "roadblock" | "berth" | "checkpoint" | "parked_vehicle" | "speed_zone" | ...
    state: str = ""
    hint: str = ""
    observation_token: str = ""
    observed_at_seconds: float = 0.0
    distance_m: float = 0.0
    position: Point2D | None = None
    yaw: float = 0.0
    length: float = 1.0
    width: float = 1.0
    numeric_id: int = 0
    display_name: str = ""
    uncertainty_region: list[Point2D] = field(default_factory=list)

    @classmethod
    def from_raw(cls, raw: Any, idx: int = 0) -> "NormalizedObservedObject":
        oid = _as_str(_get(raw, "object_id", "id", default=f"vis_{idx}"))
        otype = _as_str(_get(raw, "object_type", "type", default="unknown")).lower()
        state = _as_str(_get(raw, "state", "status", default=""))
        hint = _as_str(_get(raw, "hint", "key", default=""))
        token = _as_str(_get(raw, "observation_token", "token", default=""))
        obs_t = _as_float(_get(raw, "observed_at_seconds", "timestamp"), 0.0)
        dist_m = _as_float(_get(raw, "distance_m", "distance"), 0.0)
        pos = extract_point2d(_get(raw, "position", "pose", default=raw if _get(raw, "x") is not None else None))
        yaw_raw = _get(raw, "yaw", "heading")
        if yaw_raw is not None:
            yaw = _as_float(yaw_raw, 0.0)
        else:
            ori_vec = _get(raw, "orientation")
            if ori_vec is not None and _get(ori_vec, "z") is not None:
                oz = _as_float(_get(ori_vec, "z"), 0.0)
                unit = _as_str(_get(raw, "orientation_unit"), "degrees").lower()
                yaw = math.radians(oz) if "deg" in unit else oz
            else:
                yaw = 0.0
        length = _as_float(_get(raw, "length_m", "length"), 4.6 if "veh" in otype or "park" in otype else 1.2)
        width = _as_float(_get(raw, "width_m", "width"), 1.95 if "veh" in otype or "park" in otype else 1.2)
        num_id = _as_int(_get(raw, "numeric_id"), 0)
        disp = _as_str(_get(raw, "display_name", "name", default=""))
        uncert = extract_polygon(_get(raw, "uncertainty_region"))
        return cls(
            object_id=oid,
            object_type=otype,
            state=state,
            hint=hint,
            observation_token=token,
            observed_at_seconds=obs_t,
            distance_m=dist_m,
            position=pos,
            yaw=yaw,
            length=length,
            width=width,
            numeric_id=num_id,
            display_name=disp,
            uncertainty_region=uncert,
        )


@dataclass
class NormalizedTrafficSignal:
    road_id: str
    signal_group: str  # "NS" | "EW"
    color: str         # "red" | "yellow" | "green"
    cycle_elapsed_seconds: float = 0.0
    seconds_until_change: float = 15.0

    @classmethod
    def from_raw(cls, raw: Any) -> "NormalizedTrafficSignal":
        return cls(
            road_id=_as_str(_get(raw, "road_id", default="")),
            signal_group=_as_str(_get(raw, "signal_group", default="EW")).upper(),
            color=_as_str(_get(raw, "color", "state", default="green")).lower(),
            cycle_elapsed_seconds=_as_float(_get(raw, "cycle_elapsed_seconds"), 0.0),
            seconds_until_change=_as_float(_get(raw, "seconds_until_change", "remain_seconds"), 15.0),
        )


@dataclass
class NormalizedObservation:
    vehicle_id: str
    role: str = "truck"
    position: Point2D | None = None
    visible_objects: list[NormalizedObservedObject] = field(default_factory=list)
    obstacles: list[NormalizedObstacle] = field(default_factory=list)
    traffic_signals: list[NormalizedTrafficSignal] = field(default_factory=list)
    shared_task_objects: list[NormalizedSharedObject] = field(default_factory=list)
    intersection_owner: str = ""
    roadblock_active: bool = False
    verified_signal_count: int = 0
    total_signal_count: int = 3

    @classmethod
    def from_raw(cls, raw: Any, default_vid: str = "") -> "NormalizedObservation":
        if raw is None:
            return cls(vehicle_id=default_vid)
        vid = _as_str(_get(raw, "vehicle_id", default=default_vid))
        role = normalize_role(_get(raw, "role"), vid, default_role="truck")
        pos = extract_point2d(_get(raw, "position", "pose"))
        vis = [
            NormalizedObservedObject.from_raw(o, i)
            for i, o in enumerate(_get(raw, "visible_objects", default=[]) or [])
        ]
        obs = [
            NormalizedObstacle.from_raw(o, i)
            for i, o in enumerate(_get(raw, "obstacles", default=[]) or [])
        ]
        sigs = [
            NormalizedTrafficSignal.from_raw(s)
            for s in (_get(raw, "traffic_signals", default=[]) or [])
        ]
        shared = [
            NormalizedSharedObject.from_raw(o, i)
            for i, o in enumerate(_get(raw, "shared_task_objects", default=[]) or [])
        ]
        return cls(
            vehicle_id=vid,
            role=role,
            position=pos,
            visible_objects=vis,
            obstacles=obs,
            traffic_signals=sigs,
            shared_task_objects=shared,
            intersection_owner=_as_str(_get(raw, "intersection_owner", default="")),
            roadblock_active=bool(_get(raw, "roadblock_active", default=False)),
            verified_signal_count=_as_int(_get(raw, "verified_signal_count", "verified"), 0),
            total_signal_count=_as_int(_get(raw, "total_signal_count", "total_signal"), 3),
        )


@dataclass
class NormalizedInteractionResult:
    granted: bool
    message: str = ""
    object_id: str = ""
    object_state: Any = None
    vehicle_id: str = ""

    @classmethod
    def from_raw(cls, raw: Any, vehicle_id: str = "", object_id: str = "") -> "NormalizedInteractionResult":
        if raw is None:
            return cls(granted=False, message="empty_response", object_id=object_id, vehicle_id=vehicle_id)
        return cls(
            granted=bool(_get(raw, "granted", "ok", "success", default=False)),
            message=_as_str(_get(raw, "message", "reason", default="")),
            object_id=_as_str(_get(raw, "object_id", default=object_id)),
            object_state=_get(raw, "object_state", "state"),
            vehicle_id=_as_str(_get(raw, "vehicle_id", default=vehicle_id)),
        )


@dataclass
class NormalizedEvent:
    sequence: int
    event_type: str
    message: str
    vehicle_id: str = ""
    object_id: str = ""
    elapsed_seconds: float = 0.0

    @classmethod
    def from_raw(cls, raw: Any) -> "NormalizedEvent":
        return cls(
            sequence=_as_int(_get(raw, "sequence", "seq"), 0),
            event_type=_as_str(_get(raw, "event_type", "type", default="info")),
            message=_as_str(_get(raw, "message", default="")),
            vehicle_id=_as_str(_get(raw, "vehicle_id", default="")),
            object_id=_as_str(_get(raw, "object_id", default="")),
            elapsed_seconds=_as_float(_get(raw, "elapsed_seconds", "timestamp"), 0.0),
        )
