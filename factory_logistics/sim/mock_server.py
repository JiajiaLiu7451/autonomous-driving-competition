"""兼容 metacar-multiagent 0.1.4 协议的厂仓物流 v1/v2/v3 离线闭环裁判模拟器。

完整复现 HTML 赛题详解中的全部考点与 v2 版计分规则：
- v1 基础版：1 运输车 + 1 信号车、8 动态车、3 限速区、6 项计分 = 700 分（无必经点 O）；
- v2 标准版：2 运输车 + 2 信号车、16 动态车、8 限速区、9 项计分 = 1300 分 + 时间附加分；
- v3 进阶版：2 运输车 + 3 信号车、16 动态车、7 限速区、9 项计分 = 1300 分 + 时间附加分；
- 覆盖 30m 观测半径、A->B->C 顺序动态验证码、双车时间窗泊位精度收敛、10m 动态路障扫描与东段封路、
  中央 6m 互斥路口、3.17m/3.33m/4.08m 错位窄口、黄实线 0.1s 压线扣分、15km/h 限速区与三大直接归零规则。
"""

from __future__ import annotations

import json
import math
import random
import socket
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Mapping

from ..perception.geometry import (
    clamp,
    dist,
    obb_corners,
    obb_overlap,
    point_in_polygon,
    point_to_polyline_dist,
    project_onto_path,
    cumulative_arc_lengths,
    wrap_pi,
)
from ..protocol.client import ALLOWED_ACTIONS, ScenarioCommandError
from ..protocol.models import Point2D


@dataclass
class ScoreBreakdown:
    version: str
    task_score: int = 0
    max_task_score: int = 700
    time_bonus: float = 0.0
    safety_deduction: int = 0
    zeroed: bool = False
    zero_reason: str = ""
    elapsed_seconds: float = 0.0
    completed_items: list[str] = field(default_factory=list)
    deduction_events: list[str] = field(default_factory=list)

    @property
    def final_score(self) -> float:
        if self.zeroed:
            return 0.0
        return max(0.0, float(self.task_score - self.safety_deduction) + self.time_bonus)


@dataclass
class _SimVehicle:
    vehicle_id: str
    role: str  # "truck" | "signal"
    x: float
    y: float
    yaw: float
    length: float
    width: float
    wheelbase: float
    max_speed: float
    max_steer_rad: float
    speed_mps: float = 0.0
    accel_mps2: float = 0.0
    throttle: float = 0.0
    brake: float = 0.0
    steering: float = 0.0
    gear: int = 1
    state: str = "Moving"

    # 违规持续计时器
    overspeed_60_s: float = 0.0
    high_accel_s: float = 0.0
    out_of_bounds_s: float = 0.0
    solid_line_contact_s: float = 0.0
    solid_line_cooldown_s: float = 0.0
    collision_cooldown_s: float = 0.0
    zone_overspeed_s: dict[str, float] = field(default_factory=dict)
    penalized_zones: set[str] = field(default_factory=set)
    checkpoint_o_dwell_s: float = 0.0
    entered_mutex_arm: str = ""


@dataclass
class _SimDynamicNPC:
    object_id: str
    category: str
    waypoints: list[Point2D]
    speed_mps: float
    length: float
    width: float
    wp_idx: int = 0
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0


class MockScenarioServer:
    """厂仓多车离线闭环仿真器内核（方法签名与 ScenarioTaskAPI 一一对应，支持 step(dt) 推进物理与裁判）。"""

    ALLOWED_ACTIONS = ALLOWED_ACTIONS

    def __init__(
        self,
        version: str = "v1",
        seed: int = 2026,
        *,
        auto_step_on_control: bool = True,
        step_dt: float = 0.05,
        enable_traffic_lights: bool = True,
    ) -> None:
        ver = version.lower().strip()
        if ver not in ("v1", "v2", "v3"):
            raise ValueError(f"不支持的厂仓版本 {version!r}，可选 'v1' | 'v2' | 'v3'。")
        self.version = ver
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.auto_step_on_control = auto_step_on_control
        self.step_dt = float(step_dt)
        self.enable_traffic_lights = enable_traffic_lights

        self.sim_time_s: float = 0.0
        self.time_limit_s: float = 600.0
        self.time_bonus_T: float = 300.0
        self.time_bonus_w: float = 2.0
        self._lock = threading.RLock()
        self._control_round_seen: set[str] = set()

        # 路网、静态障碍、限速区、车辆与任务状态构建
        self.map_bounds = (-165.0, 205.0, -105.0, 105.0)
        self.mutex_center: Point2D = (0.0, 0.0)
        self.mutex_radius_m: float = 6.0
        self.roads: list[dict[str, Any]] = []
        self._cached_road_geoms: list[tuple[tuple[float, float, float, float], list[Point2D], list[float], list[Point2D], list[Point2D]]] = []
        self.junction_arms: list[dict[str, Any]] = []
        self.signal_approaches: list[dict[str, Any]] = []
        self.static_objects: list[dict[str, Any]] = []
        self.speed_zones: list[dict[str, Any]] = []
        self.vehicles: dict[str, _SimVehicle] = {}
        self.npcs: list[_SimDynamicNPC] = []

        # 任务真值与裁判计分账本
        self.signal_keys: dict[str, str] = {
            "Signal_A": f"KEY-A-{self.rng.randint(1000, 9999)}",
            "Signal_B": f"KEY-B-{self.rng.randint(1000, 9999)}",
            "Signal_C": f"KEY-C-{self.rng.randint(1000, 9999)}",
        }
        self.signal_positions: dict[str, Point2D] = {
            "Signal_A": (-30.0, 68.0),
            "Signal_B": (-25.0, -70.4),
            "Signal_C": (49.7, 26.0),
        }
        self.signal_order = ["Signal_A", "Signal_B", "Signal_C"]
        self.verified_signals: list[str] = []

        self.roadblock_id = "Roadblock_F"
        self.roadblock_pos: Point2D = (58.5, -8.5)
        self.roadblock_scanned: bool = False
        self.closed_road_id = "road_east_closed"
        self.closed_lane_id = "road_east_closed_L0"

        self.intersection_id = "Intersection_Center"
        self.intersection_owner: str = ""
        self.completed_junction_trucks: set[str] = set()

        self.berth_true_poses: dict[str, tuple[float, float, float]] = {}
        self.berth_obs_records: dict[str, dict[str, float]] = {}  # berth_id -> {vid: sim_time}
        self.berth_pre_obs: dict[str, set[str]] = {}
        self.berth_exact: dict[str, bool] = {}
        self.delivered_berths: dict[str, str] = {}  # berth_id -> truck_id

        self.has_checkpoint_o: bool = self.version in ("v2", "v3")
        self.checkpoint_o_pos: Point2D = (108.0, -68.0)
        self.checkpoint_o_completed: bool = False

        # 全局扣分去重标记（表 18：超速 60km/h 本局 1 次，急加减速本局 1 次）
        self._deducted_overspeed_once = False
        self._deducted_accel_once = False
        self.score = ScoreBreakdown(
            version=self.version,
            max_task_score=700 if self.version == "v1" else 1300,
        )
        self.events: list[dict[str, Any]] = []
        self._event_seq: int = 0
        self.finished: bool = False

        self._build_world()

    def connect(self) -> "MockScenarioServer":
        return self

    def start_listening(self) -> "MockScenarioServer":
        return self

    def close(self) -> None:
        pass

    def _emit_event(self, event_type: str, message: str, vehicle_id: str = "", object_id: str = "") -> None:
        self._event_seq += 1
        self.events.append({
            "sequence": self._event_seq,
            "event_type": event_type,
            "message": message,
            "vehicle_id": vehicle_id,
            "object_id": object_id,
            "elapsed_seconds": round(self.sim_time_s, 3),
        })

    def _add_road(
        self,
        road_id: str,
        p_start: Point2D,
        p_end: Point2D,
        *,
        width: float = 4.60,
        succ: list[str] | None = None,
        stop_line: list[Point2D] | None = None,
        is_roundabout: bool = False,
        left_line_type: int = 1,
        right_line_type: int = 2,
    ) -> None:
        steps = max(4, int(math.ceil(dist(p_start[0], p_start[1], p_end[0], p_end[1]) / 3.0)))
        pts = [
            (
                p_start[0] + (p_end[0] - p_start[0]) * (k / steps),
                p_start[1] + (p_end[1] - p_start[1]) * (k / steps),
            )
            for k in range(steps + 1)
        ]
        yaw = math.atan2(p_end[1] - p_start[1], p_end[0] - p_start[0])
        nx, ny = -math.sin(yaw), math.cos(yaw)
        hw = 0.5 * width
        lb = [(px + nx * hw, py + ny * hw) for px, py in pts]
        rb = [(px - nx * hw, py - ny * hw) for px, py in pts]
        self.roads.append({
            "id": road_id,
            "lanes": [{
                "id": f"{road_id}_L0",
                "width": width,
                "path_points": [{"x": px, "y": py} for px, py in pts],
                "left_line_type": left_line_type,
                "right_line_type": right_line_type,
                "left_border": {"type": left_line_type, "path_points": [{"x": px, "y": py} for px, py in lb]},
                "right_border": {"type": right_line_type, "path_points": [{"x": px, "y": py} for px, py in rb]},
            }],
            "successor_ids": list(succ or []),
            "stop_line": [{"x": p[0], "y": p[1]} for p in (stop_line or [])],
            "is_roundabout": is_roundabout,
        })
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        self._cached_road_geoms.append(
            ((min(xs) - 5.0, max(xs) + 5.0, min(ys) - 5.0, max(ys) + 5.0), pts, cumulative_arc_lengths(pts), lb, rb)
        )

    def _build_world(self) -> None:
        # 1) 构建与 HTML 第五章拓扑完全一致的厂仓路网（路口端点预留 8.0m 转弯切角，适配 4.2m 轴距重卡 R_min=6.41m 物理转弯半径）
        # 西区汇入与外环纵向连接道 x = -75 / -79.6
        self._add_road("road_w_far", (-138.0, 0.0), (-83.5, 0.0), succ=["road_c_west_in", "road_w_to_n", "road_w_to_s"])
        self._add_road("road_w_to_n", (-75.0, 8.0), (-75.0, 60.0), succ=["road_north_w"])
        self._add_road("road_w_to_s", (-75.0, -8.0), (-75.0, -60.0), succ=["road_south_w"])
        self._add_road("road_n_to_w", (-79.6, 60.0), (-79.6, 8.0), succ=["road_c_west_in", "road_w_to_s", "road_w_to_n"])
        self._add_road("road_s_to_w", (-79.6, -60.0), (-79.6, -8.0), succ=["road_c_west_in", "road_w_to_n", "road_w_to_s"])

        # 上方纵向/北横路（含 Signal_A @ (-30, 68)）与下方南横路（含 Signal_B @ (-25, -70.4)）
        self._add_road("road_north_w", (-67.0, 68.0), (44.0, 68.0), succ=["road_mid_n_to_c", "road_detour_north", "road_north_w_rev"])
        self._add_road("road_north_w_rev", (44.0, 72.8), (-67.0, 72.8), succ=["road_n_to_w"])
        self._add_road("road_south_w", (-67.0, -68.0), (44.0, -68.0), succ=["road_mid_s_to_c", "road_detour_south", "road_south_w_rev"])
        self._add_road("road_south_w_rev", (44.0, -72.8), (-67.0, -72.8), succ=["road_s_to_w"])

        # 中央互斥十字路口西进东出（仅运输车允许通行，6m 互斥区围绕 (0, 0)）
        self._add_road(
            "road_c_west_in",
            (-67.0, 0.0),
            (-7.0, 0.0),
            succ=["road_c_east_out"],
            stop_line=[(-7.0, -2.2), (-7.0, 2.2)],
        )
        self._add_road("road_c_east_out", (7.0, 0.0), (40.0, 0.0), succ=["road_east_closed", "road_mid_c_to_n", "road_mid_c_to_s"])

        # x = 47.4 / 52.0 中部纵向联络道（含 Signal_C @ (49.7, 26)，南向接近 Roadblock_F @ (58.5, -8.5)，信号车可由此南北互通而绝不碰 (0,0)！）
        self._add_road("road_mid_n_to_c", (52.0, 60.0), (52.0, 8.0), succ=["road_mid_c_to_s", "road_east_closed", "road_mid_c_to_n"])
        self._add_road("road_mid_c_to_s", (52.0, -8.0), (52.0, -60.0), succ=["road_detour_south", "road_south_w_rev", "road_mid_s_to_c"])
        self._add_road("road_mid_s_to_c", (47.4, -60.0), (47.4, -8.0), succ=["road_mid_c_to_n", "road_mid_c_to_s", "road_east_closed"])
        self._add_road("road_mid_c_to_n", (47.4, 8.0), (47.4, 60.0), succ=["road_detour_north", "road_north_w_rev", "road_mid_n_to_c"])

        # 东段封闭道路（穿越直接归零！终点 x=128 与东侧南北绕行联络道 x=135.4 留足 7.4m 安全隔离）
        self._add_road(self.closed_road_id, (59.5, 0.0), (128.0, 0.0), succ=["road_berth_d"])

        # 南北拓扑绕行通路与东端连接道 x = 135.4 / 140 / 144.6（南绕行含必经点 O @ (108, -68)）
        self._add_road("road_detour_north", (60.0, 68.0), (132.0, 68.0), succ=["road_east_n_to_mid"])
        self._add_road("road_east_n_to_mid", (140.0, 60.0), (140.0, 18.0), succ=["road_berth_d", "road_east_mid_to_s", "road_east_mid_to_n"])
        self._add_road("road_east_mid_to_n", (144.6, 18.0), (144.6, 60.0), succ=["road_detour_north_rev"])
        self._add_road("road_detour_north_rev", (132.0, 72.8), (60.0, 72.8), succ=["road_north_w_rev", "road_mid_n_to_c"])

        self._add_road("road_detour_south", (60.0, -68.0), (132.0, -68.0), succ=["road_berth_e", "road_east_s_to_mid", "road_detour_south_rev"])
        self._add_road("road_detour_south_rev", (132.0, -72.8), (60.0, -72.8), succ=["road_south_w_rev", "road_mid_s_to_c"])
        self._add_road("road_east_s_to_mid", (140.0, -60.0), (140.0, 2.0), succ=["road_berth_d", "road_east_mid_to_n"])
        self._add_road("road_east_mid_to_s", (135.4, 2.0), (135.4, -60.0), succ=["road_berth_e", "road_detour_south_rev"])

        # 最东端 D 泊位（中行 y=10）与 E 泊位（底行 y=-68）交付停车坪（紧邻 x=140 东侧路口，距贯通道 ~24m < 30m 观测圈）
        self._add_road("road_berth_d", (148.0, 10.0), (174.0, 10.0), width=4.80, succ=[])
        self._add_road("road_berth_e", (148.0, -68.0), (174.0, -68.0), width=4.80, succ=[])

        # 中央路口几何入口定义
        self.junction_arms = [
            {
                "arm": "W",
                "inbound_road_id": "road_c_west_in",
                "inbound_lane_id": "road_c_west_in_L0",
                "stop_line": [{"x": -7.0, "y": -2.2}, {"x": -7.0, "y": 2.2}],
                "exit_road_id": "road_c_east_out",
                "exit_lane_id": "road_c_east_out_L0",
                "opposite_arm": "E",
                "junction_id": self.intersection_id,
            }
        ]
        self.signal_approaches = [
            {"approach_id": "app_west", "road_id": "road_c_west_in", "signal_group": "EW"},
        ]

        # 2) 静态错位窄口障碍组（严格复刻 HTML 5 模块 1/2：3.33m 东西错位窄口、3.17m 北绕行极窄门、4.08m 泊位偏置入口、封闭区围挡与 4 锥桶）
        self.static_objects = [
            # 西进口北侧占道 -> 剩余南侧 3.33m 净宽（车道宽 4.6m，中心需右偏 ~0.58m）
            {"id": "ob_gate_w", "category": "barrier", "x": -26.0, "y": 1.68, "yaw": 0.0, "length": 2.2, "width": 1.15},
            # 东出口南侧占道 -> 剩余北侧 3.33m 净宽（中心需左偏 ~0.58m，构成二次 S 对线）
            {"id": "ob_gate_e", "category": "barrier", "x": 24.0, "y": -1.68, "yaw": 0.0, "length": 2.2, "width": 1.15},
            # 北绕行 3.17m 极限窄口（2.50m 卡车仅剩 0.67m 总余量！）
            {"id": "ob_h0_gate", "category": "barrier", "x": 96.0, "y": 69.62, "yaw": 0.0, "length": 2.0, "width": 1.35},
            # D 泊位与 E 泊位 4.08m 偏置入口锥桶
            {"id": "ob_berthD_gate", "category": "cone", "x": 154.0, "y": 12.04, "yaw": 0.0, "length": 0.7, "width": 0.7},
            {"id": "ob_berthE_gate", "category": "cone", "x": 154.0, "y": -65.96, "yaw": 0.0, "length": 0.7, "width": 0.7},
            # 东段封闭区围挡与四个警示锥桶（不在静态碰撞扣分中误伤外道，但封死 road_east_closed）
            {"id": "ob_close_fence", "category": "fence", "x": 63.0, "y": 0.0, "yaw": 1.5708, "length": 4.4, "width": 0.8},
            {"id": "ob_close_c1", "category": "cone", "x": 60.5, "y": 1.6, "yaw": 0.0, "length": 0.6, "width": 0.6},
            {"id": "ob_close_c2", "category": "cone", "x": 60.5, "y": -1.6, "yaw": 0.0, "length": 0.6, "width": 0.6},
        ]

        # 3) 15 km/h 限速区（v1: 3 处，v2: 8 处，v3: 7 处）
        all_zone_centers = [
            (-52.0, 68.0),
            (-52.0, -68.0),
            (122.0, -68.0),
            (72.0, 68.0),
            (72.0, -68.0),
            (140.0, 42.0),
            (140.0, -25.0),
            (-105.0, 0.0),
        ]
        n_zones = 3 if self.version == "v1" else (8 if self.version == "v2" else 7)
        for idx in range(n_zones):
            zx, zy = all_zone_centers[idx]
            self.speed_zones.append({
                "zone_id": f"fac_limit_{idx}",
                "limit_kmh": 15.0,
                "zone_entry_warning_m": 20.0,
                "polygon": [
                    {"x": zx - 8.0, "y": zy - 4.0},
                    {"x": zx + 8.0, "y": zy - 4.0},
                    {"x": zx + 8.0, "y": zy + 4.0},
                    {"x": zx - 8.0, "y": zy + 4.0},
                ],
            })

        # 4) 按版本初始化异构车队（v1: 1卡+1轿; v2: 2卡+2轿; v3: 2卡+3轿）与泊位
        self._spawn_fleet_and_berths()
        self._spawn_dynamic_npcs()

    def _spawn_fleet_and_berths(self) -> None:
        # 轻微随机扰动泊位真实坐标（在粗定位不确定框内），检验不写死坐标的动态观测收敛能力
        jx_d = self.rng.uniform(-1.0, 1.0)
        jy_d = self.rng.uniform(-0.28, 0.28)
        self.berth_true_poses["Berth_D"] = (161.5 + jx_d, 10.0 + jy_d, 0.0)
        self.berth_obs_records["Berth_D"] = {}
        self.berth_pre_obs["Berth_D"] = set()
        self.berth_exact["Berth_D"] = False

        if self.version in ("v2", "v3"):
            jx_e = self.rng.uniform(-1.0, 1.0)
            jy_e = self.rng.uniform(-0.28, 0.28)
            self.berth_true_poses["Berth_E"] = (161.5 + jx_e, -68.0 + jy_e, 0.0)
            self.berth_obs_records["Berth_E"] = {}
            self.berth_pre_obs["Berth_E"] = set()
            self.berth_exact["Berth_E"] = False

        def _mk_truck(vid: str, x: float, y: float, yaw: float = 0.0) -> _SimVehicle:
            return _SimVehicle(
                vehicle_id=vid,
                role="truck",
                x=x,
                y=y,
                yaw=yaw,
                length=6.80,
                width=2.50,
                wheelbase=4.20,
                max_speed=14.0,
                max_steer_rad=0.58,
            )

        def _mk_signal(vid: str, x: float, y: float, yaw: float = 0.0) -> _SimVehicle:
            return _SimVehicle(
                vehicle_id=vid,
                role="signal",
                x=x,
                y=y,
                yaw=yaw,
                length=4.60,
                width=1.92,
                wheelbase=2.80,
                max_speed=15.0,
                max_steer_rad=0.62,
            )

        if self.version == "v1":
            self.vehicles["Truck_1"] = _mk_truck("Truck_1", -96.0, 0.0, 0.0)
            self.vehicles["Signal_1"] = _mk_signal("Signal_1", -64.0, 68.0, 0.0)
        elif self.version == "v2":
            self.vehicles["Truck_1"] = _mk_truck("Truck_1", -92.0, 0.0, 0.0)
            self.vehicles["Truck_2"] = _mk_truck("Truck_2", -118.0, 0.0, 0.0)
            self.vehicles["Signal_1"] = _mk_signal("Signal_1", -64.0, 68.0, 0.0)
            self.vehicles["Signal_2"] = _mk_signal("Signal_2", -64.0, -68.0, 0.0)
        else:  # v3
            self.vehicles["Truck_1"] = _mk_truck("Truck_1", -92.0, 0.0, 0.0)
            self.vehicles["Truck_2"] = _mk_truck("Truck_2", -118.0, 0.0, 0.0)
            self.vehicles["Signal_1"] = _mk_signal("Signal_1", -64.0, 68.0, 0.0)
            self.vehicles["Signal_2"] = _mk_signal("Signal_2", -64.0, -68.0, 0.0)
            self.vehicles["Signal_3"] = _mk_signal("Signal_3", 52.0, 52.0, -1.5708)

    def _spawn_dynamic_npcs(self) -> None:
        # 动态社会车辆在外侧辅线/巡逻线上循环运行（v1: 8 辆，v2/v3: 16 辆），测试 30m 感知跟踪与时机窗
        n_npcs = 8 if self.version == "v1" else 16
        patrol_loops = [
            [(-135.0, 12.0), (-85.0, 12.0), (-85.0, 56.0), (-135.0, 56.0)],
            [(-135.0, -12.0), (-85.0, -12.0), (-85.0, -56.0), (-135.0, -56.0)],
            [(72.0, 20.0), (125.0, 20.0), (125.0, 55.0), (72.0, 55.0)],
            [(72.0, -20.0), (125.0, -20.0), (125.0, -55.0), (72.0, -55.0)],
        ]
        for i in range(n_npcs):
            loop = patrol_loops[i % len(patrol_loops)]
            wp_start = i % len(loop)
            p0 = loop[wp_start]
            p1 = loop[(wp_start + 1) % len(loop)]
            cat = "bike" if i % 3 == 0 else "vehicle"
            self.npcs.append(
                _SimDynamicNPC(
                    object_id=f"dyn_npc_{i + 1}",
                    category=cat,
                    waypoints=loop,
                    speed_mps=2.4 if cat == "bike" else 3.8,
                    length=1.8 if cat == "bike" else 4.5,
                    width=0.8 if cat == "bike" else 1.9,
                    wp_idx=(wp_start + 1) % len(loop),
                    x=p0[0] + (p1[0] - p0[0]) * 0.25,
                    y=p0[1] + (p1[1] - p0[1]) * 0.25,
                    yaw=math.atan2(p1[1] - p0[1], p1[0] - p0[0]),
                )
            )

    def _current_shared_objects(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for idx, sid in enumerate(self.signal_order):
            sx, sy = self.signal_positions[sid]
            done = sid in self.verified_signals
            out.append({
                "object_id": sid,
                "object_type": "signal",
                "state": "verified" if done else ("open" if idx == len(self.verified_signals) else "locked"),
                "order_index": idx,
                "position": {"x": sx, "y": sy},
            })

        rb_active = len(self.verified_signals) >= len(self.signal_order)
        out.append({
            "object_id": self.roadblock_id,
            "object_type": "roadblock",
            "state": "scanned" if self.roadblock_scanned else ("active" if rb_active else "inactive"),
            "position": {"x": self.roadblock_pos[0], "y": self.roadblock_pos[1]},
            "road_ids": [self.closed_road_id] if self.roadblock_scanned else [],
            "lane_ids": [self.closed_lane_id] if self.roadblock_scanned else [],
        })

        for bid, (bx, by, byaw) in self.berth_true_poses.items():
            exact = self.berth_exact[bid]
            has_bounded = exact or len(self.berth_pre_obs[bid]) > 0 or len(self.berth_obs_records[bid]) > 0
            lvl = "exact" if exact else ("bounded" if has_bounded else "coarse")
            lvl_idx = 2 if exact else (1 if has_bounded else 0)
            half_box = 4.0 if has_bounded else 10.0
            valid_cnt = 2 if exact else min(1, len(self.berth_obs_records[bid]) + len(self.berth_pre_obs[bid]))
            out.append({
                "object_id": bid,
                "object_type": "berth",
                "state": "delivered" if bid in self.delivered_berths else ("unlocked" if exact else "locating"),
                "information_level": lvl,
                "information_level_index": lvl_idx,
                "required_observation_count": 2,
                "valid_observation_count": valid_cnt,
                "position": {"x": bx, "y": by} if exact else None,
                "yaw": byaw if exact else None,
                "uncertainty_region": [
                    {"x": bx - half_box, "y": by - half_box},
                    {"x": bx + half_box, "y": by - half_box},
                    {"x": bx + half_box, "y": by + half_box},
                    {"x": bx - half_box, "y": by + half_box},
                ],
            })

        if self.has_checkpoint_o:
            out.append({
                "object_id": "Checkpoint_O",
                "object_type": "checkpoint",
                "state": "completed" if self.checkpoint_o_completed else "active",
                "position": {"x": self.checkpoint_o_pos[0], "y": self.checkpoint_o_pos[1]},
            })
        return out

    def get_task(self) -> dict[str, Any]:
        with self._lock:
            objs = [
                {"objective_id": "obj_sig_a", "objective_type": "signal", "object_id": "Signal_A", "order_index": 0, "score": 80},
                {"objective_id": "obj_sig_b", "objective_type": "signal", "object_id": "Signal_B", "order_index": 1, "score": 80},
                {"objective_id": "obj_sig_c", "objective_type": "signal", "object_id": "Signal_C", "order_index": 2, "score": 80},
                {"objective_id": "obj_scan", "objective_type": "scan", "object_id": self.roadblock_id, "order_index": 3, "score": 160},
                {"objective_id": "obj_junc", "objective_type": "intersection", "object_id": self.intersection_id, "required_role": "truck", "score": 100 if self.version == "v1" else 200},
                {"objective_id": "obj_berth_d", "objective_type": "berth", "object_id": "Berth_D", "required_role": "truck", "score": 200},
            ]
            if self.version in ("v2", "v3"):
                objs.append({"objective_id": "obj_berth_e", "objective_type": "berth", "object_id": "Berth_E", "required_role": "truck", "score": 200})
                objs.append({"objective_id": "obj_cp_o", "objective_type": "checkpoint", "object_id": "Checkpoint_O", "score": 300})
            return {
                "scenario_id": f"factory_warehouse_{self.version}",
                "name": f"厂仓物流协同运输 ({self.version.upper()})",
                "instance_seed": self.seed,
                "api_version": "0.1.4",
                "control_mode": "vehicle_control",
                "allowed_actions": list(self.ALLOWED_ACTIONS),
                "objectives": objs,
                "shared_task_objects": self._current_shared_objects(),
                "vehicles": [
                    {
                        "vehicle_id": v.vehicle_id,
                        "role": v.role,
                        "length": v.length,
                        "width": v.width,
                        "wheelbase": v.wheelbase,
                        "max_speed": v.max_speed,
                    }
                    for v in self.vehicles.values()
                ],
            }

    def get_scene_static_data(self) -> dict[str, Any]:
        with self._lock:
            return {
                "roads": self.roads,
                "junction_arms": self.junction_arms,
                "traffic_signal_approaches": self.signal_approaches,
                "static_objects": self.static_objects,
                "speed_zones": self.speed_zones,
                "map_bounds": list(self.map_bounds),
                "mutex_center": {"x": self.mutex_center[0], "y": self.mutex_center[1]},
                "mutex_radius_m": self.mutex_radius_m,
                "vehicles": [
                    {
                        "vehicle_id": v.vehicle_id,
                        "role": v.role,
                        "length": v.length,
                        "width": v.width,
                        "wheelbase": v.wheelbase,
                        "max_speed": v.max_speed,
                    }
                    for v in self.vehicles.values()
                ],
            }

    def get_task_state(self) -> dict[str, Any]:
        with self._lock:
            rb_active = len(self.verified_signals) >= len(self.signal_order)
            unlocked_cnt = sum(1 for ex in self.berth_exact.values() if ex)
            return {
                "phase": "finished" if self.finished else ("delivery" if self.roadblock_scanned else "signals"),
                "verified_signal_count": len(self.verified_signals),
                "total_signal_count": len(self.signal_order),
                "roadblock_active": rb_active,
                "roadblock_scanned": self.roadblock_scanned,
                "unlocked_destination_count": unlocked_cnt,
                "total_destination_count": len(self.berth_true_poses),
                "intersection_owner": self.intersection_owner,
                "instance_seed": self.seed,
                "shared_task_objects": self._current_shared_objects(),
                "completed_junction_vehicles": sorted(self.completed_junction_trucks),
                "delivered_berths": dict(self.delivered_berths),
                "checkpoint_o_completed": self.checkpoint_o_completed,
                "elapsed_seconds": round(self.sim_time_s, 3),
                "finished": self.finished,
                "zeroed": self.score.zeroed,
                "zero_reason": self.score.zero_reason,
            }

    def get_vehicle_ids(self) -> list[str]:
        with self._lock:
            return list(self.vehicles.keys())

    def get_vehicle_state(self, vehicle_id: str) -> dict[str, Any]:
        with self._lock:
            v = self.vehicles[vehicle_id]
            return {
                "vehicle_id": v.vehicle_id,
                "role": v.role,
                "pose": {"x": v.x, "y": v.y, "z": 0.0, "yaw": v.yaw},
                "speed_mps": v.speed_mps,
                "state": v.state,
                "control": {
                    "throttle": v.throttle,
                    "brake": v.brake,
                    "steering": v.steering,
                    "gear": v.gear,
                },
            }

    def get_vehicle_states(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self.get_vehicle_state(vid) for vid in self.vehicles]

    def _current_traffic_signals(self) -> list[dict[str, Any]]:
        if not self.enable_traffic_lights:
            return [{"road_id": "road_c_west_in", "signal_group": "EW", "color": "green", "cycle_elapsed_seconds": 0.0, "seconds_until_change": 30.0}]
        # 26s 周期：18s 绿灯 -> 2s 黄灯 -> 6s 红灯
        cyc = self.sim_time_s % 26.0
        if cyc < 18.0:
            color, rem = "green", 18.0 - cyc
        elif cyc < 20.0:
            color, rem = "yellow", 20.0 - cyc
        else:
            color, rem = "red", 26.0 - cyc
        return [{
            "road_id": "road_c_west_in",
            "signal_group": "EW",
            "color": color,
            "cycle_elapsed_seconds": round(cyc, 2),
            "seconds_until_change": round(rem, 2),
        }]

    def get_observation(self, vehicle_id: str) -> dict[str, Any]:
        with self._lock:
            v = self.vehicles[vehicle_id]
            vis_objs: list[dict[str, Any]] = []
            obs_list: list[dict[str, Any]] = []

            # 1) 30m 半径内可见任务信号（当前开放信号在 <= 3.0m 时暴露 key_visible 与 hint）
            open_sig_id = self.signal_order[len(self.verified_signals)] if len(self.verified_signals) < len(self.signal_order) else ""
            for sid, (sx, sy) in self.signal_positions.items():
                d = dist(v.x, v.y, sx, sy)
                if d <= 30.0:
                    is_key_vis = (sid == open_sig_id) and (d <= 3.0)
                    vis_objs.append({
                        "object_id": sid,
                        "object_type": "signal",
                        "state": "verified" if sid in self.verified_signals else ("key_visible" if is_key_vis else "visible"),
                        "hint": self.signal_keys[sid] if is_key_vis else "",
                        "distance_m": round(d, 3),
                        "position": {"x": sx, "y": sy},
                    })

            # 2) 30m 半径内动态路障
            d_rb = dist(v.x, v.y, self.roadblock_pos[0], self.roadblock_pos[1])
            if d_rb <= 30.0:
                rb_active = len(self.verified_signals) >= len(self.signal_order)
                vis_objs.append({
                    "object_id": self.roadblock_id,
                    "object_type": "roadblock",
                    "state": "scanned" if self.roadblock_scanned else ("active" if rb_active else "inactive"),
                    "distance_m": round(d_rb, 3),
                    "position": {"x": self.roadblock_pos[0], "y": self.roadblock_pos[1]},
                })

            # 3) 30m 半径内泊位与动态观测凭证 token
            all_sigs = len(self.verified_signals) >= len(self.signal_order)
            for bid, (bx, by, byaw) in self.berth_true_poses.items():
                d_b = dist(v.x, v.y, bx, by)
                if d_b <= 30.0:
                    exact = self.berth_exact[bid]
                    # 若尚未精确，颁发带窗口桶的观测凭证
                    win_bucket = int(self.sim_time_s // 8.0)
                    phase_tag = "post" if all_sigs else "pre"
                    token = "" if exact else f"TOK|{bid}|{vehicle_id}|{phase_tag}|{win_bucket}"
                    vis_objs.append({
                        "object_id": bid,
                        "object_type": "berth",
                        "state": "unlocked" if exact else "locating",
                        "observation_token": token,
                        "observed_at_seconds": round(self.sim_time_s, 3),
                        "distance_m": round(d_b, 3),
                        "position": {"x": bx, "y": by} if exact else None,
                        "yaw": byaw if exact else None,
                    })

            # 4) 30m 半径内必经点 O
            if self.has_checkpoint_o:
                d_o = dist(v.x, v.y, self.checkpoint_o_pos[0], self.checkpoint_o_pos[1])
                if d_o <= 30.0:
                    vis_objs.append({
                        "object_id": "Checkpoint_O",
                        "object_type": "checkpoint",
                        "state": "completed" if self.checkpoint_o_completed else "active",
                        "distance_m": round(d_o, 3),
                        "position": {"x": self.checkpoint_o_pos[0], "y": self.checkpoint_o_pos[1]},
                    })

            # 5) 30m 半径内静态与动态实体障碍物
            for sob in self.static_objects:
                if dist(v.x, v.y, sob["x"], sob["y"]) <= 30.0:
                    obs_list.append(dict(sob, is_static=True, speed_mps=0.0))

            for npc in self.npcs:
                if dist(v.x, v.y, npc.x, npc.y) <= 30.0:
                    obs_list.append({
                        "id": npc.object_id,
                        "category": npc.category,
                        "x": npc.x,
                        "y": npc.y,
                        "yaw": npc.yaw,
                        "length": npc.length,
                        "width": npc.width,
                        "vx": npc.speed_mps * math.cos(npc.yaw),
                        "vy": npc.speed_mps * math.sin(npc.yaw),
                        "speed_mps": npc.speed_mps,
                        "is_static": False,
                    })

            return {
                "vehicle_id": vehicle_id,
                "role": v.role,
                "position": {"x": v.x, "y": v.y},
                "visible_objects": vis_objs,
                "obstacles": obs_list,
                "traffic_signals": self._current_traffic_signals(),
                "shared_task_objects": self._current_shared_objects(),
                "intersection_owner": self.intersection_owner,
                "roadblock_active": len(self.verified_signals) >= len(self.signal_order),
                "verified_signal_count": len(self.verified_signals),
                "total_signal_count": len(self.signal_order),
            }

    def interact(
        self,
        vehicle_id: str,
        object_id: str,
        action: str,
        payload: str | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if action not in self.ALLOWED_ACTIONS:
                raise ScenarioCommandError(f"未知交互动作: {action}")
            if vehicle_id not in self.vehicles:
                raise ScenarioCommandError(f"未知车辆: {vehicle_id}")

            v = self.vehicles[vehicle_id]
            data: dict[str, Any] = {}
            if isinstance(payload, str) and payload.strip():
                data = json.loads(payload)
            elif isinstance(payload, Mapping):
                data = dict(payload)

            def _reply(granted: bool, msg: str, state: str = "") -> dict[str, Any]:
                self._emit_event(f"interact_{action}", f"[granted={granted}] {msg}", vehicle_id, object_id)
                return {
                    "granted": granted,
                    "message": msg,
                    "object_id": object_id,
                    "object_state": state,
                    "vehicle_id": vehicle_id,
                }

            # 1) submit_key (80 x 3 = 240 分)
            if action == "submit_key":
                if len(self.verified_signals) >= len(self.signal_order):
                    return _reply(False, "所有现场信号已确认完毕")
                expected_id = self.signal_order[len(self.verified_signals)]
                if object_id != expected_id:
                    return _reply(False, f"信号顺序不符，当前应确认 {expected_id}")
                sx, sy = self.signal_positions[expected_id]
                if dist(v.x, v.y, sx, sy) > 3.05:
                    return _reply(False, "车辆距信号点超过 3m，无法确认现场验证码")
                if str(data.get("key", "")) != self.signal_keys[expected_id]:
                    return _reply(False, "现场验证码错误")
                self.verified_signals.append(expected_id)
                self.score.task_score += 80
                self.score.completed_items.append(f"信号确认:{expected_id}(+80)")
                return _reply(True, f"{expected_id} 确认成功 (+80)", "verified")

            # 2) report_observation (三信号齐备后两辆不同车有效时间窗内各交一份即升为精确等级)
            if action == "report_observation":
                if object_id not in self.berth_true_poses:
                    return _reply(False, f"未知观测对象 {object_id}")
                bx, by, _ = self.berth_true_poses[object_id]
                if dist(v.x, v.y, bx, by) > 30.2:
                    return _reply(False, "目标超出 30m 有效观测范围")
                tok = str(data.get("observation_token", ""))
                if not tok.startswith(f"TOK|{object_id}|{vehicle_id}|"):
                    return _reply(False, "观测凭证无效或与当前车辆不匹配")
                if len(self.verified_signals) < len(self.signal_order):
                    self.berth_pre_obs[object_id].add(vehicle_id)
                    return _reply(True, "三信号未齐备，定位提升至有界精度", "bounded")
                rec = self.berth_obs_records[object_id]
                # 清理超出 30s 时间窗的历史观测
                for k in [vid for vid, ts in rec.items() if self.sim_time_s - ts > 30.0]:
                    del rec[k]
                rec[vehicle_id] = self.sim_time_s
                if len(rec) >= 2:
                    self.berth_exact[object_id] = True
                    return _reply(True, f"{object_id} 双车观测收敛至精确等级", "exact")
                return _reply(True, f"{object_id} 已收录 1/2 份精确阶段观测，等待另一辆车协同观测", "bounded")

            # 3) scan (160 分)
            if action == "scan":
                if object_id != self.roadblock_id:
                    return _reply(False, f"未知路障对象 {object_id}")
                if len(self.verified_signals) < len(self.signal_order):
                    return _reply(False, "A/B/C 信号未全部确认，动态路障尚未激活")
                if dist(v.x, v.y, self.roadblock_pos[0], self.roadblock_pos[1]) > 10.05:
                    return _reply(False, "车辆未进入路障 10m 扫描半径")
                if not self.roadblock_scanned:
                    self.roadblock_scanned = True
                    self.score.task_score += 160
                    self.score.completed_items.append("封闭道路扫描:Roadblock_F(+160)")
                return _reply(True, "动态路障扫描成功，已公开东段封闭道路 (+160)", "scanned")

            # 4) request_entry (仅运输车，扫描完成后、owner为空、入口线前停稳)
            if action == "request_entry":
                if v.role != "truck":
                    return _reply(False, "权限拒绝：仅运输车允许申请中央路口通行权")
                if not self.roadblock_scanned:
                    return _reply(False, "前置未满足：须先完成封闭道路扫描")
                if self.intersection_owner:
                    return _reply(False, f"中央路口正被 {self.intersection_owner} 占用")
                if abs(v.speed_mps) > 0.15:
                    return _reply(False, "申请前须在入口停止线前完全停稳")
                front_x = v.x + v.length * 0.5 * math.cos(v.yaw)
                if not (-11.5 <= front_x <= -6.4 and abs(v.y) <= 2.6 and abs(v.yaw) <= 0.45):
                    return _reply(False, f"车头未处于规定入口车道停止线前 (front_x={front_x:.2f}, y={v.y:.2f})")
                self.intersection_owner = vehicle_id
                v.entered_mutex_arm = "W"
                return _reply(True, f"{vehicle_id} 获得中央路口互斥通行权", "occupied")

            # 5) release (100 分/车；须整车驶出 6m 互斥区并到达对侧东出口车道)
            if action == "release":
                if v.role != "truck":
                    return _reply(False, "权限拒绝：仅运输车可释放路口通行权")
                if self.intersection_owner != vehicle_id:
                    if vehicle_id in self.completed_junction_trucks:
                        return _reply(True, "本车已完成中央路口通行确认", "free")
                    return _reply(False, "本车当前未持有中央路口通行权")
                corners = obb_corners(v.x, v.y, v.yaw, v.length, v.width)
                if any(dist(cx, cy, self.mutex_center[0], self.mutex_center[1]) <= self.mutex_radius_m for cx, cy in corners):
                    return _reply(False, "整车尚未完全驶出 6m 互斥控制区")
                if not (v.x >= 7.0 + 0.5 * v.length and abs(v.y) <= 2.8):
                    return _reply(False, "未到达对侧规定出口车道（原路退回不计完成）")
                self.intersection_owner = ""
                if vehicle_id not in self.completed_junction_trucks:
                    self.completed_junction_trucks.add(vehicle_id)
                    self.score.task_score += 100
                    self.score.completed_items.append(f"中央路口通行:{vehicle_id}(+100)")
                self._check_all_objectives_done()
                return _reply(True, f"{vehicle_id} 成功驶出对侧出口并释放通行权 (+100)", "free")

            # 6) deliver (200 分/泊位；须不同运输车、已完成路口通行、泊位已精确、中心 3m 内停稳)
            if action == "deliver":
                if v.role != "truck":
                    return _reply(False, "权限拒绝：仅运输车允许执行泊位交付")
                if object_id not in self.berth_true_poses:
                    return _reply(False, f"未知泊位 {object_id}")
                if vehicle_id not in self.completed_junction_trucks:
                    return _reply(False, "前置未满足：本运输车尚未完成中央路口通行")
                if not self.berth_exact.get(object_id, False):
                    return _reply(False, f"{object_id} 尚未达到精确位置等级，不可交付")
                if self.delivered_berths.get(object_id) == vehicle_id:
                    return _reply(True, "确认已有交付成果", "delivered")
                if object_id in self.delivered_berths:
                    return _reply(False, f"{object_id} 已由其它运输车完成交付")
                if vehicle_id in self.delivered_berths.values():
                    return _reply(False, "每辆运输车至多只能交付一个泊位")
                bx, by, _ = self.berth_true_poses[object_id]
                if dist(v.x, v.y, bx, by) > 3.0:
                    return _reply(False, f"车辆中心距泊位中心超过 3m ({dist(v.x, v.y, bx, by):.2f}m)")
                if abs(v.speed_mps) > 0.08:
                    return _reply(False, "车辆尚未停稳，无法提交交付")
                self.delivered_berths[object_id] = vehicle_id
                v.state = "Completed"
                self.score.task_score += 200
                self.score.completed_items.append(f"车位停靠交付:{object_id}<-{vehicle_id}(+200)")
                self._check_all_objectives_done()
                return _reply(True, f"{vehicle_id} 成功交付 {object_id} (+200)", "delivered")

            return _reply(False, "未处理的动作")

    def set_vehicle_control(self, vehicle_id: str, control: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            v = self.vehicles[vehicle_id]
            v.throttle = clamp(float(control.get("throttle", 0.0)), 0.0, 1.0)
            v.brake = clamp(float(control.get("brake", 0.0)), 0.0, 1.0)
            v.steering = clamp(float(control.get("steering", 0.0)), -1.0, 1.0)
            g_raw = control.get("gear_code", control.get("gear", 1))
            if isinstance(g_raw, str):
                v.gear = {"NEUTRAL": 0, "DRIVE": 1, "REVERSE": 2, "PARKING": 3}.get(g_raw.upper(), 1)
            else:
                v.gear = int(g_raw)

            if self.auto_step_on_control and not self.finished:
                self._control_round_seen.add(vehicle_id)
                if len(self._control_round_seen) >= len(self.vehicles):
                    self._control_round_seen.clear()
                    self.step(self.step_dt)
            return {"ok": True}

    def get_events(self, after_sequence: int = 0) -> list[dict[str, Any]]:
        with self._lock:
            return [e for e in self.events if e["sequence"] > int(after_sequence)]

    def step(self, dt: float = 0.05) -> None:
        """推进一帧多车阿克曼运动学、动态 NPC 巡逻、必经点 O 自动判定、扣分审计与归零裁决。"""
        with self._lock:
            if self.finished:
                return
            self.sim_time_s += dt
            self.score.elapsed_seconds = self.sim_time_s

            # 1) 更新动态 NPC 位置
            for npc in self.npcs:
                tx, ty = npc.waypoints[npc.wp_idx]
                d_wp = dist(npc.x, npc.y, tx, ty)
                if d_wp <= max(0.8, npc.speed_mps * dt * 1.5):
                    npc.wp_idx = (npc.wp_idx + 1) % len(npc.waypoints)
                    tx, ty = npc.waypoints[npc.wp_idx]
                npc.yaw = math.atan2(ty - npc.y, tx - npc.x)
                npc.x += npc.speed_mps * math.cos(npc.yaw) * dt
                npc.y += npc.speed_mps * math.sin(npc.yaw) * dt

            # 2) 更新受控车运动学与单车裁判检查
            for v in self.vehicles.values():
                prev_x = v.x
                prev_v = v.speed_mps
                if v.gear == 3:
                    acc = -clamp(v.speed_mps / max(0.02, dt), -4.5, 4.5)
                    v.speed_mps = 0.0
                else:
                    gear_dir = -1.0 if v.gear == 2 else 1.0
                    drive_f = v.throttle * 3.8 * gear_dir
                    drag = 0.12 * v.speed_mps
                    if abs(v.speed_mps) > 0.04:
                        brk_f = -math.copysign(v.brake * 5.2, v.speed_mps)
                    else:
                        brk_f = 0.0
                        if v.brake > 0.15 and v.throttle < 0.02:
                            v.speed_mps = 0.0
                    acc = drive_f + brk_f - drag
                    new_v = v.speed_mps + acc * dt
                    # 刹车过零不倒走
                    if v.brake > 0.05 and v.throttle < 0.02 and (new_v * prev_v < 0.0):
                        new_v = 0.0
                    v.speed_mps = clamp(new_v, -4.0, v.max_speed + 4.0)

                v.accel_mps2 = (v.speed_mps - prev_v) / max(1e-3, dt)
                delta = v.steering * v.max_steer_rad
                v.yaw = wrap_pi(v.yaw + (v.speed_mps / v.wheelbase) * math.tan(delta) * dt)
                v.x += v.speed_mps * math.cos(v.yaw) * dt
                v.y += v.speed_mps * math.sin(v.yaw) * dt
                v.state = "Parked" if abs(v.speed_mps) < 0.04 else "Moving"

                # 检查闯红灯 / 闯黄灯 (-50/次)：跨越西进口停止线 x = -7.0 时非绿灯即扣分
                if prev_x < -7.0 <= v.x and abs(v.y) <= 2.6:
                    sig_color = self._current_traffic_signals()[0]["color"]
                    if sig_color in ("red", "yellow"):
                        self.score.safety_deduction += 50
                        msg = f"闯{sig_color}灯:{v.vehicle_id}(-50)"
                        self.score.deduction_events.append(msg)
                        self._emit_event("penalty_signal_light", msg, v.vehicle_id)

                self._audit_single_vehicle_rules(v, dt)
                if self.finished:
                    return

            # 3) 检查自车之间互撞 (-100/次)
            v_list = list(self.vehicles.values())
            for i in range(len(v_list)):
                for j in range(i + 1, len(v_list)):
                    va, vb = v_list[i], v_list[j]
                    if va.collision_cooldown_s <= 0.0 and vb.collision_cooldown_s <= 0.0:
                        ca = obb_corners(va.x, va.y, va.yaw, va.length, va.width)
                        cb = obb_corners(vb.x, vb.y, vb.yaw, vb.length, vb.width)
                        if obb_overlap(ca, cb):
                            self.score.safety_deduction += 100
                            va.collision_cooldown_s = 2.0
                            vb.collision_cooldown_s = 2.0
                            msg = f"车队互撞:{va.vehicle_id}<->{vb.vehicle_id}(-100)"
                            self.score.deduction_events.append(msg)
                            self._emit_event("penalty_collision", msg, va.vehicle_id, vb.vehicle_id)

            # 4) 检查超时 600s 结算
            if self.sim_time_s >= self.time_limit_s:
                self.finished = True
                self.score.time_bonus = 0.0
                self._emit_event("session_timeout", "600s 任务时限届满，按已完成项结算")

    def _trigger_zero(self, reason: str, vehicle_id: str) -> None:
        self.score.zeroed = True
        self.score.zero_reason = reason
        self.score.time_bonus = 0.0
        self.finished = True
        self._emit_event("zeroed", f"直接归零: {reason}", vehicle_id)

    def _audit_single_vehicle_rules(self, v: _SimVehicle, dt: float) -> None:
        v.collision_cooldown_s = max(0.0, v.collision_cooldown_s - dt)
        v.solid_line_cooldown_s = max(0.0, v.solid_line_cooldown_s - dt)

        # --- 直接归零 1：穿越东段封闭道路 (60 <= x <= 128, |y| <= 2.2) ---
        if 60.0 <= v.x <= 128.0 and abs(v.y) <= 2.2:
            self._trigger_zero(f"{v.vehicle_id} 穿越东段封闭道路", v.vehicle_id)
            return

        # --- 直接归零 2：信号车进入中央 6m 互斥区，或运输车未获授权进入中央 6m 互斥区 ---
        if dist(v.x, v.y, self.mutex_center[0], self.mutex_center[1]) < self.mutex_radius_m:
            if v.role != "truck":
                self._trigger_zero(f"信号车 {v.vehicle_id} 误入中央路口互斥控制区", v.vehicle_id)
                return
            if self.intersection_owner != v.vehicle_id:
                self._trigger_zero(f"运输车 {v.vehicle_id} 未取得通行权进入中央互斥控制区", v.vehicle_id)
                return

        # --- 直接归零 3：车辆中心超出场景地图边界 > 1.0 m 且连续 >= 1.0 s ---
        min_x, max_x, min_y, max_y = self.map_bounds
        if v.x < min_x - 1.0 or v.x > max_x + 1.0 or v.y < min_y - 1.0 or v.y > max_y + 1.0:
            v.out_of_bounds_s += dt
            if v.out_of_bounds_s >= 1.0:
                self._trigger_zero(f"{v.vehicle_id} 持续严重越界 >= 1.0s", v.vehicle_id)
                return
        else:
            v.out_of_bounds_s = 0.0

        # --- 必经点 O 自动判定（3m 内保持 >= 0.5s，300 分，无前置条件、每局一次） ---
        if self.has_checkpoint_o and not self.checkpoint_o_completed:
            if dist(v.x, v.y, self.checkpoint_o_pos[0], self.checkpoint_o_pos[1]) <= 3.0:
                v.checkpoint_o_dwell_s += dt
                if v.checkpoint_o_dwell_s >= 0.5:
                    self.checkpoint_o_completed = True
                    self.score.task_score += 300
                    self.score.completed_items.append(f"到达必经点O:{v.vehicle_id}(+300)")
                    self._emit_event("checkpoint_complete", f"{v.vehicle_id} 完成必经点 O (+300)", v.vehicle_id, "Checkpoint_O")
                    self._check_all_objectives_done()
            else:
                v.checkpoint_o_dwell_s = 0.0

        # --- 普通扣分 1：全局超速 > 60 km/h (16.667 m/s) 持续 0.5s (-50，本局 1 次) ---
        if abs(v.speed_mps) > 60.0 / 3.6:
            v.overspeed_60_s += dt
            if v.overspeed_60_s >= 0.5 and not self._deducted_overspeed_once:
                self._deducted_overspeed_once = True
                self.score.safety_deduction += 50
                msg = f"全局超速>60km/h:{v.vehicle_id}(-50)"
                self.score.deduction_events.append(msg)
                self._emit_event("penalty_overspeed", msg, v.vehicle_id)
        else:
            v.overspeed_60_s = 0.0

        # --- 普通扣分 2：15 km/h 限速区内 > 15.5 km/h (4.306 m/s) 持续 0.5s (每车每区 -50) ---
        for zone in self.speed_zones:
            zid = zone["zone_id"]
            poly = [(p["x"], p["y"]) for p in zone["polygon"]]
            if point_in_polygon(v.x, v.y, poly) and abs(v.speed_mps) > 15.5 / 3.6:
                cur_t = v.zone_overspeed_s.get(zid, 0.0) + dt
                v.zone_overspeed_s[zid] = cur_t
                if cur_t >= 0.5 and zid not in v.penalized_zones:
                    v.penalized_zones.add(zid)
                    self.score.safety_deduction += 50
                    msg = f"限速区超速:{v.vehicle_id}@{zid}(-50)"
                    self.score.deduction_events.append(msg)
                    self._emit_event("penalty_zone_overspeed", msg, v.vehicle_id, zid)
            else:
                v.zone_overspeed_s[zid] = 0.0

        # --- 普通扣分 3：急加减速 |a| > 5.0 m/s² 持续 0.5s (-50，本局 1 次) ---
        if abs(v.accel_mps2) > 5.0:
            v.high_accel_s += dt
            if v.high_accel_s >= 0.5 and not self._deducted_accel_once:
                self._deducted_accel_once = True
                self.score.safety_deduction += 50
                msg = f"急加减速>5m/s^2:{v.vehicle_id}(-50)"
                self.score.deduction_events.append(msg)
                self._emit_event("penalty_harsh_accel", msg, v.vehicle_id)
        else:
            v.high_accel_s = 0.0

        # --- 普通扣分 4：与静态锥桶/护栏或动态社会车物理碰撞 (-100/次，围挡除外) ---
        ego_box = obb_corners(v.x, v.y, v.yaw, v.length, v.width)
        if v.collision_cooldown_s <= 0.0:
            for sob in self.static_objects:
                if sob["category"] == "fence":
                    continue
                if dist(v.x, v.y, sob["x"], sob["y"]) > 8.0:
                    continue
                s_box = obb_corners(sob["x"], sob["y"], sob["yaw"], sob["length"], sob["width"])
                if obb_overlap(ego_box, s_box):
                    self.score.safety_deduction += 100
                    v.collision_cooldown_s = 2.0
                    msg = f"碰撞静态障碍:{v.vehicle_id}->{sob['id']}(-100)"
                    self.score.deduction_events.append(msg)
                    self._emit_event("penalty_collision", msg, v.vehicle_id, sob["id"])
                    break

        if v.collision_cooldown_s <= 0.0:
            for npc in self.npcs:
                if dist(v.x, v.y, npc.x, npc.y) > 9.0:
                    continue
                n_box = obb_corners(npc.x, npc.y, npc.yaw, npc.length, npc.width)
                if obb_overlap(ego_box, n_box):
                    self.score.safety_deduction += 100
                    v.collision_cooldown_s = 2.0
                    msg = f"碰撞动态车辆:{v.vehicle_id}->{npc.object_id}(-100)"
                    self.score.deduction_events.append(msg)
                    self._emit_event("penalty_collision", msg, v.vehicle_id, npc.object_id)
                    break

        # --- 普通扣分 5：压道路两侧边线 / 中心黄色实线持续 0.1 s (-50/次，路口开口处除外) ---
        in_junction_opening = (
            dist(v.x, v.y, 0.0, 0.0) <= 11.5
            or (abs(v.x - (-77.0)) <= 13.5)
            or (abs(v.x - 50.0) <= 13.5)
            or (abs(v.x - 140.0) <= 13.5)
        )
        if not in_junction_opening and abs(v.speed_mps) > 0.10:
            best_borders: tuple[list[Point2D], list[Point2D]] | None = None
            best_lat = float("inf")
            for (bx0, bx1, by0, by1), pts, s_tab, lb, rb in self._cached_road_geoms:
                if v.x < bx0 or v.x > bx1 or v.y < by0 or v.y > by1:
                    continue
                pr = project_onto_path(pts, s_tab, v.x, v.y)
                if 3.0 <= pr.s <= s_tab[-1] - 3.0:
                    d_c = dist(v.x, v.y, pr.proj_x, pr.proj_y)
                    if d_c < best_lat:
                        best_lat = d_c
                        best_borders = (lb, rb)
            if best_borders is not None and best_lat <= 3.5:
                lb, rb = best_borders
                touching = any(
                    point_to_polyline_dist(cx, cy, lb) <= 0.03 or point_to_polyline_dist(cx, cy, rb) <= 0.03
                    for cx, cy in ego_box
                )
                if touching:
                    v.solid_line_contact_s += dt
                    if v.solid_line_contact_s >= 0.10 and v.solid_line_cooldown_s <= 0.0:
                        self.score.safety_deduction += 50
                        v.solid_line_cooldown_s = 2.0
                        msg = f"压黄实线/边线>=0.1s:{v.vehicle_id}(-50)"
                        self.score.deduction_events.append(msg)
                        self._emit_event("penalty_line_press", msg, v.vehicle_id)
                else:
                    v.solid_line_contact_s = 0.0

    def _check_all_objectives_done(self) -> None:
        need_trucks = 1 if self.version == "v1" else 2
        need_berths = 1 if self.version == "v1" else 2
        cp_ok = (not self.has_checkpoint_o) or self.checkpoint_o_completed
        if (
            len(self.verified_signals) >= 3
            and self.roadblock_scanned
            and len(self.completed_junction_trucks) >= need_trucks
            and len(self.delivered_berths) >= need_berths
            and cp_ok
            and not self.score.zeroed
        ):
            self.finished = True
            self.score.elapsed_seconds = self.sim_time_s
            self.score.time_bonus = max(0.0, self.time_bonus_w * (self.time_bonus_T - self.sim_time_s))
            self._emit_event(
                "all_completed",
                f"全部任务完成！任务分={self.score.task_score}, 时间分={self.score.time_bonus:.1f}, 总分={self.score.final_score:.1f}",
            )


class JsonLineMockTCPServer:
    """将 MockScenarioServer 暴露为真实 TCP 换行分隔 JSON 服务的联调包装器（同时支持监听端与主动连接算法端）。"""

    def __init__(self, sim: MockScenarioServer, host: str = "127.0.0.1", port: int = 0) -> None:
        self.sim = sim
        self.host = host
        self.port = port
        self._srv_sock: socket.socket | None = None
        self._stop_evt = threading.Event()
        self._threads: list[threading.Thread] = []

    def start_server(self) -> int:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.host, self.port))
        srv.listen(4)
        srv.settimeout(0.25)
        self._srv_sock = srv
        self.port = int(srv.getsockname()[1])
        t = threading.Thread(target=self._accept_loop, daemon=True)
        t.start()
        self._threads.append(t)
        return self.port

    def connect_to_listener(self, target_host: str, target_port: int) -> None:
        """模拟官方 Player 在 listen=True 模式下主动连向参赛程序并推送 announced_task 握手帧。"""
        conn = socket.create_connection((target_host, target_port), timeout=3.0)
        announce = json.dumps({"type": "announce", "task": self.sim.get_task()}, ensure_ascii=False) + "\n"
        conn.sendall(announce.encode("utf-8"))
        t = threading.Thread(target=self._handle_conn, args=(conn,), daemon=True)
        t.start()
        self._threads.append(t)

    def _accept_loop(self) -> None:
        assert self._srv_sock is not None
        while not self._stop_evt.is_set():
            try:
                conn, _ = self._srv_sock.accept()
                t = threading.Thread(target=self._handle_conn, args=(conn,), daemon=True)
                t.start()
                self._threads.append(t)
            except socket.timeout:
                continue
            except OSError:
                break

    def _handle_conn(self, conn: socket.socket) -> None:
        with conn:
            rfile = conn.makefile("r", encoding="utf-8", newline="\n")
            while not self._stop_evt.is_set():
                try:
                    line = rfile.readline()
                except OSError:
                    break
                if not line:
                    break
                try:
                    req = json.loads(line)
                    req_id = req.get("id")
                    method = str(req.get("method", ""))
                    params = req.get("params") or {}
                    fn = getattr(self.sim, method, None)
                    if fn is None or method.startswith("_"):
                        resp = {"id": req_id, "error": {"message": f"unknown_method:{method}"}}
                    else:
                        res = fn(**params) if isinstance(params, dict) else fn(*params)
                        resp = {"id": req_id, "result": res}
                except Exception as exc:
                    resp = {"id": req.get("id") if isinstance(req, dict) else None, "error": {"message": str(exc)}}
                try:
                    conn.sendall((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))
                except OSError:
                    break

    def stop(self) -> None:
        self._stop_evt.set()
        if self._srv_sock is not None:
            try:
                self._srv_sock.close()
            except Exception:
                pass
            self._srv_sock = None
        time.sleep(0.02)
