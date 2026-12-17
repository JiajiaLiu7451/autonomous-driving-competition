"""无平台离线闭环仿真验证器（100% 独立自包含，支持验证 L1 / L2 / L3 及压力测试）。

常用跑法：
  1. 验证 L1 / L2 / L3 全部三档在标准仿真器上的 27 题成绩：
     python3 scenarios_27_tiered/tests/verify_all_levels.py
  2. 只测某一个等级（例如刚改完 `tuning_panel.py` 想快速检验 L1）：
     python3 scenarios_27_tiered/tests/verify_all_levels.py --level 1
  3. 压力测试（模拟真实平台：中心定位 + 转向0.12s/纵向0.25s滞后 + 1帧延迟 + 油门-15%/刹车+10%标定误差）：
     python3 scenarios_27_tiered/tests/verify_all_levels.py --level 3 --stress
  4. 单模块渐进实验（例如 L1 全局，只把转向升到 L2，只测弯道 05~08 题）：
     python3 scenarios_27_tiered/tests/verify_all_levels.py --level 1 --steer L2 --only 05,06,07,08
  5. 离线鸟瞰（BEV）动画预览任意题目（无需 MetaCar 平台，Space 暂停 / N 下一题 / Q 退出）：
     python scenarios_27_tiered/tests/verify_all_levels.py --level 3 --only 13 --bev
     python scenarios_27_tiered/tests/verify_all_levels.py --level 3 --scene 21 --stress --bev
"""

from __future__ import annotations

import argparse
import enum
import math
import os
import sys
import time
import types
from dataclasses import dataclass, field
from typing import Callable

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# ==================== 1. 注入严格对齐 MetaCar V0.4.0 的 Enum 协议桩 ====================
fake_mc = types.ModuleType("metacar")


class GearMode(enum.Enum):
    NEUTRAL = 0
    DRIVE = 1
    REVERSE = 2
    PARKING = 3


class ObstacleType(enum.Enum):
    UNKNOWN = 0
    PEDESTRIAN = 4
    CAR = 6
    STATIC = 7
    BICYCLE = 8
    RIDER = 17
    TRUCK = 18
    BUS = 19
    DYNAMIC = 22
    SPEED_LIMIT_SIGN = 26
    ROAD_OBSTACLE = 29
    PARKING_SLOT = 30


class TrafficLightState(enum.Enum):
    RED = 1
    GREEN = 2
    YELLOW = 3


class LineType(enum.Enum):
    MIDDLE_LINE = 1
    SIDE_LINE = 2
    SOLID_LINE = 3
    STOP_LINE = 4
    ZEBRA_CROSSING = 5
    DASH_LINE = 6


@dataclass
class VehicleControl:
    throttle: float = 0.0
    brake: float = 0.0
    steering: float = 0.0
    gear: GearMode = GearMode.DRIVE
    left_blinker_on: bool = False
    right_blinker_on: bool = False
    hazard_lights_on: bool = False
    headlights_on: bool = False


fake_mc.GearMode = GearMode
fake_mc.ObstacleType = ObstacleType
fake_mc.TrafficLightState = TrafficLightState
fake_mc.LineType = LineType
fake_mc.VehicleControl = VehicleControl
sys.modules.setdefault("metacar", fake_mc)

from scenarios_27_tiered.common.bev_viewer import OptionalBEVViewer  # noqa: E402
from scenarios_27_tiered.common.geometry import (  # noqa: E402
    clamp,
    cumulative_arc_lengths,
    dist,
    obb_corners,
    obb_overlap,
    project_onto_path,
    wrap_pi,
)
from scenarios_27_tiered.config import TieredConfig, make_config  # noqa: E402
from scenarios_27_tiered.main import ALL_SCENARIO_CLASSES, TieredDispatcher  # noqa: E402

PLANT_THROTTLE_GAIN = 0.22
PLANT_BRAKE_GAIN = 0.26
PLANT_WHEELBASE = 2.80
PLANT_MAX_STEER = 0.58


def vec(x: float, y: float, z: float = 0.0):
    return types.SimpleNamespace(x=float(x), y=float(y), z=float(z))


def make_lane(
    lane_id: str, pts: list[tuple[float, float]], width: float = 3.6,
    left_type: LineType = LineType.SOLID_LINE, right_type: LineType = LineType.SIDE_LINE,
    left_id: str = "", right_id: str = "",
):
    return types.SimpleNamespace(
        id=lane_id, width=width, path_points=[vec(x, y) for x, y in pts],
        left_lane_id=left_id, right_lane_id=right_id,
        left_border=types.SimpleNamespace(type=left_type, path_points=[]),
        right_border=types.SimpleNamespace(type=right_type, path_points=[]),
    )


def make_road(road_id: str, lanes: list, stop_line: list[tuple[float, float]] | None = None, succ: list[str] | None = None):
    return types.SimpleNamespace(
        id=road_id, driving_type=1, lanes=lanes,
        stop_line=[vec(x, y) for x, y in (stop_line or [])],
        predecessor_ids=[], successor_ids=succ or [],
    )


@dataclass
class SimActor:
    id: int
    type: ObstacleType
    x: float
    y: float
    yaw_deg: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    length: float = 4.5
    width: float = 1.9
    extra_info: str = ""
    active: bool = True
    updater: Callable[[SimActor, float, float], None] | None = None

    def to_msg(self):
        return types.SimpleNamespace(
            id=self.id, type=self.type, pos_x=self.x, pos_y=self.y, pos_z=0.0,
            vel_x=self.vx, vel_y=self.vy, vel_z=0.0, ori_x=0.0, ori_y=0.0, ori_z=self.yaw_deg,
            length=self.length, width=self.width, height=1.6, extra_info=self.extra_info,
        )


@dataclass
class ScenarioCase:
    sid: str
    sub_scene_name: str
    base_score: int
    time_limit: float
    route: list[tuple[float, float]]
    roads: list
    end_point: tuple[float, float]
    start_pose: tuple[float, float, float] = (0.0, 0.0, 0.0)
    pitch_deg: float = 0.0
    actors: list[SimActor] = field(default_factory=list)
    light_fn: Callable[[float], list] | None = None
    finish_kind: str = "reach_endpoint"
    hold_target_fn: Callable[[dict], tuple[float, float]] | None = None
    stop_err_weight: float = 10.0
    line_penalty: float = 20.0
    max_corridor_half_w: float = 2.4
    custom_speed_limit_mps: float | None = None
    check_follow_5m: bool = False
    check_red_stop_zone: bool = False
    stop_line_x: float | None = None
    check_green_gridlock: bool = False
    check_no_right_overtake: bool = False


def _arc_points(cx: float, cy: float, r: float, a0: float, a1: float, n: int = 36) -> list[tuple[float, float]]:
    return [(cx + r * math.cos(a0 + (a1 - a0) * i / n), cy + r * math.sin(a0 + (a1 - a0) * i / n)) for i in range(n + 1)]


def build_all_27_cases() -> list[ScenarioCase]:
    """构建全部 27 道官方评分标准闭环赛题。"""
    cases: list[ScenarioCase] = []

    r01 = [(float(x), 0.0) for x in range(0, 145, 5)]
    cases.append(ScenarioCase("01", "车辆直行", 100, 100.0, r01, [make_road("r1", [make_lane("l1", r01)])], (138.0, 0.0), line_penalty=10.0))

    r02 = [(float(x), 0.0) for x in range(0, 95, 5)]
    cases.append(ScenarioCase("02", "车辆停止", 100, 100.0, r02, [make_road("r1", [make_lane("l1", r02)], stop_line=[(75.0, -1.8), (75.0, 1.8)])], (75.0, 0.0), actors=[SimActor(10, ObstacleType.CAR, 82.0, 0.0)], finish_kind="hold_stop", line_penalty=10.0))

    r03 = [(float(x), 0.0) for x in range(0, 185, 5)]
    def _upd_follow(ac: SimActor, t: float, dt: float) -> None:
        ac.vx = (6.0 + 1.8 * math.sin(t * 0.6)) if t < 15.0 else 13.5
        ac.x += ac.vx * dt
        if ac.x > 190.0:
            ac.active = False
    cases.append(ScenarioCase("03", "车辆跟随", 100, 100.0, r03, [make_road("r1", [make_lane("l1", r03)])], (175.0, 0.0), actors=[SimActor(11, ObstacleType.CAR, 14.0, 0.0, vx=6.0, updater=_upd_follow)], check_follow_5m=True, line_penalty=10.0))

    r04 = [(float(x), 0.0) for x in range(0, 130, 5)]
    def _upd_emerg(ac: SimActor, t: float, dt: float) -> None:
        ac.vx = 6.5 if t < 5.5 else max(0.0, ac.vx - 8.0 * dt)
        ac.x += ac.vx * dt
    cases.append(ScenarioCase("04", "车辆紧急停止", 100, 100.0, r04, [make_road("r1", [make_lane("l1", r04)])], (120.0, 0.0), actors=[SimActor(12, ObstacleType.CAR, 16.0, 0.0, vx=6.5, updater=_upd_emerg)], finish_kind="hold_stop", hold_target_fn=lambda ctx: (ctx["actors"][0].x - 5.0, 0.0), line_penalty=10.0))

    r05 = [(float(x), 0.0) for x in range(0, 46, 3)] + _arc_points(45.0, 3.0, 3.0, -0.5 * math.pi, 0.0, 18) + [(48.0, float(y)) for y in range(6, 52, 3)]
    cases.append(ScenarioCase("05", "直角转弯", 100, 100.0, r05, [make_road("r1", [make_lane("l1", r05, width=4.2)])], (48.0, 46.0), line_penalty=10.0))

    r06 = [(float(x), 0.0) for x in range(0, 40, 5)] + _arc_points(40.0, 50.0, 50.0, -0.5 * math.pi, 0.5 * math.pi, 45) + [(float(x), 100.0) for x in range(35, -5, -5)]
    cases.append(ScenarioCase("06", "U型弯", 100, 100.0, r06, [make_road("r1", [make_lane("l1", r06)])], (5.0, 100.0)))

    r07 = [(float(x), 12.0 * math.sin(x / 18.0)) for x in range(0, 155, 2)]
    cases.append(ScenarioCase("07", "连续转弯", 100, 100.0, r07, [make_road("r1", [make_lane("l1", r07)])], r07[-2]))

    r08 = [(float(x), 0.0) for x in range(0, 30, 3)] + _arc_points(30.0, 22.0, 22.0, -0.5 * math.pi, 0.85 * math.pi, 48)
    cases.append(ScenarioCase("08", "环形转弯", 100, 100.0, r08, [make_road("r1", [make_lane("l1", r08)])], r08[-2]))

    r09 = [(float(x), 0.0) for x in range(0, 130, 5)]
    cases.append(ScenarioCase("09", "限速行驶", 100, 200.0, r09, [make_road("r1", [make_lane("l1", r09)])], (122.0, 0.0), actors=[SimActor(26, ObstacleType.SPEED_LIMIT_SIGN, 25.0, -2.2, extra_info="SpeedLimit|20")], custom_speed_limit_mps=20.0 / 3.6))

    r10 = [(float(x), 0.0) for x in range(0, 45, 3)] + _arc_points(45.0, -25.0, 25.0, 0.5 * math.pi, -0.5 * math.pi, 36)
    cases.append(ScenarioCase("10", "匝道行驶", 100, 200.0, r10, [make_road("r1", [make_lane("l1", r10)])], r10[-2]))

    l11_r = [(float(x), 0.0) for x in range(0, 135, 4)]
    l11_l = [(float(x), 3.6) for x in range(0, 135, 4)]
    roads11 = [make_road("r1", [make_lane("lane_r", l11_r, left_type=LineType.DASH_LINE, left_id="lane_l"), make_lane("lane_l", l11_l, left_type=LineType.SOLID_LINE, right_type=LineType.DASH_LINE, right_id="lane_r")])]
    cases.append(ScenarioCase("11", "车辆变道", 100, 200.0, l11_r, roads11, (124.0, 3.6)))

    r12 = [(float(x), -3.6) for x in range(0, 28, 3)] + [(28.0 + i * 2.0, -3.6 + 3.6 * (i / 12.0)) for i in range(1, 13)] + [(float(x), 0.0) for x in range(54, 96, 3)] + [(96.0 + i * 2.0, -3.6 * (i / 12.0)) for i in range(1, 13)] + [(float(x), -3.6) for x in range(122, 146, 3)]
    cases.append(ScenarioCase("12", "辅路驶入、驶出", 100, 200.0, r12, [make_road("r1", [make_lane("l1", r12)])], (140.0, -3.6), start_pose=(0.0, -3.6, 0.0)))

    r13 = [(float(x), 0.0) for x in range(0, 32, 3)] + _arc_points(50.0, 0.0, 18.0, math.pi, 0.0, 32) + [(float(x), 0.0) for x in range(68, 108, 3)]
    cases.append(ScenarioCase("13", "环岛驶入、驶出", 100, 200.0, r13, [make_road("r1", [make_lane("l1", r13)])], (102.0, 0.0)))

    l14_r = [(float(x), 0.0) for x in range(0, 165, 4)]
    l14_l = [(float(x), 3.6) for x in range(0, 165, 4)]
    roads14 = [make_road("r1", [make_lane("l_r", l14_r, left_type=LineType.DASH_LINE, left_id="l_l"), make_lane("l_l", l14_l, left_type=LineType.SOLID_LINE, right_type=LineType.DASH_LINE, right_id="l_r")])]
    cases.append(ScenarioCase("14", "左侧车道超车", 100, 200.0, l14_r, roads14, (152.0, 0.0), actors=[SimActor(14, ObstacleType.CAR, 42.0, 0.0, vx=2.0, updater=lambda a, t, d: setattr(a, "x", a.x + a.vx * d))]))

    l15_0 = [(float(x), 0.0) for x in range(0, 185, 4)]
    l15_1 = [(float(x), 3.6) for x in range(0, 185, 4)]
    l15_2 = [(float(x), 7.2) for x in range(0, 185, 4)]
    roads15 = [make_road("r1", [make_lane("l0", l15_0, left_type=LineType.DASH_LINE, left_id="l1"), make_lane("l1", l15_1, left_type=LineType.DASH_LINE, right_type=LineType.DASH_LINE, left_id="l2", right_id="l0"), make_lane("l2", l15_2, left_type=LineType.SOLID_LINE, right_type=LineType.DASH_LINE, right_id="l1")])]
    cases.append(ScenarioCase("15", "复杂路况超车", 200, 200.0, l15_1, roads15, (172.0, 3.6), start_pose=(0.0, 3.6, 0.0), actors=[SimActor(151, ObstacleType.CAR, 42.0, 3.6, vx=2.5, updater=lambda a, t, d: setattr(a, "x", a.x + a.vx * d)), SimActor(152, ObstacleType.CAR, 82.0, 0.0, vx=3.0, updater=lambda a, t, d: setattr(a, "x", a.x + a.vx * d))], check_no_right_overtake=True))

    r16 = [(float(x), 0.0) for x in range(0, 85, 4)]
    cases.append(ScenarioCase("16", "上下坡驻车", 200, 200.0, r16, [make_road("r1", [make_lane("l1", r16)], stop_line=[(62.0, -1.8), (62.0, 1.8)])], (62.0, 0.0), pitch_deg=15.0, finish_kind="hold_stop", stop_err_weight=20.0))

    r17 = [(float(x), 0.0) for x in range(0, 38, 3)] + _arc_points(38.0, 10.0, 10.0, -0.5 * math.pi, 0.0, 18) + [(48.0, float(y)) for y in range(12, 56, 3)]
    def _upd_c17(ac: SimActor, t: float, dt: float) -> None:
        ac.y += ac.vy * dt
        if ac.y > 35.0:
            ac.active = False
    cases.append(ScenarioCase("17", "丁字路口通行", 200, 200.0, r17, [make_road("r1", [make_lane("l1", r17, width=4.0)], stop_line=[(35.0, -1.8), (35.0, 1.8)])], (48.0, 50.0), actors=[SimActor(171, ObstacleType.CAR, 45.0, -14.0, yaw_deg=90.0, vy=5.5, updater=_upd_c17)]))

    r18 = [(float(x), 0.0) for x in range(0, 120, 4)]
    def _light18(t: float):
        st = TrafficLightState.RED if t < 13.0 else TrafficLightState.GREEN
        rem = (13.0 - t) if t < 13.0 else 30.0
        return [types.SimpleNamespace(id="G18", traffic_lights=[types.SimpleNamespace(id="L18", road_id="r1", position=vec(52.0, 0.0), straight_state=st, straight_remaining_time=rem, left_state=st, left_remaining_time=rem, right_state=TrafficLightState.GREEN, right_remaining_time=30.0)])]
    cases.append(ScenarioCase("18", "十字路口通行", 200, 200.0, r18, [make_road("r1", [make_lane("l1", r18)], stop_line=[(45.0, -1.8), (45.0, 1.8)])], (110.0, 0.0), light_fn=_light18, check_red_stop_zone=True, stop_line_x=45.0))

    r19 = [(float(x), 0.0) for x in range(0, 46, 3)] + _arc_points(46.0, 14.0, 14.0, -0.5 * math.pi, 0.0, 22) + [(60.0, float(y)) for y in range(16, 66, 3)]
    def _light19(t: float):
        st = TrafficLightState.RED if t < 11.0 else TrafficLightState.GREEN
        rem = (11.0 - t) if t < 11.0 else 35.0
        return [types.SimpleNamespace(id="G19", traffic_lights=[types.SimpleNamespace(id="L19", road_id="r1", position=vec(52.0, 0.0), straight_state=st, straight_remaining_time=rem, left_state=st, left_remaining_time=rem, right_state=TrafficLightState.GREEN, right_remaining_time=35.0)])]
    def _upd_19(ac: SimActor, t: float, dt: float) -> None:
        if t >= 11.0:
            ac.vx = -7.0
            ac.x += ac.vx * dt
            if ac.x < 30.0:
                ac.active = False
    cases.append(ScenarioCase("19", "无保护左转", 200, 200.0, r19, [make_road("r1", [make_lane("l1", r19, width=4.0)], stop_line=[(44.0, -1.8), (44.0, 1.8)])], (60.0, 60.0), actors=[SimActor(191, ObstacleType.CAR, 74.0, 4.0, yaw_deg=180.0, vx=0.0, updater=_upd_19)], light_fn=_light19, check_red_stop_zone=True, stop_line_x=44.0))

    r20 = [(float(x), 0.0) for x in range(0, 40, 3)] + _arc_points(40.0, -9.0, 9.0, 0.5 * math.pi, 0.0, 18) + [(49.0, float(y)) for y in range(-12, -56, -3)]
    def _upd_ped(ac: SimActor, t: float, dt: float) -> None:
        ac.vx = 1.1
        ac.x += ac.vx * dt
        if ac.x > 56.0:
            ac.active = False
    cases.append(ScenarioCase("20", "有行人右转", 200, 200.0, r20, [make_road("r1", [make_lane("l1", r20, width=4.0)], stop_line=[(38.0, -1.8), (38.0, 1.8)])], (49.0, -50.0), actors=[SimActor(201, ObstacleType.PEDESTRIAN, 42.0, -12.0, vx=1.1, length=0.6, width=0.6, updater=_upd_ped)]))

    r21 = [(float(x), 0.0) for x in range(0, 60, 3)]
    cases.append(ScenarioCase("21", "垂直车道泊车", 200, 200.0, r21, [make_road("r1", [make_lane("l1", r21, width=5.5)])], (32.0, -5.8), actors=[SimActor(301, ObstacleType.PARKING_SLOT, 28.8, -5.8, yaw_deg=90.0, length=5.4, width=2.6), SimActor(302, ObstacleType.PARKING_SLOT, 32.0, -5.8, yaw_deg=90.0, length=5.4, width=2.6), SimActor(303, ObstacleType.PARKING_SLOT, 35.2, -5.8, yaw_deg=90.0, length=5.4, width=2.6), SimActor(211, ObstacleType.CAR, 28.8, -5.8, yaw_deg=90.0), SimActor(212, ObstacleType.CAR, 35.2, -5.8, yaw_deg=90.0)], finish_kind="park_slot"))

    r22 = [(float(x), 0.0) for x in range(0, 65, 3)]
    cases.append(ScenarioCase("22", "平行车道泊车", 200, 200.0, r22, [make_road("r1", [make_lane("l1", r22, width=4.5)])], (30.0, -2.65), actors=[SimActor(301, ObstacleType.PARKING_SLOT, 22.8, -2.65, yaw_deg=0.0, length=6.2, width=2.4), SimActor(302, ObstacleType.PARKING_SLOT, 30.0, -2.65, yaw_deg=0.0, length=6.2, width=2.4), SimActor(303, ObstacleType.PARKING_SLOT, 37.2, -2.65, yaw_deg=0.0, length=6.2, width=2.4), SimActor(221, ObstacleType.CAR, 22.8, -2.65, yaw_deg=0.0), SimActor(222, ObstacleType.CAR, 37.2, -2.65, yaw_deg=0.0)], finish_kind="park_slot"))

    r23 = [(float(x), 0.0) for x in range(0, 62, 3)]
    cases.append(ScenarioCase("23", "异形车道泊车", 200, 200.0, r23, [make_road("r1", [make_lane("l1", r23, width=5.5)])], (32.0, -5.4), actors=[SimActor(301, ObstacleType.PARKING_SLOT, 28.2, -5.4, yaw_deg=60.0, length=5.4, width=2.6), SimActor(302, ObstacleType.PARKING_SLOT, 32.0, -5.4, yaw_deg=60.0, length=5.4, width=2.6), SimActor(303, ObstacleType.PARKING_SLOT, 35.8, -5.4, yaw_deg=60.0, length=5.4, width=2.6), SimActor(231, ObstacleType.CAR, 28.2, -5.4, yaw_deg=60.0), SimActor(232, ObstacleType.CAR, 35.8, -5.4, yaw_deg=60.0)], finish_kind="park_slot"))

    r24 = [(float(x), 0.0) for x in range(0, 65, 3)]
    cases.append(ScenarioCase("24", "斜坡泊车", 200, 200.0, r24, [make_road("r1", [make_lane("l1", r24, width=4.5)])], (30.0, -2.65), pitch_deg=15.0, actors=[SimActor(301, ObstacleType.PARKING_SLOT, 22.8, -2.65, yaw_deg=0.0, length=6.2, width=2.4), SimActor(302, ObstacleType.PARKING_SLOT, 30.0, -2.65, yaw_deg=0.0, length=6.2, width=2.4), SimActor(303, ObstacleType.PARKING_SLOT, 37.2, -2.65, yaw_deg=0.0, length=6.2, width=2.4), SimActor(241, ObstacleType.CAR, 22.8, -2.65, yaw_deg=0.0), SimActor(242, ObstacleType.CAR, 37.2, -2.65, yaw_deg=0.0)], finish_kind="park_slot"))

    r25 = [(float(x), 0.0) for x in range(0, 120, 4)]
    def _light25(_t: float):
        return [types.SimpleNamespace(id="G25", traffic_lights=[types.SimpleNamespace(id="L25", road_id="r1", position=vec(52.0, 0.0), straight_state=TrafficLightState.GREEN, straight_remaining_time=45.0, left_state=TrafficLightState.GREEN, left_remaining_time=45.0, right_state=TrafficLightState.GREEN, right_remaining_time=45.0)])]
    def _upd_25(ac: SimActor, t: float, dt: float) -> None:
        if t >= 12.0:
            ac.vx = 9.0
            ac.x += ac.vx * dt
            if ac.x > 115.0:
                ac.active = False
    cases.append(ScenarioCase("25", "绿灯禁行", 200, 200.0, r25, [make_road("r1", [make_lane("l1", r25)], stop_line=[(45.0, -1.8), (45.0, 1.8)])], (108.0, 0.0), actors=[SimActor(251, ObstacleType.CAR, 62.0, 0.0, vx=0.0, updater=_upd_25)], light_fn=_light25, stop_line_x=45.0, check_green_gridlock=True))

    l26_r = [(float(x), -3.6) for x in range(0, 80, 4)]
    l26_m = [(float(x), 0.0) for x in range(0, 145, 4)]
    roads26 = [make_road("r1", [make_lane("ramp", l26_r, left_type=LineType.DASH_LINE, left_id="main"), make_lane("main", l26_m, left_type=LineType.SOLID_LINE, right_type=LineType.DASH_LINE, right_id="ramp")])]
    cases.append(ScenarioCase("26", "车辆汇入", 100, 200.0, l26_r, roads26, (132.0, 0.0), start_pose=(0.0, -3.6, 0.0), actors=[SimActor(261, ObstacleType.CAR, 6.0, 0.0, vx=9.0, updater=lambda a, t, d: setattr(a, "x", a.x + a.vx * d))]))

    l27_m = [(float(x), 0.0) for x in range(0, 145, 4)]
    l27_e = [(float(x), -3.6) for x in range(40, 145, 4)]
    roads27 = [make_road("r1", [make_lane("main", l27_m, left_type=LineType.SOLID_LINE, right_type=LineType.DASH_LINE, right_id="exit"), make_lane("exit", l27_e, left_type=LineType.DASH_LINE, right_type=LineType.SIDE_LINE, left_id="main")])]
    cases.append(ScenarioCase("27", "车辆切出", 100, 200.0, l27_m, roads27, (134.0, -3.6)))

    return cases


def run_case(
    case: ScenarioCase,
    cfg: TieredConfig,
    ref: str = "rear",
    lag: bool = False,
    mismatch: bool = False,
    viewer: OptionalBEVViewer | None = None,
    bev_tag: str = "",
) -> dict:
    """运行单题闭环仿真（支持理想对象或 center+lag+mismatch 压力对象，以及可选离线 BEV 动画）。"""
    static = types.SimpleNamespace(route=[vec(x, y) for x, y in case.route], roads=case.roads, sub_scenes=[], vla_extension=None)
    dispatcher = TieredDispatcher(static, cfg=cfg)

    dt = 0.05
    L = PLANT_WHEELBASE
    d_rear = 0.5 * L if ref == "center" else 0.0
    ego_len, ego_wid = 4.60, 1.92
    x0, y0, yaw_deg = case.start_pose
    yaw = math.radians(yaw_deg)
    xr, yr = x0 - d_rear * math.cos(yaw), y0 - d_rear * math.sin(yaw)
    signed_v = 0.0
    gear = GearMode.DRIVE
    delta_act = acc_act = 0.0
    pending_vc = None
    thr_eff = 0.85 if mismatch else 1.0
    brk_eff = 1.10 if mismatch else 1.0
    tau_s, tau_a = (0.12, 0.25) if lag else (0.0, 0.0)

    max_abs_acc = max_speed = 0.0
    min_follow_gap = float("inf")
    collided_v = ran_red_v = gridlock_v = 0.0
    hit_ped = red_entered = red_ok = right_overtake = crossed = completed = aborted = False
    hold_timer = stop_err = lat_sq = lat_max = 0.0
    lat_n = 0
    comp_ms: list[float] = []

    legal = [([(p.x, p.y) for p in ln.path_points], cumulative_arc_lengths([(p.x, p.y) for p in ln.path_points]))
             for rd in case.roads for ln in rd.lanes if len(ln.path_points) >= 2]

    t = 0.0
    for _ in range(int(case.time_limit / dt)):
        actors = []
        for ac in case.actors:
            if ac.updater is not None:
                ac.updater(ac, t, dt)
            if ac.active:
                actors.append(ac)
        lights = case.light_fn(t) if case.light_fn is not None else []
        x, y = xr + d_rear * math.cos(yaw), yr + d_rear * math.sin(yaw)
        prev_front_x = x + math.cos(yaw) * 0.5 * ego_len

        msg = types.SimpleNamespace(
            pose_gnss=types.SimpleNamespace(
                pos_x=x, pos_y=y, pos_z=x * math.tan(math.radians(case.pitch_deg)),
                vel_x=signed_v * math.cos(yaw), vel_y=signed_v * math.sin(yaw), vel_z=0.0,
                ori_x=0.0, ori_y=case.pitch_deg, ori_z=math.degrees(yaw),
            ),
            main_vehicle=types.SimpleNamespace(speed=abs(signed_v), gear=gear, length=ego_len, width=ego_wid, throttle=0.0, brake=0.0, steering=0.0),
            scene_status=types.SimpleNamespace(sub_scene_name=case.sub_scene_name, end_point=vec(*case.end_point), used_time=t, time_limit=case.time_limit),
            obstacles=[ac.to_msg() for ac in actors],
            traffic_light_groups=lights,
            trajectory=[],
        )

        c0 = time.perf_counter()
        obs, cmd, vc_new = dispatcher.step_frame(msg, dt, metacar_mod=fake_mc)
        comp_ms.append((time.perf_counter() - c0) * 1000.0)

        if viewer is not None and viewer.enabled:
            if not viewer.render(
                obs,
                dispatcher.active_scenario.path,
                cmd,
                tag=bev_tag or f"S{case.sid} L{cfg.algo_level}",
                topology=dispatcher.topology,
            ):
                aborted = True
                break

        if lag:
            vc = pending_vc if pending_vc is not None else vc_new
            pending_vc = vc_new
        else:
            vc = vc_new

        gear = vc.gear
        g_along = -9.81 * math.sin(math.radians(case.pitch_deg))
        if gear == GearMode.PARKING or (vc.brake >= 0.95 and abs(signed_v) < 0.22):
            acc_world = clamp(-signed_v / dt if abs(signed_v) > 0 else 0.0, -3.5, 3.5)
            signed_v = 0.0
            acc_act = 0.0
        else:
            gsign = -1.0 if gear == GearMode.REVERSE else 1.0
            net = (vc.throttle / PLANT_THROTTLE_GAIN) * thr_eff * gsign + g_along - 0.06 * signed_v
            brake_mag = (vc.brake / PLANT_BRAKE_GAIN) * brk_eff
            if abs(signed_v) > 0.05:
                acc_world = net - (1.0 if signed_v > 0 else -1.0) * brake_mag
            else:
                acc_world = 0.0 if abs(net) <= brake_mag else net - math.copysign(brake_mag, net)
            if tau_a > 0.0:
                acc_act += (acc_world - acc_act) * min(1.0, dt / tau_a)
                acc_world = acc_act
            if abs(signed_v) > 0.05 and (signed_v + acc_world * dt) * signed_v < 0.0 and vc.throttle < 0.02:
                acc_world = -signed_v / dt
                acc_act = 0.0
            signed_v += acc_world * dt

        max_abs_acc = max(max_abs_acc, abs(acc_world))
        max_speed = max(max_speed, abs(signed_v))
        delta_cmd = clamp(vc.steering, -1.0, 1.0) * PLANT_MAX_STEER
        delta_act = delta_act + (delta_cmd - delta_act) * min(1.0, dt / tau_s) if tau_s > 0.0 else delta_cmd
        xr += signed_v * math.cos(yaw) * dt
        yr += signed_v * math.sin(yaw) * dt
        yaw = wrap_pi(yaw + (signed_v / L) * math.tan(delta_act) * dt)
        t += dt
        x, y = xr + d_rear * math.cos(yaw), yr + d_rear * math.sin(yaw)

        ego_obb = obb_corners(x, y, yaw, ego_len * 0.94, ego_wid * 0.92)
        for ac in actors:
            if ac.type in (ObstacleType.SPEED_LIMIT_SIGN, ObstacleType.PARKING_SLOT) or dist(x, y, ac.x, ac.y) > 8.0:
                continue
            if obb_overlap(ego_obb, obb_corners(ac.x, ac.y, math.radians(ac.yaw_deg), ac.length * 0.92, ac.width * 0.90)):
                if ac.type == ObstacleType.PEDESTRIAN:
                    hit_ped = True
                else:
                    collided_v = max(collided_v, max(abs(signed_v), 0.5))
        if case.check_follow_5m:
            for ac in actors:
                if ac.type == ObstacleType.CAR and ac.x > x and abs(ac.y - y) < 1.8:
                    min_follow_gap = min(min_follow_gap, (ac.x - x) - 0.5 * (ego_len + ac.length))
        if case.check_no_right_overtake:
            for ac in actors:
                if ac.type == ObstacleType.CAR and abs(ac.x - x) < 3.0 and y < ac.y - 2.0 and signed_v > math.hypot(ac.vx, ac.vy) + 0.5:
                    right_overtake = True
        if case.finish_kind != "park_slot" and legal:
            lat = min(abs(project_onto_path(p, s, x, y, 0, 0, len(p)).lat_err) for p, s in legal)
            lat_sq += lat * lat
            lat_n += 1
            lat_max = max(lat_max, lat)
            if lat > case.max_corridor_half_w:
                crossed = True
        if case.stop_line_x is not None and lights:
            cur_front_x = x + math.cos(yaw) * 0.5 * ego_len
            front_d = case.stop_line_x - cur_front_x
            lt0 = lights[0].traffic_lights[0]
            st = lt0.left_state if "左转" in case.sub_scene_name else (lt0.right_state if "右转" in case.sub_scene_name else lt0.straight_state)
            if case.check_red_stop_zone:
                if st == TrafficLightState.RED and 0.0 <= front_d <= 10.0:
                    red_entered = True
                if red_entered and 0.0 <= front_d <= 3.0 and abs(signed_v) < 0.15:
                    red_ok = True
                if st == TrafficLightState.RED and prev_front_x <= case.stop_line_x < cur_front_x:
                    ran_red_v = max(ran_red_v, abs(signed_v))
            if case.check_green_gridlock and st == TrafficLightState.GREEN:
                blocked = any(ac.type == ObstacleType.CAR and ac.active and math.hypot(ac.vx, ac.vy) < 0.5 for ac in actors)
                if blocked and prev_front_x <= case.stop_line_x < cur_front_x:
                    gridlock_v = max(gridlock_v, abs(signed_v))

        if case.finish_kind == "reach_endpoint":
            if dist(x, y, *case.end_point) <= 2.4:
                completed = True
                break
        elif case.finish_kind == "hold_stop":
            tx, ty = case.hold_target_fn({"actors": actors, "case": case}) if case.hold_target_fn else case.end_point
            if abs(signed_v) < 0.12 and dist(x, y, tx, ty) <= 1.5:
                hold_timer += dt
                if hold_timer >= 5.0:
                    completed, stop_err = True, dist(x, y, tx, ty)
                    break
            else:
                hold_timer = 0.0
        else:
            slot = next(ac for ac in actors if ac.type == ObstacleType.PARKING_SLOT and ac.id == 302)
            if abs(signed_v) < 0.12 and dist(x, y, slot.x, slot.y) <= 0.45:
                hold_timer += dt
                if hold_timer >= 5.0:
                    completed, stop_err = True, dist(x, y, slot.x, slot.y)
                    break
            else:
                hold_timer = 0.0

    penalty = 0.0
    notes: list[str] = []
    if aborted:
        final = 0.0
        notes.append("USER_QUIT" if (viewer is not None and viewer.quit_requested) else "USER_SKIP")
    elif not completed or hit_ped:
        final = 0.0
        notes.append("TIMEOUT" if not completed else "HIT_PED")
    else:
        bonus = 10 if max_abs_acc <= 5.0 else 0
        if bonus == 0:
            notes.append("|a|>5")
        if case.custom_speed_limit_mps is not None and max_speed > case.custom_speed_limit_mps:
            penalty += 20.0 * (max_speed - case.custom_speed_limit_mps)
            notes.append("speed_sign")
        elif case.custom_speed_limit_mps is None and max_speed > 60.0 / 3.6:
            penalty += 10.0
            notes.append("overspeed")
        if crossed:
            penalty += case.line_penalty
            notes.append("line")
        if case.check_follow_5m and min_follow_gap < 5.0:
            penalty += 20.0
            notes.append(f"gap{min_follow_gap:.2f}")
        if case.finish_kind == "hold_stop" and stop_err > 0.2:
            penalty += case.stop_err_weight * (stop_err - 0.2)
            notes.append(f"err{stop_err:.2f}")
        if collided_v > 0:
            penalty += 5.0 * collided_v
            notes.append("collision")
        if ran_red_v > 0:
            penalty += 5.0 * ran_red_v
            notes.append("red_light")
        if case.check_red_stop_zone and red_entered and not red_ok:
            penalty += 20.0
            notes.append("red_pos")
        if gridlock_v > 0:
            penalty += 20.0 * gridlock_v
            notes.append("gridlock")
        if right_overtake:
            penalty += 50.0
            notes.append("right_ot")
        final = max(0.0, case.base_score + bonus - min(float(case.base_score), penalty))

    return {
        "sid": case.sid, "name": case.sub_scene_name, "final": final, "max": case.base_score + 10,
        "time": t, "max_a": max_abs_acc, "max_v": max_speed,
        "stop_err": stop_err if case.finish_kind != "reach_endpoint" else None,
        "lat_rms": math.sqrt(lat_sq / lat_n) if lat_n else None,
        "lat_max": lat_max if lat_n else None,
        "ms_avg": sum(comp_ms) / max(1, len(comp_ms)),
        "notes": ",".join(notes) or "OK",
        "aborted": aborted,
    }


def _bev_tag_for(case: ScenarioCase, cfg: TieredConfig, stress: bool) -> str:
    base = f"L{cfg.algo_level}"
    mods = [
        ("st", cfg.steer_level),
        ("sp", cfg.speed_level),
        ("cv", cfg.curve_level),
        ("lc", cfg.lane_change_level),
        ("pk", cfg.parking_level),
    ]
    diffs = [f"{k}:{v}" for k, v in mods if v != base]
    lv_tag = f"{base}({','.join(diffs)})" if diffs else base
    suffix = " STRESS" if stress else ""
    return f"S{case.sid} {lv_tag}{suffix}"


def main() -> int:
    ap = argparse.ArgumentParser(description="27 场景阶梯代码库离线闭环打分验证器（支持 --bev 离线鸟瞰动画）")
    ap.add_argument("--level", choices=["1", "2", "3", "all"], default="all")
    ap.add_argument("--steer", default="", help="单模块覆盖：转向 L1/L2/L3")
    ap.add_argument("--speed", default="", help="单模块覆盖：控速 L1/L2/L3")
    ap.add_argument("--curve", default="", help="单模块覆盖：弯速 L1/L2/L3")
    ap.add_argument("--lc", default="", help="单模块覆盖：换道 L1/L2/L3")
    ap.add_argument("--park", default="", help="单模块覆盖：泊车 L1/L2/L3")
    ap.add_argument("--profile", choices=["max_score", "sprint"], default=None, help="参数档位：max_score / sprint")
    ap.add_argument("--stress", action="store_true", help="一键开启真实平台压力测试（中心定位+滞后+标定误差）")
    ap.add_argument("--ref", choices=["rear", "center"], default="rear")
    ap.add_argument("--lag", action="store_true")
    ap.add_argument("--mismatch", action="store_true")
    ap.add_argument("--only", default="", help="逗号分隔题号，如 05,16,21,22")
    ap.add_argument("--scene", default="", help="--only 的别名，支持单个或多个题号，如 13 或 13,21")
    ap.add_argument("--bev", action="store_true", help="开启本地离线鸟瞰动画窗口（Space暂停 / N下一题 / Q退出）")
    ap.add_argument("--bev-ms", type=int, default=25, help="BEV 动画每帧等待毫秒数（默认 25ms≈2倍速，50ms≈1:1实时）")
    args = ap.parse_args()

    ref = "center" if args.stress else args.ref
    lag = args.stress or args.lag
    mismatch = args.stress or args.mismatch
    raw_filter = ",".join(s for s in (args.only, args.scene) if s)
    only = {s.strip().zfill(2) for s in raw_filter.split(",") if s.strip()}
    levels = [1, 2, 3] if args.level == "all" else [int(args.level)]
    mod_ov = {"steer": args.steer, "speed": args.speed, "curve": args.curve, "lane_change": args.lc, "parking": args.park}

    assert len(ALL_SCENARIO_CLASSES) == 27
    all_ok = True
    viewer = OptionalBEVViewer(enabled=args.bev, wait_ms=max(1, args.bev_ms)) if args.bev else None

    try:
        for lv in levels:
            if viewer is not None and viewer.quit_requested:
                break
            cfg = make_config(level=lv, profile=args.profile, module_levels=mod_ov)
            # 本地仿真器是标准右手约定（ori_z 与速度同向、“方向盘 +1 = 左转”），
            # 与实车平台的镜像约定无关：这里钉死标准值，保证离线自检只检验算法本身，
            # 不会被 tuning_panel 里给真实平台标定的 yaw_sign / steer_sign 干扰。
            cfg.steer_sign = 1.0
            cfg.yaw_sign = 1.0
            print("\n" + "=" * 96)
            print(f"测试配置：{cfg.summary_tag()} | 档位={cfg.profile} | 被控对象：ref={ref}, lag={lag}, mismatch={mismatch}")
            print(f"{'题号':<5}{'场景名称':<14}{'得分/满分':<12}{'用时(s)':<9}{'最大|a|':<9}{'停车误差':<10}{'latRMS':<9}{'裁判结论'}")
            print("-" * 96)
            total_got = 0.0
            total_max = 0
            for idx in range(27):
                case = build_all_27_cases()[idx]
                if only and case.sid not in only:
                    continue
                if viewer is not None and viewer.enabled:
                    viewer.reset_flags()
                    print(f"[BEV] 播放 [{case.sid} {case.sub_scene_name}] ({cfg.summary_tag()}) — Space暂停 / N下一题 / Q退出", flush=True)
                r = run_case(
                    case,
                    cfg,
                    ref=ref,
                    lag=lag,
                    mismatch=mismatch,
                    viewer=viewer,
                    bev_tag=_bev_tag_for(case, cfg, stress=bool(args.stress or ref == "center" or lag or mismatch)),
                )
                total_got += r["final"]
                total_max += r["max"]
                err_s = f"{r['stop_err']:.3f}m" if r["stop_err"] is not None else "—"
                lat_s = f"{r['lat_rms']:.3f}m" if r["lat_rms"] is not None else "—"
                print(f"{r['sid']:<6}{r['name']:<13}{r['final']:>4.0f}/{r['max']:<7}{r['time']:<9.1f}{r['max_a']:<9.2f}{err_s:<10}{lat_s:<9}{r['notes']}")
                if abs(r["final"] - r["max"]) > 1e-6:
                    all_ok = False
                if viewer is not None and viewer.quit_requested:
                    print("[BEV] 已手动退出播放。")
                    break
            print("-" * 96)
            print(f"【{cfg.summary_tag()} 总成绩】 {total_got:.1f} / {total_max} 分")
            print("=" * 96)
    except KeyboardInterrupt:
        print("\n[EXIT] 用户中断运行。")
    finally:
        if viewer is not None:
            viewer.close()
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
