"""1:1 实景对齐数字孪生离线裁判模拟器（支持直接加载 map_scanner 抓取的 captured_v*.json 或内置左手系多车道实景孪生包）。

核心实景对齐特性：
1. 完整支持 MetaCar 左手镜像系 (ori_z=+90° 朝南 -y, effective_yaw_sign=-1, effective_steer_sign=-1) 与校准后 4.75 m/s^2 制动物理；
2. 静态数据零 speed_zones，15 km/h 厂区限速区通过 visible_objects (fac_l0_limit / fac_l2_limit, numeric_id>0) 动态下发，并复现 SDK 自动注入静态障碍盒行为；
3. 信号 A/B/C、动态路障与待公开泊位均处于 lv0 零坐标盲区（仅进入 30m 视野才揭晓坐标）；
4. 路障扫码点严格置于封闭段远端东口外 (ob_close_c3/c4 侧，紧邻必经点 O)，检验双端封闭口智能探测；
5. 四车道干线局部 8m 护栏 (ob_axis_narrow)、2.33x2.0m 实景大锥桶、路口内部转向连接道、死胡同陷阱支路及 0.1s 实线/黄线四车角擦碰裁判。
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from ..config import normalize_role
from ..perception.geometry import (
    clamp,
    cumulative_arc_lengths,
    dist,
    obb_corners,
    obb_overlap,
    point_at_arc_length,
    point_in_polygon,
    point_to_polyline_dist,
    point_to_segment_dist,
    signed_dist_to_stop_line,
    wrap_pi,
)
from ..protocol.client import ALLOWED_ACTIONS, ScenarioCommandError
from ..protocol.models import Point2D
from .mock_server import ScoreBreakdown


@dataclass
class _TwinVehicle:
    vehicle_id: str
    display_name: str
    role: str
    x: float
    y: float
    yaw: float  # 标准数学系真实航向 rad (左手系下 ori_z_deg = -degrees(yaw))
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
    solid_touch_s: float = 0.0
    solid_cd_s: float = 0.0
    collide_cd_s: float = 0.0
    redlight_cd_s: float = 0.0
    harsh_acc_s: float = 0.0
    harsh_acc_cd_s: float = 0.0
    zone_over_s: dict[str, float] = field(default_factory=dict)
    penalized_zones: set[str] = field(default_factory=set)
    cp_o_dwell_s: float = 0.0


def _make_lane_dict(
    lane_id: str,
    pts: list[Point2D],
    width: float,
    left_type: int,
    right_type: int,
    left_lane_id: str = "",
    right_lane_id: str = "",
) -> dict[str, Any]:
    lb: list[dict[str, float]] = []
    rb: list[dict[str, float]] = []
    hw = 0.5 * width
    for i, (px, py) in enumerate(pts):
        j = min(len(pts) - 1, i + 1)
        k = max(0, j - 1)
        ty = math.atan2(pts[j][1] - pts[k][1], pts[j][0] - pts[k][0])
        nx, ny = -math.sin(ty), math.cos(ty)
        lb.append({"x": round(px + nx * hw, 3), "y": round(py + ny * hw, 3)})
        rb.append({"x": round(px - nx * hw, 3), "y": round(py - ny * hw, 3)})
    return {
        "id": lane_id,
        "width": width,
        "path_points": [{"x": round(p[0], 3), "y": round(p[1], 3)} for p in pts],
        "left_lane_id": left_lane_id,
        "right_lane_id": right_lane_id,
        "left_border": {"type": left_type, "path_points": lb},
        "right_border": {"type": right_type, "path_points": rb},
    }


def build_synthetic_metacar_bundle(version: str = "v1", seed: int = 2026) -> dict[str, Any]:
    """构建复刻实测 MetaCar v1/v2 左手系拓扑、多车道转向连接道、死胡同陷阱与东口路障的合成数字孪生场景包。"""
    ver = version.lower().strip()
    is_multi = ver in ("v2", "v3")
    roads: list[dict[str, Any]] = []

    def _interp(p0: Point2D, p1: Point2D, step: float = 4.0) -> list[Point2D]:
        n = max(2, int(math.ceil(dist(p0[0], p0[1], p1[0], p1[1]) / step)))
        return [(p0[0] + (p1[0] - p0[0]) * (i / n), p0[1] + (p1[1] - p0[1]) * (i / n)) for i in range(n + 1)]

    def _arc(p0: Point2D, yaw0: float, p1: Point2D, yaw1: float, steps: int = 12) -> list[Point2D]:
        c = dist(p0[0], p0[1], p1[0], p1[1])
        dpsi = min(math.radians(110.0), abs(wrap_pi(yaw1 - yaw0)))
        sc = c / max(0.55, math.cos(0.25 * dpsi) ** 2)
        s0 = sc * (1.22 if dpsi >= math.radians(45.0) else 1.0)
        s1 = sc * (1.06 if dpsi >= math.radians(45.0) else 1.0)
        t0x, t0y = math.cos(yaw0) * s0, math.sin(yaw0) * s0
        t1x, t1y = math.cos(yaw1) * s1, math.sin(yaw1) * s1
        out: list[Point2D] = []
        for k in range(steps + 1):
            u = k / steps
            u2, u3 = u * u, u * u * u
            x = (2 * u3 - 3 * u2 + 1) * p0[0] + (u3 - 2 * u2 + u) * t0x + (-2 * u3 + 3 * u2) * p1[0] + (u3 - u2) * t1x
            y = (2 * u3 - 3 * u2 + 1) * p0[1] + (u3 - 2 * u2 + u) * t0y + (-2 * u3 + 3 * u2) * p1[1] + (u3 - u2) * t1y
            out.append((x, y))
        return out

    def _add_two_lane_road(
        rid: str,
        p0: Point2D,
        p1: Point2D,
        succ: list[str],
        *,
        pred: list[str] | None = None,
        with_stopline: bool = False,
        traffic_sign: int = 0,
    ) -> tuple[str, str, list[Point2D], list[Point2D]]:
        yaw = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
        nx, ny = -math.sin(yaw), math.cos(yaw)
        w = 3.5
        # L0 = 左侧内道 (左双黄实线 1, 右白虚线 6); L1 = 右侧外道 (左白虚线 6, 右边实线 2)
        pts0 = _interp((p0[0] + nx * 1.75, p0[1] + ny * 1.75), (p1[0] + nx * 1.75, p1[1] + ny * 1.75))
        pts1 = _interp((p0[0] - nx * 1.75, p0[1] - ny * 1.75), (p1[0] - nx * 1.75, p1[1] - ny * 1.75))
        l0_id, l1_id = f"{rid}_L0", f"{rid}_L1"
        sl: list[dict[str, float]] = []
        if with_stopline:
            sl = [
                {"x": round(p1[0] + nx * w, 3), "y": round(p1[1] + ny * w, 3)},
                {"x": round(p1[0] - nx * w, 3), "y": round(p1[1] - ny * w, 3)},
            ]
        roads.append({
            "id": rid,
            "driving_type": 1,
            "traffic_sign": traffic_sign,
            "predecessor_ids": list(pred or []),
            "successor_ids": list(succ),
            "stop_line": sl,
            "lanes": [
                _make_lane_dict(l0_id, pts0, w, 1, 6, right_lane_id=l1_id),
                _make_lane_dict(l1_id, pts1, w, 6, 2, left_lane_id=l0_id),
            ],
        })
        return (l0_id, l1_id, pts0, pts1)

    def _add_single_road(
        rid: str,
        pts: list[Point2D],
        succ: list[str],
        *,
        pred: list[str] | None = None,
        width: float = 3.8,
        with_stopline: bool = False,
        is_roundabout: bool = False,
        driving_type: int = 1,
    ) -> str:
        lid = f"{rid}_L0"
        sl: list[dict[str, float]] = []
        if with_stopline and len(pts) >= 2:
            ey = math.atan2(pts[-1][1] - pts[-2][1], pts[-1][0] - pts[-2][0])
            nx, ny = -math.sin(ey), math.cos(ey)
            sl = [
                {"x": round(pts[-1][0] + nx * 0.5 * width, 3), "y": round(pts[-1][1] + ny * 0.5 * width, 3)},
                {"x": round(pts[-1][0] - nx * 0.5 * width, 3), "y": round(pts[-1][1] - ny * 0.5 * width, 3)},
            ]
        unlined = driving_type == 2
        roads.append({
            "id": rid,
            "driving_type": 1,
            "is_roundabout": is_roundabout,
            "predecessor_ids": list(pred or []),
            "successor_ids": list(succ),
            "stop_line": sl,
            "lanes": [_make_lane_dict(lid, pts, width, 0 if unlined else 1, 0 if unlined else 2)],
        })
        return lid

    # 1) 先定义所有有边界实线的主干道路分段（路口处严格留出 >=12m 无标线交叉口净区，精确对齐 OpenDRIVE / MetaCar 522 道路规范！）
    _, _, mn0, mn1 = _add_two_lane_road("r_mid_n_s", (-85.1, 108.0), (-85.1, 78.0), ["j_mid_n_thru", "j_r1c0_rt"], with_stopline=True)
    _, _, en0, en1 = _add_two_lane_road("r_east_n_s", (-11.7, 108.0), (-11.7, 82.0), ["j_ens_to_ems", "j_east_to_mid_w"], with_stopline=True)

    # 北横双向大道（中分带隔离 2.5m，中路口 x in [-98, -72] 断开）
    _, _, ncw0, ncw1 = _add_two_lane_road("r_north_cross_w", (-26.0, 69.5), (-74.0, 69.5), ["j_ncw_to_mids", "j_ncw_to_west"])
    _, _, wnw0, wnw1 = _add_two_lane_road("r_west_n_w", (-98.0, 69.5), (-160.0, 69.5), ["j_wnw_to_ws"])
    _, _, nce1_0, nce1_1 = _add_two_lane_road("r_north_cross_e1", (-150.0, 60.5), (-98.0, 60.5), ["j_nce1_to_nce2", "j_nce_to_mids"])
    _, _, nce2_0, nce2_1 = _add_two_lane_road("r_north_cross_e2", (-72.0, 60.5), (-26.0, 60.5), ["j_nce_to_easts", "j_nce_to_ncw"])

    # 西侧外环双向大动脉（在 y=-172 与 y=-263 两个 T 型路口标准断开）+ 2 段式有进无出死胡同陷阱支路
    _, _, was1_0, was1_1 = _add_two_lane_road("r_west_ave_s", (-175.0, 54.0), (-175.0, -162.0), ["j_was1_to_was2", "r_trap_alley_1"])
    _, _, was2_0, was2_1 = _add_two_lane_road("r_west_ave_s2", (-175.0, -184.0), (-175.0, -252.0), ["j_was2_to_was3"])
    _, _, was3_0, was3_1 = _add_two_lane_road("r_west_ave_s3", (-175.0, -274.0), (-175.0, -314.0), ["j_was_to_se"], with_stopline=True)
    _add_single_road("r_trap_alley_1", _arc(was1_1[-1], -math.pi / 2, (-192.0, -174.0), math.pi), ["r_trap_alley_2"], pred=["r_west_ave_s"], driving_type=2)
    _add_single_road("r_trap_alley_2", _interp((-192.0, -174.0), (-228.0, -186.0)), [])
    _, _, wan0, wan1 = _add_two_lane_road("r_west_ave_n", (-164.0, -312.0), (-164.0, -275.0), ["j_wan1_to_wan2"])
    _, _, wan2_0, wan2_1 = _add_two_lane_road("r_west_ave_n2", (-164.0, -251.0), (-164.0, 48.0), ["j_wan_to_ne"])

    # 东侧外环双向干线（顶口留足 >=15m 标准交叉口转弯净区对齐卡车 R_min=9.35m，y=-263 T 型路口标准断开）
    _, _, ems0, ems1 = _add_two_lane_road("r_east_mid_s", (-11.7, 43.0), (-11.7, -252.0), ["j_ems1_to_ems2"])
    _, _, ems2_0, ems2_1 = _add_two_lane_road("r_east_mid_s2", (-11.7, -274.0), (-11.7, -312.0), ["j_ems_to_sw"])
    _, _, emn0, emn1 = _add_two_lane_road("r_east_mid_n", (-2.5, -314.0), (-2.5, 46.0), ["j_emn_to_nw"])

    # 中轴环岛（22.3m 互斥区，环岛内部为无实线封口虚线环道 driving_type=2，出入口切向平滑衔接 x=-83.35）
    _, _, mus0, mus1 = _add_two_lane_road("r_mid_upper_s", (-85.1, 48.0), (-85.1, -97.55), ["r_rb_in_n"])
    _add_single_road("r_rb_in_n", _interp(mus0[-1], (-83.35, -106.083)), ["r_rb_ring_w"], width=4.8, with_stopline=True)
    ring_pts = _arc((-83.35, -106.083), -math.pi / 2, (-98.5, -129.333), -math.pi / 2, steps=10) + _arc(
        (-98.5, -129.333), -math.pi / 2, (-83.35, -152.58), -math.pi / 2, steps=10
    )[1:]
    _add_single_road("r_rb_ring_w", ring_pts, ["j_rbring_to_out"], width=5.6, is_roundabout=True, driving_type=2)
    _, _, rbo0, rbo1 = _add_two_lane_road("r_rb_out_s", (-85.1, -160.0), (-85.1, -248.0), ["r_closed_mid", "j_rbout_to_west", "j_rbout_to_east"])
    _add_single_road("j_rbring_to_out", _interp(ring_pts[-1], rbo0[0]), ["r_rb_out_s"], pred=["r_rb_ring_w"], driving_type=2)
    _, _, mbw0, mbw1 = _add_two_lane_road("r_mid_bypass_w", (-98.0, -263.0), (-160.0, -263.0), ["j_mbw_to_was"])
    _, _, mbe0, mbe1 = _add_two_lane_road("r_mid_bypass_e", (-72.0, -263.0), (-26.0, -263.0), ["j_mbe_to_ems"])
    _add_single_road("r_closed_mid", _interp((-83.33, -273.0), (-83.33, -310.0)), ["r_south_hub"], width=4.5)

    # 南部仓区双向横贯干线（在泊位 A x=-132 与泊位 B x=-52 入口处标准断开，不跨边实线）
    _, _, sce1_0, sce1_1 = _add_two_lane_road("r_south_cross_e1", (-160.0, -333.33), (-142.0, -333.33), ["j_sce1_to_sce2", "j_sce1_to_ba"])
    _, _, sce2_0, sce2_1 = _add_two_lane_road("r_south_cross_e2", (-122.0, -333.33), (-62.0, -333.33), ["j_sce2_to_sce3", "j_sce2_to_bb"])
    _, _, sce3_0, sce3_1 = _add_two_lane_road("r_south_cross_e3", (-42.0, -333.33), (-18.0, -333.33), ["j_sce_to_emn", "j_sce_to_scw"])
    _, _, scw0, scw1 = _add_two_lane_road("r_south_cross_w", (-24.0, -323.5), (-150.0, -323.5), ["j_scw_to_wan"])
    _add_single_road("r_south_hub", _interp((-83.33, -314.0), (-83.33, -323.5)), ["r_south_cross_e2", "r_south_cross_w"], driving_type=2)

    ba_pts = _interp((-132.0, -342.0), (-132.0, -354.5))
    bb_pts = _interp((-52.0, -342.0), (-52.0, -354.5))
    _add_single_road("r_berth_a_apron", ba_pts, [], width=5.0)
    _add_single_road("r_berth_b_apron", bb_pts, [], width=5.0)

    # 2) 精确按车道中心点一对一构建无标线路口连接道 (driving_type=2 标识无标线路口内连接道，转弯半径 >= 12m 零后轮切角！)
    _add_single_road("j_r1c0_rt", _arc(mn1[-1], -math.pi / 2, wnw1[0], math.pi), ["r_west_n_w"], pred=["r_mid_n_s"], driving_type=2)
    _add_single_road("j_mid_n_thru", _interp(mn0[-1], mus0[0]), ["r_mid_upper_s"], pred=["r_mid_n_s"], driving_type=2)
    _add_single_road("j_ens_to_ems", _interp(en1[-1], ems1[0]), ["r_east_mid_s"], pred=["r_east_n_s"], driving_type=2)
    _add_single_road("j_east_to_mid_w", _arc(en1[-1], -math.pi / 2, ncw1[0], math.pi), ["r_north_cross_w"], pred=["r_east_n_s"], driving_type=2)
    _add_single_road("j_ncw_to_mids", _arc(ncw0[-1], math.pi, mus1[0], -math.pi / 2), ["r_mid_upper_s"], pred=["r_north_cross_w"], driving_type=2)
    _add_single_road("j_ncw_to_west", _interp(ncw0[-1], wnw0[0]), ["r_west_n_w"], pred=["r_north_cross_w"], driving_type=2)
    _add_single_road("j_wnw_to_ws", _arc(wnw0[-1], math.pi, was1_0[0], -math.pi / 2), ["r_west_ave_s"], pred=["r_west_n_w"], driving_type=2)
    _add_single_road("j_was1_to_was2", _interp(was1_0[-1], was2_0[0]), ["r_west_ave_s2"], pred=["r_west_ave_s"], driving_type=2)
    _add_single_road("j_was2_to_was3", _interp(was2_0[-1], was3_0[0]), ["r_west_ave_s3"], pred=["r_west_ave_s2"], driving_type=2)
    _add_single_road("j_was_to_se", _arc(was3_0[-1], -math.pi / 2, sce1_0[0], 0.0), ["r_south_cross_e1"], pred=["r_west_ave_s3"], driving_type=2)
    _add_single_road("j_sce1_to_sce2", _interp(sce1_0[-1], sce2_0[0]), ["r_south_cross_e2"], pred=["r_south_cross_e1"], driving_type=2)
    _add_single_road("j_sce1_to_ba", _arc(sce1_1[-1], 0.0, ba_pts[0], -math.pi / 2), ["r_berth_a_apron"], pred=["r_south_cross_e1"], driving_type=2)
    _add_single_road("j_sce2_to_sce3", _interp(sce2_0[-1], sce3_0[0]), ["r_south_cross_e3"], pred=["r_south_cross_e2"], driving_type=2)
    _add_single_road("j_sce2_to_bb", _arc(sce2_1[-1], 0.0, bb_pts[0], -math.pi / 2), ["r_berth_b_apron"], pred=["r_south_cross_e2"], driving_type=2)
    _add_single_road("j_sce_to_emn", _arc(sce3_1[-1], 0.0, emn1[0], math.pi / 2), ["r_east_mid_n"], pred=["r_south_cross_e3"], driving_type=2)
    sc_turn_pts = _arc(sce3_0[-1], 0.0, (-8.5, -328.4), math.pi / 2, steps=8) + _arc(
        (-8.5, -328.4), math.pi / 2, scw0[0], math.pi, steps=8
    )[1:]
    _add_single_road("j_sce_to_scw", sc_turn_pts, ["r_south_cross_w"], pred=["r_south_cross_e3"], driving_type=2)
    _add_single_road("j_ems1_to_ems2", _interp(ems0[-1], ems2_0[0]), ["r_east_mid_s2"], pred=["r_east_mid_s"], driving_type=2)
    _add_single_road("j_ems_to_sw", _arc(ems2_1[-1], -math.pi / 2, scw1[0], math.pi), ["r_south_cross_w"], pred=["r_east_mid_s2"], driving_type=2)
    _add_single_road("j_scw_to_wan", _arc(scw1[-1], math.pi, wan1[0], math.pi / 2), ["r_west_ave_n"], pred=["r_south_cross_w"], driving_type=2)
    _add_single_road("j_wan1_to_wan2", _interp(wan0[-1], wan2_0[0]), ["r_west_ave_n2"], pred=["r_west_ave_n"], driving_type=2)
    _add_single_road("j_wan_to_ne", _arc(wan2_1[-1], math.pi / 2, nce1_1[0], 0.0), ["r_north_cross_e1"], pred=["r_west_ave_n2"], driving_type=2)
    _add_single_road("j_nce1_to_nce2", _interp(nce1_0[-1], nce2_0[0]), ["r_north_cross_e2"], pred=["r_north_cross_e1"], driving_type=2)
    _add_single_road("j_nce_to_mids", _arc(nce1_1[-1], 0.0, mus1[0], -math.pi / 2), ["r_mid_upper_s"], pred=["r_north_cross_e1"], driving_type=2)
    _add_single_road("j_nce_to_easts", _arc(nce2_1[-1], 0.0, ems0[0], -math.pi / 2), ["r_east_mid_s"], pred=["r_north_cross_e2"], driving_type=2)
    _add_single_road("j_nce_to_ncw", _arc(nce2_0[-1], 0.0, ncw0[0], math.pi), ["r_north_cross_w"], pred=["r_north_cross_e2"], driving_type=2)
    _add_single_road("j_emn_to_nw", _arc(emn0[-1], math.pi / 2, ncw1[0], math.pi), ["r_north_cross_w"], pred=["r_east_mid_n"], driving_type=2)
    _add_single_road("j_rbout_to_west", _arc(rbo1[-1], -math.pi / 2, mbw1[0], math.pi), ["r_mid_bypass_w"], pred=["r_rb_out_s"], driving_type=2)
    _add_single_road("j_mbw_to_was", _arc(mbw0[-1], math.pi, was3_0[0], -math.pi / 2), ["r_west_ave_s3"], pred=["r_mid_bypass_w"], driving_type=2)
    _add_single_road("j_rbout_to_east", _arc(rbo0[-1], -math.pi / 2, mbe1[0], 0.0), ["r_mid_bypass_e"], pred=["r_rb_out_s"], driving_type=2)
    _add_single_road("j_mbe_to_ems", _arc(mbe1[-1], 0.0, ems2_1[0], -math.pi / 2), ["r_east_mid_s2"], pred=["r_mid_bypass_e"], driving_type=2)

    # 车辆阵容（严格采用 MetaCar 左手镜像系 ori_z=+90° => 标准数学系 yaw=-90° 朝南！）
    vehicles: list[dict[str, Any]] = [
        {
            "vehicle_id": "el_truck_1",
            "display_name": "运输车1",
            "role": "truck",
            "length": 4.75,
            "width": 1.95,
            "wheelbase": 4.05,
            "max_speed_mps": 15.0,
            "max_steer_deg": 35.0,
        },
        {
            "vehicle_id": "el_signal_2",
            "display_name": "信号车2",
            "role": "signal",
            "length": 4.70,
            "width": 1.82,
            "wheelbase": 2.85,
            "max_speed_mps": 16.5,
            "max_steer_deg": 38.0,
        },
    ]
    spawn_poses: dict[str, dict[str, float]] = {
        "el_truck_1": {"x": -13.45, "y": 96.0, "yaw": -math.pi / 2, "raw_ori_z_deg": 90.0},
        "el_signal_2": {"x": -86.85, "y": 96.0, "yaw": -math.pi / 2, "raw_ori_z_deg": 90.0},
    }
    if is_multi:
        vehicles.extend([
            {
                "vehicle_id": "el_truck_2",
                "display_name": "运输车2",
                "role": "truck",
                "length": 4.75,
                "width": 1.95,
                "wheelbase": 4.05,
                "max_speed_mps": 15.0,
                "max_steer_deg": 35.0,
            },
            {
                "vehicle_id": "el_signal_1",
                "display_name": "信号车1",
                "role": "signal",
                "length": 4.70,
                "width": 1.82,
                "wheelbase": 2.85,
                "max_speed_mps": 16.5,
                "max_steer_deg": 38.0,
            },
        ])
        # 复刻实测 v2/v3 四象限跨街区分布出生位姿
        spawn_poses["el_truck_2"] = {"x": -165.75, "y": -20.0, "yaw": math.pi / 2, "raw_ori_z_deg": -90.0}
        spawn_poses["el_signal_1"] = {"x": -4.25, "y": -60.0, "yaw": math.pi / 2, "raw_ori_z_deg": -90.0}
        if ver == "v3":
            vehicles.append({
                "vehicle_id": "el_signal_3",
                "display_name": "信号车3",
                "role": "signal",
                "length": 4.70,
                "width": 1.82,
                "wheelbase": 2.85,
                "max_speed_mps": 16.5,
                "max_steer_deg": 38.0,
            })
            spawn_poses["el_signal_3"] = {"x": -162.25, "y": -240.0, "yaw": math.pi / 2, "raw_ori_z_deg": -90.0}

    static_objects = [
        # 封闭区双端锥桶 (2.33 x 2.00m) + 施工围挡 (ori_z=90°)
        {"object_id": "ob_close_c1", "category": "cone", "x": -79.5, "y": -275.0, "yaw": 0.0, "raw_ori_z_deg": 0.0, "length": 2.33, "width": 2.0, "is_closure_anchor": True, "extra_info": "封闭区西端锥桶"},
        {"object_id": "ob_close_c2", "category": "cone", "x": -87.17, "y": -275.0, "yaw": 0.0, "raw_ori_z_deg": 0.0, "length": 2.33, "width": 2.0, "is_closure_anchor": True, "extra_info": "封闭区西端锥桶"},
        {"object_id": "ob_close_fence", "category": "fence", "x": -83.33, "y": -291.67, "yaw": -math.pi / 2, "raw_ori_z_deg": 90.0, "length": 2.67, "width": 8.0, "is_closure_fence": True, "extra_info": "施工围挡，扫码点位于东口外"},
        {"object_id": "ob_close_c3", "category": "cone", "x": -79.5, "y": -308.33, "yaw": 0.0, "raw_ori_z_deg": 0.0, "length": 2.33, "width": 2.0, "is_closure_anchor": True, "extra_info": "封闭区东端锥桶"},
        {"object_id": "ob_close_c4", "category": "cone", "x": -87.17, "y": -308.33, "yaw": 0.0, "raw_ori_z_deg": 0.0, "length": 2.33, "width": 2.0, "is_closure_anchor": True, "extra_info": "封闭区东端锥桶"},
        # 西外环外道占道护栏 ob_axis_narrow (封死 r_west_ave_s_L1 外道，迫使走白虚线切入东侧 L0 内道通过！)
        {"object_id": "ob_axis_narrow", "category": "barrier", "x": -176.85, "y": -45.0, "yaw": -math.pi / 2, "raw_ori_z_deg": 90.0, "length": 3.2, "width": 2.9, "extra_info": "主干道局部护栏收窄，车辆须在东侧车道通过"},
        # 环岛出口单侧窄口锥桶 (2.33 x 2.0m)
        {"object_id": "ob_rb_out_cone", "category": "cone", "x": -87.2, "y": -185.0, "yaw": 0.0, "raw_ori_z_deg": 0.0, "length": 2.33, "width": 2.0, "extra_info": "环岛出口收窄锥桶"},
    ]

    junction_arms = [
        {
            "arm": "N",
            "junction_id": "el_mutex_roundabout",
            "inbound_road_id": "r_rb_in_n",
            "inbound_lane_id": "r_rb_in_n_L0",
            "stop_line": [[-81.05, -106.083], [-85.65, -106.083]],
            "opposite_arm": "S",
            "exit_road_id": "r_rb_out_s",
            "exit_lane_id": "r_rb_out_s_L0",
        }
    ]
    signal_approaches = [
        {"approach_id": "j_r1c0/W-in", "road_id": "r_mid_n_s", "signal_group": "SG_NORTH"},
        {"approach_id": "j_r1c2/N-in", "road_id": "r_east_n_s", "signal_group": "SG_EAST"},
    ]

    shared_objs = [
        {"object_id": "sig_live_A", "object_type": "signal", "state": "ready", "information_level": "lv0", "display_name": "信号 A", "order_index": 0},
        {"object_id": "sig_live_B", "object_type": "signal", "state": "locked", "information_level": "lv0", "display_name": "信号 B", "order_index": 1},
        {"object_id": "sig_live_C", "object_type": "signal", "state": "locked", "information_level": "lv0", "display_name": "信号 C", "order_index": 2},
        {"object_id": "el_mutex_roundabout", "object_type": "intersection", "state": "locked", "information_level": "lv3", "position": [-83.33, -129.33], "display_name": "互斥环岛", "order_index": 3},
        {"object_id": "cp_live_O", "object_type": "checkpoint", "state": "ready", "information_level": "lv3", "position": [-83.33, -333.33], "display_name": "必经点 O", "order_index": 4},
    ]

    discovered_truth = {
        "sig_live_A": {"object_id": "sig_live_A", "object_type": "signal", "position": [-174.0, 20.0]},
        "sig_live_B": {"object_id": "sig_live_B", "object_type": "signal", "position": [-174.0, -210.0]},
        "sig_live_C": {"object_id": "sig_live_C", "object_type": "signal", "position": [-11.5, -140.0]},
        "rb_live_F": {"object_id": "rb_live_F", "object_type": "roadblock", "position": [-83.33, -321.0]},
        "berth_live_A": {"object_id": "berth_live_A", "object_type": "destination", "position": [-132.0, -349.0], "yaw": -math.pi / 2},
        "berth_live_B": {"object_id": "berth_live_B", "object_type": "destination", "position": [-52.0, -349.0], "yaw": -math.pi / 2},
        "fac_l0_limit": {"object_id": "fac_l0_limit", "object_type": "speed_limit_zone", "display_name": "厂区限速15", "position": [-175.0, -110.0], "length": 24.0, "width": 16.0, "numeric_id": 9001},
        "fac_l2_limit": {"object_id": "fac_l2_limit", "object_type": "speed_limit_zone", "display_name": "仓区限速15", "position": [-102.0, -333.33], "length": 24.0, "width": 16.0, "numeric_id": 9002},
    }

    return {
        "schema_version": "1.0",
        "scenario_id": f"metacar_twin_{ver}",
        "name": f"厂仓物流协同运输({ver}实景孪生)",
        "instance_seed": seed,
        "coordinate_system": "metacar_left_handed",
        "effective_yaw_sign": -1.0,
        "effective_steer_sign": -1.0,
        "task_def": {
            "scenario_id": f"metacar_twin_{ver}",
            "name": f"厂仓物流协同运输({ver}实景孪生)",
            "instance_seed": seed,
            "coordinate_system": "metacar_left_handed",
            "allowed_actions": sorted(ALLOWED_ACTIONS),
            "vehicles": vehicles,
            "objectives": [
                {"objective_id": "obj_scan", "objective_type": "roadblock_scan"},
                {"objective_id": "obj_berth_1", "objective_type": "berth_delivery"},
            ] + ([{"objective_id": "obj_berth_2", "objective_type": "berth_delivery"}] if is_multi else []),
            "shared_task_objects": shared_objs,
        },
        "static_data": {
            "coordinate_system": "metacar_left_handed",
            "roads": roads,
            "vehicles": vehicles,
            "static_objects": static_objects,
            "junction_arms": junction_arms,
            "traffic_signal_approaches": signal_approaches,
            "speed_zones": [],  # 精确对齐实测：MultiVehicleSceneStaticData 不含 speed_zones！
            "mutex_center": [-83.33, -129.33],
            "mutex_radius_m": 22.3,
        },
        "spawn_poses": spawn_poses,
        "discovered_objects": discovered_truth,
    }


class AlignedSceneServer:
    """加载实景扫描包 captured_v*.json 或合成孪生包的 1:1 离线物理与裁判仿真引擎。"""

    ALLOWED_ACTIONS = ALLOWED_ACTIONS

    def __init__(
        self,
        bundle: Mapping[str, Any],
        *,
        seed: int = 2026,
        auto_step_on_control: bool = True,
        step_dt: float = 0.05,
        enable_traffic_lights: bool = True,
    ) -> None:
        self.bundle = dict(bundle)
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.auto_step_on_control = auto_step_on_control
        self.step_dt = float(step_dt)
        self.enable_traffic_lights = enable_traffic_lights

        self.yaw_sign = float(bundle.get("effective_yaw_sign", -1.0) or -1.0)
        self.steer_sign = float(bundle.get("effective_steer_sign", -1.0) or -1.0)
        self.sim_time_s: float = 0.0
        self.finished: bool = False
        self._control_round_seen: set[str] = set()
        self.events: list[dict[str, Any]] = []
        self._event_seq: int = 0

        self.tdef_raw: dict[str, Any] = json.loads(json.dumps(bundle["task_def"]))
        self.sdata_raw: dict[str, Any] = json.loads(json.dumps(bundle["static_data"]))
        self.mutex_center: Point2D = tuple(self.sdata_raw.get("mutex_center") or (-83.33, -129.33))  # type: ignore[assignment]
        self.mutex_radius_m: float = float(self.sdata_raw.get("mutex_radius_m") or 22.3)

        # 解析车辆与出生位姿
        self.hint_template: str = "{key}"
        self.vehicles: dict[str, _TwinVehicle] = {}
        spawns = bundle.get("spawn_poses") or {}
        raw_vehs = list(self.sdata_raw.get("vehicles") or self.tdef_raw.get("vehicles") or [])
        for idx, rv in enumerate(raw_vehs):
            vid = str(rv.get("vehicle_id") or rv.get("id") or f"veh_{idx}")
            disp = str(rv.get("display_name") or rv.get("name") or vid)
            role = normalize_role(rv.get("role"), vid, display_name=disp)
            sp = spawns.get(vid, {})
            sx = float(sp.get("x", -13.45 if role == "truck" else -86.85))
            sy = float(sp.get("y", 98.0 - idx * 8.0))
            syaw = float(sp.get("yaw", -math.pi / 2))
            def_steer_deg = 23.5 if role == "truck" else 26.2
            self.vehicles[vid] = _TwinVehicle(
                vehicle_id=vid,
                display_name=disp,
                role=role,
                x=sx,
                y=sy,
                yaw=syaw,
                length=float(rv.get("length") or rv.get("length_m") or 4.75),
                width=float(rv.get("width") or rv.get("width_m") or (1.90 if role == "truck" else 1.82)),
                wheelbase=float(rv.get("wheelbase") or (4.08 if role == "truck" else 2.85)),
                max_speed=float(rv.get("max_speed_mps") or rv.get("max_speed") or 15.5),
                max_steer_rad=math.radians(float(rv.get("max_steer_deg") or def_steer_deg)),
            )

        self.truck_ids = [vid for vid, v in self.vehicles.items() if v.role == "truck"]
        self.expected_berths = min(2, max(1, len(self.truck_ids)))

        # 建立车道实线边界 (带包围盒加速索引，提速 30x) 与停止线几何索引
        self.solid_borders: list[tuple[tuple[float, float, float, float], list[Point2D]]] = []
        self.road_stoplines: dict[str, tuple[Point2D, Point2D, float]] = {}
        all_non_mutex_pts: list[Point2D] = []
        all_parkable_poses: list[tuple[float, float, float]] = []
        # 实景 522 道路地图中 type=2 为无漆面路口虚拟连接边界，实际扣分实线为 type=1 (双黄线 warehouse-center) 与 type=3 (道路外边实线 warehouse-edge)
        raw_roads_list = self.sdata_raw.get("roads", [])
        penalized_line_types = (1, 3) if len(raw_roads_list) >= 100 else (1, 2, 3)
        for rd in raw_roads_list:
            rid = str(rd.get("id") or rd.get("road_id") or "")
            sl_raw = rd.get("stop_line") or []
            lanes = rd.get("lanes") or []
            end_yaw = -math.pi / 2
            for ln in lanes:
                p_list = [
                    (float(p["x"]), float(p["y"])) if isinstance(p, dict) else (float(p[0]), float(p[1]))
                    for p in (ln.get("path_points") or ln.get("centerline") or [])
                ]
                if len(p_list) >= 2:
                    end_yaw = math.atan2(p_list[-1][1] - p_list[-2][1], p_list[-1][0] - p_list[-2][0])
                    s_pts = cumulative_arc_lengths(p_list)
                    seg_len = s_pts[-1]
                    mx, my, mid_yaw = point_at_arc_length(p_list, s_pts, 0.5 * seg_len)
                    mid = (mx, my)
                    if dist(mid[0], mid[1], self.mutex_center[0], self.mutex_center[1]) > self.mutex_radius_m + 12.0:
                        all_non_mutex_pts.append(mid)
                        start_yaw = math.atan2(p_list[1][1] - p_list[0][1], p_list[1][0] - p_list[0][0])
                        if seg_len >= 18.0 and abs(wrap_pi(end_yaw - start_yaw)) <= 0.20:
                            all_parkable_poses.append((mid[0], mid[1], mid_yaw))
                for b_key, t_key in (("left_border", "left_line_type"), ("right_border", "right_line_type")):
                    b_val = ln.get(b_key)
                    l_type = int(ln.get(t_key, 0) or (b_val.get("type", 0) if isinstance(b_val, dict) else 0))
                    if l_type in penalized_line_types:
                        raw_bp = b_val.get("path_points", []) if isinstance(b_val, dict) else (b_val if isinstance(b_val, list) else [])
                        b_pts = [(float(p["x"]), float(p["y"])) if isinstance(p, dict) else (float(p[0]), float(p[1])) for p in raw_bp]
                        if len(b_pts) >= 2:
                            bxs = [p[0] for p in b_pts]
                            bys = [p[1] for p in b_pts]
                            self.solid_borders.append(((min(bxs) - 4.0, max(bxs) + 4.0, min(bys) - 4.0, max(bys) + 4.0), b_pts))
            if len(sl_raw) >= 2:
                p0 = (float(sl_raw[0]["x"]), float(sl_raw[0]["y"])) if isinstance(sl_raw[0], dict) else (float(sl_raw[0][0]), float(sl_raw[0][1]))
                p1 = (float(sl_raw[-1]["x"]), float(sl_raw[-1]["y"])) if isinstance(sl_raw[-1], dict) else (float(sl_raw[-1][0]), float(sl_raw[-1][1]))
                sl_yaw = end_yaw
                if lanes:
                    first_pts = [
                        (float(p["x"]), float(p["y"])) if isinstance(p, dict) else (float(p[0]), float(p[1]))
                        for p in (lanes[0].get("path_points") or lanes[0].get("centerline") or [])
                    ]
                    if len(first_pts) >= 2:
                        from ..perception.geometry import project_onto_path as _pop
                        s_t = cumulative_arc_lengths(first_pts)
                        sl_yaw = _pop(first_pts, s_t, 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])).path_yaw
                self.road_stoplines[rid] = (p0, p1, sl_yaw)

        # 提取任务真值（优先采用 discovered_objects 真实扫描坐标；若仅做了 static-only 扫描则自动在合法非禁区路段锚定盲区目标）
        disc = dict(bundle.get("discovered_objects") or {})
        self.signal_order: list[str] = []
        self.signal_positions: dict[str, Point2D] = {}
        self.signal_keys: dict[str, str] = {}
        self.intersection_id = "el_mutex_roundabout"
        self.checkpoint_o_id = ""
        self.checkpoint_o_pos: Point2D | None = None

        for sh in self.tdef_raw.get("shared_task_objects", []):
            oid = str(sh.get("object_id"))
            ot = str(sh.get("object_type", "")).lower()
            if "signal" in ot:
                self.signal_order.append(oid)
                pos = (disc.get(oid) or {}).get("position") or sh.get("position")
                if isinstance(pos, list) and len(pos) >= 2:
                    self.signal_positions[oid] = (float(pos[0]), float(pos[1]))
            elif "intersection" in ot:
                self.intersection_id = oid
            elif "checkpoint" in ot:
                self.checkpoint_o_id = oid
                pos = sh.get("position") or (disc.get(oid) or {}).get("position")
                if isinstance(pos, list) and len(pos) >= 2:
                    self.checkpoint_o_pos = (float(pos[0]), float(pos[1]))

        clean_parkable = [
            (px, py, pyaw)
            for (px, py, pyaw) in all_parkable_poses
            if all(
                dist(px, py, float(so.get("x", 0.0)), float(so.get("y", 0.0))) > 9.0
                for so in self.sdata_raw.get("static_objects", [])
            )
        ] or list(all_parkable_poses)

        if not self.signal_order:
            self.signal_order = ["sig_live_A", "sig_live_B", "sig_live_C"]
        for idx, sid in enumerate(self.signal_order):
            self.signal_keys[sid] = f"LIVE-KEY-{idx + 1}-{self.rng.randint(100, 999)}"
            if sid not in self.signal_positions:
                if len(raw_roads_list) >= 100 and clean_parkable:
                    px, py, _ = clean_parkable[(idx * max(1, len(clean_parkable) // 4)) % len(clean_parkable)]
                    self.signal_positions[sid] = (px, py)
                elif all_non_mutex_pts:
                    pick = all_non_mutex_pts[(idx * max(1, len(all_non_mutex_pts) // 4)) % len(all_non_mutex_pts)]
                    self.signal_positions[sid] = pick

        # 路障与封闭路段真值
        rb_entries = [v for v in disc.values() if "roadblock" in str(v.get("object_type", "")).lower()]
        if rb_entries and isinstance(rb_entries[0].get("position"), list):
            self.roadblock_id = str(rb_entries[0]["object_id"])
            self.roadblock_pos: Point2D = (float(rb_entries[0]["position"][0]), float(rb_entries[0]["position"][1]))
        else:
            self.roadblock_id = "rb_live_F"
            self.roadblock_pos = (-83.33, -316.0)
        self.closed_road_id = "r_closed_mid"
        for sobj in self.sdata_raw.get("static_objects", []):
            oid_s = str(sobj.get("object_id", ""))
            ext_s = str(sobj.get("extra_info", ""))
            if sobj.get("is_closure_fence") or sobj.get("is_closure_anchor") or "fence" in oid_s or "ob_close" in oid_s or "封闭" in ext_s:
                fx, fy = float(sobj.get("x", -83.33)), float(sobj.get("y", -291.67))
                best_rid, best_d = self.closed_road_id, 999.0
                for rd in self.sdata_raw.get("roads", []):
                    for ln in rd.get("lanes", []):
                        pts = [(float(p["x"]), float(p["y"])) if isinstance(p, dict) else (float(p[0]), float(p[1])) for p in (ln.get("path_points") or ln.get("centerline") or [])]
                        if len(pts) >= 2:
                            d = point_to_polyline_dist(fx, fy, pts)
                            if d < best_d:
                                best_d = d
                                best_rid = str(rd.get("id") or rd.get("road_id"))
                self.closed_road_id = best_rid
                break

        # 泊位与 visible_objects 动态限速区
        allowed_acts = list(self.tdef_raw.get("allowed_actions") or ["report_observation"])
        self.requires_report_observation: bool = "report_observation" in allowed_acts
        self.berth_poses: dict[str, tuple[float, float, float]] = {}
        berth_entries = [v for v in disc.values() if any(k in str(v.get("object_type", "")).lower() for k in ("dest", "berth"))]
        for b_ent in berth_entries[: self.expected_berths]:
            bid = str(b_ent["object_id"])
            pos = b_ent["position"]
            self.berth_poses[bid] = (float(pos[0]), float(pos[1]), float(b_ent.get("yaw", -math.pi / 2)))
        if not self.berth_poses and len(raw_roads_list) >= 100 and clean_parkable:
            for bi in range(self.expected_berths):
                px, py, pyaw = clean_parkable[-(bi * 5 + 1) % len(clean_parkable)]
                self.berth_poses[f"berth_auto_{bi + 1}"] = (px, py, pyaw)
        elif not self.berth_poses and all_non_mutex_pts:
            for bi in range(self.expected_berths):
                pt = all_non_mutex_pts[-(bi + 1)]
                self.berth_poses[f"berth_auto_{bi + 1}"] = (pt[0], pt[1], -math.pi / 2)
        elif not self.berth_poses and all_non_mutex_pts:
            for bi in range(self.expected_berths):
                pt = all_non_mutex_pts[-(bi + 1)]
                self.berth_poses[f"berth_auto_{bi + 1}"] = (pt[0], pt[1], -math.pi / 2)

        self.berth_obs: dict[str, dict[str, float]] = {bid: {} for bid in self.berth_poses}
        self.berth_exact: dict[str, bool] = {bid: False for bid in self.berth_poses}
        self.delivered_berths: dict[str, str] = {}

        self.vis_speed_zones: list[dict[str, Any]] = []
        for v in disc.values():
            oid = str(v.get("object_id", ""))
            if "_limit" in oid.lower() or "limit" in str(v.get("object_type", "")).lower():
                pos = v.get("position")
                if isinstance(pos, list) and len(pos) >= 2:
                    zl = float(v.get("length", 24.0) or 24.0)
                    zw = float(v.get("width", 16.0) or 16.0)
                    poly = obb_corners(float(pos[0]), float(pos[1]), float(v.get("yaw", 0.0)), zl, zw)
                    self.vis_speed_zones.append({
                        "object_id": oid,
                        "display_name": str(v.get("display_name", "厂区限速15")),
                        "x": float(pos[0]),
                        "y": float(pos[1]),
                        "length": zl,
                        "width": zw,
                        "numeric_id": int(v.get("numeric_id", 9000) or 9000),
                        "polygon": poly,
                        "limit_mps": 15.0 / 3.6,
                    })

        self.verified_signals: list[str] = []
        self.roadblock_scanned: bool = False
        self.intersection_owner: str = ""
        self.completed_junction_trucks: set[str] = set()
        self.checkpoint_o_completed: bool = False

        max_pts = (
            len(self.signal_order) * 80
            + 160
            + len(self.truck_ids) * 100
            + len(self.berth_poses) * 200
            + (300 if self.checkpoint_o_pos is not None else 0)
        )
        self.score = ScoreBreakdown(version=str(bundle.get("scenario_id", "twin")), max_task_score=max_pts)

    @classmethod
    def from_bundle_file(cls, path: str | Path, **kwargs: Any) -> "AlignedSceneServer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data, **kwargs)

    def connect(self) -> "AlignedSceneServer":
        return self

    def start_listening(self) -> "AlignedSceneServer":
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

    def get_task(self) -> dict[str, Any]:
        return self.tdef_raw

    def announced_task(self) -> dict[str, Any]:
        return self.tdef_raw

    def get_scene_static_data(self) -> dict[str, Any]:
        return self.sdata_raw

    def _signal_color_for_group(self, group_id: str) -> tuple[str, float]:
        if not self.enable_traffic_lights:
            return ("green", 25.0)
        # 首路口 j_r1c0 在 t in [0, 9s) 初始即为红灯，直接检验信号车右转前线前直行刹停不越线！
        phase_offset = 0.0 if "NORTH" in group_id else 12.0
        cyc = (self.sim_time_s + phase_offset) % 24.0
        if cyc < 8.5:
            return ("red", round(8.5 - cyc, 2))
        if cyc < 21.5:
            return ("green", round(21.5 - cyc, 2))
        return ("yellow", round(24.0 - cyc, 2))

    def _shared_objects_snapshot(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for idx, sid in enumerate(self.signal_order):
            done = sid in self.verified_signals
            out.append({
                "object_id": sid,
                "object_type": "signal",
                "state": "verified" if done else ("ready" if idx == len(self.verified_signals) else "locked"),
                "information_level": "lv3" if done else "lv0",
                "position": list(self.signal_positions[sid]) if done else None,
                "uncertainty_region": [],
                "order_index": idx,
            })
        if self.roadblock_scanned:
            out.append({
                "object_id": self.roadblock_id,
                "object_type": "roadblock",
                "state": "scanned",
                "information_level": "lv3",
                "position": list(self.roadblock_pos),
                "road_ids": [self.closed_road_id],
            })
        if self.checkpoint_o_pos is not None:
            out.append({
                "object_id": self.checkpoint_o_id or "cp_live_O",
                "object_type": "checkpoint",
                "state": "completed" if self.checkpoint_o_completed else "ready",
                "information_level": "lv3",
                "position": list(self.checkpoint_o_pos),
            })
        # 全部信号确认后泊位仍以粗定位/待双车观测等级公开（对齐‘指定泊位待公开’）
        if len(self.verified_signals) >= len(self.signal_order):
            for bid, (bx, by, byaw) in self.berth_poses.items():
                is_ex = self.berth_exact[bid]
                is_del = bid in self.delivered_berths
                out.append({
                    "object_id": bid,
                    "object_type": "destination",
                    "state": "delivered" if is_del else ("unlocked" if is_ex else "coarse"),
                    "information_level": "lv3" if is_ex else "lv1",
                    "valid_observations": len(self.berth_obs[bid]),
                    "required_observations": 2 if self.requires_report_observation else 0,
                    "position": [bx, by] if is_ex else [bx + 1.8, by - 1.2],
                    "yaw": byaw if is_ex else None,
                })
        return out

    def get_task_state(self) -> dict[str, Any]:
        return {
            "elapsed_seconds": round(self.sim_time_s, 3),
            "finished": self.finished,
            "zeroed": self.score.zeroed,
            "zero_reason": self.score.zero_reason,
            "verified_signal_count": len(self.verified_signals),
            "total_signal_count": len(self.signal_order),
            "roadblock_active": len(self.verified_signals) >= len(self.signal_order),
            "roadblock_scanned": self.roadblock_scanned,
            "blocked_road_ids": [self.closed_road_id] if self.roadblock_scanned else [],
            "intersection_owner": self.intersection_owner,
            "completed_junction_vehicles": sorted(self.completed_junction_trucks),
            "delivered_berths": dict(self.delivered_berths),
            "checkpoint_o_completed": self.checkpoint_o_completed,
            "unlocked_destination_count": sum(1 for ex in self.berth_exact.values() if ex),
            "total_destination_count": len(self.berth_poses),
            "shared_task_objects": self._shared_objects_snapshot(),
        }

    def get_vehicle_ids(self) -> list[str]:
        return list(self.vehicles.keys())

    def get_vehicle_states(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for vid, v in self.vehicles.items():
            # 按左手镜像系回传 ori_z (yaw_sign * ori_z_deg = degrees(v.yaw))
            ori_z_deg = math.degrees(v.yaw) * self.yaw_sign
            out.append({
                "vehicle_id": vid,
                "role": v.role,
                "pose": {"pos_x": round(v.x, 4), "pos_y": round(v.y, 4), "ori_z": round(ori_z_deg, 3)},
                "speed_mps": round(v.speed_mps, 4),
                "accel_mps2": round(v.accel_mps2, 4),
                "gear": v.gear,
                "state": "Stopped" if abs(v.speed_mps) < 0.05 else "Moving",
            })
        return out

    get_all_vehicle_states = get_vehicle_states

    def get_observation(self, vehicle_id: str) -> dict[str, Any]:
        v = self.vehicles[vehicle_id]
        vis_objs: list[dict[str, Any]] = []
        obs_list: list[dict[str, Any]] = []

        # 1) 30m 盲区内的信号点
        for idx, sid in enumerate(self.signal_order):
            sx, sy = self.signal_positions[sid]
            d = dist(v.x, v.y, sx, sy)
            if d <= 30.0:
                is_active = (idx == len(self.verified_signals)) and (sid not in self.verified_signals)
                key_vis = is_active and (d <= 3.2)
                formatted_hint = self.hint_template.format(key=self.signal_keys[sid], id=sid) if key_vis else ""
                vis_objs.append({
                    "object_id": sid,
                    "object_type": "signal",
                    "state": "key_visible" if key_vis else ("verified" if sid in self.verified_signals else "visible"),
                    "position": [sx, sy],
                    "distance_m": round(d, 3),
                    "hint": formatted_hint,
                    "numeric_id": 8100 + idx,
                })

        # 2) 30m 盲区内的东口外动态路障
        if len(self.verified_signals) >= len(self.signal_order):
            d_rb = dist(v.x, v.y, self.roadblock_pos[0], self.roadblock_pos[1])
            if d_rb <= 30.0:
                vis_objs.append({
                    "object_id": self.roadblock_id,
                    "object_type": "roadblock",
                    "state": "scanned" if self.roadblock_scanned else "active",
                    "position": list(self.roadblock_pos),
                    "distance_m": round(d_rb, 3),
                    "length": 1.4,
                    "width": 1.1,
                })

        # 3) 30m 盲区内的泊位与实时 observation_token
        for b_idx, (bid, (bx, by, byaw)) in enumerate(self.berth_poses.items()):
            d_b = dist(v.x, v.y, bx, by)
            if d_b <= 30.0:
                tok = f"TOK|{bid}|{vehicle_id}|{int(self.sim_time_s * 10)}"
                vis_objs.append({
                    "object_id": bid,
                    "object_type": "destination",
                    "state": "unlocked" if self.berth_exact[bid] else "coarse",
                    "position": [bx, by] if self.berth_exact[bid] else [bx + 1.2, by - 0.8],
                    "yaw": byaw,
                    "distance_m": round(d_b, 3),
                    "observation_token": tok,
                    "observed_at_seconds": round(self.sim_time_s, 3),
                    "numeric_id": 8200 + b_idx,
                })

        # 4) 30m 视野内的厂区动态限速区对象 fac_l*_limit (并模拟 SDK 将 numeric_id>0 自动塞入 obstacles 静态盒！)
        for sz in self.vis_speed_zones:
            d_z = dist(v.x, v.y, sz["x"], sz["y"])
            if d_z <= 36.0:
                vis_objs.append({
                    "object_id": sz["object_id"],
                    "object_type": "speed_limit_area",
                    "display_name": sz["display_name"],
                    "position": [sz["x"], sz["y"]],
                    "length": sz["length"],
                    "width": sz["width"],
                    "numeric_id": sz["numeric_id"],
                    "uncertainty_region": [[round(p[0], 3), round(p[1], 3)] for p in sz["polygon"]],
                })
                obs_list.append({
                    "id": str(sz["numeric_id"]),
                    "category": "static",
                    "x": sz["x"],
                    "y": sz["y"],
                    "length": sz["length"],
                    "width": sz["width"],
                    "is_static": True,
                })

        # 5) 静态碰撞障碍 30m 感知
        for sobj in self.sdata_raw.get("static_objects", []):
            ox, oy = float(sobj.get("x", 0.0)), float(sobj.get("y", 0.0))
            if dist(v.x, v.y, ox, oy) <= 32.0:
                obs_list.append(dict(sobj))

        # 6) 交通灯相位回传
        t_sigs: list[dict[str, Any]] = []
        for app in self.sdata_raw.get("traffic_signal_approaches", []):
            grp = str(app.get("signal_group") or app.get("approach_id") or "SG")
            col, rem = self._signal_color_for_group(grp)
            t_sigs.append({
                "road_id": app.get("road_id", ""),
                "signal_group": grp,
                "color": col,
                "seconds_until_change": rem,
            })

        return {
            "vehicle_id": vehicle_id,
            "role": v.role,
            "visible_objects": vis_objs,
            "obstacles": obs_list,
            "shared_task_objects": self._shared_objects_snapshot(),
            "verified_signal_count": len(self.verified_signals),
            "total_signal_count": len(self.signal_order),
            "roadblock_active": len(self.verified_signals) >= len(self.signal_order),
            "intersection_owner": self.intersection_owner,
            "traffic_signals": t_sigs,
        }

    def interact(
        self,
        vehicle_id: str,
        object_id: str,
        action: str,
        payload: str | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.finished or self.score.zeroed:
            raise ScenarioCommandError("Mission has ended; vehicle controls are locked by the judge.")
        v = self.vehicles[vehicle_id]
        target_id = object_id
        pl: dict[str, Any] = {}
        if isinstance(payload, str) and payload.strip():
            try:
                pl = json.loads(payload)
            except Exception:
                pl = {"key": payload.strip()}
        elif isinstance(payload, Mapping):
            pl = dict(payload)

        if action == "submit_key":
            idx = len(self.verified_signals)
            if idx >= len(self.signal_order) or target_id != self.signal_order[idx]:
                return {"ok": False, "granted": False, "reason": "wrong_signal_order"}
            sx, sy = self.signal_positions[target_id]
            if dist(v.x, v.y, sx, sy) > 3.5 or pl.get("key") != self.signal_keys[target_id]:
                return {"ok": False, "granted": False, "reason": "invalid_key_or_distance"}
            self.verified_signals.append(target_id)
            if not self.requires_report_observation and len(self.verified_signals) >= len(self.signal_order):
                for bid in self.berth_exact:
                    self.berth_exact[bid] = True
            self.score.task_score += 80
            self.score.completed_items.append(f"signal:{target_id}")
            self._emit_event("signal_verified", f"{target_id} verified", vehicle_id, target_id)
            return {"ok": True, "granted": True, "status": "verified"}

        if action == "scan":
            if len(self.verified_signals) < len(self.signal_order):
                return {"ok": False, "granted": False, "reason": "signals_incomplete"}
            if dist(v.x, v.y, self.roadblock_pos[0], self.roadblock_pos[1]) > 10.0:
                return {"ok": False, "granted": False, "reason": "too_far_to_scan"}
            if not self.roadblock_scanned:
                self.roadblock_scanned = True
                self.score.task_score += 160
                self.score.completed_items.append("roadblock_scanned")
                self._emit_event("roadblock_scanned", f"Road {self.closed_road_id} closed", vehicle_id, self.roadblock_id)
            return {"ok": True, "granted": True, "blocked_road_ids": [self.closed_road_id]}

        if action == "request_entry":
            if v.role != "truck" or len(self.verified_signals) < len(self.signal_order) or not self.roadblock_scanned:
                return {"ok": False, "granted": False, "reason": "preconditions_not_met"}
            if self.intersection_owner and self.intersection_owner != vehicle_id:
                return {"ok": False, "granted": False, "reason": "mutex_busy"}
            self.intersection_owner = vehicle_id
            return {"ok": True, "granted": True, "intersection_owner": vehicle_id}

        if action == "release":
            if self.intersection_owner == vehicle_id:
                d_mc = dist(v.x, v.y, self.mutex_center[0], self.mutex_center[1])
                if d_mc >= self.mutex_radius_m + 1.0:
                    self.intersection_owner = ""
                    if vehicle_id not in self.completed_junction_trucks:
                        self.completed_junction_trucks.add(vehicle_id)
                        self.score.task_score += 100
                        self.score.completed_items.append(f"junction:{vehicle_id}")
                    return {"ok": True, "granted": True, "status": "released"}
            return {"ok": False, "granted": False, "reason": "still_inside_mutex"}

        if action == "report_observation":
            if target_id not in self.berth_poses:
                return {"ok": False, "granted": False, "reason": "unknown_berth"}
            bx, by, _ = self.berth_poses[target_id]
            if dist(v.x, v.y, bx, by) > 30.0:
                return {"ok": False, "granted": False, "reason": "out_of_30m_range"}
            if len(self.verified_signals) >= len(self.signal_order):
                now = self.sim_time_s
                rec = {k: t for k, t in self.berth_obs[target_id].items() if now - t <= 45.0}
                rec[vehicle_id] = now
                self.berth_obs[target_id] = rec
                if len(rec) >= 2:
                    self.berth_exact[target_id] = True
            return {"ok": True, "granted": True, "information_level": "lv3" if self.berth_exact[target_id] else "lv1"}

        if action == "deliver":
            if v.role != "truck" or vehicle_id not in self.completed_junction_trucks:
                return {"ok": False, "granted": False, "reason": "junction_not_completed"}
            if target_id not in self.berth_poses or not self.berth_exact.get(target_id, False):
                return {"ok": False, "granted": False, "reason": "berth_not_exact"}
            if target_id in self.delivered_berths:
                return {"ok": False, "granted": False, "reason": "already_delivered"}
            bx, by, byaw = self.berth_poses[target_id]
            yaw_err = min(abs(wrap_pi(v.yaw - byaw)), abs(wrap_pi(v.yaw + math.pi - byaw)))
            # 对齐 HTML 4.4 官方规则：车辆中心距精确泊位中心 <= 3.0m 且停稳即可完成交付
            if dist(v.x, v.y, bx, by) <= 3.0 and yaw_err <= math.radians(22.0) and abs(v.speed_mps) <= 0.12:
                self.delivered_berths[target_id] = vehicle_id
                self.score.task_score += 200
                self.score.completed_items.append(f"deliver:{target_id}:{vehicle_id}")
                self._check_finish()
                return {"ok": True, "granted": True, "status": "delivered"}
            return {"ok": False, "granted": False, "reason": "pose_or_speed_out_of_tolerance"}

        return {"ok": False, "granted": False, "reason": f"unsupported:{action}"}

    def _apply_one_control(self, vid: str, item: Any) -> None:
        if vid not in self.vehicles:
            return
        v = self.vehicles[vid]
        thr = item.get("throttle", 0.0) if isinstance(item, Mapping) else getattr(item, "throttle", 0.0)
        brk = item.get("brake", 0.0) if isinstance(item, Mapping) else getattr(item, "brake", 0.0)
        st = item.get("steering", 0.0) if isinstance(item, Mapping) else getattr(item, "steering", 0.0)
        g_raw = item.get("gear", 1) if isinstance(item, Mapping) else getattr(item, "gear", 1)
        g_str = str(getattr(g_raw, "name", getattr(g_raw, "value", g_raw))).upper()
        v.throttle = clamp(float(thr), 0.0, 1.0)
        v.brake = clamp(float(brk), 0.0, 1.0)
        v.steering = clamp(float(st), -1.0, 1.0)
        v.gear = 2 if g_str in ("2", "R", "REVERSE") else (3 if g_str in ("3", "P", "PARK", "PARKING") else 1)
        self._control_round_seen.add(vid)

    def set_vehicle_control(self, vehicle_id: str, control: Any) -> dict[str, Any]:
        if self.finished or self.score.zeroed:
            raise ScenarioCommandError("Mission has ended; vehicle controls are locked by the judge.")
        self._apply_one_control(str(vehicle_id), control)
        if self.auto_step_on_control and len(self._control_round_seen) >= len(self.vehicles):
            self._control_round_seen.clear()
            self.step(self.step_dt)
        return {"ok": True}

    def set_vehicle_controls(self, controls: Mapping[str, Any] | list[dict[str, Any]]) -> dict[str, Any]:
        if self.finished or self.score.zeroed:
            raise ScenarioCommandError("Mission has ended; vehicle controls are locked by the judge.")
        if isinstance(controls, Mapping):
            for vid, ctrl in controls.items():
                self._apply_one_control(str(vid), ctrl)
        else:
            for item in controls:
                self._apply_one_control(str(item["vehicle_id"]), item)
        if self.auto_step_on_control and len(self._control_round_seen) >= len(self.vehicles):
            self._control_round_seen.clear()
            self.step(self.step_dt)
        return {"ok": True}

    def stop_vehicles(self, vehicle_ids: list[str] | None = None) -> dict[str, Any]:
        for vid in (vehicle_ids or list(self.vehicles.keys())):
            if vid in self.vehicles:
                self.vehicles[vid].throttle = 0.0
                self.vehicles[vid].brake = 1.0
        return {"ok": True}

    def get_events(self, after_sequence: int = 0) -> list[dict[str, Any]]:
        return [e for e in self.events if int(e["sequence"]) > after_sequence]

    def _check_finish(self) -> None:
        cp_ok = (self.checkpoint_o_pos is None) or self.checkpoint_o_completed
        if (
            len(self.verified_signals) >= len(self.signal_order)
            and self.roadblock_scanned
            and len(self.completed_junction_trucks) >= len(self.truck_ids)
            and len(self.delivered_berths) >= len(self.berth_poses)
            and cp_ok
            and not self.score.zeroed
        ):
            self.finished = True
            # 官方大尺寸 lv0 全盲场景单局总时限 600s，提前完赛按剩余秒数授予时间奖励分
            self.score.time_bonus = round(max(0.0, 1.0 * (600.0 - self.sim_time_s)), 2)

    def step(self, dt: float) -> None:
        if self.finished or self.score.zeroed:
            return
        self.sim_time_s += dt
        self.score.elapsed_seconds = self.sim_time_s

        # 1) 实景遥测标定自行车动力学推进 (实测卡车满刹 ~5.06 m/s^2、信号车满刹 ~7.45 m/s^2，左手镜像转向极性还原)
        for vid, v in self.vehicles.items():
            prev_x, prev_y = v.x, v.y
            full_brk_gain = 5.06 if v.role == "truck" else 7.45
            if v.gear == 3:
                acc = -min(full_brk_gain, abs(v.speed_mps) / max(0.02, dt)) * (1.0 if v.speed_mps >= 0 else -1.0)
                v.speed_mps = 0.0 if abs(v.speed_mps) < 0.12 else (v.speed_mps + acc * dt)
            else:
                dir_s = -1.0 if v.gear == 2 else 1.0
                drive_a = (2.8 if v.role == "truck" else 3.6) * v.throttle * dir_s
                brake_a = full_brk_gain * v.brake
                drag_a = 0.025 * v.speed_mps
                raw_v = v.speed_mps + (drive_a - drag_a) * dt
                if brake_a > 0.01:
                    dv_b = brake_a * dt
                    new_v = 0.0 if abs(raw_v) <= dv_b else (raw_v - math.copysign(dv_b, raw_v))
                else:
                    new_v = raw_v
                new_v = clamp(new_v, -3.5, v.max_speed)
                acc = (new_v - v.speed_mps) / max(0.02, dt)
                v.speed_mps = new_v
            v.accel_mps2 = acc

            delta = v.steering * self.steer_sign * v.max_steer_rad
            beta = math.atan(0.5 * math.tan(delta))
            v.x += v.speed_mps * math.cos(v.yaw + beta) * dt
            v.y += v.speed_mps * math.sin(v.yaw + beta) * dt
            v.yaw = wrap_pi(v.yaw + (v.speed_mps / max(1.5, v.wheelbase)) * math.tan(delta) * math.cos(beta) * dt)

            v.solid_cd_s = max(0.0, v.solid_cd_s - dt)
            v.collide_cd_s = max(0.0, v.collide_cd_s - dt)
            v.redlight_cd_s = max(0.0, v.redlight_cd_s - dt)
            v.harsh_acc_cd_s = max(0.0, v.harsh_acc_cd_s - dt)

            # 1b) 持续急加速或急减速裁判 (|a| > 5.0 m/s^2 持续 >= 0.35s 扣 20 分，1:1 对齐实测 excessive_acceleration 事件！)
            if v.harsh_acc_cd_s <= 0.0 and abs(v.accel_mps2) > 5.0:
                v.harsh_acc_s += dt
                if v.harsh_acc_s >= 0.35:
                    self.score.safety_deduction += 20
                    self.score.deduction_events.append(f"excessive_acceleration:{vid}:{v.accel_mps2:.2f}@{self.sim_time_s:.1f}s")
                    self._emit_event("excessive_acceleration", "持续急加速或急减速", vehicle_id=vid)
                    v.harsh_acc_s = 0.0
                    v.harsh_acc_cd_s = 4.0
            else:
                v.harsh_acc_s = 0.0

            # 2) 必经点 O 3m 停留 >= 0.5s 判定
            if self.checkpoint_o_pos is not None and not self.checkpoint_o_completed:
                if dist(v.x, v.y, self.checkpoint_o_pos[0], self.checkpoint_o_pos[1]) <= 3.0:
                    v.cp_o_dwell_s += dt
                    if v.cp_o_dwell_s >= 0.5:
                        self.checkpoint_o_completed = True
                        self.score.task_score += 300
                        self.score.completed_items.append(f"checkpoint_o:{vid}")
                else:
                    v.cp_o_dwell_s = 0.0

            # 3) 归零红线 1 & 2：中央 22.3m 环岛互斥违规 & 封闭区误闯
            d_mc = dist(v.x, v.y, self.mutex_center[0], self.mutex_center[1])
            if d_mc <= self.mutex_radius_m - 0.5:
                if v.role != "truck":
                    self.score.zeroed = True
                    self.score.zero_reason = f"signal_car_entered_mutex:{vid}"
                    return
                if self.intersection_owner != vid:
                    self.score.zeroed = True
                    self.score.zero_reason = f"truck_unowned_mutex_entry:{vid}"
                    return

            for sobj in self.sdata_raw.get("static_objects", []):
                if sobj.get("is_closure_fence") and v.role == "truck":
                    if dist(v.x, v.y, float(sobj["x"]), float(sobj["y"])) <= 7.5:
                        self.score.zeroed = True
                        self.score.zero_reason = f"truck_entered_closed_zone:{vid}"
                        return

            # 4) 红黄灯越过停止线裁判 (-50)
            if v.redlight_cd_s <= 0.0 and v.speed_mps > 0.25:
                prev_fx = prev_x + math.cos(v.yaw) * 0.5 * v.length
                prev_fy = prev_y + math.sin(v.yaw) * 0.5 * v.length
                cur_fx = v.x + math.cos(v.yaw) * 0.5 * v.length
                cur_fy = v.y + math.sin(v.yaw) * 0.5 * v.length
                for app in self.sdata_raw.get("traffic_signal_approaches", []):
                    rid = str(app.get("road_id", ""))
                    if rid not in self.road_stoplines:
                        continue
                    grp = str(app.get("signal_group") or app.get("approach_id") or "SG")
                    col, _ = self._signal_color_for_group(grp)
                    if col not in ("red", "yellow"):
                        continue
                    p0, p1, eyaw = self.road_stoplines[rid]
                    if (
                        abs(wrap_pi(v.yaw - eyaw)) <= math.radians(38.0)
                        and point_to_segment_dist(cur_fx, cur_fy, p0[0], p0[1], p1[0], p1[1]) <= 1.35
                    ):
                        d_prev = signed_dist_to_stop_line(prev_fx, prev_fy, (p0, p1), eyaw)
                        d_cur = signed_dist_to_stop_line(cur_fx, cur_fy, (p0, p1), eyaw)
                        if d_prev >= -0.05 and d_cur < -0.05:
                            self.score.safety_deduction += 50
                            self.score.deduction_events.append(f"red_light:{vid}:{rid}@{self.sim_time_s:.1f}s")
                            v.redlight_cd_s = 5.0

            # 5) visible_objects 动态限速区 15 km/h 超速裁判 (-50)
            v_kmh = abs(v.speed_mps) * 3.6
            for sz in self.vis_speed_zones:
                zid = sz["object_id"]
                if zid not in v.penalized_zones and point_in_polygon(v.x, v.y, sz["polygon"]):
                    if v_kmh > 15.4:
                        v.zone_over_s[zid] = v.zone_over_s.get(zid, 0.0) + dt
                        if v.zone_over_s[zid] >= 0.25:
                            v.penalized_zones.add(zid)
                            self.score.safety_deduction += 50
                            self.score.deduction_events.append(f"speed_zone:{vid}:{zid}:{v_kmh:.1f}kmh")
                    else:
                        v.zone_over_s[zid] = 0.0

            # 6) 静态障碍碰撞裁判 (-100) 与 0.1s 实线/双黄线压线裁判 (-20)
            v_obb = obb_corners(v.x, v.y, v.yaw, v.length, v.width)
            if v.collide_cd_s <= 0.0:
                for sobj in self.sdata_raw.get("static_objects", []):
                    ox, oy = float(sobj.get("x", 0.0)), float(sobj.get("y", 0.0))
                    if dist(v.x, v.y, ox, oy) > 9.0:
                        continue
                    o_obb = obb_corners(ox, oy, float(sobj.get("yaw", 0.0)), float(sobj.get("length", 1.0)), float(sobj.get("width", 1.0)))
                    if obb_overlap(v_obb, o_obb):
                        self.score.safety_deduction += 100
                        self.score.deduction_events.append(f"collision_static:{vid}:{sobj.get('object_id')}")
                        v.collide_cd_s = 4.0
                        break

            if v.solid_cd_s <= 0.0 and abs(v.speed_mps) > 0.2:
                touched = False
                for (bx0, bx1, by0, by1), b_poly in self.solid_borders:
                    if v.x < bx0 or v.x > bx1 or v.y < by0 or v.y > by1:
                        continue
                    if any(point_to_polyline_dist(cx, cy, b_poly) <= 0.05 for cx, cy in v_obb):
                        touched = True
                        break
                if touched:
                    v.solid_touch_s += dt
                    if v.solid_touch_s >= 0.10:
                        self.score.safety_deduction += 20
                        self.score.deduction_events.append(f"solid_line:{vid}@{self.sim_time_s:.1f}s")
                        v.solid_touch_s = 0.0
                        v.solid_cd_s = 3.5
                else:
                    v.solid_touch_s = 0.0

        # 7) 自车互撞裁判 (-100)
        v_list = list(self.vehicles.values())
        for i in range(len(v_list)):
            for j in range(i + 1, len(v_list)):
                a, b = v_list[i], v_list[j]
                if dist(a.x, a.y, b.x, b.y) <= 7.0 and a.collide_cd_s <= 0.0 and b.collide_cd_s <= 0.0:
                    if obb_overlap(obb_corners(a.x, a.y, a.yaw, a.length, a.width), obb_corners(b.x, b.y, b.yaw, b.length, b.width)):
                        self.score.safety_deduction += 100
                        self.score.deduction_events.append(f"collision_ego:{a.vehicle_id}:{b.vehicle_id}")
                        a.collide_cd_s = b.collide_cd_s = 4.0

        self._check_finish()
