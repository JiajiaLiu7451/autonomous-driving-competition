"""正式赛抗变体泛化压测套件（覆盖 2.1 / 2.2 / 2.3 全维度陌生题型变体）：
1. 2.1 文本导航变体：无时间限制句式、公里/小时与千米/小时与迈单位、东西南北入口/号门、倒装语序；
2. 2.3 规则与视觉变体：无“色”简写（红车/白车/绿三轮）、反义排除/仅允许、工程特种车、silver/gray 同义色、MobileCLIP2 抗地板反光车身颜色融合；
3. 动态 NPC 拓扑变体：单通道往返穿梭（拒绝虚构四边环）、穿心直行交通（拒绝虚构四边环）、旋转 35° 非正方形 60×30m 矩形逆时针环流（轴向估算 + 安全环偏移 + 跨弯角间隙预判）；
4. 实测防呆与抗高压变体：2.2/2.3 在合法 `gap_wait` 等车 8.0s 期间绝不触发 `_closeup_stuck_s` 误弃目标、两级静态证据优先排序绝不让低帧残影抢占补拍预算、内环重合变体自动在线移环 (`RING-RELOC`)。
"""

from __future__ import annotations

import math
import threading
import unittest
from types import SimpleNamespace

import numpy as np

from vla_scenarios.config import VLAConfig
from vla_scenarios.core.camera_proj import CameraCalibration
from vla_scenarios.core.control_bridge import PlanCmd, StaticBox2D
from vla_scenarios.core.planner_2d import CampusPlanner2D
from vla_scenarios.core.text_parser import parse_compliance_rules, parse_navigation_text
from vla_scenarios.core.traffic_map import DynamicTrafficMap
from vla_scenarios.core.vision_det import VisualDetection
from vla_scenarios.core.world_tracker import TrackedVehicle, WorldVehicleTracker, predict_dynamic_npc_risk
from vla_scenarios.tasks.task_function_zone import TaskFunctionZone
from vla_scenarios.tasks.task_illegal_parking import TaskIllegalParking


class _MockDet:
    def __init__(self, dets: list[VisualDetection]) -> None:
        self._dets = dets

    def detect_vehicles(self, bgr: np.ndarray, *, cam_role: str = "front", attach_plaques: bool = True) -> list[VisualDetection]:
        return list(self._dets) if cam_role == "front" else []


class _MockOCR:
    def read_vehicle_sticker(self, *args, **kwargs) -> tuple[str | None, float, str]:
        return (None, 0.0, "")


class _MockColorVLM:
    available = True

    def __init__(self, body_color: str = "brown", body_conf: float = 0.86, vtype: str = "car", vt_conf: float = 0.90) -> None:
        self._body_color = body_color
        self._body_conf = body_conf
        self._vtype = vtype
        self._vt_conf = vt_conf

    def encode_image_bgr(self, crop: np.ndarray) -> np.ndarray:
        return np.ones((8,), dtype=np.float32)

    def classify_vehicle_type(self, crop: np.ndarray, *, img_emb=None) -> tuple[str, float]:
        return (self._vtype, self._vt_conf)

    def classify_body_color(self, crop: np.ndarray, *, img_emb=None) -> tuple[str, float]:
        return (self._body_color, self._body_conf)

    def match_open_prompts(self, crop: np.ndarray, prompts, *, img_emb=None) -> float:
        return 0.1


def _to_world(reg: StaticBox2D, lx: float, ly: float) -> tuple[float, float]:
    c, s = math.cos(reg.yaw_rad), math.sin(reg.yaw_rad)
    return (reg.x + lx * c - ly * s, reg.y + lx * s + ly * c)


def _vec_to_world(reg: StaticBox2D, lvx: float, lvy: float) -> tuple[float, float]:
    c, s = math.cos(reg.yaw_rad), math.sin(reg.yaw_rad)
    return (lvx * c - lvy * s, lvx * s + lvy * c)


class TestVariantRobustness(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. 2.1 文本导航陌生句式 / 单位 / 入口变体
    # ------------------------------------------------------------------
    def test_21_unseen_text_variants(self) -> None:
        # 变体 A：无时间限制 + “西入口” + “公里/小时”
        p_a = parse_navigation_text("前往明德楼西入口停车，全程不得超过25公里/小时", ["明德楼", "博雅馆"])
        self.assertIsNotNone(p_a)
        assert p_a is not None
        self.assertEqual(p_a.time_phrase, "")
        self.assertAlmostEqual(p_a.speed_limit_kmh, 25.0, places=2)
        self.assertEqual(p_a.matched_building_name, "明德楼")
        self.assertEqual(p_a.unit_name, "西入口")
        self.assertIn("明德楼西入口", p_a.location_phrase)

        # 变体 B：倒装语序 + “千米/小时” + “2号门”
        p_b = parse_navigation_text("全程限速不超过40千米/小时，请在80秒内驶往博雅馆2号门规范停车", ["明德楼", "博雅馆"])
        self.assertIsNotNone(p_b)
        assert p_b is not None
        self.assertAlmostEqual(p_b.time_limit_s, 80.0, places=2)
        self.assertAlmostEqual(p_b.speed_limit_kmh, 40.0, places=2)
        self.assertEqual(p_b.matched_building_name, "博雅馆")
        self.assertEqual(p_b.unit_name, "2号门")

        # 变体 C：“迈”单位 + 主入口
        p_c = parse_navigation_text("请开往综合服务中心主入口停稳，时速低于20迈", ["综合服务中心"])
        self.assertIsNotNone(p_c)
        assert p_c is not None
        self.assertAlmostEqual(p_c.speed_limit_kmh, 20.0, places=2)
        self.assertEqual(p_c.matched_building_name, "综合服务中心")
        self.assertEqual(p_c.unit_name, "主入口")

    # ------------------------------------------------------------------
    # 2. 2.3 规则文本简写、特种车型、银灰近义色、MobileCLIP2 车身颜色融合
    # ------------------------------------------------------------------
    def test_23_unseen_rules_and_clip_color_fusion(self) -> None:
        raw = "R01禁止红车\nR02仅允许白车进入\nR03除绿标外不得停放\nR04禁止叉车和洒水车\nR05不允许灰色厢货"
        rules = parse_compliance_rules(raw)
        by_code = {r.rule_code: r for r in rules}
        self.assertEqual(set(by_code.keys()), {"R01", "R02", "R03", "R04", "R05"})

        # R01：红车（无“色”字）
        self.assertEqual(by_code["R01"].mode, "FORBID")
        self.assertIn("red", by_code["R01"].colors)
        self.assertTrue(by_code["R01"].violates(color="red", vehicle_type="car"))
        self.assertFalse(by_code["R01"].violates(color="blue", vehicle_type="car"))

        # R02：仅允许白车
        self.assertEqual(by_code["R02"].mode, "ALLOW_ONLY")
        self.assertIn("white", by_code["R02"].colors)
        self.assertFalse(by_code["R02"].violates(color="white", vehicle_type="car"))
        self.assertTrue(by_code["R02"].violates(color="black", vehicle_type="car"))

        # R03：除绿标外不得停放 -> ALLOW_ONLY(green, sticker)
        self.assertEqual(by_code["R03"].mode, "ALLOW_ONLY")
        self.assertEqual(by_code["R03"].color_source, "sticker")
        self.assertIn("green", by_code["R03"].colors)
        self.assertFalse(by_code["R03"].violates(color="green", vehicle_type="car"))
        self.assertTrue(by_code["R03"].violates(color="yellow", vehicle_type="car"))

        # R04：工程特种车（叉车 / 洒水车 -> special）
        self.assertEqual(by_code["R04"].mode, "FORBID")
        self.assertIn("special", by_code["R04"].vehicle_types)
        self.assertTrue(by_code["R04"].violates(color="yellow", vehicle_type="special"))

        # R05：silver <-> gray 同义色 + 厢货 -> truck
        self.assertTrue(by_code["R05"].violates(color="silver", vehicle_type="truck"))
        self.assertTrue(by_code["R05"].violates(color="gray", vehicle_type="truck"))
        self.assertFalse(by_code["R05"].violates(color="white", vehicle_type="truck"))

        # MobileCLIP2 车身颜色融合压制地面反光误染（如纯蓝底色图被 HSV 误判 blue，但 VLM 高置信输出 brown）
        fz = StaticBox2D("fz", "fz", "FUNCTION_ZONE", 0.0, 0.0, 0.0, 0.0, 50.0, 50.0)
        det = _MockDet([VisualDetection(cls_name="car", conf=0.92, bbox=(260, 250, 380, 345))])
        vlm = _MockColorVLM(body_color="brown", body_conf=0.88, vtype="car", vt_conf=0.91)
        trk = WorldVehicleTracker(det, _MockOCR(), [fz], vlm=vlm)
        cam = CameraCalibration(
            cam_id="0", role="front", pos_x=1.67, pos_y=0.0, pos_z=1.91,
            ori_z_deg=0.0, width=640, height=480, fx=184.75, fy=138.56, cx=320.0, cy=240.0,
        )
        # 故意构造带蓝色地板反光的低饱和画面，使 HSV 偏弱或误染，再跑 2 次 VLM 异步融合
        img = np.full((480, 640, 3), (185, 110, 80), dtype=np.uint8)
        frames = [SimpleNamespace(id="0", frame=img)]
        lock = threading.Lock()
        for fi in (1, 10):
            pkg = trk.update_tracks_fast(
                0.0, 0.0, 0.0, frames, {"0": cam}, frame_id=fi, run_ocr=False, classify_attributes=True, timestamp=fi * 0.2
            )
            trk.run_recognition_jobs(pkg, lock=lock)
        self.assertEqual(len(trk.tracks), 1)
        b_col, b_conf = trk.tracks[0].best_body_color()
        self.assertEqual(b_col, "brown")
        self.assertGreater(b_conf, 0.50)

    # ------------------------------------------------------------------
    # 3. 动态 NPC 拓扑变体：单通道往返、穿心直行、旋转 35° 非正方形矩形逆时针环
    # ------------------------------------------------------------------
    def test_non_ring_shuttle_and_radial_never_hallucinate_ring(self) -> None:
        fz = StaticBox2D("fz", "fz", "FUNCTION_ZONE", 0.0, 0.0, 0.0, 0.0, 50.0, 50.0)

        # (a) 单通道往返穿梭（x=+10.8 南下 6 段 + 北上 6 段）-> 绝不虚构 x=-10.8 假风险！
        t_shuttle = DynamicTrafficMap()
        for k in range(6):
            t_shuttle._add_segment(10.8, 10.0 - k * 3.0, 10.8, 7.0 - k * 3.0, 0.0, -4.5, 4.5)
            t_shuttle._add_segment(10.8, -8.0 + k * 3.0, 10.8, -5.0 + k * 3.0, 0.0, +4.5, 4.5)
        self.assertFalse(t_shuttle.has_ring_topology(fz))
        self.assertGreater(t_shuttle.combined_risk_at(10.8, 0.0, fz), 0.75)
        self.assertEqual(t_shuttle.combined_risk_at(-10.8, 0.0, fz), 0.0)

        # (b) 穿心直行交通（y=0 从 x=-18 到 x=+18 单向直穿）-> 非环流，(0, 12) 零假风险！
        t_radial = DynamicTrafficMap()
        for k in range(12):
            x0 = -18.0 + k * 3.0
            t_radial._add_segment(x0, 0.2, x0 + 3.0, 0.2, 5.0, 0.0, 5.0)
        self.assertFalse(t_radial.has_ring_topology(fz))
        self.assertGreater(t_radial.combined_risk_at(0.0, 0.2, fz), 0.75)
        self.assertEqual(t_radial.combined_risk_at(0.0, 12.0, fz), 0.0)

    def test_rotated_rectangular_ccw_ring_axes_and_corner_gap(self) -> None:
        # 旋转 35° 的 60×30m 非正方形功能区（中心 (20, -10)），NPC 沿局部 ±(18m, 9m) 逆时针 (CCW=+1) 巡航！
        reg = StaticBox2D(
            id="rect_rot", name="rect_rot", kind="FUNCTION_ZONE",
            x=20.0, y=-10.0, z=0.0, yaw_rad=math.radians(35.0), length=60.0, width=30.0,
        )
        tmap = DynamicTrafficMap()
        rl_true, rw_true = 18.0, 9.0
        # 逆时针 4 条边：南边东行 (+vx) -> 东边北行 (+vy) -> 北边西行 (-vx) -> 西边南行 (-vy)
        sides = [
            ((-rl_true, -rw_true), (+rl_true, -rw_true), (5.0, 0.0)),
            ((+rl_true, -rw_true), (+rl_true, +rw_true), (0.0, 5.0)),
            ((+rl_true, +rw_true), (-rl_true, +rw_true), (-5.0, 0.0)),
            ((-rl_true, +rw_true), (-rl_true, -rw_true), (0.0, -5.0)),
        ]
        for (ax, ay), (bx, by), (lvx, lvy) in sides:
            wvx, wvy = _vec_to_world(reg, lvx, lvy)
            for k in range(6):
                f0, f1 = k / 6.0, (k + 1) / 6.0
                p0 = _to_world(reg, ax + (bx - ax) * f0, ay + (by - ay) * f0)
                p1 = _to_world(reg, ax + (bx - ax) * f1, ay + (by - ay) * f1)
                tmap._add_segment(p0[0], p0[1], p1[0], p1[1], wvx, wvy, 5.0)

        self.assertTrue(tmap.has_ring_topology(reg))
        self.assertEqual(tmap.estimate_npc_flow_sense(reg), +1)
        axes = tmap.estimate_npc_ring_axes(reg)
        self.assertIsNotNone(axes)
        assert axes is not None
        self.assertAlmostEqual(axes[0], rl_true, delta=0.8)
        self.assertAlmostEqual(axes[1], rw_true, delta=0.8)

        # 局部环线上高风险，局部安全中心 (0, 0) 零风险
        p_on_east = _to_world(reg, rl_true, 0.0)
        p_center = _to_world(reg, 0.0, 0.0)
        self.assertGreaterEqual(tmap.combined_risk_at(p_on_east[0], p_on_east[1], reg), 0.85)
        self.assertEqual(tmap.combined_risk_at(p_center[0], p_center[1], reg), 0.0)

        # pick_safe_patrol_ring 应避开 ±(18, 9)m 矩形 NPC 环，选择明显错开的轴向！
        hl_s, hw_s, _ = tmap.pick_safe_patrol_ring(reg)
        self.assertGreaterEqual(abs(hw_s - rw_true), 2.5)

        # 跨弯角逆时针 (CCW) 到达预测：NPC 在局部南边 (13, -9) 东行 5m/s，距东南角 (18,-9) 5m，再北上 4m 到 (18,-5) 共 9m -> 1.8s 到达！
        npc_p = _to_world(reg, 13.0, -rw_true)
        npc_v = _vec_to_world(reg, 5.0, 0.0)
        cross_p = _to_world(reg, rl_true, -5.0)
        safe_ccw, ttc_ccw = tmap.evaluate_crossing_gap(
            cross_p, [(npc_p[0], npc_p[1], npc_v[0], npc_v[1], 10.0, 200)], 10.0,
            current_frame=200, lookahead_s=4.2, safe_radius_m=5.0, reg=reg,
        )
        self.assertFalse(safe_ccw)
        self.assertLess(ttc_ccw, 2.5)

    # ------------------------------------------------------------------
    # 4. 2.3 & 2.2 gap_wait 计时暂停、两级静态优先排序、内环重合动态移环
    # ------------------------------------------------------------------
    def test_gap_wait_never_aborts_closeup_in_23_and_22(self) -> None:
        fz = StaticBox2D("fz", "fz", "FUNCTION_ZONE", 0.0, 0.0, 0.0, 0.0, 50.0, 50.0)
        rp = StaticBox2D("rp", "rp", "RESTRICTED_PARKING", 0.0, 0.0, 0.0, 0.0, 50.0, 50.0)
        tmap = DynamicTrafficMap()
        for k in range(10):
            tmap._add_segment(10.8, 6.0 - k * 1.2, 10.8, 4.8 - k * 1.2, 0.0, -5.0, 5.0)

        # 构造一个最小 stub bridge，始终返回正前朝东的 TRACK 指令
        dummy_bridge = SimpleNamespace(
            regions=[fz, rp],
            buildings=[],
            track_polyline_cmd=lambda obs, *a, **kw: (
                PlanCmd(mode="TRACK", target_speed=1.7, lookahead=(11.0, 0.0), gear=1, reason="stub"),
                0,
                8.0,
            ),
        )

        # --- 2.3 CLOSEUP 合法等车 8.0s (>6.5s 卡滞阈值) 绝不误弃 ---
        t23 = TaskFunctionZone.__new__(TaskFunctionZone)
        t23.cfg = VLAConfig()
        t23.bridge = dummy_bridge
        t23.traffic_map = tmap
        t23._ring_reg = fz
        t23.state = "CLOSEUP"
        t23._active_closeup_id = 7
        t23._closeup_queue = []
        t23._closeup_visited = {7}
        t23._closeup_elapsed_s = 1.0
        t23._closeup_stuck_s = 0.0
        t23._closeup_anchor_xy = (7.4, 0.0)
        t23._closeup_min_dist = 10.0
        t23._detour_path = [(7.4, 0.0), (14.5, 0.0)]
        t23._detour_s = [0.0, 6.9]
        t23._detour_hint = 0
        t23._snap_track_xy = {7: (17.5, 0.5)}
        t23._snap_done_ids = set()
        t23._snap_confirmed_xys = []
        t23._snap_compliant_xys = []
        t23._snap_track_plaque = {7: 2}
        t23._snap_track_likely_viol = {7: True}
        t23._snap_moving_npcs = [(10.8, 5.5, 0.0, -5.0, 100.0, 1500)]
        t23._snap_static_centers = []
        t23._front_clr_m = float("inf")
        t23._front_clr_tag = ""
        t23._front_blocker_xy = None
        t23._rear_clr_m = float("inf")
        t23._post_recover_grace_s = 0.0
        t23._prev_yaw = None
        t23._prev_yaw_t = 0.0
        t23._yaw_rate = 0.0
        t23._yield_persist_s = 0.0
        t23._blocked_hold_s = 0.0
        t23._gap_wait_s = 0.1
        t23._npc_yield_active = True
        t23._move_stuck_s = 0.0
        t23._safety_worker = SimpleNamespace(busy=True)
        t23._vision_worker = SimpleNamespace(busy=True)
        t23._visit_pts = []
        t23._snap_unread_centers = []
        t23._interior_done = True
        t23._using_safe_inner_ring = True

        for i in range(80):  # 持续 8.0s (> 6.5s stuck 上限!)，前半段检验 gap_wait (x=7.4)，后半段检验 vo_yield (x=7.6)！
            t23._gap_wait_s = min(6.0, max(0.1, t23._gap_wait_s))
            t23._snap_moving_npcs = [(10.8, 5.5, 0.0, -5.0, 100.0 + i * 0.1, 1500 + i)]
            ex_i = 7.4 if i < 40 else 7.6
            obs = SimpleNamespace(
                ego=SimpleNamespace(x=ex_i, y=0.0, yaw=0.0, speed=0.0, gear=1),
                used_time=100.0 + i * 0.1,
                time_limit=200.0,
                sub_scene_name="sub",
            )
            cmd, _ = t23.step(obs, None, [], {}, 0.1, 1500 + i, None)
            self.assertTrue(("gap_wait" in cmd.reason) or ("vo_yield" in cmd.reason), cmd.reason)
            self.assertEqual(t23._active_closeup_id, 7)
            self.assertEqual(t23._closeup_stuck_s, 0.0)
        self.assertAlmostEqual(t23._closeup_elapsed_s, 1.0, places=3)

        # --- 2.2 CLOSEUP 同样在合法等车 8.0s 期间绝不误弃 ---
        t22 = TaskIllegalParking.__new__(TaskIllegalParking)
        t22.cfg = VLAConfig()
        t22.bridge = dummy_bridge
        t22.traffic_map = tmap
        t22._primary_restricted = rp
        t22.state = "CLOSEUP"
        t22._active_closeup_id = 3
        t22._closeup_queue = []
        t22._closeup_visited = {3}
        t22._closeup_elapsed_s = 1.0
        t22._closeup_stuck_s = 0.0
        t22._closeup_anchor_xy = (7.4, 0.0)
        t22._closeup_min_dist = 10.0
        t22._detour_path = [(7.4, 0.0), (14.5, 0.0)]
        t22._detour_s = [0.0, 6.9]
        t22._detour_hint = 0
        t22._snap_track_xy = {3: (17.5, 0.5)}
        t22._snap_done_ids = set()
        t22._snap_confirmed_xys = []
        t22._snap_moving_npcs = [(10.8, 5.5, 0.0, -5.0, 100.0, 1500)]
        t22._snap_static_centers = []
        t22._front_clr_m = float("inf")
        t22._front_clr_tag = ""
        t22._front_blocker_xy = None
        t22._rear_clr_m = float("inf")
        t22._post_recover_grace_s = 0.0
        t22._prev_yaw = None
        t22._prev_yaw_t = 0.0
        t22._yaw_rate = 0.0
        t22._yield_persist_s = 0.0
        t22._blocked_hold_s = 0.0
        t22._gap_wait_s = 0.1
        t22._npc_yield_active = True
        t22._move_stuck_s = 0.0
        t22._safety_worker = SimpleNamespace(busy=True)
        t22._vision_worker = SimpleNamespace(busy=True)
        t22._snap_unread_centers = []
        t22._interior_done = True
        t22._using_safe_inner_ring = True

        for i in range(80):
            t22._gap_wait_s = min(6.0, max(0.1, t22._gap_wait_s))
            t22._snap_moving_npcs = [(10.8, 5.5, 0.0, -5.0, 100.0 + i * 0.1, 1500 + i)]
            ex_i = 7.4 if i < 40 else 7.6
            obs = SimpleNamespace(
                ego=SimpleNamespace(x=ex_i, y=0.0, yaw=0.0, speed=0.0, gear=1),
                used_time=100.0 + i * 0.1,
                time_limit=200.0,
                sub_scene_name="sub",
            )
            cmd, _ = t22.step(obs, None, [], {}, 0.1, 1500 + i, None)
            self.assertTrue(("gap_wait" in cmd.reason) or ("vo_yield" in cmd.reason), cmd.reason)
            self.assertEqual(t22._active_closeup_id, 3)
            self.assertEqual(t22._closeup_stuck_s, 0.0)
        self.assertAlmostEqual(t22._closeup_elapsed_s, 1.0, places=3)

    def test_two_tier_closeup_selection_prioritizes_real_static_over_ghost(self) -> None:
        """复现 Run 242582：低帧无牌残影 #11 (sf=6, plq=0) 虽顺流角更近，但必须排在高置信静车 #12/#2 之后！"""
        fz = StaticBox2D("fz", "fz", "FUNCTION_ZONE", 0.0, 0.0, 0.0, 0.0, 50.0, 50.0)
        tmap = DynamicTrafficMap()
        for k in range(10):
            tmap._add_segment(10.8, 6.0 - k * 1.2, 10.8, 4.8 - k * 1.2, 0.0, -5.0, 5.0)

        picked: list[int] = []
        t23 = TaskFunctionZone.__new__(TaskFunctionZone)
        t23.cfg = VLAConfig()
        t23.bridge = SimpleNamespace(
            regions=[fz],
            buildings=[],
            track_polyline_cmd=lambda obs, *a, **kw: (
                PlanCmd(mode="TRACK", target_speed=1.7, lookahead=(7.0, 0.0), gear=1, reason="stub"),
                0,
                8.0,
            ),
        )
        t23.traffic_map = tmap
        t23._ring_reg = fz
        t23.state = "CLOSEUP"
        t23._active_closeup_id = None
        # #11 低帧残影在顺流角正前方，#13 不确定棕车 (sf=21, likely_viol=False) 顺流角更近，#15 绿三轮 (likely_viol=True) 必须严排首位！
        t23._closeup_queue = [11, 13, 15]
        t23._closeup_visited = set()
        t23._closeup_elapsed_s = 0.0
        t23._closeup_stuck_s = 0.0
        t23._closeup_anchor_xy = None
        t23._closeup_min_dist = 99.0
        t23._detour_path = [(0.0, 0.0), (5.0, 0.0)]
        t23._detour_s = [0.0, 5.0]
        t23._detour_hint = 0
        t23._snap_track_xy = {11: (-8.0, 12.0), 13: (15.9, 10.5), 15: (17.4, 0.9)}
        t23._snap_track_static_conf = {11: False, 13: True, 15: True}
        t23._snap_track_plaque = {11: 0, 13: 0, 15: 2}
        t23._snap_track_sf = {11: 6, 13: 21, 15: 24}
        t23._snap_track_suspect = {11: True, 13: True, 15: True}
        t23._snap_track_likely_viol = {11: False, 13: False, 15: True}
        t23._snap_done_ids = set()
        t23._snap_confirmed_xys = []
        t23._snap_compliant_xys = []
        t23._snap_moving_npcs = []
        t23._snap_static_centers = []
        t23._front_clr_m = float("inf")
        t23._front_clr_tag = ""
        t23._front_blocker_xy = None
        t23._rear_clr_m = float("inf")
        t23._post_recover_grace_s = 0.0
        t23._prev_yaw = None
        t23._prev_yaw_t = 0.0
        t23._yaw_rate = 0.0
        t23._yield_persist_s = 0.0
        t23._blocked_hold_s = 0.0
        t23._gap_wait_s = 0.0
        t23._move_stuck_s = 0.0
        t23._safety_worker = SimpleNamespace(busy=True)
        t23._vision_worker = SimpleNamespace(busy=True)
        t23._visit_pts = []
        t23._snap_unread_centers = []
        t23._spot_recover_count = 0
        t23._using_safe_inner_ring = True
        t23._interior_done = True
        t23._gap_sweep_active = False

        def _fake_plan(obs, tid, tx, ty, **kw):
            picked.append(tid)
            t23._active_closeup_id = tid
            return True

        t23._plan_closeup_for_xy = _fake_plan  # type: ignore[method-assign]
        obs = SimpleNamespace(
            ego=SimpleNamespace(x=-7.5, y=-4.0, yaw=math.pi / 2.0, speed=0.5, gear=1),
            used_time=75.0,
            time_limit=200.0,
            sub_scene_name="sub",
        )
        t23.step(obs, None, [], {}, 0.1, 1100, None)
        self.assertEqual(picked, [15])

    def test_phase1_ring_relocates_when_npc_overlaps_inner_ring(self) -> None:
        """抗内环重合变体：若 NPC 恰好沿 ±7.8m 内环运行，2.3 与 2.2 均自动动态迁移巡检环避让！"""
        fz = StaticBox2D("fz", "fz", "FUNCTION_ZONE", 0.0, 0.0, 0.0, 0.0, 50.0, 50.0)
        tmap = DynamicTrafficMap()
        # 构造恰好重合于 ±7.8m 的 4 边顺时针 NPC 环流
        r_ov = 7.8
        for (ax, ay), (bx, by), (vx, vy) in (
            ((+r_ov, +r_ov), (+r_ov, -r_ov), (0.0, -5.0)),
            ((+r_ov, -r_ov), (-r_ov, -r_ov), (-5.0, 0.0)),
            ((-r_ov, -r_ov), (-r_ov, +r_ov), (0.0, +5.0)),
            ((-r_ov, +r_ov), (+r_ov, +r_ov), (+5.0, 0.0)),
        ):
            for k in range(4):
                f0, f1 = k / 4.0, (k + 1) / 4.0
                tmap._add_segment(
                    ax + (bx - ax) * f0, ay + (by - ay) * f0,
                    ax + (bx - ax) * f1, ay + (by - ay) * f1,
                    vx, vy, 5.0,
                )

        dummy_bridge = SimpleNamespace(
            regions=[fz],
            buildings=[],
            track_polyline_cmd=lambda obs, *a, **kw: (
                PlanCmd(mode="TRACK", target_speed=2.0, lookahead=(0.0, 0.0), gear=1, reason="stub"),
                0,
                20.0,
            ),
        )
        t23 = TaskFunctionZone.__new__(TaskFunctionZone)
        t23.cfg = VLAConfig()
        t23.bridge = dummy_bridge
        t23.traffic_map = tmap
        t23._ring_reg = fz
        t23._ring_hlhw = (7.8, 7.8)
        t23._ring_flow_aligned = True
        t23._flow_checked = True
        t23._ring_sense = -1
        t23._using_safe_inner_ring = True
        t23._interior_done = False
        t23._gap_sweep_active = False
        t23.state = "PATROL_SWEEP"
        t23._patrol_path = [(7.8, -7.8), (-7.8, -7.8)]
        t23._patrol_s = [0.0, 15.6]
        t23._patrol_hint = 0
        t23._snap_static_obs = []
        t23._snap_unread_centers = []
        t23._snap_moving_npcs = []
        t23._snap_static_centers = []
        t23._front_clr_m = float("inf")
        t23._front_clr_tag = ""
        t23._front_blocker_xy = None
        t23._rear_clr_m = float("inf")
        t23._post_recover_grace_s = 0.0
        t23._prev_yaw = None
        t23._prev_yaw_t = 0.0
        t23._yaw_rate = 0.0
        t23._yield_persist_s = 0.0
        t23._blocked_hold_s = 0.0
        t23._gap_wait_s = 0.0
        t23._move_stuck_s = 0.0
        t23._safety_worker = SimpleNamespace(busy=True)
        t23._vision_worker = SimpleNamespace(busy=True)
        t23._visit_pts = []

        obs = SimpleNamespace(
            ego=SimpleNamespace(x=7.8, y=-2.0, yaw=-math.pi / 2.0, speed=1.5, gear=1),
            used_time=25.0,
            time_limit=200.0,
            sub_scene_name="sub",
        )
        t23.step(obs, None, [], {}, 0.1, 350, None)
        self.assertIsNotNone(t23._ring_hlhw)
        self.assertGreaterEqual(abs(t23._ring_hlhw[0] - 7.8), 2.2)

        # 同步验证 2.2 在相同内环重合变体下也自动动态移环！
        rp = StaticBox2D("rp", "rp", "RESTRICTED_PARKING", 0.0, 0.0, 0.0, 0.0, 50.0, 50.0)
        t22 = TaskIllegalParking.__new__(TaskIllegalParking)
        t22.cfg = VLAConfig()
        t22.bridge = dummy_bridge
        t22.traffic_map = tmap
        t22._primary_restricted = rp
        t22._ring_hlhw = (7.8, 7.8)
        t22._using_safe_inner_ring = True
        t22._interior_done = True
        t22.state = "PATROL_SWEEP"
        t22._patrol_path = [(7.8, -7.8), (-7.8, -7.8)]
        t22._patrol_s = [0.0, 15.6]
        t22._patrol_hint = 0
        t22._snap_static_obs = []
        t22._snap_unread_centers = []
        t22._snap_moving_npcs = []
        t22._snap_static_centers = []
        t22._front_clr_m = float("inf")
        t22._front_clr_tag = ""
        t22._front_blocker_xy = None
        t22._rear_clr_m = float("inf")
        t22._post_recover_grace_s = 0.0
        t22._prev_yaw = None
        t22._prev_yaw_t = 0.0
        t22._yaw_rate = 0.0
        t22._yield_persist_s = 0.0
        t22._blocked_hold_s = 0.0
        t22._gap_wait_s = 0.0
        t22._move_stuck_s = 0.0
        t22._safety_worker = SimpleNamespace(busy=True)
        t22._vision_worker = SimpleNamespace(busy=True)
        t22.step(obs, None, [], {}, 0.1, 350, None)
        self.assertIsNotNone(t22._ring_hlhw)
        self.assertGreaterEqual(abs(t22._ring_hlhw[0] - 7.8), 2.2)

    def test_23_rule_board_reader_handles_ocr_subset_and_locks_full_rules(self) -> None:
        """回归验证 _try_read_rule_board 无 NameError、不锁残缺子集、2 帧一致命中后准确锁定全量规则。"""
        from collections import defaultdict

        t23 = TaskFunctionZone.__new__(TaskFunctionZone)
        t23.cfg = VLAConfig()
        t23._last_rule_dbg_s = -9.0
        t23._rule_votes = defaultdict(float)
        t23._rule_hits = defaultdict(int)
        batches = [
            [{"kind": "rules", "hits": [("front", ["R01不允许蓝色小轿车", "R02禁止三枪车"], 0.94)]}],
            [{"kind": "rules", "hits": [("front", ["R01不允许蓝色小轿车", "R02 禁止三轮车"], 0.96)]}],
            [{"kind": "rules", "hits": [("front", ["R01不允许蓝色小轿车", "R02 禁止三轮车"], 0.98)]}],
        ]
        idx = {"i": 0}

        def _poll_all():
            i = idx["i"]
            idx["i"] += 1
            return batches[i] if i < len(batches) else []

        t23._vision_worker = SimpleNamespace(busy=True, poll_all=_poll_all)
        # 第 1 帧仅读出 R01（R02 被误识为“三枪车”）-> 绝不提前锁定残缺子集！
        r1 = t23._try_read_rule_board([], {}, frame_id=10, used_time=5.0)
        self.assertIsNone(r1)
        # 第 2 帧首次读全 R01+R02 -> 等待 2 帧一致确认
        r2 = t23._try_read_rule_board([], {}, frame_id=20, used_time=6.5)
        self.assertIsNone(r2)
        # 第 3 帧第 2 次读全 R01+R02 -> 精确锁定 2 条规则！
        r3 = t23._try_read_rule_board([], {}, frame_id=30, used_time=7.5)
        self.assertIsNotNone(r3)
        assert r3 is not None
        self.assertEqual([r.rule_code for r in r3], ["R01", "R02"])

    # ------------------------------------------------------------------
    # 5. 单目远距外偏抗噪、OBB 前杠 VO 零滑行、15.5Hz VLM 终报复核、80×80m 全尺度泛化
    # ------------------------------------------------------------------
    def test_depth_weighted_traffic_map_resists_far_monocular_overshoot(self) -> None:
        """复现 114853.log：近景 ±11.0m 真值与大量远距外偏 (15.8~17.5m) 混采时，r_npc 与轴向精准锁定 ~11.0m 且东侧风险激活！"""
        fz = StaticBox2D("fz", "fz", "FUNCTION_ZONE", 0.0, 0.0, 0.0, 0.0, 50.0, 50.0)
        tmap = DynamicTrafficMap()
        # 注入 4 条边近景可靠样本 (obs_depth=6.5m, 真实 ±11.0m CW 环)
        r_true = 11.0
        sides = [
            ((+r_true, +8.0), (+r_true, -8.0), (0.0, -5.0)),
            ((+8.0, -r_true), (-8.0, -r_true), (-5.0, 0.0)),
            ((-r_true, -8.0), (-r_true, +8.0), (0.0, +5.0)),
            ((-8.0, +r_true), (+8.0, +r_true), (+5.0, 0.0)),
        ]
        t_cur = 1.0
        for s_idx, ((ax, ay), (bx, by), (vx, vy)) in enumerate(sides):
            tid = 10 + s_idx
            for k in range(5):
                frac = k / 4.0
                px = ax + (bx - ax) * frac
                py = ay + (by - ay) * frac
                tmap.record_npc_sample(tid, px, py, vx, vy, t_cur + k * 0.4, obs_depth=6.5)
            t_cur += 3.0
        # 注入大量远距单目外偏样本 (obs_depth=11.8m @ ±16.2m 与 obs_depth=14.5m @ ±17.8m)
        for s_idx, r_bad in enumerate((16.2, 16.8, 17.4)):
            for k in range(8):
                tmap.record_npc_sample(
                    50 + s_idx, r_bad, 10.0 - k * 2.5, 0.0, -5.0, 20.0 + k * 0.5, obs_depth=11.8
                )
                tmap.record_npc_sample(
                    80 + s_idx, -r_bad, -10.0 + k * 2.5, 0.0, +5.0, 30.0 + k * 0.5, obs_depth=14.5
                )

        self.assertTrue(tmap.has_ring_topology(fz))
        r_est = tmap.estimate_npc_ring_radius(fz)
        axes = tmap.estimate_npc_ring_axes(fz)
        self.assertIsNotNone(r_est)
        self.assertIsNotNone(axes)
        assert r_est is not None and axes is not None
        self.assertAlmostEqual(r_est, r_true, delta=0.5)
        self.assertAlmostEqual(axes[0], r_true, delta=0.5)
        self.assertAlmostEqual(axes[1], r_true, delta=0.5)
        self.assertGreaterEqual(tmap.combined_risk_at(11.0, -3.5, fz), 0.85)

    def test_vo_obb_crossing_and_zero_creep_hold_prevent_114853_collision(self) -> None:
        """复现 114853.csv f=1606..1619：入道前 TTC=2.2s 即刻 cross_threat+v_cap=0.0，贴道 head_on_threat 亦全刹，且 2.3/2.2 的 vo_yield_hold 零前滑！"""
        npc = [(10.9, 6.0, 0.0, -4.8, 103.6, 1606)]
        # 1) 入道前 (x=7.5 距东车道 3.4m, TTC≈2.2s, cur_d≈11.0m)：旧代码 v_cap=0.62 导致滑入车道，新代码立即 v_cap=0.0！
        vo_pre = predict_dynamic_npc_risk(
            7.5, -4.5, 0.0, 1.8, npc, current_time=103.6, current_frame=1606, horizon_s=2.4
        )
        self.assertTrue(vo_pre["cross_threat"])
        self.assertEqual(vo_pre["safe_speed_cap"], 0.0)
        # 2) 已逼近车道 (x=9.7 车头将探入东车道)：触发 head_on_threat 且 v_cap=0.0（不再被上层遗漏放行！）
        vo_near = predict_dynamic_npc_risk(
            9.7, -4.5, 0.0, 1.8, npc, current_time=103.6, current_frame=1606, horizon_s=2.4
        )
        self.assertTrue(vo_near["head_on_threat"])
        self.assertEqual(vo_near["safe_speed_cap"], 0.0)

        # 验证 2.3 & 2.2 在 vo_yield_hold 锁存期均保持 0.0 零滑行（且 head_on_threat 同样触发刹停！）
        fz = StaticBox2D("fz", "fz", "FUNCTION_ZONE", 0.0, 0.0, 0.0, 0.0, 50.0, 50.0)
        tmap = DynamicTrafficMap()
        obs_mv = SimpleNamespace(
            ego=SimpleNamespace(x=9.7, y=-4.5, yaw=0.0, speed=1.4, gear=1),
            used_time=104.0,
            time_limit=200.0,
        )
        obs_st = SimpleNamespace(
            ego=SimpleNamespace(x=9.7, y=-4.5, yaw=0.0, speed=0.15, gear=1),
            used_time=104.1,
            time_limit=200.0,
        )
        for cls, reason_hold in ((TaskFunctionZone, "23_vo_yield_hold"), (TaskIllegalParking, "22_vo_yield_hold")):
            task = cls.__new__(cls)
            task.cfg = VLAConfig()
            task.bridge = SimpleNamespace(regions=[fz], buildings=[])
            task.traffic_map = tmap
            task._ring_reg = fz
            task._primary_restricted = fz
            task.state = "CLOSEUP"
            task._snap_moving_npcs = []
            task._snap_static_centers = []
            task._front_clr_m = float("inf")
            task._front_clr_tag = ""
            task._front_blocker_xy = None
            task._rear_clr_m = float("inf")
            task._post_recover_grace_s = 0.0
            task._prev_yaw = None
            task._prev_yaw_t = 0.0
            task._yaw_rate = 0.0
            task._yield_persist_s = 0.0
            task._blocked_hold_s = 0.0
            task._gap_wait_s = 0.0
            task._move_stuck_s = 0.0
            task._vo_yield_latch_s = 0.35

            cmd1 = task._apply_visual_yield(
                obs_mv, PlanCmd(mode="TRACK", target_speed=2.2, lookahead=(13.0, -4.5), gear=1, reason="cu"), 0.06, 1612
            )
            self.assertEqual(cmd1.reason, reason_hold)
            self.assertEqual(cmd1.target_speed, 0.0)

            cmd2 = task._apply_visual_yield(
                obs_st, PlanCmd(mode="TRACK", target_speed=2.2, lookahead=(13.0, -4.5), gear=1, reason="cu"), 0.06, 1614
            )
            self.assertEqual(cmd2.reason, reason_hold)
            self.assertEqual(cmd2.mode, "HOLD")
            self.assertEqual(cmd2.target_speed, 0.0)

            # head_on_threat 同样必须刹停（不再因 cross_threat=False 放行！）
            task._vo_yield_latch_s = 0.0
            task._snap_moving_npcs = [(10.3, 0.2, 0.0, -4.8, 104.0, 1615)]
            cmd3 = task._apply_visual_yield(
                obs_mv, PlanCmd(mode="TRACK", target_speed=2.2, lookahead=(13.0, -4.5), gear=1, reason="cu"), 0.06, 1615
            )
            self.assertEqual(cmd3.target_speed, 0.0)

    def test_15hz_hsv_never_drowns_vlm_and_final_report_rescues_vlm0_brown_car(self) -> None:
        """复现 114853.log track#17 (C-06)：60 帧高频 HSV 蓝反光票数绝不淹没 MobileCLIP2，且终报同步复核消除 vlm=0 误报！"""
        fz = StaticBox2D("fz", "fz", "FUNCTION_ZONE", 0.0, 0.0, 0.0, 0.0, 50.0, 50.0)
        vlm = _MockColorVLM(body_color="brown", body_conf=0.88, vtype="car", vt_conf=0.92)
        tracker = WorldVehicleTracker(_MockDet([]), _MockOCR(), [fz], vlm=vlm)

        # 构造类似 C-06 的棕车：累积 60 帧 15.5Hz HSV 蓝地板误染，且在线尚未轮到 VLM (vlm=0)，缓存了清晰近景裁剪图
        trk = TrackedVehicle(track_id=17, x=15.9, y=10.0, seen_frames=60, has_plaque_hits=3, static_confirmed=True)
        trk.id_votes["C-06"] = 1.50
        trk.body_color_votes["blue"] = 50.0
        trk.body_color_votes["brown"] = 8.0
        trk.type_votes["car"] = 55.0
        trk.best_vlm_crop = np.full((64, 96, 3), (70, 95, 130), dtype=np.uint8)
        trk.best_vlm_crop_score = 95.0
        tracker.tracks.append(trk)

        # 复核前 HSV 呈假蓝
        self.assertEqual(trk.best_body_color()[0], "blue")

        t23 = TaskFunctionZone.__new__(TaskFunctionZone)
        t23.cfg = VLAConfig()
        t23.bridge = SimpleNamespace(regions=[fz], buildings=[])
        t23.tracker = tracker
        t23._tracker_lock = threading.Lock()
        t23._vision_worker = SimpleNamespace(wait_idle=lambda timeout_s=0.4: None)
        t23._recog_worker = SimpleNamespace(wait_idle=lambda timeout_s=0.9: None)
        t23._rules = parse_compliance_rules("R01不允许蓝色小轿车\nR02禁止三轮车")

        fake_mc = SimpleNamespace(
            FunctionZoneViolation=lambda rule_code, sticker_ids: SimpleNamespace(
                rule_code=rule_code, sticker_ids=list(sticker_ids)
            ),
            FunctionZoneResult=lambda violations: SimpleNamespace(violations=list(violations)),
            VLAExtensionOutput=lambda function_zone_result: SimpleNamespace(
                function_zone_result=function_zone_result
            ),
        )
        out = t23._finalize_report(fake_mc, used_time=169.0)
        self.assertEqual(trk.vlm_scored_frames, 1)
        self.assertEqual(trk.best_body_color()[0], "brown")
        by_rule = {v.rule_code: v.sticker_ids for v in out.function_zone_result.violations}
        self.assertEqual(by_rule["R01"], [])
        self.assertEqual(by_rule["R02"], [])

    def test_80x80_and_80x40_rotated_scale_generalization_for_23_and_22(self) -> None:
        """全尺度泛化压测：验证 80×80m 与旋转 80×40m 场景下 2.3/2.2 巡检环、交通图避让环、盲区查漏、矩形比例与动态时间闸均完美自适应！"""
        # 1) 80×80m 动态交通图：外环 NPC (±26m) -> 安全环贴近 ~21.6m (绝不塌缩回 7.6m!)；内环 NPC (±10m) -> 自动外移至 ~27m！
        fz80 = StaticBox2D("fz80", "fz80", "FUNCTION_ZONE", 0.0, 0.0, 0.0, 0.0, 80.0, 80.0)
        tmap_out = DynamicTrafficMap()
        r_out = 26.0
        for (ax, ay), (bx, by), (vx, vy) in (
            ((+r_out, +20.0), (+r_out, -20.0), (0.0, -6.0)),
            ((+20.0, -r_out), (-20.0, -r_out), (-6.0, 0.0)),
            ((-r_out, -20.0), (-r_out, +20.0), (0.0, +6.0)),
            ((-20.0, +r_out), (+20.0, +r_out), (+6.0, 0.0)),
        ):
            for k in range(6):
                f0, f1 = k / 6.0, (k + 1) / 6.0
                tmap_out._add_segment(
                    ax + (bx - ax) * f0, ay + (by - ay) * f0,
                    ax + (bx - ax) * f1, ay + (by - ay) * f1,
                    vx, vy, 6.0,
                )
        hl_s, hw_s, r_est = tmap_out.pick_safe_patrol_ring(fz80)
        self.assertAlmostEqual(float(r_est), 26.0, delta=0.8)
        self.assertGreaterEqual(hl_s, 18.0)
        self.assertGreaterEqual(abs(hl_s - 26.0), 3.8)
        # 高速来车 (7.5 m/s) 30m 外接近穿越点 -> evaluate_crossing_gap 准确拦截！
        safe_fast, ttc_fast = tmap_out.evaluate_crossing_gap(
            (26.0, 0.0), [(26.0, 30.0, 0.0, -7.5, 10.0, 100)], 10.0,
            current_frame=100, lookahead_s=4.2, safe_radius_m=5.0, reg=fz80,
        )
        self.assertFalse(safe_fast)
        self.assertLessEqual(ttc_fast, 4.2)

        tmap_in = DynamicTrafficMap()
        r_in_npc = 10.0
        for (ax, ay), (bx, by), (vx, vy) in (
            ((+r_in_npc, +8.0), (+r_in_npc, -8.0), (0.0, -5.0)),
            ((+8.0, -r_in_npc), (-8.0, -r_in_npc), (-5.0, 0.0)),
            ((-r_in_npc, -8.0), (-r_in_npc, +8.0), (0.0, +5.0)),
            ((-8.0, +r_in_npc), (+8.0, +r_in_npc), (+5.0, 0.0)),
        ):
            for k in range(5):
                f0, f1 = k / 5.0, (k + 1) / 5.0
                tmap_in._add_segment(
                    ax + (bx - ax) * f0, ay + (by - ay) * f0,
                    ax + (bx - ax) * f1, ay + (by - ay) * f1,
                    vx, vy, 5.0,
                )
        hl_out, hw_out, _ = tmap_in.pick_safe_patrol_ring(fz80)
        self.assertGreaterEqual(hl_out, 22.0)

        # 2) Task 2.3 在 80×80m + time_limit=320s 下的安全内环、盲区中心探点与动态时间闸
        t23 = TaskFunctionZone.__new__(TaskFunctionZone)
        t23.cfg = VLAConfig()
        t23.bridge = SimpleNamespace(
            regions=[fz80],
            buildings=[],
            track_polyline_cmd=lambda obs, *a, **kw: (
                PlanCmd(mode="TRACK", target_speed=2.5, lookahead=(23.1, -5.0), gear=1, reason="stub"),
                0,
                50.0,
            ),
        )
        t23.traffic_map = DynamicTrafficMap()
        t23.state = "READ_RULES"
        t23._rules = []
        t23._read_start_xy = (52.0, -4.0)
        t23._read_init_yaw = math.pi
        t23._rule_votes = {"R01不允许蓝色小轿车": 2.0}
        t23._raw_rule_text = ""
        t23._enrich_rules_with_llm_async = lambda txt: None
        t23._try_read_rule_board = lambda *a, **kw: parse_compliance_rules("R01不允许蓝色小轿车")
        t23._vision_worker = SimpleNamespace(busy=True)
        t23._visit_pts = [(23.1, 0.0), (-23.1, 0.0), (0.0, 23.1), (0.0, -23.1)]
        t23._snap_confirmed_xys = []
        t23._snap_track_xy = {}
        t23._snap_static_obs = []
        t23._snap_unread_centers = []
        t23._snap_moving_npcs = []
        t23._snap_static_centers = []
        t23._front_clr_m = float("inf")
        t23._front_clr_tag = ""
        t23._front_blocker_xy = None
        t23._rear_clr_m = float("inf")
        t23._post_recover_grace_s = 0.0
        t23._prev_yaw = None
        t23._prev_yaw_t = 0.0
        t23._yaw_rate = 0.0
        t23._yield_persist_s = 0.0
        t23._blocked_hold_s = 0.0
        t23._gap_wait_s = 0.0
        t23._move_stuck_s = 0.0
        t23._gap_sweep_active = False
        t23._gap_sweep_done = False

        obs_lock = SimpleNamespace(
            ego=SimpleNamespace(x=46.0, y=-4.0, yaw=math.pi, speed=1.0, gear=1),
            used_time=8.5,
            time_limit=320.0,
        )
        t23.step(obs_lock, None, [], {}, 0.1, 100, None)
        self.assertEqual(t23.state, "PATROL_SWEEP")
        self.assertIsNotNone(t23._ring_hlhw)
        # 80×80m 安全内环应自动外展至 ±23.1m (距围栏 16.9m、距外围车 ~9~12m 黄金探测窗，而非塌缩至 13.0m!)
        self.assertAlmostEqual(t23._ring_hlhw[0], 23.1, delta=0.5)
        self.assertAlmostEqual(t23._ring_hlhw[1], 23.1, delta=0.5)
        # 未覆盖的 80×80m 中心 (0, 0) 必须被 _blind_sweep_targets 捕获！
        blind_pts = t23._blind_sweep_targets(obs_lock)
        self.assertTrue(any(math.hypot(px, py) <= 1.0 for px, py in blind_pts))
        # time_limit=320s 时 used_time=200s 绝不提前切入 PRE_REPORT_STOP！
        obs_mid = SimpleNamespace(
            ego=SimpleNamespace(x=23.1, y=-4.0, yaw=-math.pi / 2.0, speed=2.0, gear=1),
            used_time=200.0,
            time_limit=320.0,
        )
        t23.step(obs_mid, None, [], {}, 0.1, 3000, None)
        self.assertEqual(t23.state, "PATROL_SWEEP")

        # 3) Task 2.2 在 80×80m 与旋转 25° 的 80×40m 下的安全内环自动外展与中心查漏保留
        rp80 = StaticBox2D("rp80", "rp80", "RESTRICTED_PARKING", 0.0, 0.0, 0.0, 0.0, 80.0, 80.0)
        t22 = TaskIllegalParking.__new__(TaskIllegalParking)
        t22.cfg = VLAConfig()
        t22.bridge = SimpleNamespace(regions=[rp80], buildings=[])
        self.assertTrue(t22._build_safe_entry_and_inner_ring(-52.0, 0.0, rp80))
        self.assertAlmostEqual(t22._ring_hlhw[0], 27.5, delta=0.5)
        self.assertAlmostEqual(t22._ring_hlhw[1], 27.5, delta=0.5)
        self.assertFalse(t22._interior_done)  # 80×80m 保留中心穿行查漏！

        rp_rect = StaticBox2D("rpr", "rpr", "RESTRICTED_PARKING", 10.0, -5.0, 0.0, math.radians(25.0), 80.0, 40.0)
        t22.bridge = SimpleNamespace(regions=[rp_rect], buildings=[])
        self.assertTrue(t22._build_safe_entry_and_inner_ring(-40.0, -5.0, rp_rect))
        self.assertAlmostEqual(t22._ring_hlhw[0], 27.5, delta=0.5)
        self.assertAlmostEqual(t22._ring_hlhw[1], 10.0, delta=0.5)

        # 4) 矩形功能区按轴归一化 fz_inner_ratio 验证 (60×30m)
        fz_rect = StaticBox2D("fzr", "fzr", "FUNCTION_ZONE", 0.0, 0.0, 0.0, 0.0, 60.0, 30.0)
        wt = WorldVehicleTracker.__new__(WorldVehicleTracker)
        wt.regions = [fz_rect]
        r_mid = wt.fz_inner_ratio(TrackedVehicle(track_id=1, x=10.0, y=0.0))
        r_edge = wt.fz_inner_ratio(TrackedVehicle(track_id=2, x=0.0, y=11.0))
        self.assertIsNotNone(r_mid)
        self.assertIsNotNone(r_edge)
        self.assertLess(float(r_mid), 0.25)
        self.assertGreater(float(r_edge), 0.30)

    def test_122705_static_scene_jump_r02_split_and_fence_hard_guard(self) -> None:
        """复现 122705.log（2.3(一) 静态场）三大问题：静态跳变零假 NPC、RO1+R02换行漏禁字不丢 R02、临近南围栏即刻刹停倒回！"""
        from collections import defaultdict

        # 1) 静态场外围车在 15.5Hz 遮挡解除/转弯跳变 1.6m -> 绝不误判 NPC，也绝不点亮 has_dynamic_traffic！
        fz = StaticBox2D("fz", "fz", "FUNCTION_ZONE", 0.0, 0.0, 0.0, 0.0, 50.0, 50.0)
        tmap = DynamicTrafficMap()
        wt = WorldVehicleTracker(_MockDet([]), _MockOCR(), [fz], traffic_map=tmap)
        st_trk = TrackedVehicle(track_id=1, x=16.8, y=-18.2, first_x=16.8, first_y=-18.2, near_anchor_set=True, near_seen_frames=1, last_seen_frame=1, last_seen_time=10.0)
        wt.tracks.append(st_trk)
        for k, dy_jump in enumerate((0.2, 0.7, 1.3, 1.6, 1.5, 1.4), start=1):
            wt._update_track_kalman(
                st_trk, 16.8, -18.2 + dy_jump, 1.0, frame_id=1 + k, timestamp=10.0 + k * 0.065, depth=9.5, edge_margin=0.2
            )
            if st_trk.is_moving_npc and st_trk.max_disp >= 2.6:
                tmap.record_npc_sample(st_trk.track_id, st_trk.x, st_trk.y, st_trk.vx, st_trk.vy, 10.0 + k * 0.065, obs_depth=9.5)
        self.assertFalse(tmap.has_dynamic_traffic)
        self.assertEqual(len(tmap.segments), 0)

        # 2) 复现 lines=['RO1不允许红色小轿车', 'R02', '止三轮车'] -> 正确解析出 R01(red,car) + R02(tricycle)！
        rules_1227 = parse_compliance_rules("\n".join(["RO1不允许红色小轿车", "R02", "止三轮车"]))
        by_code = {r.rule_code: r for r in rules_1227}
        self.assertEqual(set(by_code.keys()), {"R01", "R02"})
        self.assertEqual(by_code["R01"].colors, ("red",))
        self.assertEqual(by_code["R01"].vehicle_types, ("car",))
        self.assertEqual(by_code["R02"].vehicle_types, ("tricycle",))
        self.assertEqual(by_code["R02"].mode, "FORBID")

        # 若某帧仅见 ['RO1不允许红色小轿车', 'R02']（R02 内容尚未清晰），_max_rule_codes_seen 必须 >=2 且绝不单条锁死！
        t23_r = TaskFunctionZone.__new__(TaskFunctionZone)
        t23_r.cfg = VLAConfig()
        t23_r._last_rule_dbg_s = -9.0
        t23_r._rule_votes = defaultdict(float)
        t23_r._rule_hits = defaultdict(int)
        batches = [
            [{"kind": "rules", "hits": [("front", ["RO1不允许红色小轿车", "R02"], 0.96)]}],
            [{"kind": "rules", "hits": [("front", ["RO1不允许红色小轿车", "R02"], 0.97)]}],
        ]
        idx = {"i": 0}

        def _poll_batches():
            i = idx["i"]
            idx["i"] += 1
            return batches[i] if i < len(batches) else []

        t23_r._vision_worker = SimpleNamespace(busy=True, poll_all=_poll_batches)
        self.assertIsNone(t23_r._try_read_rule_board([], {}, frame_id=10, used_time=7.0))
        self.assertIsNone(t23_r._try_read_rule_board([], {}, frame_id=20, used_time=8.2))
        self.assertGreaterEqual(t23_r._max_rule_codes_seen, 2)

        # 3) 围栏硬墙护栏：CLOSEUP 在 (11.6, -21.2) 朝南驶向 y=-25m 围栏 -> 第 1 帧立即刹停 (HOLD, v=0) 并切 RECOVER_BACK！
        t23_f = TaskFunctionZone.__new__(TaskFunctionZone)
        t23_f.cfg = VLAConfig()
        t23_f.bridge = SimpleNamespace(
            regions=[fz],
            buildings=[],
            track_polyline_cmd=lambda obs, *a, **kw: (
                PlanCmd(mode="TRACK", target_speed=1.7, lookahead=(11.6, -24.0), gear=1, reason="23_closeup#2"),
                0,
                5.0,
            ),
        )
        t23_f.traffic_map = DynamicTrafficMap()
        t23_f._ring_reg = fz
        t23_f.state = "CLOSEUP"
        t23_f._active_closeup_id = 2
        t23_f._closeup_queue = []
        t23_f._closeup_visited = {2}
        t23_f._closeup_elapsed_s = 0.1
        t23_f._closeup_stuck_s = 0.0
        t23_f._closeup_anchor_xy = (11.6, -21.2)
        t23_f._closeup_min_dist = 4.0
        t23_f._detour_path = [(11.6, -21.2), (11.6, -24.0)]
        t23_f._detour_s = [0.0, 2.8]
        t23_f._detour_hint = 0
        t23_f._snap_track_xy = {2: (10.1, -18.2)}
        t23_f._snap_done_ids = set()
        t23_f._snap_confirmed_xys = []
        t23_f._snap_compliant_xys = []
        t23_f._snap_track_plaque = {2: 1}
        t23_f._snap_track_likely_viol = {2: True}
        t23_f._snap_moving_npcs = []
        t23_f._snap_static_centers = []
        t23_f._snap_unread_centers = []
        t23_f._using_safe_inner_ring = True
        t23_f._interior_done = True
        t23_f._front_clr_m = float("inf")
        t23_f._front_clr_tag = ""
        t23_f._front_blocker_xy = None
        t23_f._rear_clr_m = 6.0
        t23_f._post_recover_grace_s = 0.0
        t23_f._prev_yaw = None
        t23_f._prev_yaw_t = 0.0
        t23_f._yaw_rate = 0.0
        t23_f._yield_persist_s = 0.0
        t23_f._blocked_hold_s = 0.0
        t23_f._gap_wait_s = 0.0
        t23_f._npc_yield_active = False
        t23_f._move_stuck_s = 0.0
        t23_f._vision_worker = SimpleNamespace(busy=True)
        t23_f._visit_pts = []

        obs_fence = SimpleNamespace(
            ego=SimpleNamespace(x=11.6, y=-21.2, yaw=-math.pi / 2.0, speed=1.6, gear=1),
            used_time=75.0,
            time_limit=200.0,
        )
        cmd_f, _ = t23_f.step(obs_fence, None, [], {}, 0.06, 1170, None)
        self.assertEqual(cmd_f.mode, "HOLD")
        self.assertEqual(cmd_f.target_speed, 0.0)
        self.assertEqual(cmd_f.reason, "23_fence_hard_stop")
        self.assertEqual(t23_f.state, "RECOVER_BACK")

    def test_134431_time_limit_120_floor_and_vis_yield_early_braking(self) -> None:
        """复现 134431.log (2.2)：platform 下发 time_limit=120s 时绝不在 88s 提前交卷；clr=4.3m/v=2.64m/s 提前轻刹且高速不误切倒挡！"""
        rp = StaticBox2D("rp", "rp", "RESTRICTED_PARKING", 26.2, 26.1, 0.0, 0.0, 40.0, 40.0)
        t22 = TaskIllegalParking.__new__(TaskIllegalParking)
        t22.cfg = VLAConfig()
        t22.bridge = SimpleNamespace(
            regions=[rp],
            buildings=[],
            track_polyline_cmd=lambda obs, *a, **kw: (
                PlanCmd(mode="TRACK", target_speed=2.8, lookahead=(20.0, 36.1), gear=1, reason="22_patrol_read"),
                0,
                30.0,
            ),
        )
        t22.traffic_map = DynamicTrafficMap()
        t22._primary_restricted = rp
        t22._ring_hlhw = (10.0, 10.0)
        t22._using_safe_inner_ring = True
        t22._interior_done = True
        t22.state = "PATROL_SWEEP"
        t22._patrol_path = [(36.2, 36.1), (16.2, 36.1), (16.2, 16.1)]
        t22._patrol_s = [0.0, 20.0, 40.0]
        t22._patrol_hint = 0
        t22._snap_static_obs = []
        t22._snap_unread_centers = []
        t22._snap_moving_npcs = []
        t22._snap_static_centers = []
        t22._front_clr_m = float("inf")
        t22._front_clr_tag = ""
        t22._front_blocker_xy = None
        t22._rear_clr_m = float("inf")
        t22._post_recover_grace_s = 0.0
        t22._prev_yaw = None
        t22._prev_yaw_t = 0.0
        t22._yaw_rate = 0.0
        t22._yield_persist_s = 0.0
        t22._blocked_hold_s = 0.0
        t22._gap_wait_s = 0.0
        t22._move_stuck_s = 0.0
        t22._vision_worker = SimpleNamespace(busy=True)

        # 1) MetaCar 下发 time_limit=120s 时，t=92s 绝不可提前切入 PRE_REPORT_STOP！
        obs_92 = SimpleNamespace(
            ego=SimpleNamespace(x=30.0, y=36.1, yaw=math.pi, speed=2.0, gear=1),
            used_time=92.0,
            time_limit=120.0,
        )
        t22.step(obs_92, None, [], {}, 0.06, 1400, None)
        self.assertEqual(t22.state, "PATROL_SWEEP")

        # 2) clr=4.3m, v=2.64m/s -> 提前将 target_speed 压至 <=1.70m/s 且传入 stop_dist 避免高速追尾静车！
        t22._front_clr_m = 4.3
        t22._front_clr_tag = "vis_car"
        obs_fast = SimpleNamespace(
            ego=SimpleNamespace(x=43.7, y=26.1, yaw=math.pi, speed=2.64, gear=1),
            used_time=49.3,
            time_limit=120.0,
        )
        cmd_y = t22._apply_visual_yield(
            obs_fast, PlanCmd(mode="TRACK", target_speed=2.8, lookahead=(38.0, 26.1), gear=1, reason="p"), 0.06, 762
        )
        self.assertLessEqual(cmd_y.target_speed, 1.75)
        self.assertIsNotNone(cmd_y.stop_dist)
        self.assertLessEqual(float(cmd_y.stop_dist), 2.0)

        # 3) 仍在 1.50m/s 前滑时即使 clr=2.0m 也只刹停不累计 _blocked_hold_s，严禁运动中误切 RECOVER_BACK！
        t22._front_clr_m = 2.0
        t22._blocked_hold_s = 0.84
        obs_roll = SimpleNamespace(
            ego=SimpleNamespace(x=41.5, y=26.1, yaw=math.pi, speed=1.50, gear=1),
            used_time=50.5,
            time_limit=120.0,
        )
        t22._apply_visual_yield(
            obs_roll, PlanCmd(mode="TRACK", target_speed=2.3, lookahead=(38.0, 26.1), gear=1, reason="p"), 0.06, 780
        )
        self.assertEqual(t22.state, "PATROL_SWEEP")

    def test_135216_corner_red_car_not_dropped_and_micro_jitter_not_dynamic(self) -> None:
        """复现 135216.log (2.3(一))：3 段总长 2.0m 微抖绝不误亮动态模式；角落 12 帧红车 #15 (disp=3.8m) 不被 is_inner_ghost 误杀且不被盲区查漏跳过！"""
        fz = StaticBox2D("fz", "fz", "FUNCTION_ZONE", 0.0, 0.0, 0.0, 0.0, 50.0, 50.0)
        # 1) 3 段微抖总长仅 2.0m -> has_dynamic_traffic 必须为 False！
        tmap = DynamicTrafficMap()
        tmap._add_segment(-11.5, -18.0, -10.8, -17.8, 2.4, 0.5, 2.4)
        tmap._add_segment(-10.8, -17.8, -10.2, -17.5, 2.4, 0.8, 2.5)
        tmap._add_segment(-10.2, -17.5, -9.8, -17.1, 2.0, 1.5, 2.5)
        self.assertLess(tmap.total_path_len_m, 3.0)
        self.assertFalse(tmap.has_dynamic_traffic)

        # 2) 角落红车 #15 @(-19.1, 11.1), sf=12, plq=0, disp=4.0m (<4.2m 外围容差), 静止 -> 绝不被 is_inner_ghost 误杀且进入补拍！
        wt = WorldVehicleTracker(_MockDet([]), _MockOCR(), [fz], traffic_map=tmap)
        corner_red = TrackedVehicle(
            track_id=15, x=-19.1, y=11.1, seen_frames=12, best_depth_m=9.8, max_disp=4.0, has_plaque_hits=0, vx=0.1, vy=0.1
        )
        corner_red.body_color_votes["red"] = 10.0
        corner_red.type_votes["car"] = 10.0
        wt.tracks.append(corner_red)
        self.assertFalse(wt.is_inner_ghost(corner_red))
        pending_t = wt.pending_closeup_targets(0.0, 0.0)
        self.assertIn(15, [t.track_id for t in pending_t])

        # 3) _blind_sweep_targets 不跳过未读 id=None 角落，且 _plan_blind_check(max_pts=6) 最近邻顺环能覆盖西北角！
        t23 = TaskFunctionZone.__new__(TaskFunctionZone)
        t23._ring_reg = fz
        t23._visit_pts = [(8.1, 0.0), (-8.1, 0.0), (0.0, 8.1), (0.0, -8.1)]
        t23._snap_confirmed_xys = []
        t23._snap_compliant_xys = []
        t23._snap_pending_ids = []
        t23._snap_track_xy = {15: (-19.1, 11.1)}
        t23._snap_static_obs = []
        t23.traffic_map = tmap
        t23.planner = CampusPlanner2D([], resolution=1.0, inflate_m=1.2)
        obs_b = SimpleNamespace(ego=SimpleNamespace(x=8.1, y=-4.0))
        pts = t23._blind_sweep_targets(obs_b)
        self.assertTrue(any(px < -10.0 and py > 8.0 for px, py in pts))
        self.assertTrue(t23._plan_blind_check(obs_b, max_pts=6))
        self.assertTrue(any(px < -10.0 and py > 8.0 for px, py in t23._patrol_path))

    def test_mandatory_gpu_cuda_enforcement_and_cpu_guard(self) -> None:
        """验证 VLA 默认强制启用原生 GPU（YOLO + OCR + MobileCLIP2），且 GPU 不可用时立即报错拒绝静默退回 CPU。"""
        from unittest.mock import patch

        from vla_scenarios.core.ocr_engine import OfflineOCREngine
        from vla_scenarios.core.open_vocab_vlm import OfflineOpenVocabVLM
        from vla_scenarios.core.vision_det import YOLOv8ONNXDetector, verify_ort_gpu_ready

        self.assertTrue(VLAConfig().require_gpu)
        self.assertTrue(VLAConfig.from_env().require_gpu)

        # 1) 强制 GPU 模式下若检测到可用原生 CUDA，三路核心视觉模型必须全部激活 GPU:CUDA
        try:
            ep = verify_ort_gpu_ready()
        except RuntimeError:
            ep = ""
        if ep.startswith("GPU:CUDA"):
            det = YOLOv8ONNXDetector(require_gpu=True, cuda_workers=2)
            try:
                self.assertTrue(det.backend_tag.startswith("GPU:CUDA"), det.backend_tag)
            finally:
                det.close()
            ocr = OfflineOCREngine(require_gpu=True)
            self.assertEqual(ocr.backend_tag, "GPU:CUDA")
            vlm = OfflineOpenVocabVLM(require_gpu=True)
            if vlm.available:
                self.assertEqual(vlm.backend_tag, "GPU:CUDA")

        # 2) 当 ORT 仅暴露 CPUExecutionProvider 时，require_gpu=True 必须立即抛出 RuntimeError（绝不静默降级 CPU）
        import onnxruntime as ort

        with patch.object(ort, "get_available_providers", return_value=["CPUExecutionProvider"]):
            with self.assertRaises(RuntimeError):
                verify_ort_gpu_ready()
            with self.assertRaises(RuntimeError):
                YOLOv8ONNXDetector(require_gpu=True)
            with self.assertRaises(RuntimeError):
                OfflineOCREngine(require_gpu=True)
            with self.assertRaises(RuntimeError):
                OfflineOpenVocabVLM(require_gpu=True)

    def test_211914_22_outer_perimeter_not_hijacked_and_b06_b08_clone_merged(self) -> None:
        """复现 211914.log (750分->1000分+附加分)：30×30m 外围畅通时不误切 ±6.3m 中心车堆；2.69m 同车 B-06/B-08 形近克隆自动去重；3 次同域受阻立即跳出死循环！"""
        from vla_scenarios.tasks.base_vla_task import build_perimeter_and_interior_patrol

        norm = StaticBox2D("16606", "norm", "NORMAL_PARKING", 26.2, 0.0, 0.0, 0.0, 30.0, 6.0)
        rest = StaticBox2D("16846", "rest", "RESTRICTED_PARKING", 26.2, 21.9, 0.0, 0.0, 30.0, 30.0)

        # 1) 复现 30×30m 内圈 NPC (r≈8.5m)：外围 ±13.8m 路线与 NPC 零冲突，ADAPT-RING 绝不把车拉进 ±6.3m 中心车堆！
        tmap = DynamicTrafficMap()
        for ang in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5):
            x0, y0 = 26.2 + 8.5 * math.cos(ang), 21.9 + 8.5 * math.sin(ang)
            x1, y1 = 26.2 + 8.5 * math.cos(ang + 0.35), 21.9 + 8.5 * math.sin(ang + 0.35)
            tmap._add_segment(x0, y0, x1, y1, 3.1, ang, 6.0)
        self.assertTrue(tmap.has_dynamic_traffic)

        p_path, p_s, _ = build_perimeter_and_interior_patrol(0.0, 0.0, [norm, rest], lane_spacing_m=12.5)
        rem_pts = p_path[25:]
        risk_frac = sum(1 for px, py in rem_pts if tmap.combined_risk_at(px, py, rest) >= 0.40) / float(len(rem_pts))
        self.assertLess(risk_frac, 0.20)

        # 2) 复现 track#14 @(35.9,18.1) B-06(2.24) 与 track#12 @(33.9,16.3) B-08(1.78) (相距 2.69m)：必须合并去重为单个 B-06！
        wt = WorldVehicleTracker(_MockDet([]), _MockOCR(), [norm, rest], traffic_map=tmap)
        t14 = TrackedVehicle(track_id=14, x=35.9, y=18.1, seen_frames=40, has_plaque_hits=10)
        t14.id_votes["B-06"] = 2.24
        t12 = TrackedVehicle(track_id=12, x=33.9, y=16.3, seen_frames=18, has_plaque_hits=5)
        t12.id_votes["B-08"] = 1.78
        # 相距 5.2m 的真实独立车绝不被误合并
        t27 = TrackedVehicle(track_id=27, x=34.5, y=26.4, seen_frames=30, has_plaque_hits=8)
        t27.id_votes["B-01"] = 1.96
        wt.tracks.extend([t14, t12, t27])
        merged = wt.merge_duplicate_id_tracks()
        merged_ids = sorted(m.best_id()[0] for m in merged if m.best_id()[0])
        self.assertEqual(merged_ids, ["B-01", "B-06"])

    def test_212413_23_static_no_false_npc_and_closeup_blocker_avoided(self) -> None:
        """复现 212413.log (2.3(一))：3 辆外围静车各抖 ~2.9m (合计 8.7m) 绝不误亮动态模式；CLOSEUP 记住 5.4m 阻挡车绕行绝不三撞同一点！"""
        fz = StaticBox2D("17532", "fz", "FUNCTION_ZONE", 0.0, 0.0, 0.0, 0.0, 50.0, 50.0)
        tmap = DynamicTrafficMap()
        # 1) 模拟 3 辆不同外围静车 (tid=101,102,103) 在远景各产生 2.9m 视漂移 (总长 8.7m，但无单车连续 >=4.8m)
        for tid_s, bx in ((101, 17.5), (102, -17.5), (103, 12.0)):
            tmap.record_npc_sample(tid_s, bx, 0.0, 0.0, 2.5, 1.0, obs_depth=10.2)
            tmap.record_npc_sample(tid_s, bx, 1.4, 0.0, 2.5, 1.5, obs_depth=10.2)
            tmap.record_npc_sample(tid_s, bx, 2.9, 0.0, 2.5, 2.1, obs_depth=10.2)
        self.assertGreater(tmap.total_path_len_m, 7.5)
        self.assertFalse(tmap.has_dynamic_traffic)

        # 2) 一旦出现单辆真实连续行驶 NPC (tid=201 行驶 >5.0m)，立即激活 has_dynamic_traffic
        tmap2 = DynamicTrafficMap()
        for step_k in range(6):
            tmap2.record_npc_sample(201, 11.0, -5.0 + step_k * 1.5, 0.0, 4.5, 1.0 + step_k * 0.35, obs_depth=7.5)
        self.assertTrue(tmap2.has_dynamic_traffic)

        # 3) 验证 CLOSEUP 写入 _known_blockers @(9.3, -13.0) 后，前往 #(12.1, -18.2) 的路径自动以 >=3.5m 净距绕开阻挡点！
        bridge_stub = SimpleNamespace(regions=[fz], buildings=[])
        t23 = TaskFunctionZone.__new__(TaskFunctionZone)
        t23.bridge = bridge_stub
        t23.traffic_map = tmap
        t23.planner = CampusPlanner2D([], resolution=0.80, inflate_m=1.65, soft_buffer_m=0.8)
        t23._snap_static_obs = []
        t23._known_blockers = [(9.3, -13.0)]
        t23._spot_recover_count = 1
        t23._nbv_plan_map = {}
        obs_c = SimpleNamespace(ego=SimpleNamespace(x=8.9, y=-8.7, yaw=-0.5 * math.pi, speed=0.0))
        ok_c = t23._plan_closeup_for_xy(obs_c, 1, 12.1, -18.2)
        self.assertTrue(ok_c)
        min_blk_d = min(math.hypot(px - 9.3, py - (-13.0)) for px, py in t23._detour_path)
        self.assertGreaterEqual(min_blk_d, 3.5)

    def test_214026_closeup_planner_never_stalls_main_thread_and_rev_settles(self) -> None:
        """复现 214026.csv f=2228 (4.20s 主线程冻结致撞车)：无围栏开放场地被障碍包围的目标补拍规划必须 <120ms 快速返回，绝不 50000 节点洪泛冻结控制循环！"""
        import time

        norm = StaticBox2D("16606", "norm", "NORMAL_PARKING", 26.2, 0.0, 0.0, 0.0, 30.0, 6.0)
        rest = StaticBox2D("16846", "rest", "RESTRICTED_PARKING", 26.2, 21.9, 0.0, 0.0, 30.0, 30.0)
        t22 = TaskIllegalParking.__new__(TaskIllegalParking)
        t22.bridge = SimpleNamespace(regions=[norm, rest], buildings=[])
        t22._primary_restricted = rest
        t22.traffic_map = DynamicTrafficMap()
        t22.planner = CampusPlanner2D([norm], resolution=0.80, inflate_m=1.70, soft_buffer_m=0.8)
        # 在目标 (32.7, 20.9) 四周密布阻挡盒，模拟 214026.csv f=2228 全候选死角包围场景
        ring_blks = [
            (32.7 + 4.0 * math.cos(k * math.pi / 4.0), 20.9 + 4.0 * math.sin(k * math.pi / 4.0))
            for k in range(8)
        ]
        t22._snap_static_obs = [
            StaticBox2D(f"c{i}", f"c{i}", "VIS_CAR", bx, by, 0.0, 0.0, 4.8, 4.8)
            for i, (bx, by) in enumerate(ring_blks)
        ]
        t22._known_blockers = list(ring_blks)
        t22._spot_recover_count = 2
        t22._nbv_plan_map = {}
        obs_trapped = SimpleNamespace(ego=SimpleNamespace(x=40.5, y=18.1, yaw=-1.86, speed=1.0))
        t0 = time.perf_counter()
        ok = t22._plan_closeup_for_xy(obs_trapped, 11, 32.7, 20.9)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.assertFalse(ok)
        self.assertLess(dt_ms, 120.0, f"closeup planning took {dt_ms:.1f}ms (must be <120ms to prevent control freeze!)")


if __name__ == "__main__":
    unittest.main()
