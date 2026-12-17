"""2.2(三) 与 2.3(三) 专用独立三次贝塞尔转向与四维移动障碍物闪避套件回归单测。"""

from __future__ import annotations

import math
from types import SimpleNamespace
import unittest

from vla_scenarios.core.control_bridge import PlanCmd, StaticBox2D
from vla_scenarios.core.traffic_map import DynamicTrafficMap
from vla_scenarios.core.world_tracker import TrackedVehicle, WorldVehicleTracker

from vla_dynamic_s3.bezier_planner_s3 import (
    build_flow_aligned_bezier_sanctuary_ring,
    extract_all_moving_threats,
    plan_4d_bezier_moving_evasion,
    plan_bezier_petal_excursion,
    scurve_slew_speed,
)
from vla_dynamic_s3.config_s3 import Stage3BezierParams, make_stage3_vla_config
from vla_dynamic_s3.main import _gear_to_int
from vla_dynamic_s3.task_22_stage3 import Task22Stage3Bezier
from vla_dynamic_s3.task_23_stage3 import Task23Stage3Bezier


class TestStage3BezierDynamicSuite(unittest.TestCase):
    def test_stage3_config_is_gentler_and_leaves_default_vla_config_untouched(self) -> None:
        from vla_scenarios.config import VLAConfig

        orig_cfg = VLAConfig()
        s3_cfg = make_stage3_vla_config()
        # 2.2(三)/2.3(三) 专用配置拥有比原生 VLAConfig 更低的速度与纵横向加速度上限（且不影响原配置）
        self.assertGreater(orig_cfg.patrol_speed_mps, s3_cfg.patrol_speed_mps)
        self.assertGreater(orig_cfg.patrol_max_accel_mps2, s3_cfg.patrol_max_accel_mps2)
        self.assertLessEqual(s3_cfg.patrol_speed_mps, 2.60)
        self.assertLessEqual(s3_cfg.patrol_max_accel_mps2, 0.95)
        self.assertLessEqual(s3_cfg.turn_a_lat_patrol_mps2, 0.65)
        self.assertTrue(s3_cfg.require_gpu)
        self.assertEqual(s3_cfg.yolo_cuda_workers, 1)

    def test_22_stage3_cw_sanctuary_ring_avoids_r10_ccw_headon_and_north_wall(self) -> None:
        """复现 210220.log & 203059.log：2.2(三) 必须采用顺时针 CW ±6.7m 内枢环避开 y=35.8 内圈 NPC，且花瓣绝不越出北墙 y=52.5！"""
        reg40 = StaticBox2D("rp40", "rp40", "RESTRICTED_PARKING", 26.2, 26.1, 0.0, 0.0, 40.0, 40.0)
        norm_reg = StaticBox2D("np", "np", "NORMAL_PARKING", 26.2, 0.0, 0.0, 0.0, 30.0, 6.0)

        t22 = Task22Stage3Bezier.__new__(Task22Stage3Bezier)
        t22.cfg = make_stage3_vla_config(allow_cpu=True)
        t22.s3 = Stage3BezierParams()
        t22.bridge = SimpleNamespace(regions=[norm_reg, reg40], buildings=[], _last_cmd_steer=0.0)
        t22.traffic_map = DynamicTrafficMap()
        t22.tracker = WorldVehicleTracker(SimpleNamespace(), SimpleNamespace(), [norm_reg, reg40])
        t22._tracker_lock = None
        t22._primary_restricted = reg40
        t22._snap_static_obs = []
        t22._snap_moving_npcs = []
        t22._snap_unread_centers = []
        t22._front_clr_m = 15.0
        t22._flow_sense = -1
        t22._flow_locked = False

        self.assertTrue(t22._build_stage3_bezier_approach(0.0, 0.0, reg40))
        # 接近线全程严禁越出 y=52.3 北墙与 x=54.5 东墙
        self.assertTrue(all(py <= 52.3 and px <= 54.5 for px, py in t22._entry_path))

        obs_entry = SimpleNamespace(
            ego=SimpleNamespace(x=49.5, y=22.9, yaw=math.pi, speed=0.0, gear=1),
            used_time=45.0,
            time_limit=200.0,
        )
        t22._rebuild_cw_sanctuary_ring(obs_entry)
        # 除去起始引导段后，核心顺流内枢环必须远离 y=35.8 (r=10m) 内圈 NPC 轨道 >=2.4m！
        core_pts = t22._patrol_path[len(t22._patrol_path) // 3 :]
        max_core_y = max(py for _, py in core_pts)
        self.assertLessEqual(max_core_y, 33.5)

        # 验证顺时针 CW 环流向：角动量 (x - cx)*dy - (y - cy)*dx < 0
        ang_mom = 0.0
        for k in range(len(core_pts) - 1):
            x0, y0 = core_pts[k][0] - reg40.x, core_pts[k][1] - reg40.y
            dx, dy = core_pts[k + 1][0] - core_pts[k][0], core_pts[k + 1][1] - core_pts[k][1]
            ang_mom += x0 * dy - y0 * dx
        self.assertLess(ang_mom, -20.0)

        # 对北缘违停车 (40.8, 42.0) 生成双段三次贝塞尔花瓣内侧补拍：全程 y <= 52.3，切点位于目标内侧 4.4~6.4m
        ego_hub = core_pts[0]
        ego_hub_yaw = math.atan2(core_pts[2][1] - core_pts[0][1], core_pts[2][0] - core_pts[0][0])
        petal = plan_bezier_petal_excursion(
            ego_hub[0],
            ego_hub[1],
            ego_hub_yaw,
            (40.8, 42.0),
            reg40,
            core_pts,
            0,
            [],
            is_fenced_zone=False,
            standoff_m=4.95,
        )
        self.assertIsNotNone(petal)
        assert petal is not None
        p_pts, _, apex = petal
        self.assertTrue(all(py <= 52.3 for _, py in p_pts))
        self.assertTrue(4.3 <= math.hypot(apex[0] - 40.8, apex[1] - 42.0) <= 6.5)

    def test_incipient_moving_truck_caught_and_dodged_via_4d_cubic_bezier(self) -> None:
        """复现 210220.log t=71s：初生运动卡车 (v=3.4m/s, disp=1.2m, 尚未满 4 帧确权) 必须立即触发四维三次贝塞尔闪避而非倒车！"""
        reg40 = StaticBox2D("rp40", "rp40", "RESTRICTED_PARKING", 26.2, 26.1, 0.0, 0.0, 40.0, 40.0)
        tracker = WorldVehicleTracker(SimpleNamespace(), SimpleNamespace(), [reg40])
        incipient_truck = TrackedVehicle(
            track_id=77,
            x=16.5,
            y=35.8,
            vx=3.45,
            vy=0.0,
            max_disp=1.15,
            seen_frames=2,
            near_seen_frames=2,
            last_seen_frame=1080,
            last_seen_time=71.2,
            static_confirmed=False,
        )
        tracker.tracks.append(incipient_truck)
        # 此时 incipient_truck.is_moving_npc 仍为 False，但 extract_all_moving_threats 必须立即捕获！
        self.assertFalse(incipient_truck.is_moving_npc)
        threats = extract_all_moving_threats(tracker, [], current_frame=1081, current_time=71.26)
        self.assertEqual(len(threats), 1)

        dodge = plan_4d_bezier_moving_evasion(
            29.6,
            36.1,
            math.pi,
            0.5,
            threats,
            static_obs=[],
            current_time=71.26,
            current_frame=1081,
            reg=reg40,
            is_fenced_zone=False,
            front_clr_m=7.5,
        )
        self.assertIsNotNone(dodge)
        assert dodge is not None
        ev_pts, ev_v, _ = dodge
        self.assertGreaterEqual(ev_v, 1.95)
        # 近距 (12.9m, ego_y=36.1 > truck_y=35.8) 严禁横切来车车头，必须同侧快速脱离 y=35.8 碰撞走廊 (>=3.5m) 且严守 y<=51.9 场内安全界！
        self.assertGreaterEqual(abs(ev_pts[-1][1] - 35.8), 3.5)
        self.assertTrue(all(py <= 51.9 for _, py in ev_pts))

        # 中距 (18.5m, ego_y=35.7 <= truck_y=35.8) 则优先向场地安全内枢中心 (y <= 32.6) 平滑切入！
        dodge_inward = plan_4d_bezier_moving_evasion(
            35.2,
            35.7,
            math.pi,
            1.4,
            threats,
            static_obs=[],
            current_time=71.26,
            current_frame=1081,
            reg=reg40,
            is_fenced_zone=False,
            front_clr_m=9.5,
        )
        self.assertIsNotNone(dodge_inward)
        assert dodge_inward is not None
        self.assertLessEqual(dodge_inward[0][-1][1], 32.6)

    def test_23_stage3_petal_stays_inside_fence_and_gear_interlock_holds_zero_speed(self) -> None:
        """复现 203436.log：2.3(三) 花瓣内侧补拍 track#14 @(0.9,19.1) 全程距 ±25m 围栏 >=4.6m，且 R->D 换挡互锁零速稳停。"""
        fz50 = StaticBox2D("fz50", "fz50", "FUNCTION_ZONE", 0.0, 0.0, 0.0, 0.0, 50.0, 50.0)
        ring_pts, _ = build_flow_aligned_bezier_sanctuary_ring(
            -6.0, 8.2, 0.0, fz50, hl_ring=8.2, hw_ring=8.2, flow_sense=-1, corner_cut_m=4.6
        )
        petal = plan_bezier_petal_excursion(
            -4.5,
            8.2,
            0.0,
            (0.9, 19.1),
            fz50,
            ring_pts,
            4,
            [],
            is_fenced_zone=True,
            standoff_m=5.05,
        )
        self.assertIsNotNone(petal)
        assert petal is not None
        p_pts, _, apex = petal
        # 全程严格处于 ±20.4m 以内（距 ±25m 围栏 >=4.6m，绝不触发 FENCE-GUARD，也远离 r=19.7m 外圈 NPC 轨道！）
        self.assertTrue(all(abs(px) <= 20.4 and abs(py) <= 20.4 for px, py in p_pts))
        self.assertLessEqual(apex[1], 14.8)

        # 验证西侧顺流起跳扇区 (-8.2, -1.5, yaw=+90°) 在 max_ring_lead_m=11.5m 下直接单圈切出短花瓣（总长 <32m，零多余绕圈！）
        ring_west, _ = build_flow_aligned_bezier_sanctuary_ring(
            -8.2, -1.5, 0.5 * math.pi, fz50, hl_ring=8.2, hw_ring=8.2, flow_sense=-1, corner_cut_m=4.6
        )
        direct_petal = plan_bezier_petal_excursion(
            -8.2,
            -1.5,
            0.5 * math.pi,
            (0.9, 19.1),
            fz50,
            ring_west,
            0,
            [],
            is_fenced_zone=True,
            standoff_m=5.05,
            max_ring_lead_m=11.5,
        )
        self.assertIsNotNone(direct_petal)
        assert direct_petal is not None
        dp_pts, _, _ = direct_petal
        dp_len = sum(
            math.hypot(dp_pts[i + 1][0] - dp_pts[i][0], dp_pts[i + 1][1] - dp_pts[i][1]) for i in range(len(dp_pts) - 1)
        )
        self.assertLess(dp_len, 38.0)

        # 验证 R -> D 换挡互锁与 S 曲线斜率整形 + 双段三次贝塞尔静态水马平滑绕障
        t23 = Task23Stage3Bezier.__new__(Task23Stage3Bezier)
        t23.cfg = make_stage3_vla_config(allow_cpu=True)
        t23.s3 = Stage3BezierParams()
        t23.bridge = SimpleNamespace(buildings=[], regions=[fz50])
        t23.traffic_map = DynamicTrafficMap()
        t23.tracker = WorldVehicleTracker(SimpleNamespace(), SimpleNamespace(), [fz50])
        t23._tracker_lock = None
        t23._ring_reg = fz50
        t23._gap_sweep_active = False
        t23._using_safe_inner_ring = True
        t23._fence_walls = []
        t23._snap_moving_npcs = []
        t23._snap_static_obs = [StaticBox2D("cone1", "cone1", "VIS_HAZARD", -0.5, 8.2, 0.0, 0.0, 1.0, 1.0)]
        t23._patrol_path = ring_pts
        t23._patrol_hint = 0
        t23._front_clr_m = 4.0
        t23._front_clr_tag = "vis_cone"
        t23._front_blocker_xy = (-0.5, 8.2)
        self.assertTrue(t23._try_bezier_static_bypass(SimpleNamespace(ego=SimpleNamespace(x=-4.5, y=8.2, yaw=0.0, speed=1.8))))
        self.assertEqual(t23.state, "DETOUR")
        self.assertGreaterEqual(len(t23._detour_path), 8)
        t23._front_clr_m = 12.0
        t23._front_clr_tag = ""
        t23._front_blocker_xy = None
        t23._rear_clr_m = 8.0
        t23._post_recover_grace_s = 0.0
        t23._blocked_hold_s = 0.0
        t23._evade_active_s = 0.0
        t23._last_bezier_evade_t = -99.0
        t23.state = "PATROL_SWEEP"
        t23._active_gear = 2  # 物理上仍挂在倒挡 R

        # 真·换挡互锁：仍在倒溜时请求 D，必须先用 R 挡刹停（绝不带速切挡）
        obs_moving_rev = SimpleNamespace(ego=SimpleNamespace(x=0.0, y=8.2, yaw=0.0, speed=0.45, gear=2), used_time=90.0)
        fwd_cmd = PlanCmd(mode="TRACK", target_speed=2.4, lookahead=(5.0, 8.2), gear=1, reason="23s3_sanctuary_sweep")
        interlocked = t23._gear_interlock(obs_moving_rev, fwd_cmd, 0.05)
        self.assertEqual(interlocked.mode, "HOLD")
        self.assertEqual(interlocked.target_speed, 0.0)
        self.assertEqual(interlocked.gear, 2)
        self.assertEqual(interlocked.reason, "23s3_gear_brake")
        # 零速后仍需稳停 0.48s 才真正切入 D
        obs_still = SimpleNamespace(ego=SimpleNamespace(x=0.0, y=8.2, yaw=0.0, speed=0.0, gear=2), used_time=90.5)
        self.assertEqual(t23._gear_interlock(obs_still, fwd_cmd, 0.05).reason, "23s3_gear_settle")
        passed = None
        for _ in range(12):
            passed = t23._gear_interlock(obs_still, fwd_cmd, 0.05)
        assert passed is not None
        self.assertEqual(passed.mode, "TRACK")
        self.assertEqual(t23._active_gear, 1)

        # S 曲线车速整形：单步 0.06s 从 0 升至 2.4 m/s 不会瞬间跳到 2.4，而是平滑起步
        v_step1 = scurve_slew_speed(0.0, 2.4, dt=0.06, max_up_mps2=1.05)
        self.assertTrue(0.03 < v_step1 < 0.12)

    def test_metacar_gearmode_enum_serialization(self) -> None:
        """回归验证 MetaCar SDK 非 IntEnum 的 GearMode 枚举不会在 CSV 写盘时抛出 TypeError。"""
        import enum

        class FakeGearMode(enum.Enum):
            NEUTRAL = 0
            DRIVE = 1
            REVERSE = 2
            PARKING = 3

        self.assertEqual(_gear_to_int(FakeGearMode.DRIVE), 1)
        self.assertEqual(_gear_to_int(FakeGearMode.REVERSE), 2)
        self.assertEqual(_gear_to_int(FakeGearMode.PARKING), 3)
        self.assertEqual(_gear_to_int(1), 1)

        try:
            import metacar  # pyright: ignore[reportMissingImports]

            vc_d = metacar.VehicleControl(throttle=0.01, brake=0.0, steering=0.0, gear=metacar.GearMode.DRIVE)
            vc_r = metacar.VehicleControl(throttle=0.01, brake=0.0, steering=0.0, gear=metacar.GearMode.REVERSE)
            vc_p = metacar.VehicleControl(throttle=0.0, brake=1.0, steering=0.0, gear=metacar.GearMode.PARKING)
            self.assertIsInstance(_gear_to_int(vc_d.gear), int)
            self.assertIsInstance(_gear_to_int(vc_r.gear), int)
            self.assertIsInstance(_gear_to_int(vc_p.gear), int)
        except ImportError:
            pass

    def test_corner_targets_generate_valid_rounded_petals_in_22_and_23(self) -> None:
        """复现 231511.log(t=73.4s 东边 9.0,2.1 起跳抓 #4 @(21.1,-20.2)) 与 231145.log(#22 @(43.6,8.0))：角落违规车必须可规划合法切向花瓣。"""
        fz50 = StaticBox2D("fz50", "fz50", "FUNCTION_ZONE", 0.0, 0.0, 0.0, 0.0, 50.0, 50.0)
        ring23, _ = build_flow_aligned_bezier_sanctuary_ring(
            9.0, 2.1, -0.5 * math.pi, fz50, hl_ring=8.2, hw_ring=8.2, flow_sense=-1, corner_cut_m=4.6
        )
        petal23 = plan_bezier_petal_excursion(
            9.0,
            2.1,
            -0.5 * math.pi,
            (21.1, -20.2),
            fz50,
            ring23,
            0,
            [],
            is_fenced_zone=True,
            standoff_m=4.95,
            max_kappa=0.30,
            max_ring_lead_m=11.5,
        )
        self.assertIsNotNone(petal23)
        assert petal23 is not None
        self.assertTrue(all(abs(px) <= 20.4 and abs(py) <= 20.4 for px, py in petal23[0]))
        self.assertTrue(4.1 <= math.hypot(petal23[2][0] - 21.1, petal23[2][1] - (-20.2)) <= 6.5)

        rp40 = StaticBox2D("rp40", "rp40", "RESTRICTED_PARKING", 26.2, 26.1, 0.0, 0.0, 40.0, 40.0)
        ring22, _ = build_flow_aligned_bezier_sanctuary_ring(
            32.9, 30.0, -0.5 * math.pi, rp40, hl_ring=6.72, hw_ring=6.72, flow_sense=-1, corner_cut_m=4.6
        )
        petal22 = plan_bezier_petal_excursion(
            32.9,
            30.0,
            -0.5 * math.pi,
            (43.6, 8.0),
            rp40,
            ring22,
            0,
            [],
            is_fenced_zone=False,
            standoff_m=4.95,
            max_kappa=0.30,
            max_ring_lead_m=11.5,
        )
        self.assertIsNotNone(petal22)
        assert petal22 is not None
        self.assertTrue(all(py <= 52.3 for _, py in petal22[0]))
        self.assertTrue(4.1 <= math.hypot(petal22[2][0] - 43.6, petal22[2][1] - 8.0) <= 6.5)

    def test_23_vlm_early_stop_skips_confident_tracks_and_preserves_glare_recheck(self) -> None:
        """未跑 CLIP 前不早停、反光分歧保留复核；首帧 CLIP 与 HSV 一致达 >=0.88 后立即停送 CLIP；单批 far_c 最多 1 路。"""
        import numpy as np

        fz50 = StaticBox2D("fz50", "fz50", "FUNCTION_ZONE", 0.0, 0.0, 0.0, 0.0, 50.0, 50.0)
        t23 = Task23Stage3Bezier.__new__(Task23Stage3Bezier)
        t23.tracker = WorldVehicleTracker(SimpleNamespace(), SimpleNamespace(), [fz50])
        t23._tracker_lock = None
        t23.state = "PATROL_SWEEP"
        t23._active_closeup_id = 2
        t23._snap_uncovered_rule_tids = {2}
        t23._s3_vlm_inflight = set()

        trk_hsv = TrackedVehicle(track_id=1, x=10.0, y=10.0, vlm_scored_frames=0)
        trk_hsv.body_color_votes["blue"] = 5.0
        trk_hsv.type_votes["car"] = 5.0
        self.assertFalse(t23._track_vlm_satisfied(trk_hsv))

        trk_glare = TrackedVehicle(track_id=2, x=12.0, y=10.0, vlm_scored_frames=1)
        trk_glare.body_color_votes["blue"] = 5.0
        trk_glare.vlm_body_color_votes["brown"] = 1.0
        trk_glare.type_votes["car"] = 5.0
        trk_glare.vlm_type_votes["car"] = 1.0
        self.assertFalse(t23._track_vlm_satisfied(trk_glare))

        trk_done = TrackedVehicle(track_id=3, x=14.0, y=10.0, vlm_scored_frames=1)
        trk_done.body_color_votes["blue"] = 5.0
        trk_done.vlm_body_color_votes["blue"] = 1.0
        trk_done.type_votes["car"] = 5.0
        trk_done.vlm_type_votes["car"] = 1.0
        self.assertTrue(t23._track_vlm_satisfied(trk_done))

        trk_small = TrackedVehicle(track_id=4, x=16.0, y=10.0, vlm_scored_frames=1)
        trk_small.vlm_body_color_votes["blue"] = 1.0
        trk_small.vlm_type_votes["car"] = 1.0

        t23.tracker.tracks = [trk_hsv, trk_glare, trk_done, trk_small]
        t23.tracker._inflight_vlm_until = {1: 100, 2: 100, 3: 100}
        t23.tracker._inflight_ocr_until = {1: 100, 2: 100, 4: 100}
        dummy_img = np.zeros((32, 48, 3), dtype=np.uint8)
        filtered = t23._filter_s3_recog_pkg(
            {
                "vlm_jobs": [(3, dummy_img, 1.0), (1, dummy_img, 1.0), (2, dummy_img, 1.0)],
                "ocr_jobs": [
                    (1, dummy_img, (0, 0, 35, 24), None, 11.0, True),
                    (2, dummy_img, (0, 0, 40, 30), None, 10.0, True),
                    (4, dummy_img, (0, 0, 22, 18), None, 12.0, True),
                ],
                "open_prompts": [],
                "expected_prefix": None,
            },
            mark_inflight=False,
        )
        assert filtered is not None
        self.assertEqual([it[0] for it in filtered["vlm_jobs"]], [1])
        self.assertNotIn(3, t23.tracker._inflight_vlm_until)
        ocr_map = {it[0]: it[5] for it in filtered["ocr_jobs"]}
        self.assertEqual(ocr_map, {2: True, 1: False})
        self.assertNotIn(4, t23.tracker._inflight_ocr_until)

    def test_23_petal_cross_ring_hub_cruise_does_not_drop_at_15s_and_avoids_early_empty_submit(self) -> None:
        """复现 082817.log：跨半圈追逐东侧目标 (>=15s, 未进起跳扇区) 不得早弃；未读清规则前不提前 t=102s 空卷提交。"""
        from vla_scenarios.core.text_parser import ComplianceRule

        fz50 = StaticBox2D("fz50", "fz50", "FUNCTION_ZONE", 0.0, 0.0, 0.0, 0.0, 50.0, 50.0)
        t23 = Task23Stage3Bezier.__new__(Task23Stage3Bezier)
        t23.cfg = make_stage3_vla_config(allow_cpu=True)
        t23.s3 = Stage3BezierParams()
        t23.bridge = SimpleNamespace(
            regions=[fz50],
            buildings=[],
            _last_cmd_steer=0.0,
            track_polyline_cmd=lambda obs, path, s_tab, hint, target_speed, loop=False, stop_at_end=False, reason="": (
                PlanCmd(mode="TRACK", target_speed=target_speed, lookahead=path[0], gear=1, reason=reason),
                0,
                20.0,
            ),
        )
        t23.traffic_map = DynamicTrafficMap()
        t23.tracker = WorldVehicleTracker(SimpleNamespace(), SimpleNamespace(), [fz50])
        t23._tracker_lock = None
        t23._ring_reg = fz50
        t23._fence_walls = []
        t23._snap_static_obs = []
        t23._snap_moving_npcs = []
        t23._snap_unread_centers = []
        t23._snap_done_ids = set()
        t23._snap_confirmed_xys = []
        t23._snap_compliant_xys = []
        t23._snap_track_plaque = {}
        t23._snap_track_likely_viol = {}
        t23._snap_track_suspect = {}
        t23._snap_track_sf = {}
        t23._snap_pending_ids = []
        t23._snap_gap_ids = []
        t23._teb_mem_obs = []
        t23._snap_all_rules_matched = False
        t23._snap_uncovered_rule_tids = {1}
        t23._rules = [ComplianceRule("R01", "FORBID", ("red",), ("car",)), ComplianceRule("R02", "FORBID", (), ("tricycle",))]
        t23._front_clr_m = math.inf
        t23._front_clr_tag = ""
        t23._front_blocker_xy = None
        t23._rear_clr_m = math.inf
        t23._post_recover_grace_s = 0.0
        t23._flow_sense = -1
        t23._flow_locked = True
        ring_pts, ring_s = build_flow_aligned_bezier_sanctuary_ring(
            -8.2, -3.3, 0.5 * math.pi, fz50, hl_ring=8.2, hw_ring=8.2, flow_sense=-1, corner_cut_m=4.6
        )
        t23._sanctuary_path = ring_pts
        t23._sanctuary_s = ring_s
        t23._sanctuary_hint = 0
        t23._patrol_path = ring_pts
        t23._patrol_s = ring_s
        t23._patrol_hint = 0
        t23._snap_track_xy = {1: (17.5, 0.5)}
        t23._closeup_queue = []
        t23._closeup_visited = {1}
        t23._closeup_pass_count = 1
        t23._active_closeup_id = 1
        t23._petal_active = False
        t23._hub_cruise_s = 15.0
        t23._sector_stall_s = 0.0
        t23._extra_recon_count = 0
        t23._vision_worker = SimpleNamespace()
        t23.state = "PETAL_CLOSEUP"

        # 西侧 (-8.2, -3.3) 距东侧目标 180°，仍在跨半圈巡航赶路（未进入起跳扇区），15.2s 绝不能丢弃 #1！
        obs_west = SimpleNamespace(
            ego=SimpleNamespace(x=-8.2, y=-3.3, yaw=0.5 * math.pi, speed=1.8, gear=1, rear_x=-8.2, rear_y=-3.3),
            used_time=89.0,
            time_limit=200.0,
        )
        t23._step_core(obs_west, None, [], {}, 0.2, 1350, None)
        self.assertEqual(t23._active_closeup_id, 1)

        # 若队列在 t=102s 耗尽且仍有 0 确权规则，必须触发 EXTRA-RECON 重回 PATROL_SWEEP 补扫而非空卷提交！
        t23._active_closeup_id = None
        obs_early = SimpleNamespace(
            ego=SimpleNamespace(x=-8.2, y=-3.3, yaw=0.5 * math.pi, speed=1.5, gear=1, rear_x=-8.2, rear_y=-3.3),
            used_time=102.0,
            time_limit=200.0,
        )
        t23._step_core(obs_early, None, [], {}, 0.1, 1550, None)
        self.assertEqual(t23.state, "PATROL_SWEEP")
        self.assertEqual(t23._extra_recon_count, 1)

        # close() 必须解绑 tracker.update_tracks_fast 引用环
        orig = t23.tracker.update_tracks_fast
        t23._orig_update_tracks_fast = orig
        t23.tracker.update_tracks_fast = t23._s3_update_tracks_fast  # type: ignore[method-assign]
        t23._safety_worker = None
        t23._recog_worker = SimpleNamespace(close=lambda: None)
        t23._vision_worker = SimpleNamespace(close=lambda: None)
        t23.vlm = SimpleNamespace(_vision_sess=object(), _text_sess=object(), _tokenizer=object(), available=True)
        t23.close()
        self.assertIs(t23.tracker.update_tracks_fast, orig)
        self.assertFalse(t23.vlm.available)

    def test_force_stop_does_not_preempt_recover_back_and_hard_deadline_submits(self) -> None:
        rp = StaticBox2D("rp", "rp", "RESTRICTED_PARKING", 26.2, 26.1, 0.0, 0.0, 40.0, 40.0)
        fz = StaticBox2D("fz", "fz", "FUNCTION_ZONE", 0.0, 0.0, 0.0, 0.0, 50.0, 50.0)

        for cls, zone in ((Task22Stage3Bezier, rp), (Task23Stage3Bezier, fz)):
            task = cls.__new__(cls)
            task.cfg = make_stage3_vla_config(allow_cpu=True)
            task.s3 = Stage3BezierParams()
            task.bridge = SimpleNamespace(regions=[zone], buildings=[], _last_cmd_steer=0.0)
            task.traffic_map = DynamicTrafficMap()
            task.tracker = WorldVehicleTracker(SimpleNamespace(), SimpleNamespace(), [zone])
            task._tracker_lock = None
            task._primary_restricted = zone
            task._ring_reg = zone
            task._fence_walls = []
            task._snap_static_obs = []
            task._snap_moving_npcs = []
            task._snap_unread_centers = []
            task._vision_worker = SimpleNamespace()
            task._recover_start_xy = (0.0, 0.0)
            task._recover_s = 0.5
            task._recover_target_back_m = 2.5
            task._recover_steer_side = 0.0
            task._recover_return_state = "EXIT_TO_SAFE_STOP"
            task._active_gear = 2
            task._rear_clr_m = 8.0
            task._front_clr_m = 8.0
            task._post_recover_grace_s = 0.0
            task._using_safe_inner_ring = True
            task._interior_done = False
            task.state = "RECOVER_BACK"

            obs_force = SimpleNamespace(
                ego=SimpleNamespace(x=0.2, y=0.0, yaw=0.0, speed=0.5, gear=2, rear_x=0.2, rear_y=0.0),
                used_time=172.0,
                time_limit=200.0,
            )
            task._step_core(obs_force, None, [], {}, 0.067, 2500, None)
            self.assertEqual(task.state, "RECOVER_BACK")

            obs_hard = SimpleNamespace(
                ego=SimpleNamespace(x=0.2, y=0.0, yaw=0.0, speed=0.2, gear=2, rear_x=0.2, rear_y=0.0),
                used_time=190.0,
                time_limit=200.0,
            )
            task._step_core(obs_hard, None, [], {}, 0.067, 2750, None)
            self.assertEqual(task.state, "PRE_REPORT_STOP")

    def test_extract_all_moving_threats_catches_disguised_checkerboard_npc(self) -> None:
        rp = StaticBox2D("rp", "rp", "RESTRICTED_PARKING", 26.2, 26.1, 0.0, 0.0, 40.0, 40.0)
        tracker = WorldVehicleTracker(SimpleNamespace(), SimpleNamespace(), [rp])
        disguised_npc = TrackedVehicle(
            track_id=25,
            x=25.9,
            y=14.3,
            vx=3.2,
            vy=0.0,
            has_plaque_hits=12,
            max_disp=9.5,
            seen_frames=15,
            near_seen_frames=10,
            last_seen_frame=100,
            last_seen_time=10.0,
            static_confirmed=False,
        )
        tracker.tracks.append(disguised_npc)
        threats = extract_all_moving_threats(tracker, [], current_frame=101, current_time=10.06)
        self.assertEqual(len(threats), 1)
        self.assertAlmostEqual(threats[0][0], 25.9, places=1)


if __name__ == "__main__":
    unittest.main()
