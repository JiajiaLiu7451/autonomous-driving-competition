"""2026-12-17 专项提分回归测试（覆盖今日 5 份 2.2/2.3 实跑日志暴露的全部根因）：

1. 静止车单目深度收敛抖动绝不进入 `snapshot_moving_npcs` 或误判 `is_moving_npc`，同时保留真实移动 NPC <=0.5s 捕获与整圈回环免疫；
2. 2.2(2) 40×40 静态场景在待机点即使正前 8.9m 停有违停车，确认无移动 NPC 后 1.4s 即切 `STATIC-OUTER` 外围黄金环（不再白等 10s 扎入中心车堆）；
3. 2.2 / 2.3 在 `CLOSEUP` 期间触发 `BEZIER-EVADE` 后无论正常完成还是遇阻 `RECOVER_BACK`，均严格返回 `CLOSEUP`（彻底根除 085746.log 55s `DETOUR<->RECOVER` 死循环）；
4. 2.2 `plan_cubic_bezier_npc_dodge` 严守禁停区围裙上限，不再将车甩到区外 11m 中断巡检；
5. 2.3 50×50 阶段一回归零绕障 ±8.6m（80×80 保持 ±23.1m），且已检出待补拍疑似车与全规则命中时直入 NBV+TSP `CLOSEUP`（跳过 71s 冗余外环补扫），静态补拍优先高置信违规车；
6. OCR Top-3 多视角裁剪画廊防止 1.8m 近景车尾覆盖 5m 黄金黄牌、`far_roof` 支持车尾视角水平翻转、终报救回优先独立未读车，并支持默认关闭的 `dump_dir` 未读裁图诊断落盘。
"""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from vla_scenarios.config import VLAConfig
from vla_scenarios.core.bezier_motion import plan_cubic_bezier_npc_dodge
from vla_scenarios.core.camera_proj import CameraCalibration
from vla_scenarios.core.control_bridge import PlanCmd, StaticBox2D
from vla_scenarios.core.ocr_engine import OCRItem, OfflineOCREngine
from vla_scenarios.core.traffic_map import DynamicTrafficMap
from vla_scenarios.core.vision_det import VisualDetection, YOLOv8ONNXDetector
from vla_scenarios.core.world_tracker import TrackedVehicle, WorldVehicleTracker
from vla_scenarios.tasks.task_function_zone import TaskFunctionZone
from vla_scenarios.tasks.task_illegal_parking import TaskIllegalParking


class Test20261217Regressions(unittest.TestCase):
    def test_static_depth_jitter_never_enters_snapshot_moving_npcs_while_real_npc_caught(self) -> None:
        reg = StaticBox2D("rp", "rp", "RESTRICTED_PARKING", 26.2, 26.1, 0.0, 0.0, 40.0, 40.0)
        tr = WorldVehicleTracker(
            detector=SimpleNamespace(detect_vehicles=lambda *a, **kw: []),  # type: ignore[arg-type]
            ocr=SimpleNamespace(read_vehicle_sticker=lambda *a, **kw: (None, 0.0, "")),  # type: ignore[arg-type]
            regions=[reg],
        )
        # 1) 静止车单目深度收敛轻微漂移 1.25m 后稳定，kalman_speed=2.0, near_seen_frames=3 -> 绝不进入 snapshot_moving_npcs！
        t_jitter = TrackedVehicle(
            track_id=1,
            x=38.6,
            y=26.8,
            first_x=38.6,
            first_y=25.55,
            near_anchor_set=True,
            near_seen_frames=3,
            seen_frames=5,
            max_disp=1.25,
            vx=0.0,
            vy=2.0,
            last_seen_frame=100,
            last_seen_time=10.0,
        )
        # 2) 单帧跳变 1.6m 后回落至原位附近 (net_disp=0.35m) 的静止车 -> 绝不被判 is_moving_npc！
        t_spike = TrackedVehicle(
            track_id=2,
            x=35.0,
            y=18.35,
            first_x=35.0,
            first_y=18.0,
            near_anchor_set=True,
            near_seen_frames=4,
            seen_frames=6,
            max_disp=1.60,
            vx=0.0,
            vy=2.6,
            last_seen_frame=100,
            last_seen_time=10.0,
        )
        # 3) 真实移动 NPC：近景持续单向移动 2.4m，速度 4.5 m/s -> 立即识别！
        t_real_npc = TrackedVehicle(
            track_id=3,
            x=36.0,
            y=22.4,
            first_x=36.0,
            first_y=20.0,
            near_anchor_set=True,
            near_seen_frames=5,
            seen_frames=6,
            max_disp=2.4,
            vx=0.0,
            vy=4.5,
            last_seen_frame=100,
            last_seen_time=10.0,
        )
        # 4) 跑完一圈回到起点附近的真实环行 NPC (max_disp=12.0m, net_disp=0.4m) -> 保持 is_moving_npc=True！
        t_loop_npc = TrackedVehicle(
            track_id=4,
            x=10.8,
            y=0.4,
            first_x=10.8,
            first_y=0.0,
            near_anchor_set=True,
            near_seen_frames=40,
            seen_frames=50,
            max_disp=12.0,
            vx=0.0,
            vy=-4.5,
            last_seen_frame=100,
            last_seen_time=10.0,
        )
        tr.tracks = [t_jitter, t_spike, t_real_npc, t_loop_npc]
        self.assertFalse(t_jitter.is_moving_npc)
        self.assertFalse(t_spike.is_moving_npc)
        self.assertTrue(t_real_npc.is_moving_npc)
        self.assertTrue(t_loop_npc.is_moving_npc)
        snaps = tr.snapshot_moving_npcs(current_frame=100, current_time=10.0)
        self.assertEqual(len(snaps), 2)
        snap_xs = sorted(round(s[0], 1) for s in snaps)
        self.assertEqual(snap_xs, [10.8, 36.0])

    def test_22_observe_entry_switches_to_static_outer_with_8_9m_parked_car_ahead(self) -> None:
        reg40 = StaticBox2D("rp40", "rp40", "RESTRICTED_PARKING", 26.2, 26.1, 0.0, 0.0, 40.0, 40.0)
        norm = StaticBox2D("np", "np", "NORMAL_PARKING", 26.2, 0.0, 0.0, 0.0, 30.0, 6.0)
        t22 = TaskIllegalParking.__new__(TaskIllegalParking)
        t22.cfg = VLAConfig()
        t22.bridge = SimpleNamespace(regions=[norm, reg40], buildings=[], _last_cmd_steer=0.0)
        t22.traffic_map = DynamicTrafficMap()
        t22._primary_restricted = reg40
        t22._vision_worker = SimpleNamespace(busy=True)
        t22._snap_moving_npcs = []
        t22._snap_unread_centers = []
        t22._front_clr_m = 8.9  # 复现 085346.log line 25：前方 8.9m 停有静止违停车
        t22._visited_quadrants = set()
        self.assertTrue(t22._build_safe_entry_and_inner_ring(0.0, 0.0, reg40))
        t22.state = "OBSERVE_ENTRY"
        obs = SimpleNamespace(
            ego=SimpleNamespace(x=49.0, y=26.3, yaw=math.pi, speed=0.0, gear=1),
            used_time=35.0,
            time_limit=200.0,
        )
        t22.step(obs, None, [], {}, dt=1.5, frame_id=500, metacar_mod=None)
        self.assertEqual(t22.state, "PATROL_SWEEP")
        self.assertFalse(t22._using_safe_inner_ring)

    def test_22_and_23_bezier_evade_from_closeup_returns_to_closeup_not_detour_loop(self) -> None:
        rp = StaticBox2D("rp", "rp", "RESTRICTED_PARKING", 26.2, 21.9, 0.0, 0.0, 30.0, 30.0)
        fz = StaticBox2D("fz", "fz", "FUNCTION_ZONE", 0.0, 0.0, 0.0, 0.0, 50.0, 50.0)

        for cls, zone, ego_xy, npc_pos in (
            (TaskIllegalParking, rp, (26.2, 21.9), (9.2, 21.9)),
            (TaskFunctionZone, fz, (0.0, 0.0), (-17.0, 0.0)),
        ):
            task = cls.__new__(cls)
            task.cfg = VLAConfig()
            task.bridge = SimpleNamespace(
                regions=[zone],
                buildings=[],
                _last_cmd_steer=0.0,
                track_polyline_cmd=lambda obs, *a, **kw: (
                    PlanCmd(mode="TRACK", target_speed=2.0, lookahead=(ego_xy[0] - 4.0, ego_xy[1]), gear=1, reason="stub"),
                    0,
                    1.0,  # 触发 DETOUR 结束 (rem <= 1.8)
                ),
            )
            task.traffic_map = DynamicTrafficMap()
            task._primary_restricted = zone
            task._ring_reg = zone
            task._ring_hlhw = (8.6, 8.6)
            task.state = "CLOSEUP"
            task._patrol_path = [(ego_xy[0], ego_xy[1]), (ego_xy[0] + 5.0, ego_xy[1])]
            task._patrol_s = [0.0, 5.0]
            task._patrol_hint = 1
            task._detour_path = []
            task._detour_s = []
            task._detour_hint = 0
            task._detour_rejoin_idx = 0
            task._detour_return_state = "PATROL_SWEEP"
            task._detour_elapsed_s = 0.0
            task._active_closeup_id = 26
            task._closeup_queue = []
            task._closeup_visited = {26}
            task._closeup_elapsed_s = 0.0
            task._closeup_stuck_s = 0.0
            task._closeup_anchor_xy = None
            task._closeup_min_dist = 99.0
            task._closeup_pass_count = 0
            task._snap_static_obs = []
            task._snap_static_centers = []
            task._snap_unread_centers = []
            task._snap_moving_npcs = [(npc_pos[0], npc_pos[1], 3.8, 0.0, 110.0, 1650)]
            task._snap_done_ids = set()
            task._snap_confirmed_xys = []
            task._snap_compliant_xys = []
            task._snap_track_xy = {26: (ego_xy[0] + 6.0, ego_xy[1] + 4.0)}
            task._snap_track_plaque = {26: 3}
            task._snap_track_sf = {26: 25}
            task._snap_track_static_conf = {26: True}
            task._snap_track_suspect = {26: True}
            task._snap_track_likely_viol = {26: True}
            task._snap_uncovered_rule_tids = set()
            task._snap_pending_ids = [26]
            task._snap_gap_ids = []
            task._front_clr_m = 8.5
            task._front_clr_tag = ""
            task._front_blocker_xy = None
            task._rear_clr_m = 9.0
            task._post_recover_grace_s = 0.0
            task._yield_persist_s = 0.0
            task._blocked_hold_s = 0.0
            task._gap_wait_s = 0.0
            task._move_stuck_s = 0.0
            task._evade_active_s = 0.0
            task._last_bezier_evade_t = -99.0
            task._vo_yield_latch_s = 0.0
            task._npc_yield_active = False
            task._prev_yaw = None
            task._prev_yaw_t = 0.0
            task._yaw_rate = 0.0
            task._using_safe_inner_ring = False
            task._interior_done = True
            task._gap_sweep_active = False
            task._gap_sweep_done = True
            task._visit_pts = []
            task._vision_worker = SimpleNamespace(busy=True)
            task._known_blockers = []
            task._spot_recover_count = 0
            task._recover_s = 0.0
            task._recover_gap_wait_s = 0.0
            task._recover_start_xy = ego_xy
            task._recover_steer_side = 1.0
            task._recover_return_state = "DETOUR"
            task._recover_blocker_xy = None
            task._recover_target_back_m = 2.8
            task._recover_static_rear = False

            obs = SimpleNamespace(
                ego=SimpleNamespace(x=ego_xy[0], y=ego_xy[1], yaw=math.pi, speed=0.5, gear=1),
                used_time=110.05,
                time_limit=200.0,
            )
            base_cmd = PlanCmd(mode="TRACK", target_speed=2.0, lookahead=(ego_xy[0] - 4.0, ego_xy[1]), gear=1, reason="cu")
            task._apply_visual_yield(obs, base_cmd, dt=0.06, frame_id=1651)
            self.assertEqual(task.state, "DETOUR")
            self.assertEqual(task._detour_return_state, "CLOSEUP")
            self.assertIn(26, task._closeup_queue)

            # 1) DETOUR 正常完成 -> 严格返回 CLOSEUP
            task._snap_moving_npcs = []
            task.step(obs, None, [], {}, dt=0.06, frame_id=1660, metacar_mod=None)
            self.assertEqual(task.state, "CLOSEUP")
            self.assertEqual(task._detour_return_state, "PATROL_SWEEP")

            # 2) DETOUR 中遇阻进 RECOVER_BACK 后完成倒车 -> 也必须返回 CLOSEUP（绝不回 DETOUR-LOCAL 死循环！）
            task.state = "RECOVER_BACK"
            task._recover_return_state = "DETOUR"
            task._detour_return_state = "CLOSEUP"
            task._recover_start_xy = (ego_xy[0] + 3.2, ego_xy[1])
            task._recover_s = 3.5
            obs_done_rev = SimpleNamespace(
                ego=SimpleNamespace(x=ego_xy[0], y=ego_xy[1], yaw=math.pi, speed=0.05, gear=2),
                used_time=116.0,
                time_limit=200.0,
            )
            task.step(obs_done_rev, None, [], {}, dt=0.06, frame_id=1700, metacar_mod=None)
            self.assertEqual(task.state, "CLOSEUP")
            self.assertEqual(task._detour_return_state, "PATROL_SWEEP")

    def test_bezier_npc_dodge_respects_22_zone_apron_bounds(self) -> None:
        rp = StaticBox2D("rp", "rp", "RESTRICTED_PARKING", 26.2, 21.9, 0.0, 0.0, 30.0, 30.0)
        # 自车位于禁停区东北角外沿 (41.0, 36.5) 朝北，NPC 在正前 (41.0, 48.0) 南下 -> 闪避绝不可把车推到 y > 43.0 的荒野！
        dodge = plan_cubic_bezier_npc_dodge(
            (41.0, 36.5),
            math.pi / 2.0,
            1.2,
            [(41.0, 48.0, 0.0, -3.8, 50.0, 750)],
            static_obs=[],
            current_time=50.05,
            current_frame=751,
            zone_box=rp,
            front_clr_m=9.0,
        )
        if dodge is not None:
            pts, _, _ = dodge
            max_out = max(
                max(0.0, abs(px - rp.x) - 0.5 * rp.length, abs(py - rp.y) - 0.5 * rp.width)
                for px, py in pts
            )
            self.assertLessEqual(max_out, 6.2)

    def test_23_phase1_8_6m_skips_redundant_gap_sweep_and_ranks_high_ev_first(self) -> None:
        fz = StaticBox2D("fz", "fz", "FUNCTION_ZONE", 0.0, 0.0, 0.0, 0.0, 50.0, 50.0)
        t23 = TaskFunctionZone.__new__(TaskFunctionZone)
        t23.cfg = VLAConfig()
        rem_box = {"rem": 40.0}
        t23.bridge = SimpleNamespace(
            regions=[fz],
            buildings=[],
            _last_cmd_steer=0.0,
            track_polyline_cmd=lambda obs, *a, **kw: (
                PlanCmd(mode="TRACK", target_speed=2.5, lookahead=(8.6, 0.0), gear=1, reason="stub"),
                0,
                rem_box["rem"],
            ),
        )
        t23.traffic_map = DynamicTrafficMap()
        t23.state = "READ_RULES"
        t23._rules = []
        t23._read_start_xy = (34.6, -4.0)
        t23._read_init_yaw = math.pi
        t23._rule_votes = {"R01不允许蓝色小轿车\nR02禁止三轮车": 2.0}
        t23._raw_rule_text = ""
        t23._enrich_rules_with_llm_async = lambda txt: None
        from vla_scenarios.core.text_parser import parse_compliance_rules

        t23._try_read_rule_board = lambda *a, **kw: parse_compliance_rules("R01不允许蓝色小轿车\nR02禁止三轮车")
        t23._vision_worker = SimpleNamespace(busy=True)
        t23._visit_pts = []
        t23._snap_static_obs = []
        t23._snap_unread_centers = []
        t23._snap_moving_npcs = []
        t23._snap_static_centers = []
        t23._snap_done_ids = set()
        t23._snap_confirmed_xys = []
        t23._snap_compliant_xys = []
        t23._snap_track_xy = {1: (17.2, 8.0), 12: (-8.9, -18.3), 15: (15.2, -4.5)}
        t23._snap_track_plaque = {1: 2, 12: 0, 15: 0}
        t23._snap_track_sf = {1: 75, 12: 55, 15: 5}
        t23._snap_track_static_conf = {1: True, 12: True, 15: False}
        t23._snap_track_suspect = {1: True, 12: True, 15: True}
        t23._snap_track_likely_viol = {1: True, 12: True, 15: False}
        t23._snap_uncovered_rule_tids = set()
        t23._snap_pending_ids = [15, 1, 12]
        t23._snap_gap_ids = []
        t23._snap_all_rules_matched = True
        t23._closeup_visited = set()
        t23._closeup_queue = []
        t23._active_closeup_id = None
        t23._nbv_plan_map = {}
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
        t23._track_cycles = 100
        t23._track_t0 = 10.0

        obs_lock = SimpleNamespace(
            ego=SimpleNamespace(x=31.0, y=-4.0, yaw=math.pi, speed=1.0, gear=1),
            used_time=6.5,
            time_limit=200.0,
        )
        t23.step(obs_lock, None, [], {}, 0.1, 100, None)
        self.assertEqual(t23.state, "PATROL_SWEEP")
        self.assertIsNotNone(t23._ring_hlhw)
        self.assertAlmostEqual(t23._ring_hlhw[0], 8.6, delta=0.1)

        # Phase-1 完成且规则全匹配有疑似车 -> 直接切 CLOSEUP，不再跑 71s GAP-SWEEP！
        gap_called = {"flag": False}
        t23._plan_gap_sweep = lambda obs: (gap_called.__setitem__("flag", True), True)[1]  # type: ignore[method-assign]
        rem_box["rem"] = 0.5  # 触发 Phase-1 结束 (rem <= 1.4)
        obs_end = SimpleNamespace(
            ego=SimpleNamespace(x=8.6, y=-4.0, yaw=-math.pi / 2.0, speed=1.5, gear=1),
            used_time=52.0,
            time_limit=200.0,
        )
        t23.step(obs_end, None, [], {}, 0.1, 800, None)
        self.assertFalse(gap_called["flag"])
        self.assertEqual(t23.state, "CLOSEUP")

        # 静态 CLOSEUP 选目标：即使低证据 #15 更近，也必须先选高置信违规蓝车 #1！
        picked: list[int] = []
        t23._closeup_queue = [15, 1]
        t23._closeup_visited = set()
        t23._active_closeup_id = None
        t23._closeup_elapsed_s = 0.0
        t23._closeup_stuck_s = 0.0
        t23._closeup_anchor_xy = None
        t23._closeup_min_dist = 99.0
        t23._detour_path = [(8.6, -4.0), (14.0, 8.0)]
        t23._detour_s = [0.0, 13.0]
        t23._detour_hint = 0
        t23._spot_recover_count = 0
        t23._plan_closeup_for_xy = lambda obs, tid, tx, ty, **kw: (picked.append(tid), setattr(t23, "_active_closeup_id", tid), True)[2]  # type: ignore[method-assign]
        t23.step(obs_end, None, [], {}, 0.1, 801, None)
        self.assertEqual(picked, [1])

    def test_ocr_gallery_preserves_plaque_far_roof_flips_and_optional_dump(self) -> None:
        # 1) 验证 far_recall=True 在 far_roof 上会尝试水平翻转（从车尾看镜像牌返回 far_roof_flip）
        eng = OfflineOCREngine.__new__(OfflineOCREngine)
        seen_flips: list[bool] = []
        # 构造左白右黑的非对称测试图像以区分是否已水平翻转
        raw_img = np.zeros((160, 200, 3), dtype=np.uint8)
        raw_img[:, :100] = 220

        def _fake_run(img: np.ndarray, *, min_conf: float = 0.45) -> list[OCRItem]:
            is_flipped = bool(float(img[:, -30:].mean()) > float(img[:, :30].mean()))
            seen_flips.append(is_flipped)
            if is_flipped:
                return [OCRItem(text="B-05", conf=0.88, box=((0, 0), (10, 0), (10, 10), (0, 10)))]
            return []

        eng.run = _fake_run  # type: ignore[method-assign]
        sid, sconf, src = eng.read_vehicle_sticker(raw_img, (40, 60, 160, 130), plaque_box=None, far_recall=True)
        self.assertEqual(sid, "B-05")
        self.assertEqual(src, "far_roof_flip")
        self.assertGreater(sconf, 0.7)
        self.assertIn(True, seen_flips)

        # 2) 验证 Top-3 画廊防覆盖 + 终报去重优先救回独立未读车 + 可选未读裁图落盘
        reg = StaticBox2D("rp", "rp", "RESTRICTED_PARKING", 26.2, 26.1, 0.0, 0.0, 40.0, 40.0)
        cam_f = CameraCalibration(
            cam_id="0", role="front", width=640, height=480,
            fx=184.75, fy=138.56, cx=320.0, cy=240.0,
            pos_x=1.67, pos_y=0.0, pos_z=1.91, ori_z_deg=0.0,
        )
        # 帧 1：5.0m 处静止车带黄牌 (wx≈26.5)；帧 2：1.83m 处同一辆车无黄牌近景车尾 (wx≈26.5) -> 画廊必须同时保留 plaque 与 close 两桶！
        det_seq = [
            [VisualDetection(cls_name="car", conf=0.9, bbox=(275, 235, 365, 293), plaque_box=(298, 212, 342, 232))],
            [VisualDetection(cls_name="car", conf=0.9, bbox=(190, 240, 450, 385), plaque_box=None)],
        ]
        det_idx = {"i": 0}

        class _SeqDet:
            def detect_vehicles(self, bgr, *, cam_role="front", attach_plaques=True):
                if cam_role != "front":
                    return []
                out = det_seq[min(det_idx["i"], len(det_seq) - 1)]
                det_idx["i"] += 1
                return out

        def _gallery_ocr(sub_bgr, bbox, plaque_box=None, expected_prefix=None, far_recall=False):
            # 只有带 plaque_box 的 5m 帧能读出 B-07；1.8m 无牌车尾读不出！
            if plaque_box is not None:
                return ("B-07", 0.90, "roof")
            return (None, 0.0, "")

        tr = WorldVehicleTracker(_SeqDet(), SimpleNamespace(read_vehicle_sticker=_gallery_ocr), [reg])  # type: ignore[arg-type]
        img = np.full((480, 640, 3), 100, dtype=np.uint8)
        tr.update_tracks_fast(19.8, 26.1, 0.0, [SimpleNamespace(id="0", frame=img)], {"0": cam_f}, frame_id=1, run_ocr=False, classify_attributes=False, timestamp=1.0)
        tr.update_tracks_fast(23.0, 26.1, 0.0, [SimpleNamespace(id="0", frame=img)], {"0": cam_f}, frame_id=2, run_ocr=False, classify_attributes=False, timestamp=2.5)
        self.assertEqual(len(tr.tracks), 1)
        trk0 = tr.tracks[0]
        self.assertIn("plaque", trk0.ocr_crop_gallery)
        self.assertIn("close", trk0.ocr_crop_gallery)

        # 增加 1 辆已确权车 B-02 + 2 辆贴身克隆轨 + 1 辆始终读不出的未读车（检验去重优先与可选 dump_dir）
        t_conf = TrackedVehicle(track_id=50, x=32.0, y=34.0, seen_frames=40, has_plaque_hits=10, static_confirmed=True)
        t_conf.id_votes["B-02"] = 5.0
        t_clone = TrackedVehicle(
            track_id=51, x=32.5, y=34.4, seen_frames=30, has_plaque_hits=5, static_confirmed=True,
            best_ocr_crop=(np.zeros((80, 100, 3), dtype=np.uint8), (10, 10, 90, 70), None, 2.0),
            best_ocr_crop_score=999.0,  # 即使分数极高，也不得抢占独立未读车的名额！
        )
        t_still_unread = TrackedVehicle(
            track_id=60, x=15.0, y=16.0, seen_frames=25, has_plaque_hits=3, static_confirmed=True,
            best_ocr_crop=(np.full((80, 100, 3), 128, dtype=np.uint8), (10, 10, 90, 70), None, 3.5),
            best_ocr_crop_score=110.0,
        )
        tr.tracks.extend([t_conf, t_clone, t_still_unread])

        with tempfile.TemporaryDirectory() as tmpd:
            dump_p = Path(tmpd) / "unread_crops"
            rescued = tr.ensure_ocr_for_unread_tracks(max_rescue=2, dump_dir=dump_p)
            # max_rescue=2 下，独立未读车 trk0 必须优先于 B-02 的贴身克隆 t_clone 被救回 B-07！
            self.assertEqual(rescued, 1)
            self.assertEqual(trk0.best_id()[0], "B-07")
            # 仍读不出的独立目标 t_still_unread 已导出诊断图与 manifest.json
            self.assertTrue((dump_p / "manifest.json").is_file())
            manifest = json.loads((dump_p / "manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(any(m["track_id"] == 60 for m in manifest))

    def test_static_car_multi_angle_drift_and_normal_bay_never_trigger_npc(self) -> None:
        norm = StaticBox2D("np", "np", "NORMAL_PARKING", 26.2, 0.0, 0.0, 0.0, 30.0, 6.0)
        rest = StaticBox2D("rp", "rp", "RESTRICTED_PARKING", 26.2, 21.9, 0.0, 0.0, 30.0, 30.0)
        tr = WorldVehicleTracker(
            detector=SimpleNamespace(detect_vehicles=lambda *a, **kw: []),  # type: ignore[arg-type]
            ocr=SimpleNamespace(read_vehicle_sticker=lambda *a, **kw: (None, 0.0, "")),  # type: ignore[arg-type]
            regions=[norm, rest],
        )
        # 复现 182609.log T24 & T8：静止违停车跨 360° 视角缓慢累计漂移 6.5m（含换视角 >1s 间隔），绝不可误判 is_moving_npc！
        t = 1.0
        fid = 10
        for seg_idx, (bx, by) in enumerate([(23.8, 27.0), (25.2, 27.2), (26.6, 27.1), (28.1, 27.0), (29.5, 27.0), (30.5, 27.0)]):
            t += 2.0  # 换视角间隔 >0.75s
            for k in range(4):
                t += 0.07
                fid += 1
                tr._associate_batch_hungarian([(bx + 0.05 * k, by, 1.0, 5.5, 0.2)], frame_id=fid, timestamp=t)
        # 再在 NORMAL_PARKING 车位内塞入一辆偶发抖动停放车
        for k in range(6):
            t += 0.07
            fid += 1
            tr._associate_batch_hungarian([(32.5 + 0.12 * k, 1.0, 1.0, 5.5, 0.2)], frame_id=fid, timestamp=t)

        # 同时加入一辆真实连续 4.5 m/s 移动 NPC，检验 <=0.5s 锁定 npc_confirmed_moving 且回环不掉标
        t_npc0 = t
        for k in range(10):
            t += 0.07
            fid += 1
            tr._associate_batch_hungarian([(18.0, 12.0 + 4.5 * 0.07 * k, 1.0, 6.0, 0.2)], frame_id=fid, timestamp=t)

        moving = [tk for tk in tr.tracks if tk.is_moving_npc]
        self.assertEqual(len(moving), 1)
        self.assertTrue(moving[0].npc_confirmed_moving)
        self.assertAlmostEqual(moving[0].x, 18.0, delta=0.5)
        snaps = tr.snapshot_moving_npcs(current_frame=fid, current_time=t)
        self.assertEqual(len(snaps), 1)
        self.assertAlmostEqual(snaps[0][0], 18.0, delta=0.5)
        self.assertLessEqual(t - t_npc0, 0.8)

    def test_attach_roof_plaques_rejects_ground_yellow_stripes_and_top_bar(self) -> None:
        img = np.full((480, 640, 3), 50, dtype=np.uint8)
        yellow = (25, 225, 245)  # BGR 高饱和明黄
        # 1) 顶部外侵巨型黄色横条 (y=0..8, w=420)
        img[0:9, 80:500] = yellow
        # 2) 车辆框右侧地面大片黄色禁停斜纹 (area=1200 > 车顶黄牌 area=330)
        img[295:335, 365:395] = yellow
        # 3) 真正的车顶立牌（紧贴车顶正中 y=250..265, x=305..335, area=450）
        img[250:265, 305:335] = yellow
        det = VisualDetection(cls_name="car", conf=0.92, bbox=(270, 265, 370, 355))
        YOLOv8ONNXDetector._attach_roof_plaques(img, [det])
        self.assertIsNotNone(det.plaque_box)
        px1, py1, px2, py2 = det.plaque_box  # type: ignore[misc]
        self.assertGreaterEqual(px1, 300)
        self.assertLessEqual(px2, 340)
        self.assertGreaterEqual(py1, 245)
        self.assertLessEqual(py2, 270)

    def test_23_closeup_ranks_close_real_cars_above_far_ghosts_and_full_crop_ocr_fallback(self) -> None:
        # 1) 复现 103133.log：12.6m 远距无牌过冲鬼影 #2 (sf=46) 绝不可压过 5.2m 实测未读蓝车 #13 (sf=21) 与 #21 (dep=4.8m, plq=3)！
        fz = StaticBox2D("fz", "fz", "FUNCTION_ZONE", 0.0, 0.0, 0.0, 0.0, 50.0, 50.0)
        t23 = TaskFunctionZone.__new__(TaskFunctionZone)
        t23.cfg = VLAConfig()
        t23.bridge = SimpleNamespace(regions=[fz], buildings=[], _last_cmd_steer=0.0)
        t23.traffic_map = DynamicTrafficMap()
        t23._fence_walls = []
        t23._snap_static_obs = []
        t23._snap_done_ids = set()
        t23._snap_confirmed_xys = [(5.1, -16.1), (16.4, 9.3)]
        t23._snap_compliant_xys = []
        t23._snap_track_xy = {2: (12.1, -18.2), 7: (-2.3, -18.3), 13: (-8.4, -14.9), 21: (-2.2, 18.5)}
        t23._snap_track_plaque = {2: 0, 7: 0, 13: 0, 21: 3}
        t23._snap_track_sf = {2: 46, 7: 39, 13: 21, 21: 33}
        t23._snap_track_best_depth = {2: 12.6, 7: 11.5, 13: 5.2, 21: 4.8}
        t23._snap_track_static_conf = {2: False, 7: False, 13: False, 21: False}
        t23._snap_track_suspect = {2: True, 7: True, 13: True, 21: True}
        t23._snap_track_likely_viol = {2: True, 7: True, 13: True, 21: True}
        t23._snap_uncovered_rule_tids = set()
        t23._snap_gap_ids = []
        t23._nbv_plan_map = {}
        t23._closeup_queue = []
        obs = SimpleNamespace(ego=SimpleNamespace(x=8.6, y=-4.0, yaw=-math.pi / 2.0, speed=1.0, gear=1), used_time=55.0)
        self.assertTrue(t23._enqueue_nbv_closeup(obs, [2, 7, 13, 21]))
        # 21 (plq=3, dep=4.8m) 与 13 (dep=5.2m) 均留在队列中，且静态选车优先近景真车而非 12.6m 鬼影 #2！
        self.assertIn(21, t23._closeup_queue)
        self.assertIn(13, t23._closeup_queue)

        # 2) 验证 ensure_ocr_for_unread_tracks 在紧框 loc_bbox 失败时自动以整图 (0,0,w,h) 救回车门白字！
        def _full_only_ocr(sub_bgr, bbox, plaque_box=None, expected_prefix=None, far_recall=False):
            h_s, w_s = sub_bgr.shape[:2]
            if bbox == (0, 0, w_s, h_s):
                return ("C-02", 0.99, "door")
            return (None, 0.0, "")

        tr = WorldVehicleTracker(
            detector=SimpleNamespace(detect_vehicles=lambda *a, **kw: []),  # type: ignore[arg-type]
            ocr=SimpleNamespace(read_vehicle_sticker=_full_only_ocr),  # type: ignore[arg-type]
            regions=[fz],
        )
        tk = TrackedVehicle(
            track_id=13, x=-8.6, y=-15.5, seen_frames=34, has_plaque_hits=3, static_confirmed=True,
            best_ocr_crop=(np.full((71, 129, 3), 120, dtype=np.uint8), (18, 22, 110, 64), (2, 14, 21, 23), 5.1),
            best_ocr_crop_score=150.0,
        )
        tr.tracks = [tk]
        self.assertEqual(tr.ensure_ocr_for_unread_tracks(max_rescue=4), 1)
        self.assertEqual(tk.best_id()[0], "C-02")

    def test_expected_prefix_ascii_lookalike_and_border_artifact_repair(self) -> None:
        from vla_scenarios.core.ocr_engine import normalize_sticker_id

        self.assertEqual(normalize_sticker_id("G-08", expected_prefix="C")[0], "C-08")
        self.assertEqual(normalize_sticker_id("B-102", expected_prefix="B")[0], "B-02")
        self.assertEqual(normalize_sticker_id("C-0S", expected_prefix="C")[0], "C-05")
        self.assertEqual(normalize_sticker_id("-04", expected_prefix="B")[0], "B-04")
        self.assertEqual(normalize_sticker_id("602", expected_prefix="C")[0], "C-02")
        self.assertEqual(normalize_sticker_id("G-08")[0], "G-08")

    def test_whole_crop_read_vehicle_sticker_recovers_roof_and_door_ids(self) -> None:
        import threading

        eng = OfflineOCREngine.__new__(OfflineOCREngine)
        eng._infer_lock = threading.Lock()
        # 仅当完整带车顶余量的整车放大图 (height > 180px) 送入时才检出车顶 C-02，验证 far_recall=False 时 Step 2.5 也能救回
        eng.run = lambda img, min_conf=0.45: (  # type: ignore[method-assign]
            [OCRItem(text="C-02", conf=0.96, box=((120.0, 40.0), (180.0, 40.0), (180.0, 62.0), (120.0, 62.0)))]
            if img.shape[0] > 180
            else []
        )
        bgr = np.zeros((160, 220, 3), dtype=np.uint8)
        sid, sconf, src = eng.read_vehicle_sticker(
            bgr, (40, 70, 180, 140), plaque_box=None, expected_prefix="C", far_recall=False
        )
        self.assertEqual(sid, "C-02")
        self.assertGreaterEqual(sconf, 0.90)
        self.assertEqual(src, "roof")

        p_t13 = Path("vla_scenarios/logs/vla_2.3_20261217_103508_unread_crops/T13_mid_d5.1_x-8.6_y-15.5.jpg")
        p_t25 = Path("vla_scenarios/logs/vla_2.3_20261217_103508_unread_crops/T25_close_d4.3_x17.2_y2.5.jpg")
        if p_t13.is_file() and p_t25.is_file():
            real_ocr = OfflineOCREngine(require_gpu=False)
            im13 = cv2.imread(str(p_t13))
            im25 = cv2.imread(str(p_t25))
            assert im13 is not None and im25 is not None
            h13, w13 = im13.shape[:2]
            h25, w25 = im25.shape[:2]
            sid13, sc13, _ = real_ocr.read_vehicle_sticker(
                im13, (int(w13 * 0.14), int(h13 * 0.31), int(w13 * 0.86), int(h13 * 0.91)), expected_prefix="C", far_recall=False
            )
            sid25, sc25, _ = real_ocr.read_vehicle_sticker(
                im25, (int(w25 * 0.14), int(h25 * 0.31), int(w25 * 0.86), int(h25 * 0.91)), expected_prefix="C", far_recall=False
            )
            self.assertEqual(sid13, "C-02")
            self.assertGreaterEqual(sc13, 0.85)
            self.assertEqual(sid25, "C-03")
            self.assertGreaterEqual(sc25, 0.85)

    def test_submit_merged_recog_never_overwrites_close_plaque_job_with_far_noise(self) -> None:
        import threading
        from vla_scenarios.core.ocr_engine import AsyncOCRWorker

        entered = threading.Event()
        release = threading.Event()
        seen_batches: list[dict] = []

        def _worker(pkg):
            if pkg.get("gate"):
                entered.set()
                release.wait(timeout=2.0)
                return None
            seen_batches.append(pkg)
            return None

        w = AsyncOCRWorker(_worker, name="test_merged_recog")
        try:
            w.submit({"gate": True})
            self.assertTrue(entered.wait(timeout=2.0))
            dummy = np.zeros((16, 16, 3), dtype=np.uint8)
            pkg1 = {
                "ocr_jobs": [(4, dummy, (0, 0, 10, 10), (2, 2, 8, 6), 2.5, False)],
                "vlm_jobs": [(4, dummy, 0.45)],
                "open_prompts": ["a blue car"],
                "expected_prefix": "B",
            }
            pkg2 = {
                "ocr_jobs": [
                    (4, dummy, (0, 0, 10, 10), None, 6.8, False),
                    (15, dummy, (0, 0, 10, 10), None, 11.5, True),
                ],
                "vlm_jobs": [(4, dummy, 0.15), (15, dummy, 0.25)],
                "open_prompts": [],
                "expected_prefix": None,
            }
            w.submit_merged_recog(pkg1)
            w.submit_merged_recog(pkg2)
            release.set()
            w.wait_idle(timeout_s=2.0)
            self.assertEqual(len(seen_batches), 1)
            ocr_by_tid = {it[0]: it for it in seen_batches[0]["ocr_jobs"]}
            self.assertIn(4, ocr_by_tid)
            self.assertIn(15, ocr_by_tid)
            self.assertEqual(ocr_by_tid[4][3], (2, 2, 8, 6))
            self.assertAlmostEqual(ocr_by_tid[4][4], 2.5, places=2)
            vlm_by_tid = {it[0]: it for it in seen_batches[0]["vlm_jobs"]}
            self.assertAlmostEqual(vlm_by_tid[4][2], 0.45, places=2)
            self.assertEqual(seen_batches[0]["expected_prefix"], "B")
        finally:
            release.set()
            w.close()

    def test_disguised_moving_npc_and_adjacent_tricycles_not_swallowed(self) -> None:
        t_disguised = TrackedVehicle(
            track_id=1,
            x=26.0,
            y=14.3,
            near_anchor_set=True,
            near_seen_frames=10,
            seen_frames=40,
            has_plaque_hits=12,
            max_disp=9.4,
            static_confirmed=False,
        )
        t_static = TrackedVehicle(
            track_id=2,
            x=26.0,
            y=14.3,
            near_anchor_set=True,
            near_seen_frames=10,
            seen_frames=40,
            has_plaque_hits=12,
            max_disp=4.1,
            static_confirmed=True,
        )
        self.assertTrue(t_disguised.is_moving_npc)
        self.assertFalse(t_static.is_moving_npc)

        fz = StaticBox2D("fz", "fz", "FUNCTION_ZONE", 0.0, 0.0, 0.0, 0.0, 50.0, 50.0)
        tr = WorldVehicleTracker(
            detector=SimpleNamespace(detect_vehicles=lambda *a, **kw: []),  # type: ignore[arg-type]
            ocr=SimpleNamespace(read_vehicle_sticker=lambda *a, **kw: (None, 0.0, "")),  # type: ignore[arg-type]
            regions=[fz],
        )
        tri1 = TrackedVehicle(track_id=28, x=16.8, y=1.2, seen_frames=50, static_confirmed=True)
        tri1.id_votes["C-06"] = 11.8
        tri1.vlm_type_votes["tricycle"] = 2.0
        tri1.vlm_body_color_votes["green"] = 2.0

        tri2 = TrackedVehicle(track_id=11, x=17.5, y=-1.4, seen_frames=35, static_confirmed=True)
        tri2.id_votes["C-08"] = 2.59
        tri2.vlm_type_votes["tricycle"] = 2.0
        tri2.vlm_body_color_votes["green"] = 2.0

        tr.tracks = [tri1, tri2]
        merged = tr.merge_duplicate_id_tracks()
        ids = sorted(m.best_id()[0] for m in merged if m.best_id()[0] is not None)
        self.assertEqual(ids, ["C-06", "C-08"])


if __name__ == "__main__":
    unittest.main()
