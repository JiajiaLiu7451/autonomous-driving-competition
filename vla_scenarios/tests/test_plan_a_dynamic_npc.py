"""方案 A 离线动态 NPC 高频追踪闭环仿真回归：
1. 验证 `update_tracks_fast` 零 OCR/VLM 调用且 `run_recognition_jobs` 线程安全回写投票；
2. 仿真 12Hz 下 2 辆绕 ±10.8m 顺时针巡航的移动 NPC + 4 辆外围静态车：
   - NPC 0.5s 内即检出 `is_moving_npc=True` 且拐角短暂减速 0.5s 绝不被误锁 `static_confirmed`；
   - `DynamicTrafficMap` 准确收敛环半径 (~10.8m)、环流方向 (CW=-1) 与 `combined_risk_at`；
   - 360° VO（直线与圆弧）+ `evaluate_crossing_gap` 100% 提前拦截横穿冲突并在 NPC 驶离后放行；
3. 验证 2.1 OCR `时遮 -> 时速` 最小侵入式清洗。
"""

from __future__ import annotations

import math
import threading
import unittest
from types import SimpleNamespace

import numpy as np

from vla_scenarios.core.camera_proj import CameraCalibration
from vla_scenarios.core.control_bridge import StaticBox2D
from vla_scenarios.core.text_parser import normalize_ocr_navigation_text, parse_navigation_text
from vla_scenarios.core.traffic_map import DynamicTrafficMap
from vla_scenarios.core.vision_det import VisualDetection
from vla_scenarios.core.world_tracker import (
    WorldVehicleTracker,
    predict_dynamic_npc_risk,
)


def _fz_zone() -> StaticBox2D:
    return StaticBox2D(
        id="fz", name="fz", kind="FUNCTION_ZONE", x=0.0, y=0.0, z=0.0, yaw_rad=0.0, length=50.0, width=50.0
    )


class _CountingDet:
    def __init__(self, dets: list[VisualDetection]) -> None:
        self._dets = dets

    def detect_vehicles(self, bgr: np.ndarray, *, cam_role: str = "front", attach_plaques: bool = True) -> list[VisualDetection]:
        return list(self._dets) if cam_role == "front" else []


class _CountingOCR:
    def __init__(self) -> None:
        self.calls = 0

    def read_vehicle_sticker(self, *args, **kwargs) -> tuple[str | None, float, str]:
        self.calls += 1
        return ("C-05", 0.94, "door")


class _CountingVLM:
    available = True

    def __init__(self) -> None:
        self.calls = 0

    def encode_image_bgr(self, crop: np.ndarray) -> np.ndarray:
        self.calls += 1
        return np.ones((8,), dtype=np.float32)

    def classify_vehicle_type(self, crop: np.ndarray, *, img_emb=None) -> tuple[str, float]:
        return ("tricycle", 0.92)

    def match_open_prompts(self, crop: np.ndarray, prompts, *, img_emb=None) -> float:
        return 0.1


class TestPlanADynamicNPC(unittest.TestCase):
    def test_fast_track_zero_ocr_vlm_and_async_recog_merge(self) -> None:
        """快线程 `update_tracks_fast` 绝不调用 OCR/VLM；异步 `run_recognition_jobs` 无锁推理后安全回写投票。"""
        det = _CountingDet([VisualDetection(cls_name="car", conf=0.9, bbox=(270, 260, 370, 340))])
        ocr = _CountingOCR()
        vlm = _CountingVLM()
        trk = WorldVehicleTracker(det, ocr, [_fz_zone()], vlm=vlm)
        cam = CameraCalibration(
            cam_id="0", role="front", pos_x=1.67, pos_y=0.0, pos_z=1.91,
            ori_z_deg=0.0, width=640, height=480, fx=184.75, fy=138.56, cx=320.0, cy=240.0,
        )
        img = np.full((480, 640, 3), 120, dtype=np.uint8)
        frames = [SimpleNamespace(id="0", frame=img)]
        pkg = trk.update_tracks_fast(
            0.0, 0.0, 0.0, frames, {"0": cam}, frame_id=10, run_ocr=True, classify_attributes=True, timestamp=1.0
        )
        self.assertEqual(ocr.calls, 0)
        self.assertEqual(vlm.calls, 0)
        self.assertTrue(len(pkg["ocr_jobs"]) == 1)
        self.assertTrue(len(pkg["vlm_jobs"]) == 1)

        lock = threading.Lock()
        trk.run_recognition_jobs(pkg, lock=lock)
        self.assertEqual(ocr.calls, 1)
        self.assertEqual(vlm.calls, 1)
        self.assertEqual(len(trk.tracks), 1)
        self.assertEqual(trk.tracks[0].best_id()[0], "C-05")
        self.assertEqual(trk.tracks[0].best_vehicle_type()[0], "tricycle")

    def test_12hz_dual_npc_loop_learning_and_gap_wait_sim(self) -> None:
        """12Hz 闭环仿真：双移动 NPC 绕 ±10.8m 顺时针巡航 + 4 辆外围静态车 -> 100% 动静分离、学出走廊与流向、拦截横穿冲突。"""
        fz = _fz_zone()
        tmap = DynamicTrafficMap()
        tracker = WorldVehicleTracker(_CountingDet([]), _CountingOCR(), [fz], traffic_map=tmap)

        # 生成 ±10.8m 正方形顺时针周长采样器 (周长 86.4m)
        r_ring = 10.8
        edges = [
            ((+r_ring, +r_ring), (+r_ring, -r_ring)),
            ((+r_ring, -r_ring), (-r_ring, -r_ring)),
            ((-r_ring, -r_ring), (-r_ring, +r_ring)),
            ((-r_ring, +r_ring), (+r_ring, +r_ring)),
        ]
        edge_len = 2.0 * r_ring

        def _ring_pos(s_dist: float) -> tuple[float, float]:
            s_m = s_dist % (4.0 * edge_len)
            ei = int(s_m // edge_len) % 4
            frac = (s_m - ei * edge_len) / edge_len
            (x0, y0), (x1, y1) = edges[ei]
            return (x0 + (x1 - x0) * frac, y0 + (y1 - y0) * frac)

        static_cars = [(-8.8, -17.2), (4.5, -17.2), (-0.3, 19.0), (17.4, 0.8)]
        npc_s = [0.0, 43.2]  # 对角双 NPC
        dt = 1.0 / 12.0      # 12 Hz 方案 A 纯追踪周期
        npc_flag_time: float | None = None

        for step_i in range(240):  # 20.0 秒仿真
            t_now = step_i * dt
            # 模拟 NPC 在拐角附近短暂降速至 1.0 m/s 持续 0.5s，检验 static_confirmed 时间跨度门禁绝不误杀！
            spd = 1.0 if (4.0 <= t_now <= 4.5) else 4.5
            npc_s[0] += spd * dt
            npc_s[1] += 4.5 * dt
            n0 = _ring_pos(npc_s[0])
            n1 = _ring_pos(npc_s[1])

            batch_obs = [
                (n0[0], n0[1], 1.0, 6.0, 0.2),
                (n1[0], n1[1], 1.0, 6.5, 0.2),
                *[(sx, sy, 1.0, 9.0, 0.2) for sx, sy in static_cars],
            ]
            matched = tracker._associate_batch_hungarian(batch_obs, frame_id=step_i + 1, timestamp=t_now)
            for trk in matched:
                if trk.is_moving_npc or (trk.near_seen_frames >= 2 and trk.kalman_speed >= 1.5 and trk.max_disp >= 0.7):
                    tmap.record_npc_sample(trk.track_id, trk.x, trk.y, trk.vx, trk.vy, t_now)
            if npc_flag_time is None and any(t.is_moving_npc for t in tracker.tracks):
                npc_flag_time = t_now

        # 1) 移动 NPC 在 0.6s 内极速捕获，且 2 辆 NPC 全程零 static_confirmed 误锁
        self.assertIsNotNone(npc_flag_time)
        self.assertLessEqual(float(npc_flag_time), 0.6)
        moving_trks = [t for t in tracker.tracks if t.is_moving_npc]
        static_trks = [t for t in tracker.tracks if t.static_confirmed and not t.is_moving_npc]
        self.assertGreaterEqual(len(moving_trks), 2)
        self.assertEqual(len(static_trks), 4)

        # 2) DynamicTrafficMap 精准学出 10.8m 环半径、顺时针流向 (-1) 与全环风险带
        self.assertTrue(tmap.has_dynamic_traffic)
        r_est = tmap.estimate_npc_ring_radius(fz)
        self.assertIsNotNone(r_est)
        self.assertAlmostEqual(float(r_est), 10.8, delta=0.5)
        self.assertEqual(tmap.estimate_npc_flow_sense(fz), -1)
        self.assertGreaterEqual(tmap.combined_risk_at(10.8, 0.0, fz), 0.55)
        self.assertEqual(tmap.combined_risk_at(7.5, 0.0, fz), 0.0)

        # 3) 360° VO + 间隙穿越评估：自车在 (7.8, 0.0) 欲向东穿越 x=10.8m 车道
        #    当 NPC 在 (10.8, 7.2) 以 -4.5 m/s 南下 (TTC=1.6s < 3.2s) -> 禁止穿越且 VO 预警横穿冲突！
        live_npcs_near = [(10.8, 7.2, 0.0, -4.5, 20.0, 240)]
        safe_now, ttc_now = tmap.evaluate_crossing_gap(
            (10.8, 0.0), live_npcs_near, 20.0, current_frame=240, lookahead_s=3.2, safe_radius_m=4.6
        )
        self.assertFalse(safe_now)
        self.assertLess(ttc_now, 2.5)
        vo = predict_dynamic_npc_risk(
            7.8, 0.0, 0.0, 2.2, live_npcs_near, current_time=20.0, current_frame=240, horizon_s=2.4
        )
        self.assertTrue(vo["cross_threat"])
        self.assertLess(vo["safe_speed_cap"], 2.0)

        #    NPC 驶离至 (10.8, -6.0) 后 -> 间隙放行！
        live_npcs_passed = [(10.8, -6.0, 0.0, -4.5, 23.0, 276)]
        safe_after, _ = tmap.evaluate_crossing_gap(
            (10.8, 0.0), live_npcs_passed, 23.0, current_frame=276, lookahead_s=3.2, safe_radius_m=4.6, reg=fz
        )
        self.assertTrue(safe_after)

        # 4) 跨弯角到达时间预测（复现 Run 242458 东北角盲区）：NPC 在北侧 (6.0, 10.8) 东行 5m/s，2.2s 后拐过东北角到达东侧 (10.8, 4.8)！
        npc_around_corner = [(6.0, 10.8, 5.0, 0.0, 20.0, 240)]
        safe_corner, ttc_corner = tmap.evaluate_crossing_gap(
            (10.8, 4.8), npc_around_corner, 20.0, current_frame=240, lookahead_s=4.2, safe_radius_m=5.2, reg=fz
        )
        self.assertFalse(safe_corner)
        self.assertLess(ttc_corner, 2.5)

    def test_21_ocr_speed_typo_normalization(self) -> None:
        raw = "限时100秒内抵达锦汇华庭B栋一单元门口停车，行驶全程时遮小于等于30km/h"
        clean = normalize_ocr_navigation_text(raw)
        self.assertIn("时速小于等于30km/h", clean)
        parsed = parse_navigation_text(raw, ["锦汇华庭B栋"])
        self.assertEqual(parsed.ocr_text, "限时100秒内抵达锦汇华庭B栋一单元门口停车，行驶全程时速小于等于30km/h")

    def test_recover_back_waits_for_gap_and_crosses_npc_corridor(self) -> None:
        """验证 RECOVER_BACK 在外侧遇到 NPC 来车时先原地等间隙，倒车途中绝不停死在 x=10.9m NPC 车道中央。"""
        from vla_scenarios.config import VLAConfig
        from vla_scenarios.tasks.task_function_zone import TaskFunctionZone

        fz = _fz_zone()
        tmap = DynamicTrafficMap()
        for k in range(10):
            tmap._add_segment(10.9, 6.0 - k * 1.2, 10.9, 4.8 - k * 1.2, 0.0, -5.0, 5.0)
        task = TaskFunctionZone.__new__(TaskFunctionZone)
        task.state = "RECOVER_BACK"
        task.traffic_map = tmap
        task._ring_reg = fz
        task._recover_s = 0.0
        task._recover_gap_wait_s = 0.0
        task._recover_start_xy = (13.7, -1.7)
        task._recover_steer_side = 1.0
        task._recover_return_state = "CLOSEUP"
        task._rear_clr_m = 10.0
        task._visit_pts = []
        task._safety_worker = SimpleNamespace(busy=True)
        task._vision_worker = SimpleNamespace(busy=True)
        task._snap_unread_centers = []
        task._snap_moving_npcs = [(10.9, 6.0, 0.0, -5.0, 120.0, 1800)]  # 1.5s 后到达 (10.9, -1.7)
        task._using_safe_inner_ring = True
        task._interior_done = True
        task.cfg = VLAConfig()

        # 1) 车在外侧 (14.8, 4.8) 朝东 (yaw=0)，虽已倒车 backed_m=0.6m (>0.5m)，但车尾 (12.6) 尚未侵入 x=10.9m 核心且新 NPC 1.5s 后到达 -> 必须继续 HOLD 等间隙！
        task._recover_start_xy = (15.4, 4.8)
        task._snap_moving_npcs = [(10.9, 12.0, 0.0, -5.0, 152.0, 2290)]
        obs_out = SimpleNamespace(
            ego=SimpleNamespace(x=14.8, y=4.8, yaw=0.0, speed=0.4, gear=2),
            used_time=152.0,
            time_limit=200.0,
            sub_scene_name="sub",
        )
        cmd1, _ = task.step(obs_out, None, [], {}, 0.1, 2290, None)
        self.assertEqual(cmd1.mode, "HOLD")
        self.assertIn("rev_gap_wait", cmd1.reason)

        # 2) 已倒入 NPC 车道中央 (10.7, -1.7)，虽已倒满 3.0m > 2.8m，但仍在高风险车道内 -> 继续直线倒穿绝不停车！
        task._recover_start_xy = (13.7, -1.7)
        task._snap_moving_npcs = [(10.9, -12.0, 0.0, -5.0, 125.0, 1875)]
        obs_mid = SimpleNamespace(
            ego=SimpleNamespace(x=10.7, y=-1.7, yaw=0.0, speed=0.6, gear=2),
            used_time=125.0,
            time_limit=200.0,
            sub_scene_name="sub",
        )
        cmd2, _ = task.step(obs_mid, None, [], {}, 0.1, 1875, None)
        self.assertEqual(cmd2.mode, "PARK")
        self.assertEqual(cmd2.gear, 2)
        self.assertEqual(task.state, "RECOVER_BACK")

    def test_body_risk_and_tangential_flyby_avoid_npc_lane(self) -> None:
        """验证整车前后杠风险精确区分平行/垂停，且外围 4 侧目标均优先生成顺流切向侧掠路径（车尾绝不探入 NPC 车道）。"""
        from vla_scenarios.config import VLAConfig
        from vla_scenarios.core.planner_2d import CampusPlanner2D
        from vla_scenarios.tasks.task_function_zone import TaskFunctionZone

        fz = _fz_zone()
        tmap = DynamicTrafficMap()
        # 注入 ±10.8m 顺时针 (CW) NPC 环流样本
        for k in range(10):
            tmap._add_segment(10.8, 6.0 - k * 1.2, 10.8, 4.8 - k * 1.2, 0.0, -5.0, 5.0)

        # 1) (13.05, -1.25) 朝东垂停 -> 后杠在 x=10.85 处正中 NPC 车道 (body_risk >= 0.85)
        self.assertGreaterEqual(tmap.body_risk_at(13.05, -1.25, -0.1, fz), 0.85)
        # 2) (13.7, 0.5) 朝南平行切向滑过 -> 全车均在 x=13.7 外侧走廊 (body_risk <= 0.30，远低于垂停 0.90)
        self.assertLessEqual(tmap.body_risk_at(13.7, 0.5, -math.pi / 2.0, fz), 0.30)

        # 3) 验证 _plan_closeup_for_xy 对东侧 (17.6, 0.5) 与南侧 (6.6, -17.1) 均生成平行于围栏的顺流切向轨迹！
        task = TaskFunctionZone.__new__(TaskFunctionZone)
        task.cfg = VLAConfig()
        task.bridge = SimpleNamespace(regions=[fz], buildings=[])
        task.planner = CampusPlanner2D([], resolution=0.80, inflate_m=1.65, soft_buffer_m=0.8)
        task.traffic_map = tmap
        task._ring_reg = fz
        task._snap_static_obs = [
            StaticBox2D(id="c2", name="c2", kind="VIS_CAR", x=17.6, y=0.5, z=0.0, yaw_rad=0.0, length=4.3, width=4.3),
            StaticBox2D(id="c5", name="c5", kind="VIS_CAR", x=6.6, y=-17.1, z=0.0, yaw_rad=0.0, length=4.3, width=4.3),
        ]
        task._known_blockers = []
        task._nbv_plan_map = {}

        obs_east = SimpleNamespace(ego=SimpleNamespace(x=7.8, y=4.0, yaw=-math.pi / 2.0, speed=1.5, gear=1))
        ok_e = task._plan_closeup_for_xy(obs_east, 2, 17.6, 0.5)
        self.assertTrue(ok_e)
        # 末段切向朝南 (y 递减) 且中心线 x >= 13.3m，远离 x=10.8m NPC 车道
        p_end_e = task._detour_path[-1]
        p_mid_e = task._detour_path[len(task._detour_path) * 2 // 3]
        self.assertGreaterEqual(p_end_e[0], 13.0)
        self.assertLess(p_end_e[1], p_mid_e[1])

        obs_south = SimpleNamespace(ego=SimpleNamespace(x=7.9, y=-4.0, yaw=-math.pi / 2.0, speed=1.5, gear=1))
        ok_s = task._plan_closeup_for_xy(obs_south, 5, 6.6, -17.1)
        self.assertTrue(ok_s)
        # 末段切向朝西 (x 递减) 且中心线 y <= -13.0m，远离 y=-10.8m NPC 车道
        p_end_s = task._detour_path[-1]
        p_mid_s = task._detour_path[len(task._detour_path) * 2 // 3]
        self.assertLessEqual(p_end_s[1], -13.0)
        self.assertLess(p_end_s[0], p_mid_s[0])

        # 4) 验证 Hub-and-Spoke 安全内环转场：从南侧 (-5.3, -10.9) 前往东侧 (17.1, 1.1) 严禁沿 y=-11m 逆行，必须走安全内区 (|x|<=8.5,|y|<=8.5) 再正交穿越！
        obs_cross = SimpleNamespace(ego=SimpleNamespace(x=-5.3, y=-10.9, yaw=-2.0, speed=0.5, gear=1))
        ok_c = task._plan_closeup_for_xy(obs_cross, 2, 17.1, 1.1)
        self.assertTrue(ok_c)
        # 转场中段绝大部分路径点必须落在安全内区 (max(|x|,|y|) <= 8.8m)，且末段顺流南下 (y_end < y_approach)！
        inner_pts = [p for p in task._detour_path if max(abs(p[0]), abs(p[1])) <= 8.8]
        self.assertGreaterEqual(len(inner_pts), 10)
        self.assertLess(task._detour_path[-1][1], task._detour_path[len(task._detour_path) * 3 // 4][1])

    def test_anti_flicker_vis_stop_triggers_recover(self) -> None:
        """验证 vis_stop 间歇 1 帧闪烁不再清零 _blocked_hold_s，1~2 秒内稳定触发 RECOVER_BACK 根除 21s 死锁。"""
        from vla_scenarios.config import VLAConfig
        from vla_scenarios.core.control_bridge import PlanCmd
        from vla_scenarios.tasks.task_function_zone import TaskFunctionZone

        fz = _fz_zone()
        task = TaskFunctionZone.__new__(TaskFunctionZone)
        task.cfg = VLAConfig()
        task.bridge = SimpleNamespace(regions=[fz])
        task.traffic_map = DynamicTrafficMap()
        task._ring_reg = fz
        task.state = "CLOSEUP"
        task._front_clr_m = 0.1
        task._front_clr_tag = "vis_car"
        task._front_blocker_xy = (8.4, -14.8)
        task._rear_clr_m = 10.0
        task._post_recover_grace_s = 0.0
        task._prev_yaw = None
        task._prev_yaw_t = 0.0
        task._yaw_rate = 0.0
        task._snap_moving_npcs = []
        task._snap_static_centers = [(6.6, -17.1)]  # 距 blocker 2.9m (<3.4m 静态判定)
        task._yield_persist_s = 0.0
        task._blocked_hold_s = 0.0
        task._gap_wait_s = 0.0
        task._move_stuck_s = 0.0
        task._last_recover_xy = None
        task._spot_recover_count = 0
        task._known_blockers = []

        obs_stuck = SimpleNamespace(
            ego=SimpleNamespace(x=8.6, y=-14.4, yaw=-1.32, speed=0.01, gear=1),
            used_time=65.0,
        )
        # 模拟 15 帧内每 5 帧闪烁消失 1 帧（原代码会永久清零死锁 21s，新代码平滑衰减 <=1.5s 触发 RECOVER_BACK！）
        for i in range(18):
            task._front_clr_m = float("inf") if (i % 5 == 4) else 0.1
            cmd = PlanCmd(mode="TRACK", target_speed=1.8, lookahead=(8.0, -16.0), gear=1, reason="23_closeup#5")
            task._apply_visual_yield(obs_stuck, cmd, dt=0.1, frame_id=1000 + i)
            if task.state == "RECOVER_BACK":
                break
        self.assertEqual(task.state, "RECOVER_BACK")

    def test_replace_pending_mailbox_and_lockfree_unified_clearance(self) -> None:
        """验证单槽最新帧邮箱零积压、无锁并行检测以及前/后/转弯内侧一体化净距。"""
        import time
        from vla_scenarios.core.ocr_engine import AsyncOCRWorker

        # 1) replace_pending=True 正在忙时覆盖最新帧，绝不丢掉最新一帧且不积压旧帧
        seen: list[int] = []
        started = threading.Event()
        release = threading.Event()

        def _slow_fn(x: int) -> int:
            seen.append(x)
            if x == 1:
                started.set()
                release.wait(timeout=1.0)
            return x

        worker = AsyncOCRWorker(_slow_fn, name="test_mailbox")
        try:
            self.assertTrue(worker.submit(1, replace_pending=True))
            self.assertTrue(started.wait(timeout=1.0))
            self.assertTrue(worker.submit(2, replace_pending=True))
            self.assertTrue(worker.submit(3, replace_pending=True))
            self.assertTrue(worker.submit(4, replace_pending=True))
            release.set()
            worker.wait_idle(timeout=1.0) if hasattr(worker, "wait_idle") and False else worker.wait_idle(timeout_s=1.0)
            self.assertEqual(seen, [1, 4])
            self.assertEqual(worker.completed_count, 2)
            self.assertGreaterEqual(worker.avg_ms, 0.0)
        finally:
            worker.close()

        # 2) update_tracks_fast 在锁外调用检测器，且一体化计算转弯内侧 vis_side_left_* 净距
        lock = threading.Lock()
        lock_held_during_det = {"flag": False}

        class _LockCheckDet:
            def detect_vehicles_batch(self, items, *, attach_plaques=True, include_hazards=False):
                if lock.locked():
                    lock_held_during_det["flag"] = True
                out = []
                for _bgr, role in items:
                    if role == "left":
                        # 左侧相机 (pos_y=+1.09, ori_z=270° -> 朝 +Y，相机右方为 +X 车头方向)：
                        # u=472, v=434 -> depth≈1.21m, ego_left≈2.30m ∈ [0.85,2.55], ego_fwd≈+1.50m ∈ [0.1,3.6] -> 命中转弯内侧防撞包络！
                        out.append(([VisualDetection(cls_name="car", conf=0.9, bbox=(430, 320, 514, 434))], []))
                    else:
                        out.append(([], []))
                return out

        trk = WorldVehicleTracker(_LockCheckDet(), _CountingOCR(), [_fz_zone()])
        cam_l = CameraCalibration(
            cam_id="2", role="left", pos_x=0.0, pos_y=1.09, pos_z=1.91,
            ori_z_deg=270.0, width=640, height=480, fx=123.17, fy=123.17, cx=320.0, cy=240.0,
        )
        img = np.full((480, 640, 3), 120, dtype=np.uint8)
        frames = [SimpleNamespace(id="2", frame=img)]
        trk.update_tracks_fast(
            0.0, 0.0, 0.0, frames, {"2": cam_l}, frame_id=1,
            run_ocr=False, classify_attributes=False, turn_side="left", lock=lock,
        )
        self.assertFalse(lock_held_during_det["flag"])
        self.assertTrue(trk.front_clearance_tag.startswith("vis_side_left_"))
        self.assertLess(trk.front_min_clearance_m, 2.0)

    def test_parallel_batch_yolo_parity_if_model_present(self) -> None:
        """若本地 yolov8n.onnx 存在，验证 4 路并行 detect_vehicles_batch 与单路 detect_vehicles 逐框一致。"""
        from vla_scenarios.core.vision_det import YOLOv8ONNXDetector

        det = YOLOv8ONNXDetector()
        if not det.available:
            self.skipTest("yolov8n.onnx not found")
        try:
            img = np.full((480, 640, 3), 128, dtype=np.uint8)
            items = [(img, "front"), (img, "right"), (img, "left"), (img, "rear")]
            batch_res = det.detect_vehicles_batch(items, attach_plaques=False, include_hazards=True)
            self.assertEqual(len(batch_res), 4)
            for (bgr, role), (dets_b, _hz) in zip(items, batch_res):
                dets_s = det.detect_vehicles(bgr, cam_role=role, attach_plaques=False)
                self.assertEqual([(d.cls_name, d.bbox) for d in dets_b], [(d.cls_name, d.bbox) for d in dets_s])
        finally:
            det.close()

    def test_offline_ocr_nospin_init_runs_cleanly(self) -> None:
        """验证 RapidOCR 无自旋补丁保持 staticmethod 语义且首次懒加载推理零异常。"""
        from vla_scenarios.core.ocr_engine import OfflineOCREngine

        ocr = OfflineOCREngine()
        img = np.full((64, 160, 3), 240, dtype=np.uint8)
        res = ocr.run(img)
        self.assertIsInstance(res, list)


if __name__ == "__main__":
    unittest.main()
