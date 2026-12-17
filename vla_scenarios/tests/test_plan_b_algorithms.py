"""方案 B 核心开源算法与离线端侧模型单元测试：Reeds-Shepp / HyperLPR 四点矫正 / ByteTrack 匈牙利+卡尔曼 / NBV+TSP / MobileCLIP2-S0 / Qwen2.5-0.5B。"""

from __future__ import annotations

import math
import unittest

import cv2
import numpy as np

from vla_scenarios.core.control_bridge import StaticBox2D
from vla_scenarios.core.local_llm import OfflineLocalLLM
from vla_scenarios.core.ocr_engine import _enhance_plaque_clahe, _rectify_yellow_plaque
from vla_scenarios.core.open_vocab_vlm import OfflineOpenVocabVLM
from vla_scenarios.core.planner_2d import CampusPlanner2D
from vla_scenarios.core.reeds_shepp import plan_reeds_shepp_paths, split_rs_segments
from vla_scenarios.core.traffic_map import DynamicTrafficMap
from vla_scenarios.core.world_tracker import (
    TrackedVehicle,
    WorldVehicleTracker,
    _hungarian_min_cost,
    predict_dynamic_npc_risk,
)
from vla_scenarios.tasks.base_vla_task import plan_nbv_tsp_tour


class _DummyDet:
    available = False

    def detect_vehicles(self, *args, **kwargs):
        return []


class _DummyOCR:
    def read_vehicle_sticker(self, *args, **kwargs):
        return None, 0.0, ""


class TestPlanBAlgorithms(unittest.TestCase):
    def test_reeds_shepp_exact_alignment(self) -> None:
        paths = plan_reeds_shepp_paths(
            (0.0, 0.0, 0.0),
            (12.0, 8.0, math.pi / 2.0),
            min_radius_m=5.5,
            allow_reverse=True,
        )
        self.assertTrue(len(paths) >= 1)
        best = paths[0]
        self.assertAlmostEqual(best.xs[-1], 12.0, delta=0.25)
        self.assertAlmostEqual(best.ys[-1], 8.0, delta=0.25)
        dyaw = math.atan2(math.sin(best.yaws[-1] - math.pi / 2.0), math.cos(best.yaws[-1] - math.pi / 2.0))
        self.assertLess(abs(dyaw), 0.12)
        segs = split_rs_segments(best)
        self.assertTrue(len(segs) >= 1)

    def test_hyperlpr_yellow_plaque_rectification(self) -> None:
        # 构造一张倾斜 28° 的黄色车顶牌合成图，验证四点透视拉正输出横向清晰裁切
        canvas = np.full((90, 140, 3), 50, dtype=np.uint8)
        poly = np.array([[28, 36], [108, 16], [116, 44], [36, 64]], dtype=np.int32)
        cv2.fillConvexPoly(canvas, poly, (0, 215, 245))  # BGR 亮黄
        rect = _rectify_yellow_plaque(canvas)
        self.assertIsNotNone(rect)
        assert rect is not None
        self.assertGreater(rect.shape[1], rect.shape[0])
        self.assertGreaterEqual(rect.shape[0], 60)

    def test_hungarian_and_kalman_npc_and_boundary_fp_fix(self) -> None:
        cost = np.array([[1.0, 9.0, 8.0], [9.0, 2.0, 7.0], [8.0, 7.0, 0.5]])
        pairs = sorted(_hungarian_min_cost(cost))
        self.assertEqual(pairs, [(0, 0), (1, 1), (2, 2)])

        normal_reg = StaticBox2D("n1", "NORMAL_PARKING", "NORMAL_PARKING", 26.2, 0.0, 0.0, 0.0, 30.0, 6.0)
        rest_reg = StaticBox2D("r1", "RESTRICTED_PARKING", "RESTRICTED_PARKING", 26.2, 21.9, 0.0, 0.0, 30.0, 30.0)
        tracker = WorldVehicleTracker(_DummyDet(), _DummyOCR(), [normal_reg, rest_reg])

        # 模拟移动 NPC 连续 4 帧沿 +X 以 ~6 m/s 行驶（即使偶发蹭到 1 帧背景黄牌）-> 卡尔曼速度立即判为 is_moving_npc
        for step in range(4):
            tracker._associate_batch_hungarian([(10.0 + step * 0.45, 20.0, 1.0)], frame_id=10 + step)
        tracker.tracks[0].has_plaque_hits = 1
        self.assertEqual(len(tracker.tracks), 1)
        self.assertTrue(tracker.tracks[0].is_moving_npc)

        # 验证 NORMAL_PARKING 左端边界车 (10.1, -0.8) 不再被误判为区外违停
        edge_car = TrackedVehicle(track_id=99, x=10.1, y=-0.8)
        zone = tracker.classify_zone_membership(edge_car)
        self.assertTrue(zone["in_normal"])
        self.assertFalse(zone["illegal_parking"])

        # 验证主导前缀过滤：场内有 2 辆 B-xx 时，单帧低分误识 H-05 (0.76) 被自动滤除
        t1 = TrackedVehicle(track_id=101, x=35.0, y=18.0)
        t1.id_votes["B-01"] = 2.5
        t2 = TrackedVehicle(track_id=102, x=25.0, y=30.0)
        t2.id_votes["B-02"] = 3.0
        t3 = TrackedVehicle(track_id=103, x=15.0, y=20.0)
        t3.id_votes["H-05"] = 0.76
        tracker.tracks = [t1, t2, t3]
        merged = tracker.merge_duplicate_id_tracks()
        ids = [m.best_id()[0] for m in merged]
        self.assertEqual(sorted(i for i in ids if i), ["B-01", "B-02"])

        # 验证空间重复克隆吸收：同一辆车 (2.5m内，非紧凑正常车位) 主簇 C-06 (2.01) 吸收单帧误识克隆 C-05 (1.01) 与 C-08 (0.93)
        c6 = TrackedVehicle(track_id=201, x=15.4, y=20.7)
        c6.id_votes["C-06"] = 2.01
        c5_dup = TrackedVehicle(track_id=202, x=17.0, y=22.6)
        c5_dup.id_votes["C-05"] = 1.01
        c8_dup = TrackedVehicle(track_id=203, x=18.2, y=20.6)
        c8_dup.id_votes["C-08"] = 0.93
        tracker.tracks = [c5_dup, c8_dup, c6]
        merged_c = tracker.merge_duplicate_id_tracks()
        self.assertEqual([m.best_id()[0] for m in merged_c], ["C-06"])

        # 验证错前缀低分车牌即使 has_plaque_hits>=2 也绝不会在 merged 中复活（如 E-04 sc=0.68 vs 主导 C-xx）
        c4 = TrackedVehicle(track_id=204, x=15.5, y=21.1, has_plaque_hits=4)
        c4.id_votes["C-04"] = 3.21
        c1 = TrackedVehicle(track_id=205, x=5.8, y=17.4, has_plaque_hits=4)
        c1.id_votes["C-01"] = 3.27
        e4_bad = TrackedVehicle(track_id=206, x=19.2, y=20.5, has_plaque_hits=4)
        e4_bad.id_votes["E-04"] = 0.68
        tracker.tracks = [c4, c1, e4_bad]
        merged_e = tracker.merge_duplicate_id_tracks()
        self.assertEqual(sorted(m.best_id()[0] for m in merged_e if m.best_id()[0]), ["C-01", "C-04"])

        # 验证无前缀截断尾号被同类带前缀编号吸收（如同场有 B-06 时，06 sc=0.84 不得单独上报！）
        b6 = TrackedVehicle(track_id=207, x=32.6, y=16.7, has_plaque_hits=3)
        b6.id_votes["B-06"] = 1.01
        d6 = TrackedVehicle(track_id=208, x=33.9, y=15.8, has_plaque_hits=2)
        d6.id_votes["06"] = 0.84
        tracker.tracks = [b6, d6]
        merged_b6 = tracker.merge_duplicate_id_tracks()
        self.assertEqual([m.best_id()[0] for m in merged_b6 if m.best_id()[0]], ["B-06"])

    def test_nbv_tsp_tour_ordering(self) -> None:
        track_xy = {1: (30.0, 30.0), 2: (10.0, 10.0), 3: (20.0, 20.0), 4: (5.0, 5.0)}
        obs = [StaticBox2D("c1", "c1", "VIS_CAR", 15.0, 10.0, 0.0, 0.0, 4.0, 4.0)]
        tour = plan_nbv_tsp_tour((0.0, 0.0), [1, 2, 3, 4], track_xy, obs, standoff_m=5.0)
        self.assertEqual(len(tour), 4)
        # 应从最近的 track#4 (5,5) 开始，最远 track#1 (30,30) 结尾
        self.assertEqual(tour[0][0], 4)
        self.assertEqual(tour[-1][0], 1)

    def test_mobileclip2_if_downloaded(self) -> None:
        vlm = OfflineOpenVocabVLM()
        if not vlm.available:
            self.skipTest("MobileCLIP2-S0 weights not yet downloaded")
        # 构造纯蓝小图验证零样本颜色与车型通路零异常
        blue_img = np.full((120, 160, 3), (220, 60, 20), dtype=np.uint8)
        col, c_conf = vlm.classify_body_color(blue_img)
        vt, v_conf = vlm.classify_vehicle_type(blue_img)
        self.assertEqual(col, "blue")
        self.assertGreater(c_conf, 0.25)
        self.assertNotEqual(vt, "unknown")
        self.assertGreater(v_conf, 0.0)

    def test_qwen_llm_if_downloaded(self) -> None:
        llm = OfflineLocalLLM()
        if not llm.available:
            self.skipTest("Qwen2.5-0.5B GGUF / llama.cpp binary not yet downloaded")
        rules = llm.parse_compliance_rules_llm("R01 不允许蓝色小轿车\nR02 禁止三轮车")
        self.assertIsNotNone(rules)
        assert rules is not None
        self.assertGreaterEqual(len(rules), 2)
        self.assertEqual(rules[0].rule_code, "R01")

    def test_vo_ttc_and_st_occupancy_and_clahe(self) -> None:
        # 1) 横穿 NPC (ego 沿 +X 3 m/s，NPC 在 (5, -5) 以 +Y 5 m/s 横穿，t=1.0s 交汇于 (5, 0) 附近) -> 应提前礼让
        vo_cross = predict_dynamic_npc_risk(
            0.0, 0.0, 0.0, 3.0,
            [(4.5, -5.0, 0.0, 5.0, 10.0, 100)],
            current_time=10.0,
            current_frame=100,
        )
        self.assertTrue(vo_cross["cross_threat"])
        self.assertFalse(vo_cross["rear_threat"])
        self.assertLess(vo_cross["safe_speed_cap"], 2.0)

        # 2) 后方高速追近 NPC (ego 在原点 1 m/s，NPC 在 (-6.5, 0.3) 以 +X 6 m/s 追来) -> rear_threat=True，严禁停死或倒车
        vo_rear = predict_dynamic_npc_risk(
            0.0, 0.0, 0.0, 1.0,
            [(-6.5, 0.3, 6.0, 0.0, 10.0, 100)],
            current_time=10.0,
            current_frame=100,
        )
        self.assertTrue(vo_rear["rear_threat"])

        # 3) ST-Occupancy 动静分离：移动 NPC 与过期低置信幽灵绝不进入静态障碍图，真实静车保留
        tracker = WorldVehicleTracker(_DummyDet(), _DummyOCR(), [])
        t_static = TrackedVehicle(track_id=1, x=15.0, y=5.0, seen_frames=6, best_depth_m=6.0, last_seen_frame=200)
        t_npc = TrackedVehicle(track_id=2, x=10.0, y=0.0, vx=4.5, vy=0.0, max_disp=6.0, seen_frames=5, best_depth_m=5.0, last_seen_frame=200)
        t_ghost = TrackedVehicle(track_id=3, x=0.0, y=0.0, seen_frames=3, best_depth_m=8.0, last_seen_frame=20)
        tracker.tracks = [t_static, t_npc, t_ghost]
        boxes = tracker.export_static_obstacle_boxes(current_frame=205)
        self.assertEqual([b.id for b in boxes], ["vis_car_1"])

        # 4) 近中景锚定防误杀回归：静止停放车先在 16m 远景剧烈漂移 4.5m，再进入 <=12.8m 稳定观测 5 帧 -> 绝不被误杀为移动 NPC！
        tracker_anchor = WorldVehicleTracker(_DummyDet(), _DummyOCR(), [])
        tracker_anchor._associate_batch_hungarian([(21.5, 1.0, 0.3, 16.0, 0.2)], frame_id=1, timestamp=1.0)
        tracker_anchor._associate_batch_hungarian([(19.0, 1.0, 0.4, 14.5, 0.2)], frame_id=5, timestamp=1.25)
        for k in range(5):
            tracker_anchor._associate_batch_hungarian(
                [(17.0 + 0.1 * (k % 2), 1.0, 1.0, 7.5, 0.1)],
                frame_id=10 + k * 4,
                timestamp=1.5 + k * 0.25,
            )
        near_trks = [t for t in tracker_anchor.tracks if abs(t.x - 17.0) < 2.0]
        self.assertTrue(len(near_trks) >= 1)
        self.assertFalse(near_trks[0].is_moving_npc)
        self.assertTrue(near_trks[0].static_confirmed)

        # 5) LAB CLAHE 超分增强输出保持同尺寸有效 BGR 图像
        patch = np.full((32, 64, 3), (40, 190, 210), dtype=np.uint8)
        out = _enhance_plaque_clahe(patch)
        self.assertEqual(out.shape, patch.shape)

    def test_dynamic_traffic_map_safe_ring_and_gap_and_astar(self) -> None:
        tmap = DynamicTrafficMap()
        fz = StaticBox2D("fz", "FUNCTION_ZONE", "FUNCTION_ZONE", 0.0, 0.0, 0.0, 0.0, 50.0, 50.0)
        # 模拟 NPC 沿 x=+12m 东侧走廊从 y=+12 驶向 y=-12（速度 5 m/s）
        for k in range(10):
            tmap.record_npc_sample(1, 12.0, 12.0 - k * 2.5, 0.0, -5.0, 1.0 + k * 0.5)
        self.assertTrue(tmap.has_dynamic_traffic)
        self.assertGreater(tmap.traffic_risk_at(12.0, 0.0), 0.8)
        self.assertLess(tmap.traffic_risk_at(7.0, 0.0), 0.05)

        # 自动偏移巡检环应避开 ±12m NPC 带（落在 <=8.5m 安全内环）
        hl_s, hw_s, r_npc = tmap.pick_safe_patrol_ring(fz)
        self.assertIsNotNone(r_npc)
        self.assertLessEqual(hl_s, 8.6)
        self.assertLessEqual(hw_s, 8.6)

        # 间隙评估：NPC 在 (12, 8) 以 -5 m/s 驶向 (12, 0) -> 1.6s 后到达 -> 当前禁止穿越
        safe_now, ttc = tmap.evaluate_crossing_gap((12.0, 0.0), [(12.0, 8.0, 0.0, -5.0, 10.0, 100)], 10.0)
        self.assertFalse(safe_now)
        self.assertLess(ttc, 2.5)
        # NPC 已驶过远离至 (12, -8) -> 安全放行
        safe_after, _ = tmap.evaluate_crossing_gap((12.0, 0.0), [(12.0, -8.0, 0.0, -5.0, 10.0, 100)], 10.0)
        self.assertTrue(safe_after)

        # CampusPlanner2D 接入交通热力软代价层后应自动绕开 x=+12m 高风险 NPC 车道
        planner = CampusPlanner2D([], resolution=1.0, inflate_m=1.2, soft_buffer_m=0.5)
        res = planner.plan((12.0, 10.0), (12.0, -10.0), soft_cost_fn=tmap.traffic_risk_at, soft_cost_weight=10.0)
        self.assertTrue(res.ok)
        self.assertTrue(res.used_astar)
        mid_xs = [p[0] for p in res.points[3:-3]]
        self.assertTrue(any(abs(x - 12.0) >= 2.5 for x in mid_xs))


if __name__ == "__main__":
    unittest.main()
