"""P1/P2 回归：圆弧 VO 预测、NPC 环流方向、中心通道虚假簇过滤、far-recall OCR 接口。"""

from __future__ import annotations

import math
import unittest

from vla_scenarios.core.control_bridge import StaticBox2D
from vla_scenarios.core.traffic_map import DynamicTrafficMap
from vla_scenarios.core.world_tracker import (
    TrackedVehicle,
    WorldVehicleTracker,
    predict_dynamic_npc_risk,
)


def _zone() -> StaticBox2D:
    return StaticBox2D(
        id="fz", name="fz", kind="FUNCTION_ZONE", x=0.0, y=0.0, z=0.0, yaw_rad=0.0, length=50.0, width=50.0
    )


class TestP1P2(unittest.TestCase):
    def test_arc_prediction_catches_left_turn_conflict(self) -> None:
        npc = [(2.0, 7.0, 0.0, -2.0, 1.0, 10)]
        kw = dict(current_time=1.0, current_frame=10, horizon_s=2.4)
        straight = predict_dynamic_npc_risk(0.0, 0.0, 0.0, 2.5, npc, **kw)
        arc = predict_dynamic_npc_risk(0.0, 0.0, 0.0, 2.5, npc, ego_yaw_rate=0.6, **kw)
        self.assertFalse(straight["cross_threat"] or straight["head_on_threat"])
        self.assertTrue(arc["cross_threat"] or arc["head_on_threat"])

    def test_flow_sense_ccw_cw(self) -> None:
        reg = _zone()
        for sense in (+1, -1):
            tm = DynamicTrafficMap()
            for k in range(16):
                a0 = k * math.pi / 8.0
                a1 = a0 + 0.2
                x0, y0 = 14.0 * math.cos(a0), 14.0 * math.sin(a0)
                x1, y1 = 14.0 * math.cos(a1), 14.0 * math.sin(a1)
                vx = sense * -3.2 * math.sin(a0)
                vy = sense * 3.2 * math.cos(a0)
                tm._add_segment(x0, y0, x1, y1, vx, vy, 3.2)
            self.assertEqual(tm.estimate_npc_flow_sense(reg), sense)

    def test_inner_ghost_filter(self) -> None:
        trk = WorldVehicleTracker.__new__(WorldVehicleTracker)
        trk.regions = [_zone()]
        ghost = TrackedVehicle(track_id=1, x=10.6, y=-2.4, seen_frames=5, max_disp=1.2)
        outer = TrackedVehicle(track_id=2, x=17.6, y=0.6, seen_frames=5, max_disp=1.0)
        transient_plq = TrackedVehicle(track_id=3, x=10.8, y=2.8, seen_frames=5, max_disp=1.2, has_plaque_hits=2)
        confirmed_inner = TrackedVehicle(
            track_id=5, x=10.6, y=-2.4, seen_frames=12, max_disp=0.4, has_plaque_hits=2, static_confirmed=True
        )
        wander = TrackedVehicle(track_id=4, x=17.6, y=8.0, seen_frames=6, max_disp=3.6)
        self.assertTrue(trk.is_inner_ghost(ghost))
        self.assertFalse(trk.is_inner_ghost(outer))
        self.assertTrue(trk.is_inner_ghost(transient_plq))
        self.assertFalse(trk.is_inner_ghost(confirmed_inner))
        self.assertTrue(trk.is_inner_ghost(wander))

    def test_static_hazards_persist_across_episode(self) -> None:
        from vla_scenarios.core.world_tracker import TrackedHazard

        trk = WorldVehicleTracker.__new__(WorldVehicleTracker)
        trk.tracks = []
        trk.hazards = [TrackedHazard(x=6.5, y=0.3, kind="barrier", seen_count=3, last_frame=200)]
        boxes = trk.export_static_obstacle_boxes(current_frame=2000)
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0].kind, "VIS_HAZARD")

    def test_far_recall_signature(self) -> None:
        import inspect

        from vla_scenarios.core.ocr_engine import OfflineOCREngine

        self.assertIn("far_recall", inspect.signature(OfflineOCREngine.read_vehicle_sticker).parameters)

    def test_merge_never_corrupts_far_car_attributes(self) -> None:
        trk = WorldVehicleTracker.__new__(WorldVehicleTracker)
        trk.regions = [_zone()]
        tri = TrackedVehicle(track_id=1, x=16.0, y=1.0, seen_frames=15, has_plaque_hits=4)
        tri.id_votes["C-01"] = 2.8
        tri.body_color_votes["green"] = 10.0
        tri.type_votes["tricycle"] = 10.0
        car = TrackedVehicle(track_id=2, x=8.0, y=-17.0, seen_frames=50, has_plaque_hits=3)
        car.id_votes["C-01"] = 1.9
        car.id_votes["C-03"] = 1.1
        car.body_color_votes["blue"] = 50.0
        car.type_votes["car"] = 50.0
        trk.tracks = [tri, car]
        merged = trk.merge_duplicate_id_tracks()
        by_id = {m.best_id()[0]: m for m in merged}
        self.assertIn("C-01", by_id)
        self.assertEqual(by_id["C-01"].best_vehicle_type()[0], "tricycle")
        self.assertEqual(by_id["C-01"].best_body_color()[0], "green")
        self.assertIn("C-03", by_id)
        self.assertEqual(by_id["C-03"].best_vehicle_type()[0], "car")


if __name__ == "__main__":
    unittest.main()
