"""单元测试：校验相机针孔投影、贴纸编号规范化、蛇形全覆盖巡检路径与任务路由。"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vla_scenarios.core.camera_proj import CameraCalibration, pixel_to_ground_world, world_to_pixel  # noqa: E402
from vla_scenarios.core.control_bridge import StaticBox2D, dist  # noqa: E402
from vla_scenarios.core.ocr_engine import normalize_sticker_id  # noqa: E402
from vla_scenarios.tasks.base_vla_task import build_serpentine_patrol_path  # noqa: E402


class TestCameraAndPatrol(unittest.TestCase):
    def test_pinhole_ground_roundtrip(self) -> None:
        cam_front = CameraCalibration(
            cam_id="0", role="front", width=640, height=480,
            fx=184.752, fy=138.564, cx=320.0, cy=240.0,
            pos_x=1.67, pos_y=0.0, pos_z=1.91, ori_z_deg=0.0,
        )
        # 自车在 (0,0) 朝北 (+Y, yaw=pi/2)，目标在 (3.0, 11.67, 0.0) -> 相机前方 10m、右侧 3m
        proj = world_to_pixel(3.0, 11.67, 0.0, 0.0, 0.0, math.pi / 2.0, cam_front, yaw_sign=-1.0)
        self.assertIsNotNone(proj)
        assert proj is not None
        u, v, depth = proj
        self.assertAlmostEqual(depth, 10.0, places=2)
        back = pixel_to_ground_world(u, v, 0.0, 0.0, math.pi / 2.0, cam_front, plane_z=0.0, yaw_sign=-1.0)
        self.assertIsNotNone(back)
        assert back is not None
        self.assertAlmostEqual(back[0], 3.0, places=2)
        self.assertAlmostEqual(back[1], 11.67, places=2)

    def test_sticker_id_normalization(self) -> None:
        self.assertEqual(normalize_sticker_id("B-01")[0], "B-01")
        self.assertEqual(normalize_sticker_id(" c - 02 ")[0], "C-02")
        self.assertEqual(normalize_sticker_id("C-O2")[0], "C-02")
        self.assertEqual(normalize_sticker_id("B05")[0], "B-05")
        self.assertEqual(normalize_sticker_id("27")[0], "27")
        self.assertIsNone(normalize_sticker_id("50-5")[0])
        self.assertIsNone(normalize_sticker_id("三山0")[0])

    def test_serpentine_coverage_radius(self) -> None:
        reg = StaticBox2D("R1", "FUNCTION_ZONE", "FUNCTION_ZONE", x=0.0, y=0.0, z=0.0, yaw_rad=0.0, length=50.0, width=50.0)
        path, s_tab = build_serpentine_patrol_path(34.0, -4.0, [reg], lane_spacing_m=11.0, inset_m=4.8)
        self.assertGreater(len(path), 80)
        # 验证 50×50m 区域内部抽样网格的任意点到巡检线的最近距离均 <= 7.5m（保证贴纸清晰可读）
        max_min_d = 0.0
        for gx in range(-20, 21, 5):
            for gy in range(-20, 21, 5):
                md = min(dist(gx, gy, px, py) for px, py in path)
                max_min_d = max(max_min_d, md)
        self.assertLessEqual(max_min_d, 7.5)


if __name__ == "__main__":
    unittest.main()
