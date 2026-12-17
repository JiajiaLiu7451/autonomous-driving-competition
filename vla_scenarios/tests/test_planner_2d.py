"""单元测试：验证 2D 园区 A* 绕楼、不切角、起点修正与封闭死路显式失败（绝不退回穿楼直线）。"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vla_scenarios.core.control_bridge import StaticBox2D, obb_corners, obb_overlap  # noqa: E402
from vla_scenarios.core.planner_2d import CampusPlanner2D  # noqa: E402


class TestCampusPlanner2D(unittest.TestCase):
    def test_route_around_center_building(self) -> None:
        bld = StaticBox2D("B1", "园区大楼", "BUILDING", x=20.0, y=0.0, z=0.0, yaw_rad=0.0, length=12.0, width=10.0, height=15.0)
        planner = CampusPlanner2D([bld], resolution=0.8, inflate_m=1.6)
        res = planner.plan((0.0, 0.0), (40.0, 0.0))
        self.assertTrue(res.ok, res.reason)
        self.assertTrue(res.used_astar)
        self.assertGreater(len(res.points), 15)

        # 验证路径每一点用真实车身 OBB 均不撞楼
        bld_poly = bld.corners()
        for i in range(len(res.points) - 1):
            p0, p1 = res.points[i], res.points[i + 1]
            yaw = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
            ego_poly = obb_corners(p0[0], p0[1], yaw, 4.6, 1.92)
            self.assertFalse(obb_overlap(ego_poly, bld_poly), f"路径点 {p0} 与建筑发生碰撞")

    def test_sealed_wall_never_falls_back_to_straight_line(self) -> None:
        # 围绕终点完全封死的四面墙
        walls = [
            StaticBox2D("W1", "W1", "BUILDING", x=20.0, y=5.0, z=0.0, yaw_rad=0.0, length=14.0, width=2.0),
            StaticBox2D("W2", "W2", "BUILDING", x=20.0, y=-5.0, z=0.0, yaw_rad=0.0, length=14.0, width=2.0),
            StaticBox2D("W3", "W3", "BUILDING", x=14.0, y=0.0, z=0.0, yaw_rad=0.0, length=2.0, width=12.0),
            StaticBox2D("W4", "W4", "BUILDING", x=26.0, y=0.0, z=0.0, yaw_rad=0.0, length=2.0, width=12.0),
        ]
        planner = CampusPlanner2D(walls, resolution=0.8, inflate_m=1.5)
        res = planner.plan((0.0, 0.0), (20.0, 0.0), max_nodes=4000)
        self.assertFalse(res.ok)
        self.assertEqual(res.points, [])


if __name__ == "__main__":
    unittest.main()
