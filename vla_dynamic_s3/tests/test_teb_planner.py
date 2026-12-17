"""TEB 滚动时域局部规划器场景回归测试（复现 2.2(三)/2.3(三) 实测碰撞与卡死工况）。"""

from __future__ import annotations

import math
import time
import unittest
from types import SimpleNamespace

from vla_scenarios.core.control_bridge import StaticBox2D, cumulative_arc_lengths, resample_polyline

from vla_dynamic_s3.teb_local_planner_s3 import TebParams, TimedElasticBandPlanner


def _line(x0: float, y0: float, x1: float, y1: float) -> tuple[list, list]:
    pts = resample_polyline([(x0, y0), (x1, y1)], step=0.5)
    return pts, cumulative_arc_lengths(pts)


class TestTebLocalPlanner(unittest.TestCase):
    def setUp(self) -> None:
        self.teb = TimedElasticBandPlanner(TebParams())

    def test_head_on_npc_on_same_lane_swerves_instead_of_waiting_to_be_hit(self) -> None:
        """复现 210220.log：同车道迎面 NPC 卡车。原地停车必被撞，TEB 必须选择横向让开的同伦类。"""
        path, s = _line(29.6, 36.1, 4.0, 36.1)
        npc = [(7.0, 35.8, 3.45, 0.0, 71.2, 1080)]
        res = self.teb.plan(29.6, 36.1, math.pi, 1.2, path, s, 0, 2.4, moving_npcs=npc, now_t=71.2, now_frame=1080)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertNotEqual(res.mode, "emergency")
        self.assertEqual(res.mode, "track")
        self.assertGreaterEqual(abs(res.lat_target), 1.5)
        self.assertGreaterEqual(res.min_dyn_gap, 0.4)

    def test_crossing_npc_at_23_gate_waits_then_goes(self) -> None:
        """复现 2.3(三) 闸门：NPC 沿 x≈19.5 南下横穿。TEB 必须停车/减速让其先过（不倒车、不硬闯）。"""
        path, s = _line(26.0, -4.0, 8.0, -4.0)
        npc = [(19.5, 6.0, 0.0, -3.5, 10.0, 150)]
        res = self.teb.plan(26.0, -4.0, math.pi, 0.0, path, s, 0, 2.4, moving_npcs=npc, now_t=10.0, now_frame=150)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertIn(res.mode, ("stop", "track"))
        self.assertGreaterEqual(res.min_dyn_gap, 0.4)
        if res.mode == "track":
            self.assertLess(res.v_cmd, 1.2)  # 若不停也必须明显减速让行
        # NPC 已南下驶离后，应恢复全速前进
        npc_gone = [(19.5, -14.0, 0.0, -3.5, 13.0, 195)]
        res2 = self.teb.plan(26.0, -4.0, math.pi, 0.0, path, s, 0, 2.4, moving_npcs=npc_gone, now_t=13.0, now_frame=195)
        assert res2 is not None
        self.assertEqual(res2.mode, "track")
        self.assertGreaterEqual(res2.v_cmd, 2.0)

    def test_static_car_blocking_ring_is_bypassed_laterally(self) -> None:
        """内环上停放的静态车：TEB 直接横向绕行，而不是刹停->倒车。"""
        path, s = _line(0.0, 0.0, -20.0, 0.0)
        car = StaticBox2D("car", "car", "VIS_CAR", -11.0, 0.0, 0.0, 0.0, 4.4, 1.9)
        res = self.teb.plan(0.0, 0.0, math.pi, 1.5, path, s, 0, 2.4, static_obs=[car])
        assert res is not None
        self.assertEqual(res.mode, "track")
        self.assertGreaterEqual(abs(res.lat_target), 1.5)
        self.assertGreaterEqual(res.min_static_gap, 0.3)

    def test_npc_will_hit_stationary_ego_triggers_safe_reverse(self) -> None:
        """自车停在 NPC 车道边且前方被静物堵死：停车会被擦撞 => 时空校验后倒车避让。"""
        path, s = _line(0.0, 0.0, -20.0, 0.0)
        wall_l = StaticBox2D("wl", "wl", "FENCE", -6.0, 3.0, 0.0, 0.0, 14.0, 1.0)
        wall_r = StaticBox2D("wr", "wr", "FENCE", -6.0, -3.0, 0.0, 0.0, 14.0, 1.0)
        block = StaticBox2D("b", "b", "VIS_CAR", -6.0, 0.0, 0.0, 0.0, 2.0, 5.0)
        # NPC 从前方斜穿下来正对自车车头
        npc = [(-3.0, 0.0, 3.0, 0.0, 5.0, 75)]
        res = self.teb.plan(0.0, 0.0, math.pi, 0.0, path, s, 0, 2.0, static_obs=[wall_l, wall_r, block], moving_npcs=npc, now_t=5.0, now_frame=75)
        assert res is not None
        self.assertIn(res.mode, ("reverse", "emergency"))

    def test_reverse_not_deadlocked_when_front_already_close_to_static_obstacle(self) -> None:
        """复现 224158.log 63s 死锁：自车停在静态车前 0.15m（k=0 时车头已贴近 st_gap<0），后方空旷时必须允许安全直线倒车 >=1.6m。"""
        front_car = StaticBox2D("front", "front", "VIS_CAR", 2.9, 0.0, 0.0, 0.0, 3.1, 1.95)
        rev_len = self.teb.plan_reverse_only(0.0, 0.0, 0.0, static_obs=[front_car])
        self.assertGreaterEqual(rev_len, 1.6)

        # 但若正后方 1.5m 内紧贴静态墙，则禁止向后盲撞
        rear_wall = StaticBox2D("rw", "rw", "BUILDING", -2.5, 0.0, 0.0, 0.0, 1.0, 4.0)
        rev_blocked = self.teb.plan_reverse_only(0.0, 0.0, 0.0, static_obs=[front_car, rear_wall])
        self.assertEqual(rev_blocked, 0.0)

    def test_runtime_budget_per_frame(self) -> None:
        """每帧规划耗时需远低于 15Hz 控制周期（66ms）。"""
        path, s = _line(29.6, 36.1, 4.0, 36.1)
        npc = [(7.0, 35.8, 3.45, 0.0, 71.2, 1080), (40.0, 20.0, 0.0, 3.0, 71.2, 1080)]
        obs = [StaticBox2D(f"c{i}", "c", "VIS_CAR", 10.0 + 3.0 * i, 30.0, 0.0, 0.0, 4.4, 1.9) for i in range(12)]
        self.teb.plan(29.6, 36.1, math.pi, 1.2, path, s, 0, 2.4, static_obs=obs, moving_npcs=npc, now_t=71.2)
        t0 = time.perf_counter()
        for _ in range(10):
            self.teb.plan(29.6, 36.1, math.pi, 1.2, path, s, 0, 2.4, static_obs=obs, moving_npcs=npc, now_t=71.2)
        avg_ms = (time.perf_counter() - t0) * 100.0
        print(f"[TEB BENCH] avg={avg_ms:.1f}ms/frame")
        self.assertLess(avg_ms, 45.0)

    def test_far_horizon_npc_only_holds_stop_without_false_reverse(self) -> None:
        """t<=2.8s 原地停车绝对安全、仅 t>3s 远期外推存疑时，必须保持 D 挡稳停让行，不得误触发 reverse_dyn。"""
        path, s = _line(0.0, 0.0, 20.0, 0.0)
        wall_l = StaticBox2D("wl", "wl", "VIS_CAR", 6.0, 3.0, 0.0, 0.0, 14.0, 1.2)
        wall_r = StaticBox2D("wr", "wr", "VIS_CAR", 6.0, -3.0, 0.0, 0.0, 14.0, 1.2)
        block = StaticBox2D("b", "b", "VIS_CAR", 6.0, 0.0, 0.0, 0.0, 2.0, 5.2)
        npc = [(-13.0, 0.0, 2.5, 0.0, 10.0, 150)]
        res = self.teb.plan(
            0.0, 0.0, 0.0, 0.0, path, s, 0, 2.0, static_obs=[wall_l, wall_r, block], moving_npcs=npc, now_t=10.0, now_frame=150
        )
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.mode, "stop")


if __name__ == "__main__":
    unittest.main()
