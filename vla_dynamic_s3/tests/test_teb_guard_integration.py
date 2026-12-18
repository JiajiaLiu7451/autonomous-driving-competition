"""TEB 守护层与 2.3(三) 任务状态机的集成回归（防止再次出现 KeyError 类在线崩溃）。"""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

from vla_scenarios.core.control_bridge import PlanCmd, StaticBox2D, cumulative_arc_lengths, resample_polyline
from vla_scenarios.core.traffic_map import DynamicTrafficMap
from vla_scenarios.core.world_tracker import WorldVehicleTracker

from vla_dynamic_s3.bezier_planner_s3 import build_flow_aligned_bezier_sanctuary_ring
from vla_dynamic_s3.config_s3 import Stage3BezierParams, make_stage3_vla_config
from vla_dynamic_s3.task_22_stage3 import Task22Stage3Bezier
from vla_dynamic_s3.task_23_stage3 import Task23Stage3Bezier


class _FakeBridge:
    def __init__(self, regions: list) -> None:
        self.regions = regions
        self.buildings: list = []
        self.vla_cfg = make_stage3_vla_config(allow_cpu=True)
        self.calls = 0

    def track_polyline_cmd(self, obs, path, s_tab, hint, target_speed, *, loop=False, stop_at_end=False, reverse=False, reason=""):
        self.calls += 1
        la = path[min(4, len(path) - 1)]
        return PlanCmd(mode="TRACK", target_speed=target_speed, lookahead=la, gear=1, reason=reason), 0, float(s_tab[-1])


def _obs(x: float, y: float, yaw: float, v: float, t: float) -> SimpleNamespace:
    return SimpleNamespace(ego=SimpleNamespace(x=x, y=y, yaw=yaw, speed=v, gear=1, rear_x=x, rear_y=y), used_time=t, time_limit=200.0)


def _make_t23(npcs: list) -> Task23Stage3Bezier:
    fz = StaticBox2D("fz", "fz", "FUNCTION_ZONE", 0.0, 0.0, 0.0, 0.0, 50.0, 50.0)
    t = Task23Stage3Bezier.__new__(Task23Stage3Bezier)
    t.cfg = make_stage3_vla_config(allow_cpu=True)
    t.s3 = Stage3BezierParams()
    t.bridge = _FakeBridge([fz])
    t.traffic_map = DynamicTrafficMap()
    t.tracker = WorldVehicleTracker(SimpleNamespace(), SimpleNamespace(), [fz])
    t._tracker_lock = None
    t._ring_reg = fz
    t._fence_walls = []
    t._snap_static_obs = []
    t._snap_unread_centers = []
    t._snap_moving_npcs = npcs
    t._front_clr_m = math.inf
    t._front_clr_tag = ""
    t._front_blocker_xy = None
    t._rear_clr_m = math.inf
    t._post_recover_grace_s = 0.0
    t.state = "PATROL_SWEEP"
    pts = resample_polyline([(26.0, -4.0), (8.0, -4.0), (8.0, 8.0)], step=0.5)
    t._patrol_path = pts
    t._patrol_s = cumulative_arc_lengths(pts)
    t._patrol_hint = 0
    return t


class TestTebGuardIntegration(unittest.TestCase):
    def test_23_gate_crossing_npc_yields_without_crash(self) -> None:
        t = _make_t23([(19.5, 6.0, 0.0, -3.5, 10.0, 150)])
        cmd_in = PlanCmd(mode="TRACK", target_speed=2.4, lookahead=(22.0, -4.0), gear=1, reason="23s3_sanctuary_sweep")
        out = t._apply_stage3_avoidance(_obs(26.0, -4.0, math.pi, 0.0, 10.0), cmd_in, 0.067, 150)
        self.assertTrue(out.mode == "HOLD" or out.target_speed < 1.2)
        self.assertEqual(t.state, "PATROL_SWEEP")  # 移动 NPC 横穿：只让行，绝不倒车

    def test_physically_stuck_triggers_time_checked_reverse(self) -> None:
        """在有障碍卡滞（非闸门直行限通道）时，连续受阻/卡滞后必须触发时空校验安全的直线倒车。"""
        t = _make_t23([])
        pts = resample_polyline([(14.0, -4.0), (0.0, -4.0), (-8.0, 4.0)], step=0.5)
        t._patrol_path = pts
        t._patrol_s = cumulative_arc_lengths(pts)
        cmd_in = PlanCmd(mode="TRACK", target_speed=2.0, lookahead=(10.0, -4.0), gear=1, reason="23s3_sanctuary_sweep")
        for k in range(60):
            t._apply_stage3_avoidance(_obs(14.0, -4.0, math.pi, 0.0, 40.0 + 0.067 * k), cmd_in, 0.067, 600 + k)
            if t.state == "RECOVER_BACK":
                break
        self.assertEqual(t.state, "RECOVER_BACK")
        self.assertGreaterEqual(t._recover_target_back_m, 1.0)
        self.assertIn(t._recover_steer_side, (-1.0, 0.0, 1.0))

    def test_hold_and_reverse_cmds_pass_through_untouched(self) -> None:
        t = _make_t23([])
        hold = PlanCmd(mode="HOLD", target_speed=0.0, gear=1, reason="23s3_observe")
        self.assertIs(t._apply_stage3_avoidance(_obs(0.0, 0.0, 0.0, 0.0, 1.0), hold, 0.067, 10), hold)

    def test_22_safe_approach_uses_entry_path_reference(self) -> None:
        reg = StaticBox2D("rp", "rp", "RESTRICTED_PARKING", 26.2, 26.1, 0.0, 0.0, 40.0, 40.0)
        t = Task22Stage3Bezier.__new__(Task22Stage3Bezier)
        t.cfg = make_stage3_vla_config(allow_cpu=True)
        t.s3 = Stage3BezierParams()
        t.bridge = _FakeBridge([reg])
        t.traffic_map = DynamicTrafficMap()
        t.tracker = WorldVehicleTracker(SimpleNamespace(), SimpleNamespace(), [reg])
        t._tracker_lock = None
        t._primary_restricted = reg
        t._snap_static_obs = []
        t._snap_moving_npcs = []
        t._front_clr_m = math.inf
        t._front_clr_tag = ""
        t._front_blocker_xy = None
        t._rear_clr_m = math.inf
        t.state = "SAFE_APPROACH"
        pts = resample_polyline([(0.0, 0.0), (20.0, -6.3), (45.0, -6.3)], step=0.6)
        t._entry_path, t._entry_s, t._entry_hint = pts, cumulative_arc_lengths(pts), 0
        orig_la = (3.0, -1.0)
        cmd_in = PlanCmd(mode="TRACK", target_speed=2.4, lookahead=orig_la, gear=1, reason="22s3_safe_approach")
        out = t._apply_stage3_avoidance(_obs(0.0, 0.0, -0.3, 1.0, 5.0), cmd_in, 0.067, 75)
        self.assertEqual(out.mode, "TRACK")
        self.assertEqual(out.lookahead, orig_la)  # 无障碍时直接保留原生参考线预瞄几何
        # 无任何障碍时必须贴参考线行驶（场外接近段不得被边界规则误推成横向偏移，且不篡改原生几何 lookahead）
        self.assertIsNotNone(t._teb_last)
        assert t._teb_last is not None
        self.assertLess(abs(t._teb_last.lat_target), 0.1)

        # 有静态障碍挡路时才必须调用 track_polyline_cmd 切换至 TEB 横向绕行轨迹
        t._front_clr_m = 4.2
        t._front_clr_tag = "vis_car"
        t._front_blocker_xy = (10.0, -6.3)
        out_swerve = t._apply_stage3_avoidance(_obs(4.0, -6.3, 0.0, 1.2, 6.0), cmd_in, 0.067, 90)
        self.assertEqual(out_swerve.mode, "TRACK")
        self.assertGreater(t.bridge.calls, 0)

    def test_hold_and_gear_brake_keep_direct_steer_zero(self) -> None:
        """复现 224332.csv：_gear_interlock 减速制动与 _hold 必须强制 direct_steer=0.0，防止刹车满打轮扭歪 26°。"""
        t = _make_t23([])
        t._active_gear = 1
        obs = _obs(25.1, -4.05, -math.pi, 1.8, 10.7)
        rev_cmd = PlanCmd(mode="PARK", target_speed=1.35, lookahead=(28.0, -4.05), gear=2, reason="23s3_recover_rev")
        braking = t._gear_interlock(obs, rev_cmd, 0.067)
        self.assertEqual(braking.mode, "HOLD")
        self.assertEqual(braking.gear, 1)
        self.assertEqual(braking.direct_steer, 0.0)
        self.assertAlmostEqual(braking.path_yaw, -math.pi, places=4)

        hold_zero = t._hold(obs, 1, "23s3_gate_wait_npc")
        self.assertEqual(hold_zero.direct_steer, 0.0)
        self.assertAlmostEqual(hold_zero.path_yaw, -math.pi, places=4)

    def test_23_recover_outside_fence_preserves_gate_entry_waypoints(self) -> None:
        """复现 224332.log：自车仍在围栏外 (28.5, -2.2) 结束 RECOVER_BACK 时，必须重建含闸门通道的路径，绝不直穿实心围栏！"""
        fz = StaticBox2D("fz", "fz", "FUNCTION_ZONE", 0.0, 0.0, 0.0, 0.0, 50.0, 50.0)
        t = _make_t23([])
        t._ring_reg = fz
        t._ring_hlhw = (8.2, 8.2)
        t._flow_sense = -1
        t._flow_locked = False
        t._read_start_xy = (34.6, -4.05)
        t._sanctuary_path = []
        t._sanctuary_s = []
        t._sanctuary_hint = 0
        t._recover_return_state = "PATROL_SWEEP"
        t._recover_s = 3.0
        t._recover_start_xy = (26.5, -2.2)
        t._recover_target_back_m = 2.0
        t._recover_steer_side = 0.0
        t._active_gear = 2
        t._vision_worker = SimpleNamespace()
        t._closeup_visited = set()
        t.state = "RECOVER_BACK"
        obs_out = _obs(28.5, -2.2, math.radians(-175.0), 0.0, 26.4)
        cmd_done, _ = t._step_core(obs_out, None, [], {}, 0.067, 400, None)
        self.assertEqual(t.state, "PATROL_SWEEP")
        self.assertEqual(cmd_done.reason, "23s3_recover_done")
        # 验证路径跨过东围栏线 x=25.0 时的 y 坐标必须在闸口中心 [-5.2, -2.8] 内，绝不撞 pos_x_b 实心墙
        cross_ys = [py for px, py in t._patrol_path if 23.0 <= px <= 25.5]
        self.assertTrue(len(cross_ys) >= 1)
        self.assertTrue(all(-5.3 <= py <= -2.7 for py in cross_ys))

    def test_22_safe_approach_preserves_sharp_turn_away_from_normal_parking(self) -> None:
        """复现 224158.log：无障碍时 qt=0 不篡改原生几何预瞄，且 NORMAL_PARKING 已纳入 TEB 静态障碍避让盒。"""
        rp = StaticBox2D("rp", "rp", "RESTRICTED_PARKING", 26.2, 26.1, 0.0, 0.0, 40.0, 40.0)
        np_reg = StaticBox2D("np", "np", "NORMAL_PARKING", 26.2, 0.0, 0.0, 0.0, 30.0, 6.0)
        t = Task22Stage3Bezier.__new__(Task22Stage3Bezier)
        t.cfg = make_stage3_vla_config(allow_cpu=True)
        t.s3 = Stage3BezierParams()
        t.bridge = _FakeBridge([np_reg, rp])
        t.traffic_map = DynamicTrafficMap()
        t.tracker = WorldVehicleTracker(SimpleNamespace(), SimpleNamespace(), [np_reg, rp])
        t._tracker_lock = None
        t._primary_restricted = rp
        t._snap_static_obs = []
        t._snap_moving_npcs = []
        t._front_clr_m = math.inf
        t._front_clr_tag = ""
        t._front_blocker_xy = None
        t._rear_clr_m = math.inf
        t._flow_sense = -1
        t._flow_locked = False
        t.state = "SAFE_APPROACH"
        self.assertTrue(t._build_stage3_bezier_approach(0.0, 0.0, rp))
        # 验证 approach 路径先在 x=11.2 西侧切入南通道 y <= -5.8，远离 NORMAL_PARKING 角部
        self.assertTrue(any(py <= -5.8 and px <= 12.0 for px, py in t._entry_path))
        # 验证 _teb_static_base 已纳入 NORMAL_PARKING
        self.assertTrue(any(b.kind == "NORMAL_PARKING" for b in t._teb_static_base()))
        # 验证无障碍时保留原生 cmd.lookahead 不被 Hermite 拉直覆盖
        orig_la = (4.5, -2.5)
        cmd_in = PlanCmd(mode="TRACK", target_speed=2.4, lookahead=orig_la, gear=1, reason="22s3_safe_approach")
        out = t._apply_stage3_avoidance(_obs(1.0, -0.2, -0.35, 1.2, 5.0), cmd_in, 0.067, 75)
        self.assertEqual(out.lookahead, orig_la)

    def test_22_south_road_blocker_swerves_south_around_person(self) -> None:
        rp = StaticBox2D("rp", "rp", "RESTRICTED_PARKING", 26.2, 26.1, 0.0, 0.0, 40.0, 40.0)
        np_r = StaticBox2D("np", "np", "NORMAL_PARKING", 26.2, 0.0, 0.0, 0.0, 30.0, 6.0)
        t = Task22Stage3Bezier.__new__(Task22Stage3Bezier)
        t.cfg = make_stage3_vla_config(allow_cpu=True)
        t.s3 = Stage3BezierParams()
        t.bridge = _FakeBridge([np_r, rp])
        t.traffic_map = DynamicTrafficMap()
        t.tracker = WorldVehicleTracker(SimpleNamespace(), SimpleNamespace(), [np_r, rp])
        t._tracker_lock = None
        t._primary_restricted = rp
        t._snap_static_obs = []
        t._snap_moving_npcs = []
        t._front_clr_m = 2.6
        t._front_clr_tag = "vis_person"
        t._front_blocker_xy = (17.0, -6.6)
        t._rear_clr_m = math.inf
        t._flow_sense = -1
        t._flow_locked = False
        pts = resample_polyline([(8.0, -6.6), (45.0, -6.6)], step=0.6)
        t.state = "SAFE_APPROACH"
        t._entry_path = pts
        t._entry_s = cumulative_arc_lengths(pts)
        t._entry_hint = 0
        t._entry_idx = 0
        t._entry_stage_pt = (49.5, 22.9)
        obs = _obs(12.0, -6.6, 0.0, 1.8, 12.0)
        cmd_in = PlanCmd(
            mode="TRACK",
            target_speed=2.4,
            lookahead=(17.0, -6.6),
            path_yaw=0.0,
            gear=1,
            reason="22s3_safe_approach",
        )
        out = t._apply_stage3_avoidance(obs, cmd_in, 0.067, 180)
        self.assertIsNotNone(t._teb_last)
        self.assertEqual(t._teb_last.mode, "track")
        self.assertLessEqual(t._teb_last.lat_target, -1.4)
        self.assertEqual(out.gear, 1)
        inside_fn = t._teb_inside_fn(obs)
        self.assertIsNotNone(inside_fn)
        self.assertGreater(inside_fn(26.2, 53.0), 0.5)

    def test_petal_target_two_reverses_immediately_skips_to_next_reachable_target(self) -> None:
        """同花瓣目标连续 2 次倒车后立即熔断跳点，且错位目标优先被顺流前方非拥堵目标动态提拔。"""
        rp = StaticBox2D("rp", "rp", "RESTRICTED_PARKING", 26.2, 26.1, 0.0, 0.0, 40.0, 40.0)
        t = Task22Stage3Bezier.__new__(Task22Stage3Bezier)
        t.cfg = make_stage3_vla_config(allow_cpu=True)
        t.s3 = Stage3BezierParams()
        t.bridge = _FakeBridge([rp])
        t.traffic_map = DynamicTrafficMap()
        t.tracker = WorldVehicleTracker(SimpleNamespace(), SimpleNamespace(), [rp])
        t._tracker_lock = None
        t._primary_restricted = rp
        t._snap_static_obs = []
        t._snap_moving_npcs = []
        t._front_clr_m = 1.2
        t._front_clr_tag = "vis_car"
        t._front_blocker_xy = (15.0, 38.0)
        t._rear_clr_m = 6.0
        t._flow_sense = -1
        t._flow_locked = True
        t._snap_done_ids = set()
        t._snap_confirmed_xys = []
        t._snap_track_xy = {10: (15.0, 41.0), 11: (10.0, 26.1), 12: (26.0, 8.0)}
        t._closeup_queue = [11, 12]
        t._closeup_visited = {10}
        t._active_closeup_id = 10
        t._petal_active = False
        t._hub_cruise_s = 0.0
        t.state = "PETAL_CLOSEUP"

        self.assertTrue(t._teb_try_reverse(_obs(15.0, 35.0, 0.5 * math.pi, 0.0, 120.0), [], 1800, "静态障碍死锁", urgent=False))
        self.assertLessEqual(t._recover_target_back_m, 3.0)
        self.assertEqual(t._petal_target_rev_cnt[10], 1)
        self.assertEqual(t._active_closeup_id, 10)

        t.state = "PETAL_CLOSEUP"
        t._front_blocker_xy = (20.5, 38.0)
        self.assertTrue(t._teb_try_reverse(_obs(21.5, 35.0, 0.5 * math.pi, 0.0, 126.0), [], 1890, "静态障碍死锁", urgent=False))
        self.assertEqual(t._petal_target_rev_cnt[10], 2)
        self.assertIsNone(t._active_closeup_id)
        self.assertIn(10, t._closeup_visited)

        t.state = "PETAL_CLOSEUP"
        obs_east = _obs(32.9, 26.1, -0.5 * math.pi, 1.5, 128.0)
        picked = t._select_next_petal_target(obs_east, rp)
        self.assertEqual(picked, 12)

        t._closeup_visited = {10, 11}
        t._closeup_queue = [12]
        t._active_closeup_id = 11
        t._petal_active = False
        preempted = t._maybe_preempt_petal_target(obs_east, rp, math.pi)
        self.assertTrue(preempted)
        self.assertEqual(t._active_closeup_id, 12)
        self.assertIn(11, t._closeup_queue)
        self.assertNotIn(11, t._closeup_visited)

    def test_22_historical_traffic_heatmap_does_not_freeze_static_deadlock_forever(self) -> None:
        """复现 082455.log (21.2, 19.6)：无实时移动 NPC 时，不能因后方历史交通热力图导致静物顶死 56 秒。"""
        rp = StaticBox2D("rp", "rp", "RESTRICTED_PARKING", 26.2, 26.1, 0.0, 0.0, 40.0, 40.0)
        t = Task22Stage3Bezier.__new__(Task22Stage3Bezier)
        t.cfg = make_stage3_vla_config(allow_cpu=True)
        t.s3 = Stage3BezierParams()
        t.bridge = _FakeBridge([rp])
        t.traffic_map = DynamicTrafficMap()
        # 在自车 (-216° 朝向) 后方 (23.6..25.0, 21.4..22.5) 注入强历史 NPC 走廊热力图，但当前零实时 NPC！
        for idx, px in enumerate((21.0, 22.4, 23.8, 25.2, 26.6, 28.0, 29.4)):
            py = 21.6 + 0.35 * idx
            t.traffic_map.record_npc_sample(99, px, py, -3.2, -1.2, 20.0 + 0.6 * idx, obs_depth=6.0)
        self.assertTrue(t.traffic_map.has_dynamic_traffic)

        t.tracker = WorldVehicleTracker(SimpleNamespace(), SimpleNamespace(), [rp])
        t._tracker_lock = None
        t._primary_restricted = rp
        t._snap_static_obs = []
        t._snap_moving_npcs = []
        t._front_clr_m = 0.9
        t._front_clr_tag = "vis_car"
        t._front_blocker_xy = (19.5, 18.4)
        t._rear_clr_m = 8.0
        t._flow_sense = -1
        t._flow_locked = True
        t.state = "PATROL_SWEEP"
        pts = resample_polyline([(21.2, 19.6), (17.0, 16.5), (16.5, 28.0)], step=0.5)
        t._patrol_path = pts
        t._patrol_s = cumulative_arc_lengths(pts)
        t._patrol_hint = 0

        yaw_sw = math.radians(-216.2)
        cmd_in = PlanCmd(mode="TRACK", target_speed=2.2, lookahead=(18.5, 17.6), gear=1, reason="22s3_sanctuary_sweep")
        for k in range(68):
            t._apply_stage3_avoidance(_obs(21.18, 19.61, yaw_sw, 0.0, 104.0 + 0.067 * k), cmd_in, 0.067, 1600 + k)
            if t.state == "RECOVER_BACK":
                break
        self.assertEqual(t.state, "RECOVER_BACK")

    def test_hard_deadlock_breaker_skips_target_when_front_and_rear_both_blocked(self) -> None:
        """前后均被静物卡死导致无法倒车 (rear_clr=1.3m, L<1.0) 时，>=5.2s 必须强制记录阻挡并跳点脱困！"""
        rp = StaticBox2D("rp", "rp", "RESTRICTED_PARKING", 26.2, 26.1, 0.0, 0.0, 40.0, 40.0)
        t = Task22Stage3Bezier.__new__(Task22Stage3Bezier)
        t.cfg = make_stage3_vla_config(allow_cpu=True)
        t.s3 = Stage3BezierParams()
        t.bridge = _FakeBridge([rp])
        t.traffic_map = DynamicTrafficMap()
        t.tracker = WorldVehicleTracker(SimpleNamespace(), SimpleNamespace(), [rp])
        t._tracker_lock = None
        t._primary_restricted = rp
        t._snap_static_obs = []
        t._snap_moving_npcs = []
        t._front_clr_m = 1.0
        t._front_clr_tag = "vis_car"
        t._front_blocker_xy = (20.0, 32.0)
        t._rear_clr_m = 1.3
        t._flow_sense = -1
        t._flow_locked = True
        t._snap_done_ids = set()
        t._snap_track_xy = {10: (20.0, 38.0), 11: (10.0, 26.1)}
        t._closeup_queue = [11]
        t._closeup_visited = {10}
        t._active_closeup_id = 10
        t._petal_active = False
        t.state = "PETAL_CLOSEUP"
        ring_pts, ring_s = build_flow_aligned_bezier_sanctuary_ring(
            20.0, 32.8, 0.0, rp, hl_ring=6.72, hw_ring=6.72, flow_sense=-1, corner_cut_m=4.6
        )
        t._sanctuary_path = ring_pts
        t._sanctuary_s = ring_s
        t._sanctuary_hint = 0
        t._patrol_path = ring_pts
        t._patrol_s = ring_s
        t._patrol_hint = 0

        cmd_in = PlanCmd(mode="TRACK", target_speed=2.2, lookahead=(23.0, 32.8), gear=1, reason="22s3_hub_to#10")
        last_cmd = None
        for k in range(88):
            last_cmd = t._apply_stage3_avoidance(_obs(20.0, 32.8, 0.0, 0.0, 110.0 + 0.067 * k), cmd_in, 0.067, 1700 + k)
            if t._active_closeup_id is None:
                break
        self.assertIsNone(t._active_closeup_id)
        self.assertIsNotNone(last_cmd)
        assert last_cmd is not None
        self.assertEqual(last_cmd.reason, "22s3_teb_unjam")

    def test_teb_compacts_isotropic_astar_boxes_to_pass_5m_corridor(self) -> None:
        """去重预膨胀：两条 4.4m×4.4m 的 VIS_CAR 与 2.6m×2.6m 水马按 5.5m 间距排开时，TEB 不得双重膨胀误封通道。"""
        t = _make_t23([])
        pts = resample_polyline([(0.0, 0.0), (22.0, 0.0)], step=0.5)
        t._patrol_path = pts
        t._patrol_s = cumulative_arc_lengths(pts)
        t._patrol_hint = 0
        t._snap_static_obs = [
            StaticBox2D("c_top", "c_top", "VIS_CAR", 10.0, 2.75, 0.0, 0.0, 4.4, 4.4),
            StaticBox2D("c_bot", "c_bot", "VIS_CAR", 10.0, -2.75, 0.0, 0.0, 4.4, 4.4),
            StaticBox2D("h_top", "h_top", "VIS_HAZARD", 15.0, 2.0, 0.0, 0.0, 2.6, 2.6),
            StaticBox2D("h_bot", "h_bot", "VIS_HAZARD", 15.0, -2.0, 0.0, 0.0, 2.6, 2.6),
        ]
        cmd_in = PlanCmd(mode="TRACK", target_speed=2.2, lookahead=(6.0, 0.0), gear=1, reason="23s3_sanctuary_sweep")
        out = t._apply_stage3_avoidance(_obs(2.0, 0.0, 0.0, 1.5, 30.0), cmd_in, 0.067, 450)
        self.assertEqual(out.mode, "TRACK")
        self.assertIsNotNone(t._teb_last)
        assert t._teb_last is not None
        self.assertEqual(t._teb_last.mode, "track")
        self.assertFalse(t._teb_last.blocked_forward_motion)

    def test_hub_ring_block_far_from_petal_target_advances_ring_without_skipping_target(self) -> None:
        """复现 213544/214113：自车在内环 (7.1, 6.5) 赶路受阻且距西南目标 #6 (>28m) 尚远时，连续 2 次倒车不得误杀 #6。"""
        fz = StaticBox2D("fz", "fz", "FUNCTION_ZONE", 0.0, 0.0, 0.0, 0.0, 50.0, 50.0)
        t = _make_t23([])
        t._ring_hlhw = (7.6, 7.6)
        ring_pts, ring_s = build_flow_aligned_bezier_sanctuary_ring(
            7.1, 6.5, -0.5 * math.pi, fz, hl_ring=7.6, hw_ring=7.6, flow_sense=-1, corner_cut_m=4.6
        )
        t._sanctuary_path = ring_pts
        t._sanctuary_s = ring_s
        t._sanctuary_hint = 0
        t._snap_done_ids = set()
        t._snap_confirmed_xys = []
        t._snap_track_xy = {6: (-9.1, -17.1)}
        t._closeup_queue = []
        t._closeup_visited = {6}
        t._active_closeup_id = 6
        t._petal_active = False
        t._rear_clr_m = 6.0
        t._front_clr_m = 1.2
        t._front_blocker_xy = (7.1, 4.0)
        t._flow_sense = -1
        t.state = "PETAL_CLOSEUP"

        self.assertTrue(t._teb_try_reverse(_obs(7.1, 6.5, -0.5 * math.pi, 0.0, 90.0), [], 1350, "静态障碍死锁", urgent=False))
        self.assertEqual(t._active_closeup_id, 6)
        self.assertNotIn(6, t._petal_target_rev_cnt)

        t.state = "PETAL_CLOSEUP"
        self.assertTrue(t._teb_try_reverse(_obs(7.1, 6.5, -0.5 * math.pi, 0.0, 96.0), [], 1440, "静态障碍死锁", urgent=False))
        self.assertEqual(t._active_closeup_id, 6)
        self.assertNotIn(6, t._petal_target_rev_cnt)
        self.assertEqual(t._sanctuary_hint, 16 % len(ring_pts))

    def test_23_hub_cruise_never_swerves_outward_onto_x11_npc_rail(self) -> None:
        """复现 214637：2.3(三) 东侧内环 (7.6, 8.0) 南下遇到水马阻挡时，TEB 只能向中心内侧绕行，严禁外摆驶上 x≈10.7m NPC 轨道。"""
        t = _make_t23([])
        t._ring_hlhw = (7.6, 7.6)
        ring_pts = resample_polyline([(7.6, 10.0), (7.6, -10.0)], step=0.5)
        t._patrol_path = ring_pts
        t._patrol_s = cumulative_arc_lengths(ring_pts)
        t._patrol_hint = 0
        t._snap_static_obs = [StaticBox2D("hz1", "barrier", "VIS_HAZARD", 7.6, 1.5, 0.0, 0.0, 2.6, 2.6)]
        t.state = "PATROL_SWEEP"
        obs = _obs(7.6, 8.0, -0.5 * math.pi, 1.8, 50.0)
        cmd_in = PlanCmd(mode="TRACK", target_speed=2.2, lookahead=(7.6, 2.0), gear=1, reason="23s3_sanctuary_sweep")
        out = t._apply_stage3_avoidance(obs, cmd_in, 0.067, 750)
        self.assertEqual(out.mode, "TRACK")
        self.assertIsNotNone(t._teb_last)
        assert t._teb_last is not None
        self.assertEqual(t._teb_last.mode, "track")
        self.assertLessEqual(t._teb_last.lat_target, -1.4)
        self.assertLess(max(px for px, _ in t._teb_last.path), 8.5)
        inside_fn = t._teb_inside_fn(obs)
        self.assertIsNotNone(inside_fn)
        assert inside_fn is not None
        self.assertGreater(inside_fn(10.5, 1.5), 0.5)

    def test_fast_live_ocr_bounds_passes_and_close_releases_engine(self) -> None:
        """轻量实时模式单车最多执行 <=3 次 OCR 推理，且 close() 安全清零引擎会话。"""
        import threading
        import numpy as np
        from vla_scenarios.core.ocr_engine import OfflineOCREngine

        eng = OfflineOCREngine.__new__(OfflineOCREngine)
        eng._infer_lock = threading.Lock()
        eng._engine_legacy = None
        eng._use_cuda_requested = True
        calls = {"n": 0}

        def _count_run(img, *, min_conf=0.45):
            calls["n"] += 1
            return []

        eng.run = _count_run  # type: ignore[method-assign]
        img = np.zeros((160, 220, 3), dtype=np.uint8)

        calls["n"] = 0
        eng.read_vehicle_sticker(img, (40, 60, 160, 130), plaque_box=None, far_recall=True, fast_live=True)
        self.assertLessEqual(calls["n"], 3)

        calls["n"] = 0
        eng.read_vehicle_sticker(img, (40, 60, 160, 130), plaque_box=(75, 42, 125, 58), far_recall=True, fast_live=True)
        self.assertLessEqual(calls["n"], 3)

        calls["n"] = 0
        eng.read_vehicle_sticker(img, (40, 60, 160, 130), plaque_box=None, far_recall=True, fast_live=False)
        self.assertGreater(calls["n"], 5)

        eng._engine_v6 = SimpleNamespace(
            text_det=SimpleNamespace(session=SimpleNamespace(session=object())),
            text_cls=None,
            text_rec=SimpleNamespace(session=SimpleNamespace(session=object())),
        )
        eng.close()
        self.assertIsNone(eng._engine_v6)

    def test_22_west_edge_blocker_with_nearby_orbiting_npc_triggers_steered_reverse_without_freeze(self) -> None:
        """复现 225634.log：车被西侧 (18.6,23.5) 顶死，且北东象限 8.2m 处有移动 NPC、后方有历史热力图时，必须在 <=1.8s 触发带转向脱困倒车而非冻死 66 秒。"""
        rp = StaticBox2D("rp", "rp", "RESTRICTED_PARKING", 26.2, 26.1, 0.0, 0.0, 40.0, 40.0)
        t = Task22Stage3Bezier.__new__(Task22Stage3Bezier)
        t.cfg = make_stage3_vla_config(allow_cpu=True)
        t.s3 = Stage3BezierParams()
        t.bridge = _FakeBridge([rp])
        t.traffic_map = DynamicTrafficMap()
        # 在倒车后方注入历史交通热力图，但当前仅有北东象限 (25.5, 28.4) 8.2m 外的绕圈 NPC（非自车后方倒车包络）
        for idx, py in enumerate((19.0, 20.0, 21.0, 22.0)):
            t.traffic_map.record_npc_sample(88, 21.5, py, 0.0, -3.5, 30.0 + 0.4 * idx, obs_depth=6.0)
        t.tracker = WorldVehicleTracker(SimpleNamespace(), SimpleNamespace(), [rp])
        t._tracker_lock = None
        t._primary_restricted = rp
        t._snap_static_obs = []
        t._snap_moving_npcs = [(25.5, 28.4, -3.2, 0.2, 110.0, 1650)]
        t._front_clr_m = 0.35
        t._front_clr_tag = "vis_car"
        t._front_blocker_xy = (18.6, 23.5)
        t._rear_clr_m = 6.5
        t._flow_sense = -1
        t._flow_locked = True
        t._snap_done_ids = set()
        t._snap_confirmed_xys = []
        t._snap_track_xy = {36: (19.0, 36.2)}
        t._closeup_queue = []
        t._closeup_visited = {36}
        t._active_closeup_id = 36
        t._petal_active = False
        t.state = "PETAL_CLOSEUP"
        ring_pts, ring_s = build_flow_aligned_bezier_sanctuary_ring(
            20.01, 22.33, math.radians(-234.87), rp, hl_ring=6.72, hw_ring=6.72, flow_sense=-1, corner_cut_m=4.6
        )
        t._sanctuary_path = ring_pts
        t._sanctuary_s = ring_s
        t._sanctuary_hint = 0
        t._patrol_path = ring_pts
        t._patrol_s = ring_s
        t._patrol_hint = 0

        cmd_in = PlanCmd(mode="TRACK", target_speed=2.2, lookahead=(19.5, 24.5), gear=1, reason="22s3_hub_to#36")
        for k in range(28):
            t._apply_stage3_avoidance(
                _obs(20.01, 22.33, math.radians(-234.87), 0.0, 110.0 + 0.067 * k), cmd_in, 0.067, 1650 + k
            )
            if t.state == "RECOVER_BACK":
                break
        self.assertEqual(t.state, "RECOVER_BACK")
        self.assertGreaterEqual(t._recover_target_back_m, 2.0)
        self.assertEqual(t._recover_steer_side, 1.0)

    def test_sanctuary_ring_bows_inward_around_mid_edge_blocker(self) -> None:
        """西侧内枢边中段 (18.8, 23.8) 有停放车阻挡时（远离两角），重建的内枢环必须将中段向场地中心内缩绕开而非直线穿车。"""
        rp = StaticBox2D("rp", "rp", "RESTRICTED_PARKING", 26.2, 26.1, 0.0, 0.0, 40.0, 40.0)
        blocker = StaticBox2D("blk", "blk", "VIS_CAR", 18.8, 23.8, 0.0, 0.0, 3.1, 1.95)
        pts, _ = build_flow_aligned_bezier_sanctuary_ring(
            21.8,
            20.0,
            math.radians(95.0),
            rp,
            hl_ring=6.72,
            hw_ring=6.72,
            flow_sense=-1,
            corner_cut_m=4.6,
            avoid_obs=[blocker],
        )
        min_d = min(math.hypot(px - blocker.x, py - blocker.y) for px, py in pts)
        self.assertGreaterEqual(min_d, 3.0)


if __name__ == "__main__":
    unittest.main()
