"""回归测试：2.3(三) 与 2.2(三) 提分专项修复验证（零硬编码全泛化）。"""

from __future__ import annotations

import math
import unittest
from collections import defaultdict
from dataclasses import dataclass
from types import SimpleNamespace

from vla_scenarios.config import VLAConfig
from vla_scenarios.core.control_bridge import (
    FrameObservation,
    PlanCmd,
    StaticBox2D,
    VLAControlBridge,
    cumulative_arc_lengths,
    wrap_pi,
)
from vla_scenarios.core.planner_2d import CampusPlanner2D
from vla_scenarios.core.traffic_map import DynamicTrafficMap
from vla_scenarios.core.world_tracker import TrackedVehicle, WorldVehicleTracker
from vla_scenarios.tasks.base_vla_task import build_heading_leadout_arc
from vla_scenarios.tasks.task_function_zone import TaskFunctionZone
from vla_scenarios.tasks.task_illegal_parking import TaskIllegalParking


@dataclass
class _StubStatic:
    route: list
    roads: list
    sub_scenes: list
    vla_extension: None = None


class _Gear:
    NEUTRAL = 0
    DRIVE = 1
    REVERSE = 2
    PARKING = 3


@dataclass
class _VC:
    throttle: float = 0.0
    brake: float = 0.0
    steering: float = 0.0
    gear: int = 1
    left_blinker_on: bool = False
    right_blinker_on: bool = False
    hazard_lights_on: bool = False


class _Mod:
    GearMode = _Gear
    VehicleControl = _VC


class TestControlBridge2223Fixes(unittest.TestCase):
    def test_full_lock_sustain_prevents_sawtooth_and_moving_hold_is_gentle(self) -> None:
        cfg = VLAConfig(chassis_mode="high_gain")
        bridge = VLAControlBridge(_StubStatic([], [], []), vla_cfg=cfg)
        pt = bridge.controller.lon_state.pt
        pt.high_gain_chassis = True
        pt.normal_chassis = False
        pt.in_high_gear = False
        pt.prev_throttle = 0.0076

        # 1) 满打轮低速加速至 a=+0.50m/s²（原 powertrain 会砍至 0.0050 陷入 1.6km/h 锯齿）：新托底必须保持 >=0.0072！
        obs_turn = FrameObservation()
        obs_turn.ego.speed = 0.55
        obs_turn.ego.signed_speed = 0.55
        obs_turn.ego.accel_lon = 0.50
        obs_turn.ego.accel_lon_raw = 0.85
        obs_turn.ego.yaw = 0.0
        cmd_turn = PlanCmd(mode="TRACK", target_speed=2.2, speed_ceiling=7.5, lookahead=(0.5, 4.0), gear=1, reason="23_closeup")
        vc_turn = None
        for _ in range(6):
            vc_turn = bridge.compute_control(obs_turn, cmd_turn, 0.066, metacar_mod=_Mod, enable_collision_shield=False)
        assert vc_turn is not None
        self.assertGreaterEqual(abs(vc_turn.steering), 0.90)
        self.assertGreaterEqual(vc_turn.throttle, 0.0072)

        # 2) 直行起步出现 raw=+2.25m/s² 脉冲时，提前回拉油门至 <=0.0045 杜绝 +5.0m/s² 扣分
        obs_str = FrameObservation()
        obs_str.ego.speed = 0.45
        obs_str.ego.signed_speed = 0.45
        obs_str.ego.accel_lon = 1.50
        obs_str.ego.accel_lon_raw = 2.25
        bridge._last_cmd_steer = 0.0
        cmd_str = PlanCmd(mode="TRACK", target_speed=2.0, speed_ceiling=7.5, lookahead=(12.0, 0.0), gear=1, reason="23_creep_read_rules")
        vc_str = bridge.compute_control(obs_str, cmd_str, 0.066, metacar_mod=_Mod, enable_collision_shield=False)
        self.assertLessEqual(vc_str.throttle, 0.0045)

        # 3) 运动中触发 23_wait_rule_board HOLD (v=1.57, steer=-1.0)：不得误入静止 warmup_hold (brk=0.015 致 -12.75m/s²)！
        obs_hold = FrameObservation()
        obs_hold.ego.speed = 1.57
        obs_hold.ego.signed_speed = 1.57
        obs_hold.ego.accel_lon = -1.80
        obs_hold.ego.accel_lon_raw = -2.10
        bridge._last_cmd_steer = -1.0
        cmd_hold = PlanCmd(mode="HOLD", target_speed=0.0, gear=1, reason="23_wait_rule_board")
        vc_hold = bridge.compute_control(obs_hold, cmd_hold, 0.066, metacar_mod=_Mod, enable_collision_shield=False)
        self.assertEqual(vc_hold.throttle, 0.0)
        self.assertLessEqual(vc_hold.brake, 0.0065)

        # 4) 回归 074252.log f=2030：23_vo_yield 期间 Guard 3 严禁注入 0.0077 油门推车撞 NPC！
        obs_y = FrameObservation()
        obs_y.ego.speed = 0.94
        obs_y.ego.signed_speed = 0.94
        obs_y.ego.accel_lon = -0.30
        obs_y.ego.accel_lon_raw = -0.40
        bridge._last_cmd_steer = -0.71
        cmd_y = PlanCmd(mode="TRACK", target_speed=1.35, speed_ceiling=7.5, lookahead=(3.0, 2.5), gear=1, reason="23_vo_yield(ttc=2.0s,d=1.7m)")
        vc_y = bridge.compute_control(obs_y, cmd_y, 0.066, metacar_mod=_Mod, enable_collision_shield=False)
        self.assertLess(vc_y.throttle, 0.0072)

        # 5) 回归 075324.log：满舵完全静止 >=0.8s 放行破摩脱困油门 (>=0.0094)，防止顶死 0.0090 原地不动 12s！
        obs_brk = FrameObservation()
        obs_brk.ego.speed = 0.01
        obs_brk.ego.signed_speed = 0.01
        obs_brk.ego.accel_lon = 0.0
        obs_brk.ego.accel_lon_raw = 0.0
        bridge._standstill_s = 0.85
        bridge._last_cmd_steer = -1.0
        cmd_brk = PlanCmd(mode="TRACK", target_speed=1.45, speed_ceiling=7.5, lookahead=(0.5, 4.0), gear=1, reason="23_closeup#9")
        vc_brk = bridge.compute_control(obs_brk, cmd_brk, 0.066, metacar_mod=_Mod, enable_collision_shield=False)
        self.assertGreaterEqual(vc_brk.throttle, 0.0094)


class TestWorldTracker2223Fixes(unittest.TestCase):
    def _make_tracker(self) -> WorldVehicleTracker:
        tr = WorldVehicleTracker.__new__(WorldVehicleTracker)
        tr.tracks = []
        tr.regions = [StaticBox2D("fz", "fz", "FUNCTION_ZONE", 0.0, 0.0, 0.0, 0.0, 50.0, 50.0)]
        tr.traffic_map = DynamicTrafficMap()
        tr.vlm = None
        tr.ocr = SimpleNamespace(read_vehicle_sticker=lambda *a, **kw: ("C-01", 0.78, "far_roof"))
        tr._inferred_prefix_votes = defaultdict(int)
        return tr

    def test_reliable_id_rejects_truncation_wrong_prefix_and_conflict(self) -> None:
        tr = self._make_tracker()
        t_good1 = TrackedVehicle(track_id=1, x=-17.0, y=8.0, id_votes={"C-03": 2.2})
        t_good2 = TrackedVehicle(track_id=2, x=6.0, y=-17.0, id_votes={"C-06": 2.3})
        t_trunc = TrackedVehicle(track_id=3, x=-17.0, y=-8.0, id_votes={"C-1": 1.75})
        t_wrong = TrackedVehicle(track_id=4, x=17.0, y=-8.0, id_votes={"E-04": 1.80})
        t_conf = TrackedVehicle(track_id=5, x=17.0, y=1.0, id_votes={"C-03": 1.90})
        tr.tracks = [t_good1, t_good2, t_trunc, t_wrong, t_conf]

        self.assertTrue(tr.is_id_reliably_confirmed(t_good1))
        self.assertTrue(tr.is_id_reliably_confirmed(t_good2))
        self.assertFalse(tr.is_id_reliably_confirmed(t_trunc))
        self.assertFalse(tr.is_id_reliably_confirmed(t_wrong))
        self.assertFalse(tr.is_id_reliably_confirmed(t_conf))

    def test_far_id_votes_preserved_against_zero_id_plaque_neighbor_and_close_rescue(self) -> None:
        tr = self._make_tracker()
        # 同辆三轮车分裂成两簇：#4 有 5 次黄牌但 id_votes={}，#8 仅有 2 次一致远距票 C-01(1.65)
        t_plq = TrackedVehicle(track_id=4, x=17.6, y=0.6, has_plaque_hits=5, seen_frames=18, static_confirmed=True)
        t_far = TrackedVehicle(track_id=8, x=17.9, y=1.4, has_plaque_hits=0, seen_frames=10, static_confirmed=True)
        t_far.far_id_votes["C-01"] = 1.65
        tr.tracks = [t_plq, t_far]

        merged = tr.merge_duplicate_id_tracks()
        ids = [m.best_id()[0] for m in merged if m.best_id()[1] >= 0.55]
        self.assertIn("C-01", ids)

        # 近距 (<=7.5m) far_roof 高置信救回直接写入 id_votes；远距 (>9m) 仍只记入 far_id_votes
        t_close = TrackedVehicle(track_id=9, x=15.0, y=0.0, has_plaque_hits=4)
        t_distant = TrackedVehicle(track_id=10, x=-15.0, y=0.0, has_plaque_hits=0)
        tr.tracks = [t_close, t_distant]
        tr.run_recognition_jobs(
            {
                "vlm_jobs": [],
                "ocr_jobs": [
                    (9, None, (0, 0, 40, 40), None, 5.2, True),
                    (10, None, (0, 0, 40, 40), None, 11.2, True),
                ],
                "open_prompts": [],
                "expected_prefix": "C",
            }
        )
        self.assertIn("C-01", t_close.id_votes)
        self.assertNotIn("C-01", t_distant.id_votes)
        self.assertIn("C-01", t_distant.far_id_votes)


class TestTask23AndLeadoutFixes(unittest.TestCase):
    def test_rule_board_ignores_single_char_noise(self) -> None:
        """回归 212704.log：反复出现单字 'G'/'V'/'1' 绝不污染 _rule_votes，仍可锁定完整 R01+R02。"""
        t23 = TaskFunctionZone.__new__(TaskFunctionZone)
        t23.cfg = VLAConfig()
        t23._last_rule_dbg_s = -9.0
        t23._rule_votes = defaultdict(float)
        t23._rule_hits = defaultdict(int)
        batches = [
            [{"kind": "rules", "hits": [("front", ["R01不允许蓝色小轿车", "R02 禁止三轮车"], 0.96)]}],
            [{"kind": "rules", "hits": [("front", ["G"], 0.92)]}],
            [{"kind": "rules", "hits": [("left", ["V"], 0.88)]}],
            [{"kind": "rules", "hits": [("right", ["1"], 0.90)]}],
            [{"kind": "rules", "hits": [("front", ["G"], 0.95)]}],
        ]
        idx = {"i": 0}
        t23._vision_worker = SimpleNamespace(
            busy=True,
            poll_all=lambda: batches[idx["i"]] if idx["i"] < len(batches) else [],
        )
        for k in range(len(batches)):
            idx["i"] = k
            t23._try_read_rule_board([], {}, frame_id=10 + k * 5, used_time=5.0 + k * 1.2)
        self.assertNotIn("G", t23._rule_votes)
        self.assertNotIn("V", t23._rule_votes)
        self.assertNotIn("1", t23._rule_votes)
        self.assertEqual(len(t23._rule_votes), 1)

    def test_rule_board_rejects_garbled_color_subset_and_stitches_per_code(self) -> None:
        """回归 074252.log：绝不锁单帧错字 'R01不允许题色小轿车'，并可跨帧按编号拼全 R01(blue,car)+R02(tricycle)。"""
        t23 = TaskFunctionZone.__new__(TaskFunctionZone)
        t23.cfg = VLAConfig()
        t23._last_rule_dbg_s = -9.0
        t23._rule_votes = defaultdict(float)
        t23._rule_hits = defaultdict(int)
        batches = [
            [{"kind": "rules", "hits": [("front", ["R01", "1不充许蓝愚小额", "R02禁止三轮车"], 0.80)]}],
            [{"kind": "rules", "hits": [("front", ["R01不允许题色小轿车"], 0.91)]}],
            [{"kind": "rules", "hits": [("front", ["R01不允许蓝色小轿车", "R02禁止三枪车"], 0.95)]}],
            [{"kind": "rules", "hits": [("front", ["R01不允许蓝色小轿车", "R02禁止三轮车"], 0.96)]}],
        ]
        idx = {"i": 0}
        t23._vision_worker = SimpleNamespace(
            busy=True,
            poll_all=lambda: batches[idx["i"]] if idx["i"] < len(batches) else [],
        )
        outs = []
        for k in range(len(batches)):
            idx["i"] = k
            outs.append(t23._try_read_rule_board([], {}, frame_id=10 + k * 10, used_time=5.9 + k * 1.3))
        self.assertIsNone(outs[0])
        self.assertIsNone(outs[1])
        self.assertIsNone(outs[2])
        self.assertIsNotNone(outs[3])
        assert outs[3] is not None
        self.assertEqual([(r.rule_code, r.colors, r.vehicle_types) for r in outs[3]], [
            ("R01", ("blue",), ("car",)),
            ("R02", (), ("tricycle",)),
        ])

    def test_uncovered_rule_tricycle_prioritized_as_tier0(self) -> None:
        """独苗空缺规则目标（如 500 分 R02 三轮车 #4）即使顺流角更远，也严排在已命中规则 R01 蓝车 #9 之前！"""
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
                PlanCmd(mode="TRACK", target_speed=1.8, lookahead=(5.0, 0.0), gear=1, reason="stub"),
                0,
                8.0,
            ),
        )
        t23.traffic_map = tmap
        t23._ring_reg = fz
        t23.state = "CLOSEUP"
        t23._active_closeup_id = None
        t23._closeup_queue = [9, 4]
        t23._closeup_visited = set()
        t23._closeup_elapsed_s = 0.0
        t23._closeup_stuck_s = 0.0
        t23._closeup_anchor_xy = None
        t23._closeup_min_dist = 99.0
        t23._detour_path = [(0.0, 0.0), (5.0, 0.0)]
        t23._detour_s = [0.0, 5.0]
        t23._detour_hint = 0
        # #9 在自车正顺流前方 (南侧)，#4 三轮车在更远东侧但属于 0-确权空缺规则 R02
        t23._snap_track_xy = {9: (-6.0, -17.0), 4: (17.6, 0.6)}
        t23._snap_track_static_conf = {9: True, 4: True}
        t23._snap_track_plaque = {9: 4, 4: 4}
        t23._snap_track_sf = {9: 20, 4: 20}
        t23._snap_track_suspect = {9: True, 4: True}
        t23._snap_track_likely_viol = {9: True, 4: True}
        t23._snap_uncovered_rule_tids = {4}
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
        t23._plan_closeup_for_xy = lambda obs, tid, tx, ty, **kw: (picked.append(tid), setattr(t23, "_active_closeup_id", tid), True)[2]  # type: ignore[method-assign]

        obs = SimpleNamespace(
            ego=SimpleNamespace(x=7.0, y=-8.0, yaw=math.pi, speed=0.5, gear=1),
            used_time=75.0,
            time_limit=200.0,
            sub_scene_name="sub",
        )
        t23.step(obs, None, [], {}, 0.1, 1100, None)
        self.assertEqual(picked, [4])

    def test_heading_leadout_arc_avoids_180_reversal_and_obstacles(self) -> None:
        obs_boxes = [StaticBox2D("mid", "mid", "VIS_HAZARD", 0.0, 0.0, 0.0, 0.0, 4.0, 4.0)]
        tmap = DynamicTrafficMap()
        fz = StaticBox2D("fz", "fz", "FUNCTION_ZONE", 0.0, 0.0, 0.0, 0.0, 50.0, 50.0)
        for k in range(10):
            tmap._add_segment(10.8, 6.0 - k * 1.2, 10.8, 4.8 - k * 1.2, 0.0, -5.0, 5.0)
        arc = build_heading_leadout_arc(
            (4.5, -7.0),
            math.pi,
            (14.0, 4.0),
            obs_boxes,
            traffic_risk_fn=lambda x, y: tmap.combined_risk_at(x, y, fz),
        )
        self.assertGreaterEqual(len(arc), 5)
        # 首步必须沿当前车头前向推进（点积 > 0.7），绝不直接向车尾倒拉！
        dx0, dy0 = arc[1][0] - arc[0][0], arc[1][1] - arc[0][1]
        n0 = math.hypot(dx0, dy0)
        self.assertGreater((dx0 * math.cos(math.pi) + dy0 * math.sin(math.pi)) / max(1e-6, n0), 0.7)
        # 引出弧绝不闯入 x=10.8 NPC 车道核心
        self.assertTrue(all(tmap.combined_risk_at(px, py, fz) < 0.72 for px, py in arc[1:]))

        # 回归 074252.log t=92s：安全内区 (5.1,-7.8) 朝东去往北侧 (1.1,+8.3)，引出弧绝不能右甩进入 SE 角 NPC 车道 (risk<0.38)！
        tmap_se = DynamicTrafficMap()
        for k in range(8):
            tmap_se._add_segment(11.6, 4.0 - k * 2.0, 11.6, 2.0 - k * 2.0, 0.0, -5.0, 5.0)
            tmap_se._add_segment(10.0 - k * 2.0, -11.6, 8.0 - k * 2.0, -11.6, -5.0, 0.0, 5.0)
        arc_se = build_heading_leadout_arc(
            (5.1, -7.8),
            0.0,
            (1.1, 8.3),
            obs_boxes,
            traffic_risk_fn=lambda x, y: tmap_se.combined_risk_at(x, y, fz),
        )
        # 要么安全左转不侵入 NPC 车道，要么返回空弧交由 A* 直接内区规划（绝不右甩到 y<-9.5 的 NPC 车道！）
        self.assertTrue(all(py > -9.5 and tmap_se.combined_risk_at(px, py, fz) < 0.38 for px, py in arc_se[1:]))

    def test_23_closeup_never_routes_behind_perimeter_car_into_fence(self) -> None:
        """回归 075324.log：对南侧外围车 #9 @(4.4,-17.0) 补拍绝不绕到车后 (y<-17.4) 钻入车与南围栏死胡同！"""
        fz = StaticBox2D("fz", "fz", "FUNCTION_ZONE", 0.0, 0.0, 0.0, 0.0, 50.0, 50.0)
        tmap = DynamicTrafficMap()
        for k in range(8):
            tmap._add_segment(11.0, 6.0 - k * 1.5, 11.0, 4.5 - k * 1.5, 0.0, -5.0, 5.0)
            tmap._add_segment(6.0 - k * 1.5, -11.0, 4.5 - k * 1.5, -11.0, -5.0, 0.0, 5.0)
        # 额外注入远距误投影点，验证 estimate_npc_ring_radius 仍稳定在 ~11m 不被拉高至 15.5m！
        for _ in range(10):
            tmap.sample_points.append((-16.0, -19.5))
        r_est = tmap.estimate_npc_ring_radius(fz)
        self.assertIsNotNone(r_est)
        assert r_est is not None
        self.assertLessEqual(r_est, 12.2)

        t23 = TaskFunctionZone.__new__(TaskFunctionZone)
        t23.cfg = VLAConfig()
        t23.bridge = SimpleNamespace(regions=[fz], buildings=[])
        t23.planner = CampusPlanner2D([], resolution=0.80, inflate_m=1.65, soft_buffer_m=0.8)
        t23.traffic_map = tmap
        t23._ring_reg = fz
        t23._snap_static_obs = [StaticBox2D("c9", "c9", "VIS_CAR", 4.4, -17.0, 0.0, 0.0, 4.3, 4.3)]
        t23._known_blockers = []
        t23._nbv_plan_map = {}
        obs = SimpleNamespace(ego=SimpleNamespace(x=7.8, y=-5.4, yaw=-math.pi / 2.0, speed=1.2, gear=1))
        ok = t23._plan_closeup_for_xy(obs, 9, 4.4, -17.0)
        self.assertTrue(ok)
        self.assertTrue(all(py >= -17.4 for _, py in t23._detour_path))


class TestTask22HybridEntryAndDeadlockFixes(unittest.TestCase):
    def _make_t22(self, reg: StaticBox2D, norm: StaticBox2D | None) -> TaskIllegalParking:
        t22 = TaskIllegalParking.__new__(TaskIllegalParking)
        t22.cfg = VLAConfig()
        regs = [r for r in (norm, reg) if r is not None]
        t22.bridge = SimpleNamespace(regions=regs, buildings=[])
        t22.planner = CampusPlanner2D([], resolution=0.80, inflate_m=1.65, soft_buffer_m=0.8)
        t22.traffic_map = DynamicTrafficMap()
        t22._primary_restricted = reg
        t22._snap_static_obs = []
        t22._known_blockers = []
        t22._front_blocker_xy = None
        t22._front_clr_tag = ""
        t22._using_safe_inner_ring = True
        return t22

    def test_22_hybrid_entry_sweeps_normal_and_aligns_inward(self) -> None:
        norm = StaticBox2D("n", "n", "NORMAL_PARKING", 26.2, 0.0, 0.0, 0.0, 30.0, 6.0)
        reg = StaticBox2D("r", "r", "RESTRICTED_PARKING", 26.2, 26.1, 0.0, 0.0, 40.0, 40.0)
        t22 = self._make_t22(reg, norm)
        ok = t22._build_safe_entry_and_inner_ring(-0.1, 0.0, reg)
        self.assertTrue(ok)
        # 1) 必经 NORMAL_PARKING 远离禁停区的外沿 (y < -4.0 且覆盖 x∈[12, 40])
        norm_pts = [p for p in t22._entry_path if p[1] < -4.0 and 12.0 <= p[0] <= 40.0]
        self.assertGreaterEqual(len(norm_pts), 20)
        # 2) 抵待机点末段航向必须严格垂直指向禁停区内部 (<10°)
        p_prev, p_end = t22._entry_path[-3], t22._entry_path[-1]
        end_yaw = math.atan2(p_end[1] - p_prev[1], p_end[0] - p_prev[0])
        assert t22._entry_inward_yaw is not None
        self.assertLess(abs(wrap_pi(end_yaw - t22._entry_inward_yaw)), math.radians(10.0))
        # 3) 安全内环扩至 ±10.0m（40×40m 外圈违停车进入 5~9m 黄金识读窗）
        assert t22._ring_hlhw is not None
        self.assertGreaterEqual(t22._ring_hlhw[0], 9.5)

    def test_22_rotated_variant_also_aligns_inward(self) -> None:
        yaw = math.radians(35.0)
        reg = StaticBox2D("r", "r", "RESTRICTED_PARKING", 30.0, 30.0, 0.0, yaw, 40.0, 40.0)
        t22 = self._make_t22(reg, None)
        ok = t22._build_safe_entry_and_inner_ring(0.0, 0.0, reg)
        self.assertTrue(ok)
        p_prev, p_end = t22._entry_path[-3], t22._entry_path[-1]
        end_yaw = math.atan2(p_end[1] - p_prev[1], p_end[0] - p_prev[0])
        assert t22._entry_inward_yaw is not None
        self.assertLess(abs(wrap_pi(end_yaw - t22._entry_inward_yaw)), math.radians(10.0))

    def test_22_patrol_end_detour_breaks_deadlock(self) -> None:
        reg = StaticBox2D("r", "r", "RESTRICTED_PARKING", 26.2, 26.1, 0.0, 0.0, 40.0, 40.0)
        t22 = self._make_t22(reg, None)
        t22._patrol_path = [(10.0, float(k)) for k in range(20)]
        t22._patrol_s = cumulative_arc_lengths(t22._patrol_path)
        t22._patrol_hint = 16  # 距终点仅 3m，再受阻必须返回 False 让 RECOVER 直接转 CLOSEUP
        obs = SimpleNamespace(ego=SimpleNamespace(x=10.0, y=16.0, yaw=math.pi / 2.0, speed=0.0, gear=1))
        self.assertFalse(t22._plan_detour_around_front(obs, frame_id=500, extra_blocker_xy=(10.0, 18.5)))


class Test15HzLogBugFixes(unittest.TestCase):
    """回归测试：113342.log 暴露的 4 大核心问题（后方静物卡死 47s、蓝售错字、15Hz 假 NPC/r_npc 漂移、VLM/OCR 在途去重）。"""

    def test_23_and_22_static_rear_3m_breaks_deadlock_with_short_reverse(self) -> None:
        fz = StaticBox2D("fz", "fz", "FUNCTION_ZONE", 0.0, 0.0, 0.0, 0.0, 50.0, 50.0)
        tmap = DynamicTrafficMap()
        for k in range(8):
            tmap._add_segment(11.0, 8.0 - k * 2.0, 11.0, 6.0 - k * 2.0, 0.0, -4.8, 4.8)

        # 1) Task 2.3：复现 113342.log 在 (-2.3,-15.3) 后方 3.3m 有静止车 -> 1.5s 内确权静物并进入短距倒车 (~1.95m)，不再死等 47s！
        t23 = TaskFunctionZone.__new__(TaskFunctionZone)
        t23.cfg = VLAConfig()
        t23.bridge = SimpleNamespace(regions=[fz])
        t23.traffic_map = tmap
        t23._ring_reg = fz
        t23.state = "CLOSEUP"
        t23._front_clr_m = 1.5
        t23._front_clr_tag = "vis_car"
        t23._front_blocker_xy = (-3.8, -16.5)
        t23._rear_clr_m = 3.3
        t23._post_recover_grace_s = 0.0
        t23._prev_yaw = None
        t23._prev_yaw_t = 0.0
        t23._yaw_rate = 0.0
        t23._snap_moving_npcs = []
        t23._snap_static_centers = [(-3.8, -16.5)]
        t23._snap_track_xy = {}
        t23._snap_done_ids = set()
        t23._snap_confirmed_xys = []
        t23._active_closeup_id = 35
        t23._yield_persist_s = 0.0
        t23._blocked_hold_s = 0.0
        t23._gap_wait_s = 0.0
        t23._move_stuck_s = 0.0
        t23._last_recover_xy = None
        t23._spot_recover_count = 0
        t23._known_blockers = []
        t23._rear_static_s = 0.0
        t23._rear_static_ref_m = float("inf")
        t23._rear_wait_s = 0.0
        t23._recover_target_back_m = 2.8
        t23._recover_static_rear = False

        obs = SimpleNamespace(ego=SimpleNamespace(x=-2.3, y=-15.3, yaw=-2.6, speed=0.0, gear=1), used_time=96.0)
        for step in range(25):
            obs.used_time = 96.0 + step * 0.1
            cmd = PlanCmd(mode="TRACK", target_speed=1.8, lookahead=(-5.0, -16.5), gear=1, reason="23_closeup#35")
            t23._apply_visual_yield(obs, cmd, dt=0.1, frame_id=1500 + step)
            if t23.state == "RECOVER_BACK":
                break
        self.assertEqual(t23.state, "RECOVER_BACK")
        self.assertTrue(t23._recover_static_rear)
        self.assertAlmostEqual(t23._recover_target_back_m, 1.95, delta=0.1)

        # 2) 若后方真有高速移动 NPC 追近 -> 必须依然拦住倒车输出 wait_rear_npc！
        t23.state = "CLOSEUP"
        t23._blocked_hold_s = 2.0
        t23._rear_static_s = 0.0
        t23._rear_clr_m = 3.3
        # 自车朝 +X (yaw=0)，移动 NPC 在后方 (-5.0, 0.0) 以 +5.5 m/s 追来 -> rear_threat=True
        obs_npc = SimpleNamespace(ego=SimpleNamespace(x=0.0, y=0.0, yaw=0.0, speed=0.0, gear=1), used_time=100.0)
        t23._snap_moving_npcs = [(-5.0, 0.0, 5.5, 0.0, 100.0, 1600)]
        cmd_npc = t23._apply_visual_yield(
            obs_npc,
            PlanCmd(mode="TRACK", target_speed=1.8, lookahead=(4.0, 0.0), gear=1, reason="23_closeup#35"),
            dt=0.1,
            frame_id=1600,
        )
        self.assertEqual(t23.state, "CLOSEUP")
        self.assertIn("wait_rear_npc", cmd_npc.reason)

        # 3) Task 2.2 同样在后方 3.3m 稳定静物下解除死等进入短距倒车
        t22 = TaskIllegalParking.__new__(TaskIllegalParking)
        t22.cfg = VLAConfig()
        t22.bridge = SimpleNamespace(regions=[fz])
        t22.traffic_map = tmap
        t22._primary_restricted = fz
        t22.state = "CLOSEUP"
        t22._front_clr_m = 1.4
        t22._front_clr_tag = "vis_car"
        t22._front_blocker_xy = (-3.8, -16.5)
        t22._rear_clr_m = 3.3
        t22._post_recover_grace_s = 0.0
        t22._snap_moving_npcs = []
        t22._snap_static_centers = [(-3.8, -16.5)]
        t22._snap_track_xy = {}
        t22._snap_done_ids = set()
        t22._snap_confirmed_xys = []
        t22._active_closeup_id = 12
        t22._yield_persist_s = 0.0
        t22._blocked_hold_s = 0.0
        t22._gap_wait_s = 0.0
        t22._move_stuck_s = 0.0
        t22._last_recover_xy = None
        t22._spot_recover_count = 0
        t22._known_blockers = []
        t22._rear_static_s = 0.0
        t22._rear_static_ref_m = float("inf")
        t22._rear_wait_s = 0.0
        t22._recover_target_back_m = 2.8
        t22._recover_static_rear = False

        for step in range(25):
            obs.used_time = 96.0 + step * 0.1
            cmd22 = PlanCmd(mode="TRACK", target_speed=1.8, lookahead=(-5.0, -16.5), gear=1, reason="22_closeup#12")
            t22._apply_visual_yield(obs, cmd22, dt=0.1, frame_id=1500 + step)
            if t22.state == "RECOVER_BACK":
                break
        self.assertEqual(t22.state, "RECOVER_BACK")
        self.assertTrue(t22._recover_static_rear)

    def test_garbled_color_lan_shou_and_unknown_mid_chars(self) -> None:
        from vla_scenarios.core.text_parser import parse_compliance_rules

        # 1) 113342.log 原文 'R01不允许蓝售小轿车' 直接精准恢复出 ('blue',) + ('car',)
        rules_ok = parse_compliance_rules("R01不允许蓝售小轿车\nR02禁止三轮车")
        self.assertEqual(len(rules_ok), 2)
        self.assertEqual(rules_ok[0].colors, ("blue",))
        self.assertEqual(rules_ok[0].vehicle_types, ("car",))
        self.assertFalse(TaskFunctionZone._is_garbled_color_rule(rules_ok[0]))
        self.assertFalse(TaskFunctionZone._is_garbled_color_rule(rules_ok[1]))

        # 2) 无法识别颜色字的残缺串 'R01不允许面售小轿车' 必须被 _is_garbled_color_rule 拦截拒锁
        rules_bad = parse_compliance_rules("R01不允许面售小轿车\nR02禁止电动三轮车")
        self.assertEqual(len(rules_bad), 2)
        self.assertEqual(rules_bad[0].colors, ())
        self.assertTrue(TaskFunctionZone._is_garbled_color_rule(rules_bad[0]))
        self.assertFalse(TaskFunctionZone._is_garbled_color_rule(rules_bad[1]))

    def test_15hz_static_car_jitter_never_becomes_false_npc_or_pollutes_traffic_map(self) -> None:
        fz = StaticBox2D("fz", "fz", "FUNCTION_ZONE", 0.0, 0.0, 0.0, 0.0, 50.0, 50.0)
        tmap = DynamicTrafficMap()
        dummy_det = SimpleNamespace(detect_vehicles=lambda *a, **kw: [])
        dummy_ocr = SimpleNamespace(read_vehicle_sticker=lambda *a, **kw: (None, 0.0, ""))
        trk = WorldVehicleTracker(dummy_det, dummy_ocr, [fz], traffic_map=tmap)

        # 15.4Hz (dt=0.065s) 连续 60 帧 (3.9s)：
        # - 1 辆外围静止车在 (17.5, 0.0) 叠加 ±0.25m 锯齿单目抖动
        # - 1 辆真实移动 NPC 沿 x=11.0m 以 -4.8 m/s 南下
        dt = 0.065
        npc_flag_t: float | None = None
        for step in range(60):
            t_now = step * dt
            jitter_x = 0.25 if (step % 2 == 0) else -0.25
            jitter_y = 0.18 if (step % 3 == 0) else -0.18
            npc_y = 12.0 - 4.8 * t_now
            matched = trk._associate_batch_hungarian(
                [
                    (17.5 + jitter_x, 0.0 + jitter_y, 1.0, 8.5, 0.2),
                    (11.0, npc_y, 1.0, 6.5, 0.2),
                ],
                frame_id=step + 1,
                timestamp=t_now,
            )
            for item in matched:
                if item.is_moving_npc or (
                    (not item.static_confirmed)
                    and item.has_plaque_hits == 0
                    and item.near_seen_frames >= 3
                    and item.kalman_speed >= 1.8
                    and item.max_disp >= 1.0
                ):
                    tmap.record_npc_sample(item.track_id, item.x, item.y, item.vx, item.vy, t_now)
            if npc_flag_t is None and any(t.is_moving_npc and abs(t.x - 11.0) < 2.0 for t in trk.tracks):
                npc_flag_t = t_now

        static_trks = [t for t in trk.tracks if abs(t.x - 17.5) < 2.0]
        moving_trks = [t for t in trk.tracks if abs(t.x - 11.0) < 2.0]
        self.assertEqual(len(static_trks), 1)
        self.assertFalse(static_trks[0].is_moving_npc)
        self.assertTrue(static_trks[0].static_confirmed)
        self.assertEqual(len(moving_trks), 1)
        self.assertTrue(moving_trks[0].is_moving_npc)
        self.assertIsNotNone(npc_flag_t)
        self.assertLessEqual(float(npc_flag_t), 0.65)
        # traffic_map 环半径必须精准落在 11.0m（绝不被 17.5m 静止车拉偏！）
        r_est = tmap.estimate_npc_ring_radius(fz)
        self.assertIsNotNone(r_est)
        self.assertAlmostEqual(float(r_est), 11.0, delta=0.6)

    def test_inflight_vlm_ttl_prevents_duplicate_scoring_and_auto_expires(self) -> None:
        import numpy as np
        from vla_scenarios.core.camera_proj import CameraCalibration
        from vla_scenarios.core.vision_det import VisualDetection

        det = SimpleNamespace(
            detect_vehicles=lambda bgr, *, cam_role="front", attach_plaques=True: (
                [VisualDetection(cls_name="car", conf=0.9, bbox=(270, 260, 370, 340))] if cam_role == "front" else []
            )
        )
        ocr = SimpleNamespace(read_vehicle_sticker=lambda *a, **kw: (None, 0.0, ""))
        vlm = SimpleNamespace(
            available=True,
            encode_image_bgr=lambda crop: np.ones((8,), dtype=np.float32),
            classify_vehicle_type=lambda crop, *, img_emb=None: ("car", 0.9),
            classify_body_color=lambda crop, *, img_emb=None: ("blue", 0.9),
            match_open_prompts=lambda crop, prompts, *, img_emb=None: 0.1,
        )
        fz = StaticBox2D("fz", "fz", "FUNCTION_ZONE", 0.0, 0.0, 0.0, 0.0, 50.0, 50.0)
        trk = WorldVehicleTracker(det, ocr, [fz], vlm=vlm)
        cam = CameraCalibration("0", "front", 640, 480, 123.17, 123.17, 320.0, 240.0, 1.67, 0.0, 1.91, 0.0)
        img = np.full((480, 640, 3), 120, dtype=np.uint8)
        frames = [SimpleNamespace(id="0", frame=img)]

        # 帧 10 派发 1 次 VLM；帧 11 在途期间绝不重复派发同一 track
        pkg10 = trk.update_tracks_fast(0.0, 0.0, 0.0, frames, {"0": cam}, frame_id=10, run_ocr=False, classify_attributes=True, timestamp=1.0)
        self.assertEqual(len(pkg10["vlm_jobs"]), 1)
        pkg11 = trk.update_tracks_fast(0.0, 0.0, 0.0, frames, {"0": cam}, frame_id=11, run_ocr=False, classify_attributes=True, timestamp=1.07)
        self.assertEqual(len(pkg11["vlm_jobs"]), 0)

        # 若 pkg10 被单槽邮箱覆盖未执行，超过 TTL (帧 30) 后自动恢复可派发，绝不永久饿死
        pkg30 = trk.update_tracks_fast(0.0, 0.0, 0.0, frames, {"0": cam}, frame_id=30, run_ocr=False, classify_attributes=True, timestamp=2.3)
        self.assertEqual(len(pkg30["vlm_jobs"]), 1)

        # 正常消费后立刻释放去重并累加 vlm_scored_frames
        trk.run_recognition_jobs(pkg30)
        self.assertEqual(trk.tracks[0].vlm_scored_frames, 1)
        pkg31 = trk.update_tracks_fast(0.0, 0.0, 0.0, frames, {"0": cam}, frame_id=31, run_ocr=False, classify_attributes=True, timestamp=2.37)
        self.assertEqual(len(pkg31["vlm_jobs"]), 1)


if __name__ == "__main__":
    unittest.main()
