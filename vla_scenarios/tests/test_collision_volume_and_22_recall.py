"""新双层碰撞体积模型、转向摩擦圆加速度抑制与 2.2 停车违规检测率提升专项回归单测。"""

from __future__ import annotations

import math
import unittest
from collections import defaultdict
from types import SimpleNamespace

import numpy as np

from vla_scenarios.config import VLAConfig
from vla_scenarios.core.bezier_motion import (
    cubic_bezier_pursuit_target,
    plan_cubic_bezier_npc_dodge,
    plan_cubic_bezier_static_bypass,
    smooth_polyline_cubic_bezier,
)
from vla_scenarios.core.camera_proj import CameraCalibration
from vla_scenarios.core.collision_volume import (
    EgoCollisionVolume,
    ObstacleVolume2D,
    obstacle_volume_from_camera_det,
    obstacle_volume_from_static_box,
    planning_core_size_for_class,
)
from vla_scenarios.core.control_bridge import (
    FrameObservation,
    PlanCmd,
    StaticBox2D,
    VLAControlBridge,
    cumulative_arc_lengths,
    dist,
)
from vla_scenarios.core.traffic_map import DynamicTrafficMap
from vla_scenarios.core.world_tracker import TrackedVehicle, WorldVehicleTracker
from vla_scenarios.tasks.task_illegal_parking import TaskIllegalParking


class _GearMode:
    NEUTRAL = 0
    DRIVE = 1
    REVERSE = 2
    PARKING = 3


class _VehicleControl:
    def __init__(
        self,
        throttle: float = 0.0,
        brake: float = 0.0,
        steering: float = 0.0,
        gear: int = 1,
        **kwargs,
    ) -> None:
        self.throttle = throttle
        self.brake = brake
        self.steering = steering
        self.gear = gear
        for k, v in kwargs.items():
            setattr(self, k, v)


class _Mod:
    GearMode = _GearMode
    VehicleControl = _VehicleControl


class _StubStatic:
    def __init__(self, regions=None, buildings=None) -> None:
        self.lanes = []
        self.stop_signs = []
        self.vla_extension = SimpleNamespace(regions=regions or [], buildings=buildings or [])


class TestCollisionVolumeAndTurningDynamics(unittest.TestCase):
    def test_ackermann_swept_collision_volume_catches_flank_turn_and_allows_escape(self) -> None:
        """大转角阿克曼扫掠包络必须拦住切角/外摆侧方车辆，同时允许反向打轮远离紧贴侧后方的静车（零自锁）。"""
        ego_vol = EgoCollisionVolume()
        # 左前侧方 (2.4, 2.25) 停有一辆轿车：直行 (steer=0) 完全不碰，左满舵 (steer=+0.95) 扫掠弧必命中！
        flank_car = ObstacleVolume2D.create("vis_side_left_car", 2.4, 2.25, 0.0, 4.4, 1.95)

        clr_straight, _, _ = ego_vol.swept_clearance_to_obstacles(0.0, 0.0, 0.0, 0.0, [flank_car], horizon_m=7.5)
        self.assertTrue(math.isinf(clr_straight))

        clr_left, tag_left, _ = ego_vol.swept_clearance_to_obstacles(0.0, 0.0, 0.0, 0.95, [flank_car], horizon_m=7.5)
        self.assertLess(clr_left, 3.2)
        self.assertEqual(tag_left, "vis_side_left_car")

        # 身后左后侧 (-1.8, 1.65) 贴近静车时，向右打轮驶离 (steer=-0.65) 不得误锁死
        rear_side_car = ObstacleVolume2D.create("map_rear_flank", -1.8, 1.65, 0.0, 2.6, 2.0)
        clr_escape, _, _ = ego_vol.swept_clearance_to_obstacles(0.0, 0.0, 0.0, -0.65, [rear_side_car], horizon_m=6.0)
        self.assertTrue(math.isinf(clr_escape))

    def test_camera_det_volume_and_43797_baseline_planner_config(self) -> None:
        """保留 437.97 (857.14 检测率) 基线 0.80m/1.70m 快速 A* 配置，同时实时相机碰撞体积准确还原障碍尺寸且速度上限下调。"""
        ob_det = obstacle_volume_from_camera_det(
            "bus",
            6.0,
            1.2,
            [(6.0, -0.8), (6.0, 1.2), (6.0, 3.2)],
            0.0,
            0.0,
            tag_prefix="vis",
        )
        self.assertGreaterEqual(ob_det.length_m, 3.8)
        self.assertEqual(planning_core_size_for_class("car"), 2.75)

        cfg = VLAConfig()
        self.assertLessEqual(cfg.patrol_speed_mps, 3.60)
        self.assertLessEqual(cfg.patrol_max_accel_mps2, 1.10)
        self.assertLessEqual(cfg.patrol_max_decel_mps2, 1.35)
        norm = StaticBox2D("norm", "norm", "NORMAL_PARKING", 26.2, 0.0, 0.0, 0.0, 30.0, 6.0)
        rest = StaticBox2D("rest", "rest", "RESTRICTED_PARKING", 26.2, 26.1, 0.0, 0.0, 40.0, 40.0)
        bridge = VLAControlBridge(_StubStatic([], []), vla_cfg=cfg)
        bridge.regions = [norm, rest]
        bridge.buildings = []
        t22 = TaskIllegalParking(bridge, ocr=None, detector=None, cfg=cfg)  # type: ignore[arg-type]
        try:
            self.assertAlmostEqual(t22.planner.resolution, 0.80)
            self.assertAlmostEqual(t22.planner.inflate_m, 1.70)
        finally:
            t22.close()

    def test_turning_curvature_speed_cap_and_unwind_spike_suppression(self) -> None:
        """急弯/大航向偏差入弯自动压速，且中速回正方向盘释放侧偏阻力时严控油门 <=0.0042（消除 f=701 a_raw=5.77 扣分），2.1 直道保持 7.2m/s。"""
        cfg = VLAConfig(chassis_mode="high_gain")
        bridge = VLAControlBridge(_StubStatic([], []), vla_cfg=cfg)
        pt = bridge.controller.lon_state.pt
        pt.high_gain_chassis = True
        pt.normal_chassis = False
        pt.in_high_gear = False

        # 1) 2.1 直道 7.2 m/s 巡航完全不受影响
        straight_path = [(float(i), 0.0) for i in range(40)]
        straight_s = cumulative_arc_lengths(straight_path)
        obs_21 = FrameObservation()
        obs_21.ego.x, obs_21.ego.y, obs_21.ego.yaw, obs_21.ego.speed = 2.0, 0.0, 0.0, 6.5
        obs_21.ego.rear_x, obs_21.ego.rear_y = 0.6, 0.0
        cmd_21, _, _ = bridge.track_polyline_cmd(obs_21, straight_path, straight_s, 0, target_speed=7.2)
        self.assertAlmostEqual(cmd_21.target_speed, 7.2, places=2)

        # 2) 2.2 园区大航向折角切入（车头偏角 65°）自动降速至 <2.2 m/s，杜绝 3.8 m/s 满速猛打轮
        obs_turn_in = FrameObservation()
        obs_turn_in.ego.x, obs_turn_in.ego.y = 2.0, 0.0
        obs_turn_in.ego.rear_x, obs_turn_in.ego.rear_y = 0.8, -0.8
        obs_turn_in.ego.yaw = math.radians(65.0)
        obs_turn_in.ego.speed = 3.2
        cmd_in, _, _ = bridge.track_polyline_cmd(
            obs_turn_in,
            straight_path,
            straight_s,
            0,
            target_speed=3.8,
            reason="22_patrol_read",
        )
        self.assertLess(cmd_in.target_speed, 2.25)

        # 3) 复现 124845 f=701：v=1.70m/s 从大舵角回正 (steer: -0.72 -> -0.20) 且 raw=+1.25m/s² 时，立即将油门压至 <=0.0042！
        obs_uw = FrameObservation()
        obs_uw.ego.speed = 1.70
        obs_uw.ego.signed_speed = 1.70
        obs_uw.ego.accel_lon = 0.95
        obs_uw.ego.accel_lon_raw = 1.25
        obs_uw.ego.yaw = 0.0
        bridge._last_cmd_steer = -0.72
        cmd_uw = PlanCmd(mode="TRACK", target_speed=3.2, speed_ceiling=7.5, lookahead=(10.0, 0.4), gear=1, reason="22_patrol_read")
        vc_uw = bridge.compute_control(obs_uw, cmd_uw, 0.066, metacar_mod=_Mod, enable_collision_shield=False)
        self.assertLessEqual(vc_uw.throttle, 0.0042)


class TestTask22RecallAndCollisionFixes(unittest.TestCase):
    def test_static_rear_car_never_triggers_vo_rear_clear_ramming(self) -> None:
        """复现 112611 f=1177..1200 (-400分 4连撞)：后方 0.8m 停着静止车 (rear_threat=False) 绝不可触发 22_vo_rear_clear 强推油门！"""
        reg = StaticBox2D("r", "r", "RESTRICTED_PARKING", 26.2, 26.1, 0.0, 0.0, 40.0, 40.0)
        tmap = DynamicTrafficMap()
        for k in range(8):
            tmap._add_segment(42.0, 12.0 + k * 2.5, 42.0, 14.5 + k * 2.5, 0.0, 3.5, 3.5)

        t22 = TaskIllegalParking.__new__(TaskIllegalParking)
        t22.cfg = VLAConfig()
        t22.bridge = SimpleNamespace(regions=[reg], _last_cmd_steer=-0.85)
        t22.traffic_map = tmap
        t22._primary_restricted = reg
        t22.state = "PATROL_SWEEP"
        t22._front_clr_m = 9.0
        t22._front_clr_tag = ""
        t22._front_blocker_xy = None
        t22._rear_clr_m = 0.8
        t22._post_recover_grace_s = 0.0
        t22._snap_moving_npcs = []
        t22._snap_static_centers = []
        t22._snap_static_volumes = [obstacle_volume_from_static_box(StaticBox2D("c", "c", "VIS_CAR", 37.9, 37.8, 0.0, 0.0, 2.75, 2.75))]
        t22._yield_persist_s = 0.0
        t22._blocked_hold_s = 0.0
        t22._gap_wait_s = 0.0
        t22._move_stuck_s = 0.0

        obs = SimpleNamespace(ego=SimpleNamespace(x=35.9, y=35.7, yaw=0.1, speed=0.72, gear=1), used_time=78.0)
        t22._front_clr_m = 4.2
        t22._front_clr_tag = "vis_side_left_car"
        cmd = PlanCmd(mode="TRACK", target_speed=1.9, lookahead=(37.0, 39.2), gear=1, reason="22_patrol_read")
        out_cmd = t22._apply_visual_yield(obs, cmd, dt=0.066, frame_id=1182)
        self.assertNotIn("vo_rear_clear", out_cmd.reason)
        # 实时侧翼视觉检测到 4.2m 车辆时提前从 1.9m/s 柔和压低至 ~1.45m/s，绝不因后方 0.8m 静车强推油门至 2.4+m/s
        self.assertLess(out_cmd.target_speed, 1.50)

    def test_space_carving_evicts_npc_ghost_and_best_crop_rescues_unread_22_car(self) -> None:
        """自由空间视觉雕刻自动清除空地幽灵轨；终报前 ensure_ocr_for_unread_tracks 从缓存最清晰近景图救回漏读违停车。"""
        reg = StaticBox2D("r", "r", "RESTRICTED_PARKING", 26.2, 26.1, 0.0, 0.0, 40.0, 40.0)
        cam_f = CameraCalibration(
            cam_id="0",
            role="front",
            width=640,
            height=480,
            fx=184.75,
            fy=138.56,
            cx=320.0,
            cy=240.0,
            pos_x=1.67,
            pos_y=0.0,
            pos_z=1.91,
            ori_z_deg=0.0,
        )
        rescued_calls: list[bool] = []

        def _fake_read(bgr, bbox, plaque_box=None, expected_prefix=None, far_recall=False):
            rescued_calls.append(bool(far_recall))
            return ("B-05", 0.84, "door")

        tr = WorldVehicleTracker(
            detector=SimpleNamespace(detect_vehicles=lambda *a, **kw: []),  # type: ignore[arg-type]
            ocr=SimpleNamespace(read_vehicle_sticker=_fake_read),  # type: ignore[arg-type]
            regions=[reg],
            yaw_sign=-1.0,
        )
        ghost = TrackedVehicle(track_id=1, x=26.0, y=26.0, seen_frames=7, best_depth_m=8.0, last_seen_frame=10)
        real_unread = TrackedVehicle(
            track_id=2,
            x=30.5,
            y=11.8,
            seen_frames=18,
            best_depth_m=3.2,
            has_plaque_hits=3,
            static_confirmed=True,
            last_seen_frame=90,
            best_ocr_crop=(np.zeros((120, 140, 3), dtype=np.uint8), (20, 20, 110, 100), (45, 8, 85, 25), 3.2),
            best_ocr_crop_score=145.0,
        )
        tr.tracks = [ghost, real_unread]

        # 自车在 (20.0, 26.0) 朝 +X 正对 (26.0, 26.0) 6.0m 处连续 4 帧看到空无一车的地面 -> ghost 被雕刻剔除！
        for fid in (20, 24, 28, 32):
            tr._carve_empty_space_ghosts(
                20.0,
                26.0,
                0.0,
                [(cam_f, 480, 640, [])],
                matched_ids=set(),
                frame_id=fid,
            )
        self.assertTrue(ghost.is_evicted_ghost)
        boxes = tr.export_static_obstacle_boxes(current_frame=40, use_physical_volume=True)
        self.assertEqual([b.id for b in boxes], ["vis_car_2"])
        self.assertEqual(boxes[0].length, 2.75)

        # 终报兜底复核成功从缓存近景裁剪图读出 B-05 并进入合并违停结果
        n_res = tr.ensure_ocr_for_unread_tracks(max_rescue=8)
        self.assertEqual(n_res, 1)
        self.assertEqual(rescued_calls, [True])
        merged = tr.merge_duplicate_id_tracks()
        self.assertEqual([m.best_id()[0] for m in merged], ["B-05"])

    def test_cubic_bezier_staircase_smoothing_static_bypass_and_dynamic_npc_dodge(self) -> None:
        """验证：
        1) 0.6m 稠密 A* 直角阶梯折线经去锯齿 + 四控制点三次贝塞尔平滑后真正生成圆滑切角（修复旧版 d<1.2m 跳过零平滑）；
        2) 静态障碍双段三次贝塞尔横向绕行起点切线严格对齐 ego.yaw 且安全绕过阻挡车；
        3) 复现 134302/134644 @(31.0,35.8) 迎面/同轨移动 NPC 逼近：拒绝原地 HOLD 挨撞，主动生成三次贝塞尔 S 曲线滑入内侧无碰安全带！
        """
        # 1) 0.6m 采样直角路径平滑检验
        dense_corner = [(i * 0.6, 0.0) for i in range(15)] + [(8.4, j * 0.6) for j in range(1, 15)]
        smoothed = smooth_polyline_cubic_bezier(dense_corner, max_cut_m=3.6)
        min_corner_d = min(dist(px, py, 8.4, 0.0) for px, py in smoothed)
        self.assertGreater(min_corner_d, 0.85, "0.6m A* 直角必须被三次贝塞尔圆滑切开，不再保留死折角")

        # 2) 双段三次贝塞尔静态绕障（含航向感知 SAT OBB 校验：3.8m 前向净距丝滑绕过，1.8m 贴脸危险距拒绝硬拐防刮车门）
        patrol_line = [(float(k), 26.0) for k in range(20, 42)]
        blk_xy = (28.4, 26.0)
        bypass = plan_cubic_bezier_static_bypass(
            (21.5, 26.0),
            0.0,
            patrol_line,
            hint_idx=1,
            rejoin_idx=17,
            static_obs=[],
            blocker_xy=blk_xy,
        )
        self.assertIsNotNone(bypass)
        assert bypass is not None
        init_yaw = math.atan2(bypass[1][1] - bypass[0][1], bypass[1][0] - bypass[0][0])
        self.assertLess(abs(init_yaw), math.radians(10.0))
        self.assertGreaterEqual(max(abs(py - 26.0) for _, py in bypass), 2.5)
        too_close_bypass = plan_cubic_bezier_static_bypass(
            (21.5, 26.0),
            0.0,
            patrol_line,
            hint_idx=1,
            rejoin_idx=17,
            static_obs=[],
            blocker_xy=(26.0, 26.0),
        )
        self.assertIsNone(too_close_bypass)

        # 3) 复现 @(31.0, 35.8) 固定轨迹移动 NPC 沿北沿迎头逼近（15.5m 处入直道）：拒绝继续前冲停死挨撞，主动生成三次贝塞尔闪避滑入内侧安全带！
        reg = StaticBox2D("r", "r", "RESTRICTED_PARKING", 26.2, 26.1, 0.0, 0.0, 40.0, 40.0)
        moving_npcs = [(15.5, 35.8, 3.6, 0.0, 75.0, 1125)]
        dodge = plan_cubic_bezier_npc_dodge(
            (31.0, 35.8),
            math.pi,
            0.4,
            moving_npcs,
            static_obs=[],
            current_time=75.05,
            current_frame=1126,
            zone_box=reg,
            front_clr_m=8.5,
        )
        self.assertIsNotNone(dodge)
        assert dodge is not None
        ev_pts, ev_spd, _ = dodge
        self.assertGreaterEqual(ev_spd, 1.85)
        # 闪避终点必须向禁停区内侧 (y < 32.4) 横向滑出 NPC y=35.8 碰撞走廊 >=3.4m
        self.assertLessEqual(ev_pts[-1][1], 32.4)

        # 验证接入 TaskIllegalParking._apply_visual_yield 后直接进入 DETOUR 贝塞尔闪避而非原地 HOLD
        t22 = TaskIllegalParking.__new__(TaskIllegalParking)
        t22.cfg = VLAConfig()
        t22.bridge = SimpleNamespace(regions=[reg], buildings=[])
        t22.traffic_map = DynamicTrafficMap()
        t22._primary_restricted = reg
        t22.state = "PATROL_SWEEP"
        t22._patrol_path = [(36.0 - k * 1.0, 35.8) for k in range(20)]
        t22._patrol_hint = 5
        t22._front_clr_m = 8.5
        t22._front_clr_tag = ""
        t22._front_blocker_xy = None
        t22._rear_clr_m = 9.0
        t22._post_recover_grace_s = 0.0
        t22._snap_moving_npcs = moving_npcs
        t22._snap_static_obs = []
        t22._snap_static_centers = []
        t22._yield_persist_s = 0.0
        t22._blocked_hold_s = 0.0
        t22._gap_wait_s = 0.0
        t22._move_stuck_s = 0.0

        obs_ev = SimpleNamespace(ego=SimpleNamespace(x=31.0, y=35.8, yaw=math.pi, speed=0.4, gear=1), used_time=75.05)
        base_cmd = PlanCmd(mode="TRACK", target_speed=2.2, lookahead=(27.0, 35.8), gear=1, reason="22_patrol_read")
        ev_cmd = t22._apply_visual_yield(obs_ev, base_cmd, dt=0.066, frame_id=1126)
        self.assertEqual(t22.state, "DETOUR")
        self.assertIn("22_bezier_evade_npc", ev_cmd.reason)
        self.assertGreater(ev_cmd.target_speed, 1.8)

        # 4) 三次贝塞尔预瞄导引平滑验证
        pt_p, kap_p = cubic_bezier_pursuit_target(0.0, 0.0, 0.0, (4.0, 2.0), math.radians(35.0))
        self.assertTrue(0.5 < pt_p[0] < 3.8 and 0.05 < pt_p[1] < 1.9)
        self.assertGreater(kap_p, 0.0)

    def test_23_ghost_rule_001_and_garbled_tail_blocked(self) -> None:
        """111426.log 回归：远距 '001不允许蓝色小帮' 绝不可生成 R001 幽灵规则或丢掉车型锁成 FORBID(blue, all)！"""
        from collections import defaultdict
        from vla_scenarios.core.text_parser import parse_compliance_rules
        from vla_scenarios.tasks.task_function_zone import TaskFunctionZone

        # 801/802 与小箭车/小桥 形近错字直接归一为干净 R01/R02
        r_ocr = parse_compliance_rules("801 不分许蓝售小箭车\n802\n禁止三轮车")
        self.assertEqual([ (r.rule_code, r.colors, r.vehicle_types) for r in r_ocr ], [
            ("R01", ("blue",), ("car",)),
            ("R02", (), ("tricycle",)),
        ])

        # '001不允许蓝色小帮' 规则号必须归一为 R01，且被 _is_garbled_color_rule 识出车型尾部残缺
        r_early = parse_compliance_rules("001不允许蓝色小帮\nR02禁止三轮车")
        self.assertEqual(r_early[0].rule_code, "R01")
        self.assertTrue(TaskFunctionZone._is_garbled_color_rule(r_early[0]))
        # 正常无车型简写如 'R01禁止红车' / 'R02仅允许白车进入' 绝不能被误判为残缺
        r_short = parse_compliance_rules("R01禁止红车\nR02仅允许白车进入")
        self.assertFalse(TaskFunctionZone._is_garbled_color_rule(r_short[0]))
        self.assertFalse(TaskFunctionZone._is_garbled_color_rule(r_short[1]))

        # 模拟跨帧投票：首帧 '001不允许蓝色小帮' + 后续帧 'R01 不允许蓝色小轿车'，聚合后严格只有 R01 与 R02 两条无损规则！
        polls = [
            [{"kind": "rules", "hits": [("front", ["001不允许蓝色小帮", "R02禁止三轮车"], 0.83)]}],
            [{"kind": "rules", "hits": [("front", ["R01 不允许蓝色小轿车", "R02禁止三轮车"], 0.96)]}],
            [{"kind": "rules", "hits": [("front", ["R01 不允许蓝色小轿车", "R02禁止三轮车"], 0.98)]}],
        ]
        t23 = TaskFunctionZone.__new__(TaskFunctionZone)
        t23.cfg = VLAConfig()
        t23._last_rule_dbg_s = -99.0
        t23._rule_votes = defaultdict(float)
        t23._rule_hits = defaultdict(int)
        t23._vision_worker = SimpleNamespace(busy=True, poll_all=lambda: polls.pop(0) if polls else [])

        self.assertIsNone(t23._try_read_rule_board([], {}, frame_id=1, used_time=4.4))
        self.assertIsNone(t23._try_read_rule_board([], {}, frame_id=2, used_time=6.3))
        locked = t23._try_read_rule_board([], {}, frame_id=3, used_time=8.0)
        self.assertIsNotNone(locked)
        assert locked is not None
        self.assertEqual(len(locked), 2)
        self.assertEqual([(r.rule_code, r.colors, r.vehicle_types) for r in locked], [
            ("R01", ("blue",), ("car",)),
            ("R02", (), ("tricycle",)),
        ])

    def test_22_static_40x40_switches_to_outer_perimeter_while_dynamic_uses_inner_ring(self) -> None:
        """213632.log vs 112611.log 回归：2.2(二) 40x40 静态场景待机确认无 NPC 后自动切无障碍外围环，2.2(三) 保持安全内环。"""
        from vla_scenarios.core.traffic_map import DynamicTrafficMap
        from vla_scenarios.tasks.task_illegal_parking import TaskIllegalParking

        reg40 = StaticBox2D("rp40", "rp40", "RESTRICTED_PARKING", 26.2, 26.1, 0.0, 0.0, 40.0, 40.0)
        norm_reg = StaticBox2D("np", "np", "NORMAL_PARKING", 26.2, 0.0, 0.0, 0.0, 30.0, 6.0)

        t22_static = TaskIllegalParking.__new__(TaskIllegalParking)
        t22_static.cfg = VLAConfig()
        t22_static.bridge = SimpleNamespace(regions=[norm_reg, reg40], buildings=[], _last_cmd_steer=0.0)
        t22_static.traffic_map = DynamicTrafficMap()
        t22_static._primary_restricted = reg40
        t22_static._vision_worker = SimpleNamespace(busy=True)
        t22_static._snap_moving_npcs = []
        t22_static._snap_unread_centers = []
        t22_static._front_clr_m = 15.0
        t22_static._quad_visited = set()
        self.assertTrue(t22_static._build_safe_entry_and_inner_ring(0.0, 0.0, reg40))
        self.assertTrue(t22_static._using_safe_inner_ring)
        t22_static.state = "OBSERVE_ENTRY"
        obs_st = SimpleNamespace(ego=SimpleNamespace(x=49.3, y=27.0, yaw=math.pi, speed=0.0, gear=1), used_time=38.0, time_limit=200.0)
        t22_static.step(obs_st, None, [], {}, dt=1.5, frame_id=600, metacar_mod=None)
        self.assertEqual(t22_static.state, "PATROL_SWEEP")
        self.assertFalse(t22_static._using_safe_inner_ring)
        # 外围黄金巡检线距中心应 >= 15.5m（避开 ±10m 腹地车堆）
        max_dx = max(abs(px - reg40.x) for px, _ in t22_static._patrol_path)
        self.assertGreaterEqual(max_dx, 15.5)

    def test_b14_typo_recovery_and_edge_false_npc_immunity(self) -> None:
        """064459.log 回归：前导零场景下孤立 B-14 反光误读自动纠偏回 B-04；广角边缘裁切跳变不误判为移动 NPC。"""
        from vla_scenarios.core.world_tracker import TrackedVehicle, WorldVehicleTracker

        reg = StaticBox2D("rp", "rp", "RESTRICTED_PARKING", 26.2, 21.9, 0.0, 0.0, 30.0, 30.0)
        trk_mgr = WorldVehicleTracker(SimpleNamespace(), SimpleNamespace(), [reg])

        # 1) 广角边缘 (edge_margin=0.84->0.74) 连续转弯投影漂移 4.1m 进入中区 (0.25)，绝不误判为 is_moving_npc
        drift_seq = [
            (30.0, 20.0, 12.4, 0.84),
            (30.9, 20.6, 12.1, 0.79),
            (31.8, 21.2, 11.9, 0.75),
            (32.7, 21.8, 10.2, 0.35),
            (33.1, 22.1, 9.0, 0.25),
            (33.2, 22.1, 8.4, 0.20),
        ]
        for k, (wx_d, wy_d, dep_d, em_d) in enumerate(drift_seq, start=1):
            trk_mgr._associate_batch_hungarian([(wx_d, wy_d, 1.0, dep_d, em_d)], frame_id=k, timestamp=1.0 + 0.15 * k)
        self.assertEqual(len(trk_mgr.tracks), 1)
        self.assertFalse(trk_mgr.tracks[0].is_moving_npc)

        # 2) 前导零场景 (B-01, B-05, B-06) 中孤立 B-14 (sc=2.58) 自动纠偏为缺失的 B-04
        trk_mgr.tracks.clear()
        for idx, (sid, sc, px, py) in enumerate([
            ("B-01", 5.2, 34.7, 25.8),
            ("B-05", 3.5, 35.6, 16.6),
            ("B-06", 3.8, 17.2, 22.7),
            ("B-14", 2.58, 27.2, 31.6),
        ], start=1):
            tv = TrackedVehicle(track_id=idx, x=px, y=py, seen_frames=30, static_confirmed=True)
            tv.id_votes[sid] = sc
            trk_mgr.tracks.append(tv)
        merged = trk_mgr.merge_duplicate_id_tracks()
        out_ids = sorted(t.best_id()[0] for t in merged if t.best_id()[0] is not None)
        self.assertEqual(out_ids, ["B-01", "B-04", "B-05", "B-06"])


if __name__ == "__main__":
    unittest.main()
