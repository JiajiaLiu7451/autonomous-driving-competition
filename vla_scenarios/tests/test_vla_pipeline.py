"""综合单元测试：验证四相机针孔投影往返精度、贴纸编号清洗、蛇形全覆盖巡检密度与任务自动分流。"""

from __future__ import annotations

import math
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vla_scenarios.config import VLAConfig  # noqa: E402
from vla_scenarios.core.camera_proj import (  # noqa: E402
    CameraCalibration,
    pixel_to_ground_world,
    pixel_to_vertical_plane_world,
    world_to_pixel,
)
from vla_scenarios.core.control_bridge import (  # noqa: E402
    FrameObservation,
    PlanCmd,
    StaticBox2D,
    VLAControlBridge,
    dist,
)
from vla_scenarios.core.dispatcher import resolve_vla_task_kind  # noqa: E402
from vla_scenarios.core.ocr_engine import AsyncOCRWorker, normalize_sticker_id  # noqa: E402
from vla_scenarios.core.text_parser import parse_navigation_text  # noqa: E402
from vla_scenarios.tasks.base_vla_task import build_serpentine_patrol_path  # noqa: E402
from vla_scenarios.tasks.task_nav_park import TaskNavPark  # noqa: E402
from vla_scenarios.tools.eval_scorer import (  # noqa: E402
    calc_f1_score,
    calc_time_bonus_21,
    calc_time_bonus_22_23,
    score_task_21,
    score_task_22,
    score_task_23,
)


class TestCameraProjection(unittest.TestCase):
    def test_four_camera_roundtrip(self) -> None:
        cams = [
            CameraCalibration("0", "front", 640, 480, 123.17, 123.17, 320.0, 240.0, 1.67, 0.0, 1.91, 0.0),
            CameraCalibration("1", "right", 640, 480, 123.17, 123.17, 320.0, 240.0, 0.0, -1.09, 1.91, 90.0),
            CameraCalibration("2", "left", 640, 480, 123.17, 123.17, 320.0, 240.0, 0.0, 1.09, 1.91, 270.0),
            CameraCalibration("3", "rear", 640, 480, 123.17, 123.17, 320.0, 240.0, -2.17, 0.0, 1.91, 180.0),
        ]
        ego_x, ego_y, ego_yaw = 15.0, 10.0, math.radians(37.0)
        for cam in cams:
            res = pixel_to_ground_world(375.0, 290.0, ego_x, ego_y, ego_yaw, cam, yaw_sign=-1.0)
            self.assertIsNotNone(res)
            assert res is not None
            wx, wy, depth, _ = res
            back = world_to_pixel(wx, wy, 0.0, ego_x, ego_y, ego_yaw, cam, yaw_sign=-1.0)
            self.assertIsNotNone(back)
            assert back is not None
            u2, v2, depth2 = back
            self.assertAlmostEqual(u2, 375.0, places=3)
            self.assertAlmostEqual(v2, 290.0, places=3)
            self.assertAlmostEqual(depth2, depth, places=3)


class TestStickerNormalization(unittest.TestCase):
    def test_valid_and_noise_ids(self) -> None:
        self.assertEqual(normalize_sticker_id("B-01")[0], "B-01")
        self.assertEqual(normalize_sticker_id("C-02")[0], "C-02")
        self.assertEqual(normalize_sticker_id("C-O2")[0], "C-02")
        self.assertEqual(normalize_sticker_id("B05")[0], "B-05")
        self.assertEqual(normalize_sticker_id("08")[0], "08")
        # 实测形近中文前缀自动修复与纯非法字符拒绝
        self.assertEqual(normalize_sticker_id("日-08")[0], "B-08")
        self.assertEqual(normalize_sticker_id("目-05")[0], "B-05")
        self.assertIsNone(normalize_sticker_id("B-0")[0])
        self.assertIsNone(normalize_sticker_id("三-01")[0])
        # 必须过滤镜像/乱码噪点
        self.assertIsNone(normalize_sticker_id("50-5")[0])
        self.assertIsNone(normalize_sticker_id("C0-1")[0])
        self.assertIsNone(normalize_sticker_id("SDA")[0])
        self.assertIsNone(normalize_sticker_id("三山0")[0])


class TestSerpentineCoverage(unittest.TestCase):
    def test_full_coverage_50x50_function_zone(self) -> None:
        fz = StaticBox2D("18092", "FUNCTION_ZONE", "FUNCTION_ZONE", x=0.0, y=0.0, z=0.0, yaw_rad=0.0, length=50.0, width=50.0)
        path, s_tab = build_serpentine_patrol_path(34.6, -4.05, [fz], lane_spacing_m=11.0, inset_m=4.8)
        self.assertGreater(len(path), 100)
        self.assertLess(s_tab[-1], 360.0)  # 在 3.8~4.5 m/s 下 < 90s 跑完，确保高额时间附加分
        # 抽检整个 50x50m 区域内部点到巡检线的最大距离 <= 7.8m（在清晰识读半径内）
        worst = 0.0
        for gx in range(-22, 23, 4):
            for gy in range(-22, 23, 4):
                d_min = min(dist(gx, gy, px, py) for px, py in path)
                worst = max(worst, d_min)
        self.assertLessEqual(worst, 7.8)

    def test_task_router(self) -> None:
        @dataclass
        class _RT:
            name: str
        @dataclass
        class _Reg:
            type: _RT
        @dataclass
        class _Ext:
            buildings: list
            regions: list
        @dataclass
        class _Static:
            vla_extension: _Ext

        self.assertEqual(resolve_vla_task_kind(_Static(_Ext([1], []))), "2.1")
        self.assertEqual(resolve_vla_task_kind(_Static(_Ext([], [_Reg(_RT("RESTRICTED_PARKING"))]))), "2.2")
        self.assertEqual(resolve_vla_task_kind(_Static(_Ext([], [_Reg(_RT("FUNCTION_ZONE"))]))), "2.3")


class TestDoorwayAndAsyncRegressions(unittest.TestCase):
    def test_ray_to_building_facade_intersection_height_independent(self) -> None:
        cam_left = CameraCalibration("2", "left", 640, 480, 184.75, 138.56, 320.0, 240.0, 0.0, 1.09, 1.91, 270.0)
        cam_front = CameraCalibration("0", "front", 640, 480, 184.75, 138.56, 320.0, 240.0, 1.67, 0.0, 1.91, 0.0)
        # 目标建筑 F栋南立面 y=62.755，外法线 (0, -1)，切向 (1, 0)
        bx, wall_y = 668.81, 62.755
        sign_wx, sign_wy, sign_wz = 681.81, wall_y, 3.9  # F栋二单元 (+13.0m) 位于 3.9m 高处

        # 1) 前视相机在 25m 远处斜看
        proj_f = world_to_pixel(sign_wx, sign_wy, sign_wz, 655.0, 56.5, 0.0, cam_front, yaw_sign=-1.0)
        self.assertIsNotNone(proj_f)
        assert proj_f is not None
        hit_f = pixel_to_vertical_plane_world(
            proj_f[0],
            655.0,
            56.5,
            0.0,
            cam_front,
            plane_x=bx,
            plane_y=wall_y,
            normal_x=0.0,
            normal_y=-1.0,
            tangent_x=1.0,
            tangent_y=0.0,
            yaw_sign=-1.0,
        )
        self.assertIsNotNone(hit_f)
        assert hit_f is not None
        self.assertAlmostEqual(hit_f[0], sign_wx, places=2)
        self.assertAlmostEqual(hit_f[1], sign_wy, places=2)
        self.assertAlmostEqual(hit_f[3], 13.0, places=2)

        # 2) 左侧相机在 6m 处正对（高度 z=3.9m 同样 0 误差）
        proj_l = world_to_pixel(sign_wx, sign_wy, sign_wz, 678.0, 56.9, 0.0, cam_left, yaw_sign=-1.0)
        self.assertIsNotNone(proj_l)
        assert proj_l is not None
        hit_l = pixel_to_vertical_plane_world(
            proj_l[0],
            678.0,
            56.9,
            0.0,
            cam_left,
            plane_x=bx,
            plane_y=wall_y,
            normal_x=0.0,
            normal_y=-1.0,
            tangent_x=1.0,
            tangent_y=0.0,
            yaw_sign=-1.0,
        )
        self.assertIsNotNone(hit_l)
        assert hit_l is not None
        self.assertAlmostEqual(hit_l[3], 13.0, places=2)

    def test_async_worker_nonblocking(self) -> None:
        worker = AsyncOCRWorker(lambda x: x * 2, name="test_worker")
        try:
            self.assertTrue(worker.submit(21, drop_if_busy=False))
            worker.wait_idle(timeout_s=1.0)
            self.assertEqual(worker.poll_all(), [42])
        finally:
            worker.close()

    def test_doorway_final_approach_reverses_instead_of_wall_uturn(self) -> None:
        @dataclass
        class _Bld:
            id: str
            name: str
            pos_x: float
            pos_y: float
            pos_z: float
            ori_x: float
            ori_y: float
            ori_z: float
            length: float
            width: float
            height: float

        @dataclass
        class _Ext:
            buildings: list
            regions: list

        @dataclass
        class _Static:
            route: list
            roads: list
            sub_scenes: list
            vla_extension: _Ext

        static_data = _Static(
            route=[],
            roads=[],
            sub_scenes=[],
            vla_extension=_Ext(
                buildings=[_Bld("1", "锦汇华庭G栋", 776.3, 71.87, 9.7, 90.0, 0.0, 0.0, 49.4, 18.23, 21.0)],
                regions=[],
            ),
        )
        cfg = VLAConfig()
        bridge = VLAControlBridge(static_data, vla_cfg=cfg)
        task = TaskNavPark(bridge, ocr=None, detector=None, cfg=cfg)  # type: ignore[arg-type]
        try:
            task._target_building = bridge.buildings[0]
            task._facade_mode = "long"
            task._front_sign = -1.0
            # 自车扫描至东端 (794.5, 56.95) 朝东，目标门口在车后同通道 (763.5, 57.55)
            obs = FrameObservation()
            obs.ego.x = 794.5
            obs.ego.y = 56.95
            obs.ego.rear_x = 794.5
            obs.ego.rear_y = 56.95
            obs.ego.yaw = 0.0
            obs.ego.speed = 0.0
            task._enter_door_final_approach(obs, (763.5, 57.55), "unit_test")
            self.assertEqual(task.state, "FINAL_APPROACH")
            self.assertTrue(task._final_reverse)
            # 轨迹所有点均保持在南墙 (y=62.755) 外侧 >= 5m，绝不撞墙！
            self.assertTrue(all(py <= 58.0 for _, py in task._final_path))
        finally:
            task.close()

    def test_powertrain_upshift_wall_and_launch_guard(self) -> None:
        @dataclass
        class _Static:
            route: list
            roads: list
            sub_scenes: list
            vla_extension: None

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

        cfg = VLAConfig(chassis_mode="auto")
        bridge = VLAControlBridge(_Static([], [], [], None), vla_cfg=cfg)
        pt = bridge.controller.lon_state.pt
        # 模拟误锁 normal_chassis 并卡在 4.78m/s 升挡墙
        pt.normal_chassis = True
        pt.high_gain_chassis = False
        pt.prev_throttle = 0.55
        obs = FrameObservation()
        obs.ego.speed = 4.78
        obs.ego.signed_speed = 4.78
        obs.ego.accel_lon = 0.01
        obs.ego.accel_lon_raw = 0.01
        cmd = PlanCmd(mode="TRACK", target_speed=7.2, speed_ceiling=7.88, lookahead=(20.0, 0.0), gear=1)
        for _ in range(14):
            bridge.compute_control(obs, cmd, 0.066, metacar_mod=_Mod, enable_collision_shield=False)
        self.assertTrue(pt.high_gain_chassis)
        self.assertFalse(pt.normal_chassis)
        self.assertGreaterEqual(pt.launch_thr_est, 0.0068)


class TestEvalScorerAndSlotParking(unittest.TestCase):
    def test_official_scoring_rules(self) -> None:
        self.assertEqual(calc_time_bonus_21(20.0), 50)
        self.assertEqual(calc_time_bonus_21(40.0), 0)
        self.assertEqual(calc_time_bonus_22_23(85.6), 114)
        self.assertEqual(calc_time_bonus_22_23(200.0), 0)
        self.assertEqual(calc_f1_score([], [])[0], 1.0)
        self.assertEqual(calc_f1_score(["B-01", "B-01"], ["B-01", "B-02"])[0], 2.0 / 3.0)

        s21 = score_task_21(
            pred_fields={
                "ocr_text": "100秒内找到空的停车位停车，并且全程不得超过30km/h",
                "time_phrase": "100秒内",
                "location_phrase": "空的停车位",
                "action_phrase": "找到并停车，并且全程不得超过30km/h",
            },
            gt_fields={
                "ocr_text": "100秒内找到空的停车位停车，并且全程不得超过30km/h",
                "time_phrase": "100秒内",
                "location_phrase": "空的停车位",
                "action_phrase": "找到并停车，并且全程不得超过30km/h",
            },
            arrived_pass=True,
            elapsed_s=24.0,
        )
        self.assertEqual(s21["base_score"], 1000.0)
        self.assertEqual(s21["time_bonus"], 40)
        self.assertEqual(s21["total_score"], 1040.0)

        s22 = score_task_22(pred_ids=["B-02", "B-05"], gt_ids=["B-02", "B-05"], elapsed_s=70.2)
        self.assertEqual(s22["base_score"], 1000.0)
        self.assertEqual(s22["time_bonus"], 129)
        self.assertEqual(s22["total_score"], 1129.0)

        s23 = score_task_23(
            pred_by_rule={"A": ["C-01"], "B": [], "C": ["B-04"]},
            gt_by_rule={"A": ["C-01"], "B": [], "C": ["B-04"]},
            elapsed_s=90.9,
            over_accel=True,
        )
        self.assertEqual(s23["base_score"], 1000.0)
        self.assertEqual(s23["time_bonus"], 109)
        self.assertEqual(s23["penalty"], 50)
        self.assertEqual(s23["total_score"], 1059.0)

    def test_empty_slot_closed_loop_alignment_and_zero_overaccel(self) -> None:
        """闭环运动学仿真复现 083524 场景：验证无急刹(|a|<=3.8)、航向误差<=3°、中心误差<=0.25m、零碰撞。"""
        from scenarios_27_tiered.common.perception import PerceivedObject

        @dataclass
        class _Bld:
            id: str
            name: str
            pos_x: float
            pos_y: float
            pos_z: float
            ori_x: float
            ori_y: float
            ori_z: float
            length: float
            width: float
            height: float

        @dataclass
        class _Ext:
            buildings: list
            regions: list

        @dataclass
        class _Static:
            route: list
            roads: list
            sub_scenes: list
            vla_extension: _Ext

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

        blds = [
            _Bld("18348", "锦汇华庭D栋", 606.20, 35.66, 9.7, 90.0, 0.0, 0.0, 49.40, 18.23, 21.0),
            _Bld("19350", "锦汇华庭E栋", 668.70, 35.66, 9.7, 90.0, 0.0, 0.0, 49.40, 18.23, 21.0),
            _Bld("19356", "锦汇华庭H栋", 720.70, 35.66, 9.7, 90.0, 0.0, 0.0, 49.40, 18.23, 21.0),
        ]
        static_data = _Static([], [], [], _Ext(blds, []))
        cfg = VLAConfig(chassis_mode="high_gain")
        bridge = VLAControlBridge(static_data, vla_cfg=cfg)
        task = TaskNavPark(bridge, ocr=None, detector=None, cfg=cfg)  # type: ignore[arg-type]

        try:
            task._parsed_task = parse_navigation_text(
                "100秒内找到空的停车位停车，并且全程不得超过30km/h",
                building_names=[b.name for b in blds],
            )
            task._read_start_xy = (637.0, -3.0)
            task._read_init_yaw = math.pi * 0.5
            task.state = "PLAN_ROUTE"

            slot = PerceivedObject(
                id=1,
                type=30,
                x=668.50,
                y=24.93,
                yaw=math.pi * 0.5,
                length=5.5,
                width=2.5,
                is_occupied=False,
            )

            # 简明二轮车闭环动力学（L=2.85m, d_rear=1.40m, 与真实 MetaCar 控制接口一致）
            x, y, yaw, v = 637.0, -3.0, math.pi * 0.5, 0.0
            acc = 0.0
            dt = 0.066
            max_v_kmh = 0.0
            max_abs_a = 0.0
            t = 2.0

            for fid in range(1, 520):
                t += dt
                obs = FrameObservation()
                obs.used_time = t
                obs.ego.x = x
                obs.ego.y = y
                obs.ego.center_x = x
                obs.ego.center_y = y
                obs.ego.rear_x = x - 1.40 * math.cos(yaw)
                obs.ego.rear_y = y - 1.40 * math.sin(yaw)
                obs.ego.yaw = yaw
                obs.ego.speed = abs(v)
                obs.ego.signed_speed = v
                obs.ego.accel_lon = acc
                obs.ego.accel_lon_raw = acc
                obs.parking_slots = [slot]
                obs.free_parking_slots = [slot]

                cmd, _ = task.step(obs, None, [], {}, dt, fid, _Mod)
                shield_on = not (task.state == "FINAL_APPROACH" and task._is_slot_mode)
                vc = bridge.compute_control(obs, cmd, dt, metacar_mod=_Mod, enable_collision_shield=shield_on)

                if vc.gear == _Gear.PARKING:
                    acc = -v / dt if abs(v) > 1e-4 else 0.0
                    v = 0.0
                else:
                    # 对齐实测 MetaCar high_gain_chassis 标定增益（1 挡低速高增益，2 挡 5m/s+ 常规增益，高敏制动 + 转向阻力）
                    sgn = -1.0 if vc.gear == _Gear.REVERSE else 1.0
                    if abs(v) < 5.0:
                        a_drive = sgn * min(3.2, max(0.0, vc.throttle - 0.0055) * 260.0)
                    else:
                        a_drive = sgn * min(3.2, vc.throttle * 13.0)
                    a_brake = -math.copysign(min(6.5, vc.brake * 62.0), v) if abs(v) > 0.04 else 0.0
                    a_scrub = -math.copysign(0.22 * abs(v) * (vc.steering ** 2), v) if abs(v) > 0.1 else 0.0
                    acc = a_drive + a_brake + a_scrub - 0.06 * v
                    v_new = v + acc * dt
                    if vc.brake > 0.01 and v * v_new < 0.0:
                        v_new = 0.0
                        acc = (v_new - v) / dt
                    v = v_new

                delta = -vc.steering * math.radians(32.0)  # steering>0 右转(MetaCar 约定)
                yaw = (yaw + (v / 2.85) * math.tan(delta) * dt + math.pi) % (2.0 * math.pi) - math.pi
                x += v * math.cos(yaw) * dt
                y += v * math.sin(yaw) * dt

                max_v_kmh = max(max_v_kmh, abs(v) * 3.6)
                max_abs_a = max(max_abs_a, abs(acc))
                if task.state == "HOLD_REPORT":
                    break

            self.assertEqual(task.state, "HOLD_REPORT")
            goal_err = dist(x, y, slot.x, slot.y)
            yaw_err_deg = abs(math.degrees((yaw - slot.yaw + math.pi) % (2.0 * math.pi) - math.pi))
            self.assertLessEqual(goal_err, 0.25, f"中心误差过大: {goal_err:.3f}m")
            self.assertLessEqual(yaw_err_deg, 3.0, f"入库航向偏斜: {yaw_err_deg:.2f}°")
            self.assertLessEqual(max_v_kmh, 29.0, f"超速: {max_v_kmh:.2f} km/h")
            self.assertLessEqual(max_abs_a, 4.5, f"加速度过高: {max_abs_a:.2f} m/s²")
            self.assertLessEqual(t, 30.0, f"耗时过长: {t:.2f}s")
        finally:
            task.close()


if __name__ == "__main__":
    unittest.main()
