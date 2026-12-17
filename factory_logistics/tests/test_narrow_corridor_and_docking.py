"""2.50 m 卡车过 3.17 m 单窄口、3.33 m 东西错位双窄口对线穿门与自适应泊位顺向/倒库切换测试。"""

from __future__ import annotations

import math
import unittest

from factory_logistics.config import LogisticsConfig, VehicleProfile
from factory_logistics.control.vehicle_controller import SingleVehicleController
from factory_logistics.perception.geometry import (
    compute_vehicle_reference_points,
    cumulative_arc_lengths,
    obb_corners,
    obb_overlap,
    point_to_polyline_dist,
    resample_polyline,
    wrap_pi,
)
from factory_logistics.perception.world_state import BerthTarget, EgoKinematicState, TrackedObstacle
from factory_logistics.planning.berth_docking import AdaptiveBerthDocker
from factory_logistics.planning.narrow_corridor import NarrowCorridorPlanner
from factory_logistics.planning.road_graph import GraphLaneNode, RoleIsolatedRoadGraph
from factory_logistics.protocol.models import NormalizedPose, NormalizedStaticData
from factory_logistics.scheduler.task_scheduler import VehicleDirective


class TestNarrowCorridorAndDocking(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = LogisticsConfig()
        self.truck_prof = VehicleProfile(
            vehicle_id="Truck_1",
            role="truck",
            length=6.80,
            width=2.50,
            wheelbase=4.20,
            max_speed_mps=12.5,
            max_steer_rad=0.58,
        )

    def test_2p5m_truck_threads_3p17m_extreme_narrow_gate_zero_collision_zero_line_press(self) -> None:
        """卡车宽 2.50 m 通过净宽 3.17 m 偏置窄口（单侧余量仅 0.335 m）：验证闭环零碰撞、零压黄实线。"""
        base_pts = resample_polyline([(0.0, 0.0), (65.0, 0.0)], step=0.55)
        base_s = cumulative_arc_lengths(base_pts)
        # 车道总宽 4.60m (y in [-2.30, +2.30])；左侧放置占道障碍使上界压至 y = +0.87 -> 可用区间 [-2.30, +0.87]，净宽恰为 3.17 m！
        left_border = [(0.0, 2.30), (65.0, 2.30)]
        right_border = [(0.0, -2.30), (65.0, -2.30)]
        lane_node = GraphLaneNode(
            lane_id="L_narrow",
            road_id="R_narrow",
            width=4.60,
            centerline=base_pts,
            s_table=base_s,
            length_m=base_s[-1],
            start_yaw=0.0,
            end_yaw=0.0,
            left_line_type=1,   # 黄实线
            right_line_type=2,  # 边线
            left_border=left_border,
            right_border=right_border,
        )
        gate_obs = TrackedObstacle(
            object_id="ob_h0_gate",
            category="barrier",
            x=32.0,
            y=1.585,     # 下边缘 = 1.585 - 0.715 = +0.87 -> 净宽 0.87 - (-2.30) = 3.17 m，中心应在 -0.715 m
            yaw=0.0,
            length=2.40,
            width=1.43,
            vx=0.0,
            vy=0.0,
            speed_mps=0.0,
            is_static=True,
            is_closure_fence=False,
            is_closure_anchor=False,
            last_seen_s=0.0,
        )

        planner = NarrowCorridorPlanner(self.cfg)
        ctrl = SingleVehicleController(self.truck_prof, self.cfg)
        empty_graph = RoleIsolatedRoadGraph(NormalizedStaticData(), self.cfg)
        gate_poly = gate_obs.corners()

        pose = NormalizedPose(x=2.0, y=0.0, yaw=0.0)
        speed = 3.2
        dt = 0.05
        for _ in range(420):
            if pose.x >= 52.0:
                break
            c_plan = planner.refine_corridor(base_pts, base_s, pose, self.truck_prof, [gate_obs], [lane_node])
            rear_xy, center_xy, front_xy = compute_vehicle_reference_points(pose, self.truck_prof)
            ego = EgoKinematicState(
                vehicle_id="Truck_1",
                role="truck",
                profile=self.truck_prof,
                pose=pose,
                rear_xy=rear_xy,
                center_xy=center_xy,
                front_xy=front_xy,
                speed_mps=speed,
                corners=obb_corners(pose.x, pose.y, pose.yaw, self.truck_prof.length, self.truck_prof.width),
            )
            directive = VehicleDirective(
                vehicle_id="Truck_1",
                task_kind="BERTH_DELIVER",
                target_object_id="Berth_D",
                mode="TRACK",
                path=c_plan.points,
                s_table=c_plan.s_table,
                target_speed_mps=c_plan.recommended_speed_mps,
                speed_ceiling_mps=12.0,
                in_narrow_corridor=c_plan.in_narrow_zone or c_plan.approaching_narrow_zone,
            )
            cmd = ctrl.compute_control(ego, directive, empty_graph, dt)
            acc = cmd.throttle * 3.6 - cmd.brake * 5.0 - 0.1 * speed
            speed = max(0.0, speed + acc * dt)
            delta = cmd.steering * self.truck_prof.max_steer_rad
            pose = NormalizedPose(
                x=pose.x + speed * math.cos(pose.yaw) * dt,
                y=pose.y + speed * math.sin(pose.yaw) * dt,
                yaw=wrap_pi(pose.yaw + (speed / self.truck_prof.wheelbase) * math.tan(delta) * dt),
            )
            box = obb_corners(pose.x, pose.y, pose.yaw, self.truck_prof.length, self.truck_prof.width)
            self.assertFalse(obb_overlap(box, gate_poly), f"卡车在 x={pose.x:.2f} 擦碰 3.17m 窄口障碍！")
            for cx, cy in box:
                self.assertGreater(point_to_polyline_dist(cx, cy, left_border), 0.04, "压左侧黄实线！")
                self.assertGreater(point_to_polyline_dist(cx, cy, right_border), 0.04, "压右侧道路边线！")

        self.assertGreaterEqual(pose.x, 52.0, "卡车未能顺利穿出 3.17m 极限窄口")

    def test_dynamic_obstacle_timing_window_holds_before_narrow_gate(self) -> None:
        base_pts = resample_polyline([(0.0, 0.0), (45.0, 0.0)], step=0.55)
        base_s = cumulative_arc_lengths(base_pts)
        lane_node = GraphLaneNode(
            lane_id="L0",
            road_id="R0",
            width=4.6,
            centerline=base_pts,
            s_table=base_s,
            length_m=base_s[-1],
            start_yaw=0.0,
            end_yaw=0.0,
            left_border=[(0.0, 2.3), (45.0, 2.3)],
            right_border=[(0.0, -2.3), (45.0, -2.3)],
        )
        static_gate = TrackedObstacle(
            object_id="ob_rb_out",
            category="barrier",
            x=16.0,
            y=1.60,
            yaw=0.0,
            length=2.0,
            width=1.4,
            vx=0.0,
            vy=0.0,
            speed_mps=0.0,
            is_static=True,
            is_closure_fence=False,
            is_closure_anchor=False,
            last_seen_s=0.0,
        )
        # 对向动态非机动车即将穿入该窄口
        oncoming_bike = TrackedObstacle(
            object_id="dyn_rb_bike",
            category="bike",
            x=21.5,
            y=-0.6,
            yaw=math.pi,
            length=1.8,
            width=0.8,
            vx=-2.2,
            vy=0.0,
            speed_mps=2.2,
            is_static=False,
            is_closure_fence=False,
            is_closure_anchor=False,
            last_seen_s=0.0,
        )
        planner = NarrowCorridorPlanner(self.cfg)
        plan = planner.refine_corridor(
            base_pts,
            base_s,
            NormalizedPose(x=5.0, y=0.0, yaw=0.0),
            self.truck_prof,
            [static_gate, oncoming_bike],
            [lane_node],
        )
        self.assertTrue(plan.requires_hold)
        self.assertEqual(plan.recommended_speed_mps, 0.0)

    def test_adaptive_berth_docker_forward_first_and_reverse_fallback(self) -> None:
        docker = AdaptiveBerthDocker(self.cfg)
        berth = BerthTarget(
            object_id="Berth_D",
            information_level="exact",
            information_level_index=2,
            valid_observations=2,
            required_observations=2,
            position=(20.0, 0.0),
            yaw=0.0,
        )
        pose_far = NormalizedPose(x=8.0, y=-0.4, yaw=0.02)
        r_xy, c_xy, f_xy = compute_vehicle_reference_points(pose_far, self.truck_prof)
        ego_far = EgoKinematicState("Truck_1", "truck", self.truck_prof, pose_far, r_xy, c_xy, f_xy, speed_mps=1.5)
        cmd1 = docker.plan_docking(ego_far, berth, [])
        self.assertIsNotNone(cmd1)
        assert cmd1 is not None
        self.assertEqual(cmd1.gear, 1)
        self.assertGreater(cmd1.target_speed_mps, 0.2)

        # 抵达中心 <= 0.72m 且停稳后应切换 HOLD_DELIVER 并置 ready_for_deliver=True
        pose_in = NormalizedPose(x=19.55, y=0.0, yaw=0.01)
        r2, c2, f2 = compute_vehicle_reference_points(pose_in, self.truck_prof)
        ego_in = EgoKinematicState("Truck_1", "truck", self.truck_prof, pose_in, r2, c2, f2, speed_mps=0.01)
        cmd2 = docker.plan_docking(ego_in, berth, [])
        assert cmd2 is not None
        self.assertEqual(cmd2.mode, "HOLD_DELIVER")
        self.assertTrue(cmd2.ready_for_deliver)

        # 若平台拒绝 deliver 要求调整姿态，自动进入单次倒车修姿模式 (gear == 2)
        docker.notify_deliver_rejected("Truck_1", "Berth_D", "heading_misaligned")
        cmd3 = docker.plan_docking(ego_in, berth, [])
        assert cmd3 is not None
        self.assertEqual(cmd3.mode, "REVERSE_PULLOUT")
        self.assertEqual(cmd3.gear, 2)


if __name__ == "__main__":
    unittest.main()
