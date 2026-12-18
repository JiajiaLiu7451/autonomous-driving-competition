"""协议层（主动 connect / 被动 listen）、字段归一化、六动作状态机与零信任归零防护盾单元测试。"""

from __future__ import annotations

import unittest

from factory_logistics.config import LogisticsConfig
from factory_logistics.control.safety_shield import ZeroTrustSafetyShield
from factory_logistics.perception.world_state import FleetWorldModel
from factory_logistics.planning.road_graph import RoleIsolatedRoadGraph
from factory_logistics.protocol.client import MultiAgentSession, ScenarioCommandError
from factory_logistics.protocol.models import NormalizedPose, NormalizedTaskState, VehicleControlCmd
from factory_logistics.sim.mock_server import JsonLineMockTCPServer, MockScenarioServer


class TestProtocolAndSafetyShield(unittest.TestCase):
    def test_tcp_active_connect_and_passive_listen_handshake(self) -> None:
        sim = MockScenarioServer(version="v1", seed=101, auto_step_on_control=False)
        tcp_srv = JsonLineMockTCPServer(sim)
        port = tcp_srv.start_server()
        try:
            with MultiAgentSession(host="127.0.0.1", port=port, prefer_builtin_json=True) as sess:
                task = sess.connect_or_listen()
                self.assertEqual(task.scenario_id, "factory_warehouse_v1")
                self.assertEqual(len(sess.get_vehicle_ids()), 2)
                static = sess.get_scene_static_data()
                self.assertGreaterEqual(len(static.roads), 10)
        finally:
            tcp_srv.stop()

        # 被动 listen=True 握手测试（模拟官方 Player 主动连接参赛程序并推送 announced_task）
        sim_listen = MockScenarioServer(version="v2", seed=202, auto_step_on_control=False)
        push_srv = JsonLineMockTCPServer(sim_listen)
        try:
            with MultiAgentSession(
                host="127.0.0.1",
                port=0,
                listen=True,
                listen_timeout=5.0,
                prefer_builtin_json=True,
            ) as listener:
                listener.raw_api.start_listening()
                bound_port = listener.raw_api.port
                push_srv.connect_to_listener("127.0.0.1", bound_port)
                ann = listener.raw_api.announced_task
                self.assertIsNotNone(ann)
                self.assertEqual(listener.get_task().scenario_id, "factory_warehouse_v2")
                self.assertEqual(len(listener.get_vehicle_ids()), 4)
        finally:
            push_srv.stop()

    def test_schema_alias_bidirectional_normalization(self) -> None:
        raw_short = {
            "phase": "signals",
            "verified": 2,
            "total_signal": 3,
            "unlocked": 1,
            "total_destination": 2,
            "intersection_owner": "Truck_1",
            "shared_task_objects": [
                {"id": "Berth_D", "type": "berth", "information_level": "exact", "required": 2, "valid_observation": 2, "position": [176.0, 10.0]},
            ],
        }
        ts = NormalizedTaskState.from_raw(raw_short)
        self.assertEqual(ts.verified_signal_count, 2)
        self.assertEqual(ts.total_signal_count, 3)
        self.assertEqual(ts.unlocked_destination_count, 1)
        self.assertEqual(ts.intersection_owner, "Truck_1")
        self.assertTrue(ts.shared_task_objects[0].is_exact)

        p_deg = NormalizedPose.from_raw({"pos_x": 10.0, "pos_y": -5.0, "ori_z": 90.0})
        self.assertAlmostEqual(p_deg.yaw, 1.5707963, places=4)

    def test_six_actions_preconditions_and_two_vehicle_convergence(self) -> None:
        sim = MockScenarioServer(version="v1", seed=42, auto_step_on_control=False)
        with self.assertRaises(ScenarioCommandError):
            sim.interact("Truck_1", "Signal_A", "invalid_action")

        # 顺序错误：尚未确认 A 时提交 B 必须被拒
        sim.vehicles["Signal_1"].x, sim.vehicles["Signal_1"].y = sim.signal_positions["Signal_B"]
        r_wrong = sim.interact("Signal_1", "Signal_B", "submit_key", {"key": sim.signal_keys["Signal_B"]})
        self.assertFalse(r_wrong["granted"])

        # 按 A -> B -> C 现场读取 hint 依次确认 (240 分)
        for sid in ("Signal_A", "Signal_B", "Signal_C"):
            sim.vehicles["Signal_1"].x, sim.vehicles["Signal_1"].y = sim.signal_positions[sid]
            obs = sim.get_observation("Signal_1")
            vis = next(o for o in obs["visible_objects"] if o["object_id"] == sid)
            self.assertEqual(vis["state"], "key_visible")
            res = sim.interact("Signal_1", sid, "submit_key", {"key": vis["hint"]})
            self.assertTrue(res["granted"])
        self.assertEqual(sim.score.task_score, 240)

        # 信号车严禁申请中央路口通行权
        r_sig_junc = sim.interact("Signal_1", "Intersection_Center", "request_entry")
        self.assertFalse(r_sig_junc["granted"])

        # 双车协同观测使 Berth_D 从粗定位升级为精确等级
        bx, by, _ = sim.berth_true_poses["Berth_D"]
        sim.vehicles["Signal_1"].x, sim.vehicles["Signal_1"].y = (bx - 24.0, by)
        sim.vehicles["Truck_1"].x, sim.vehicles["Truck_1"].y = (bx - 18.0, by)
        tok1 = next(o["observation_token"] for o in sim.get_observation("Signal_1")["visible_objects"] if o["object_id"] == "Berth_D")
        tok2 = next(o["observation_token"] for o in sim.get_observation("Truck_1")["visible_objects"] if o["object_id"] == "Berth_D")
        self.assertTrue(sim.interact("Signal_1", "Berth_D", "report_observation", {"observation_token": tok1})["granted"])
        self.assertFalse(sim.berth_exact["Berth_D"])
        self.assertTrue(sim.interact("Truck_1", "Berth_D", "report_observation", {"observation_token": tok2})["granted"])
        self.assertTrue(sim.berth_exact["Berth_D"])

    def test_zero_trust_safety_shield_blocks_all_zeroing_hazards(self) -> None:
        cfg = LogisticsConfig()
        sim = MockScenarioServer(version="v1", seed=7, auto_step_on_control=False)
        with MultiAgentSession(backend_api=sim) as sess:
            tdef = sess.connect_or_listen()
            static = sess.get_scene_static_data()
            world = FleetWorldModel(tdef, static, cfg)
            graph = RoleIsolatedRoadGraph(static, cfg)
            shield = ZeroTrustSafetyShield(cfg, graph)

            # 1) 信号车企图冲向中央 (0, 0) 互斥区 -> 必须强制刹停且信号车路由永远不可穿过互斥区
            route_sig = graph.plan_route("signal", (-40.0, 0.0), 0.0, (30.0, 0.0))
            self.assertFalse(route_sig.passes_central_mutex)

            sim.vehicles["Signal_1"].x, sim.vehicles["Signal_1"].y, sim.vehicles["Signal_1"].yaw = (-11.0, 0.0, 0.0)
            sim.vehicles["Signal_1"].speed_mps = 4.0
            # 2) 未授权运输车冲向停止线 x = -7.0 -> 必须强制刹停
            sim.vehicles["Truck_1"].x, sim.vehicles["Truck_1"].y, sim.vehicles["Truck_1"].yaw = (-12.0, 0.0, 0.0)
            sim.vehicles["Truck_1"].speed_mps = 4.5

            v_states = sess.get_vehicle_states()
            ts = sess.get_task_state()
            obs = {v.vehicle_id: sess.get_observation(v.vehicle_id) for v in v_states}
            world.update(1.0, 0.05, v_states, ts, obs)

            raw_cmds = {
                "Signal_1": VehicleControlCmd(throttle=0.7, brake=0.0, steering=0.0, gear=1),
                "Truck_1": VehicleControlCmd(throttle=0.7, brake=0.0, steering=0.0, gear=1),
            }
            filtered = shield.filter_controls(world, raw_cmds, {}, {"road_east_closed"}, {"road_east_closed_L0"})
            self.assertEqual(filtered["Signal_1"].throttle, 0.0)
            self.assertGreaterEqual(filtered["Signal_1"].brake, 0.60)
            self.assertEqual(filtered["Truck_1"].throttle, 0.0)
            self.assertGreaterEqual(filtered["Truck_1"].brake, 0.60)

            # 3) 试图冲进东段封闭路 -> 必须强制刹停拦截
            sim.vehicles["Truck_1"].x, sim.vehicles["Truck_1"].y, sim.vehicles["Truck_1"].yaw = (54.5, 0.0, 0.0)
            sim.vehicles["Truck_1"].speed_mps = 3.0
            world.update(1.1, 0.05, sess.get_vehicle_states(), sess.get_task_state(), obs)
            filtered2 = shield.filter_controls(
                world,
                {"Truck_1": VehicleControlCmd(throttle=0.6, brake=0.0, steering=0.0, gear=1)},
                {},
                {"road_east_closed"},
                {"road_east_closed_L0"},
            )
            self.assertEqual(filtered2["Truck_1"].throttle, 0.0)
            self.assertGreaterEqual(filtered2["Truck_1"].brake, 0.60)

    def test_official_metacar_multiagent_014_model_and_roundabout_mutex_compat(self) -> None:
        """验证真实 metacar_multiagent 0.1.4 的 ScenarioUncertaintyRegion、length_m/maximum_speed_mps、ObstacleType(26/30) 与中央三车道环岛互斥半径推导。"""
        from types import SimpleNamespace
        from factory_logistics.protocol.models import NormalizedObservation, NormalizedStaticData, NormalizedTaskDefinition

        raw_tdef = SimpleNamespace(
            scenario_id="port_warehouse_v2",
            scenario_name="厂仓物流协同运输",
            api_version="0.1.4",
            coordinate_system="left_handed_unity",
            control_mode="vehicle_control",
            instance_seed=42,
            allowed_actions=["submit_key", "report_observation", "scan", "request_entry", "release", "deliver"],
            vehicles=[
                SimpleNamespace(vehicle_id="truck_1", display_name="运输车1", role="truck", length_m=6.8, width_m=2.5, height_m=2.9, maximum_speed_mps=13.5),
                SimpleNamespace(vehicle_id="sig_1", display_name="信号车1", role="signal", length_m=4.6, width_m=1.92, height_m=1.55, maximum_speed_mps=15.0),
            ],
            objectives=[],
            shared_task_objects=[
                SimpleNamespace(
                    object_id="A",
                    object_type="destination",
                    parking_area_id="area_east",
                    slot_number=1,
                    display_name="泊位A",
                    state="locating",
                    information_level="lv0",
                    information_level_index=0,
                    valid_observation_count=0,
                    required_observation_count=2,
                    position=None,
                    orientation=None,
                    orientation_unit="degrees",
                    uncertainty_region=SimpleNamespace(
                        shape="box",
                        minimum=SimpleNamespace(x=150.0, y=5.0, z=0.0),
                        maximum=SimpleNamespace(x=170.0, y=15.0, z=0.0),
                        center=None,
                        radius_m=0.0,
                        diameter_m=0.0,
                    ),
                    road_ids=[],
                    lane_ids=[],
                )
            ],
        )
        raw_static = SimpleNamespace(
            coordinate_system="left_handed_unity",
            roads=[
                SimpleNamespace(
                    id="r_in_w",
                    driving_type=1,
                    successor_ids=["r_rb_ring"],
                    stop_line=[SimpleNamespace(x=-24.0, y=-2.0), SimpleNamespace(x=-24.0, y=2.0)],
                    lanes=[SimpleNamespace(id="r_in_w_L0", width=4.0, path_points=[SimpleNamespace(x=-60.0, y=0.0), SimpleNamespace(x=-24.0, y=0.0)])],
                ),
                SimpleNamespace(
                    id="r_rb_ring",
                    driving_type=1,
                    successor_ids=["r_out_e"],
                    stop_line=[],
                    lanes=[SimpleNamespace(id="r_rb_ring_L0", width=4.0, path_points=[SimpleNamespace(x=-20.0, y=-6.0), SimpleNamespace(x=0.0, y=-16.0), SimpleNamespace(x=20.0, y=-6.0)])],
                ),
                SimpleNamespace(
                    id="r_out_e",
                    driving_type=1,
                    successor_ids=[],
                    stop_line=[],
                    lanes=[SimpleNamespace(id="r_out_e_L0", width=4.0, path_points=[SimpleNamespace(x=24.0, y=0.0), SimpleNamespace(x=60.0, y=0.0)])],
                ),
                SimpleNamespace(
                    id="r_sidewalk",
                    driving_type=3,  # PEDESTRIAN_ALLOWED -> 应被过滤
                    successor_ids=[],
                    stop_line=[],
                    lanes=[SimpleNamespace(id="r_sidewalk_L0", width=2.0, path_points=[SimpleNamespace(x=0.0, y=30.0), SimpleNamespace(x=20.0, y=30.0)])],
                ),
            ],
            vehicles=raw_tdef.vehicles,
            static_objects=[],
            junction_arms=[
                SimpleNamespace(
                    arm="W",
                    inbound_road_id="r_in_w",
                    inbound_lane_id="r_in_w_L0",
                    stop_line=(SimpleNamespace(x=-24.0, y=-2.0, z=0.0), SimpleNamespace(x=-24.0, y=2.0, z=0.0)),
                    opposite_arm="E",
                    exit_road_id="r_out_e",
                    exit_lane_id="r_out_e_L0",
                ),
                SimpleNamespace(
                    arm="E",
                    inbound_road_id="r_out_e",
                    inbound_lane_id="r_out_e_L0",
                    stop_line=(SimpleNamespace(x=24.0, y=-2.0, z=0.0), SimpleNamespace(x=24.0, y=2.0, z=0.0)),
                    opposite_arm="W",
                    exit_road_id="r_in_w",
                    exit_lane_id="r_in_w_L0",
                ),
            ],
            traffic_signal_approaches=[],
        )

        tdef = NormalizedTaskDefinition.from_raw(raw_tdef)
        sdata = NormalizedStaticData.from_raw(raw_static)
        cfg = LogisticsConfig()
        world = FleetWorldModel(tdef, sdata, cfg)
        graph = RoleIsolatedRoadGraph(sdata, cfg)

        # 1) 人行道被过滤，泊位 "A" 不与信号 A 混淆且粗定位锚点 (160, 10) 正常解析
        self.assertNotIn("r_sidewalk_L0", graph.lanes)
        self.assertIn("A", world.berths)
        self.assertEqual(world.berths["A"].anchor, (160.0, 10.0))
        self.assertEqual(world.effective_yaw_sign, -1.0)

        # 2) 中央大环岛互斥半径由四入口停止线自动推导出 ~23m，内部环线对信号车物理隔离，且卡车走环岛环线不横穿中央花坛
        self.assertAlmostEqual(graph.mutex_radius_m, 23.0, delta=0.5)
        self.assertTrue(graph.lanes["r_rb_ring_L0"].touches_central_mutex)
        truck_route = graph.plan_route("truck", (-50.0, 0.0), 0.0, (50.0, 0.0), forbid_central_mutex=False)
        self.assertTrue(truck_route.ok)
        self.assertIn("r_rb_ring_L0", truck_route.lane_ids)

        # 3) ObstacleType=26 (SpeedLimit|15) 自动注册动态限速区且不误作实体障碍；ObstacleType=30 (车位线) 与任务点 numeric_id 被过滤
        raw_obs = NormalizedObservation.from_raw(
            SimpleNamespace(
                vehicle_id="sig_1",
                role="signal",
                position=SimpleNamespace(x=10.0, y=40.0, z=0.0),
                visible_objects=[
                    SimpleNamespace(object_id="A", object_type="destination", numeric_id=777, position=SimpleNamespace(x=160.0, y=10.0, z=0.0), observation_token="tok1"),
                ],
                obstacles=[
                    SimpleNamespace(id=777, type=7, pos_x=160.0, pos_y=10.0, ori_z=0.0, vel_x=0.0, vel_y=0.0, length=3.0, width=2.5, extra_info=""),
                    SimpleNamespace(id=888, type=26, pos_x=20.0, pos_y=40.0, ori_z=0.0, vel_x=0.0, vel_y=0.0, length=0.5, width=0.5, extra_info="SpeedLimit|15"),
                    SimpleNamespace(id=999, type=30, pos_x=160.0, pos_y=10.0, ori_z=0.0, vel_x=0.0, vel_y=0.0, length=7.0, width=3.0, extra_info=""),
                ],
                traffic_signals=[],
                shared_task_objects=[],
            )
        )
        world.update(0.5, 0.05, [], world.task_state, {"sig_1": raw_obs})
        self.assertNotIn("777", world.obstacles)
        self.assertNotIn("888", world.obstacles)
        self.assertNotIn("999", world.obstacles)
        self.assertEqual(len(world.dynamic_speed_zones), 1)

    def test_live_metacar_v1_role_cone_redlight_and_stopline_regressions(self) -> None:
        """精确复现并验证实测 MetaCar v1 暴露的五大问题：角色识别、双车道锥桶虚线绕行、跨路段红绿灯前瞻、平行路缘与有限停止线。"""
        import math
        from types import SimpleNamespace
        from factory_logistics.perception.geometry import dist
        from factory_logistics.protocol.models import (
            NormalizedObservation,
            NormalizedStaticData,
            NormalizedTaskDefinition,
            NormalizedTaskState,
            NormalizedVehicleState,
        )
        from factory_logistics.scheduler.task_scheduler import TaskScheduler

        # 1) 复现真实 el_* 哈希 ID + 非标准 role='observer' / 空 role 下的“1卡+1轿”精确识别
        raw_vehs = [
            SimpleNamespace(
                vehicle_id="el_mwriwq1kmzbh7",
                display_name="运输车1",
                role="heavy_agent",
                length_m=6.8,
                width_m=2.5,
                height_m=2.9,
                maximum_speed_mps=12.5,
            ),
            SimpleNamespace(
                vehicle_id="el_mwrixnrn1acyo",
                display_name="信号车2",
                role="observer",
                length_m=4.6,
                width_m=1.92,
                height_m=1.55,
                maximum_speed_mps=15.0,
            ),
        ]
        # 即使盲评隐去中文 display_name，仅凭车身物理尺寸也必须准确区分 truck vs signal
        from factory_logistics.config import VehicleProfile

        anon_sig = VehicleProfile.from_static_vehicle(
            {"vehicle_id": "el_anon_2", "display_name": "", "role": "agent", "length_m": 4.55, "width_m": 1.90}
        )
        self.assertEqual(anon_sig.role, "signal")

        # 构造双车道南向道路 (x=-11.75 左道带两个施工锥桶，x=-15.25 右道畅通且 leftLane/rightLane 留空测试几何自动发现)
        # 以及第二段带红灯停止线的短进口道 (y=75 -> 62)，测试跨路段前瞻刹停
        raw_tdef = SimpleNamespace(
            scenario_id="live_repro_v1",
            scenario_name="厂仓物流协同运输",
            api_version="0.1.4",
            coordinate_system="left_handed_unity",
            control_mode="vehicle_control",
            instance_seed=0,
            allowed_actions=["submit_key", "report_observation", "scan", "request_entry", "release", "deliver"],
            vehicles=raw_vehs,
            objectives=[
                SimpleNamespace(objective_id="obj_sig", objective_type="signal_key"),
                SimpleNamespace(objective_id="obj_scan", objective_type="roadblock_scan"),
                SimpleNamespace(objective_id="obj_dest", objective_type="destination"),
            ],
            shared_task_objects=[
                SimpleNamespace(
                    object_id="Signal_A",
                    object_type="signal",
                    position=SimpleNamespace(x=-85.0, y=50.0, z=0.0),
                    uncertainty_region=None,
                    road_ids=[],
                    lane_ids=[],
                ),
            ],
        )
        raw_static = SimpleNamespace(
            coordinate_system="left_handed_unity",
            roads=[
                # 运输车双车道南向主干道 (y=100 -> 20)
                SimpleNamespace(
                    id="r_south_main",
                    driving_type=1,
                    successor_ids=["r_south_sig"],
                    stop_line=[],
                    lanes=[
                        SimpleNamespace(
                            id="r_south_L",
                            width=3.5,
                            left_lane_id="",
                            right_lane_id="",
                            left_border=SimpleNamespace(type=1, path_points=[]),   # 黄实线
                            right_border=SimpleNamespace(type=6, path_points=[]),  # 白虚线
                            path_points=[SimpleNamespace(x=-11.75, y=100.0), SimpleNamespace(x=-11.75, y=20.0)],
                        ),
                        SimpleNamespace(
                            id="r_south_R",
                            width=3.5,
                            left_lane_id="",
                            right_lane_id="",
                            left_border=SimpleNamespace(type=6, path_points=[]),   # 白虚线
                            right_border=SimpleNamespace(type=2, path_points=[]),  # 边线
                            path_points=[SimpleNamespace(x=-15.25, y=100.0), SimpleNamespace(x=-15.25, y=20.0)],
                        ),
                    ],
                ),
                # 下游红灯进口道 (y=20 -> 5)
                SimpleNamespace(
                    id="r_south_sig",
                    driving_type=1,
                    successor_ids=["r_rb_in"],
                    stop_line=[SimpleNamespace(x=-17.0, y=6.0), SimpleNamespace(x=-10.0, y=6.0)],
                    lanes=[
                        SimpleNamespace(
                            id="r_south_sig_L",
                            width=3.5,
                            path_points=[SimpleNamespace(x=-11.75, y=20.0), SimpleNamespace(x=-11.75, y=5.0)],
                        ),
                        SimpleNamespace(
                            id="r_south_sig_R",
                            width=3.5,
                            path_points=[SimpleNamespace(x=-15.25, y=20.0), SimpleNamespace(x=-15.25, y=5.0)],
                        ),
                    ],
                ),
                # 环岛北入口与出口
                SimpleNamespace(
                    id="r_rb_in",
                    driving_type=1,
                    successor_ids=["r_rb_out"],
                    stop_line=[SimpleNamespace(x=-17.0, y=-10.0), SimpleNamespace(x=-10.0, y=-10.0)],
                    lanes=[
                        SimpleNamespace(
                            id="r_rb_in_R",
                            width=3.5,
                            path_points=[SimpleNamespace(x=-15.25, y=5.0), SimpleNamespace(x=-15.25, y=-10.0)],
                        ),
                    ],
                ),
                SimpleNamespace(
                    id="r_rb_out",
                    driving_type=1,
                    successor_ids=[],
                    stop_line=[],
                    lanes=[
                        SimpleNamespace(
                            id="r_rb_out_R",
                            width=3.5,
                            path_points=[SimpleNamespace(x=-15.25, y=-40.0), SimpleNamespace(x=-15.25, y=-80.0)],
                        ),
                    ],
                ),
                # 信号车西侧道路：分段1 (y=100 -> 86) -> 分段2 灯控短路段 (y=86 -> 78) -> 分段3 (y=78 -> 45)
                SimpleNamespace(
                    id="r_west_1",
                    driving_type=1,
                    successor_ids=["r_west_2"],
                    stop_line=[],
                    lanes=[SimpleNamespace(id="r_west_1_L0", width=3.5, path_points=[SimpleNamespace(x=-85.0, y=100.0), SimpleNamespace(x=-85.0, y=86.0)])],
                ),
                SimpleNamespace(
                    id="r_west_2",
                    driving_type=1,
                    successor_ids=["r_west_3"],
                    stop_line=[SimpleNamespace(x=-86.8, y=78.5), SimpleNamespace(x=-83.2, y=78.5)],
                    lanes=[SimpleNamespace(id="r_west_2_L0", width=3.5, path_points=[SimpleNamespace(x=-85.0, y=86.0), SimpleNamespace(x=-85.0, y=78.0)])],
                ),
                SimpleNamespace(
                    id="r_west_3",
                    driving_type=1,
                    successor_ids=[],
                    stop_line=[],
                    lanes=[SimpleNamespace(id="r_west_3_L0", width=3.5, path_points=[SimpleNamespace(x=-85.0, y=78.0), SimpleNamespace(x=-85.0, y=45.0)])],
                ),
            ],
            vehicles=raw_vehs,
            static_objects=[
                # 左车道正中央摆放两个施工锥桶（复现截图1）
                SimpleNamespace(
                    id="el_cone_1",
                    category="cone",
                    display_name="锥桶1",
                    position=SimpleNamespace(x=-11.75, y=55.0, z=0.0),
                    orientation_degrees=SimpleNamespace(x=0.0, y=0.0, z=0.0),
                    length_m=0.8,
                    width_m=0.8,
                    height_m=0.9,
                ),
                SimpleNamespace(
                    id="el_cone_2",
                    category="cone",
                    display_name="锥桶2",
                    position=SimpleNamespace(x=-11.75, y=38.0, z=0.0),
                    orientation_degrees=SimpleNamespace(x=0.0, y=0.0, z=0.0),
                    length_m=0.8,
                    width_m=0.8,
                    height_m=0.9,
                ),
                # 紧贴车道外侧 0.08m 的平行路缘护栏，绝不可误触发 SHIELD_OBS 死锁！
                SimpleNamespace(
                    id="el_parallel_curb",
                    category="barrier",
                    display_name="路缘护栏",
                    position=SimpleNamespace(x=-10.32, y=85.0, z=0.0),
                    orientation_degrees=SimpleNamespace(x=0.0, y=0.0, z=90.0),
                    length_m=20.0,
                    width_m=0.20,
                    height_m=0.5,
                ),
            ],
            junction_arms=[
                SimpleNamespace(
                    arm="N",
                    inbound_road_id="r_rb_in",
                    inbound_lane_id="r_rb_in_R",
                    stop_line=(SimpleNamespace(x=-17.0, y=-10.0, z=0.0), SimpleNamespace(x=-10.0, y=-10.0, z=0.0)),
                    opposite_arm="S",
                    exit_road_id="r_rb_out",
                    exit_lane_id="r_rb_out_R",
                ),
            ],
            traffic_signal_approaches=[
                SimpleNamespace(approach_id="app_w2", road_id="r_west_2", signal_group="NS"),
            ],
        )

        cfg = LogisticsConfig()
        tdef = NormalizedTaskDefinition.from_raw(raw_tdef)
        sdata = NormalizedStaticData.from_raw(raw_static)
        world = FleetWorldModel(tdef, sdata, cfg)
        graph = RoleIsolatedRoadGraph(sdata, cfg)
        sched = TaskScheduler(world, graph, cfg)
        shield = ZeroTrustSafetyShield(cfg, graph)

        # 断言1：1卡+1轿准确分流，自动进入 safe_v1，且未生成伪泊位 ID
        self.assertEqual(world.truck_ids, ["el_mwriwq1kmzbh7"])
        self.assertEqual(world.signal_car_ids, ["el_mwrixnrn1acyo"])
        self.assertEqual(sched.active_strategy, "safe_v1")
        self.assertEqual(len(world.berths), 0)
        self.assertEqual(world.expected_berth_count, 1)

        # 断言2：自动几何发现平行右虚线车道 r_south_R
        self.assertEqual(graph.lanes["r_south_L"].right_lane_id, "r_south_R")

        v_states = [
            NormalizedVehicleState.from_raw(
                {"vehicle_id": "el_mwriwq1kmzbh7", "pose": {"pos_x": -11.75, "pos_y": 95.0, "ori_z": 90.0}, "speed_mps": 8.5},
                default_role="truck",
            ),
            NormalizedVehicleState.from_raw(
                {"vehicle_id": "el_mwrixnrn1acyo", "pose": {"pos_x": -85.0, "pos_y": 94.0, "ori_z": 90.0}, "speed_mps": 9.0},
                default_role="signal",
            ),
        ]
        obs_sig = NormalizedObservation.from_raw(
            {
                "vehicle_id": "el_mwrixnrn1acyo",
                "traffic_signals": [
                    {"road_id": "r_west_2", "signal_group": "NS", "color": "red", "seconds_until_change": 8.0},
                ],
            },
            default_vid="el_mwrixnrn1acyo",
        )
        obs_trk = NormalizedObservation.from_raw({"vehicle_id": "el_mwriwq1kmzbh7"}, default_vid="el_mwriwq1kmzbh7")
        ts = NormalizedTaskState.from_raw({"verified_signal_count": 0, "total_signal_count": 3, "total_destination_count": 1})
        world.update(0.5, 0.05, v_states, ts, {"el_mwriwq1kmzbh7": obs_trk, "el_mwrixnrn1acyo": obs_sig})

        with MultiAgentSession(backend_api=MockScenarioServer(version="v1", seed=1, auto_step_on_control=False)) as dummy_sess:
            directives = sched.step(dummy_sess, {"el_mwriwq1kmzbh7": obs_trk, "el_mwrixnrn1acyo": obs_sig})

        # 断言3：信号车分配去跑 SIGNAL_ACTIVE（绝不再去跑卡车专属 JUNCTION_CROSS），且提前在 r_west_1 就识别下游 r_west_2 的红灯减速刹停！
        d_sig = directives["el_mwrixnrn1acyo"]
        self.assertEqual(d_sig.task_kind, "SIGNAL_ACTIVE")
        self.assertIn("red_yellow_stop(red)", d_sig.reason)
        self.assertIsNotNone(d_sig.stop_dist_m)
        self.assertLess(d_sig.stop_dist_m, 16.0)

        # 断言4a：全局路由层在 y=95 处即自动发起虚线换道切入右侧畅通车道 r_south_R，完全绕开 (-11.75, 55) 与 (-11.75, 38) 双锥桶！
        d_trk = directives["el_mwriwq1kmzbh7"]
        self.assertEqual(d_trk.task_kind, "JUNCTION_CROSS")
        min_d_cone1 = min(dist(px, py, -11.75, 55.0) for px, py in d_trk.path)
        self.assertGreater(min_d_cone1, 1.85)

        # 断言4b：即便锥桶是驶入 30m 视野 (y=75) 才临时发现、尚未重算全局换道，局部 NarrowCorridorPlanner 也会自动跨白虚线借道绕过！
        from factory_logistics.perception.geometry import cumulative_arc_lengths, resample_polyline

        raw_left_pts = resample_polyline([(-11.75, 85.0), (-11.75, 20.0)], step=0.6)
        raw_left_s = cumulative_arc_lengths(raw_left_pts)
        local_corridor = sched.corridor_planner.refine_corridor(
            raw_left_pts,
            raw_left_s,
            NormalizedPose(x=-11.75, y=75.0, yaw=-math.pi / 2),
            world.profiles["el_mwriwq1kmzbh7"],
            list(world.obstacles.values()),
            [graph.lanes["r_south_L"]],
        )
        min_d_local = min(dist(px, py, -11.75, 55.0) for px, py in local_corridor.points)
        self.assertGreater(min_d_local, 1.75)

        # 断言5：安全盾既不会对平行路缘 el_parallel_curb 误触发死锁，也不会对 70m 外同 y=-10 延长线上的信号车误触发 SHIELD_STOPLINE_LOCK！
        world.egos["el_mwrixnrn1acyo"].center_xy = (-85.0, -9.2)
        world.egos["el_mwrixnrn1acyo"].front_xy = (-85.0, -11.5)
        raw_cmds = {
            "el_mwriwq1kmzbh7": VehicleControlCmd(throttle=0.5, brake=0.0, steering=0.0, gear=1),
            "el_mwrixnrn1acyo": VehicleControlCmd(throttle=0.5, brake=0.0, steering=0.0, gear=1),
        }
        safe_cmds = shield.filter_controls(world, raw_cmds, directives, set(), set())
        self.assertNotIn("SHIELD_OBS", safe_cmds["el_mwriwq1kmzbh7"].reason)
        self.assertNotIn("SHIELD_STOPLINE_LOCK", safe_cmds["el_mwrixnrn1acyo"].reason)
        self.assertGreater(safe_cmds["el_mwriwq1kmzbh7"].throttle, 0.0)
        self.assertAlmostEqual(math.fabs(safe_cmds["el_mwrixnrn1acyo"].throttle), 0.5, places=3)

    def test_live_snapshot_100002_lv0_frontier_short_arm_stopline_and_closure_cones(self) -> None:
        """精确复现 logistics_v1_20261217_100002_snapshot.json 的四大真机边界：lv0 空不确定框、8.5m 短环岛进口道高速刹停、封闭锥桶预封锁与红灯免判卡死。"""
        import math
        from types import SimpleNamespace
        from factory_logistics.control.vehicle_controller import FleetControllerPool
        from factory_logistics.perception.geometry import dist
        from factory_logistics.protocol.models import (
            NormalizedObservation,
            NormalizedStaticData,
            NormalizedTaskDefinition,
            NormalizedTaskState,
            NormalizedVehicleState,
        )
        from factory_logistics.scheduler.task_scheduler import TaskScheduler

        empty_uncert = SimpleNamespace(
            shape="",
            minimum=SimpleNamespace(x=0.0, y=0.0, z=0.0),
            maximum=SimpleNamespace(x=0.0, y=0.0, z=0.0),
            center=SimpleNamespace(x=0.0, y=0.0, z=0.0),
            radius_m=0.0,
            diameter_m=0.0,
        )
        raw_vehs = [
            SimpleNamespace(
                vehicle_id="el_mwriwq1kmzbh7",
                display_name="运输车1",
                role="agent",
                length_m=4.665,
                width_m=1.877,
                height_m=2.2,
                maximum_speed_mps=27.78,
            ),
            SimpleNamespace(
                vehicle_id="el_mwrixnrn1acyo",
                display_name="信号车2",
                role="agent",
                length_m=4.700,
                width_m=1.820,
                height_m=1.0,
                maximum_speed_mps=13.89,
            ),
        ]
        raw_tdef = SimpleNamespace(
            scenario_id="v1",
            name="厂仓物流协同运输",
            api_version="0.1.4",
            coordinate_system="metacar_world",
            control_mode="vehicle_control",
            instance_seed=0,
            allowed_actions=["submit_key", "report_observation", "scan", "request_entry", "release", "deliver"],
            vehicles=raw_vehs,
            objectives=[],
            shared_task_objects=[
                SimpleNamespace(
                    object_id="el_mwrlxwmabhnrr",
                    object_type="signal",
                    state="ready",
                    information_level="lv0",
                    position=None,
                    uncertainty_region=empty_uncert,
                    display_name="信号 A",
                    order_index=0,
                ),
                SimpleNamespace(
                    object_id="el_mwrizovo0r4o5",
                    object_type="intersection",
                    state="locked",
                    information_level="lv3",
                    position=SimpleNamespace(x=-83.333, y=-129.333, z=0.0),
                    uncertainty_region=empty_uncert,
                    display_name="互斥环岛",
                    order_index=3,
                ),
            ],
        )
        raw_static = SimpleNamespace(
            coordinate_system="metacar_world",
            roads=[
                SimpleNamespace(
                    id="r_east_patrol",
                    driving_type=1,
                    successor_ids=["r_east_patrol_2"],
                    stop_line=[],
                    lanes=[SimpleNamespace(id="L_east_1", width=3.5, path_points=[SimpleNamespace(x=-11.67, y=100.0), SimpleNamespace(x=-11.67, y=30.0)])],
                ),
                SimpleNamespace(
                    id="r_east_patrol_2",
                    driving_type=1,
                    successor_ids=[],
                    stop_line=[],
                    lanes=[SimpleNamespace(id="L_east_2", width=3.5, path_points=[SimpleNamespace(x=-11.67, y=30.0), SimpleNamespace(x=-11.67, y=-40.0)])],
                ),
                SimpleNamespace(
                    id="r_mid_upper",
                    driving_type=1,
                    successor_ids=["r_mid_pre_rb"],
                    stop_line=[],
                    lanes=[SimpleNamespace(id="L_mid_up", width=3.5, path_points=[SimpleNamespace(x=-85.08, y=100.0), SimpleNamespace(x=-85.08, y=-50.0)])],
                ),
                SimpleNamespace(
                    id="r_mid_pre_rb",
                    driving_type=1,
                    successor_ids=["90"],
                    stop_line=[],
                    lanes=[SimpleNamespace(id="L_mid_pre", width=3.5, path_points=[SimpleNamespace(x=-85.08, y=-50.0), SimpleNamespace(x=-85.08, y=-97.55)])],
                ),
                # 仅 8.53m 长的环岛短进口道 (复现 road="90", lane="100", stop_line y=-106.083)
                SimpleNamespace(
                    id="90",
                    driving_type=1,
                    successor_ids=["85"],
                    stop_line=[SimpleNamespace(x=-83.333, y=-106.083), SimpleNamespace(x=-87.083, y=-106.083)],
                    lanes=[SimpleNamespace(id="100", width=3.75, path_points=[SimpleNamespace(x=-85.20, y=-97.55), SimpleNamespace(x=-85.20, y=-106.083)])],
                ),
                SimpleNamespace(
                    id="85",
                    driving_type=1,
                    successor_ids=["r_pre_closed"],
                    stop_line=[],
                    lanes=[SimpleNamespace(id="95", width=3.75, path_points=[SimpleNamespace(x=-85.00, y=-152.58), SimpleNamespace(x=-85.00, y=-240.0)])],
                ),
                SimpleNamespace(
                    id="r_pre_closed",
                    driving_type=1,
                    successor_ids=["r_closed_seg"],
                    stop_line=[],
                    lanes=[SimpleNamespace(id="L_pre_closed", width=3.5, path_points=[SimpleNamespace(x=-85.00, y=-240.0), SimpleNamespace(x=-85.00, y=-270.0)])],
                ),
                SimpleNamespace(
                    id="r_closed_seg",
                    driving_type=1,
                    successor_ids=[],
                    stop_line=[],
                    lanes=[SimpleNamespace(id="L_closed", width=3.5, path_points=[SimpleNamespace(x=-85.00, y=-270.0), SimpleNamespace(x=-85.00, y=-310.0)])],
                ),
            ],
            vehicles=raw_vehs,
            static_objects=[
                SimpleNamespace(
                    id="ob_close_c2",
                    category="cone",
                    position=SimpleNamespace(x=-84.667, y=-275.0, z=0.0),
                    orientation_degrees=SimpleNamespace(x=0.0, y=0.0, z=0.0),
                    length_m=2.33,
                    width_m=2.0,
                    extra_info="封闭区西端锥桶，提示改道",
                ),
            ],
            junction_arms=[
                SimpleNamespace(
                    arm="W",
                    inbound_road_id="90",
                    inbound_lane_id="100",
                    stop_line=(SimpleNamespace(x=-83.333, y=-106.083, z=0.0), SimpleNamespace(x=-87.083, y=-106.083, z=0.0)),
                    opposite_arm="E",
                    exit_road_id="85",
                    exit_lane_id="95",
                ),
            ],
            traffic_signal_approaches=[],
        )

        cfg = LogisticsConfig()
        tdef = NormalizedTaskDefinition.from_raw(raw_tdef)
        sdata = NormalizedStaticData.from_raw(raw_static)
        world = FleetWorldModel(tdef, sdata, cfg)
        graph = RoleIsolatedRoadGraph(sdata, cfg)
        sched = TaskScheduler(world, graph, cfg)
        ctrls = FleetControllerPool(cfg, steer_sign=-1.0)
        shield = ZeroTrustSafetyShield(cfg, graph)

        # 1) lv0 空不确定框绝不能伪造为 [-5..5] 原点框，且 objectives=[] 时仍准确识别封路扫描目标与预封锁 r_closed_seg
        self.assertEqual(world.signals[0].uncertainty_region, [])
        self.assertIsNone(world.signals[0].anchor)
        self.assertTrue(world.has_roadblock_objective)
        sched.matrices.refresh(world)
        self.assertIn("r_closed_seg", sched.matrices.effective_blocked_roads)
        # 实景卡车轴距校准 >= 4.0m
        self.assertGreaterEqual(world.profiles["el_mwriwq1kmzbh7"].wheelbase, 4.05)

        # 2) lv0 盲区双车主动前沿巡检：两车各自挑选不重叠的安全道路前沿，绝不飞蛾扑火奔向 (0, 0)！
        v_init = [
            NormalizedVehicleState.from_raw(
                {"vehicle_id": "el_mwriwq1kmzbh7", "pose": {"pos_x": -11.67, "pos_y": 98.0, "ori_z": 90.0}, "speed_mps": 0.0}
            ),
            NormalizedVehicleState.from_raw(
                {"vehicle_id": "el_mwrixnrn1acyo", "pose": {"pos_x": -85.08, "pos_y": 98.0, "ori_z": 90.0}, "speed_mps": 0.0}
            ),
        ]
        ts0 = NormalizedTaskState.from_raw({"verified_signal_count": 0, "total_signal_count": 1, "shared_task_objects": raw_tdef.shared_task_objects})
        obs0 = {
            "el_mwriwq1kmzbh7": NormalizedObservation.from_raw({"vehicle_id": "el_mwriwq1kmzbh7"}),
            "el_mwrixnrn1acyo": NormalizedObservation.from_raw({"vehicle_id": "el_mwrixnrn1acyo"}),
        }
        world.update(0.1, 0.05, v_init, ts0, obs0)
        with MultiAgentSession(backend_api=MockScenarioServer(version="v1", seed=1, auto_step_on_control=False)) as dummy_sess:
            d0 = sched.step(dummy_sess, obs0)
            self.assertEqual(d0["el_mwriwq1kmzbh7"].task_kind, "SIGNAL_ACTIVE")
            self.assertEqual(d0["el_mwrixnrn1acyo"].task_kind, "SIGNAL_ACTIVE")
            g_trk = d0["el_mwriwq1kmzbh7"].path[-1]
            g_sig = d0["el_mwrixnrn1acyo"].path[-1]
            self.assertGreater(dist(g_trk[0], g_trk[1], 0.0, 0.0), 10.0)
            self.assertGreater(dist(g_trk[0], g_trk[1], g_sig[0], g_sig[1]), 40.0)

            # 3) 模拟运输车以 31.6 km/h (8.78 m/s) 在 y=-72m 冲向仅 8.53m 长的环岛短进口道 (停止线 y=-106.083)
            # 按 MetaCar 实景卡车真实制动能力 (1.0 满刹 = 4.75 m/s^2) 逐步推进，必须 100% 在 y_front > -106.083 线前稳停！
            world.signals[0].verified = True
            ts_after_sig = NormalizedTaskState.from_raw({"verified_signal_count": 1, "total_signal_count": 1, "roadblock_scanned": False})
            y_cur = -72.0
            v_cur = 8.78
            dt = 0.05
            t_sim = 10.0
            for _ in range(180):
                t_sim += dt
                vs_step = [
                    NormalizedVehicleState.from_raw(
                        {"vehicle_id": "el_mwriwq1kmzbh7", "pose": {"pos_x": -85.15, "pos_y": y_cur, "ori_z": 90.0}, "speed_mps": v_cur}
                    ),
                    NormalizedVehicleState.from_raw(
                        {"vehicle_id": "el_mwrixnrn1acyo", "pose": {"pos_x": -85.00, "pos_y": -245.0, "ori_z": 90.0}, "speed_mps": 0.0}
                    ),
                ]
                world.update(t_sim, dt, vs_step, ts_after_sig, obs0)
                dirs = sched.step(dummy_sess, obs0)
                raw_c = ctrls.compute_all(world.egos, dirs, graph, dt, effective_steer_sign=-1.0)
                safe_c = shield.filter_controls(
                    world,
                    raw_c,
                    dirs,
                    sched.matrices.effective_blocked_roads,
                    sched.matrices.effective_blocked_lanes,
                )
                cmd_t = safe_c["el_mwriwq1kmzbh7"]
                if cmd_t.gear == 3:
                    v_cur = 0.0
                else:
                    acc_meta = cmd_t.throttle * 1.50 - cmd_t.brake * 4.75 - 0.03 * v_cur
                    v_cur = max(0.0, v_cur + acc_meta * dt)
                y_cur -= v_cur * dt
                y_front = world.egos["el_mwriwq1kmzbh7"].front_xy[1]
                self.assertGreater(y_front, -106.083, f"卡车车头滑过了互斥停止线! y_front={y_front:.3f}")
                if v_cur <= 0.01:
                    break
            self.assertLessEqual(v_cur, 0.02)
            # 同时验证信号车利用 ob_close_c2 封闭锥桶自动生成位于封闭路段外的安全扫描驻点
            self.assertEqual(dirs["el_mwrixnrn1acyo"].task_kind, "SCAN_RB")
            self.assertGreater(dirs["el_mwrixnrn1acyo"].path[-1][1], -270.0)

    def test_multi_format_signal_hint_extraction_v1_berth_auto_exact_and_unwedge(self) -> None:
        """验证实测 v1 多格式铭牌密钥提取、无 report_observation 场景泊位即刻解锁及底层 L4 物理顶死倒车脱困。"""
        from factory_logistics.config import LogisticsConfig, VehicleProfile
        from factory_logistics.control.vehicle_controller import SingleVehicleController
        from factory_logistics.perception.world_state import EgoKinematicState, FleetWorldModel
        from factory_logistics.planning.road_graph import RoleIsolatedRoadGraph
        from factory_logistics.protocol.models import (
            NormalizedObservation,
            NormalizedStaticData,
            NormalizedTaskDefinition,
            NormalizedTaskState,
            NormalizedVehicleState,
        )
        from factory_logistics.scheduler.interaction_fsm import extract_key_candidates_from_hint
        from factory_logistics.scheduler.task_scheduler import VehicleDirective

        # 1) 多格式铭牌字符串候选提取：中文冒号句号、英文单引号、JSON 载荷
        c_cn = extract_key_candidates_from_hint("铭牌验证码：SIG-A-982。")
        self.assertIn("SIG-A-982", c_cn)
        c_en = extract_key_candidates_from_hint("Signal key is 'KEY_77B'.")
        self.assertIn("KEY_77B", c_en)
        c_js = extract_key_candidates_from_hint('{"signal_id": "A", "key": "K-109"}')
        self.assertEqual(c_js[0], "K-109")

        # 2) v1 allowed_actions 不含 report_observation 时，发现泊位即刻升级为 is_exact=True
        cfg = LogisticsConfig()
        tdef = NormalizedTaskDefinition.from_raw(
            {
                "scenario_id": "v1_no_rep_obs",
                "allowed_actions": ["submit_key", "scan_roadblock", "request_entry", "release", "deliver"],
                "vehicles": [{"vehicle_id": "trk_1", "display_name": "运输车1", "role": "truck"}],
                "shared_task_objects": [],
            }
        )
        sdata = NormalizedStaticData.from_raw(
            {
                "coordinate_system": "left_handed_unity",
                "roads": [
                    {
                        "id": "r0",
                        "driving_type": 1,
                        "lanes": [{"id": "l0", "width": 3.5, "path_points": [{"x": 0.0, "y": 0.0}, {"x": 40.0, "y": 0.0}]}],
                    }
                ],
                "vehicles": [{"vehicle_id": "trk_1", "display_name": "运输车1", "role": "truck"}],
            }
        )
        world = FleetWorldModel(tdef, sdata, cfg)
        self.assertFalse(world.requires_berth_observation_report)
        obs = NormalizedObservation.from_raw(
            {
                "vehicle_id": "trk_1",
                "visible_objects": [
                    {"object_id": "berth_v1", "object_type": "destination", "state": "coarse", "position": [32.0, 0.0]}
                ],
            }
        )
        vs = [NormalizedVehicleState.from_raw({"vehicle_id": "trk_1", "pose": {"pos_x": 5.0, "pos_y": 0.0, "ori_z": 0.0}, "speed_mps": 0.0})]
        world.update(1.0, 0.1, vs, NormalizedTaskState(), {"trk_1": obs})
        self.assertIn("berth_v1", world.berths)
        self.assertTrue(world.berths["berth_v1"].is_exact)

        # 3) L4 物理顶死检测：TRACK 前进给油持续 >= 2.3s 仍零车速时自动切入 gear=2 直线倒车脱困
        graph = RoleIsolatedRoadGraph(sdata, cfg)
        prof = VehicleProfile(vehicle_id="trk_1", role="truck")
        ctrl = SingleVehicleController(prof, cfg, steer_sign=-1.0)
        ego = world.egos["trk_1"]
        d_track = VehicleDirective(
            vehicle_id="trk_1",
            task_kind="SIGNAL_ACTIVE",
            target_object_id="sig_1",
            mode="TRACK",
            path=[(0.0, 0.0), (20.0, 0.0), (40.0, 0.0)],
            s_table=[0.0, 20.0, 40.0],
            target_speed_mps=6.0,
            speed_ceiling_mps=12.0,
            stop_dist_m=None,
            gear=1,
        )
        triggered_rev = False
        for _ in range(30):
            cmd = ctrl.compute_control(ego, d_track, graph, 0.10)
            if cmd.gear == 2 and "unwedge_reverse" in cmd.reason:
                triggered_rev = True
                break
        self.assertTrue(triggered_rev, "连续 3.0s 顶死零车速未触发 L4 倒车脱困")


if __name__ == "__main__":
    unittest.main()
