"""1:1 实景对齐数字孪生测试集：验证地图扫描无损往返、Tarjan 死胡同剪枝、红灯右转线前直行锁死、fac_limit 动态限速区、双端东口扫码与闭环满分零扣分。"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from factory_logistics.config import LogisticsConfig
from factory_logistics.control.safety_shield import ZeroTrustSafetyShield
from factory_logistics.control.vehicle_controller import FleetControllerPool
from factory_logistics.main import LogisticsEpisodeRunner
from factory_logistics.perception.geometry import wrap_pi
from factory_logistics.perception.world_state import FleetWorldModel
from factory_logistics.planning.road_graph import RoleIsolatedRoadGraph
from factory_logistics.protocol.client import MultiAgentSession
from factory_logistics.protocol.models import NormalizedStaticData, NormalizedTaskDefinition
from factory_logistics.scheduler.task_scheduler import TaskScheduler
from factory_logistics.sim.aligned_server import AlignedSceneServer, build_synthetic_metacar_bundle
from factory_logistics.tools.map_scanner import run_map_scanner


class TestAlignedMetaCarTwin(unittest.TestCase):
    def test_map_scanner_lossless_roundtrip_and_png_export(self) -> None:
        """验证 map_scanner 第 0 帧无损落盘、PNG 鸟瞰图导出及 AlignedSceneServer.from_bundle_file 1:1 回读。"""
        bundle_src = build_synthetic_metacar_bundle("v1", seed=2026)
        srv = AlignedSceneServer(bundle_src, seed=2026, auto_step_on_control=True)
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            with MultiAgentSession(backend_api=srv) as sess:
                saved_json = run_map_scanner(
                    sess,
                    out_dir,
                    enable_bev=False,
                    static_only=False,
                    max_seconds=4.0,
                    realtime_sleep=False,
                    connect_wait_s=0.0,
                )
            self.assertTrue(saved_json.exists())
            png_file = saved_json.with_name(saved_json.stem + "_overview.png")
            self.assertTrue(png_file.exists())
            self.assertGreater(png_file.stat().st_size, 1024)

            reloaded = AlignedSceneServer.from_bundle_file(saved_json, seed=2026)
            self.assertEqual(len(reloaded.get_scene_static_data()["roads"]), len(bundle_src["static_data"]["roads"]))
            self.assertAlmostEqual(reloaded.yaw_sign, -1.0)
            self.assertAlmostEqual(reloaded.steer_sign, -1.0)

    def test_tarjan_scc_trap_pruning_and_30m_coverage_zero_no_route(self) -> None:
        """验证两段式有进无出死胡同被 Tarjan SCC 准确识别剪枝、停止线旁车道独占防斜切，且 30m 覆盖环任意相邻锚点 100% 可达。"""
        bundle = build_synthetic_metacar_bundle("v2", seed=2026)
        cfg = LogisticsConfig()
        sdata = NormalizedStaticData.from_raw(bundle["static_data"])
        graph = RoleIsolatedRoadGraph(sdata, cfg)

        # 1) 两段式死胡同 r_trap_alley_1 -> r_trap_alley_2 均进入 sink_trap_lanes
        self.assertIn("r_trap_alley_1_L0", graph.sink_trap_lanes_signal)
        self.assertIn("r_trap_alley_2_L0", graph.sink_trap_lanes_signal)
        self.assertIn("r_trap_alley_1_L0", graph.sink_trap_lanes_truck)

        # 2) 内道 r_mid_n_s_L0 禁止在停止线处斜切跨过外道直接连入 j_r1c0_rt_L0（必须经白虚线换道至 L1 再右转！）
        l0_targets = {e.target_lane_id for e in graph.adj["r_mid_n_s_L0"]}
        self.assertNotIn("j_r1c0_rt_L0", l0_targets)
        self.assertIn("r_mid_n_s_L1", l0_targets)
        r_turn = graph.plan_route("signal", (-83.35, 102.0), -math.pi / 2, (-130.0, 69.5))
        self.assertTrue(r_turn.ok, r_turn.reason)
        self.assertIn("r_mid_n_s_L1", r_turn.lane_ids)
        self.assertIn("j_r1c0_rt_L0", r_turn.lane_ids)

        # 3) 30m 贪心集合覆盖巡检环绝不含死胡同或互斥区，且环上所有相邻路点 100% 路由可达 (0 次 no_route_*)
        tour = graph.build_30m_coverage_tour("signal")
        self.assertGreaterEqual(len(tour), 6)
        for i in range(len(tour)):
            p_a = tour[i]
            p_b = tour[(i + 1) % len(tour)]
            rt = graph.plan_route("signal", p_a, None, p_b)
            self.assertTrue(rt.ok, f"巡检环断裂 {i}->{(i + 1) % len(tour)}: {rt.reason}")

    def test_red_light_right_turn_stopline_straight_lock_zero_creep(self) -> None:
        """精确复现 v1 实测 7.01s j_r1c0/W-in 红灯右转抢弯越线：红灯期间必须沿进口车道直行锁死稳停在 y>78.0 停止线前！"""
        bundle = build_synthetic_metacar_bundle("v1", seed=2026)
        # 公开西侧信号点使信号车2开局立刻规划在 y=78 停止线处右转向西 (-130, 69.5)
        bundle["task_def"]["shared_task_objects"][0]["information_level"] = "lv3"
        bundle["task_def"]["shared_task_objects"][0]["position"] = [-130.0, 69.5]

        srv = AlignedSceneServer(bundle, seed=2026, auto_step_on_control=True, step_dt=0.05, enable_traffic_lights=True)
        cfg = LogisticsConfig()
        with MultiAgentSession(backend_api=srv) as sess:
            tdef = sess.connect_or_listen(wait_connect_s=0.0)
            sdata = sess.get_scene_static_data()
            world = FleetWorldModel(tdef, sdata, cfg)
            graph = RoleIsolatedRoadGraph(sdata, cfg)
            sched = TaskScheduler(world, graph, cfg)
            ctrls = FleetControllerPool(cfg, steer_sign=world.effective_steer_sign)
            shield = ZeroTrustSafetyShield(cfg, graph)
            role_map = {vid: p.role for vid, p in world.profiles.items()}

            # 前 8.0s SG_NORTH 恒为红灯，推进 155 帧 (7.75s)
            for _ in range(155):
                ts = sess.get_task_state()
                vs = sess.get_vehicle_states(role_map=role_map)
                obs = {v.vehicle_id: sess.get_observation(v.vehicle_id) for v in vs}
                world.update(ts.elapsed_seconds, 0.05, vs, ts, obs, [])
                dirs = sched.step(sess, obs)
                raw_c = ctrls.compute_all(world.egos, dirs, graph, 0.05, effective_steer_sign=world.effective_steer_sign)
                safe_c = shield.filter_controls(
                    world,
                    raw_c,
                    dirs,
                    sched.matrices.effective_blocked_roads,
                    sched.matrices.effective_blocked_lanes,
                )
                sess.set_vehicle_controls(safe_c)

                sig_ego = world.egos["el_signal_2"]
                # 车头 y 坐标始终严格停在 y=78.0 停止线北侧 (> 78.2m)，且车身航向保持正南 (-90° ± 8°)，绝不提前右拐切角！
                self.assertGreater(sig_ego.front_xy[1], 78.15)
                self.assertLessEqual(abs(wrap_pi(sig_ego.pose.yaw - (-math.pi / 2))), math.radians(8.5))

            self.assertEqual(srv.score.safety_deduction, 0, f"红灯扣分: {srv.score.deduction_events}")

    def test_visible_objects_fac_limit_speed_zone_and_multi_lane_guardrail(self) -> None:
        """精确复现 v2 实测 fac_l0_limit 动态限速区 (numeric_id 伪静态墙屏蔽 + 15km/h 预减速) 与 ob_axis_narrow 局部护栏换道。"""
        bundle = build_synthetic_metacar_bundle("v1", seed=2026)
        srv = AlignedSceneServer(bundle, seed=2026, auto_step_on_control=False)
        # 将信号车直接置于西干道 fac_l0_limit (-175, -110) 上游 22m 处 (-176.75, -30 -> 途经 ob_axis_narrow @ -45 及 fac_l0_limit @ -110)
        srv.vehicles["el_signal_2"].x = -176.75
        srv.vehicles["el_signal_2"].y = -88.0
        srv.vehicles["el_signal_2"].speed_mps = 7.5  # 27 km/h 接近限速区

        cfg = LogisticsConfig()
        with MultiAgentSession(backend_api=srv) as sess:
            tdef = sess.connect_or_listen(wait_connect_s=0.0)
            sdata = sess.get_scene_static_data()
            world = FleetWorldModel(tdef, sdata, cfg)
            graph = RoleIsolatedRoadGraph(sdata, cfg)
            sched = TaskScheduler(world, graph, cfg)
            role_map = {vid: p.role for vid, p in world.profiles.items()}

            ts = sess.get_task_state()
            vs = sess.get_vehicle_states(role_map=role_map)
            obs = {v.vehicle_id: sess.get_observation(v.vehicle_id) for v in vs}
            world.update(0.1, 0.05, vs, ts, obs, [])
            dirs = sched.step(sess, obs)

            # 1) fac_l0_limit 的 numeric_id=9001 已被加入 ignored_obstacle_ids，绝不作为静态墙塞进 world.obstacles！
            self.assertIn("9001", world.ignored_obstacle_ids)
            self.assertNotIn("9001", world.obstacles)
            self.assertIn("vis_zone_fac_l0_limit", world.dynamic_speed_zones)

            # 2) ob_axis_narrow 占道外道 r_west_ave_s_L1 已赋予拥堵换道惩罚 (>=12s > 2.2s 换道代价)，而东侧内道 r_west_ave_s_L0 保持 0 惩罚畅通！
            self.assertGreaterEqual(sched.matrices.congestion_penalty_s.get("r_west_ave_s_L1", 0.0), 12.0)
            self.assertEqual(sched.matrices.congestion_penalty_s.get("r_west_ave_s_L0", 0.0), 0.0)

            # 3) 接近 fac_l0_limit 时目标速度已被压低至预减速斜坡 (< 5.8 m/s)
            self.assertLess(dirs["el_signal_2"].target_speed_mps, 5.8)

    def test_aligned_twin_closed_loop_v1_full_score_zero_deductions(self) -> None:
        """在包含 lv0 全盲信号、东口外隐藏路障、22.3m 互斥环岛、必经点 O、双车泊位收敛与动态限速区的左手系孪生场上闭环满分零扣分！"""
        bundle = build_synthetic_metacar_bundle("v1", seed=2026)
        srv = AlignedSceneServer(bundle, seed=2026, auto_step_on_control=True, step_dt=0.06, enable_traffic_lights=True)
        cfg = LogisticsConfig(connect_wait_s=0.0, enable_bev=False)
        with MultiAgentSession(backend_api=srv) as sess:
            runner = LogisticsEpisodeRunner(sess, cfg, enable_disk_log=False)
            summary = runner.run(max_sim_seconds=400.0, realtime_sleep=False)

        self.assertFalse(srv.score.zeroed, f"触发归零: {srv.score.zero_reason}")
        self.assertEqual(srv.score.safety_deduction, 0, f"发生安全扣分: {srv.score.deduction_events}")
        self.assertEqual(
            srv.score.task_score,
            srv.score.max_task_score,
            f"任务未满分 ({srv.score.task_score}/{srv.score.max_task_score}), 已完成={srv.score.completed_items}, summary={summary}",
        )

        # 若 maps/ 目录下已存在实机扫描的 captured_*.json，自动加载做冒烟拓扑与前 10s 零崩溃零扣分回归
        maps_dir = Path(__file__).resolve().parents[1] / "maps"
        for cap_json in sorted(maps_dir.glob("captured_*.json")):
            live_srv = AlignedSceneServer.from_bundle_file(cap_json, seed=2026, auto_step_on_control=True)
            with MultiAgentSession(backend_api=live_srv) as live_sess:
                live_runner = LogisticsEpisodeRunner(live_sess, cfg, enable_disk_log=False)
                live_runner.run(max_sim_seconds=12.0, realtime_sleep=False)
            self.assertFalse(live_srv.score.zeroed, f"{cap_json.name} 归零: {live_srv.score.zero_reason}")
            self.assertEqual(live_srv.score.safety_deduction, 0, f"{cap_json.name} 扣分: {live_srv.score.deduction_events}")

    def test_high_latency_7_5hz_signal_car_zero_oscillation_and_zero_harsh_brake(self) -> None:
        """精确复现实测多车 7.4Hz (dt=0.135s) 通信延迟 + 信号车 7.45m/s² 高增益制动：验证高速换道、进限速区与突发 HOLD 全程 0 压线、0 急刹扣分！"""
        bundle = build_synthetic_metacar_bundle("v1", seed=2026)
        bundle["task_def"]["shared_task_objects"][0]["information_level"] = "lv3"
        bundle["task_def"]["shared_task_objects"][0]["position"] = [-174.0, -210.0]

        srv = AlignedSceneServer(bundle, seed=2026, auto_step_on_control=True, step_dt=0.135, enable_traffic_lights=False)
        # 将信号车2置于西干道北段并施加初始侧偏 (+0.20m, +4.5°)，检验 7.4Hz 下高速巡航阻尼收敛 + ob_axis_narrow 换道 + fac_l0_limit 减速 + 突发 HOLD 平顺刹停
        srv.vehicles["el_signal_2"].x = -176.95
        srv.vehicles["el_signal_2"].y = 40.0
        srv.vehicles["el_signal_2"].yaw = -math.pi / 2 + math.radians(4.5)
        srv.vehicles["el_signal_2"].speed_mps = 10.4

        cfg = LogisticsConfig()
        peak_decel = 0.0
        with MultiAgentSession(backend_api=srv) as sess:
            tdef = sess.connect_or_listen(wait_connect_s=0.0)
            sdata = sess.get_scene_static_data()
            world = FleetWorldModel(tdef, sdata, cfg)
            graph = RoleIsolatedRoadGraph(sdata, cfg)
            sched = TaskScheduler(world, graph, cfg)
            ctrls = FleetControllerPool(cfg, steer_sign=world.effective_steer_sign)
            shield = ZeroTrustSafetyShield(cfg, graph)
            role_map = {vid: p.role for vid, p in world.profiles.items()}

            for step_i in range(135):
                ts = sess.get_task_state()
                vs = sess.get_vehicle_states(role_map=role_map)
                obs = {v.vehicle_id: sess.get_observation(v.vehicle_id) for v in vs}
                world.update(ts.elapsed_seconds, 0.135, vs, ts, obs, [])
                dirs = sched.step(sess, obs)
                # 在第 95 帧高速巡航段强制注入退化 1 点 HOLD 指令，复现实测 17.47s route_blocked_hold 压力工况！
                if step_i >= 95:
                    d_sig = dirs["el_signal_2"]
                    d_sig.mode = "HOLD"
                    d_sig.path = [world.egos["el_signal_2"].center_xy]
                    d_sig.s_table = [0.0]
                    d_sig.target_speed_mps = 0.0
                    d_sig.stop_dist_m = 0.0
                raw_c = ctrls.compute_all(world.egos, dirs, graph, 0.135, effective_steer_sign=world.effective_steer_sign)
                safe_c = shield.filter_controls(
                    world,
                    raw_c,
                    dirs,
                    sched.matrices.effective_blocked_roads,
                    sched.matrices.effective_blocked_lanes,
                )
                sess.set_vehicle_controls(safe_c)
                peak_decel = max(peak_decel, abs(srv.vehicles["el_signal_2"].accel_mps2))

        self.assertEqual(srv.score.safety_deduction, 0, f"7.4Hz 高速与急停压力测试扣分: {srv.score.deduction_events}")
        self.assertLess(peak_decel, 4.90, f"峰值减速度过高 ({peak_decel:.2f} m/s² >= 4.90)")
        self.assertLess(abs(srv.vehicles["el_signal_2"].speed_mps), 0.15)

    def test_aligned_twin_closed_loop_v2_and_v3_sprint_1300_full_score_zero_deductions(self) -> None:
        """验证 v2(2卡+2轿) 与 v3(2卡+3轿) 冲刺档在左手系 1:1 实景孪生场（lv0 全盲信号 + 东口路障 + 22.3m 环岛互斥 + 必经点 O + 双泊位协同交付 + 7.45m/s² 制动裁判）双双拿到 1300/1300 满分零扣分且 v3 进一步压缩 makespan！"""
        cfg = LogisticsConfig(connect_wait_s=0.0, enable_bev=False)
        elapsed_by_ver: dict[str, float] = {}
        for ver in ("v2", "v3"):
            with self.subTest(version=ver):
                bundle = build_synthetic_metacar_bundle(ver, seed=2026)
                srv = AlignedSceneServer(bundle, seed=2026, auto_step_on_control=True, step_dt=0.08, enable_traffic_lights=True)
                with MultiAgentSession(backend_api=srv) as sess:
                    runner = LogisticsEpisodeRunner(sess, cfg, enable_disk_log=False)
                    summary = runner.run(max_sim_seconds=450.0, realtime_sleep=False)

                self.assertFalse(srv.score.zeroed, f"{ver} 触发归零: {srv.score.zero_reason}")
                self.assertEqual(srv.score.safety_deduction, 0, f"{ver} 发生安全扣分: {srv.score.deduction_events}")
                self.assertEqual(srv.score.max_task_score, 1300)
                self.assertEqual(
                    srv.score.task_score,
                    1300,
                    f"{ver} 任务未拿满 1300 ({srv.score.task_score}/1300), 已完成={srv.score.completed_items}, summary={summary}",
                )
                self.assertLess(srv.sim_time_s, 380.0, f"{ver} 完赛耗时偏长 ({srv.sim_time_s:.1f}s >= 380.0s)")
                self.assertGreater(srv.score.time_bonus, 220.0, f"{ver} 时间奖励分不足 (bonus={srv.score.time_bonus}, 耗时={srv.sim_time_s:.1f}s)")
                elapsed_by_ver[ver] = srv.sim_time_s
        self.assertLess(
            elapsed_by_ver["v3"],
            elapsed_by_ver["v2"] - 30.0,
            f"v3 5车协同未显著压缩 v2 4车耗时 (v2={elapsed_by_ver['v2']:.1f}s, v3={elapsed_by_ver['v3']:.1f}s)",
        )

    def test_captured_522_road_real_map_v1_end_to_end_full_score(self) -> None:
        """在实采 522 道路 MetaCar 真值地图 captured_v1.json (7.4Hz 实测频率 + 中文铭牌字符串格式) 上端到端验证 1000/1000 满分零扣分完赛！"""
        cap_path = Path(__file__).resolve().parents[1] / "maps" / "captured_v1.json"
        if not cap_path.exists():
            self.skipTest("maps/captured_v1.json 未在当前目录（提交压缩包默认剔除实采地图缓存）")
        srv = AlignedSceneServer.from_bundle_file(
            cap_path,
            seed=2026,
            auto_step_on_control=True,
            step_dt=0.135,
            enable_traffic_lights=True,
        )
        srv.hint_template = "铭牌验证码：{key}。"
        cfg = LogisticsConfig(connect_wait_s=0.0, enable_bev=False)
        with MultiAgentSession(backend_api=srv) as sess:
            runner = LogisticsEpisodeRunner(sess, cfg, enable_disk_log=False)
            runner.run(max_sim_seconds=600.0, realtime_sleep=False)

        self.assertTrue(srv.finished, f"522 道路 v1 未在 600s 内完赛 (t={srv.sim_time_s:.2f}s, score={srv.score.task_score})")
        self.assertFalse(srv.score.zeroed, f"522 道路 v1 触发归零: {srv.score.zero_reason}")
        self.assertEqual(srv.score.safety_deduction, 0, f"522 道路 v1 发生安全扣分: {srv.score.deduction_events}")
        self.assertEqual(srv.score.task_score, 1000, f"522 道路 v1 未拿满 1000 分: {srv.score.completed_items}")


if __name__ == "__main__":
    unittest.main()
