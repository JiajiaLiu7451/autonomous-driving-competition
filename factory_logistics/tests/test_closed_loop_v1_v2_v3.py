"""厂仓物流协同运输 v1 保底 (700 分) 与 v2/v3 冲刺 (1300 分 + 时间附加分) 全闭环多随机种子回归验收测试。"""

from __future__ import annotations

import unittest

from factory_logistics.config import LogisticsConfig
from factory_logistics.main import LogisticsEpisodeRunner
from factory_logistics.protocol.client import MultiAgentSession
from factory_logistics.sim.mock_server import JsonLineMockTCPServer, MockScenarioServer


class TestClosedLoopV1V2V3(unittest.TestCase):
    def _run_closed_loop(self, version: str, seed: int) -> tuple[MockScenarioServer, float]:
        cfg = LogisticsConfig(strategy="auto", enable_bev=False)
        sim = MockScenarioServer(version=version, seed=seed, auto_step_on_control=True, step_dt=0.05)
        with MultiAgentSession(backend_api=sim) as session:
            runner = LogisticsEpisodeRunner(session, cfg, enable_disk_log=False, mock_referee=sim)
            summary = runner.run(max_sim_seconds=420.0, realtime_sleep=False)
        return (sim, summary.sim_duration_s)

    def test_v1_baseline_guaranteed_700_zero_deductions_multi_seed(self) -> None:
        for seed in (2026, 2027):
            sim, elapsed_s = self._run_closed_loop("v1", seed=seed)
            self.assertFalse(sim.score.zeroed, f"v1(seed={seed}) 触发归零: {sim.score.zero_reason}")
            self.assertEqual(sim.score.task_score, 700, f"v1(seed={seed}) 未拿满 700 分: {sim.score.completed_items}")
            self.assertEqual(sim.score.safety_deduction, 0, f"v1(seed={seed}) 发生安全扣分: {sim.score.deduction_events}")
            self.assertGreater(sim.score.time_bonus, 0.0, f"v1(seed={seed}) 用时 {elapsed_s:.1f}s 未获得时间分")

    def test_v2_and_v3_sprint_1300_full_score_and_makespan_compression(self) -> None:
        sim_v2, t_v2 = self._run_closed_loop("v2", seed=2026)
        self.assertFalse(sim_v2.score.zeroed, f"v2 触发归零: {sim_v2.score.zero_reason}")
        self.assertEqual(sim_v2.score.task_score, 1300, f"v2 未拿满 1300 分: {sim_v2.score.completed_items}")
        self.assertEqual(sim_v2.score.safety_deduction, 0, f"v2 发生扣分: {sim_v2.score.deduction_events}")
        self.assertTrue(sim_v2.checkpoint_o_completed)
        self.assertEqual(len(set(sim_v2.delivered_berths.values())), 2, "D/E 两泊位须由两辆不同运输车交付")
        self.assertGreater(sim_v2.score.time_bonus, 0.0)

        sim_v3, t_v3 = self._run_closed_loop("v3", seed=2026)
        self.assertFalse(sim_v3.score.zeroed, f"v3 触发归零: {sim_v3.score.zero_reason}")
        self.assertEqual(sim_v3.score.task_score, 1300, f"v3 未拿满 1300 分: {sim_v3.score.completed_items}")
        self.assertEqual(sim_v3.score.safety_deduction, 0, f"v3 发生扣分: {sim_v3.score.deduction_events}")
        self.assertTrue(sim_v3.checkpoint_o_completed)
        self.assertEqual(len(set(sim_v3.delivered_berths.values())), 2)
        self.assertGreater(sim_v3.score.time_bonus, 0.0)
        # v3 拥有第 3 辆信号车并行接力信号 C 与路障扫描，makespan 应不劣于 v2
        self.assertLessEqual(t_v3, t_v2 + 5.0)

    def test_v1_end_to_end_over_real_tcp_json_line_socket(self) -> None:
        sim = MockScenarioServer(version="v1", seed=88, auto_step_on_control=True, step_dt=0.05)
        tcp_srv = JsonLineMockTCPServer(sim)
        port = tcp_srv.start_server()
        try:
            cfg = LogisticsConfig(host="127.0.0.1", port=port, strategy="auto", enable_bev=False)
            with MultiAgentSession(host="127.0.0.1", port=port, prefer_builtin_json=True) as session:
                runner = LogisticsEpisodeRunner(session, cfg, enable_disk_log=False, mock_referee=sim)
                runner.run(max_sim_seconds=360.0, realtime_sleep=False)
            self.assertFalse(sim.score.zeroed, f"TCP 闭环触发归零: {sim.score.zero_reason}")
            self.assertEqual(sim.score.task_score, 700)
            self.assertEqual(sim.score.safety_deduction, 0)
        finally:
            tcp_srv.stop()


if __name__ == "__main__":
    unittest.main()
