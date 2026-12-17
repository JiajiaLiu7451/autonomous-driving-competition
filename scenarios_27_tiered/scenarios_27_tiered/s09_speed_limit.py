"""场景 09：限速行驶（满分 110 = 100 基础分 + 10 平顺加分）

【扣分红线】超限速牌重扣 20 * (v_max - v_limit)！最低限速牌可低至 20 km/h (5.56 m/s)。
【本题逻辑】
  1. 没看到限速牌之前，先把车速稳在 4.5 m/s (16.2 km/h)，绝不会刚进限速区就超速！
  2. 看到限速牌后由感知层永久锁存（开过牌子也不忘！），目标速度比牌子低 0.9 m/s 留足安全余量。
【现场调参】改 `SCENE_OVERRIDES["09"]["max_speed"]`（默认 4.5 m/s）。
"""

from __future__ import annotations

import os
import sys
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scenarios_27_tiered.common.base_scenario import BaseScenario, run_single_scenario
from scenarios_27_tiered.common.controller import PlanCmd
from scenarios_27_tiered.common.geometry import project_onto_path
from scenarios_27_tiered.common.perception import FrameObservation


class Scenario09SpeedLimit(BaseScenario):
    SCENARIO_ID = "09"
    SCENARIO_NAME = "限速行驶"
    MAX_BASE_SCORE = 100
    KEYWORDS = ("09", "限速行驶", "限速")

    def step(self, msg: Any, obs: FrameObservation) -> PlanCmd:
        if not self.ensure_default_path(msg, obs):
            return PlanCmd(mode="HOLD", target_speed=0.0, reason="s09_no_path")

        # 按限速牌里程位置分段提前平顺减速（牌前到达限定车速，支持多块不同限速牌切换）
        signs = getattr(obs, "speed_limit_signs", None) or []
        if signs and len(self.path) >= 2:
            ego_s = self.project_ego(obs).s
            v_allow = self.cfg.cruise_speed
            active_lim: float | None = None
            ranked = sorted(
                (
                    (project_onto_path(self.path, self.s_table, pt[0], pt[1], 0, 0, len(self.path)).s, lim)
                    for pt, lim in signs
                ),
                key=lambda it: it[0],
            )
            for s_sign, lim in ranked:
                v_safe = max(1.8, lim - self.cfg.speed_sign_margin)
                if ego_s >= s_sign - 2.5:
                    active_lim = lim
                    v_allow = v_safe
                else:
                    # 牌前提前按舒适减速度包络降速，确保过牌瞬间绝不超速且 |a|<<5
                    ds = max(0.0, s_sign - 2.5 - ego_s)
                    v_env = (v_safe * v_safe + 2.0 * (self.cfg.comfort_decel * 0.72) * ds) ** 0.5
                    v_allow = min(v_allow, v_env)
            eff_lim = active_lim if active_lim is not None else ranked[0][1]
            cmd = self.track_path_cmd(
                obs, max_speed=v_allow, reason=f"s09_limit_{eff_lim * 3.6:.0f}kmh"
            )
            if active_lim is not None:
                cmd.speed_ceiling = min(cmd.speed_ceiling, max(2.0, active_lim - 0.30))
            return cmd

        if obs.speed_limit_mps is not None:
            v_lim = obs.speed_limit_mps
            cmd = self.track_path_cmd(
                obs, max_speed=max(1.8, v_lim - self.cfg.speed_sign_margin), reason=f"s09_limit_{v_lim * 3.6:.0f}kmh"
            )
            cmd.speed_ceiling = min(cmd.speed_ceiling, max(2.0, v_lim - 0.30))
            return cmd

        pre_v = self.p("max_speed", 4.5)
        cmd = self.track_path_cmd(obs, max_speed=pre_v, reason="s09_await_sign_safe")
        cmd.speed_ceiling = min(cmd.speed_ceiling, pre_v + 0.35)
        return cmd


if __name__ == "__main__":
    raise SystemExit(run_single_scenario(Scenario09SpeedLimit))
