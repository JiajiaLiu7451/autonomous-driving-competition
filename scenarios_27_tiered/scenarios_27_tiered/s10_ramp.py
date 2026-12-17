"""场景 10：匝道行驶（满分 110 = 100 基础分 + 10 平顺加分）

【扣分红线】不进匝道 0 分；压线扣 20 分；|a|<=5 加 10 分。
【本题逻辑】开启 `require_endpoint_lane=True` 强制锁定终点所在匝道分支，打右转向灯平顺减速过弯。
【现场调参】改 `SCENE_OVERRIDES["10"]` 的 `a_lat_override` 或 `lookahead_scale`。
"""

from __future__ import annotations

import os
import sys
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scenarios_27_tiered.common.base_scenario import BaseScenario, run_single_scenario
from scenarios_27_tiered.common.controller import PlanCmd
from scenarios_27_tiered.common.perception import FrameObservation


class Scenario10Ramp(BaseScenario):
    SCENARIO_ID = "10"
    SCENARIO_NAME = "匝道行驶"
    MAX_BASE_SCORE = 100
    KEYWORDS = ("10", "匝道行驶", "匝道")

    def step(self, msg: Any, obs: FrameObservation) -> PlanCmd:
        if not self.ensure_default_path(msg, obs, require_endpoint_lane=True, transition_len=24.0):
            return PlanCmd(mode="HOLD", target_speed=0.0, reason="s10_no_path")
        return self.track_path_cmd(obs, right_blinker=True, reason="s10_ramp_drive")


if __name__ == "__main__":
    raise SystemExit(run_single_scenario(Scenario10Ramp))
