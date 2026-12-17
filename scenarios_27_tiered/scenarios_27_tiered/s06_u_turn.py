"""场景 06：U 型弯（满分 110 = 100 基础分 + 10 平顺加分）

【扣分红线】R=50m 180° 长弧 U 弯，压线重扣 20 分！
【本题逻辑】控制弯道车速约 8 m/s，L2/L3 自动用 Stanley 与曲率前馈消除长弧外漂。
【现场调参】改 `SCENE_OVERRIDES["06"]` 的 `a_lat_override` 或 `lookahead_scale`。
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


class Scenario06UTurn(BaseScenario):
    SCENARIO_ID = "06"
    SCENARIO_NAME = "U型弯"
    MAX_BASE_SCORE = 100
    KEYWORDS = ("06", "U型弯", "U 型弯", "掉头弯")

    def step(self, msg: Any, obs: FrameObservation) -> PlanCmd:
        if not self.ensure_default_path(msg, obs):
            return PlanCmd(mode="HOLD", target_speed=0.0, reason="s06_no_path")
        return self.track_path_cmd(obs, reason="s06_u_turn")


if __name__ == "__main__":
    raise SystemExit(run_single_scenario(Scenario06UTurn))
