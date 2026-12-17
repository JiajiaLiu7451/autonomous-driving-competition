"""场景 08：环形转弯（满分 110 = 100 基础分 + 10 平顺加分）

【扣分红线】大曲率 240° 长环弯压线扣 20 分！
【本题逻辑】低横向加速度匀稳控速 + 紧凑预瞄（0.70 倍）紧贴长弧中心线。
【现场调参】改 `SCENE_OVERRIDES["08"]` 的 `a_lat_override` 或 `lookahead_scale`。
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


class Scenario08LoopTurn(BaseScenario):
    SCENARIO_ID = "08"
    SCENARIO_NAME = "环形转弯"
    MAX_BASE_SCORE = 100
    KEYWORDS = ("08", "环形转弯", "连续环形转弯", "环形弯")

    def step(self, msg: Any, obs: FrameObservation) -> PlanCmd:
        if not self.ensure_default_path(msg, obs):
            return PlanCmd(mode="HOLD", target_speed=0.0, reason="s08_no_path")
        return self.track_path_cmd(obs, reason="s08_loop_turn")


if __name__ == "__main__":
    raise SystemExit(run_single_scenario(Scenario08LoopTurn))
