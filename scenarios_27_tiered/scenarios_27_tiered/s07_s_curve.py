"""场景 07：连续转弯（满分 110 = 100 基础分 + 10 平顺加分）

【扣分红线】连续反向 S 弯压线扣 20 分！
【本题逻辑】提前识别前方最急拐点平稳控速 + 紧凑预瞄，拐点左右反打不甩尾。
【现场调参】改 `SCENE_OVERRIDES["07"]` 的 `a_lat_override`（降速最有效）或 `lookahead_scale`。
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


class Scenario07SCurve(BaseScenario):
    SCENARIO_ID = "07"
    SCENARIO_NAME = "连续转弯"
    MAX_BASE_SCORE = 100
    KEYWORDS = ("07", "连续转弯", "连续弯")

    def step(self, msg: Any, obs: FrameObservation) -> PlanCmd:
        if not self.ensure_default_path(msg, obs):
            return PlanCmd(mode="HOLD", target_speed=0.0, reason="s07_no_path")
        return self.track_path_cmd(obs, reason="s07_s_curve")


if __name__ == "__main__":
    raise SystemExit(run_single_scenario(Scenario07SCurve))
