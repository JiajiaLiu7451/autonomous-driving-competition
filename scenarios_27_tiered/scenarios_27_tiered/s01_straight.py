"""场景 01：车辆直行（满分 110 = 100 基础分 + 10 平顺加分）

【扣分红线】限时 100s；压线 -10；超速(>60km/h) -10；全程 |a|<=5 加 10 分。
【本题逻辑】沿参考路线中心平稳巡航；若前方意外出现障碍车，自动降速跟车防撞。
【现场调参】去 `tuning_panel.py` 改 `SCENE_OVERRIDES["01"]["max_speed"]`（默认 11.2 m/s ≈ 40 km/h）。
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


class Scenario01Straight(BaseScenario):
    SCENARIO_ID = "01"
    SCENARIO_NAME = "车辆直行"
    MAX_BASE_SCORE = 100
    KEYWORDS = ("01", "车辆直行", "直行")

    def step(self, msg: Any, obs: FrameObservation) -> PlanCmd:
        if not self.ensure_default_path(msg, obs):
            return PlanCmd(mode="HOLD", target_speed=0.0, reason="s01_no_path")
        self.extend_path_to_point(obs.end_point, extra_m=6.0)

        v_cap = min(self.p("max_speed", self.cfg.cruise_speed), self.cfg.cruise_speed)
        mode = "TRACK"
        reason = "s01_straight_cruise"
        lead, gap, _ = self.find_lead_in_corridor(obs, max_ahead_m=45.0)
        if lead is not None and gap < 28.0:
            v_follow, mode = self.idm_follow_speed(obs, lead, gap, v_cap)
            v_cap = min(v_cap, v_follow)
            reason = f"s01_safe_gap({gap:.1f}m)"
        return self.track_path_cmd(obs, max_speed=v_cap, mode=mode, reason=reason)


if __name__ == "__main__":
    raise SystemExit(run_single_scenario(Scenario01Straight))
