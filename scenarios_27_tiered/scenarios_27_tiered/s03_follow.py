"""场景 03：车辆跟随（满分 110 = 100 基础分 + 10 平顺加分）

【扣分红线】与前车净间距 < 5.0m 扣 20 分！压线 -10；撞前车 -5*v；|a|<=5 加 10 分。
【本题逻辑】跟车公式（高中就能懂）：目标速度 = 前车速度 + 系数 * (当前车距 - 目标车距 6.6m)；前车消失则恢复巡航冲线。
【现场调参】若扣了车距分 -> 调大 `SCENE_OVERRIDES["03"]["follow_gap"]`（如 7.2）。
"""

from __future__ import annotations

import math
import os
import sys
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scenarios_27_tiered.common.base_scenario import BaseScenario, run_single_scenario
from scenarios_27_tiered.common.controller import PlanCmd
from scenarios_27_tiered.common.geometry import clamp
from scenarios_27_tiered.common.perception import FrameObservation


class Scenario03Follow(BaseScenario):
    SCENARIO_ID = "03"
    SCENARIO_NAME = "车辆跟随"
    MAX_BASE_SCORE = 100
    KEYWORDS = ("03", "车辆跟随", "跟随")

    def __init__(self, topology, cfg=None) -> None:
        super().__init__(topology, cfg)
        self._stopped_behind_lead: bool = False

    def reset(self) -> None:
        super().reset()
        self._stopped_behind_lead = False

    def step(self, msg: Any, obs: FrameObservation) -> PlanCmd:
        if not self.ensure_default_path(msg, obs):
            return PlanCmd(mode="HOLD", target_speed=0.0, reason="s03_no_path")
        # 若终点略超静态路线末端，沿切向延长参考线，防止冲线前预瞄塌缩
        self.extend_path_to_point(obs.end_point, extra_m=8.0)

        top_v = min(self.p("max_speed", 11.5), self.cfg.cruise_speed)
        lead, gap, _ = self.find_lead_in_corridor(obs, max_ahead_m=65.0)
        if lead is None:
            self._stopped_behind_lead = False
            return self.track_path_cmd(obs, max_speed=top_v, reason="s03_clear_to_goal")

        d_des = max(self.cfg.follow_target_gap, self.p("follow_gap", self.cfg.follow_target_gap))
        v_lead = self.lead_along_speed(lead)

        # 静止前车后方停稳滞回：杜绝为挪 10~30cm 反复点油引发实车低速脉冲暴冲
        if self._stopped_behind_lead:
            if v_lead >= 0.40 or gap > d_des + 2.2:
                self._stopped_behind_lead = False
            else:
                return self.track_path_cmd(
                    obs, max_speed=0.0, stop_dist=0.0, mode="HOLD", reason=f"s03_hold(gap={gap:.2f}m)"
                )
        elif v_lead < 0.25 and (
            (gap <= d_des + 1.2 and obs.ego.speed < 0.25)
            or (gap <= d_des + 0.45 and obs.ego.speed < 0.45)
        ):
            self._stopped_behind_lead = True
            return self.track_path_cmd(
                obs, max_speed=0.0, stop_dist=0.0, mode="HOLD", reason=f"s03_hold(gap={gap:.2f}m)"
            )

        v_follow, mode = self.idm_follow_speed(obs, lead, gap, top_v, min_gap=d_des)
        return self.track_path_cmd(
            obs,
            max_speed=clamp(v_follow, 0.0, top_v),
            mode=mode,
            reason=f"s03_follow(gap={gap:.2f}m,vl={v_lead:.1f})",
        )


if __name__ == "__main__":
    raise SystemExit(run_single_scenario(Scenario03Follow))
