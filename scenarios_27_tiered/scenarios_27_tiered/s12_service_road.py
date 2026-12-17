"""场景 12：辅路驶入、驶出（满分 110 = 100 基础分 + 10 平顺加分）

【扣分红线】有物理隔离带严禁横穿；压实线扣 20 分；停在主路不算完成！
【本题逻辑】先老实跟着经过开口的 `static.route` 进主路，距辅路终点 <=55m 开口处再平滑切回辅路终点。
【现场调参】改 `SCENE_OVERRIDES["12"]` 的 `max_speed` 或 `lookahead_scale`。
"""

from __future__ import annotations

import os
import sys
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scenarios_27_tiered.common.base_scenario import BaseScenario, run_single_scenario
from scenarios_27_tiered.common.controller import PlanCmd
from scenarios_27_tiered.common.geometry import dist
from scenarios_27_tiered.common.perception import FrameObservation


class Scenario12ServiceRoad(BaseScenario):
    SCENARIO_ID = "12"
    SCENARIO_NAME = "辅路驶入、驶出"
    MAX_BASE_SCORE = 100
    KEYWORDS = ("12", "辅路驶入", "辅路")

    def __init__(self, topology, cfg=None) -> None:
        super().__init__(topology, cfg)
        self._exit_spliced = False

    def reset(self) -> None:
        super().reset()
        self._exit_spliced = False

    def step(self, msg: Any, obs: FrameObservation) -> PlanCmd:
        if not self._initialized or len(self.path) < 2:
            pts = self.topology.build_primary_path(
                msg, obs.ego.x, obs.ego.y, obs.ego.yaw, obs.end_point, False, lane_change_level=self.cfg.lane_change_level
            )
            if len(pts) >= 2:
                self.set_path(pts)
                self._initialized = True

        if (
            not self._exit_spliced
            and obs.end_point is not None
            and len(self.path) >= 2
            and not self.topology.path_passes_point(self.path, obs.end_point, tol=1.8)
            and dist(obs.ego.x, obs.ego.y, *obs.end_point) <= 55.0
        ):
            end_d = dist(obs.ego.x, obs.ego.y, *obs.end_point)
            # 若当前右侧仍为物理隔离带实线且距终点尚远(>36m)，先继续沿主路走到开口处再切出，防止斜穿隔离带压实线
            if not (self.topology.is_right_line_forbidden(obs.ego.x, obs.ego.y, obs.ego.yaw) and end_d > 36.0):
                spliced = self.topology.build_primary_path(
                    msg, obs.ego.x, obs.ego.y, obs.ego.yaw, obs.end_point, True, 20.0,
                    lane_change_level=self.cfg.lane_change_level, ego_speed=obs.ego.speed,
                )
                if len(spliced) >= 2:
                    self.set_path(spliced)
                    self._exit_spliced = True

        if len(self.path) < 2:
            return PlanCmd(mode="HOLD", target_speed=0.0, reason="s12_no_path")

        v_cap = min(self.p("max_speed", self.cfg.cruise_speed), self.cfg.cruise_speed)
        mode = "TRACK"
        lead, gap, _ = self.find_lead_in_corridor(obs, max_ahead_m=38.0)
        if lead is not None and gap < 22.0:
            vf, mode = self.idm_follow_speed(obs, lead, gap, v_cap)
            v_cap = min(v_cap, vf)
        return self.track_path_cmd(obs, max_speed=v_cap, mode=mode, right_blinker=self._exit_spliced, reason="s12_service_road")


if __name__ == "__main__":
    raise SystemExit(run_single_scenario(Scenario12ServiceRoad))
