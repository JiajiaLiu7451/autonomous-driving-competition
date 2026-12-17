"""场景 13：环岛驶入、驶出（满分 110 = 100 基础分 + 10 平顺加分）

【扣分红线】压中心岛/实线扣 20 分；碰撞扣 5*v 分。
【本题逻辑】遵守“进岛车让岛内车”（检测左前方绕岛来车减速礼让）+ 紧缩预瞄 0.68 防切岛心。
【现场调参】改 `SCENE_OVERRIDES["13"]` 的 `a_lat_override` 或 `lookahead_scale`。
"""

from __future__ import annotations

import os
import sys
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scenarios_27_tiered.algorithms.curve_speed import max_curvature_ahead
from scenarios_27_tiered.common.base_scenario import BaseScenario, run_single_scenario
from scenarios_27_tiered.common.controller import PlanCmd
from scenarios_27_tiered.common.perception import FrameObservation


class Scenario13Roundabout(BaseScenario):
    SCENARIO_ID = "13"
    SCENARIO_NAME = "环岛驶入、驶出"
    MAX_BASE_SCORE = 100
    KEYWORDS = ("13", "环岛驶入", "环岛")

    def __init__(self, topology, cfg=None) -> None:
        super().__init__(topology, cfg)
        self._in_ring: bool = False

    def reset(self) -> None:
        super().reset()
        self._in_ring = False

    def step(self, msg: Any, obs: FrameObservation) -> PlanCmd:
        if not self.ensure_default_path(msg, obs, require_endpoint_lane=True, transition_len=20.0):
            return PlanCmd(mode="HOLD", target_speed=0.0, reason="s13_no_path")

        proj = self.project_ego(obs)
        local_k, _ = max_curvature_ahead(self.path, self.s_table, proj.s, lookahead_m=6.0)
        ahead_k, _ = max_curvature_ahead(self.path, self.s_table, proj.s, lookahead_m=22.0)
        if local_k > 0.035:
            self._in_ring = True

        v_cap = min(self.p("max_speed", 8.0), self.cfg.cruise_speed)
        mode = "TRACK"
        reason = "s13_roundabout"

        lead, gap, _ = self.find_lead_in_corridor(obs, max_ahead_m=35.0)
        if lead is not None and gap < 22.0:
            vf, mode = self.idm_follow_speed(obs, lead, gap, v_cap)
            v_cap = min(v_cap, vf)
            reason = f"s13_follow({gap:.1f}m)"

        # 仅在【尚未驶入环岛】且前方即将进岛时检查左前方绕岛车辆冲突，彻底避免入岛后误把旁车当冲突急停！
        if not self._in_ring and ahead_k > 0.03:
            circulating = [
                v for v in obs.vehicles
                if 0.5 <= v.forward <= 18.0 and 1.2 <= v.lateral <= 14.0 and v.speed > 0.6
            ]
            if self.cfg.algo_level == 3:
                conflict, stop_d = self.check_conflict_time_window(
                    obs, proj.s, circulating, max_scan_s=20.0, conflict_radius=3.5, ignore_same_dir=False
                )
                if conflict:
                    v_cap = min(v_cap, 1.8 if stop_d > 3.0 else 0.0)
                    reason = "s13_yield_circulating"
                    return self.track_path_cmd(obs, max_speed=v_cap, stop_dist=stop_d, mode="STOP", reason=reason)
            else:
                for v in circulating:
                    v_cap = min(v_cap, 2.2 if v.forward > 6.0 else 0.0)
                    reason = "s13_yield_circulating"
                    break

        exiting = self._in_ring and local_k < 0.025
        return self.track_path_cmd(obs, max_speed=v_cap, mode=mode, right_blinker=exiting, reason=reason)


if __name__ == "__main__":
    raise SystemExit(run_single_scenario(Scenario13Roundabout))
