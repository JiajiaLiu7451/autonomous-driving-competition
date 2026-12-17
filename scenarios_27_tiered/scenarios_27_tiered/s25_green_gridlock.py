"""场景 25：绿灯禁行（满分 210 = 200 基础分 + 10 平顺加分）

【核心重罚红线】绿灯时前方路口/出口道堵车，若冲入路口造成阻塞重扣 20 * v 分！红灯须停在停止线前 0~3m 内！
【本题逻辑】一石二鸟等待法：只要车头未过线且前方出口堵车（或绿灯剩余 < 4.2s），统一停在停止线前 1.50m 等！
            就算等的过程中变了红灯，车也早已稳稳停在 0~3m 合规区，等前车散去再丝滑过路口！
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


class Scenario25GreenGridlock(BaseScenario):
    SCENARIO_ID = "25"
    SCENARIO_NAME = "绿灯禁行"
    MAX_BASE_SCORE = 200
    KEYWORDS = ("25", "绿灯禁行")

    def _is_congested(self, obs: FrameObservation, ego_s: float) -> bool:
        front_to_sl = obs.light.front_to_stop_line if obs.light.valid else obs.front_to_stop_line
        sl_s = ego_s + 0.5 * obs.ego.length + (front_to_sl or 0.0)
        min_exit_tail_s = float("inf")
        for v in obs.vehicles:
            if v.forward < 0.5 or v.forward > 68.0:
                continue
            vp = project_onto_path(self.path, self.s_table, v.x, v.y, 0, 0, len(self.path))
            v_along = self.lead_along_speed(v)
            # 1) 路口内部 [sl_s, sl_s + 26m] 有滞留慢车
            if sl_s <= vp.s <= sl_s + 26.0 and abs(vp.lat_err) <= 8.5 and v.speed < 0.9:
                return True
            # 2) 对岸出口车道 [sl_s - 2m, sl_s + 50m] 有排队慢车，检查剩余容纳净长是否够停下整辆自车
            if sl_s - 2.0 <= vp.s <= sl_s + 50.0 and abs(vp.lat_err) <= 3.6 and v_along < 2.0:
                tail_s = vp.s - 0.5 * v.length
                min_exit_tail_s = min(min_exit_tail_s, tail_s)
                if tail_s <= sl_s + 26.0 + obs.ego.length + 2.5:
                    return True
                return True
        return False

    def step(self, msg: Any, obs: FrameObservation) -> PlanCmd:
        if not self.ensure_default_path(msg, obs):
            return PlanCmd(mode="HOLD", target_speed=0.0, reason="s25_no_path")

        proj = self.project_ego(obs)
        front_d = obs.light.front_to_stop_line if obs.light.valid else obs.front_to_stop_line
        stop_dist = self.check_signal_stop_distance(obs, turn="straight")
        reason = "s25_clear_pass"

        if front_d is not None and -0.3 <= front_d <= 48.0:
            congested = self._is_congested(obs, proj.s)
            low_green = obs.light.valid and obs.light.straight == 2 and obs.light.straight_remain < 4.2
            if congested or low_green:
                gd = max(0.0, front_d - self.cfg.red_light_stop_front_gap)
                stop_dist = gd if stop_dist is None else min(stop_dist, gd)
                reason = "s25_hold_gridlock" if congested else "s25_wait_next_green"

        v_cap = min(self.p("max_speed", 9.0), self.cfg.cruise_speed)
        mode = "TRACK"
        lead, gap, _ = self.find_lead_in_corridor(obs, max_ahead_m=62.0)
        stop_trigger_gap = max(24.0, (obs.ego.speed ** 2) / 4.2 + 9.0)
        if lead is not None and gap < stop_trigger_gap:
            if self.lead_along_speed(lead) < 0.35:
                lead_sd = max(0.0, gap - 3.2)
                stop_dist = lead_sd if stop_dist is None else min(stop_dist, lead_sd)
            else:
                vf, mode = self.idm_follow_speed(obs, lead, gap, v_cap)
                v_cap = min(v_cap, vf)

        if stop_dist is not None:
            if stop_dist <= 0.55 and obs.ego.speed < 0.16:
                mode, v_cap = "HOLD", 0.0
            else:
                mode = "STOP"
        return self.track_path_cmd(obs, max_speed=v_cap, stop_dist=stop_dist, mode=mode, reason=reason)


if __name__ == "__main__":
    raise SystemExit(run_single_scenario(Scenario25GreenGridlock))
