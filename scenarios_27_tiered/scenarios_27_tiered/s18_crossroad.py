"""场景 18：十字路口通行（满分 210 = 200 基础分 + 10 平顺加分）

【扣分红线】闯红灯扣 5*v；红灯进入停止线 10m 区必须停在车头距线 0~3m 内（否则扣 20 分！）。
【本题逻辑】自动识别直行/左转/右转灯 -> 红灯瞄准车头距停止线 1.50m 停稳（若有排队前车则停前车后 3m）。
【现场调参】改 `tuning_panel.py` 里的 `red_light_stop_gap`（默认 1.50m，正好在 0~3m 正中间）。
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
from scenarios_27_tiered.common.perception import FrameObservation


class Scenario18Crossroad(BaseScenario):
    SCENARIO_ID = "18"
    SCENARIO_NAME = "十字路口通行"
    MAX_BASE_SCORE = 200
    KEYWORDS = ("18", "十字路口通行", "十字路口")

    def __init__(self, topology, cfg=None) -> None:
        super().__init__(topology, cfg)
        self._turn_dir: str | None = None

    def reset(self) -> None:
        super().reset()
        self._turn_dir = None

    def _infer_turn(self, obs: FrameObservation) -> str:
        if self._turn_dir is not None:
            return self._turn_dir
        if obs.end_point is None:
            self._turn_dir = "straight"
        else:
            dx, dy = obs.end_point[0] - obs.ego.x, obs.end_point[1] - obs.ego.y
            lat = -dx * math.sin(obs.ego.yaw) + dy * math.cos(obs.ego.yaw)
            self._turn_dir = "left" if lat > 12.0 else ("right" if lat < -12.0 else "straight")
        return self._turn_dir

    def step(self, msg: Any, obs: FrameObservation) -> PlanCmd:
        if not self.ensure_default_path(msg, obs):
            return PlanCmd(mode="HOLD", target_speed=0.0, reason="s18_no_path")

        turn = self._infer_turn(obs)
        stop_dist = self.check_signal_stop_distance(obs, turn=turn)
        lead, gap, _ = self.find_lead_in_corridor(obs, max_ahead_m=45.0)
        v_cap = min(self.p("max_speed", 9.2), self.cfg.cruise_speed)
        mode = "TRACK"
        reason = f"s18_green_{turn}"

        if lead is not None:
            v_lead = self.lead_along_speed(lead)
            if v_lead < 0.35 and gap < 22.0:
                lead_sd = max(0.0, gap - 3.0)
                stop_dist = lead_sd if stop_dist is None else min(stop_dist, lead_sd)
                reason = f"s18_queue({gap:.1f}m)"
            elif gap < 26.0:
                vf, mode = self.idm_follow_speed(obs, lead, gap, v_cap)
                v_cap = min(v_cap, vf)
                reason = f"s18_follow({gap:.1f}m)"

        if stop_dist is not None:
            # 统一红灯/排队停稳锁存窗口 (<=0.45m 且车速 <0.16m/s 直接锁 HOLD，消除停止线前反复蠕行)
            if stop_dist <= 0.45 and obs.ego.speed < 0.16:
                mode, v_cap = "HOLD", 0.0
                reason = f"s18_red_hold(d={obs.light.front_to_stop_line or 0.0:.2f}m)"
            else:
                mode = "STOP"

        return self.track_path_cmd(
            obs, max_speed=v_cap, stop_dist=stop_dist, mode=mode,
            left_blinker=(turn == "left"), right_blinker=(turn == "right"), reason=reason,
        )


if __name__ == "__main__":
    raise SystemExit(run_single_scenario(Scenario18Crossroad))
