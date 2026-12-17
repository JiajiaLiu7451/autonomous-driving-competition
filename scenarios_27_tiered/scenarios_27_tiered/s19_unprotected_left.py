"""场景 19：无保护左转（满分 210 = 200 基础分 + 10 平顺加分）

【扣分红线】红灯 0~3m 停线；绿灯左转必须让对向直行车，碰撞扣 5*v 分；压线扣 20 分。
【本题逻辑】两道关：1) 红灯车头停在 1.50m；2) 绿灯进入路口时外推对向直行车未来 4.3s 位置，有冲突先停等让行，空档安全左转！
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
from scenarios_27_tiered.common.geometry import dist, point_at_arc_length, wrap_pi
from scenarios_27_tiered.common.perception import FrameObservation


class Scenario19UnprotectedLeft(BaseScenario):
    SCENARIO_ID = "19"
    SCENARIO_NAME = "无保护左转"
    MAX_BASE_SCORE = 200
    KEYWORDS = ("19", "无保护左转")

    def __init__(self, topology, cfg=None) -> None:
        super().__init__(topology, cfg)
        self._entry_yaw: float | None = None

    def reset(self) -> None:
        super().reset()
        self._entry_yaw = None

    def _oncoming_conflict(self, obs: FrameObservation, ego_s: float) -> tuple[bool, float]:
        if self._entry_yaw is None or abs(wrap_pi(obs.ego.yaw - self._entry_yaw)) > math.radians(68.0):
            return False, 0.0
        oncoming_vehs = [
            v for v in obs.vehicles
            if abs(wrap_pi(v.yaw - self._entry_yaw)) >= math.radians(115.0)
            and dist(obs.ego.x, obs.ego.y, v.x, v.y) <= 45.0
            and v.forward >= -1.0
        ]
        if not oncoming_vehs:
            return False, 0.0

        if self.cfg.algo_level == 3:
            return self.check_conflict_time_window(
                obs, ego_s, oncoming_vehs, max_scan_s=24.0, conflict_radius=3.5,
                time_buffer=1.40, ignore_same_dir=False,
            )

        conflict_pts = [
            point_at_arc_length(self.path, self.s_table, min(self.s_table[-1], ego_s + ds))[:2]
            for ds in (4.0, 8.0, 12.0, 16.0, 20.0)
        ]
        for v in oncoming_vehs:
            d_ego = dist(obs.ego.x, obs.ego.y, v.x, v.y)
            for t in (0.0, 0.8, 1.6, 2.5, 3.5, 4.3):
                px, py = v.x + v.vx * t, v.y + v.vy * t
                if any(dist(px, py, cx, cy) < 3.6 for cx, cy in conflict_pts):
                    return True, max(0.0, min(4.0, d_ego * 0.25 - 1.2))
        return False, 0.0

    def step(self, msg: Any, obs: FrameObservation) -> PlanCmd:
        if not self.ensure_default_path(msg, obs):
            return PlanCmd(mode="HOLD", target_speed=0.0, reason="s19_no_path")
        if self._entry_yaw is None:
            self._entry_yaw = obs.ego.yaw

        proj = self.project_ego(obs)
        stop_dist = self.check_signal_stop_distance(obs, turn="left")
        lead, gap, _ = self.find_lead_in_corridor(obs, max_ahead_m=40.0)

        v_cap = min(self.p("max_speed", 7.6), self.cfg.cruise_speed)
        mode = "TRACK"
        reason = "s19_left_go"

        if lead is not None:
            v_lead = self.lead_along_speed(lead)
            if v_lead < 0.35 and gap < 22.0:
                lead_sd = max(0.0, gap - 3.0)
                stop_dist = lead_sd if stop_dist is None else min(stop_dist, lead_sd)
                reason = f"s19_queue({gap:.1f}m)"
            elif gap < 24.0:
                vf, mode = self.idm_follow_speed(obs, lead, gap, v_cap)
                v_cap = min(v_cap, vf)
                reason = f"s19_follow({gap:.1f}m)"

        if stop_dist is None:
            oncoming, yield_d = self._oncoming_conflict(obs, proj.s)
            if oncoming:
                stop_dist = yield_d
                v_cap = min(v_cap, 1.5 if yield_d > 1.5 else 0.0)
                mode = "STOP" if yield_d > 0.1 else "HOLD"
                reason = "s19_yield_oncoming"

        if stop_dist is not None and mode != "HOLD":
            if stop_dist <= 0.55 and obs.ego.speed < 0.16:
                mode, v_cap = "HOLD", 0.0
            else:
                mode = "STOP"

        return self.track_path_cmd(obs, max_speed=v_cap, stop_dist=stop_dist, mode=mode, left_blinker=True, reason=reason)


if __name__ == "__main__":
    raise SystemExit(run_single_scenario(Scenario19UnprotectedLeft))
