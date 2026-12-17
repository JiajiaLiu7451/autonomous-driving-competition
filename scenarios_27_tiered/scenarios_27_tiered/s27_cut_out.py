"""场景 27：车辆切出（满分 110 = 100 基础分 + 10 平顺加分）

【扣分红线】必须切出到右侧支路终点（走原主路不算完成）；压实线扣 20 分。
【本题逻辑】前段遇实线先走主路，到达分流虚线口打右转向灯按当前等级（L1/L2/L3）平滑切出至支路终点！
"""

from __future__ import annotations

import os
import sys
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scenarios_27_tiered.algorithms.lane_change import plan_frenet_lane_change_bundle
from scenarios_27_tiered.common.base_scenario import BaseScenario, run_single_scenario
from scenarios_27_tiered.common.controller import PlanCmd
from scenarios_27_tiered.common.geometry import clamp, dist
from scenarios_27_tiered.common.map_topology import FORBIDDEN_LINES
from scenarios_27_tiered.common.perception import FrameObservation


class Scenario27CutOut(BaseScenario):
    SCENARIO_ID = "27"
    SCENARIO_NAME = "车辆切出"
    MAX_BASE_SCORE = 100
    KEYWORDS = ("27", "车辆切出", "切出")

    def __init__(self, topology, cfg=None) -> None:
        super().__init__(topology, cfg)
        self._cut_locked = False
        self._cut_v_cap: float | None = None

    def reset(self) -> None:
        super().reset()
        self._cut_locked = False
        self._cut_v_cap = None

    def _right_gap_clear(self, obs: FrameObservation) -> bool:
        return not any(-5.2 <= v.lateral <= -1.2 and -10.0 <= v.forward <= 15.0 for v in obs.vehicles)

    def step(self, msg: Any, obs: FrameObservation) -> PlanCmd:
        end_d = dist(obs.ego.x, obs.ego.y, *obs.end_point) if obs.end_point is not None else 999.0
        if not self._cut_locked:
            base = self.topology.build_primary_path(
                msg, obs.ego.x, obs.ego.y, obs.ego.yaw, obs.end_point, False,
                lane_change_level=self.cfg.lane_change_level, ego_speed=obs.ego.speed,
            )
            route_ok = self.topology.path_passes_point(base, obs.end_point, tol=1.8)
            if route_ok:
                self.set_path(base)
                self._cut_locked = True
            else:
                cur_lane = self.topology.find_nearest_lane(obs.ego.x, obs.ego.y, obs.ego.yaw)
                right_blocked = (
                    (
                        cur_lane is not None
                        and cur_lane.right_line_type in FORBIDDEN_LINES
                        and obs.end_point is not None
                        and end_d > 50.0
                    )
                    or (not self._right_gap_clear(obs) and end_d > 24.0)
                )
                if right_blocked:
                    pts = self.topology.stitch_lane_chain(cur_lane) if cur_lane is not None else base
                    if len(pts) >= 2:
                        self.set_path(pts)
                    return self.track_path_cmd(obs, max_speed=7.8, right_blinker=True, reason="s27_wait_opening")

                planned: list[tuple[float, float]] = []
                if self.cfg.lane_change_level == "L3" and obs.end_point is not None:
                    exit_lane = self.topology.find_nearest_lane(obs.end_point[0], obs.end_point[1], obs.ego.yaw)
                    if exit_lane is not None:
                        exit_chain = self.topology.stitch_lane_chain(exit_lane, goal_pt=obs.end_point)
                        cand, v_rec = plan_frenet_lane_change_bundle(
                            obs.ego, exit_chain, obs.vehicles, level="L3", nominal_len=22.0,
                            max_avail_s=max(8.0, end_d - 3.5), a_lat_max=self.cfg.a_lat_max,
                        )
                        if cand is not None:
                            planned = cand
                            self._cut_v_cap = v_rec

                if not planned:
                    trans_len = clamp(end_d - 3.5, 8.0, 22.0) if obs.end_point is not None else 22.0
                    planned = self.topology.build_primary_path(
                        msg, obs.ego.x, obs.ego.y, obs.ego.yaw, obs.end_point, True, trans_len,
                        lane_change_level=self.cfg.lane_change_level, ego_speed=obs.ego.speed,
                    )
                if len(planned) >= 2:
                    self.set_path(planned)
                    self._cut_locked = True

        if len(self.path) < 2:
            return PlanCmd(mode="HOLD", target_speed=0.0, reason="s27_no_path")

        v_cap = min(self.p("max_speed", self.cfg.cruise_speed), self.cfg.cruise_speed)
        if self._cut_v_cap is not None and end_d > 6.0:
            v_cap = min(v_cap, self._cut_v_cap)
        mode = "TRACK"
        lead, gap, _ = self.find_lead_in_corridor(obs, max_ahead_m=38.0)
        if lead is not None and gap < 22.0:
            vf, mode = self.idm_follow_speed(obs, lead, gap, v_cap)
            v_cap = min(v_cap, vf)
        return self.track_path_cmd(obs, max_speed=v_cap, mode=mode, right_blinker=True, reason="s27_cut_out")


if __name__ == "__main__":
    raise SystemExit(run_single_scenario(Scenario27CutOut))
