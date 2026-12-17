"""场景 26：车辆汇入（满分 110 = 100 基础分 + 10 平顺加分）

【扣分红线】从匝道汇入主路终点；压导流实线扣 20 分；碰主路车扣 5*v 分。
【核心修复与升级】
  1. 告别“首帧焊死汇入线、有车并排仍硬切”：加速车道内先保持本道，按 RSS 动态间隙与速度匹配等待主路快车让出空档，
     确认间隙安全（且左侧已过导流实线）后再生成 Frenet 五次多项式平滑汇入主路！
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
from scenarios_27_tiered.common.perception import FrameObservation


class Scenario26MergeIn(BaseScenario):
    SCENARIO_ID = "26"
    SCENARIO_NAME = "车辆汇入"
    MAX_BASE_SCORE = 100
    KEYWORDS = ("26", "车辆汇入", "汇入")

    def __init__(self, topology, cfg=None) -> None:
        super().__init__(topology, cfg)
        self._merge_locked: bool = False
        self._merge_v_cap: float | None = None

    def reset(self) -> None:
        super().reset()
        self._merge_locked = False
        self._merge_v_cap = None

    def _mainline_blocker(self, obs: FrameObservation):
        for v in obs.vehicles:
            if 1.1 <= v.lateral <= 5.2 and -12.0 <= v.forward <= 15.0:
                if abs(v.forward) < 8.5 or (v.forward < 0.0 and (v.speed - obs.ego.speed) > 1.2):
                    return v
        return None

    def step(self, msg: Any, obs: FrameObservation) -> PlanCmd:
        end_d = dist(obs.ego.x, obs.ego.y, *obs.end_point) if obs.end_point is not None else 999.0
        v_cap = min(self.p("max_speed", 9.5), self.cfg.cruise_speed)

        if not self._merge_locked:
            left_solid = self.topology.is_left_line_forbidden(obs.ego.x, obs.ego.y, obs.ego.yaw) and end_d > 42.0
            blocker = self._mainline_blocker(obs)
            can_merge = (not left_solid) and (blocker is None)
            planned: list[tuple[float, float]] = []

            if can_merge and self.cfg.lane_change_level == "L3" and obs.end_point is not None:
                target_lane = self.topology.find_nearest_lane(obs.end_point[0], obs.end_point[1], obs.ego.yaw)
                if target_lane is not None:
                    main_chain = self.topology.stitch_lane_chain(target_lane, goal_pt=obs.end_point)
                    cand, v_rec = plan_frenet_lane_change_bundle(
                        obs.ego,
                        main_chain,
                        obs.vehicles,
                        level="L3",
                        nominal_len=26.0,
                        max_avail_s=max(10.0, end_d - 3.5),
                        a_lat_max=self.cfg.a_lat_max,
                    )
                    if cand is not None:
                        planned = cand
                        self._merge_v_cap = v_rec
                    elif end_d > 26.0:
                        can_merge = False

            if can_merge:
                if not planned:
                    t_len = clamp(end_d - 3.5, 10.0, 26.0) if obs.end_point is not None else 26.0
                    planned = self.topology.build_primary_path(
                        msg, obs.ego.x, obs.ego.y, obs.ego.yaw, obs.end_point,
                        require_endpoint_lane=True, transition_len=t_len,
                        lane_change_level=self.cfg.lane_change_level, ego_speed=obs.ego.speed,
                    )
                if len(planned) >= 2:
                    self.set_path(planned)
                    self._merge_locked = True
            else:
                # 间隙未就绪或仍在导流实线段：保持在当前匝道内做速度匹配等待主路车驶过
                cur_lane = self.topology.find_nearest_lane(obs.ego.x, obs.ego.y, obs.ego.yaw)
                ramp_pts = (
                    self.topology.stitch_lane_chain(cur_lane)
                    if cur_lane is not None
                    else self.topology.build_primary_path(msg, obs.ego.x, obs.ego.y, obs.ego.yaw, obs.end_point, False)
                )
                if len(ramp_pts) >= 2:
                    self.set_path(ramp_pts)
                wait_v = max(2.8, blocker.speed * 0.70) if blocker is not None else min(v_cap, 7.2)
                return self.track_path_cmd(
                    obs, max_speed=min(v_cap, wait_v), left_blinker=True, reason="s26_match_mainline_gap"
                )

        if len(self.path) < 2:
            return PlanCmd(mode="HOLD", target_speed=0.0, reason="s26_no_path")

        if self._merge_v_cap is not None and end_d > 8.0:
            v_cap = min(v_cap, self._merge_v_cap)

        mode = "TRACK"
        reason = "s26_merge_in"
        blocker_now = self._mainline_blocker(obs)
        if blocker_now is not None:
            v_cap = min(v_cap, max(2.5, blocker_now.speed * 0.68))
            reason = "s26_yield_mainline"

        lead, gap, _ = self.find_lead_in_corridor(obs, max_ahead_m=38.0)
        if lead is not None and gap < 22.0:
            vf, mode = self.idm_follow_speed(obs, lead, gap, v_cap)
            v_cap = min(v_cap, vf)
            reason = f"s26_follow({gap:.1f}m)"

        return self.track_path_cmd(obs, max_speed=v_cap, mode=mode, left_blinker=True, reason=reason)


if __name__ == "__main__":
    raise SystemExit(run_single_scenario(Scenario26MergeIn))
