"""场景 11：车辆变道（满分 110 = 100 基础分 + 10 平顺加分）

【扣分红线】走原车道到终点不算完成；压实线扣 20 分！
【本题逻辑】先检查分隔线是虚线且目标侧盲区无并排车 -> 再按当前等级（L1线性 / L2余弦 / L3五次多项式）平滑换道。
【现场调参】改 `SCENE_OVERRIDES["11"]["max_speed"]` 或升级 `LANE_CHANGE_LEVEL` 对比换道平顺度。
"""

from __future__ import annotations

import math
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


class Scenario11LaneChange(BaseScenario):
    SCENARIO_ID = "11"
    SCENARIO_NAME = "车辆变道"
    MAX_BASE_SCORE = 100
    KEYWORDS = ("11", "车辆变道", "变道")

    def __init__(self, topology, cfg=None) -> None:
        super().__init__(topology, cfg)
        self._changed_locked = False
        self._change_left = False
        self._waited_for_gap = False
        self._lc_speed_cap: float | None = None

    def reset(self) -> None:
        super().reset()
        self._changed_locked = False
        self._change_left = False
        self._waited_for_gap = False
        self._lc_speed_cap = None

    def _side_gap_clear(self, obs: FrameObservation) -> bool:
        if obs.end_point is not None:
            dx, dy = obs.end_point[0] - obs.ego.x, obs.end_point[1] - obs.ego.y
            self._change_left = (-dx * math.sin(obs.ego.yaw) + dy * math.cos(obs.ego.yaw)) >= 0.0
        for v in obs.vehicles:
            same_side = (v.lateral > 1.2) if self._change_left else (v.lateral < -1.2)
            if same_side and abs(v.lateral) < 5.0:
                rel_v = v.speed - obs.ego.speed
                back_req = -10.0 - max(0.0, rel_v * 2.2)
                fwd_req = 14.0 + max(0.0, -rel_v * 2.0)
                if back_req <= v.forward <= fwd_req:
                    return False
        return True

    def _can_cross(self, obs: FrameObservation) -> bool:
        if obs.end_point is None:
            return True
        cur_lane = self.topology.find_nearest_lane(obs.ego.x, obs.ego.y, obs.ego.yaw)
        if cur_lane is not None:
            dx, dy = obs.end_point[0] - obs.ego.x, obs.end_point[1] - obs.ego.y
            self._change_left = (-dx * math.sin(obs.ego.yaw) + dy * math.cos(obs.ego.yaw)) >= 0.0
            line_t = cur_lane.left_line_type if self._change_left else cur_lane.right_line_type
            if line_t in FORBIDDEN_LINES and dist(obs.ego.x, obs.ego.y, obs.end_point[0], obs.end_point[1]) > 45.0:
                return False
        return self._side_gap_clear(obs)

    def step(self, msg: Any, obs: FrameObservation) -> PlanCmd:
        end_d = dist(obs.ego.x, obs.ego.y, *obs.end_point) if obs.end_point is not None else 999.0
        if not self._changed_locked:
            base = self.topology.build_primary_path(
                msg, obs.ego.x, obs.ego.y, obs.ego.yaw, obs.end_point, False,
                lane_change_level=self.cfg.lane_change_level, ego_speed=obs.ego.speed,
            )
            route_ok = self.topology.path_passes_point(base, obs.end_point, tol=1.8)
            can_go = self._side_gap_clear(obs) if route_ok else self._can_cross(obs)
            planned: list[tuple[float, float]] = []

            if can_go:
                if self.cfg.lane_change_level == "L3" and obs.end_point is not None and (not route_ok or self._waited_for_gap):
                    target_lane = self.topology.find_nearest_lane(obs.end_point[0], obs.end_point[1], obs.ego.yaw)
                    if target_lane is not None:
                        target_chain = self.topology.stitch_lane_chain(target_lane, goal_pt=obs.end_point)
                        cand, v_rec = plan_frenet_lane_change_bundle(
                            obs.ego,
                            target_chain,
                            obs.vehicles,
                            level="L3",
                            nominal_len=24.0,
                            max_avail_s=max(8.0, end_d - 3.5),
                            a_lat_max=self.cfg.a_lat_max,
                        )
                        if cand is not None:
                            planned = cand
                            self._lc_speed_cap = v_rec
                        else:
                            can_go = False

                if can_go and not planned:
                    trans_len = clamp(end_d - 3.5, 8.0, 26.0) if obs.end_point is not None else 26.0
                    planned = (
                        self.topology.build_primary_path(
                            msg,
                            obs.ego.x,
                            obs.ego.y,
                            obs.ego.yaw,
                            obs.end_point,
                            True,
                            trans_len,
                            lane_change_level=self.cfg.lane_change_level,
                            ego_speed=obs.ego.speed,
                        )
                        if (not route_ok or self._waited_for_gap)
                        else base
                    )

            if can_go and len(planned) >= 2:
                self.set_path(planned)
                self._changed_locked = True
            else:
                self._waited_for_gap = True
                cur = self.topology.find_nearest_lane(obs.ego.x, obs.ego.y, obs.ego.yaw)
                pts = self.topology.stitch_lane_chain(cur) if cur is not None else base
                if len(pts) >= 2:
                    self.set_path(pts)
                wait_v = clamp((end_d - 16.0) * 0.22, 2.5, 6.5) if end_d < 45.0 else 7.5
                return self.track_path_cmd(
                    obs,
                    max_speed=wait_v,
                    left_blinker=self._change_left,
                    right_blinker=not self._change_left,
                    reason="s11_wait_dash_gap",
                )

        if len(self.path) < 2:
            return PlanCmd(mode="HOLD", target_speed=0.0, reason="s11_no_path")

        v_cap = min(self.p("max_speed", self.cfg.cruise_speed), self.cfg.cruise_speed)
        if self._lc_speed_cap is not None and end_d > 6.0:
            v_cap = min(v_cap, self._lc_speed_cap)
        if self._waited_for_gap and end_d < 32.0:
            v_cap = min(v_cap, 8.5)

        mode = "TRACK"
        lead, gap, _ = self.find_lead_in_corridor(obs, max_ahead_m=38.0)
        if lead is not None and gap < 22.0:
            vf, mode = self.idm_follow_speed(obs, lead, gap, v_cap)
            v_cap = min(v_cap, vf)

        return self.track_path_cmd(
            obs,
            max_speed=v_cap,
            mode=mode,
            left_blinker=self._change_left,
            right_blinker=not self._change_left,
            reason="s11_lane_change",
        )


if __name__ == "__main__":
    raise SystemExit(run_single_scenario(Scenario11LaneChange))
