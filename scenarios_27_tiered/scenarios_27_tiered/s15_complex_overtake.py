"""场景 15：复杂路况超车（满分 210 = 200 基础分 + 10 平顺加分）

【扣分红线】严禁从右侧（低速车道）超车！压实线扣 20 分；碰撞扣 5*v 分。
【核心修复与升级】
  1. 严禁跨双黄线/实线兜底：已在最左道时 `get_left_high_speed_lane` 返回 None，绝不左移 3.5m 逆行，自动转为 IDM 安全跟驰；
  2. RSS 动态制动安全间隙 + Frenet 五次多项式轨迹束（根除实车日志 174142.csv 高速 15.3m/s 并回目标道追尾故障）；
  3. 终点车道匹配强制加同向航向约束 `obs.ego.yaw`，杜绝误匹配对向车道；跟车接入 IDM 自动解锁紧急减速度。
"""

from __future__ import annotations

import math
import os
import sys
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scenarios_27_tiered.algorithms.lane_change import (
    build_lane_change_path,
    check_rss_lane_change_gap,
    plan_frenet_lane_change_bundle,
)
from scenarios_27_tiered.common.base_scenario import BaseScenario, run_single_scenario
from scenarios_27_tiered.common.controller import PlanCmd
from scenarios_27_tiered.common.geometry import Point2D, cumulative_arc_lengths, dist, project_onto_path
from scenarios_27_tiered.common.perception import FrameObservation


class Scenario15ComplexOvertake(BaseScenario):
    SCENARIO_ID = "15"
    SCENARIO_NAME = "复杂路况超车"
    MAX_BASE_SCORE = 200
    KEYWORDS = ("15", "复杂路况超车", "复杂超车")

    def __init__(self, topology, cfg=None) -> None:
        super().__init__(topology, cfg)
        self._cooldown = 0.0
        self._returning_to_goal = False
        self._lc_v_cap: float | None = None

    def reset(self) -> None:
        super().reset()
        self._cooldown = 0.0
        self._returning_to_goal = False
        self._lc_v_cap = None

    def _lane_free(self, obs: FrameObservation, lane_pts: list[Point2D], min_back: float = -11.0, min_fwd: float = 28.0) -> bool:
        if self.cfg.lane_change_level == "L3":
            return check_rss_lane_change_gap(obs.ego, lane_pts, obs.vehicles)
        # L1/L2 也按当前车速制动距离动态放大前向净距，防止高速切入慢车后方必撞区
        dyn_fwd = max(min_fwd, (obs.ego.speed ** 2) / 5.2 + 10.0)
        s_tab = cumulative_arc_lengths(lane_pts)
        ego_p = project_onto_path(lane_pts, s_tab, obs.ego.x, obs.ego.y, 0, 0, len(lane_pts))
        for v in obs.vehicles:
            vp = project_onto_path(lane_pts, s_tab, v.x, v.y, 0, 0, len(lane_pts))
            if abs(vp.lat_err) <= 1.85 and min_back <= (vp.s - ego_p.s) <= dyn_fwd:
                return False
        return True

    def _left_lane_pts(self, obs: FrameObservation) -> list[Point2D]:
        rec = self.topology.get_left_high_speed_lane(obs.ego.x, obs.ego.y, obs.ego.yaw)
        if rec is not None:
            return self.topology.stitch_lane_chain(rec)
        # 【安全红线】高精地图已加载但无可用左邻同向道（已在最左道或左侧为实线/双黄线），严禁左移 3.5m 压实线！
        if len(self.topology.lanes) > 0 or self.topology.is_left_line_forbidden(obs.ego.x, obs.ego.y, obs.ego.yaw):
            return []
        shifted: list[Point2D] = []
        for i in range(len(self.path)):
            j = min(i + 1, len(self.path) - 1)
            k = max(0, j - 1)
            yaw = math.atan2(self.path[j][1] - self.path[k][1], self.path[j][0] - self.path[k][0])
            shifted.append((self.path[i][0] - math.sin(yaw) * 3.5, self.path[i][1] + math.cos(yaw) * 3.5))
        return shifted

    def step(self, msg: Any, obs: FrameObservation) -> PlanCmd:
        if not self.ensure_default_path(msg, obs):
            return PlanCmd(mode="HOLD", target_speed=0.0, reason="s15_no_path")

        self._cooldown = max(0.0, self._cooldown - obs.dt)
        if self._cooldown <= 0.0:
            self._lc_v_cap = None

        lead, gap, _ = self.find_lead_in_corridor(obs, max_ahead_m=48.0)
        left_sig = right_sig = False
        reason = "s15_cruise"

        # 1) 前方遇慢车：仅向左侧合法高速道寻找超车轨迹
        if lead is not None and gap < 32.0 and self.lead_along_speed(lead) < self.cfg.cruise_speed - 1.2 and self._cooldown <= 0.0:
            cand_left = self._left_lane_pts(obs)
            if len(cand_left) >= 2:
                if self.cfg.lane_change_level == "L3":
                    best_path, v_rec = plan_frenet_lane_change_bundle(
                        obs.ego, cand_left, obs.vehicles, level="L3", nominal_len=24.0, a_lat_max=self.cfg.a_lat_max
                    )
                    if best_path is not None:
                        self.set_path(best_path)
                        self._lc_v_cap = v_rec
                        self._cooldown = 3.0
                        self._returning_to_goal = False
                        left_sig = True
                        reason = "s15_left_overtake"
                elif self._lane_free(obs, cand_left):
                    self.set_path(
                        build_lane_change_path(
                            obs.ego.x, obs.ego.y, cand_left, level=self.cfg.lane_change_level,
                            transition_len=24.0, ego_yaw=obs.ego.yaw, ego_speed=obs.ego.speed,
                        )
                    )
                    self._cooldown = 3.2
                    self._returning_to_goal = False
                    left_sig = True
                    reason = "s15_left_overtake"

        # 2) 靠近终点 (<=65m) 且当前不在终点所在车道：确认目标道满足 RSS 安全制动间隙后再平滑并回
        end_d = dist(obs.ego.x, obs.ego.y, *obs.end_point) if obs.end_point is not None else 999.0
        if (
            obs.end_point is not None
            and self._cooldown <= 0.0
            and not self._returning_to_goal
            and end_d <= 65.0
        ):
            ep_proj = project_onto_path(self.path, self.s_table, obs.end_point[0], obs.end_point[1], 0, 0, len(self.path))
            if abs(ep_proj.lat_err) > 1.5:
                goal_lane = self.topology.find_nearest_lane(obs.end_point[0], obs.end_point[1], obs.ego.yaw)
                if goal_lane is None:
                    goal_lane = self.topology.find_nearest_lane(obs.end_point[0], obs.end_point[1], None)
                goal_pts = (
                    self.topology.stitch_lane_chain(goal_lane, goal_pt=obs.end_point)
                    if goal_lane is not None
                    else self.topology.build_primary_path(
                        msg, obs.ego.x, obs.ego.y, obs.ego.yaw, obs.end_point, True, 22.0,
                        lane_change_level=self.cfg.lane_change_level, ego_speed=obs.ego.speed,
                    )
                )
                if len(goal_pts) >= 2:
                    if self.cfg.lane_change_level == "L3":
                        best_back, v_rec = plan_frenet_lane_change_bundle(
                            obs.ego, goal_pts, obs.vehicles, level="L3", nominal_len=20.0,
                            max_avail_s=max(10.0, end_d - 3.0), a_lat_max=self.cfg.a_lat_max,
                        )
                        if best_back is not None:
                            self.set_path(best_back)
                            self._lc_v_cap = v_rec
                            self._returning_to_goal = True
                            self._cooldown = 2.8
                            right_sig = ep_proj.lat_err < 0.0
                            left_sig = ep_proj.lat_err > 0.0
                            reason = "s15_merge_goal_lane"
                    elif self._lane_free(obs, goal_pts, min_back=-9.0, min_fwd=24.0):
                        self.set_path(
                            build_lane_change_path(
                                obs.ego.x, obs.ego.y, goal_pts, level=self.cfg.lane_change_level,
                                transition_len=20.0, ego_yaw=obs.ego.yaw, ego_speed=obs.ego.speed,
                            )
                        )
                        self._returning_to_goal = True
                        self._cooldown = 3.0
                        right_sig = ep_proj.lat_err < 0.0
                        left_sig = ep_proj.lat_err > 0.0
                        reason = "s15_merge_goal_lane"

                # 若已逼近终点 (<=42m) 但目标道因慢车阻塞暂时无法安全切入，主动温和减速匹配目标道空档，防高速硬切或漏过终点
                if not self._returning_to_goal and end_d <= 42.0:
                    right_sig = ep_proj.lat_err < 0.0
                    left_sig = ep_proj.lat_err > 0.0
                    self._lc_v_cap = min(self._lc_v_cap or 99.0, max(3.5, end_d * 0.22))
                    reason = "s15_slow_for_goal_gap"

        lead_now, gap_now, _ = self.find_lead_in_corridor(obs, max_ahead_m=48.0)
        v_cap = min(self.p("max_speed", 11.2), self.cfg.cruise_speed)
        if self._lc_v_cap is not None:
            v_cap = min(v_cap, self._lc_v_cap)

        mode = "TRACK"
        if lead_now is not None and gap_now < 30.0:
            vf, mode = self.idm_follow_speed(obs, lead_now, gap_now, v_cap)
            v_cap = min(v_cap, vf)
            reason = f"s15_follow({gap_now:.1f}m)"

        return self.track_path_cmd(obs, max_speed=v_cap, mode=mode, left_blinker=left_sig, right_blinker=right_sig, reason=reason)


if __name__ == "__main__":
    raise SystemExit(run_single_scenario(Scenario15ComplexOvertake))
