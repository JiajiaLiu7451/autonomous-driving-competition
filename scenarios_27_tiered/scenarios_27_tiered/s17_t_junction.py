"""场景 17：丁字路口通行（满分 210 = 200 基础分 + 10 平顺加分）

【扣分红线】无信号灯有横向来车，碰撞扣 5*v 分；压线扣 20 分。
【核心修复与升级】
  1. 严格区分同向本道前车（交由 IDM 跟驰）与横向冲突来车（根除把本道前车误判为横向冲突原地急停的漏洞）；
  2. L3 采用冲突区时空占用窗口 `[t_in, t_out]` 判断，有时间重叠则定点停在停止线/冲突入口前，无重叠平顺通行。
"""

from __future__ import annotations

import math
import os
import sys
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scenarios_27_tiered.algorithms.curve_speed import max_curvature_ahead
from scenarios_27_tiered.common.base_scenario import BaseScenario, run_single_scenario
from scenarios_27_tiered.common.controller import PlanCmd
from scenarios_27_tiered.common.geometry import dist, point_at_arc_length, wrap_pi
from scenarios_27_tiered.common.perception import FrameObservation


class Scenario17TJunction(BaseScenario):
    SCENARIO_ID = "17"
    SCENARIO_NAME = "丁字路口通行"
    MAX_BASE_SCORE = 200
    KEYWORDS = ("17", "丁字路口通行", "丁字路口")

    def _detect_crossing_conflict(self, obs: FrameObservation, ego_s: float) -> tuple[bool, float]:
        if self.cfg.algo_level == 3:
            return self.check_conflict_time_window(
                obs, ego_s, obs.all_obstacles, max_scan_s=26.0, conflict_radius=3.4, ignore_same_dir=True
            )

        future_pts = [
            point_at_arc_length(self.path, self.s_table, min(self.s_table[-1], ego_s + ds))[:2]
            for ds in (4.0, 8.0, 12.0, 16.0, 20.0, 24.0)
        ]
        stop_d = obs.front_to_stop_line if (obs.front_to_stop_line is not None and obs.front_to_stop_line > 0.0) else 3.5

        for v in obs.all_obstacles:
            d_now = dist(obs.ego.x, obs.ego.y, v.x, v.y)
            if d_now > 36.0 or v.forward < -3.0:
                continue
            # 过滤同向本道前车与路侧静止物
            if abs(wrap_pi(v.yaw - obs.ego.yaw)) < math.radians(38.0) and abs(v.lateral) < 2.2:
                continue
            if v.speed < 0.25 and abs(v.lateral) > 2.2:
                continue
            for t in (0.0, 0.8, 1.6, 2.4, 3.4):
                px, py = v.x + v.vx * t, v.y + v.vy * t
                if any(dist(px, py, gx, gy) < 3.4 for gx, gy in future_pts):
                    return True, max(0.0, min(stop_d - 1.0, d_now - 6.0))
        return False, 0.0

    def step(self, msg: Any, obs: FrameObservation) -> PlanCmd:
        if not self.ensure_default_path(msg, obs, require_endpoint_lane=True, transition_len=18.0):
            return PlanCmd(mode="HOLD", target_speed=0.0, reason="s17_no_path")

        proj = self.project_ego(obs)
        ahead_k, _ = max_curvature_ahead(self.path, self.s_table, proj.s, lookahead_m=24.0)
        near_junc = ahead_k > 0.03 or (obs.front_to_stop_line is not None and -2.0 <= obs.front_to_stop_line <= 22.0)

        v_cap = 5.4 if near_junc else min(self.p("max_speed", 9.2), self.cfg.cruise_speed)
        mode = "TRACK"
        reason = "s17_pass"
        stop_dist: float | None = None

        lead, gap, _ = self.find_lead_in_corridor(obs, max_ahead_m=38.0)
        if lead is not None and gap < 24.0:
            vf, mode = self.idm_follow_speed(obs, lead, gap, v_cap)
            v_cap = min(v_cap, vf)
            reason = f"s17_follow({gap:.1f}m)"

        conflict, yield_d = self._detect_crossing_conflict(obs, proj.s)
        if conflict:
            stop_dist = yield_d
            v_cap = min(v_cap, 2.0 if yield_d > 3.0 else 0.0)
            mode = "HOLD" if (yield_d <= 0.45 and obs.ego.speed < 0.16) else "STOP"
            reason = "s17_yield_cross"

        ep_lat = 0.0
        if obs.end_point is not None:
            dx, dy = obs.end_point[0] - obs.ego.x, obs.end_point[1] - obs.ego.y
            ep_lat = -dx * math.sin(obs.ego.yaw) + dy * math.cos(obs.ego.yaw)

        return self.track_path_cmd(
            obs, max_speed=v_cap, stop_dist=stop_dist, mode=mode,
            left_blinker=(ep_lat > 5.0), right_blinker=(ep_lat < -5.0), reason=reason,
        )


if __name__ == "__main__":
    raise SystemExit(run_single_scenario(Scenario17TJunction))
