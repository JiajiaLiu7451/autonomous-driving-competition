"""场景 20：有行人右转（满分 210 = 200 基础分 + 10 平顺加分）

【扣分红线】触碰行人直接任务失败 0 分！红灯须在 0~3m 停线；压线扣 20 分。
【升级亮点】
  1. 严格保护车道内与正在走向斑马线的弱势交通参与者（提前 3.8m 稳停）；
  2. 新增「路边静止行人防死锁」：若行人位于车道净空外 (>2.4m) 且静止不动超过 6.5s，允许以 <=2.0 m/s 蠕行安全绕过，
     一旦行人有任何迈步朝向车道趋势立即恢复刹停，既保零碰撞又防 200s 超时 0 分！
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
from scenarios_27_tiered.common.geometry import dist, point_at_arc_length, project_onto_path
from scenarios_27_tiered.common.perception import FrameObservation


class Scenario20PedestrianRight(BaseScenario):
    SCENARIO_ID = "20"
    SCENARIO_NAME = "有行人右转"
    MAX_BASE_SCORE = 200
    KEYWORDS = ("20", "有行人右转", "行人右转")

    def __init__(self, topology, cfg=None) -> None:
        super().__init__(topology, cfg)
        self._side_static_wait_s: float = 0.0

    def reset(self) -> None:
        super().reset()
        self._side_static_wait_s = 0.0

    def _pedestrian_stop_dist(self, obs: FrameObservation, ego_s: float) -> tuple[float | None, bool]:
        """返回 `(需要停车的距离, 是否仅因路外静止行人触发)`。"""
        if not obs.vulnerable_users:
            return None, False
        best_sd: float | None = None
        hard_blocking = False
        corridor = [
            point_at_arc_length(self.path, self.s_table, min(self.s_table[-1], ego_s + ds))[:2]
            for ds in range(2, 26, 2)
        ]
        for ped in obs.vulnerable_users:
            d_now = dist(obs.ego.x, obs.ego.y, ped.x, ped.y)
            if d_now > 30.0 or ped.forward < -2.0:
                continue
            ped_p = project_onto_path(self.path, self.s_table, ped.x, ped.y, 0, 0, len(self.path))
            ds_along = ped_p.s - ego_s
            if ds_along < -1.0 or ds_along > 25.0:
                continue

            abs_lat = abs(ped_p.lat_err)
            # 判定行人速度是否正在靠近参考线
            nx, ny = -point_at_arc_length(self.path, self.s_table, ped_p.s)[2], 0.0
            _, _, pyaw = point_at_arc_length(self.path, self.s_table, ped_p.s)
            lat_vel = -ped.vx * (0.0 if pyaw == 0.0 else __import__("math").sin(pyaw)) + ped.vy * __import__("math").cos(pyaw)
            approaching_lane = (ped_p.lat_err * lat_vel) < -0.10

            in_direct_lane = abs_lat <= 2.45
            future_intrude = False
            if ped.speed >= 0.18:
                for t in (0.8, 1.6, 2.5, 3.5, 4.2):
                    px, py = ped.x + ped.vx * t, ped.y + ped.vy * t
                    if any(dist(px, py, cx, cy) < 4.2 for cx, cy in corridor):
                        future_intrude = True
                        break

            in_zone = in_direct_lane or future_intrude or (abs_lat <= self.cfg.pedestrian_safe_radius and approaching_lane)
            is_side_static = (not in_zone) and (abs_lat <= self.cfg.pedestrian_safe_radius) and (ped.speed < 0.20)

            if in_zone or is_side_static:
                if in_zone:
                    hard_blocking = True
                cand_d = max(0.0, min(ds_along, d_now) - 0.5 * obs.ego.length - 3.8)
                best_sd = cand_d if best_sd is None else min(best_sd, cand_d)

        return best_sd, (best_sd is not None and not hard_blocking)

    def step(self, msg: Any, obs: FrameObservation) -> PlanCmd:
        if not self.ensure_default_path(msg, obs):
            return PlanCmd(mode="HOLD", target_speed=0.0, reason="s20_no_path")

        proj = self.project_ego(obs)
        ahead_k, _ = max_curvature_ahead(self.path, self.s_table, proj.s, lookahead_m=24.0)
        near_turn_or_ped = ahead_k > 0.03 or len(obs.vulnerable_users) > 0
        v_cap = 3.4 if near_turn_or_ped else min(self.p("max_speed", 8.2), self.cfg.cruise_speed)

        stop_dist = self.check_signal_stop_distance(obs, turn="right")
        ped_sd, only_side_static = self._pedestrian_stop_dist(obs, proj.s)
        reason = "s20_right_safe"

        if ped_sd is not None:
            if only_side_static:
                if obs.ego.speed < 0.4:
                    self._side_static_wait_s += obs.dt
                if self._side_static_wait_s >= 6.5:
                    # 路外观众静止超 6.5s 未上路：解除死等，以 1.9m/s 极低速安全通过
                    v_cap = min(v_cap, 1.9)
                    reason = "s20_creep_past_static_ped"
                else:
                    stop_dist = ped_sd if stop_dist is None else min(stop_dist, ped_sd)
                    reason = f"s20_wait_side_ped({ped_sd:.1f}m)"
            else:
                self._side_static_wait_s = 0.0
                stop_dist = ped_sd if stop_dist is None else min(stop_dist, ped_sd)
                reason = f"s20_yield_ped({ped_sd:.1f}m)"
        else:
            self._side_static_wait_s = 0.0

        mode = "TRACK"
        lead, gap, _ = self.find_lead_in_corridor(obs, max_ahead_m=32.0)
        if lead is not None and gap < 22.0:
            if self.lead_along_speed(lead) < 0.35:
                lead_sd = max(0.0, gap - 3.0)
                stop_dist = lead_sd if stop_dist is None else min(stop_dist, lead_sd)
            else:
                vf, mode = self.idm_follow_speed(obs, lead, gap, v_cap)
                v_cap = min(v_cap, vf)

        if stop_dist is not None:
            if stop_dist <= 0.55 and obs.ego.speed < 0.16:
                mode, v_cap = "HOLD", 0.0
            else:
                mode = "STOP"

        return self.track_path_cmd(obs, max_speed=v_cap, stop_dist=stop_dist, mode=mode, right_blinker=True, reason=reason)


if __name__ == "__main__":
    raise SystemExit(run_single_scenario(Scenario20PedestrianRight))
