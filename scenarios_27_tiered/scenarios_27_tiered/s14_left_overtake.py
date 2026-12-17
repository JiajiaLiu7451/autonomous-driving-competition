"""场景 14：左侧车道超车（满分 110 = 100 基础分 + 10 平顺加分）

【扣分红线】必须从左侧高速车道超越；压实线扣 20 分；到达不同车道终点不算完成！
【核心修复与升级】
  1. 严禁越实线兜底：若当前已在最左道或左侧为实线/双黄线，绝不盲目左移 3.5m，改为安全跟车；
  2. 终点前并回余量保护（根除实车日志 165238.csv 漏过终点超时 0 分）：
     - 发起超车前校验距终点剩余里程足够完成“左变 + 超越 + 并回右道”；
     - 左道行驶中若逼近终点 (<=22m) 仍未完全越过慢车，主动控速并寻找安全空档在终点线前并回目标车道；
  3. L3 启用 Frenet 五次多项式候选轨迹束 + RSS 动态制动安全间隙 + IDM 跟驰。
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
from scenarios_27_tiered.common.geometry import Point2D, clamp, cumulative_arc_lengths, project_onto_path
from scenarios_27_tiered.common.perception import FrameObservation


class Scenario14LeftOvertake(BaseScenario):
    SCENARIO_ID = "14"
    SCENARIO_NAME = "左侧车道超车"
    MAX_BASE_SCORE = 100
    KEYWORDS = ("14", "左侧车道超车", "左侧超车")

    def __init__(self, topology, cfg=None) -> None:
        super().__init__(topology, cfg)
        self._stage = "APPROACH"
        self._base_pts: list[Point2D] = []
        self._base_s: list[float] = []
        self._overtaken_id: int | None = None
        self._lc_v_cap: float | None = None

    def reset(self) -> None:
        super().reset()
        self._stage = "APPROACH"
        self._base_pts = []
        self._base_s = []
        self._overtaken_id = None
        self._lc_v_cap = None

    def _left_lane_target(self, obs: FrameObservation) -> list[Point2D]:
        left_lane = self.topology.get_left_high_speed_lane(obs.ego.x, obs.ego.y, obs.ego.yaw)
        if left_lane is not None:
            return self.topology.stitch_lane_chain(left_lane)
        # 【安全红线】地图已有车道拓扑但 get_left_high_speed_lane 返回 None（说明左侧是双黄线/实线或已无左道），严禁左移 3.5m 逆行！
        if len(self.topology.lanes) > 0 or self.topology.is_left_line_forbidden(obs.ego.x, obs.ego.y, obs.ego.yaw):
            return []
        src = self._base_pts or self.path
        shifted: list[Point2D] = []
        for i in range(len(src)):
            j = min(i + 1, len(src) - 1)
            k = max(0, j - 1)
            yaw = math.atan2(src[j][1] - src[k][1], src[j][0] - src[k][0])
            shifted.append((src[i][0] - math.sin(yaw) * 3.5, src[i][1] + math.cos(yaw) * 3.5))
        return shifted

    def _left_clear(self, obs: FrameObservation, left_pts: list[Point2D]) -> bool:
        if self.cfg.lane_change_level == "L3" and len(left_pts) >= 2:
            return check_rss_lane_change_gap(obs.ego, left_pts, obs.vehicles)
        return not any(1.4 <= v.lateral <= 5.2 and -12.0 <= v.forward <= 18.0 for v in obs.vehicles)

    def _rem_to_end(self, obs: FrameObservation) -> float:
        """沿缓存的基准参考线计算距终点的剩余纵向路程（O(N) 投影，零重复弧长累加）。"""
        if obs.end_point is None or len(self._base_pts) < 2 or not self._base_s:
            return 999.0
        ego_p = project_onto_path(self._base_pts, self._base_s, obs.ego.x, obs.ego.y, 0, 0, len(self._base_pts))
        ep_p = project_onto_path(self._base_pts, self._base_s, obs.end_point[0], obs.end_point[1], 0, 0, len(self._base_pts))
        return ep_p.s - ego_p.s

    def _passed_target(self, obs: FrameObservation, rem_to_end: float) -> bool:
        if self._overtaken_id is None:
            return False
        target = next((v for v in obs.vehicles if v.id == self._overtaken_id), None)
        if target is None:
            return True
        safe_clear = -(0.5 * (obs.ego.length + max(target.length, 4.0)) + 1.0)
        if rem_to_end <= 16.0 and obs.ego.speed <= 6.5:
            req_fwd = -2.4 if target.speed < 0.8 else -3.0
        elif rem_to_end <= 38.0:
            req_fwd = safe_clear
        else:
            req_fwd = -9.5
        return target.forward < req_fwd

    def _extend_pts_forward(self, pts: list[Point2D], extra_m: float = 25.0) -> list[Point2D]:
        if len(pts) < 2:
            return pts
        out = list(pts)
        x0, y0 = out[-2]
        x1, y1 = out[-1]
        seg = math.hypot(x1 - x0, y1 - y0)
        if seg < 1e-4:
            return out
        ux, uy = (x1 - x0) / seg, (y1 - y0) / seg
        n_steps = max(1, int(math.ceil(extra_m / 0.8)))
        for k in range(1, n_steps + 1):
            d = min(extra_m, k * 0.8)
            out.append((x1 + ux * d, y1 + uy * d))
        return out

    def _goal_lane_pts(self, obs: FrameObservation) -> list[Point2D]:
        if obs.end_point is not None:
            goal_lane = self.topology.find_nearest_lane(obs.end_point[0], obs.end_point[1], obs.ego.yaw)
            if goal_lane is not None:
                return self._extend_pts_forward(self.topology.stitch_lane_chain(goal_lane, goal_pt=obs.end_point), extra_m=28.0)
        return self._base_pts

    def step(self, msg: Any, obs: FrameObservation) -> PlanCmd:
        if not self._initialized:
            pts = self.topology.build_primary_path(
                msg, obs.ego.x, obs.ego.y, obs.ego.yaw, obs.end_point, False,
                lane_change_level=self.cfg.lane_change_level, ego_speed=obs.ego.speed,
            )
            if len(pts) >= 2 and obs.end_point is not None and not self.topology.path_passes_point(pts, obs.end_point, tol=1.8):
                alt = self.topology.build_primary_path(
                    msg, obs.ego.x, obs.ego.y, obs.ego.yaw, obs.end_point, True, 16.0,
                    lane_change_level=self.cfg.lane_change_level, ego_speed=obs.ego.speed,
                )
                if len(alt) >= 2:
                    pts = alt
            if len(pts) >= 2:
                self._base_pts = self._extend_pts_forward(pts, extra_m=28.0)
                self._base_s = cumulative_arc_lengths(self._base_pts)
                self.set_path(self._base_pts)
                self._initialized = True
        if len(self.path) < 2:
            return PlanCmd(mode="HOLD", target_speed=0.0, reason="s14_no_path")

        lead, gap, _ = self.find_lead_in_corridor(obs, max_ahead_m=42.0)
        rem_to_end = self._rem_to_end(obs)

        # 终点是否在原车道（决定超车前是否必须预留并回空间）
        goal_in_right = True
        if obs.end_point is not None and len(self._base_pts) >= 2:
            ep_base = project_onto_path(self._base_pts, self._base_s, obs.end_point[0], obs.end_point[1], 0, 0, len(self._base_pts))
            goal_in_right = abs(ep_base.lat_err) <= 1.8

        # 阶段 1：发现慢车且终点前有充足超车+并回余量时，切入左道
        min_space_for_ot = (gap + 22.0) if goal_in_right else 16.0
        if self._stage == "APPROACH" and lead is not None and gap < 34.0 and rem_to_end >= max(24.0, min_space_for_ot):
            left_pts = self._extend_pts_forward(self._left_lane_target(obs), extra_m=28.0)
            if len(left_pts) >= 2 and self._left_clear(obs, left_pts):
                if self.cfg.lane_change_level == "L3":
                    cand, v_rec = plan_frenet_lane_change_bundle(
                        obs.ego, left_pts, obs.vehicles, level="L3", nominal_len=18.0,
                        max_avail_s=max(12.0, rem_to_end - 14.0), a_lat_max=self.cfg.a_lat_max,
                    )
                    if cand is not None:
                        self.set_path(cand)
                        self._lc_v_cap = v_rec
                        self._overtaken_id = lead.id
                        self._stage = "OVERTAKE_LEFT"
                else:
                    self.set_path(
                        build_lane_change_path(
                            obs.ego.x, obs.ego.y, left_pts, level=self.cfg.lane_change_level,
                            transition_len=16.0, ego_yaw=obs.ego.yaw, ego_speed=obs.ego.speed,
                        )
                    )
                    self._overtaken_id = lead.id
                    self._stage = "OVERTAKE_LEFT"
            elif len(left_pts) >= 2:
                v_wait, mode_w = self.idm_follow_speed(obs, lead, gap, min(self.p("max_speed", 10.8), self.cfg.cruise_speed))
                return self.track_path_cmd(obs, max_speed=v_wait, mode=mode_w, left_blinker=True, reason="s14_wait_left_clear")

        # 阶段 2：左道超越完成（或临近终点 <=18m 右侧已腾空需紧急回道防漏检查点）-> 并回终点车道
        elif self._stage == "OVERTAKE_LEFT":
            passed = self._passed_target(obs, rem_to_end)
            urgent_return = False
            target_pts = self._goal_lane_pts(obs)
            if not passed and goal_in_right and 6.0 <= rem_to_end <= 18.0 and len(target_pts) >= 2:
                # 若慢车比预想快导致距终点 <=18m 仍未超完，检查右道是否已在慢车后方腾出安全空档，避免冲过 x_end 漏点超时！
                urgent_return = check_rss_lane_change_gap(obs.ego, target_pts, obs.vehicles, min_standstill_gap=4.5)

            if passed or urgent_return:
                if obs.end_point is not None:
                    ep_proj = project_onto_path(self.path, self.s_table, obs.end_point[0], obs.end_point[1], 0, 0, len(self.path))
                    if abs(ep_proj.lat_err) > 1.4 and len(target_pts) >= 2:
                        t_len = clamp(rem_to_end - 2.2, 8.0, 22.0) if rem_to_end > 8.0 else 10.0
                        self.set_path(
                            build_lane_change_path(
                                obs.ego.x, obs.ego.y, target_pts, level=self.cfg.lane_change_level,
                                transition_len=t_len, ego_yaw=obs.ego.yaw, ego_speed=obs.ego.speed,
                                max_avail_s=max(8.0, rem_to_end - 1.5) if rem_to_end > 5.0 else 12.0,
                            )
                        )
                self._stage = "ALIGN_FINISH"

        v_cap = min(self.p("max_speed", 10.8), self.cfg.cruise_speed)
        # 仅在终点【前方】0~10m 收尾对准期间适度压速至 4.2m/s；若万一 rem_to_end < -3m 绝不永久锁死在 3.6m/s
        if self._stage == "ALIGN_FINISH" and -2.0 <= rem_to_end <= 10.0:
            v_cap = min(v_cap, 4.2)
        elif self._stage == "OVERTAKE_LEFT" and goal_in_right and 4.0 <= rem_to_end <= 22.0 and not self._passed_target(obs, rem_to_end):
            # 在左道逼近终点但右道慢车尚未让出车位：若慢车正在前移，温和控速留出终点前并回窗口
            target = next((v for v in obs.vehicles if v.id == self._overtaken_id), None)
            if target is not None and target.forward > -1.0 and target.speed > 2.0:
                v_cap = min(v_cap, max(2.2, target.speed - 1.5))

        mode = "TRACK"
        if lead is not None and gap < 22.0:
            vf, mode = self.idm_follow_speed(obs, lead, gap, v_cap)
            v_cap = min(v_cap, vf)

        return self.track_path_cmd(
            obs,
            max_speed=v_cap,
            mode=mode,
            left_blinker=(self._stage == "OVERTAKE_LEFT"),
            right_blinker=(self._stage == "ALIGN_FINISH"),
            reason=f"s14_{self._stage.lower()}",
        )


if __name__ == "__main__":
    raise SystemExit(run_single_scenario(Scenario14LeftOvertake))
