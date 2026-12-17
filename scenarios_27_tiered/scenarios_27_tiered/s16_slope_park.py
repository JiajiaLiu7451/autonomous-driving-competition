"""场景 16：上下坡驻车（满分 210 = 200 基础分 + 10 平顺加分）

【扣分红线】15° 陡坡定点停车保持 5s，误差 e>0.2m 重扣 20*(e-0.2)！坡道溜车/带速抱死会丢 +10 分。
【本题逻辑】控速 <=6 m/s 上下坡 + 纵向控制器实时补偿坡度重力 + 到点满刹锁死 5.35s（兼容连续场景坡道跟车）。
【现场调参】改 `SCENE_OVERRIDES["16"]["stop_offset_m"]` 微调停车前后位置（>0 提前停，<0 往前多挪）。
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
from scenarios_27_tiered.common.geometry import project_onto_path
from scenarios_27_tiered.common.perception import FrameObservation


class Scenario16SlopePark(BaseScenario):
    SCENARIO_ID = "16"
    SCENARIO_NAME = "上下坡驻车"
    MAX_BASE_SCORE = 200
    KEYWORDS = ("16", "上下坡驻车", "上下坡", "坡道驻车")

    def _resolve_stop_s(self, obs: FrameObservation) -> float:
        if obs.end_point is not None:
            return project_onto_path(self.path, self.s_table, obs.end_point[0], obs.end_point[1], 0, 0, len(self.path)).s
        if obs.stop_line_center is not None:
            return project_onto_path(
                self.path, self.s_table, obs.stop_line_center[0], obs.stop_line_center[1], 0, 0, len(self.path)
            ).s
        return self.s_table[-1]

    def step(self, msg: Any, obs: FrameObservation) -> PlanCmd:
        if not self.ensure_default_path(msg, obs):
            return PlanCmd(mode="HOLD", target_speed=0.0, reason="s16_no_path")
        # 平台上下坡路径末端常略短于 end_point（如 -81.36 vs -82.00），沿末段切向延长防止投影截断停车目标！
        self.extend_path_to_point(obs.end_point, extra_m=15.0)

        end_stop_s = self._resolve_stop_s(obs)
        target_s = end_stop_s
        base_v_cap = self.p("max_speed", 6.0)
        ego_proj_init = self.project_ego(obs)
        rem_to_end = end_stop_s - ego_proj_init.s
        # 连续场景坡前常有 100~260m 平直前导路：远处高速巡航，距终点 36m（进坡前）平滑降至 6.0 m/s 上坡精准驻停
        if len(self.topology.route_pts) >= 700 and rem_to_end > 38.0 and abs(obs.ego.pitch_deg) < 3.0:
            v_far = math.sqrt(base_v_cap ** 2 + 2.0 * 1.80 * max(0.0, rem_to_end - 36.0))
            v_cap = min(self.cfg.cruise_speed, max(base_v_cap, v_far))
        else:
            v_cap = base_v_cap
        reason_tag = f"s16_slope(pitch={obs.ego.pitch_deg:+.1f})"

        lead, gap, center_d = self.find_lead_in_corridor(obs, max_ahead_m=45.0)
        if lead is not None:
            ego_proj = self.project_ego(obs)
            lead_s = ego_proj.s + center_d
            # 若前车已停在终点前方（如单题 16 前车停在终点后 7m 处），仍精确对准 end_point 停车，同时留 >=1.5m 防撞底线；
            # 若前车停在终点之前（如连续场景坡道跟车中途停车），则在前车后 5.05m 处跟停待其驶离。
            lead_crash_s = max(0.0, lead_s - 0.5 * (obs.ego.length + lead.length) - 1.5)
            if lead.speed < 0.25 and lead_s < end_stop_s + 2.0:
                target_s = max(0.0, lead_s - 0.5 * (obs.ego.length + lead.length) - 5.05)
                reason_tag = "s16_slope_lead_stop"
            else:
                target_s = min(end_stop_s, lead_crash_s)
                if self.lead_along_speed(lead) >= 0.25 and gap < 20.0:
                    v_follow, _ = self.idm_follow_speed(obs, lead, gap, v_cap)
                    v_cap = min(v_cap, v_follow)

        cmd, _ = self.precision_stop_cmd(
            obs, target_s=target_s, max_approach_speed=v_cap, reason=reason_tag
        )
        return cmd


if __name__ == "__main__":
    raise SystemExit(run_single_scenario(Scenario16SlopePark))
