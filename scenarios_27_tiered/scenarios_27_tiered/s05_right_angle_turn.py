"""场景 05：直角转弯（满分 110 = 100 基础分 + 10 平顺加分）

【扣分红线】R=3m 极窄 90° 直角弯，压线扣 10 分；超时(100s) 0 分；|a|<=5 加 10 分。
【本题逻辑】
  - L1：提前降到 ~2.1 m/s 慢过弯 + 缩短预瞄防切内角；
  - L2/L3 进阶技巧：在弯心往外侧微借位 0.22m（抵消阿克曼后轮内轮差），四轮稳在实线内！
【现场调参】压内线 -> 调小 `SCENE_OVERRIDES["05"]["lookahead_scale"]`（如 0.56）；压外线 -> 调小 `a_lat_override`（如 0.90）。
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
from scenarios_27_tiered.common.geometry import Point2D, cumulative_arc_lengths, resample_polyline, three_point_curvature
from scenarios_27_tiered.common.perception import FrameObservation


class Scenario05RightAngleTurn(BaseScenario):
    SCENARIO_ID = "05"
    SCENARIO_NAME = "直角转弯"
    MAX_BASE_SCORE = 100
    KEYWORDS = ("05", "直角转弯", "直角弯")

    def ensure_default_path(self, msg: Any, obs: FrameObservation, **kwargs) -> bool:
        was_init = self._initialized
        ok = super().ensure_default_path(msg, obs, **kwargs)
        # L1 保持原始中心线便于教学对比；L2 急弯顶点向外侧借位 0.10m；
        # L3 已在 BaseScenario.set_path 中自动执行全局走廊约束最小曲率平滑（外-内-外拓宽至 ~6.2m），无需重复折线推点！
        if ok and not was_init and len(self.path) >= 5 and self.cfg.steer_level == "L2" and self.cfg.curve_level != "L3":
            refined: list[Point2D] = []
            n = len(self.path)
            for i in range(n):
                p0, p1, p2 = self.path[max(0, i - 2)], self.path[i], self.path[min(n - 1, i + 2)]
                if three_point_curvature(p0, p1, p2) > 0.08 and 1 <= i < n - 1:
                    cross = (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0])
                    yaw = math.atan2(p2[1] - p0[1], p2[0] - p0[0])
                    outward = -0.10 if cross > 0 else 0.10
                    refined.append((p1[0] - math.sin(yaw) * outward, p1[1] + math.cos(yaw) * outward))
                else:
                    refined.append(p1)
            self.path = resample_polyline(refined, step=0.6)
            self.s_table = cumulative_arc_lengths(self.path)
        return ok

    def step(self, msg: Any, obs: FrameObservation) -> PlanCmd:
        if not self.ensure_default_path(msg, obs):
            return PlanCmd(mode="HOLD", target_speed=0.0, reason="s05_no_path")
        return self.track_path_cmd(obs, reason="s05_right_angle_turn")


if __name__ == "__main__":
    raise SystemExit(run_single_scenario(Scenario05RightAngleTurn))
