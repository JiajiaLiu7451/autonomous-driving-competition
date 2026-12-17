"""场景 04：车辆紧急停止（满分 110 = 100 基础分 + 10 平顺加分）

【扣分红线】前车急停后，须停在距前车中心 5.0m 处保持 5s，误差 e>0.2m 扣 10*(e-0.2)；急刹突破 |a|>5 丢 +10 分！
【本题逻辑】两阶段解耦：
  1. 前车在开时：故意留足 9.2m 宽裕间距（前车突然急刹时从容减速，绝不超 |a|<=5！）；
  2. 前车停住后：切换到定点停车，精准挪到距前车中心 5.0m 处停稳锁死 5.35s；前车走后再冲线。
【现场调参】改 `SCENE_OVERRIDES["04"]["follow_gap"]`（预留缓冲距）或 `stop_offset_m`（停位微调）。
"""

from __future__ import annotations

import os
import sys
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scenarios_27_tiered.common.base_scenario import BaseScenario, run_single_scenario
from scenarios_27_tiered.common.controller import PlanCmd
from scenarios_27_tiered.common.geometry import clamp, project_onto_path
from scenarios_27_tiered.common.perception import FrameObservation, PerceivedObject


class Scenario04EmergencyStop(BaseScenario):
    SCENARIO_ID = "04"
    SCENARIO_NAME = "车辆紧急停止"
    MAX_BASE_SCORE = 100
    KEYWORDS = ("04", "车辆紧急停止", "紧急停止")

    def __init__(self, topology, cfg=None) -> None:
        super().__init__(topology, cfg)
        self._lead_seen = False
        self._lead_stopped_latched = False

    def reset(self) -> None:
        super().reset()
        self._lead_seen = False
        self._lead_stopped_latched = False

    def _compute_target_stop_s(self, obs: FrameObservation, lead: PerceivedObject) -> float:
        # 若前车急停在静态参考线末端更前方，先沿末段切向延长路径，防止 lead_s 被截断导致提前数米停车
        self.extend_path_to_point((lead.x, lead.y), extra_m=2.0)
        lead_proj = project_onto_path(self.path, self.s_table, lead.x, lead.y, 0, 0, len(self.path))
        lead_s = lead_proj.s
        if lead_proj.idx >= len(self.path) - 1 and len(self.path) >= 2:
            x0, y0 = self.path[-2]
            x1, y1 = self.path[-1]
            seg = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
            if seg > 1e-4:
                extra_fwd = ((lead.x - x1) * (x1 - x0) + (lead.y - y1) * (y1 - y0)) / seg
                lead_s += max(0.0, extra_fwd)
        min_safe_s = lead_s - 0.5 * (obs.ego.length + lead.length) - 0.45
        mode = self.cfg.s04_stop_mode.lower()
        if mode == "bumper_5m":
            return max(0.0, lead_s - 0.5 * (obs.ego.length + lead.length) - 5.0)
        if mode == "stop_line" and obs.stop_line_center is not None:
            sl_s = project_onto_path(self.path, self.s_table, obs.stop_line_center[0], obs.stop_line_center[1], 0, 0, len(self.path)).s
            if lead_s - 12.0 <= sl_s <= min_safe_s:
                return max(0.0, sl_s)
        return max(0.0, min(lead_s - 5.0, min_safe_s))

    def step(self, msg: Any, obs: FrameObservation) -> PlanCmd:
        if not self.ensure_default_path(msg, obs):
            return PlanCmd(mode="HOLD", target_speed=0.0, reason="s04_no_path")
        self.extend_path_to_point(obs.end_point, extra_m=8.0)

        lead, gap, center_d = self.find_lead_in_corridor(obs, max_ahead_m=70.0)
        if lead is None:
            if self._lead_seen:
                return self.track_path_cmd(obs, max_speed=min(10.0, self.cfg.cruise_speed), reason="s04_resume")
            return self.track_path_cmd(obs, max_speed=7.5, reason="s04_search_lead")

        self._lead_seen = True
        if lead.speed <= 0.35:
            self._lead_stopped_latched = True
        elif lead.speed > 1.2:
            self._lead_stopped_latched = False
            self._hold_elapsed = 0.0
            self._hold_completed = False
            self._hold_latched = False

        if self._lead_stopped_latched:
            cmd, _ = self.precision_stop_cmd(
                obs, target_s=self._compute_target_stop_s(obs, lead), max_approach_speed=7.0, reason=f"s04_stop(cd={center_d:.2f}m)"
            )
            return cmd

        safe_gap = self.p("follow_gap", 9.2)
        top_v = self.p("max_speed", 8.5)
        v_follow, mode = self.idm_follow_speed(obs, lead, gap, top_v, min_gap=safe_gap)
        return self.track_path_cmd(
            obs, max_speed=clamp(v_follow, 0.0, top_v), mode=mode, reason=f"s04_follow(gap={gap:.1f}m)"
        )


if __name__ == "__main__":
    raise SystemExit(run_single_scenario(Scenario04EmergencyStop))
