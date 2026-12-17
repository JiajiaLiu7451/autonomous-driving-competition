"""场景 02：车辆停止（满分 110 = 100 基础分 + 10 平顺加分）

【扣分红线】停稳 5s 后距终点误差 e>0.2m 扣 10*(e-0.2)；压线 -10；撞前车 -5*v；|a|<=5 加 10 分。
【本题逻辑】锁定终点弧长（同时保证不撞前方静止车）-> 沿减速曲线平稳刹停 -> 满刹锁死 5.35s。
【现场调参】若总停在终点前面一点 -> `SCENE_OVERRIDES["02"]["stop_offset_m"]` 调成正数（如 +0.10）；停太早 -> 调成负数。
"""

from __future__ import annotations

import os
import sys
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scenarios_27_tiered.common.base_scenario import BaseScenario, run_single_scenario
from scenarios_27_tiered.common.controller import PlanCmd
from scenarios_27_tiered.common.geometry import project_onto_path
from scenarios_27_tiered.common.perception import FrameObservation


class Scenario02Stop(BaseScenario):
    SCENARIO_ID = "02"
    SCENARIO_NAME = "车辆停止"
    MAX_BASE_SCORE = 100
    KEYWORDS = ("02", "车辆停止")

    def __init__(self, topology, cfg=None) -> None:
        super().__init__(topology, cfg)
        self._diag_printed: bool = False

    def reset(self) -> None:
        super().reset()
        self._diag_printed = False

    def _resolve_stop_s(self, obs: FrameObservation) -> float:
        # 若平台 end_point 超出静态 route 末端，自动沿切向延长参考线，防截断停车目标！
        self.extend_path_to_point(obs.end_point, extra_m=2.0)

        src = "path_end"
        if obs.end_point is not None:
            s_goal = project_onto_path(self.path, self.s_table, obs.end_point[0], obs.end_point[1], 0, 0, len(self.path)).s
            src = "end_point"
        elif obs.stop_line_center is not None:
            s_goal = project_onto_path(
                self.path, self.s_table, obs.stop_line_center[0], obs.stop_line_center[1], 0, 0, len(self.path)
            ).s
            src = "stop_line"
        else:
            s_goal = self.s_table[-1]

        s_raw = s_goal
        lead, lead_gap, lead_cd = self.find_lead_in_corridor(obs, max_ahead_m=80.0)
        lead_cap_s: float | None = None
        if lead is not None:
            # 防止前车位于 path_end 更前方时 project_onto_path 把 lead_s 截断到 path_end（误把前车算近数米！）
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
            lead_cap_s = lead_s - 0.5 * (obs.ego.length + lead.length) - 0.45
            s_goal = min(s_goal, lead_cap_s)

        if not self._diag_printed:
            self._diag_printed = True
            p_end = self.path[-1] if self.path else (0.0, 0.0)
            lead_info = (
                f"id={lead.id} type={lead.type} pos=({lead.x:.2f},{lead.y:.2f}) L={lead.length:.2f} "
                f"gap={lead_gap:.2f}m cd={lead_cd:.2f}m cap_s={lead_cap_s:.2f}"
                if lead is not None
                else "无"
            )
            print(
                f"[S02 目标自检] 来源={src} s_raw={s_raw:.2f}m -> s_goal={max(0.0, s_goal):.2f}m | "
                f"ego=({obs.ego.x:.2f},{obs.ego.y:.2f},L={obs.ego.length:.2f}) | "
                f"end_point={obs.end_point} | stop_line={obs.stop_line_center} | "
                f"path_end=({p_end[0]:.2f},{p_end[1]:.2f},s={self.s_table[-1]:.2f}m) | 前车={lead_info}",
                flush=True,
            )
        return max(0.0, s_goal)

    def step(self, msg: Any, obs: FrameObservation) -> PlanCmd:
        if not self.ensure_default_path(msg, obs):
            return PlanCmd(mode="HOLD", target_speed=0.0, reason="s02_no_path")
        target_s = self._resolve_stop_s(obs)
        cmd, _ = self.precision_stop_cmd(
            obs, target_s=target_s, max_approach_speed=min(self.p("max_speed", 8.5), self.cfg.cruise_speed), reason="s02_stop"
        )
        return cmd


if __name__ == "__main__":
    raise SystemExit(run_single_scenario(Scenario02Stop))
