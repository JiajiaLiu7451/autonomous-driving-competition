"""场景 24：斜坡泊车（满分 210 = 200 基础分 + 10 平顺加分）

【扣分红线】15° 斜坡平行泊车保持 5s；倒车溜车撞后车扣 5*v；压线扣 20 分。
【本题逻辑】双圆弧侧方轨迹 + 倒挡坡道重力实时前馈补偿 + 收紧倒车车速至 0.80 m/s + 入库挂 P 挡满刹双锁死！
【现场调参】改 `SCENE_OVERRIDES["24"]["reverse_speed"]`（默认 0.80 m/s）。
"""

from __future__ import annotations

import os
import sys
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scenarios_27_tiered.common.base_scenario import run_single_scenario
from scenarios_27_tiered.common.controller import PlanCmd
from scenarios_27_tiered.common.parking_base import ParkingScenarioBase
from scenarios_27_tiered.common.perception import FrameObservation


class Scenario24SlopeParking(ParkingScenarioBase):
    SCENARIO_ID = "24"
    SCENARIO_NAME = "斜坡泊车"
    MAX_BASE_SCORE = 200
    KEYWORDS = ("24", "斜坡泊车")
    PARKING_STYLE = "parallel"
    DEFAULT_SLOT_ANGLE_DEG = 0.0

    def step(self, msg: Any, obs: FrameObservation) -> PlanCmd:
        cmd = super().step(msg, obs)
        if cmd.gear == 2 and cmd.mode == "PARK":
            rev_v = self.p("reverse_speed", 0.80)
            cmd.target_speed = min(cmd.target_speed, rev_v)
            cmd.speed_ceiling = min(cmd.speed_ceiling, rev_v + 0.45)
        return cmd


if __name__ == "__main__":
    raise SystemExit(run_single_scenario(Scenario24SlopeParking))
