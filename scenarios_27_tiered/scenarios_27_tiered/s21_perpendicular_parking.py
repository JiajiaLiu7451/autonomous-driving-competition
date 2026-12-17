"""场景 21：垂直车道泊车（满分 210 = 200 基础分 + 10 平顺加分）

【扣分红线】停入空闲 90° 垂直车位保持 5s；刮蹭两侧对手车扣 5*v；压线扣 20 分。
【本题逻辑】共用 `ParkingScenarioBase`（L1 科目二 -> L2 歪了自动拉直 -> L3 后轴中心双兼容精确入库）。
【现场调参】改 `SCENE_OVERRIDES["21"]` 的 `reverse_speed`（倒车速度）或 `turn_radius`（转弯半径）。
"""

from __future__ import annotations

import os
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scenarios_27_tiered.common.base_scenario import run_single_scenario
from scenarios_27_tiered.common.parking_base import ParkingScenarioBase


class Scenario21PerpendicularParking(ParkingScenarioBase):
    SCENARIO_ID = "21"
    SCENARIO_NAME = "垂直车道泊车"
    MAX_BASE_SCORE = 200
    KEYWORDS = ("21", "垂直车道泊车", "垂直泊车")
    PARKING_STYLE = "perpendicular"
    DEFAULT_SLOT_ANGLE_DEG = 90.0


if __name__ == "__main__":
    raise SystemExit(run_single_scenario(Scenario21PerpendicularParking))
