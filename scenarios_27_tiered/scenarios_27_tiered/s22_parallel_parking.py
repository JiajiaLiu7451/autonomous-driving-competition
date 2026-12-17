"""场景 22：平行车道泊车（满分 210 = 200 基础分 + 10 平顺加分）

【扣分红线】停入前后夹击的 0° 侧方车位保持 5s；刮蹭前后车扣 5*v；压线扣 20 分。
【本题逻辑】经典双相切反向圆弧 S 曲线入库，L3 附带后轴中心校准与库内居中微调。
【现场调参】改 `SCENE_OVERRIDES["22"]` 的 `reverse_speed` 或 `turn_radius`。
"""

from __future__ import annotations

import os
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scenarios_27_tiered.common.base_scenario import run_single_scenario
from scenarios_27_tiered.common.parking_base import ParkingScenarioBase


class Scenario22ParallelParking(ParkingScenarioBase):
    SCENARIO_ID = "22"
    SCENARIO_NAME = "平行车道泊车"
    MAX_BASE_SCORE = 200
    KEYWORDS = ("22", "平行车道泊车", "平行泊车")
    PARKING_STYLE = "parallel"
    DEFAULT_SLOT_ANGLE_DEG = 0.0


if __name__ == "__main__":
    raise SystemExit(run_single_scenario(Scenario22ParallelParking))
