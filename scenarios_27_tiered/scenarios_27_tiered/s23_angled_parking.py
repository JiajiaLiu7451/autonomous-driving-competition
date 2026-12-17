"""场景 23：异形车道泊车（满分 210 = 200 基础分 + 10 平顺加分）

【扣分红线】停入斜列（45°/60°/75°）异形车位保持 5s；刮蹭两侧斜停对手车扣 5*v。
【本题逻辑】直接读取车位真值欧拉角 `ori_z` 自适应任意斜角动态生成相切圆弧-直线倒车轨迹！
【现场调参】改 `SCENE_OVERRIDES["23"]` 的 `reverse_speed` 或 `turn_radius`。
"""

from __future__ import annotations

import os
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scenarios_27_tiered.common.base_scenario import run_single_scenario
from scenarios_27_tiered.common.parking_base import ParkingScenarioBase


class Scenario23AngledParking(ParkingScenarioBase):
    SCENARIO_ID = "23"
    SCENARIO_NAME = "异形车道泊车"
    MAX_BASE_SCORE = 200
    KEYWORDS = ("23", "异形车道泊车", "异形泊车")
    PARKING_STYLE = "angled"
    DEFAULT_SLOT_ANGLE_DEG = 60.0


if __name__ == "__main__":
    raise SystemExit(run_single_scenario(Scenario23AngledParking))
