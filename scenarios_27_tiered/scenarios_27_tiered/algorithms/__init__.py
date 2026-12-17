"""五大核心算法的 L1 / L2 / L3 阶梯教学与实战实现包。

学习顺序建议（专科备赛 4 周渐进法）：
1. 先看 `lateral.py`（转向）和 `longitudinal.py`（油门刹车）里的 L1 函数；
2. 再看 `curve_speed.py`（弯道降速）和 `lane_change.py`（换道轨迹）里的 L1 函数；
3. 最后看 `parking_geom.py`（泊车轨迹）里的 L1 函数；
4. 全部跑通并能亲手调参后，再逐个对比每个文件里的 L2 和 L3！
"""

from .curve_speed import compute_curve_speed
from .lane_change import build_lane_change_path
from .lateral import LateralState, compute_steering
from .longitudinal import LongitudinalState, compute_longitudinal
from .parking_geom import build_parking_plan

__all__ = [
    "LateralState",
    "LongitudinalState",
    "compute_steering",
    "compute_longitudinal",
    "compute_curve_speed",
    "build_lane_change_path",
    "build_parking_plan",
]
