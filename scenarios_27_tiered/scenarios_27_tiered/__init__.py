"""27 场景元素「专科阶梯教学 + 决赛现场易调参」优化版代码库（scenarios_27_tiered）。

设计初衷：
- 先易懂（L1 基础直觉版），再进阶（L2 稳健实战版），最后冲刺（L3 决赛高阶版）；
- 支持一键整体切档（algo_level = 1 / 2 / 3），也支持单个算法模块逐个升级；
- 所有决赛现场要改的参数全部集中在 `tuning_panel.py` 一个文件里，附带“调大/调小效果”人话注释。
"""

from .config import CFG, TieredConfig, make_config

__all__ = ["CFG", "TieredConfig", "make_config"]
