# 27 场景「三阶渐进教学 + 决赛易调参」优化版代码库（`scenarios_27_tiered`）

> **专为专科组带队训练与决赛现场实战设计**：先让学生用 **高中数学 + 驾校直觉（L1）** 100% 听懂代码并跑出成绩，再按模块逐步升级到 **L2 进阶稳健版** 和 **L3 决赛高阶版**；所有现场调参全部集中到 **1 个中文面板文件 `tuning_panel.py`**，学生不用翻 27 个代码文件就能在决赛现场独立调参！

---

## 一、这个目录和原来 `scenarios_27/` 有什么不同？

| 对比维度 | 原版 `scenarios_27/` | 本阶梯优化版 `scenarios_27_tiered/` |
| --- | --- | --- |
| **算法可读性与阶梯解耦** | 直接上杂糅底盘补丁、难以单测与拆讲，专科生难消化 | 把五大核心算法独立拆进 `algorithms/`，并排写清 **L1（纯教科书直觉）-> L2（工业稳健进阶）-> L3（最优控制高阶）**；L1/L2 零底盘黑盒，L3 独占挂载独立动力总成适配层 `common/powertrain.py` |
| **学习与升级方式** | 只能一次性全盘接受 | 支持 **一键切档（`--level 1/2/3`）**，也支持 **只升级单个模块**（如全局 L1，仅把转向升 L3 做消融对比实验） |
| **决赛现场调参** | 35+ 英文参数混在一起，单题参数散落各文件 | 浓缩为 **`tuning_panel.py` 一个面板**：5 项上车标定（含真车镜像 `yaw_sign`）+ 8 个带“调大/调小效果”的核心参数 + **27 题独立微调表**（改一题绝不误伤另 26 题） |
| **运行后排错与日志体检** | 需自己打开 CSV 逐列翻 | 内置 **`AutoDiagnoser` 中文自动体检报告** + 离线实车日志体检器 **`tests/diag_platform_log.py`**，3 秒定位最高速、合加速度 `||a||`、压线与升挡卡顿 |
| **真实平台抗干扰与竞速能力** | 在中心定位 + 滞后 + 标定误差压力测试下泊车 4 题超时（**3230 / 4070**） | 新增 **后轴/几何中心/车头三参考点分离 + 车速调度 LQR + 三次样条摩擦圆两遍速度规划 + `PowertrainAdapter` + Frenet 轨迹束/RSS + 四角 OBB 无碰撞泊车**，压力测试下 L2/L3 及 L3 竞速档稳拿 **4070 / 4070 满分**！ |

---

## 二、如何启动与运行代码（IDE 直接点击 vs 命令行）

> **三条铁律**：① 所有 `-m` 命令必须在**项目根目录**（包含 `scenarios_27_tiered/` 文件夹的上一级目录）运行，不要 `cd` 进子目录；② **先运行终端脚本看到「等待平台连接」，再去网页点「启动场景」**；③ Windows 常用 `python`，Linux/macOS 常用 `python3`。

### 1. 直接点击运行 `main.py` 时，需要修改的参数

只需修改 `tuning_panel.py` 第 19 行的 `ALGO_LEVEL`（当前默认已设为 **`3`**，直接以 L3 决赛高阶版启动；初学阶段可改为 `1` 或 `2`）：

```python
ALGO_LEVEL: int = 3  # 1=L1基础直觉版 | 2=L2进阶稳健版 | 3=L3决赛高阶版（默认）
```

> **说明**：紧随其后的 `STEER_LEVEL`、`SPEED_LEVEL`、`CURVE_LEVEL`、`LANE_CHANGE_LEVEL`、`PARKING_LEVEL` 默认均为 `""`，表示自动跟随 `ALGO_LEVEL`。因此只需改这 **1 个参数**，在 VS Code / PyCharm 中直接点击运行 `main.py`，即可全模块以对应档位启动，且**自动识别全部 27 道单一场景与 5 道连续场景**。

### 2. 命令行运行方式（无需改代码）

在项目根目录执行（命令行 `--level` 优先级**高于** `tuning_panel.py`）：

```bash
# 方式 A：以 L3 运行（推荐，模块方式）
python -m scenarios_27_tiered.main --level 3

# 方式 B：直接执行脚本文件（等效）
python scenarios_27_tiered/main.py --level 3

# 方式 C：若当前终端默认 python 未激活 Conda / 虚拟环境，可指定解释器完整路径
# （示例：替换为本机 Miniconda 或项目内置 .conda 的 python.exe 路径）
.\.conda\python.exe -m scenarios_27_tiered.main --level 3
```

### 3. 常用可选参数与本地考场命令速查

| 需求 | 命令示例 |
| --- | --- |
| 切换 L1 / L2 / L3 | `python -m scenarios_27_tiered.main --level 1`（或 `2` / `3`） |
| 强制指定某单一场景（如 21 垂直泊车） | `python -m scenarios_27_tiered.main --level 3 --scene 21`（或直跑 `python scenarios_27_tiered/s21_perpendicular_parking.py --level 3`） |
| 开启本地鸟瞰（BEV）调试窗口 | `python -m scenarios_27_tiered.main --level 3 --bev` |
| 单模块混合升级（如 L1 全局 + L3 转向） | `python -m scenarios_27_tiered.main --level 1 --steer L3` |
| 连续场景竞速档（抢整段「时间附加分」） | `python -m scenarios_27_tiered.main --level 3 --profile sprint` |
| 查看全部 27 场景编号与清单 | `python -m scenarios_27_tiered.main --list` |
| 本地离线 27 题同屏对比（理想 / 压力测试） | `python scenarios_27_tiered/tests/compare_levels.py` 与 `--stress` |
| 本地离线单档位 / 单模块消融验证 | `python scenarios_27_tiered/tests/verify_all_levels.py --level 3 --stress` |
| 实车 CSV 日志 30 秒自动体检 | `python scenarios_27_tiered/tests/diag_platform_log.py logs/你的日志.csv` |

---

## 三、五大算法模块三阶对比（从听得懂到拿满分）

所有核心算法都放在 `scenarios_27_tiered/algorithms/`，纯 Python 标准库零重依赖，非常适合带队逐周精讲：

| 核心模块（文件路径） | L1 基础易懂版（第 1~2 周） | L2 进阶稳健版（第 3 周） | L3 决赛高阶版（第 4 周冲刺） |
| --- | --- | --- | --- |
| **1. 横向转向**<br>`algorithms/lateral.py` | **后轴纯跟踪（Pure Pursuit）**：统一以后轴 `(rear_x, rear_y)` 为基准，1 个公式 `atan(2L·sinα/ld)` | **+ 完整 Stanley（横向偏离 + 航向误差阻尼）+ 车身四角实线护栏**：根除长弯稳态漂移与变道超调 | **车速调度离散 LQR + 样条曲率前馈 `atan(L·κ)` + `main_vehicle.steering` 真实转角滞后预测**：前进与倒车统一最优控制律 |
| **2. 油门刹车与停车**<br>`algorithms/longitudinal.py` + `common/powertrain.py` | **比例 P 控制 + 刹车公式 `v=√(2ad)` + 线性坡度近似 `0.17·θ`**（直映踏板，零黑盒） | **+ 减速前馈 + 反算抗饱和 PI（Back-Calculation）+ 精确 `g·sinθ` + Jerk 限幅**（直映踏板，坡道不清零积分） | **连续必要减速度闭环 `a_req=-v²/(2d)` + 摩擦圆纵向限幅 + 3D 地图坡度前瞻 + 独占 `PowertrainAdapter` 逆动力学适配层**（0.45s 速探底盘、1→2 升挡破壁、动态制动限幅） |
| **3. 弯道降速与参考线**<br>`algorithms/curve_speed.py` + `common/geometry.py` | **4 行折线拐角查表**（拐角越大查表速度越低，直接改表即可） | **三点外接圆曲率连续限速 `v=√(a_lat/κ)`** + 提前减速包络 | **走廊最小曲率外-内-外平滑 + 三次样条一次预计算 + 前向/后向两遍速度规划 + 摩擦圆 `a_lat²+a_lon²≤a_budget²`**（每帧 O(1) 查表，零锯齿） |
| **4. 换道轨迹与博弈**<br>`algorithms/lane_change.py` + `common/base_scenario.py` | **线性斜插**：按路程比例均匀平移 + 基础跟车/让行判据 | **余弦 S 型曲线 `0.5(1+cos πτ)`**：起终点自然相切 + IDM 连续跟车 | **Frenet 五次多项式候选轨迹束（匹配初始航向 `d'_0`、车速自适应换道长度）+ 动态 OBB 时空筛查 + RSS 制动间隙 + 路口占用时间窗 `[t_in, t_out]`** |
| **5. 泊车规划**<br>`algorithms/parking_geom.py` + `common/parking_base.py` | **驾校科目二三步法**（开到预备点 -> 圆弧/双圆弧倒进库 -> 挂 P 挡 5 秒） | **+ 歪了自动往前拉直一把再倒（`STRAIGHTEN`）+ SAT 旋转框判空** | **+ 在线 GNSS 后轴偏置自动辨识 + 多候选 `(R, 外移距, 库口深)` 全车身四角 OBB 扫掠无碰撞优选 + 平行库内居中微调** |

### 实测量化对比（离线 27 题闭环基准）

| 仿真工况 | L1 基础易懂 | L2 进阶稳健 | L3 决赛高阶（稳健 / 竞速） | 原版 `scenarios_27` |
| --- | :---: | :---: | :---: | :---: |
| **理想仿真器**（后轴定位、无滞后） | **4070 / 4070**<br>（侧偏 `0.163m` / 停误 `0.104m`） | **4070 / 4070**<br>（侧偏 `0.150m` / 停误 `0.081m`） | **4070 / 4070**<br>（侧偏 **`0.131m`** / 停误 **`0.067m`**，02/04 仅 `0.002m`） | 4070 / 4070 |
| **压力测试**（中心定位 + 滞后 + ±15% 误差） | 3840 / 4070<br>（13 环岛压线、16 陡坡超时，精准暴露纯 P 控痛点） | **4070 / 4070**<br>（侧偏 `0.153m` / 停误 `0.092m`） | **4070 / 4070**（稳健侧偏 **`0.137m`**，02 `0.007m` / 04 `0.011m`）<br>`sprint` 竞速同为 **4070 / 4070**（24 坡泊 `0.100m`） | 3230 / 4070<br>（泊车 4 题全超时） |

> 注：以上为离线闭环验证器实测结果；首次上真实 MetaCar 仿真平台前请务必先按 `TUNING_GUIDE.md` 完成 30 秒标定，并用 `diag_platform_log.py` 复核实车 CSV 日志。

---

## 四、推荐 4 周专科带队训练路线图

- **第 1 周（建立信心：看懂并跑通 L1）**
  - 命令行加 `--level 1`（或在 `tuning_panel.py` 暂将 `ALGO_LEVEL` 改为 `1`）；
  - 带学生只读 `tuning_panel.py` + `algorithms/` 中 5 个文件的 `L1` 函数；
  - 让学生亲手修改 `L1_CORNER_SPEED_TABLE` 和 `CORE_TUNING` 里的车速/跟车距，运行 `verify_all_levels.py --level 1` 观察分数和轨迹变化。
- **第 2 周（痛点驱动：逐模块升级到 L2）**
  - 课堂运行 `compare_levels.py --stress`，让学生看到纯 L1 在 13 环岛和 16 陡坡停车扣分的原因；
  - 通过 `--level 1 --steer L2`、`--speed L2` 等单模块开关逐个升级，亲眼观察每一项升级带来的指标变化！
- **第 3 周（专项攻坚：路口、超车与四类泊车）**
  - 用单题脚本 `s14 ~ s25` 逐题上训练平台实测，学会看终端末尾的 **`【运行自动体检报告】`** 并用 `tests/diag_platform_log.py` 分析 `logs/*.csv`；
  - 练习只改 `SCENE_OVERRIDES` 里的单题微调表，不碰底层代码。
- **第 4 周（决赛冲刺：切 L3 + 现场应急调参演练）**
  - 保持默认 `ALGO_LEVEL = 3`，实测单题满分档（`max_score`）与 5 道连续场景竞速档（`sprint`）；
  - 每名队员人手一份打印版 **`TUNING_GUIDE.md`**，模拟“航向反号 / 压线 / 丢 +10 加分 / 红灯停超 3m”做 3 分钟限时排障演练！

---

## 五、目录结构速览

```text
scenarios_27_tiered/
├─ STUDENT_TUTORIAL.md      # 【学生主教材】由总到分·从入门到决赛完整教程（含实训与答辩10问）
├─ tuning_panel.py          # 【决赛最常改】算法开关(默认L3) + 5项标定 + 8大核心参数 + 27题独立微调表
├─ TUNING_GUIDE.md          # 【可打印带进备赛区】决赛现场调参急诊手册
├─ config.py                # 配置加载器（汇总面板、命令行与环境变量，含 LQR/IDM/摩擦圆参数）
├─ main.py                  # 27 题统一自动调度入口（单题 + 5道连续场景切关复位 + sub_scenes 跨关预减速）
├─ algorithms/              # 【核心教学区】五大算法的 L1 / L2 / L3 阶梯对比实现
│  ├─ lateral.py            # 横向转向（后轴纯跟踪 -> 完整Stanley -> 车速调度LQR+样条前馈+转角滞后预测）
│  ├─ longitudinal.py       # 纵向控速（比例P -> 前馈+反算抗饱和PI -> 连续a_req+摩擦圆+PowertrainAdapter）
│  ├─ curve_speed.py        # 弯道降速（拐角查表 -> 外接圆扫描 -> 样条前向/后向两遍摩擦圆速度规划）
│  ├─ lane_change.py        # 换道轨迹（线性斜插 -> 余弦S曲线 -> Frenet航向匹配轨迹束+OBB+RSS间隙）
│  └─ parking_geom.py       # 泊车规划（科目二三步法 -> 自动拉直 -> 多候选四角OBB扫掠无碰撞优选）
├─ common/                  # 公共底座（9个文件）
│  ├─ geometry.py           # 走廊外-内-外最小曲率平滑 + O(N)三次样条与两遍速度规划 + SAT OBB
│  ├─ map_topology.py       # 静态地图/3D坡度/sub_scenes解析 + Dijkstra车道路由 + 四角边线防压
│  ├─ perception.py         # 三参考点分离 + [v,a]与障碍物卡尔曼滤波 + 真实反馈识别 + 后轴在线辨识
│  ├─ powertrain.py         # 【L3独占】非线性底盘逆动力学适配层（0.45s探测、1→2升挡破壁、动态制动上限）
│  ├─ controller.py         # PlanCmd 任务单与控制总成（按档位调度 L1/L2/L3）
│  ├─ base_scenario.py      # 父类6大积木（含 IDM 跟车与路口占用时间窗）+ AutoDiagnoser 自动体检
│  ├─ parking_base.py       # 21~24 泊车四阶段状态机与倒车二次后轴校准
│  └─ bev_viewer.py         # 可选 OpenCV 本地鸟瞰调试窗口（支持 q 退出与边线可视化）
├─ s01_straight.py ~ s27_cut_out.py   # 27 个单题独立脚本（每题可读、可单跑）
└─ tests/
   ├─ verify_all_levels.py  # 独立离线闭环打分器（支持 --level / --stress / --profile / 单模块覆盖）
   ├─ compare_levels.py     # L1 vs L2 vs L3 同屏教学对比工具
   └─ diag_platform_log.py  # 真实 MetaCar 平台 CSV 日志 30 秒自动体检脚本
```
