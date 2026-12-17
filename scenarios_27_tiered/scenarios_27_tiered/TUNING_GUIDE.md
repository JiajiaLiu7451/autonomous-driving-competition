# 决赛现场调参急诊手册（专科组实战速查版）

> **记住一条铁律**：比赛现场 **不要乱改底层算法代码**！99% 的现场问题，只需要打开 **`scenarios_27_tiered/tuning_panel.py`** 改 1~2 个数字就能解决！

---

## 零、启动与运行代码速查（IDE 直接点击 vs 命令行）

> **三条操作铁律**：① 所有 `-m` 命令必须在**项目根目录**（包含 `scenarios_27_tiered/` 的上一级目录）运行，不要 `cd` 进子目录；② **先运行终端命令看到「等待平台连接」，再去网页点「启动场景」**；③ Windows 常用 `python`，Linux/macOS 常用 `python3`。

### 1. 直接点击运行 `main.py` 时，需要修改的参数

只需修改 `tuning_panel.py` 第 19 行的 `ALGO_LEVEL`（当前默认已设为 **`3`**，直接全模块以 L3 决赛高阶版启动）：

```python
ALGO_LEVEL: int = 3  # 1=L1基础直觉版 | 2=L2进阶稳健版 | 3=L3决赛高阶版（默认）
```

* 紧随其后的 `STEER_LEVEL`、`SPEED_LEVEL`、`CURVE_LEVEL`、`LANE_CHANGE_LEVEL`、`PARKING_LEVEL` 默认均为 `""`（自动跟随 `ALGO_LEVEL`），因此只需改这 **1 个参数**，直接点击运行 `main.py` 即可自动识别全部 27 道单一场景与 5 道连续场景。

### 2. 命令行运行方式（无需改代码，`--level` 优先级高于 `tuning_panel.py`）

```bash
# ① 模块方式运行（推荐，单题与 5 道连续场景通用；跑连续场景切勿加 --scene！）
python -m scenarios_27_tiered.main --level 3                   # 稳健满分档（保 0 扣分 + 每关 +10 分）
python -m scenarios_27_tiered.main --level 3 --profile sprint  # 连续场景竞速档（抢整段「时间附加分」）

# ② 直接执行脚本文件（等效）
python scenarios_27_tiered/main.py --level 3
python scenarios_27_tiered/s01_straight.py --level 3           # 单题直连 / 首次标定

# ③ 若当前终端默认 python 未激活 Conda / 虚拟环境，指定完整解释器路径即可：
.\.conda\python.exe -m scenarios_27_tiered.main --level 3
```

| 常用需求 | 命令示例 |
| --- | --- |
| 切换 L1 / L2 / L3 | `python -m scenarios_27_tiered.main --level 1`（或 `2` / `3`） |
| 强制指定某单一场景（如 21 垂直泊车） | `python -m scenarios_27_tiered.main --level 3 --scene 21` |
| 开启本地鸟瞰（BEV）调试窗口 | `python -m scenarios_27_tiered.main --level 3 --bev` |
| 单模块混合升级（如 L1 全局 + L3 转向） | `python -m scenarios_27_tiered.main --level 1 --steer L3` |
| 查看全部 27 场景编号与清单 | `python -m scenarios_27_tiered.main --list` |
| 跑完实车后 30 秒体检 CSV 日志 | `python scenarios_27_tiered/tests/diag_platform_log.py logs/xxx.csv` |

* **连续场景计分速记**：5 道基准用时分别为 **180s / 210s / 285s / 480s / 810s**，快于基准每省 1 秒加 `0.1` 分；过终点自动切下一关，超时自动复活回本关起点（总计时不清零）；**严禁乱用 `skip_level()`**（本关 0 分且清零整段全部时间附加分）。
* **完成标准速记**：01 直行等 16 道通行题**开过蓝色检查点即完赛，无需停车**；11/12/14/27 必须进目标车道终点；02/04/16/21~24 必须停稳且速度加速度为 0 **保持 5 秒**。

---

## 一、首次上平台：30 秒必做标定五步法

每次换新电脑、新赛题环境或正式决赛场，**先跑「01 车辆直行」做一次标定**（标好后 27 题同时生效）：

```bash
python scenarios_27_tiered/s01_straight.py --level 3
```

1. **看终端首帧 `[首帧标定自检]` 的夹角差**：
   - 应接近 `0°`（例如 `-2° ~ +2°`）。若恒定差 `±90°` 或 `180°` -> 改 `CALIBRATION["yaw_offset_deg"]`。
2. **看起步 1 秒后的 `[平台航向自检]`（`yaw_sign` 与 `steer_sign` 必须成对标定！）**：
   - 终端应打印 **`一致(OK)`**。真实 MetaCar 平台 `ori_z` 与数学右手系镜像反号，必须成对设为 **`yaw_sign = -1.0`、`steer_sign = -1.0`**（当前默认）；
   - 若换到标准右手仿真平台发现自检报反号、或车刚偏左方向盘反而继续往左冲出路边 -> 成对改回 **`yaw_sign = +1.0`、`steer_sign = +1.0`**！
3. **跑一趟「05 直角转弯」看转向幅度**：
   - 转不过去、偏外线 -> 把 `CALIBRATION["max_steer_rad"]` 调小（如 `0.58 -> 0.50`）；
   - 方向盘打得太猛、左右晃 -> 调大（如 `0.58 -> 0.66`）。
4. **定位点确认（三参考点自动分离）**：
   - 保持 `CALIBRATION["gnss_ref_mode"] = "auto"`（L2/L3 转弯 2 帧自动测出定位点在后轴还是车中心，前进与倒车统一换算到后轴跟踪、停车对准几何中心、红灯对准车头）；
   - 若仅用 **L1** 跑泊车且定位点在车中心，手动把 `"auto"` 改成 `"center"`。
5. **跑完立刻做 10 秒日志体检**：
   - 盯终端末尾 **`【运行自动体检报告】`**，或运行 `python scenarios_27_tiered/tests/diag_platform_log.py logs/最新日志.csv`，一键核查 `max_v`、`max_||a||`、压线峰值与升挡是否顺畅。

---

## 二、全库只需背会这 8 个全局参数（都在 `tuning_panel.py` 区域三）

| 参数名 | 人话含义 | 调大有什么效果 | 调小有什么效果 | 安全推荐范围 |
| --- | --- | --- | --- | :---: |
| `cruise_speed` | 直道巡航车速 (m/s) | 跑得更快（连续场景抢时间分） | 更稳，绝对不超速不压线 | `9.0 ~ 13.5` |
| `curve_comfort_lat_acc` | 过弯胆量 (m/s²) | 过弯速度更快（L3 受摩擦圆联锁） | 入弯自动降更慢，防压弯道实线 | `1.15 ~ 1.75` |
| `lookahead_scale` | 往前看多远（1.0=标准） | 直道更稳不画龙，但急弯易切内角 | 急弯贴线更紧，但太小会左右画龙 | `0.80 ~ 1.20` |
| `max_accel` / `comfort_decel` | 加减速上限 (m/s²) | 起步/刹车更快 | 更柔顺，**稳保每题 +10 平顺分** | 加速 `1.4~2.2`<br>刹车 `2.0~2.8` |
| `throttle_gain` | 油门灵敏度 | 车更有劲（解决爬坡慢/起步肉） | 油门更柔（防起步冲刺超速） | `0.18 ~ 0.30` |
| `brake_gain` | 刹车灵敏度 | 刹车更有力（解决停不住过线） | 刹车更柔（防点头触发 `\|\|a\|\|>5`） | `0.20 ~ 0.34` |
| `follow_target_gap` | 跟车静态基距 (m) | 离前车更远，绝对不扣 `<5m` 分 | 跟车更紧凑（L3 自动叠加 IDM 时距 `T·v`） | `6.0 ~ 7.5` |
| `red_light_stop_gap` | 红灯车头距停止线目标 (m) | 停得更靠后（远离停止线防闯红灯） | 停得更靠前（防停在 3m 外） | `1.20 ~ 1.80` |

---

## 三、决赛现场《扣分症状 -> 怎么改》急诊速查表

> 每次只改 **1 个参数**，改完立刻重测本题，不要一次乱改五六个！

| 平台训练记录 / 肉眼看到的扣分症状 | 第一优先修改（都在 `tuning_panel.py`） | 怎么改 & 改多少 |
| --- | --- | --- |
| **起步直行一会突然拐弯 / 越修越偏** | `CALIBRATION["yaw_sign"]` 与 `steer_sign` | 99% 是航向/转向镜像反号！看终端 `[平台航向自检]`，必须**成对切换**（MetaCar `-1/-1`，标准平台 `+1/+1`），并检查 `yaw_offset_deg` |
| **直道左右画龙（蛇形摆动）** | `CALIBRATION["max_steer_rad"]` 或 `lookahead_scale` | 调大 `max_steer_rad`（+0.06）或调大 `lookahead_scale`（+0.15）；L3 可在 `config.py` 微调 `lqr_r_steer`（+0.2） |
| **急弯切内侧实线**（如 05 直角弯、13 环岛） | `SCENE_OVERRIDES["题号"]["lookahead_scale"]` | **调小** `0.05 ~ 0.08`（看近一点），并确认 `ALGO_LEVEL = 3`（启用外-内-外走廊平滑 + 车速调度 LQR） |
| **弯道甩出外侧实线**（如 06 U弯、07 S弯、08 环弯、10 匝道） | `SCENE_OVERRIDES["题号"]["a_lat_override"]` | **调小** `0.15 ~ 0.25`（先降速最管用！） |
| **丢了每题 +10 平顺加分（合加速度 `\|\|a\|\| > 5`）** | `CORE_TUNING["max_accel"]` 和 `comfort_decel` | 官方判定看**合加速度 `√(a_lon²+a_lat²) ≤ 5`**！两项各调小 `0.3`；若在弯中急刹丢分，把 `a_lat_override` 降 `0.15`（L3 已内置摩擦圆联锁 `total_acc_budget=3.85`） |
| **普通路段报超速（>60 km/h 扣 10 分）** | `CORE_TUNING["cruise_speed"]` | **调小**至 `11.0 ~ 13.0` |
| **09 限速行驶超速扣分** | `SCENE_OVERRIDES["09"]["max_speed"]` | 保持 `<= 4.5`（16.2 km/h），或增大 `config.py` 的 `speed_sign_margin` 到 `1.1` |
| **03 车辆跟随报“间距 < 5m”扣 20 分** | `SCENE_OVERRIDES["03"]["follow_gap"]` | **调大** `0.5 ~ 1.0`（如 `6.6 -> 7.3`）；L3 已自动开启 IDM 恒定时距跟车 |
| **02 / 04 / 16 定点停车冲过头 / 停早了** | `SCENE_OVERRIDES["题号"]["stop_offset_m"]` | 冲过 0.2m 填 **`+0.20`**（提前停）；停早 0.2m 填 **`-0.20`**（往前多挪一点）；冲线还可略加 `brake_gain` (+0.03) |
| **16 上下坡驻车上坡爬不动 / 下坡冲线** | `ALGO_LEVEL = 3` 与 `throttle_gain` / `brake_gain` | L3 含 3D 地图坡度前瞻 + 连续 `g·sinθ` + 滞后防倒溜；上坡慢微增 `throttle_gain` (+0.03) |
| **18/19/25 红灯车头越线（闯红灯）或停在 3m 外** | `CORE_TUNING["red_light_stop_gap"]` | 越线调大（`1.50 -> 1.80`）；停在 3m 外调小（`1.50 -> 1.20`） |
| **21~24 泊车倒歪了 / 刮旁车 / 24 陡坡溜车** | 1) 确认 `ALGO_LEVEL = 3`<br>2) `SCENE_OVERRIDES["题号"]["reverse_speed"]` | L3 启用多候选四角 OBB 无碰撞优选 + 倒车速度 `<0.30 m/s` 门控防 24 题坡道溜车；必要时将 `reverse_speed` 调小至 `0.70 ~ 0.80` |
| **21~24 泊车时转弯半径偏大或偏小** | `SCENE_OVERRIDES["题号"]["turn_radius"]` | 擦内侧车角 -> 略调大（如 `4.80`）；车位对面过道窄 -> 略调小（如 `4.45`，勿低于 `4.40`） |
| **车速卡在 ~18 km/h 上不去（1→2 升挡墙）** | 确认 **`ALGO_LEVEL = 3`**（挂载 `PowertrainAdapter`） | L3 内置 0.45s 底盘速探与 1→2 挡短脉冲破壁；如为 L1/L2 练习可适当调大 `throttle_gain`（`0.22 -> 0.26`） |
| **连续场景未自动切关 / 一直按 01 直行跑** | 检查启动命令与日志 `active_id` | 确认用的是 **`python -m scenarios_27_tiered.main`** 且**没有加 `--scene`**；用 `diag_platform_log.py` 检查 `sub_scene` 切关记录 |
| **报错 `No module named 'scenarios_27_tiered'` / 端口被占用** | 终端当前目录 / 后台残留进程 | 退回**项目根目录**再跑 `-m` 命令；若报端口占用，先关掉之前未退出的脚本终端再重跑 |

> **跑完 3 秒看终端【运行自动体检报告】+ 10 秒跑 `diag_platform_log.py`**：盯住 3 个数字——`最高车速 ≤ 60 km/h`、`最大合加速度 ||a|| ≤ 5.0 m/s²`（建议 `≤ 4.5`）、`最大偏离中心 ≤ 0.75 m`；排障细查 `logs/*.csv` 的 `sub_scene / active_id / mode / reason` 列即可瞬间定位原因。

---

## 四、改一题不误伤其他 26 题的正确姿势

在 `tuning_panel.py` 最下面的 `SCENE_OVERRIDES` 里，每一题都有自己独立的一行，例如：

```python
SCENE_OVERRIDES = {
    ...
    "05": {"max_speed": 9.0, "a_lat_override": 1.05, "lookahead_scale": 0.62},  # 只影响第 05 题！
    "16": {"max_speed": 6.0, "stop_offset_m": 0.0},                             # 只影响第 16 题！
    "24": {"reverse_speed": 0.80, "turn_radius": 4.65},                         # 只影响第 24 题！
}
```

- **原则**：如果是全部题目都偏快/都刹不住 -> 改**区域三 `CORE_TUNING`**；如果只有第 05 题压线或只有第 16 题停早了 15 厘米 -> **只改 `SCENE_OVERRIDES` 对应的那一行**！
- 改完任何参数后，立刻在终端花 3 秒跑一遍离线回归自检，确认没有手滑改坏语法或其他题目：
  ```bash
  python scenarios_27_tiered/tests/verify_all_levels.py --level 3 --stress
  ```

---

## 五、赛前 5 分钟提交检查清单

1. `tuning_panel.py` 中 `ALGO_LEVEL = 3`（单模块开关全部留空 `""`），且 `CALIBRATION["yaw_sign"]` 与 `steer_sign` 已按决赛实车平台核验为成对值；
2. 跑通 `python -m compileall -q scenarios_27_tiered`（零语法错误）；
3. 跑通 `python scenarios_27_tiered/tests/verify_all_levels.py --level 3 --stress`（27 题 4070 / 4070 满分）；
4. 检查提交压缩包内 **不含 `logs/`、`tests/`、`docs/`、`*.md`、`*.docx`、`build_student_docx.py`、`__pycache__/`，且绝对不含姓名/学校/指导老师字样**（匿名红线！）。
