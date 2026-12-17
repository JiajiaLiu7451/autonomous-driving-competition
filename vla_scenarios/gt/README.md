# VLA 真值标注（Ground Truth）使用说明

本目录用于存放各子场景的真值 GT 文件，配合 `tools/score_run.py` 与 `tools/replay_eval.py` 实现逐车、逐规则的自动评分与失分归因（区分“从未读出 / 低分被压 / 高分被过滤 / 区域规则误判 / OCR 错识 / 轨迹分裂 DUPLICATE”）。

## 1. 文件命名与自动匹配

- 运行快照导出时会记录平台 `sub_scene_name`（见日志或 `*_snapshot.json` 的 `sub_scene_name` 字段）。
- 将真值文件命名为 **`vla_scenarios/gt/<sub_scene_name>.json`** 即可在实车运行结束或离线回放时被自动匹配。
- 也可以显式通过命令行指定任意 GT 文件：
  - 实车运行：`python -m vla_scenarios.main --record --gt vla_scenarios/gt/your_gt.json`
  - 离线评分：`python -m vla_scenarios.tools.score_run vla_scenarios/logs/xxx_snapshot.json --gt vla_scenarios/gt/your_gt.json`
  - 离线回放：`python -m vla_scenarios.tools.replay_eval vla_scenarios/recordings/xxx --gt vla_scenarios/gt/your_gt.json`

> [!WARNING]
> **随机布局核对**：若同一子场景每次启动时车辆摆放、车牌编号或 2.3 规则内容会随机变化，自动按 `sub_scene_name` 匹配的静态 GT 可能与当轮不符，请先跑两轮对比确认后再信任自动分数。

## 2. 2.2 违停区 GT 格式（参考 `_template_22.json`）

- 必填字段：`task_kind` (`"2.2"`)、`violating_sticker_ids`（所有应当上报的违停车贴纸编号列表）。
- 强烈建议填写：`vehicles` 列出场内全部静态带编号车（含合法停放车），坐标 `x`/`y` 不确定可写 `null`。填写完整 `vehicles` 后，诊断器可严格区分 **漏标合法车被误报 (`FP_ZONE_OR_RULE`)** 与 **OCR 读错编号 (`FP_OCR_MISREAD`)**。

## 3. 2.3 功能区 GT 格式（参考 `_template_23.json`）

- 必填字段：`task_kind` (`"2.3"`)、`rules`（每条规则如 `R01`/`R02` 对应的 `raw_text` 与 `violating_sticker_ids`；也可使用 `violations_by_rule`）。
- 规则判定语义：颜色默认指 **车身油漆颜色**（`body_color`），车辆编号可同时从车顶黄色标识牌或车身侧面涂装读取。
