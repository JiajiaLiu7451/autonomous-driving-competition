# 厂仓物流多车协同运输系统 (`factory_logistics`)

面向 `metacar-multiagent` (0.1.4) 厂仓物流协同运输赛题（v2 修订版规则）的自包含多车协同工程包：
- **保底 `v1`（基础版，1 运输车 + 1 信号车）**：自动启用 `safe_v1` 确定性低冲突分工，稳拿 6 项满分 **700 分** + 时间附加分；
- **冲刺 `v2 / v3`（标准/进阶版，2 运输车 + 2/3 信号车）**：自动启用 `sprint_v23` 在线 **A/O/C/I/M/P 六矩阵瓶颈指派（Makespan 最小化）** 流水线，并行推进 `A→B→C` 信号接力、10 m 动态路障扫描、必经点 `O`（300 分）、双泊位时间窗协同观测解锁、中央 6 m 互斥路口依次通行与 `D/E` 双泊位交付，冲刺 **1300 分 + 高额时间附加分**。

## 1. 环境安装

```powershell
pip install -r requirements.txt
# 线上或本地 Player 联调环境请确认已安装官方 SDK：
# pip install metacar-multiagent>=0.1.4
```

## 2. 启动命令

在包含 `factory_logistics/` 的目录（如项目根目录或匿名包的 `code/` 目录）执行：

```powershell
# 1) 连接官方多车任务 Player（默认主动连接 127.0.0.1:9100，自动识别 v1/v2/v3）
python -m factory_logistics.main

# 2) 若评测端要求脚本先监听端口等待 Player 连入握手：
python -m factory_logistics.main --listen --port 9100

# 3) 训练联调开启实时 2D 多车战术鸟瞰监控窗（正式评测请勿加 --bev 以保持零渲染开销）：
python -m factory_logistics.main --bev
```

## 3. 本地无平台离线闭环验收与单元测试

```powershell
# 一键闭环跑通 v1 (700分) / v2 (1300分) / v3 (1300分) 本地裁判沙盒
python -m factory_logistics.main --mock v1
python -m factory_logistics.main --mock v2
python -m factory_logistics.main --mock v3

# 运行全套单元测试与多随机种子回归测试
python -m unittest discover -s factory_logistics/tests -v
```

## 4. 生成匿名提交包

```powershell
python -m factory_logistics.scripts.package_submit --team-id AIC-2026-TEAMID --verify-clean-run
```
