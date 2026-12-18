"""2.2(三) 与 2.3(三) 动态移动障碍物场景专用低冲击动力学与安全避障参数配置。"""

from __future__ import annotations

from dataclasses import dataclass

from vla_scenarios.config import VLAConfig


def make_stage3_vla_config(*, allow_cpu: bool = False, patrol_speed_override: float | None = None) -> VLAConfig:
    """生成专用于 2.2(三) / 2.3(三) 的低速平顺转向与高安全裕度 VLAConfig 实例（不修改原 config.py）。"""
    cfg = VLAConfig.from_env()
    cfg.require_gpu = not allow_cpu
    # RTX 5060 (8 GB WDDM) 上 MetaCar 3D 场景约占 6.8 GB 显存，单 CUDA 会话 (+299 MiB) 已足够 4 路高速推理，避免双工人显存翻倍触发 WDDM 降频
    cfg.yolo_cuda_workers = 1
    cfg.chassis_mode = "high_gain"

    # ---------- 专用于动态避障场景的柔和速度与加速度上下限（远离 30 km/h 与 5.0 m/s² 红线） ----------
    cfg.patrol_speed_mps = 2.55             # ~9.18 km/h，留足四维贝塞尔闪避时间窗口与高清侧拍帧率
    cfg.probe_speed_mps = 1.85
    cfg.patrol_max_accel_mps2 = 0.90        # 正向加速度上限压低至 0.90 m/s²，起步/出弯丝滑零抬头冲击
    cfg.patrol_max_decel_mps2 = 1.15        # 柔和轻刹下限 1.15 m/s²，杜绝急刹点头超限
    cfg.turn_a_lat_patrol_mps2 = 0.62       # 贝塞尔圆角过弯横向加速度上限 0.62 m/s²（3D 合加速度峰值 < 2.5 m/s²）
    cfg.turn_vec_acc_limit_mps2 = 2.05      # 转向摩擦圆合加速度预算
    cfg.emergency_decel_mps2 = 2.35
    cfg.total_acc_budget_mps2 = 2.35

    # ---------- 增强型碰撞体积安全裕度 ----------
    cfg.ego_collision_length_m = 4.88
    cfg.ego_collision_width_m = 1.98
    cfg.collision_stop_margin_m = 1.75
    cfg.collision_lat_pad_m = 0.30

    if patrol_speed_override is not None:
        cfg.patrol_speed_mps = min(cfg.hard_speed_ceiling_mps, max(1.5, float(patrol_speed_override)))
    return cfg


@dataclass(frozen=True)
class Stage3BezierParams:
    """三次贝塞尔曲线平滑转向、花瓣内侧补拍与移动 NPC 闪避核心几何参数。"""

    # 2.2(三) 40x40m 双环 NPC (r_inner≈10m, r_outer≈20m) 之间的无 NPC 顺流安全内枢半径比例
    s22_sanctuary_ratio: float = 0.168      # 40m -> ±6.72m（距 r=10m 内环 NPC 净空 >3.2m，距 r=20m 外环 >13m）
    # 2.3(三) 50x50m 外围/中环 NPC (r_mid≈10.8m, r_outer≈16~19.7m) 内侧的顺流安全内环半径比例
    s23_sanctuary_ratio: float = 0.152      # 50m -> ±7.60m（距 x≈10.7m 移动 NPC 保持 3.1m 净距，同时远离中心水马）
    ring_corner_cut_m: float = 4.6          # 三次贝塞尔圆角切角长度（峰值曲率 <=0.16 m⁻¹）
    petal_standoff_m: float = 4.95          # 花瓣内侧切向补拍黄金视距（远离外墙与外圈 NPC 走廊）
    petal_max_kappa: float = 0.30           # 阿克曼前轮转向舒适曲率上限
    evade_horizon_s: float = 4.2            # 移动 NPC 时空前瞻窗口 (s)
    evade_headon_dist_m: float = 24.5       # 逆向/斜交移动 NPC 提前贝塞尔变道触发距离 (m)
    evade_same_dir_dist_m: float = 15.5     # 同向追尾移动 NPC 提前贝塞尔让道触发距离 (m)
    gear_settle_hold_s: float = 0.48        # R<->D 换挡零速稳停互锁时长 (s)，根除带倒挡进前进状态被追尾
    speed_slew_up_mps2: float = 1.05        # 目标车速 S 曲线上升斜率上限 (m/s²)
    speed_slew_down_mps2: float = 1.45      # 目标车速 S 曲线下降斜率上限 (m/s²)
