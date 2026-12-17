"""厂仓物流多车协同全局配置、异构车型物理参数与安全红线阈值。"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any

TRUCK_ROLE_KEYWORDS = (
    "运输",
    "卡车",
    "货车",
    "重卡",
    "truck",
    "transport",
    "cargo",
    "carrier",
    "delivery",
    "heavy",
    "lorry",
    "freight",
    "tractor",
)

SIGNAL_ROLE_KEYWORDS = (
    "信号",
    "引导",
    "侦察",
    "观测",
    "小车",
    "轿车",
    "signal",
    "scout",
    "beacon",
    "observer",
    "recon",
    "patrol",
    "guide",
    "probe",
    "sedan",
    "suv",
    "passenger",
    "light",
    "aux",
    "support",
    "info",
)


def normalize_role(
    raw_role: Any,
    vehicle_id: str = "",
    *,
    display_name: str = "",
    length_m: Any = None,
    width_m: Any = None,
    default_role: str = "truck",
) -> str:
    """将不同场景/SDK 版本的车辆角色统一归一化为 `'truck'` 或 `'signal'`（优先中文显示名 -> 角色枚举 -> ID -> 车身物理尺寸）。"""
    disp = str(display_name or "").strip().lower()
    if disp:
        if any(k in disp for k in SIGNAL_ROLE_KEYWORDS):
            return "signal"
        if any(k in disp for k in TRUCK_ROLE_KEYWORDS):
            return "truck"

    text = str(raw_role or "").strip().lower()
    if text:
        if any(k in text for k in SIGNAL_ROLE_KEYWORDS) or text == "car":
            return "signal"
        if any(k in text for k in TRUCK_ROLE_KEYWORDS):
            return "truck"

    vid = str(vehicle_id or "").strip().lower()
    if vid:
        if any(k in vid for k in ("signal", "sig_", "scout", "beacon", "s1", "s2", "s3")):
            return "signal"
        if any(k in vid for k in ("truck", "trans", "cargo", "t1", "t2")):
            return "truck"

    # 物理几何尺寸兜底：运输卡车车长通常 >=6.0m / 车宽 >=2.3m，信号轿车车长 ~4.6m / 车宽 ~1.9m
    try:
        fl = float(length_m) if length_m is not None else 0.0
    except (TypeError, ValueError):
        fl = 0.0
    try:
        fw = float(width_m) if width_m is not None else 0.0
    except (TypeError, ValueError):
        fw = 0.0
    if fl > 1.0 or fw > 0.5:
        if (0.5 < fl < 5.65) and (fw <= 0.5 or fw < 2.22):
            return "signal"
        if fl >= 5.65 or fw >= 2.22:
            return "truck"

    return "signal" if default_role == "signal" else "truck"


def is_truck_role(role: str) -> bool:
    return normalize_role(role) == "truck"


@dataclass
class VehicleProfile:
    """单车异构物理尺寸与运动学能力画像（优先由静态场景数据在线填充）。"""

    vehicle_id: str
    role: str = "truck"  # "truck" | "signal"
    display_name: str = ""
    length: float = 6.80
    width: float = 2.50
    height: float = 2.80
    wheelbase: float = 4.20
    max_speed_mps: float = 12.50
    max_steer_rad: float = 0.58
    gnss_ref_mode: str = "center"  # "center" | "rear"

    @property
    def is_truck(self) -> bool:
        return self.role == "truck"

    @property
    def half_length(self) -> float:
        return 0.5 * self.length

    @property
    def half_width(self) -> float:
        return 0.5 * self.width

    @property
    def center_to_rear_m(self) -> float:
        return 0.34 * self.length

    @classmethod
    def from_static_vehicle(cls, raw: Any, default_id: str = "veh_0") -> "VehicleProfile":
        if isinstance(raw, dict):
            get = raw.get
        else:
            get = lambda k, d=None: getattr(raw, k, d)

        vid = str(get("vehicle_id", None) or get("id", None) or default_id)
        disp = str(get("display_name", None) or "")
        raw_len = get("length_m", None)
        if raw_len is None:
            raw_len = get("length", None)
        raw_wid = get("width_m", None)
        if raw_wid is None:
            raw_wid = get("width", None)
        raw_role = get("role", None)
        if not raw_role:
            raw_role = get("vehicle_type", None)
        role = normalize_role(
            raw_role,
            vid,
            display_name=disp,
            length_m=raw_len,
            width_m=raw_wid,
        )
        if role == "truck":
            def_len, def_wid, def_h, def_wb, def_vmax, def_steer = 6.80, 2.50, 2.90, 4.20, 12.50, 0.56
        else:
            def_len, def_wid, def_h, def_wb, def_vmax, def_steer = 4.60, 1.92, 1.55, 2.85, 14.20, 0.465

        length = float(raw_len or def_len)
        width = float(raw_wid or def_wid)
        height = float(get("height_m", None) or get("height", None) or def_h)
        wheelbase = float(get("wheelbase_m", None) or get("wheelbase", None) or max(1.8, 0.61 * length if role == "truck" else def_wb))
        max_speed = float(get("maximum_speed_mps", None) or get("max_speed", None) or get("max_speed_mps", None) or def_vmax)
        if max_speed > 28.0:
            # 若上游给的是 km/h（如 60.0），自动折算为 m/s
            max_speed = max_speed / 3.6
        raw_max_steer = get("max_steer_rad", None)
        if raw_max_steer is None and get("max_steer_deg", None) is not None:
            raw_max_steer = math.radians(float(get("max_steer_deg")))
        max_steer = float(raw_max_steer or def_steer)
        if role == "truck" and length < 5.5:
            # MetaCar 实景运输车 (Cargo ~4.67x1.88m)：362 帧满舵实测物理最小转弯半径 R_min≈9.25~9.44m (L=4.08, delta_max=0.416)
            length = max(length, 4.88)
            width = max(width, 2.02)
            wheelbase = max(wheelbase, 4.08)
            if raw_max_steer is None:
                max_steer = min(max_steer, 0.416)
        elif role != "truck" and raw_max_steer is None:
            # MetaCar 实景信号车 (Patrol ~4.70x1.82m)：231 帧满舵实测物理最小转弯半径 R_min≈5.76~5.99m (L=2.85, delta_max=0.456)
            wheelbase = max(wheelbase, 2.85)
            max_steer = min(max_steer, 0.458)
        return cls(
            vehicle_id=vid,
            role=role,
            display_name=disp,
            length=max(2.5, length),
            width=max(1.4, width),
            height=max(1.0, height),
            wheelbase=max(1.5, min(max(length * 0.85, 4.15), wheelbase)),
            max_speed_mps=max(3.0, max_speed),
            max_steer_rad=max(0.35, min(0.85, max_steer)),
        )


@dataclass
class LogisticsConfig:
    """厂仓物流多车协同算法总控配置。"""

    # 会话连接参数（兼容 metacar-multiagent 0.1.4）
    host: str = "127.0.0.1"
    port: int = 9100
    timeout_s: float = 5.0
    listen: bool = False
    listen_timeout_s: float = 600.0
    connect_wait_s: float = 240.0               # 主动连接模式下等待 Player 就绪的最大自动重试秒数
    yaw_sign: float = 0.0                       # 0.0=自动标定 (兼容 MetaCar 左手系 ori_z=-1 与标准右手系=+1)
    steer_sign: float = 0.0                     # 0.0=自动标定 (与坐标系/实车转向闭环极性同步)

    # 调度策略档位: "auto" (1卡+1轿自动切 safe_v1，>=2卡切 sprint_v23) | "safe_v1" | "sprint_v23"
    strategy: str = "auto"

    # 速度红线（v2 规则：全局 >60km/h=16.67m/s 达 0.5s 扣 50；15km/h 限速区 >15.5km/h=4.31m/s 达 0.5s 扣 50）
    hard_speed_ceiling_mps: float = 14.50       # 52.2 km/h 安全上限
    cruise_speed_truck_mps: float = 9.20        # 运输车干线巡航速度
    cruise_speed_signal_mps: float = 11.40      # 信号车干线巡航速度 (兼顾 <100s 满分时间冲刺与 7.5Hz 多车横向高阻尼稳定)
    roundabout_speed_mps: float = 4.60          # 三车道环岛通行速度
    junction_cross_speed_mps: float = 4.20      # 中央 6m 互斥区通过速度
    narrow_gate_speed_mps: float = 2.05         # 3.17m~4.17m 窄口精确穿门速度 (<=2.2 m/s)
    berth_approach_speed_mps: float = 1.65      # 泊位进坪与入位速度
    reverse_dock_speed_mps: float = 1.15        # 单次倒车修姿速度
    speed_zone_limit_mps: float = 3.85          # 13.86 km/h < 15.5 km/h
    zone_entry_warning_m: float = 22.50         # 提前 22.5m 平顺降速（覆盖官方 20m 预警带）

    # 加速度红线（v2 规则：|a| > 5.0 m/s² 持续 0.5s 扣 50）
    max_accel_mps2: float = 2.60
    comfort_decel_mps2: float = 2.50
    max_decel_mps2: float = 3.70                # 常规控制最大减速度 < 5.0
    shield_emergency_decel_mps2: float = 4.40   # 安全盾紧急制动仍控在 5.0 内，仅贴墙最后一刻满刹
    a_lat_max_mps2: float = 2.35                # 弯道侧向加速度预算

    # 窄口对线与实线防压线参数（黄实线/边线接触 0.1s 即扣 50 分）
    narrow_detect_width_m: float = 4.65         # 有效通道净宽 <= 4.65m 进入窄口穿门模式
    narrow_align_lead_m: float = 18.0           # 窄口前 18m 启动五次多项式横向平滑对线
    narrow_hold_tail_m: float = 3.5             # 车尾完全驶出窄口 3.5m 后恢复中心线
    solid_line_margin_m: float = 0.32           # 常规路段四角距黄实线/边线最小安全裕度
    obstacle_inflate_margin_m: float = 0.16     # 窄口内障碍物最小净空保护垫

    # 六类任务交互与得分判定安全余量
    observation_radius_m: float = 30.0          # 平台除信号灯外的感知半径
    signal_interact_radius_m: float = 2.55      # 现场信号 key_visible 触发半径 <= 3.0m
    scan_interact_radius_m: float = 8.80        # 动态路障扫描半径 <= 10.0m
    scan_safe_closed_buffer_m: float = 4.50     # 扫描时距东段封闭边界最小安全驻停距离
    mutex_zone_radius_m: float = 6.00           # 中央路口 6m 互斥控制区基准半径
    signal_car_mutex_ban_radius_m: float = 10.5 # 信号车零信任硬空气墙禁入半径
    stopline_halt_min_m: float = 0.70           # 申请 request_entry 时车头距停止线最小距离
    stopline_halt_max_m: float = 2.60           # 申请 request_entry 时车头距停止线最大距离
    green_light_min_remain_s: float = 3.00      # 进路口所需最小绿灯余量，杜绝闯黄/红灯 (-50)
    checkpoint_o_radius_m: float = 2.20         # 必经点 O 判定半径 <= 3.0m
    checkpoint_o_hold_s: float = 0.75           # 必经点 O 保持时长 >= 0.5s
    berth_deliver_radius_m: float = 2.35        # 泊位交付最大允许半径 < 3.0m
    berth_primary_target_tol_m: float = 0.72    # 顺向一把入位目标中心容差 (<= 0.80m)
    co_observe_standoff_m: float = 24.5         # 信号车外围协同补观测驻点距离 (22~28m < 30m)
    observation_window_ttl_s: float = 25.0      # 双车协同观测有效时间窗保守估计

    # 多车防互撞、时序窗口与异常恢复
    ego_follow_min_gap_m: float = 7.20          # 同车道自车队列最小静态间距
    ego_follow_time_headway_s: float = 1.45     # 同车道自车跟驰时距
    dynamic_predict_horizon_s: float = 5.0      # 矩阵 P 动态障碍恒速外推时域
    dynamic_predict_step_s: float = 0.25        # 矩阵 P 采样步长
    stall_reassign_timeout_s: float = 8.0       # 单车受阻超时自动改派阈值
    stall_disp_thresh_m: float = 0.50           # 受阻位移判定阈值
    interact_retry_cooldown_s: float = 0.60     # interact(granted=False) 最小重试冷却
    episode_time_limit_s: float = 600.0         # 官方单局总时限 600s

    # 日志与调试
    enable_bev: bool = False
    log_dir: str = "factory_logistics/logs"
    control_hz: float = 25.0

    vehicle_profiles: dict[str, VehicleProfile] = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> "LogisticsConfig":
        cfg = cls()
        if os.environ.get("LOGISTICS_HOST"):
            cfg.host = os.environ["LOGISTICS_HOST"].strip()
        if os.environ.get("LOGISTICS_PORT"):
            cfg.port = int(os.environ["LOGISTICS_PORT"])
        if os.environ.get("LOGISTICS_STRATEGY"):
            cfg.strategy = os.environ["LOGISTICS_STRATEGY"].strip().lower()
        return cfg
