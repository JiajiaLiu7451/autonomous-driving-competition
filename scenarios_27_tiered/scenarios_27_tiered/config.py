"""完整配置对象构建器：自动读取 `tuning_panel.py` 与环境变量，支持一键切换 L1/L2/L3 与竞速档。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace

from . import tuning_panel as TP


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_str(name: str, default: str) -> str:
    raw = os.environ.get(name)
    return raw.strip() if raw and raw.strip() else default


def _norm_level(val: str | int, fallback_int: int) -> str:
    if isinstance(val, int):
        return f"L{max(1, min(3, val))}"
    s = str(val or "").strip().upper()
    if s in ("1", "L1"):
        return "L1"
    if s in ("2", "L2"):
        return "L2"
    if s in ("3", "L3"):
        return "L3"
    return f"L{max(1, min(3, fallback_int))}"


@dataclass
class TieredConfig:
    """27 个场景元素阶梯版统一配置（优先从 `tuning_panel.py` 读取，支持命令行与环境变量覆盖）。"""

    # ---------- 1. 算法阶梯等级（L1基础 / L2进阶 / L3高阶） ----------
    algo_level: int = 1
    steer_level: str = "L1"
    speed_level: str = "L1"
    curve_level: str = "L1"
    lane_change_level: str = "L1"
    parking_level: str = "L1"

    # ---------- 2. 运行档位与实车标定 ----------
    profile: str = "max_score"           # "max_score"（稳拿满分） | "sprint"（连续场景抢时间分）
    steer_sign: float = 1.0              # 方向盘正负号：+1.0 或 -1.0
    yaw_offset_deg: float = 0.0          # 航向零点偏置 (度)
    yaw_sign: float = 1.0                # 航向角正负号：+1.0 标准右手 | -1.0 平台 ori_z 镜像反号
    wheelbase: float = 2.80              # 轴距 (m)
    max_steer_rad: float = 0.58          # 方向盘打满对应前轮转角 (rad)
    gnss_ref_mode: str = "auto"          # "auto" | "rear" | "center"
    default_length: float = 4.60         # 默认车长 (m)
    default_width: float = 1.92          # 默认车宽 (m)

    # ---------- 3. 满分红线与基础车速 ----------
    max_accel: float = 1.80              # 常规最大加速度 (m/s^2)
    comfort_decel: float = 2.40          # 常规舒适减速度 (m/s^2)
    emergency_decel: float = 4.00        # 紧急避险最大减速度 (m/s^2)，严守 < 5.0 红线
    max_jerk: float = 8.0                # 加加速度限幅 (m/s^3)（L2/L3用）

    hard_speed_ceiling: float = 15.6     # 绝对硬限速 (56.1 km/h < 60 km/h)
    cruise_speed: float = 11.2           # 默认直道巡航车速 (m/s)
    speed_sign_margin: float = 0.90      # 09 限速牌安全余量 (m/s)
    a_lat_max: float = 1.45              # 弯道最大横向加速度 (m/s^2)
    solid_line_margin: float = 0.32      # 车身边缘距实线安全净距 (m)

    # ---------- 4. 横向与纵向增益（高级参数，一般不用动） ----------
    lookahead_min: float = 4.2
    lookahead_gain: float = 0.42
    lookahead_max: float = 15.0
    lookahead_scale: float = 1.00
    stanley_k: float = 1.15              # L2 Stanley 横向纠偏增益
    stanley_heading_gain: float = 0.65   # L2 Stanley 航向误差增益
    max_steer_rate: float = 2.4          # 方向盘最大转速 (1/s)
    steer_predict_dt: float = 0.12       # L3 横向执行器滞后预测时间常数 (s)
    lqr_q_lat: float = 2.60              # L3 后轴 LQR 横向误差权重
    lqr_q_yaw: float = 4.20              # L3 后轴 LQR 航向误差权重
    lqr_r_steer: float = 1.15            # L3 后轴 LQR 转向控制权重

    kp_v: float = 1.15                   # 速度比例增益（L1/L2/L3 共用）
    ki_v: float = 0.18                   # 速度积分增益（L2/L3用）
    kd_v: float = 0.04                   # 速度微分增益（L3用）
    throttle_gain: float = 0.22          # 油门灵敏度
    brake_gain: float = 0.26             # 刹车灵敏度
    long_lag_comp_s: float = 0.18        # L3 纵向滞后提前量 (s)
    total_acc_budget: float = 3.85       # L3 摩擦圆合加速度预算 ||a|| <= budget < 5.0 (m/s^2)
    idm_time_headway: float = 0.85       # L3 IDM 跟车安全时距 T (s)
    chassis_mode: str = "auto"           # L3 底盘适配器模式: "auto" | "high_gain" | "linear"

    # ---------- 5. 专项场景阈值 ----------
    stop_pos_tol: float = 0.04           # 定点停车内部精度目标 (m)
    stop_hold_seconds: float = 5.35      # 停稳保持时长 (s)
    follow_min_gap: float = 5.0          # 03 跟车扣分红线 (m)
    follow_target_gap: float = 6.6       # 03 目标净车距 (m)
    s04_stop_mode: str = "center_5m"     # 04 停车口径："center_5m" | "stop_line" | "bumper_5m"
    red_light_stop_front_gap: float = 1.50  # 红灯停车目标：车头距停止线 (m)
    yellow_safe_pass_time: float = 2.5   # 黄/尾绿安全过线时间阈值 (s)
    pedestrian_safe_radius: float = 5.5  # 20 行人避让保护半径 (m)
    parking_approach_speed: float = 2.2  # 泊车寻位车速 (m/s)
    parking_maneuver_speed: float = 0.90 # 泊车倒车车速 (m/s)
    parking_turn_radius: float = 4.65    # 泊车最小规划转弯半径 (m)

    # ---------- 6. L1 查表与单题覆盖 ----------
    l1_corner_table: list[tuple[float, float, str]] = field(default_factory=lambda: list(TP.L1_CORNER_SPEED_TABLE))
    scene_overrides: dict[str, dict[str, float]] = field(
        default_factory=lambda: {k: dict(v) for k, v in TP.SCENE_OVERRIDES.items()}
    )

    # ---------- 7. 日志、诊断与可视化 ----------
    log_dir: str = "logs"
    log_every: int = 5
    enable_bev: bool = False
    enable_diagnosis: bool = True

    def scene_param(self, sid: str, key: str, default: float) -> float:
        """读取单题覆盖参数（优先取 `tuning_panel.SCENE_OVERRIDES[sid][key]`）。"""
        ov = self.scene_overrides.get(sid)
        if ov is not None and key in ov:
            return float(ov[key])
        return default

    def summary_tag(self) -> str:
        """打印简明算法组合标签，例如 'L1(全基础)' 或 'L1[转向L2,控速L3]'。"""
        mods = {
            "转向": self.steer_level,
            "控速": self.speed_level,
            "弯速": self.curve_level,
            "变道": self.lane_change_level,
            "泊车": self.parking_level,
        }
        base = f"L{self.algo_level}"
        diffs = [f"{k}{v}" for k, v in mods.items() if v != base]
        if not diffs:
            names = {"L1": "基础易懂版", "L2": "进阶稳健版", "L3": "决赛高阶版"}
            return f"{base}({names.get(base, base)})"
        return f"{base}[混合:{','.join(diffs)}]"


def make_config(
    level: int | None = None,
    profile: str | None = None,
    module_levels: dict[str, str] | None = None,
) -> TieredConfig:
    """构建配置：优先级 命令行入参 > 环境变量 SCT_* > tuning_panel.py 默认值。"""
    base_lv = int(_env_float("SCT_LEVEL", float(TP.ALGO_LEVEL)))
    if level is not None:
        base_lv = max(1, min(3, int(level)))
    else:
        base_lv = max(1, min(3, base_lv))

    ml = module_levels or {}
    steer_lv = _norm_level(ml.get("steer") or _env_str("SCT_STEER_LEVEL", TP.STEER_LEVEL), base_lv)
    speed_lv = _norm_level(ml.get("speed") or _env_str("SCT_SPEED_LEVEL", TP.SPEED_LEVEL), base_lv)
    curve_lv = _norm_level(ml.get("curve") or _env_str("SCT_CURVE_LEVEL", TP.CURVE_LEVEL), base_lv)
    lc_lv = _norm_level(ml.get("lane_change") or _env_str("SCT_LC_LEVEL", TP.LANE_CHANGE_LEVEL), base_lv)
    park_lv = _norm_level(ml.get("parking") or _env_str("SCT_PARK_LEVEL", TP.PARKING_LEVEL), base_lv)

    cfg = TieredConfig(
        algo_level=base_lv,
        steer_level=steer_lv,
        speed_level=speed_lv,
        curve_level=curve_lv,
        lane_change_level=lc_lv,
        parking_level=park_lv,
        profile=_env_str("SCT_PROFILE", profile or "max_score").lower(),
        steer_sign=_env_float("SCT_STEER_SIGN", float(TP.CALIBRATION["steer_sign"])),
        yaw_offset_deg=_env_float("SCT_YAW_OFFSET", float(TP.CALIBRATION["yaw_offset_deg"])),
        yaw_sign=_env_float("SCT_YAW_SIGN", float(TP.CALIBRATION.get("yaw_sign", 1.0))),
        max_steer_rad=_env_float("SCT_MAX_STEER", float(TP.CALIBRATION["max_steer_rad"])),
        gnss_ref_mode=_env_str("SCT_GNSS_REF", str(TP.CALIBRATION["gnss_ref_mode"])).lower(),
        cruise_speed=_env_float("SCT_CRUISE_V", float(TP.CORE_TUNING["cruise_speed"])),
        a_lat_max=_env_float("SCT_A_LAT", float(TP.CORE_TUNING["curve_comfort_lat_acc"])),
        lookahead_scale=_env_float("SCT_LD_SCALE", float(TP.CORE_TUNING["lookahead_scale"])),
        max_accel=_env_float("SCT_MAX_ACC", float(TP.CORE_TUNING["max_accel"])),
        comfort_decel=_env_float("SCT_COMFORT_DEC", float(TP.CORE_TUNING["comfort_decel"])),
        throttle_gain=_env_float("SCT_THROTTLE_GAIN", float(TP.CORE_TUNING["throttle_gain"])),
        brake_gain=_env_float("SCT_BRAKE_GAIN", float(TP.CORE_TUNING["brake_gain"])),
        follow_target_gap=_env_float("SCT_FOLLOW_GAP", float(TP.CORE_TUNING["follow_target_gap"])),
        red_light_stop_front_gap=_env_float("SCT_STOP_LINE_GAP", float(TP.CORE_TUNING["red_light_stop_gap"])),
        parking_maneuver_speed=_env_float("SCT_PARK_REV_V", float(TP.CORE_TUNING["parking_reverse_speed"])),
        chassis_mode=_env_str("SCT_CHASSIS_MODE", "auto").lower(),
        log_dir=_env_str("SCT_LOG_DIR", "logs"),
        log_every=max(1, int(_env_float("SCT_LOG_EVERY", 5.0))),
        enable_bev=os.environ.get("SCT_BEV", "0") == "1",
    )

    if cfg.profile == "sprint":
        # 连续场景竞速档：严守不超速(<60km/h)且 |a|<=5，提高巡航与过弯速度抢时间分
        cfg = replace(
            cfg,
            cruise_speed=14.4,
            a_lat_max=2.05,
            max_accel=2.35,
            comfort_decel=2.95,
            speed_sign_margin=0.65,
            follow_target_gap=5.9,
            parking_approach_speed=2.8,
            parking_maneuver_speed=1.15,
            total_acc_budget=4.30,
        )
    return cfg


CFG = make_config()
