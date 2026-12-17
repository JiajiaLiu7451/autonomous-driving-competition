"""VLA 全局配置：严格锁死 30km/h、|a|<=5m/s²、无碰撞红线，并集中管理标定参数与离线模型路径。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = PACKAGE_ROOT.parent
MODELS_DIR = PACKAGE_ROOT / "models"
CAPTURES_DIR = PACKAGE_ROOT / "captures"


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


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    return default


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return max(lo, min(hi, int(raw.strip())))
    except ValueError:
        return default


@dataclass
class VLAConfig:
    """VLA 场景统一参数配置（首轮由平台探针实测标定后更新相机/贴纸参数）。"""

    # ---------- 1. 实车平台标定（默认沿用 scenarios_27_tiered 实测验证值） ----------
    yaw_sign: float = -1.0          # MetaCar 实车 ori_z 与标准右手坐标系镜像反号
    steer_sign: float = -1.0        # 与 yaw_sign 成对使用：-1/-1（真实平台）或 +1/+1（右手仿真桩）
    yaw_offset_deg: float = 0.0
    max_steer_rad: float = 0.58
    wheelbase: float = 2.80
    gnss_ref_mode: str = "auto"
    chassis_mode: str = "auto"      # "auto" | "high_gain" | "linear"（main.py 连接实车时默认切 high_gain）

    # ---------- 2. 评分红线与安全驾驶包络 ----------
    # 通用扣分红线：>30 km/h (-50)、|a|>5 m/s² (-50)、碰撞 (-100)
    hard_speed_ceiling_mps: float = 7.88    # 28.37 km/h < 30.0 km/h（预留 1.6 km/h 控速余量）
    cruise_speed_mps: float = 7.20          # 2.1 直道常规巡航（25.9 km/h）
    patrol_speed_mps: float = 3.55          # 2.2/2.3 空旷直道稳健提速至 ~12.8 km/h（靠近未读车仍降至 ~7.7 km/h，严守 raw |a|<4.2）
    probe_speed_mps: float = 2.05           # 阶段一探针安全慢巡速度
    max_accel_mps2: float = 1.35            # 2.1 常规加速上限
    comfort_decel_mps2: float = 1.65        # 2.1 常规减速上限
    emergency_decel_mps2: float = 2.60      # 紧急避险减速上限（严守 < 5.0）
    total_acc_budget_mps2: float = 2.60     # L3 摩擦圆合加速度预算
    a_lat_max_mps2: float = 1.15            # 2.1 弯道横向加速度上限
    patrol_max_accel_mps2: float = 1.05     # 2.2/2.3 正向加速度上限（大幅远离 +5.0 m/s² 红线）
    patrol_max_decel_mps2: float = 1.30     # 2.2/2.3 制动减速度下限（柔和轻刹，消除点头冲击）
    turn_a_lat_patrol_mps2: float = 0.70    # 2.2/2.3 园区急弯横向加速度上限（消除转向 3D 合加速度超限）
    turn_vec_acc_limit_mps2: float = 2.35   # 2.2/2.3 转向摩擦圆纵横合加速度上限

    # ---------- 3. 防撞与路径规划参数 ----------
    ego_collision_length_m: float = 4.82    # 自车物理有向碰撞盒车长 (m)
    ego_collision_width_m: float = 1.94     # 自车物理有向碰撞盒车宽 (m)
    vehicle_plan_inflate_m: float = 1.70    # 保持 437.97 基线 1.70m A* 安全膨胀半径
    collision_stop_margin_m: float = 1.60   # 前向碰撞盾停车净距 (m)
    collision_lat_pad_m: float = 0.25       # 车身左右额外防刮蹭净距 (m)
    building_inflate_m: float = 1.65        # A* 建筑膨胀半径 (车宽/2 + 安全余量)
    grid_resolution_m: float = 0.80         # A* 占用栅格分辨率 (m)

    # ---------- 4. 相机与视觉通道（阶段一探针将自动核验并记录真实 ID） ----------
    # 实测核验（动态按 ori_z 推导，此处仅作人类可读提示）：0=前视, 1=右视(90°), 2=左视(270°), 3=后视(180°)
    camera_color_order: str = "BGR"
    front_cam_hints: tuple[str, ...] = ("front", "forward", "main", "0")
    right_cam_hints: tuple[str, ...] = ("right", "side_r", "1")
    left_cam_hints: tuple[str, ...] = ("left", "side_l", "2")
    rear_cam_hints: tuple[str, ...] = ("rear", "back", "3")

    # ---------- 5. 离线模型目录（正式封存评测全本地加载） ----------
    models_dir: Path = field(default_factory=lambda: MODELS_DIR)
    ocr_models_dir: Path = field(default_factory=lambda: MODELS_DIR / "ocr")
    det_model_path: Path = field(default_factory=lambda: MODELS_DIR / "det" / "yolov8n.onnx")
    captures_dir: Path = field(default_factory=lambda: CAPTURES_DIR)

    # ---------- 6. 推理帧预算与强制 GPU 策略（确保控制主循环稳定 30 FPS） ----------
    require_gpu: bool = True                # 默认强制启用原生 GPU（CUDA / DML），严禁静默退回 CPU；纯 CPU 机可用 VLA_REQUIRE_GPU=0 或 --allow-cpu
    yolo_cuda_workers: int = 2              # 原生 CUDA 双流并行（4 路相机 ~29ms，同时为 MetaCar UE 保留充足显存）
    ocr_interval_frames: int = 3
    det_interval_frames: int = 2
    min_ocr_conf: float = 0.55
    save_unread_crops: bool = False         # 默认关闭；传 --save-unread-crops 或 VLA_SAVE_UNREAD_CROPS=1 时仅在终报保存仍未读清车的裁剪图

    @classmethod
    def from_env(cls) -> "VLAConfig":
        """支持用环境变量覆盖标定参数（便于不同平台快速切换）。"""
        return cls(
            yaw_sign=_env_float("VLA_YAW_SIGN", -1.0),
            steer_sign=_env_float("VLA_STEER_SIGN", -1.0),
            yaw_offset_deg=_env_float("VLA_YAW_OFFSET", 0.0),
            max_steer_rad=_env_float("VLA_MAX_STEER", 0.58),
            gnss_ref_mode=_env_str("VLA_GNSS_REF", "auto").lower(),
            chassis_mode=_env_str("VLA_CHASSIS_MODE", "auto").lower(),
            hard_speed_ceiling_mps=_env_float("VLA_MAX_SPEED_MPS", 7.88),
            probe_speed_mps=_env_float("VLA_PROBE_SPEED_MPS", 2.40),
            require_gpu=_env_bool("VLA_REQUIRE_GPU", True),
            yolo_cuda_workers=_env_int("VLA_YOLO_CUDA_WORKERS", 2, 1, 4),
            save_unread_crops=_env_bool("VLA_SAVE_UNREAD_CROPS", False),
        )
