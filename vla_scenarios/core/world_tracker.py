"""多相机 3D 世界车辆聚类跟踪、动静态分离（过滤无标 NPC 车）、多帧加权投票与视觉避障地图。

为 2.2 违停检测与 2.3 功能区合规审查提供统一底层感知世界模型：
1. 将 4 路相机检出的车辆底边经针孔地平面反投影至世界坐标 `(wx, wy)`，按近景中央优先加权聚类；
2. 自动区分「静止带标目标车」与「行驶中的无标干扰 SUV（NPC）」：
   - NPC 纳入前视即时避障盾（防 -100 碰撞），绝不误报进违规名单；
3. 按需触发车顶黄牌（正反双翻）+ 车门白字 PP-OCRv6 识别，并对 ID / 车身色 / 贴纸色 / 车型执行多帧置信度加权投票；
4. 支持在 `NORMAL_PARKING` 内基于车底白线视觉检出“压线/跨车位”违停，在无 `obstacles` 真值时同样具备完全泛化能力。
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from .camera_proj import (
    CameraCalibration,
    camera_world_pose,
    ego_relative_of_world,
    pixel_to_ground_world,
    world_to_pixel,
)
from .collision_volume import (
    EgoCollisionVolume,
    ObstacleVolume2D,
    obstacle_volume_from_camera_det,
    obstacle_volume_from_static_box,
    planning_core_size_for_class,
)
from .control_bridge import StaticBox2D, dist, obb_corners
from .ocr_engine import OfflineOCREngine
from .sticker_classifier import (
    classify_sticker_patch_color,
    classify_vehicle_body_color,
    classify_vehicle_type,
)
from .vision_det import VisualDetection, YOLOv8ONNXDetector, detect_ground_hazards


def _point_in_box(px: float, py: float, box: StaticBox2D, pad: float = 0.0) -> bool:
    dx, dy = px - box.x, py - box.y
    c, s = math.cos(-box.yaw_rad), math.sin(-box.yaw_rad)
    lx = dx * c - dy * s
    ly = dx * s + dy * c
    return abs(lx) <= 0.5 * box.length + pad and abs(ly) <= 0.5 * box.width + pad


def _check_yellow_hatch_under_car(bgr: np.ndarray, bbox: tuple[int, int, int, int]) -> float:
    """检查车辆脚底周边地面是否呈现禁停区黄黑斜纹网格，返回高饱和亮黄像素占比。"""
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    gy1 = max(0, int(y2 - bh * 0.05))
    gy2 = min(h, int(y2 + max(10, bh * 0.22)))
    gx1 = max(0, int(x1 - bw * 0.15))
    gx2 = min(w, int(x2 + bw * 0.15))
    if gx2 - gx1 < 12 or gy2 - gy1 < 6:
        return 0.0
    strip = bgr[gy1:gy2, gx1:gx2]
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    ymask = cv2.inRange(hsv, np.array([15, 95, 110], dtype=np.uint8), np.array([38, 255, 255], dtype=np.uint8))
    return float(np.count_nonzero(ymask)) / float(max(1, ymask.size))


def _check_white_line_straddle(bgr: np.ndarray, bbox: tuple[int, int, int, int]) -> float:
    """检查车辆脚底正中是否有【纵向贯穿】车位分隔白线穿过（严格区分正常停放车前/后方的横向车位边界白线，杜绝正常车误报！）。"""
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    if bw < 48 or bh < 30:
        return 0.0
    gx1 = max(0, int(x1 + bw * 0.25))
    gx2 = min(w, int(x2 - bw * 0.25))
    gy1 = min(h - 1, int(y2 + 1))
    gy2 = min(h, int(y2 + max(10, bh * 0.22)))
    if gx2 - gx1 < 18 or gy2 - gy1 < 8:
        return 0.0
    strip = bgr[gy1:gy2, gx1:gx2]
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    white = (hsv[:, :, 1] < 35) & (hsv[:, :, 2] > 218)
    # 真正的压线必须呈现「中间窄列从上到下贯穿白线，而左右两侧无连续横向白线」
    col_fill = white.mean(axis=0)
    n_cols = len(col_fill)
    mid_slice = col_fill[int(n_cols * 0.30) : int(n_cols * 0.70)]
    side_slice = np.concatenate([col_fill[: int(n_cols * 0.20)], col_fill[int(n_cols * 0.80) :]])
    if mid_slice.size == 0 or side_slice.size == 0:
        return 0.0
    has_vertical_center = float(np.max(mid_slice)) >= 0.72 and float(np.mean(mid_slice)) <= 0.32
    side_quiet = float(np.mean(side_slice)) <= 0.08
    return 1.0 if (has_vertical_center and side_quiet) else 0.0


@dataclass
class TrackedVehicle:
    """单辆被多帧追踪与投票的停车/道路车辆。"""

    track_id: int
    x: float
    y: float
    pos_weight: float = 1.0
    first_x: float = 0.0
    first_y: float = 0.0
    last_raw_x: float = 0.0
    last_raw_y: float = 0.0
    last_obs_depth: float = 8.0
    last_obs_edge_margin: float = 0.0
    near_anchor_set: bool = False
    first_near_time: float = -1.0
    near_seen_frames: int = 0
    static_confirmed: bool = False
    npc_confirmed_moving: bool = False
    max_disp: float = 0.0
    seen_frames: int = 1
    last_seen_frame: int = 0
    last_seen_time: float = -1.0
    has_plaque_hits: int = 0
    best_depth_m: float = 99.0
    vx: float = 0.0
    vy: float = 0.0
    vel_hist: list[tuple[float, float, float]] = field(default_factory=list)
    vlm_scored_frames: int = 0
    far_ocr_tries: int = 0
    far_id_votes: dict[str, float] = field(default_factory=lambda: defaultdict(float))

    id_votes: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    body_color_votes: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    vlm_body_color_votes: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    sticker_color_votes: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    type_votes: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    vlm_type_votes: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    open_prompt_scores: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    best_vlm_crop: np.ndarray | None = None
    best_vlm_crop_score: float = -1.0
    dominant_cls: str = "car"
    cls_counts: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    empty_sight_hits: int = 0
    best_ocr_crop: tuple[np.ndarray, tuple[int, int, int, int], tuple[int, int, int, int] | None, float] | None = None
    best_ocr_crop_score: float = -1.0
    ocr_crop_gallery: dict[
        str,
        tuple[float, tuple[np.ndarray, tuple[int, int, int, int], tuple[int, int, int, int] | None, float]],
    ] = field(default_factory=dict)
    yellow_ground_ema: float = 0.0
    line_straddle_votes: float = 0.0
    line_straddle_samples: int = 0

    @property
    def is_evicted_ghost(self) -> bool:
        """自由空间视觉雕刻确权的空地幽灵轨（移动 NPC 驶离后的残影：无任何编号票且被近景无遮挡相机直视为空地 >=4 次）。"""
        if self.id_votes or self.far_id_votes:
            return False
        need_empty = 6 if self.has_plaque_hits >= 2 else 4
        return self.empty_sight_hits >= need_empty

    def __post_init__(self) -> None:
        if self.last_raw_x == 0.0 and self.last_raw_y == 0.0 and (self.x != 0.0 or self.y != 0.0):
            self.last_raw_x = self.x
            self.last_raw_y = self.y

    @property
    def kalman_speed(self) -> float:
        return math.hypot(self.vx, self.vy)

    def recent_window_motion(self) -> tuple[float, float, float]:
        """返回近景滑窗 `(win_disp_m, win_dt_s, win_speed_mps)`，用真实短时连续位移区分移动 NPC 与多视角漂移静车。"""
        if len(self.vel_hist) < 2:
            return (0.0, 0.0, 0.0)
        t_end, x_end, y_end = self.vel_hist[-1]
        t_ref, x_ref, y_ref = self.vel_hist[0]
        for pt, px, py in self.vel_hist:
            if (t_end - pt) <= 2.6:
                t_ref, x_ref, y_ref = pt, px, py
                break
        win_dt = max(0.0, t_end - t_ref)
        win_disp = dist(x_end, y_end, x_ref, y_ref)
        win_spd = (win_disp / win_dt) if win_dt >= 0.12 else 0.0
        return (win_disp, win_dt, win_spd)

    @property
    def is_moving_npc(self) -> bool:
        # 物理几何动静双判据：
        # 1) 已读出有效带连字符车号 (best_sc>=0.85)、高置信车牌 (best_sc>=1.5)、多次见车顶黄牌 (has_plaque_hits>=3) 或已静止确权 (static_confirmed) 永久豁免；
        # 2) 已锁存持续高速移动 (npc_confirmed_moving) 永久保留（免疫环行 NPC 跑回起点）；
        # 3) 实跑卡尔曼轨 (len(vel_hist)>=2) 严格要求近窗真实连续位移与速度，彻底根除静止车多视角累计 max_disp=5~8m 误判假 NPC！
        best_sid, best_sc = self.best_id()
        # 真运动学硬判据：移动 NPC 碾过黄黑禁停格或掠过背景黄牌可能攒出 has_plaque_hits>=3 甚至单帧蹭号 (sc<2.2)，
        # 但真静车近中景锚定视位移上限 <=4.4m，凡未确权静止且位移 >=7.5m 的大跨度轨迹必为移动 NPC！
        if (not self.static_confirmed) and best_sc < 2.2 and self.near_seen_frames >= 5 and self.max_disp >= 7.5:
            return True
        if (
            best_sc >= 1.5
            or (best_sid is not None and "-" in best_sid and best_sc >= 0.85)
            or self.static_confirmed
            or self.has_plaque_hits >= 3
        ):
            return False
        if self.npc_confirmed_moving:
            return True
        if len(self.vel_hist) >= 2:
            win_disp, win_dt, win_spd = self.recent_window_motion()
            if (
                self.near_seen_frames >= 3
                and self.kalman_speed >= 2.2
                and win_dt >= 0.16
                and win_disp >= 1.25
                and win_spd >= 1.85
            ):
                return True
            if (
                self.near_seen_frames >= 2
                and self.kalman_speed >= 3.2
                and win_dt >= 0.12
                and win_disp >= 1.35
                and win_spd >= 2.50
            ):
                return True
            return False
        # 兼容直接构造测试对象（未经过 _update_track_kalman 填充 vel_hist 时）
        net_disp = dist(self.x, self.y, self.first_x, self.first_y) if self.near_anchor_set else self.max_disp
        if self.near_seen_frames >= 5 and self.max_disp >= 6.0 and self.kalman_speed >= 1.8:
            return True
        if self.near_seen_frames >= 3 and self.kalman_speed >= 2.2 and self.max_disp >= 1.25 and net_disp >= 1.10:
            return True
        if self.near_seen_frames >= 2 and self.kalman_speed >= 3.2 and self.max_disp >= 1.50 and net_disp >= 1.20:
            return True
        if self.near_seen_frames == 0 and self.seen_frames >= 3:
            if self.max_disp > 4.2 or (self.kalman_speed >= 2.2 and self.max_disp >= 1.25):
                return True
        return False

    def best_open_prompt_score(self, prompt: str) -> float:
        vals = self.open_prompt_scores.get(prompt)
        if not vals:
            return 0.0
        return float(sum(vals) / len(vals))

    @property
    def is_numbered_target(self) -> bool:
        return (not self.is_moving_npc) and (bool(self.id_votes) or self.has_plaque_hits >= 2)

    def best_id(self) -> tuple[str | None, float]:
        if not self.id_votes:
            # 仅有远距召回票时：单次远距读数仍 <0.55 防误报，>=2 次一致远距命中 (>=1.50) 可达 0.57~0.95 兜底且仍触发近景补拍！
            if self.far_id_votes:
                kf = max(self.far_id_votes, key=lambda key: self.far_id_votes[key])
                fv = float(self.far_id_votes[kf])
                scale = 0.38 if fv >= 1.50 else 0.28
                return kf, float(min(0.95, scale * fv))
            return None, 0.0
        k = max(self.id_votes, key=lambda key: self.id_votes[key])
        return k, float(self.id_votes[k])

    def best_body_color(self) -> tuple[str, float]:
        # 帧率无关分布融合：无论 GPU 跑 15.5Hz 还是 CPU 跑 4Hz，均将 HSV 与 MobileCLIP2 各自归一化后再融合，
        # 彻底杜绝高频 HSV 蓝紫地板反光票数淹没 MobileCLIP2-S0 抗反光语义判定！
        if self.vlm_body_color_votes:
            tot_v = sum(self.vlm_body_color_votes.values())
            if tot_v > 1e-6:
                vlm_top = max(self.vlm_body_color_votes, key=lambda key: self.vlm_body_color_votes[key])
                vlm_share = float(self.vlm_body_color_votes[vlm_top]) / tot_v
                if not self.body_color_votes:
                    return vlm_top, vlm_share
                tot_h = sum(self.body_color_votes.values())
                if tot_h <= 1e-6:
                    return vlm_top, vlm_share
                hsv_top = max(self.body_color_votes, key=lambda key: self.body_color_votes[key])
                if hsv_top in ("blue", "purple") and vlm_top not in ("blue", "purple") and vlm_share >= 0.55:
                    w_vlm, w_hsv = 0.82, 0.18
                else:
                    w_vlm, w_hsv = 0.68, 0.32
                keys = set(self.body_color_votes.keys()) | set(self.vlm_body_color_votes.keys())
                comb = {
                    k: w_hsv * (self.body_color_votes.get(k, 0.0) / tot_h)
                    + w_vlm * (self.vlm_body_color_votes.get(k, 0.0) / tot_v)
                    for k in keys
                }
                k_best = max(comb, key=lambda key: comb[key])
                return k_best, float(comb[k_best])
        if not self.body_color_votes:
            return "unknown", 0.0
        k = max(self.body_color_votes, key=lambda key: self.body_color_votes[key])
        tot = sum(self.body_color_votes.values())
        return k, float(self.body_color_votes[k]) / max(1e-6, tot)

    def best_sticker_color(self) -> tuple[str, float]:
        if not self.sticker_color_votes:
            return self.best_body_color()
        k = max(self.sticker_color_votes, key=lambda key: self.sticker_color_votes[key])
        tot = sum(self.sticker_color_votes.values())
        return k, float(self.sticker_color_votes[k]) / max(1e-6, tot)

    def best_vehicle_type(self) -> tuple[str, float]:
        if self.vlm_type_votes:
            tot_v = sum(self.vlm_type_votes.values())
            if tot_v > 1e-6:
                if not self.type_votes:
                    kv = max(self.vlm_type_votes, key=lambda key: self.vlm_type_votes[key])
                    return kv, float(self.vlm_type_votes[kv]) / tot_v
                tot_h = sum(self.type_votes.values())
                if tot_h <= 1e-6:
                    kv = max(self.vlm_type_votes, key=lambda key: self.vlm_type_votes[key])
                    return kv, float(self.vlm_type_votes[kv]) / tot_v
                keys = set(self.type_votes.keys()) | set(self.vlm_type_votes.keys())
                comb = {
                    k: 0.45 * (self.type_votes.get(k, 0.0) / tot_h)
                    + 0.55 * (self.vlm_type_votes.get(k, 0.0) / tot_v)
                    for k in keys
                }
                k_best = max(comb, key=lambda key: comb[key])
                return k_best, float(comb[k_best])
        if not self.type_votes:
            return "car", 0.0
        k = max(self.type_votes, key=lambda key: self.type_votes[key])
        tot = sum(self.type_votes.values())
        return k, float(self.type_votes[k]) / max(1e-6, tot)

    @property
    def needs_closeup_ocr(self) -> bool:
        if self.is_moving_npc:
            return False
        _, score = self.best_id()
        return score < 1.65


@dataclass
class TrackedHazard:
    x: float
    y: float
    kind: str
    seen_count: int = 1
    last_frame: int = 0


def predict_dynamic_npc_risk(
    ego_x: float,
    ego_y: float,
    ego_yaw: float,
    ego_speed: float,
    moving_npcs: Sequence[tuple[float, float, float, float, float, int]],
    *,
    current_time: float | None = None,
    current_frame: int = 0,
    horizon_s: float = 2.4,
    ego_yaw_rate: float = 0.0,
) -> dict[str, Any]:
    """360° 速度障碍物 (Velocity Obstacle / TTC) 动态防撞评估，支持 30Hz 零锁实时调用。

    `moving_npcs` 每项为 `(x, y, vx, vy, last_seen_time, last_seen_frame)`。
    返回字典：
    - `cross_threat`: 前向/侧向横穿冲突（此时减速/停稳可让 NPC 安全穿过）
    - `head_on_threat`: 前方 NPC 即使自车停住也直冲自车
    - `rear_threat`: 后方 NPC 高速逼近（此时禁止急刹停在车道中或倒车！）
    - `safe_speed_cap`: 建议速度上限 (m/s)
    - `stop_dist`: 建议平滑减速停车距离 (m)
    - `min_ttc`: 最短预计碰撞时间 (s)
    - `min_d`: 最短预测中心距 (m)
    """
    c_e, s_e = math.cos(ego_yaw), math.sin(ego_yaw)
    cross_threat = False
    head_on_threat = False
    rear_threat = False
    safe_speed_cap = float("inf")
    best_stop_dist = float("inf")
    min_ttc = float("inf")
    min_d_all = float("inf")
    min_rear_ttc = float("inf")

    v_sim = max(ego_speed, 2.2)
    n_steps = max(4, int(round(horizon_s / 0.2)))
    # 转弯时按实测偏航角速度的恒速圆弧预测自车未来轨迹（而非沿当前朝向直线外推），|w|<0.04 rad/s 退化为直线
    w_arc = max(-0.9, min(0.9, float(ego_yaw_rate)))
    use_arc = abs(w_arc) >= 0.04

    for nx, ny, nvx, nvy, t_last, f_last in moving_npcs:
        if current_time is not None and t_last >= 0.0:
            age = current_time - t_last
            if age < -0.5 or age > 1.2:
                continue
            age_ext = max(0.0, min(0.65, age))
        else:
            df = current_frame - f_last
            if df < -2 or df > 22:
                continue
            age_ext = max(0.0, min(0.65, df * 0.05))

        spd_n = math.hypot(nvx, nvy)
        if spd_n < 1.1:
            continue
        u_nx, u_ny = nvx / spd_n, nvy / spd_n
        nx0 = nx + nvx * age_ext
        ny0 = ny + nvy * age_ext
        cur_d = dist(ego_x, ego_y, nx0, ny0)
        if cur_d > 24.0:
            continue

        dx0, dy0 = nx0 - ego_x, ny0 - ego_y
        rel_fwd = dx0 * c_e + dy0 * s_e
        rel_lat = -dx0 * s_e + dy0 * c_e
        rel_v_fwd = nvx * c_e + nvy * s_e - ego_speed

        # 1) 后方高速追近 NPC：绝不可急刹停死或倒车，若前方开阔应顺势前移让出车道
        if -12.0 <= rel_fwd <= -1.0 and abs(rel_lat) <= 2.9 and rel_v_fwd > 0.7:
            ttc_r = max(0.0, (-rel_fwd - 3.6) / max(0.5, rel_v_fwd))
            if ttc_r <= 2.3 or (-rel_fwd <= 6.8 and rel_v_fwd > 0.5):
                rear_threat = True
                if ttc_r < min_rear_ttc:
                    min_rear_ttc = ttc_r

        # 2) 前向/侧向 360° 车长感知 (OBB/前杠) 轨迹冲突预测（对比“保持行进”与“立即礼让停稳”两种假设）
        fx_0 = ego_x + 1.85 * c_e
        fy_0 = ego_y + 1.85 * s_e
        best_move_d = float("inf")
        best_move_t = float("inf")
        best_move_fwd = 0.0
        min_stop_d = min(cur_d, dist(fx_0, fy_0, nx0, ny0) + 1.55)
        for k in range(1, n_steps + 1):
            tau = k * 0.2
            px_n = nx0 + nvx * tau
            py_n = ny0 + nvy * tau
            fx_n = px_n + 1.55 * u_nx
            fy_n = py_n + 1.55 * u_ny
            d_stop = min(dist(ego_x, ego_y, px_n, py_n), dist(fx_0, fy_0, px_n, py_n) + 1.55)
            if d_stop < min_stop_d:
                min_stop_d = d_stop
            if use_arc:
                yaw_e = ego_yaw + w_arc * tau
                px_e = ego_x + (v_sim / w_arc) * (math.sin(yaw_e) - math.sin(ego_yaw))
                py_e = ego_y - (v_sim / w_arc) * (math.cos(yaw_e) - math.cos(ego_yaw))
            else:
                yaw_e = ego_yaw
                px_e = ego_x + v_sim * c_e * tau
                py_e = ego_y + v_sim * s_e * tau
            fx_e = px_e + 1.85 * math.cos(yaw_e)
            fy_e = py_e + 1.85 * math.sin(yaw_e)
            d_center = dist(px_e, py_e, px_n, py_n)
            d_bumper = min(dist(fx_e, fy_e, px_n, py_n), dist(fx_e, fy_e, fx_n, fy_n))
            # 垂直横穿时考虑 4.81m 车头探出（d_bumper < 2.65 即等效触发），同时避免平行 2.9m 相邻车道误报！
            d_move = min(d_center, d_bumper + 0.80)
            if d_move < best_move_d:
                best_move_d = d_move
                best_move_t = tau
                best_move_fwd = (px_n - ego_x) * c_e + (py_n - ego_y) * s_e

        if best_move_d < 3.80 and best_move_t <= horizon_s and (best_move_fwd >= -0.6 or rel_fwd >= -1.2):
            if best_move_t < min_ttc:
                min_ttc = best_move_t
            if best_move_d < min_d_all:
                min_d_all = best_move_d
            if min_stop_d >= 2.65:
                # 提前扩大动态 NPC 礼让缓冲区（ttc<=2.55s 或 <=10.6m 即柔和稳停，且保持 2.65m 横穿可停判据不误标 head_on！）
                cross_threat = True
                if best_move_t <= 2.55 or cur_d <= 10.6:
                    v_cap = 0.0
                    sd = max(0.9, min(cur_d - 3.3, max(0.9, ego_speed * 0.90)))
                else:
                    v_cap = max(0.0, (best_move_t - 2.35) * 0.80)
                    sd = max(1.4, cur_d - 3.5)
                if v_cap < safe_speed_cap:
                    safe_speed_cap = v_cap
                if sd < best_stop_dist:
                    best_stop_dist = sd
            elif rel_fwd < -1.0:
                rear_threat = True
            else:
                head_on_threat = True
                safe_speed_cap = 0.0
                best_stop_dist = min(best_stop_dist, max(0.8, cur_d - 2.8))

    return {
        "cross_threat": cross_threat,
        "head_on_threat": head_on_threat,
        "rear_threat": rear_threat,
        "safe_speed_cap": safe_speed_cap,
        "stop_dist": best_stop_dist if math.isfinite(best_stop_dist) else 2.5,
        "min_ttc": min_ttc,
        "min_d": min_d_all,
        "min_rear_ttc": min_rear_ttc,
    }


def compute_fast_clearance(
    detector: YOLOv8ONNXDetector,
    ego_x: float,
    ego_y: float,
    ego_yaw: float,
    frames: Sequence[Any],
    cams: dict[str, CameraCalibration],
    *,
    yaw_sign: float = -1.0,
    want_rear: bool = False,
    wide_turn_corridor: bool = False,
    turn_side: str | None = None,
    steer_signed: float = 0.0,
    ego_speed: float = 0.0,
    ego_volume: EgoCollisionVolume | None = None,
) -> tuple[float, str, tuple[float, float] | None, float]:
    """30Hz 专用轻量 360° 曲率扫掠碰撞体积净距检测（融合阿克曼转向外摆/内轮差包络与障碍物多点有向碰撞盒）。"""
    front_clr = float("inf")
    front_tag = ""
    front_blk: tuple[float, float] | None = None
    rear_clr = float("inf")
    want_roles_list = ["front", "left", "right"]
    if want_rear:
        want_roles_list.append("rear")
    want_roles = tuple(want_roles_list)
    veh_lat_lim = 2.05 if wide_turn_corridor else 1.55
    hz_lat_lim = 1.85 if wide_turn_corridor else 1.55
    c_e, s_e = math.cos(ego_yaw), math.sin(ego_yaw)
    eff_steer = steer_signed
    if abs(eff_steer) < 1e-3 and turn_side in ("left", "right"):
        eff_steer = 0.65 if turn_side == "left" else -0.65
    ego_vol = ego_volume or EgoCollisionVolume()
    front_volumes: list[ObstacleVolume2D] = []
    side_volumes: list[ObstacleVolume2D] = []
    rear_volumes: list[ObstacleVolume2D] = []

    for cf in frames:
        cid = str(getattr(cf, "id", ""))
        cam = cams.get(cid)
        bgr = getattr(cf, "frame", None)
        if cam is None or cam.role not in want_roles or not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
            continue

        cam_wx, cam_wy, _, _ = camera_world_pose(ego_x, ego_y, ego_yaw, cam, yaw_sign=yaw_sign)
        dets = detector.detect_vehicles(bgr, cam_role=cam.role, attach_plaques=False)
        veh_boxes = [d.bbox for d in dets]
        hazards = detect_ground_hazards(bgr, veh_boxes, cam_role=cam.role) if cam.role in ("front", "rear") else []

        for hz in hazards:
            u, v = hz.bottom_center
            proj = pixel_to_ground_world(u, v, ego_x, ego_y, ego_yaw, cam, yaw_sign=yaw_sign, max_depth_m=20.0)
            if proj is None:
                continue
            wx, wy, depth, lat_r = proj
            if cam.role == "front" and depth <= 11.5:
                front_volumes.append(
                    obstacle_volume_from_camera_det(hz.cls_name, wx, wy, [(wx, wy)], cam_wx, cam_wy, tag_prefix="vis")
                )
            elif cam.role == "rear" and depth <= 8.0:
                rear_volumes.append(
                    obstacle_volume_from_camera_det(hz.cls_name, wx, wy, [(wx, wy)], cam_wx, cam_wy, tag_prefix="vis")
                )
            bumper_d = max(0.0, depth - 0.72)
            if cam.role == "front" and abs(lat_r) <= hz_lat_lim and bumper_d < front_clr:
                front_clr = bumper_d
                front_tag = f"vis_{hz.cls_name}"
                front_blk = (wx, wy)
            elif cam.role == "rear" and abs(lat_r) <= 1.55 and bumper_d < rear_clr:
                rear_clr = bumper_d

        for d in dets:
            u, v = d.bottom_center
            proj = pixel_to_ground_world(u, v, ego_x, ego_y, ego_yaw, cam, yaw_sign=yaw_sign, max_depth_m=28.0)
            if proj is None:
                continue
            wx, wy, depth, lat_r = proj
            x1_b, _, x2_b, y2_b = d.bbox
            edge_lats = [lat_r]
            edge_depths = [depth]
            edge_pts: list[tuple[float, float]] = [(wx, wy)]
            for u_e in (float(x1_b), float(x2_b)):
                pe = pixel_to_ground_world(u_e, float(y2_b), ego_x, ego_y, ego_yaw, cam, yaw_sign=yaw_sign, max_depth_m=28.0)
                if pe is not None:
                    edge_pts.append((pe[0], pe[1]))
                    edge_lats.append(pe[3])
                    edge_depths.append(pe[2])
            min_ed = min(edge_depths)
            if cam.role == "front" and min_ed <= 12.5:
                front_volumes.append(
                    obstacle_volume_from_camera_det(d.cls_name, wx, wy, edge_pts, cam_wx, cam_wy, tag_prefix="vis")
                )
            elif cam.role == "rear" and min_ed <= 8.5:
                rear_volumes.append(
                    obstacle_volume_from_camera_det(d.cls_name, wx, wy, edge_pts, cam_wx, cam_wy, tag_prefix="vis")
                )
            elif cam.role in ("left", "right") and min_ed <= 4.2:
                turning_this_way = (cam.role == "left" and eff_steer >= 0.22) or (cam.role == "right" and eff_steer <= -0.22)
                if turning_this_way or turn_side == cam.role:
                    side_volumes.append(
                        obstacle_volume_from_camera_det(
                            d.cls_name, wx, wy, edge_pts, cam_wx, cam_wy, tag_prefix=f"vis_side_{cam.role}"
                        )
                    )

            if cam.role in ("left", "right"):
                turning_this_way = (cam.role == "left" and eff_steer >= 0.22) or (cam.role == "right" and eff_steer <= -0.22)
                if turn_side == cam.role or turning_this_way:
                    dx_w, dy_w = wx - ego_x, wy - ego_y
                    ego_fwd = dx_w * c_e + dy_w * s_e
                    ego_left = -dx_w * s_e + dy_w * c_e
                    in_side = (ego_left >= 0.85 and ego_left <= 2.65) if cam.role == "left" else (ego_left <= -0.85 and ego_left >= -2.65)
                    if in_side and 0.0 <= ego_fwd <= 3.8:
                        side_clr = max(0.0, math.hypot(max(0.0, ego_fwd - 1.3), max(0.0, abs(ego_left) - 1.0)) - 0.80)
                        if side_clr < front_clr:
                            front_clr = side_clr
                            front_tag = f"vis_side_{cam.role}_{d.cls_name}"
                            front_blk = (wx, wy)
                continue

            lat_min, lat_max = min(edge_lats), max(edge_lats)
            bumper_d = max(0.0, min_ed - 1.25)
            # 转向自适应前向走廊：向转弯侧微拓宽以提前发现切角前侧车辆，但不误拦远侧并排巡检车辆
            lat_lo = -veh_lat_lim - (0.35 * max(0.0, -eff_steer))
            lat_hi = +veh_lat_lim + (0.35 * max(0.0, +eff_steer))
            if cam.role == "front" and lat_min <= lat_hi and lat_max >= lat_lo and bumper_d < front_clr:
                front_clr = bumper_d
                front_tag = f"vis_{d.cls_name}"
                front_blk = (wx, wy)
            elif cam.role == "rear" and lat_min <= 1.75 and lat_max >= -1.75 and bumper_d < rear_clr:
                rear_clr = bumper_d

    if front_volumes:
        sw_f_clr, sw_f_tag, sw_f_blk = ego_vol.swept_clearance_to_obstacles(
            ego_x, ego_y, ego_yaw, eff_steer, front_volumes, gear=1, horizon_m=8.0, step_m=0.40, speed_mps=ego_speed
        )
        if sw_f_clr < front_clr:
            front_clr = sw_f_clr
            front_tag = sw_f_tag
            front_blk = sw_f_blk
    if side_volumes:
        # 侧视仅保护 <=3.4m 近距转弯内轮差/车头切角，绝不误刹 3.7~6.0m 正常侧拍掠过目标车！
        sw_s_clr, sw_s_tag, sw_s_blk = ego_vol.swept_clearance_to_obstacles(
            ego_x, ego_y, ego_yaw, eff_steer, side_volumes, gear=1, horizon_m=3.4, step_m=0.35, speed_mps=ego_speed
        )
        if sw_s_clr < front_clr:
            front_clr = sw_s_clr
            front_tag = sw_s_tag
            front_blk = sw_s_blk
    if want_rear and rear_volumes:
        sw_r_clr, _, _ = ego_vol.swept_clearance_to_obstacles(
            ego_x, ego_y, ego_yaw, eff_steer, rear_volumes, gear=2, horizon_m=5.8, step_m=0.40, speed_mps=ego_speed
        )
        if sw_r_clr < rear_clr:
            rear_clr = sw_r_clr

    return front_clr, front_tag, front_blk, rear_clr


def _hungarian_min_cost(cost: np.ndarray) -> list[tuple[int, int]]:
    """纯 NumPy Kuhn-Munkres (Hungarian) 最小权二分匹配（借鉴 ByteTrack，零 scipy 依赖，O(n^3) 极速处理 <=60 车）。"""
    n_rows, n_cols = cost.shape
    if n_rows == 0 or n_cols == 0:
        return []
    transposed = n_rows > n_cols
    C = cost.T if transposed else cost
    nr, nc = C.shape
    u = np.zeros(nr + 1, dtype=np.float64)
    v = np.zeros(nc + 1, dtype=np.float64)
    p = np.zeros(nc + 1, dtype=np.int32)
    way = np.zeros(nc + 1, dtype=np.int32)
    for i in range(1, nr + 1):
        p[0] = i
        j0 = 0
        minv = np.full(nc + 1, float("inf"), dtype=np.float64)
        used = np.zeros(nc + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = float("inf")
            j1 = 0
            for j in range(1, nc + 1):
                if not used[j]:
                    cur = float(C[i0 - 1, j - 1]) - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(nc + 1):
                if used[j]:
                    u[int(p[j])] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    pairs: list[tuple[int, int]] = []
    for j in range(1, nc + 1):
        if p[j] > 0:
            r_idx, c_idx = int(p[j]) - 1, j - 1
            pairs.append((c_idx, r_idx) if transposed else (r_idx, c_idx))
    return pairs


class WorldVehicleTracker:
    """多路相机实时视觉感知、ByteTrack 世界系匈牙利+卡尔曼聚类与 MobileCLIP2 零样本属性管理器。"""

    def __init__(
        self,
        detector: YOLOv8ONNXDetector,
        ocr: OfflineOCREngine,
        regions: Sequence[StaticBox2D],
        *,
        yaw_sign: float = -1.0,
        expected_id_prefix: str | None = None,
        cluster_radius_m: float = 2.4,
        vlm: Any | None = None,
        traffic_map: Any | None = None,
    ) -> None:
        self.detector = detector
        self.ocr = ocr
        self.regions = list(regions)
        self.yaw_sign = yaw_sign
        self.expected_id_prefix = expected_id_prefix
        self.cluster_radius_m = cluster_radius_m
        self.vlm = vlm
        self.traffic_map = traffic_map
        self.open_rule_prompts: list[str] = []

        self.tracks: list[TrackedVehicle] = []
        self.hazards: list[TrackedHazard] = []
        self._next_id = 1
        self.front_min_clearance_m: float = float("inf")
        self.front_clearance_tag: str = ""
        self.front_blocker_xy: tuple[float, float] | None = None
        self.rear_min_clearance_m: float = float("inf")
        self._inferred_prefix_votes: dict[str, int] = defaultdict(int)
        # 在途 VLM/OCR 目标带帧号 TTL 去重（即使单槽邮箱覆盖未消费包也会 <=1s 自动过期，绝不永久饿死）
        self._inflight_vlm_until: dict[int, int] = {}
        self._inflight_ocr_until: dict[int, int] = {}
        self._ego_volume: EgoCollisionVolume = EgoCollisionVolume()
        self.fast_live_ocr: bool = False

    def _carve_empty_space_ghosts(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        cam_views: Sequence[tuple[CameraCalibration, int, int, Sequence[tuple[tuple[int, int, int, int], float]]]],
        matched_ids: set[int],
        frame_id: int,
    ) -> None:
        """自由空间视觉雕刻（Free-Space Visual Space Carving）：
        当未匹配且零编号票的旧轨迹落入某路相机近景中央无遮挡视野 (2.4~10.2m)，而该像素邻域内没有任何车辆检测框时，
        累加 `empty_sight_hits`；连续 >=4 帧确认该坐标为空地即标记为移动 NPC 遗留幽灵轨，释放被其封死的 A* 通道与补拍配额！
        """
        if not cam_views or not self.tracks:
            return
        yaw_s = float(getattr(self, "yaw_sign", -1.0))
        for trk in self.tracks:
            if trk.track_id in matched_ids or trk.is_moving_npc or trk.id_votes or trk.far_id_votes:
                continue
            if (frame_id - trk.last_seen_frame) < 3:
                continue
            if dist(ego_x, ego_y, trk.x, trk.y) > 12.5:
                continue
            for cam, h_im, w_im, det_boxes in cam_views:
                p_ground = world_to_pixel(trk.x, trk.y, 0.35, ego_x, ego_y, ego_yaw, cam, yaw_sign=yaw_s)
                if p_ground is None:
                    continue
                u_p, v_p, dep_p = p_ground
                if not (2.4 <= dep_p <= 10.2):
                    continue
                if not (0.14 * w_im <= u_p <= 0.86 * w_im and 0.18 * h_im <= v_p <= 0.90 * h_im):
                    continue
                covered_or_occluded = False
                for (x1_d, y1_d, x2_d, y2_d), dep_d in det_boxes:
                    pad_px = 34 if dep_d <= dep_p + 1.2 else 22
                    if (x1_d - pad_px) <= u_p <= (x2_d + pad_px) and (y1_d - pad_px) <= v_p <= (y2_d + pad_px):
                        covered_or_occluded = True
                        break
                    # 若前方更近的宽车遮挡了该视线方向，不记为空地
                    if dep_d < dep_p - 0.8 and (x1_d - 18) <= u_p <= (x2_d + 18) and y1_d <= v_p + 20:
                        covered_or_occluded = True
                        break
                if not covered_or_occluded:
                    trk.empty_sight_hits += 1
                    break

    def _effective_prefix(self) -> str | None:
        if self.expected_id_prefix:
            return self.expected_id_prefix
        if self._inferred_prefix_votes:
            top = max(self._inferred_prefix_votes, key=lambda k: self._inferred_prefix_votes[k])
            if self._inferred_prefix_votes[top] >= 3:
                return top
        return None

    def _update_track_kalman(
        self,
        trk: TrackedVehicle,
        wx: float,
        wy: float,
        weight: float,
        frame_id: int,
        timestamp: float | None = None,
        depth: float = 8.0,
        edge_margin: float = 0.0,
    ) -> None:
        """ByteTrack/OC-SORT 世界系 2D 恒速 alpha-beta 滤波：近中景锚定彻底根除远景单目深度跳变误杀静止车！"""
        df = max(1, frame_id - trk.last_seen_frame)
        if timestamp is not None and trk.last_seen_time >= 0.0:
            dt_est = timestamp - trk.last_seen_time
            valid_dt = 0.04 <= dt_est <= 2.0
        else:
            dt_est = min(1.5, df * 0.067)
            valid_dt = (df <= 20) and (dt_est >= 0.04)

        near_reliable = (depth <= 10.6) and (edge_margin <= 0.68)
        vel_reliable = (
            (depth <= 11.2)
            and (edge_margin <= 0.72)
            and (trk.last_obs_depth <= 11.2)
            and (trk.last_obs_edge_margin <= 0.72)
        )
        t_eff = timestamp if (timestamp is not None and timestamp >= 0.0) else (float(frame_id) * 0.067)

        if dt_est > 0.75:
            # 隔 >0.75s 换视角重新看到同一辆静止车时衰减旧速度并重置滑窗，绝不把前后保险杠视角差放大成假速度！
            trk.vx *= 0.40
            trk.vy *= 0.40
            trk.vel_hist = [(t_eff, wx, wy)] if vel_reliable else []
        elif valid_dt and vel_reliable:
            # 15Hz 高频抗噪滑窗测速：优先取 Δt ∈ [0.20s, 1.20s] 的历史锚点差分，根除 0.065s 单帧单目抖动放大成 4m/s 假 NPC！
            anchor: tuple[float, float, float] | None = None
            for pt, px_h, py_h in reversed(trk.vel_hist):
                dt_w = t_eff - pt
                if 0.20 <= dt_w <= 1.20:
                    anchor = (pt, px_h, py_h)
                    break
            if anchor is None and trk.vel_hist:
                pt0, px0, py0 = trk.vel_hist[0]
                if 0.12 <= (t_eff - pt0) <= 1.20:
                    anchor = (pt0, px0, py0)
            if anchor is not None:
                dt_w = t_eff - anchor[0]
                v_meas_x = (wx - anchor[1]) / dt_w
                v_meas_y = (wy - anchor[2]) / dt_w
                _, best_sc = trk.best_id()
                base_alpha = 0.22 if (best_sc >= 1.5 or trk.static_confirmed) else 0.45
                # 帧率无关 EMA 增益：15Hz 下自动收敛避免单帧毛刺
                alpha_v = min(base_alpha, 1.0 - (1.0 - base_alpha) ** min(1.5, dt_est / 0.16))
                trk.vx = max(-12.0, min(12.0, (1.0 - alpha_v) * trk.vx + alpha_v * v_meas_x))
                trk.vy = max(-12.0, min(12.0, (1.0 - alpha_v) * trk.vy + alpha_v * v_meas_y))
            elif dt_est >= 0.16:
                v_meas_x = (wx - trk.last_raw_x) / dt_est
                v_meas_y = (wy - trk.last_raw_y) / dt_est
                _, best_sc = trk.best_id()
                alpha_v = 0.25 if (best_sc >= 1.5 or trk.static_confirmed) else 0.42
                trk.vx = max(-12.0, min(12.0, (1.0 - alpha_v) * trk.vx + alpha_v * v_meas_x))
                trk.vy = max(-12.0, min(12.0, (1.0 - alpha_v) * trk.vy + alpha_v * v_meas_y))
            trk.vel_hist.append((t_eff, wx, wy))
            if len(trk.vel_hist) > 16:
                del trk.vel_hist[:-16]
        elif valid_dt:
            # 远景单目误差大，不让远景深度跳变拉高速度估计
            trk.vx *= 0.65
            trk.vy *= 0.65

        # 动静分离位置更新：仅已确权移动 NPC 紧跟观测；未确权静止停放车保持高阻尼精确聚类，杜绝在 NORMAL_PARKING 车位间跳槽！
        if trk.is_moving_npc:
            pred_x = trk.x + trk.vx * (dt_est if valid_dt else 0.0)
            pred_y = trk.y + trk.vy * (dt_est if valid_dt else 0.0)
            trk.x = 0.25 * pred_x + 0.75 * wx
            trk.y = 0.25 * pred_y + 0.75 * wy
            trk.pos_weight = min(3.0, trk.pos_weight + min(weight, 1.5))
        else:
            w_new = min(weight, 4.0)
            tot = trk.pos_weight + w_new
            trk.x = (trk.x * trk.pos_weight + wx * w_new) / tot
            trk.y = (trk.y * trk.pos_weight + wy * w_new) / tot
            trk.pos_weight = min(40.0, tot)

        trk.last_raw_x = wx
        trk.last_raw_y = wy
        trk.last_obs_depth = depth
        trk.last_obs_edge_margin = edge_margin
        trk.seen_frames += 1
        trk.last_seen_frame = frame_id
        if timestamp is not None:
            trk.last_seen_time = timestamp

        # 仅在进入 <=10.6m 可靠近中景后锚定 first_x/first_y 并累计 max_disp，根除 16m->6m 深度收敛导致静止车被判移位！
        # 高频 15Hz 追踪下同步校验近窗连续运动（锁存 npc_confirmed_moving）与长期静止锁定（static_confirmed）！
        if near_reliable:
            if not trk.near_anchor_set:
                trk.first_x = wx
                trk.first_y = wy
                trk.near_anchor_set = True
                trk.first_near_time = timestamp if timestamp is not None else -1.0
                trk.max_disp = 0.0
                trk.near_seen_frames = 1
            else:
                trk.near_seen_frames += 1
                trk.max_disp = max(trk.max_disp, dist(wx, wy, trk.first_x, trk.first_y))
                win_disp, win_dt, win_spd = trk.recent_window_motion()
                in_normal_bay = any(
                    _point_in_box(trk.x, trk.y, r, pad=-0.35) for r in self.regions if r.kind == "NORMAL_PARKING"
                )
                if (
                    (not trk.static_confirmed)
                    and (not trk.id_votes)
                    and trk.has_plaque_hits < 3
                    and (not in_normal_bay)
                    and trk.near_seen_frames >= 4
                    and trk.kalman_speed >= 2.25
                    and win_dt >= 0.35
                    and win_disp >= 2.40
                    and win_spd >= 1.85
                ):
                    trk.npc_confirmed_moving = True
                span_ok = (
                    (timestamp - trk.first_near_time >= 0.90)
                    if (timestamp is not None and trk.first_near_time >= 0.0)
                    else (trk.near_seen_frames >= 5)
                )
                if (not trk.npc_confirmed_moving) and (
                    (trk.near_seen_frames >= 5 and span_ok and trk.max_disp < 1.35 and trk.kalman_speed < 1.0)
                    or (trk.seen_frames >= 16 and win_dt >= 0.90 and win_spd < 0.75 and trk.kalman_speed < 0.85)
                ):
                    trk.static_confirmed = True

    def _associate_batch_hungarian(
        self,
        batch_obs: Sequence[tuple[float, float, float] | tuple[float, float, float, float, float]],
        frame_id: int,
        timestamp: float | None = None,
    ) -> list[TrackedVehicle]:
        """对单帧多相机聚合的全部车辆观测执行世界系预测 + 匈牙利全局最优二分匹配。"""
        n_obs = len(batch_obs)
        if n_obs == 0:
            return []
        norm_obs: list[tuple[float, float, float, float, float]] = [
            (it[0], it[1], it[2], it[3], it[4]) if len(it) >= 5 else (it[0], it[1], it[2], 8.0, 0.0)
            for it in batch_obs
        ]
        active = self.tracks
        if not active:
            created: list[TrackedVehicle] = []
            for wx, wy, w, dep, em in norm_obs:
                created.append(self._match_or_create_track(wx, wy, w, frame_id, timestamp=timestamp, depth=dep, edge_margin=em))
            return created

        big = 1e6
        cost = np.full((n_obs, len(active)), big, dtype=np.float64)
        for j, trk in enumerate(active):
            if timestamp is not None and trk.last_seen_time >= 0.0:
                dt_p = max(0.0, min(1.0, timestamp - trk.last_seen_time))
            else:
                dt_p = min(0.8, max(0, frame_id - trk.last_seen_frame) * 0.067)
            px = trk.x + (trk.vx * min(0.65, dt_p) if (trk.is_moving_npc or trk.kalman_speed >= 1.4) else 0.0)
            py = trk.y + (trk.vy * min(0.65, dt_p) if (trk.is_moving_npc or trk.kalman_speed >= 1.4) else 0.0)
            gate = (
                min(4.2, self.cluster_radius_m + 1.8)
                if trk.is_moving_npc
                else (self.cluster_radius_m if (trk.has_plaque_hits > 0 or bool(trk.id_votes)) else min(2.4, self.cluster_radius_m + 0.3))
            )
            for i, (wx, wy, _, _, _) in enumerate(norm_obs):
                d = dist(wx, wy, px, py)
                if d < gate:
                    cost[i, j] = d

        assigned: dict[int, TrackedVehicle] = {}
        for i, j in _hungarian_min_cost(cost):
            if cost[i, j] < big * 0.5:
                trk = active[j]
                wx, wy, w, dep, em = norm_obs[i]
                self._update_track_kalman(trk, wx, wy, w, frame_id, timestamp=timestamp, depth=dep, edge_margin=em)
                assigned[i] = trk

        result: list[TrackedVehicle] = []
        for i, (wx, wy, w, dep, em) in enumerate(norm_obs):
            if i in assigned:
                result.append(assigned[i])
            else:
                # 若同帧多相机同时看到同一辆新车，检查是否落在刚新建的 track 门限内
                result.append(self._match_or_create_track(wx, wy, w, frame_id, timestamp=timestamp, depth=dep, edge_margin=em))
        return result

    def _match_or_create_track(
        self,
        wx: float,
        wy: float,
        weight: float,
        frame_id: int,
        timestamp: float | None = None,
        depth: float = 8.0,
        edge_margin: float = 0.0,
    ) -> TrackedVehicle:
        best_trk: TrackedVehicle | None = None
        best_d = self.cluster_radius_m
        for trk in self.tracks:
            # 标准车位宽仅 2.5m，相邻停放车中心距约 2.6~3.2m：严禁将超过 2.0m 的两辆静止车误合并！
            lim = self.cluster_radius_m if (trk.has_plaque_hits > 0 or bool(trk.id_votes)) else min(2.4, self.cluster_radius_m + 0.4)
            d = dist(wx, wy, trk.x, trk.y)
            if d < min(best_d, lim):
                best_d = d
                best_trk = trk

        if best_trk is None:
            near_ok = (depth <= 11.2) and (edge_margin <= 0.70)
            t_eff0 = timestamp if (timestamp is not None and timestamp >= 0.0) else (float(frame_id) * 0.067)
            vel_init = [(t_eff0, wx, wy)] if (depth <= 11.8 and edge_margin <= 0.74) else []
            trk = TrackedVehicle(
                track_id=self._next_id,
                x=wx,
                y=wy,
                pos_weight=weight,
                first_x=wx,
                first_y=wy,
                last_raw_x=wx,
                last_raw_y=wy,
                last_obs_depth=depth,
                last_obs_edge_margin=edge_margin,
                near_anchor_set=near_ok,
                first_near_time=(timestamp if (near_ok and timestamp is not None) else -1.0),
                near_seen_frames=(1 if near_ok else 0),
                last_seen_frame=frame_id,
                last_seen_time=(timestamp if timestamp is not None else -1.0),
                vel_hist=vel_init,
            )
            self._next_id += 1
            self.tracks.append(trk)
            return trk

        self._update_track_kalman(best_trk, wx, wy, weight, frame_id, timestamp=timestamp, depth=depth, edge_margin=edge_margin)
        return best_trk

    def _add_hazard(self, wx: float, wy: float, kind: str, frame_id: int) -> None:
        for h in self.hazards:
            if dist(wx, wy, h.x, h.y) <= 1.8:
                h.x = 0.7 * h.x + 0.3 * wx
                h.y = 0.7 * h.y + 0.3 * wy
                h.seen_count += 1
                h.last_frame = frame_id
                return
        self.hazards.append(TrackedHazard(x=wx, y=wy, kind=kind, seen_count=1, last_frame=frame_id))

    def update_tracks_fast(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        frames: Sequence[Any],
        cams: dict[str, CameraCalibration],
        frame_id: int,
        *,
        run_ocr: bool = True,
        classify_attributes: bool = True,
        ocr_budget: int = 2,
        ocr_max_depth: float = 11.5,
        enable_far_recall: bool = False,
        priority_track_ids: set[int] | None = None,
        timestamp: float | None = None,
        wide_turn_corridor: bool = False,
        turn_side: str | None = None,
        steer_signed: float = 0.0,
        ego_speed: float = 0.0,
        check_parking_lines: bool = True,
        lock: Any | None = None,
    ) -> dict[str, Any]:
        """高频纯追踪 + 一体化 360° 曲率扫掠碰撞体积净距阶段（无锁 4 路并行 YOLO + 极短持锁匈牙利卡尔曼动静分离 + 自由空间消幽灵 ~13~15Hz）。"""
        # 1) 完全无锁：4 路并行 YOLO + 地面静物（水马/雪糕筒）+ 几何投影与 360° 曲率扫掠碰撞体积净距计算
        valid_cams: list[tuple[np.ndarray, CameraCalibration]] = []
        for cf in frames:
            cid = str(getattr(cf, "id", ""))
            bgr = getattr(cf, "frame", None)
            cam = cams.get(cid)
            if cam is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
                continue
            valid_cams.append((bgr, cam))

        want_plaques = bool(run_ocr or classify_attributes)
        batch_fn = getattr(self.detector, "detect_vehicles_batch", None)
        if callable(batch_fn):
            det_pairs = batch_fn(
                [(bgr, cam.role) for bgr, cam in valid_cams],
                attach_plaques=want_plaques,
                include_hazards=True,
            )
        else:
            det_pairs = []
            for bgr, cam in valid_cams:
                dets_i = self.detector.detect_vehicles(bgr, cam_role=cam.role, attach_plaques=want_plaques)
                hz_i = detect_ground_hazards(bgr, [d.bbox for d in dets_i], cam_role=cam.role)
                det_pairs.append((dets_i, hz_i))

        front_clr = float("inf")
        front_tag = ""
        front_blk: tuple[float, float] | None = None
        rear_clr = float("inf")
        veh_lat_lim = 2.05 if wide_turn_corridor else 1.55
        hz_lat_lim = 1.85 if wide_turn_corridor else 1.55
        c_e, s_e = math.cos(ego_yaw), math.sin(ego_yaw)
        eff_steer = float(steer_signed)
        if abs(eff_steer) < 1e-3 and turn_side in ("left", "right"):
            eff_steer = 0.65 if turn_side == "left" else -0.65
        ego_vol = getattr(self, "_ego_volume", None) or EgoCollisionVolume()
        front_volumes: list[ObstacleVolume2D] = []
        side_volumes: list[ObstacleVolume2D] = []
        rear_volumes: list[ObstacleVolume2D] = []

        hazard_pts: list[tuple[float, float, str]] = []
        raw_frame_dets: list[tuple[float, float, float, float, float, np.ndarray, Any, CameraCalibration]] = []
        for (bgr, cam), (dets, hazards) in zip(valid_cams, det_pairs):
            cam_wx, cam_wy, _, _ = camera_world_pose(ego_x, ego_y, ego_yaw, cam, yaw_sign=self.yaw_sign)
            # 1a) 静物障碍（水马/雪糕筒）地平面投影、碰撞体积与前后视保险杠净距
            for hz in hazards:
                u, v = hz.bottom_center
                proj = pixel_to_ground_world(
                    u, v, ego_x, ego_y, ego_yaw, cam, yaw_sign=self.yaw_sign, max_depth_m=22.0
                )
                if proj is None:
                    continue
                wx, wy, depth, lat_r = proj
                hazard_pts.append((wx, wy, hz.cls_name))
                if cam.role == "front" and depth <= 11.5:
                    front_volumes.append(
                        obstacle_volume_from_camera_det(hz.cls_name, wx, wy, [(wx, wy)], cam_wx, cam_wy, tag_prefix="vis")
                    )
                elif cam.role == "rear" and depth <= 8.0:
                    rear_volumes.append(
                        obstacle_volume_from_camera_det(hz.cls_name, wx, wy, [(wx, wy)], cam_wx, cam_wy, tag_prefix="vis")
                    )
                bumper_d = max(0.0, depth - 0.72)
                if cam.role == "front" and abs(lat_r) <= hz_lat_lim and bumper_d < front_clr:
                    front_clr = bumper_d
                    front_tag = f"vis_{hz.cls_name}"
                    front_blk = (wx, wy)
                elif cam.role == "rear" and abs(lat_r) <= 1.55 and bumper_d < rear_clr:
                    rear_clr = bumper_d

            # 1b) 4 路实时视觉避障（前视曲率走廊 + 侧视 <=3.4m 近距转弯防切角，绝不误刹 3.7~6.0m 正常侧拍掠过车！）
            for d in dets:
                u, v = d.bottom_center
                proj = pixel_to_ground_world(
                    u, v, ego_x, ego_y, ego_yaw, cam, yaw_sign=self.yaw_sign, max_depth_m=32.0
                )
                if proj is None:
                    continue
                wx, wy, depth, lat_r = proj

                x1_b, _, x2_b, y2_b = d.bbox
                edge_lats = [lat_r]
                edge_depths = [depth]
                edge_pts: list[tuple[float, float]] = [(wx, wy)]
                for u_e in (float(x1_b), float(x2_b)):
                    pe = pixel_to_ground_world(
                        u_e, float(y2_b), ego_x, ego_y, ego_yaw, cam, yaw_sign=self.yaw_sign, max_depth_m=32.0
                    )
                    if pe is not None:
                        edge_pts.append((pe[0], pe[1]))
                        edge_lats.append(pe[3])
                        edge_depths.append(pe[2])
                min_ed = min(edge_depths)
                if cam.role == "front" and min_ed <= 12.5:
                    front_volumes.append(
                        obstacle_volume_from_camera_det(d.cls_name, wx, wy, edge_pts, cam_wx, cam_wy, tag_prefix="vis")
                    )
                elif cam.role == "rear" and min_ed <= 8.5:
                    rear_volumes.append(
                        obstacle_volume_from_camera_det(d.cls_name, wx, wy, edge_pts, cam_wx, cam_wy, tag_prefix="vis")
                    )
                elif cam.role in ("left", "right") and min_ed <= 4.2:
                    turning_this_way = (cam.role == "left" and eff_steer >= 0.22) or (cam.role == "right" and eff_steer <= -0.22)
                    if turning_this_way or turn_side == cam.role:
                        side_volumes.append(
                            obstacle_volume_from_camera_det(
                                d.cls_name, wx, wy, edge_pts, cam_wx, cam_wy, tag_prefix=f"vis_side_{cam.role}"
                            )
                        )

                if cam.role in ("front", "rear"):
                    lat_min, lat_max = min(edge_lats), max(edge_lats)
                    bumper_d = max(0.0, min_ed - 1.25)
                    lat_lo = -veh_lat_lim - (0.35 * max(0.0, -eff_steer))
                    lat_hi = +veh_lat_lim + (0.35 * max(0.0, +eff_steer))
                    if cam.role == "front" and lat_min <= lat_hi and lat_max >= lat_lo and bumper_d < front_clr:
                        front_clr = bumper_d
                        front_tag = f"vis_{d.cls_name}"
                        front_blk = (wx, wy)
                    elif cam.role == "rear" and lat_min <= 1.75 and lat_max >= -1.75 and bumper_d < rear_clr:
                        rear_clr = bumper_d
                elif cam.role in ("left", "right"):
                    turning_this_way = (cam.role == "left" and eff_steer >= 0.22) or (cam.role == "right" and eff_steer <= -0.22)
                    if turn_side == cam.role or turning_this_way:
                        dx_w, dy_w = wx - ego_x, wy - ego_y
                        ego_fwd = dx_w * c_e + dy_w * s_e
                        ego_left = -dx_w * s_e + dy_w * c_e
                        in_side = (0.85 <= ego_left <= 2.65) if cam.role == "left" else (-2.65 <= ego_left <= -0.85)
                        if in_side and 0.0 <= ego_fwd <= 3.8:
                            side_clr = max(0.0, math.hypot(max(0.0, ego_fwd - 1.3), max(0.0, abs(ego_left) - 1.0)) - 0.80)
                            if side_clr < front_clr:
                                front_clr = side_clr
                                front_tag = f"vis_side_{cam.role}_{d.cls_name}"
                                front_blk = (wx, wy)

                if d.cls_name == "person":
                    continue

                edge_margin = abs(u - cam.cx) / max(1.0, cam.cx)
                if depth > 16.5 or edge_margin > 0.90:
                    continue
                prox_w = (1.0 / max(1.8, depth)) * max(0.25, 1.0 - 0.65 * edge_margin)
                raw_frame_dets.append((wx, wy, prox_w, depth, edge_margin, bgr, d, cam))

        if front_volumes:
            sw_f_clr, sw_f_tag, sw_f_blk = ego_vol.swept_clearance_to_obstacles(
                ego_x, ego_y, ego_yaw, eff_steer, front_volumes, gear=1, horizon_m=8.0, step_m=0.40, speed_mps=ego_speed
            )
            if sw_f_clr < front_clr:
                front_clr = sw_f_clr
                front_tag = sw_f_tag
                front_blk = sw_f_blk
        if side_volumes:
            sw_s_clr, sw_s_tag, sw_s_blk = ego_vol.swept_clearance_to_obstacles(
                ego_x, ego_y, ego_yaw, eff_steer, side_volumes, gear=1, horizon_m=3.4, step_m=0.35, speed_mps=ego_speed
            )
            if sw_s_clr < front_clr:
                front_clr = sw_s_clr
                front_tag = sw_s_tag
                front_blk = sw_s_blk
        if rear_volumes:
            sw_r_clr, _, _ = ego_vol.swept_clearance_to_obstacles(
                ego_x, ego_y, ego_yaw, eff_steer, rear_volumes, gear=2, horizon_m=5.8, step_m=0.40, speed_mps=ego_speed
            )
            if sw_r_clr < rear_clr:
                rear_clr = sw_r_clr

        # 2) 极短持锁 (<1ms)：更新安全净距、静物障碍、匈牙利卡尔曼关联、动态交通图与裁剪任务包
        def _commit_tracks() -> dict[str, Any]:
            self.front_min_clearance_m = front_clr
            self.front_clearance_tag = front_tag
            self.front_blocker_xy = front_blk
            self.rear_min_clearance_m = rear_clr
            for hwx, hwy, hkind in hazard_pts:
                self._add_hazard(hwx, hwy, hkind, frame_id)

            ocr_calls_left = ocr_budget if run_ocr else 0
            prio_ids = priority_track_ids or set()
            ocr_candidates: list[tuple[int, int, int, float, np.ndarray, Any, TrackedVehicle, bool]] = []
            vlm_candidates: list[tuple[int, int, float, np.ndarray, Any, TrackedVehicle, float]] = []
            target_regs = [r for r in self.regions if r.kind in ("RESTRICTED_PARKING", "FUNCTION_ZONE")]
            fz_regs_ocr = [r for r in self.regions if r.kind == "FUNCTION_ZONE"]

            matched_tracks = self._associate_batch_hungarian(
                [(it[0], it[1], it[2], it[3], it[4]) for it in raw_frame_dets],
                frame_id=frame_id,
                timestamp=timestamp,
            )
            matched_ids_set = {t.track_id for t in matched_tracks}
            for (_, _, prox_w, depth, edge_margin, bgr, d, cam), trk in zip(raw_frame_dets, matched_tracks):
                trk.empty_sight_hits = 0
                trk.cls_counts[d.cls_name] += 1
                trk.dominant_cls = max(trk.cls_counts, key=lambda k: trk.cls_counts[k])
                trk.best_depth_m = min(trk.best_depth_m, depth)
                if d.plaque_box is not None and depth <= 14.5:
                    trk.has_plaque_hits += 1
                # 实时向在线动态交通图馈送移动 NPC 轨迹样本（严格要求已确权 is_moving_npc 且单轨累计位移 >=2.6m，
                # 彻底杜绝 15.5Hz 下静态停放车转弯/遮挡跳变 1~2m 污染静态 2.3(一/二) 与 2.2(一/二) 场景！）
                if (
                    self.traffic_map is not None
                    and trk.is_moving_npc
                    and (
                        trk.npc_confirmed_moving
                        or (
                            depth <= 9.2
                            and trk.kalman_speed >= 2.5
                            and (len(trk.vel_hist) < 2 or trk.recent_window_motion()[0] >= 2.4)
                        )
                    )
                ):
                    t_sample = timestamp if timestamp is not None else float(frame_id) * 0.067
                    self.traffic_map.record_npc_sample(
                        trk.track_id, trk.x, trk.y, trk.vx, trk.vy, t_sample, obs_depth=depth
                    )

                if check_parking_lines and depth <= 12.5 and edge_margin <= 0.80:
                    yh = _check_yellow_hatch_under_car(bgr, d.bbox)
                    trk.yellow_ground_ema = 0.65 * trk.yellow_ground_ema + 0.35 * yh
                    if depth <= 10.5 and edge_margin <= 0.70:
                        trk.line_straddle_votes += _check_white_line_straddle(bgr, d.bbox)
                        trk.line_straddle_samples += 1

                if classify_attributes and (not trk.is_moving_npc) and depth <= 13.8 and edge_margin <= 0.86:
                    b_col, b_conf = classify_vehicle_body_color(bgr, d.bbox, plaque_box=d.plaque_box)
                    if b_col != "unknown" and b_conf >= 0.42:
                        trk.body_color_votes[b_col] += b_conf * prox_w
                    s_col, s_conf = classify_sticker_patch_color(bgr, d.bbox, plaque_box=d.plaque_box)
                    if s_col != "unknown" and s_conf >= 0.45:
                        trk.sticker_color_votes[s_col] += s_conf * prox_w
                    vtype, vconf = classify_vehicle_type(d.cls_name, d.conf, d.bbox, cam, bgr=bgr)
                    trk.type_votes[vtype] += vconf * prox_w
                    if (
                        self.vlm is not None
                        and getattr(self.vlm, "available", False)
                        and depth <= 13.5
                        and d.width >= 26
                        and d.height >= 16
                    ):
                        # 在首次 VLM 复核完成前缓存清晰近景裁剪图，确保终报阶段绝无 vlm=0 的 HSV 反光误报！
                        if trk.vlm_scored_frames == 0:
                            q_crop = (15.0 - min(14.5, depth)) * 10.0 + min(80.0, math.sqrt(d.width * d.height)) - edge_margin * 20.0
                            if trk.best_vlm_crop is None or q_crop > trk.best_vlm_crop_score:
                                x1_c, y1_c, x2_c, y2_c = d.bbox
                                h_c, w_c = bgr.shape[:2]
                                crop_cache = bgr[max(0, y1_c) : min(h_c, y2_c), max(0, x1_c) : min(w_c, x2_c)]
                                if crop_cache.size > 0:
                                    trk.best_vlm_crop = crop_cache.copy()
                                    trk.best_vlm_crop_score = q_crop
                        if trk.vlm_scored_frames < 2:
                            zero_vlm_rank = 0 if trk.vlm_scored_frames == 0 else 1
                            imp_rank = 0 if (trk.track_id in prio_ids or bool(trk.id_votes) or trk.has_plaque_hits >= 1) else 1
                            vlm_candidates.append((zero_vlm_rank, imp_rank, depth, bgr, d, trk, prox_w))

                # 缓存每辆未确权静态车多视角 Top-3 裁剪画廊（plaque 黄金黄牌 / mid 中景全车 / close 近景车门），
                # 防止擦肩而过 1.8m 车尾近景覆盖 5m 处拍得最正的车顶黄牌，供终报前 ensure_ocr_for_unread_tracks 高召回救回！
                if (
                    (not trk.is_moving_npc)
                    and (not self.is_id_reliably_confirmed(trk))
                    and depth <= 12.5
                    and edge_margin <= 0.86
                    and d.width >= 24
                    and d.height >= 15
                ):
                    h_im_o, w_im_o = bgr.shape[:2]
                    x1_chk, y1_chk, x2_chk, _ = d.bbox
                    # 严厉惩罚画面左右/顶部截断帧（如 3m 处贴边半辆车截断黄牌尾字），绝不覆盖完整居中高清帧！
                    car_clipped = (x1_chk <= 10) or (x2_chk >= w_im_o - 10) or (y1_chk <= 8)
                    plq_clipped = (
                        d.plaque_box is not None
                        and (d.plaque_box[0] <= 8 or d.plaque_box[2] >= w_im_o - 8 or d.plaque_box[1] <= 6)
                    )
                    clip_pen = (120.0 if car_clipped else 0.0) + (80.0 if plq_clipped else 0.0)
                    q_ocr = (
                        (14.0 - min(13.0, depth)) * 12.0
                        + (38.0 if d.plaque_box is not None else 0.0)
                        + min(75.0, math.sqrt(float(d.width * d.height)))
                        - edge_margin * 24.0
                        - clip_pen
                    )
                    gal = getattr(trk, "ocr_crop_gallery", None)
                    if gal is None:
                        gal = {}
                        trk.ocr_crop_gallery = gal
                    bucket_scores: list[tuple[str, float]] = []
                    if d.plaque_box is not None:
                        pw_p = max(1, d.plaque_box[2] - d.plaque_box[0])
                        ph_p = max(1, d.plaque_box[3] - d.plaque_box[1])
                        asp_p = pw_p / float(ph_p)
                        sweet_d = max(0.0, 1.0 - abs(depth - 5.2) / 5.5)
                        q_plq = (
                            sweet_d * 55.0
                            + min(45.0, math.sqrt(float(pw_p * ph_p)) * 1.4)
                            + (22.0 if 0.90 <= asp_p <= 4.2 else 0.0)
                            - edge_margin * 30.0
                            - clip_pen
                        )
                        if "plaque" not in gal or q_plq > gal["plaque"][0]:
                            bucket_scores.append(("plaque", q_plq))
                    if 3.4 <= depth <= 9.8:
                        q_mid = (
                            max(0.0, 1.0 - abs(depth - 5.8) / 5.0) * 50.0
                            + (24.0 if d.plaque_box is not None else 0.0)
                            + min(55.0, math.sqrt(float(d.width * d.height)) * 0.8)
                            - edge_margin * 28.0
                            - clip_pen
                        )
                        if "mid" not in gal or q_mid > gal["mid"][0]:
                            bucket_scores.append(("mid", q_mid))
                    if depth < 4.8:
                        q_cls = (
                            (6.0 - min(5.5, depth)) * 14.0
                            + (20.0 if d.plaque_box is not None else 0.0)
                            + min(70.0, math.sqrt(float(d.width * d.height)))
                            - edge_margin * 26.0
                            - clip_pen
                        )
                        if "close" not in gal or q_cls > gal["close"][0]:
                            bucket_scores.append(("close", q_cls))
                    need_best = trk.best_ocr_crop is None or q_ocr > trk.best_ocr_crop_score
                    if need_best or bucket_scores:
                        x1_o, y1_o, x2_o, y2_o = d.bbox
                        bw_o, bh_o = max(1, x2_o - x1_o), max(1, y2_o - y1_o)
                        h_o, w_o = bgr.shape[:2]
                        rx1 = max(0, x1_o - max(14, int(bw_o * 0.24)))
                        rx2 = min(w_o, x2_o + max(14, int(bw_o * 0.24)))
                        ry1 = max(0, y1_o - max(18, int(bh_o * 0.55)))
                        ry2 = min(h_o, y2_o + max(10, int(bh_o * 0.14)))
                        loc_plq: tuple[int, int, int, int] | None = None
                        if d.plaque_box is not None:
                            px1_o, py1_o, px2_o, py2_o = d.plaque_box
                            rx1 = max(0, min(rx1, px1_o - 14))
                            rx2 = min(w_o, max(rx2, px2_o + 14))
                            ry1 = max(0, min(ry1, py1_o - 14))
                            ry2 = min(h_o, max(ry2, py2_o + 12))
                            loc_plq = (px1_o - rx1, py1_o - ry1, px2_o - rx1, py2_o - ry1)
                        if rx2 - rx1 >= 20 and ry2 - ry1 >= 16:
                            sub_ocr = bgr[ry1:ry2, rx1:rx2]
                            if sub_ocr.size > 0:
                                loc_bbox = (x1_o - rx1, y1_o - ry1, x2_o - rx1, y2_o - ry1)
                                crop_pkg = (sub_ocr.copy(), loc_bbox, loc_plq, float(depth))
                                if need_best:
                                    trk.best_ocr_crop = crop_pkg
                                    trk.best_ocr_crop_score = q_ocr
                                for b_name, b_sc in bucket_scores:
                                    gal[b_name] = (b_sc, crop_pkg)

                in_target_reg = any(_point_in_box(trk.x, trk.y, r, pad=0.8) for r in target_regs)
                close_rescue = (
                    (not trk.id_votes)
                    and depth <= 9.5
                    and d.width >= 26
                    and trk.far_ocr_tries < 10
                    and (
                        trk.has_plaque_hits >= 2
                        or trk.track_id in prio_ids
                        or (in_target_reg and trk.seen_frames >= 5)
                    )
                )
                far_ok = (
                    (
                        enable_far_recall
                        and bool(fz_regs_ocr)
                        and d.plaque_box is None
                        and trk.has_plaque_hits == 0
                        and depth <= 13.5
                        and d.width >= 18
                        and trk.far_ocr_tries < 8
                        and (trk.static_confirmed or trk.seen_frames >= 3)
                        and any(_point_in_box(trk.x, trk.y, r, pad=0.8) for r in fz_regs_ocr)
                    )
                    or close_rescue
                )
                if (
                    ocr_calls_left > 0
                    and (not trk.is_moving_npc)
                    and depth <= (max(ocr_max_depth, 13.5) if far_ok else ocr_max_depth)
                    and edge_margin <= 0.87
                    and (not self.is_id_reliably_confirmed(trk))
                    and (d.plaque_box is not None or d.width >= 30 or far_ok)
                ):
                    prio_rank = 0 if trk.track_id in prio_ids else 1
                    in_tgt = 0 if any(_point_in_box(trk.x, trk.y, r, pad=0.8) for r in target_regs) else 1
                    has_plq = 0 if d.plaque_box is not None else 1
                    ocr_candidates.append((prio_rank, in_tgt, has_plq, depth, bgr, d, trk, far_ok))

            # 组装轻量裁剪包（绝不在快线程内执行 VLM 或 PP-OCR；并对在途 VLM/OCR 目标带 TTL 去重防 15Hz 重复刷票！）
            inflight_vlm = getattr(self, "_inflight_vlm_until", None)
            inflight_ocr = getattr(self, "_inflight_ocr_until", None)
            has_urgent_ocr = any((item[0] == 0 or item[3] <= 9.5) for item in ocr_candidates)
            max_vlm_batch = 1 if has_urgent_ocr else 2
            vlm_jobs: list[tuple[int, np.ndarray, float]] = []
            if vlm_candidates and self.vlm is not None and getattr(self.vlm, "available", False):
                vlm_candidates.sort(key=lambda item: (item[0], item[1], item[2]))
                seen_vlm: set[int] = set()
                for _z_rank, _imp_rank, _depth_v, bgr_v, d_v, trk_v, prox_v in vlm_candidates:
                    if len(vlm_jobs) >= max_vlm_batch:
                        break
                    if trk_v.track_id in seen_vlm or (inflight_vlm is not None and inflight_vlm.get(trk_v.track_id, -1) > frame_id):
                        continue
                    seen_vlm.add(trk_v.track_id)
                    x1, y1, x2, y2 = d_v.bbox
                    h_im, w_im = bgr_v.shape[:2]
                    crop_v = bgr_v[max(0, y1) : min(h_im, y2), max(0, x1) : min(w_im, x2)]
                    if crop_v.size > 0:
                        vlm_jobs.append((trk_v.track_id, crop_v.copy(), prox_v))
                        if inflight_vlm is not None:
                            inflight_vlm[trk_v.track_id] = frame_id + 8

            ocr_jobs: list[tuple[int, np.ndarray, tuple[int, int, int, int], tuple[int, int, int, int] | None, float, bool]] = []
            if ocr_candidates and ocr_calls_left > 0:
                # 在途 OCR 目标降序到队列尾部，优先把 OCR 预算给尚未在途的新目标，避免单车独占慢线程
                ocr_candidates.sort(
                    key=lambda item: (
                        1 if (inflight_ocr is not None and inflight_ocr.get(item[6].track_id, -1) > frame_id) else 0,
                        item[0],
                        item[1],
                        item[2],
                        item[3],
                    )
                )
                seen_tids: set[int] = set()
                for _prio_c, _in_tgt, _has_plq, depth, bgr_c, d_c, trk_c, far_c in ocr_candidates:
                    if len(ocr_jobs) >= ocr_calls_left:
                        break
                    if trk_c.track_id in seen_tids:
                        continue
                    seen_tids.add(trk_c.track_id)
                    ocr_jobs.append((trk_c.track_id, bgr_c, d_c.bbox, d_c.plaque_box, depth, bool(far_c)))
                    if inflight_ocr is not None:
                        inflight_ocr[trk_c.track_id] = frame_id + 3

            return {
                "vlm_jobs": vlm_jobs,
                "ocr_jobs": ocr_jobs,
                "open_prompts": list(self.open_rule_prompts),
                "expected_prefix": self._effective_prefix(),
            }

        if lock is not None:
            with lock:
                return _commit_tracks()
        return _commit_tracks()

    def run_recognition_jobs(self, recog_pkg: dict[str, Any] | None, *, lock: Any | None = None) -> None:
        """慢速异步识别阶段（无锁运行 MobileCLIP2-S0 与 PP-OCR，仅在写回投票时持锁 <0.1ms，绝不阻塞高频追踪！）。"""
        if not recog_pkg:
            return
        vlm_jobs = recog_pkg.get("vlm_jobs") or []
        ocr_jobs = recog_pkg.get("ocr_jobs") or []
        open_prompts = recog_pkg.get("open_prompts") or []
        expected_prefix = recog_pkg.get("expected_prefix")
        vlm_tids_batch = [it[0] for it in vlm_jobs]
        ocr_tids_batch = [it[0] for it in ocr_jobs]

        try:
            # 1) 无锁推理 VLM（复现单次视觉编码同时完成车型 + 抗反光车身颜色 + 开放词汇打分，零额外编码开销！）
            vlm_results: list[tuple[int, str, float, str, float, float, list[tuple[str, float]]]] = []
            if vlm_jobs and self.vlm is not None and getattr(self.vlm, "available", False):
                color_fn = getattr(self.vlm, "classify_body_color", None)
                for tid_v, crop_v, prox_v in vlm_jobs:
                    emb_v = self.vlm.encode_image_bgr(crop_v)
                    if emb_v is None:
                        continue
                    vt_v, vtc_v = self.vlm.classify_vehicle_type(crop_v, img_emb=emb_v)
                    bc_v, bcc_v = color_fn(crop_v, img_emb=emb_v) if callable(color_fn) else ("unknown", 0.0)
                    op_scores = [(op_p, self.vlm.match_open_prompts(crop_v, [op_p], img_emb=emb_v)) for op_p in open_prompts]
                    vlm_results.append((tid_v, vt_v, vtc_v, bc_v, bcc_v, prox_v, op_scores))

            # 2) 无锁推理 OCR
            ocr_results: list[tuple[int, str | None, float, str, float, bool]] = []
            use_fast_live = bool(getattr(self, "fast_live_ocr", False) and getattr(self.ocr, "_supports_fast_live", False))
            for tid_c, bgr_c, bbox_c, plq_c, depth_c, far_c in ocr_jobs:
                ocr_kw: dict[str, Any] = {
                    "plaque_box": plq_c,
                    "expected_prefix": expected_prefix,
                    "far_recall": far_c,
                }
                if use_fast_live:
                    ocr_kw["fast_live"] = True
                sid, sconf, src = self.ocr.read_vehicle_sticker(bgr_c, bbox_c, **ocr_kw)
                ocr_results.append((tid_c, sid, sconf, src, depth_c, far_c))

            # 3) 极短持锁 (<0.1ms) 将投票安全合并回对应 track，并释放在途去重标记
            def _apply() -> None:
                inflight_v = getattr(self, "_inflight_vlm_until", None)
                inflight_o = getattr(self, "_inflight_ocr_until", None)
                if inflight_v is not None:
                    for tid_v in vlm_tids_batch:
                        inflight_v.pop(tid_v, None)
                if inflight_o is not None:
                    for tid_c in ocr_tids_batch:
                        inflight_o.pop(tid_c, None)
                if not vlm_results and not ocr_results:
                    return
                by_tid = {t.track_id: t for t in self.tracks}
                for tid_v, vt_v, vtc_v, bc_v, bcc_v, prox_v, op_scores in vlm_results:
                    trk_v = by_tid.get(tid_v)
                    if trk_v is None or trk_v.is_moving_npc:
                        continue
                    if vt_v != "unknown" and vtc_v >= 0.45:
                        w_vlm = 1.8 if vt_v in ("tricycle", "truck", "bus", "special", "motorcycle") else 1.0
                        trk_v.vlm_type_votes[vt_v] += vtc_v * prox_v * w_vlm
                    if bc_v != "unknown" and bcc_v >= 0.48:
                        # MobileCLIP2 抗蓝/灰地板反光车身颜色独立计票，帧率无关归一化压制远距 HSV 误染！
                        trk_v.vlm_body_color_votes[bc_v] += bcc_v * prox_v
                    for op_p, sc_op in op_scores:
                        trk_v.open_prompt_scores[op_p].append(sc_op)
                    trk_v.vlm_scored_frames += 1
                    if trk_v.vlm_scored_frames >= 1:
                        trk_v.best_vlm_crop = None

                for tid_c, sid, sconf, src, depth_c, far_c in ocr_results:
                    trk_c = by_tid.get(tid_c)
                    if trk_c is None or trk_c.is_moving_npc:
                        continue
                    if far_c:
                        trk_c.far_ocr_tries += 1
                    if sid is not None and sconf >= 0.55:
                        if src.startswith("far_") or (far_c and depth_c > 9.0):
                            # 近距 (<=7.5m) CLAHE 救回完整带连字符高置信编号直接计入正票（0.78 折算权重），根除斜视三轮车/车门白字永远零票！
                            if depth_c <= 7.5 and sconf >= 0.62 and "-" in sid:
                                vote_w = sconf * 0.78 * max(0.5, 1.2 - 0.08 * depth_c)
                                trk_c.id_votes[sid] += vote_w
                                pref = sid.split("-")[0]
                                if pref.isalpha():
                                    self._inferred_prefix_votes[pref] += 1
                            else:
                                trk_c.far_id_votes[sid] += sconf
                            continue
                        bonus = 1.25 if src == "door" else 1.0
                        vote_w = sconf * bonus * max(0.4, 1.3 - 0.08 * depth_c)
                        trk_c.id_votes[sid] += vote_w
                        if "-" in sid:
                            pref = sid.split("-")[0]
                            if pref.isalpha():
                                self._inferred_prefix_votes[pref] += 1
                    if self.is_id_reliably_confirmed(trk_c):
                        trk_c.best_ocr_crop = None
                        gal_c = getattr(trk_c, "ocr_crop_gallery", None)
                        if gal_c:
                            gal_c.clear()

            if lock is not None:
                with lock:
                    _apply()
            else:
                _apply()
        except Exception:
            def _cleanup() -> None:
                inflight_v = getattr(self, "_inflight_vlm_until", None)
                inflight_o = getattr(self, "_inflight_ocr_until", None)
                if inflight_v is not None:
                    for tid_v in vlm_tids_batch:
                        inflight_v.pop(tid_v, None)
                if inflight_o is not None:
                    for tid_c in ocr_tids_batch:
                        inflight_o.pop(tid_c, None)
            if lock is not None:
                with lock:
                    _cleanup()
            else:
                _cleanup()
            raise

    def process_frames(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        frames: Sequence[Any],
        cams: dict[str, CameraCalibration],
        frame_id: int,
        *,
        run_ocr: bool = True,
        classify_attributes: bool = True,
        ocr_budget: int = 2,
        ocr_max_depth: float = 11.5,
        enable_far_recall: bool = False,
        timestamp: float | None = None,
    ) -> None:
        """同步全链路接口（兼容离线回放与单测）：串行执行高频追踪 + 识别投票。"""
        pkg = self.update_tracks_fast(
            ego_x,
            ego_y,
            ego_yaw,
            frames,
            cams,
            frame_id,
            run_ocr=run_ocr,
            classify_attributes=classify_attributes,
            ocr_budget=ocr_budget,
            ocr_max_depth=ocr_max_depth,
            enable_far_recall=enable_far_recall,
            timestamp=timestamp,
        )
        self.run_recognition_jobs(pkg)

    def ensure_vlm_for_tracks(self, tracks: Sequence[TrackedVehicle]) -> int:
        """终报前同步兜底复核：对任意仍为 `vlm=0` 且缓存了近景裁剪图的带牌/带编号候选车执行一次 MobileCLIP2-S0，彻底根除 HSV 蓝地板反光误报！"""
        if self.vlm is None or not getattr(self.vlm, "available", False):
            return 0
        color_fn = getattr(self.vlm, "classify_body_color", None)
        rescued = 0
        for trk in tracks:
            if trk.is_moving_npc or trk.vlm_scored_frames >= 1:
                continue
            crop = trk.best_vlm_crop
            if crop is None or crop.size == 0:
                continue
            sid, sc = trk.best_id()
            if (sid is None or sc < 0.55) and trk.has_plaque_hits < 1:
                continue
            emb = self.vlm.encode_image_bgr(crop)
            if emb is None:
                continue
            vt_v, vtc_v = self.vlm.classify_vehicle_type(crop, img_emb=emb)
            bc_v, bcc_v = color_fn(crop, img_emb=emb) if callable(color_fn) else ("unknown", 0.0)
            if vt_v != "unknown" and vtc_v >= 0.45:
                w_vlm = 1.8 if vt_v in ("tricycle", "truck", "bus", "special", "motorcycle") else 1.0
                trk.vlm_type_votes[vt_v] += vtc_v * w_vlm
            if bc_v != "unknown" and bcc_v >= 0.48:
                trk.vlm_body_color_votes[bc_v] += bcc_v
            for op_p in self.open_rule_prompts:
                trk.open_prompt_scores[op_p].append(self.vlm.match_open_prompts(crop, [op_p], img_emb=emb))
            trk.vlm_scored_frames += 1
            trk.best_vlm_crop = None
            rescued += 1
        return rescued

    def ensure_ocr_for_unread_tracks(
        self,
        *,
        max_rescue: int = 28,
        dump_dir: Path | None = None,
    ) -> int:
        """终报前高增强 OCR 同步兜底复核：
        1) 优先为尚未被邻近已确权车覆盖（>3.2m）且空间去重后的独立未读目标分配预算，避免重复分裂轨占光名额；
        2) 逐一尝试每车多视角 Top-3 裁剪画廊（plaque / mid / close + best_ocr_crop），配合 far_recall=True 双翻救回漏读；
        3) 若显式传入 `dump_dir`（由 `--save-unread-crops` 开启），将复核后仍无编号的目标裁图落盘便于离线核查。
        """
        if self.ocr is None:
            return 0
        expected_prefix = self._effective_prefix()
        confirmed_xys = [
            (t.x, t.y)
            for t in self.tracks
            if self.is_id_reliably_confirmed(t) and t.best_id()[1] >= 1.65
        ]
        cands = [
            t
            for t in self.tracks
            if (not t.is_moving_npc)
            and (not t.is_evicted_ghost)
            and (not self.is_id_reliably_confirmed(t))
            and (t.best_ocr_crop is not None or bool(getattr(t, "ocr_crop_gallery", None)))
        ]
        if not cands:
            return 0
        cands.sort(
            key=lambda t: (
                0 if all(dist(t.x, t.y, cx, cy) > 3.2 for cx, cy in confirmed_xys) else 1,
                0 if self.classify_zone_membership(t)["illegal_parking"] else 1,
                0 if t.best_depth_m <= 6.8 else 1,
                0 if t.has_plaque_hits >= 1 else 1,
                -max(
                    t.best_ocr_crop_score,
                    max((item[0] for item in (getattr(t, "ocr_crop_gallery", None) or {}).values()), default=-1.0),
                ),
            )
        )
        # 空间优先队列：先为每个 >=2.6m 独立物理车簇各分配 1 次复核名额，再补次优分裂轨
        primary_cands: list[TrackedVehicle] = []
        secondary_cands: list[TrackedVehicle] = []
        picked_pts: list[tuple[float, float]] = []
        for t in cands:
            if all(dist(t.x, t.y, px, py) > 2.6 for px, py in picked_pts):
                primary_cands.append(t)
                picked_pts.append((t.x, t.y))
            else:
                secondary_cands.append(t)
        ordered_cands = [*primary_cands, *secondary_cands]

        rescued = 0
        for trk in ordered_cands[:max_rescue]:
            gal = getattr(trk, "ocr_crop_gallery", None) or {}
            crop_list: list[tuple[str, tuple[np.ndarray, tuple[int, int, int, int], tuple[int, int, int, int] | None, float]]] = []
            for bucket in ("plaque", "mid", "close"):
                if bucket in gal:
                    crop_list.append((bucket, gal[bucket][1]))
            if trk.best_ocr_crop is not None:
                if all(trk.best_ocr_crop[0] is not c_pkg[0] for _, c_pkg in crop_list):
                    crop_list.append(("best", trk.best_ocr_crop))
            if not crop_list:
                continue

            hit_any = False
            for _bucket, crop_pkg in crop_list:
                sub_bgr, loc_bbox, loc_plq, dep_c = crop_pkg
                if sub_bgr is None or sub_bgr.size == 0:
                    continue
                sid, sconf, src = self.ocr.read_vehicle_sticker(
                    sub_bgr,
                    loc_bbox,
                    plaque_box=loc_plq,
                    expected_prefix=expected_prefix,
                    far_recall=True,
                )
                # 实测 100840/103508 裁图证实：YOLO 紧框 loc_bbox 偶发切掉斜视车门/三轮车后蓬字符（如 C-02/C-03/B-03），
                # 紧框未读出时立刻以整张外扩裁图 (0,0,w,h) 兜底复读（实测 0.85~1.00 救回！）。
                if sid is None or sconf < 0.56:
                    hs, ws = sub_bgr.shape[:2]
                    fsid, fconf, fsrc = self.ocr.read_vehicle_sticker(
                        sub_bgr,
                        (0, 0, ws, hs),
                        plaque_box=None,
                        expected_prefix=expected_prefix,
                        far_recall=True,
                    )
                    if fsid is not None and fconf > sconf:
                        sid, sconf, src = fsid, fconf, fsrc
                if sid is not None and sconf >= 0.56:
                    if src.startswith("far_") and dep_c > 8.8:
                        trk.far_id_votes[sid] += sconf * (2.1 if (sconf >= 0.68 and "-" in sid) else 1.2)
                    else:
                        bonus = 1.25 if src == "door" else 1.0
                        vote_w = sconf * bonus * max(0.55, 1.28 - 0.07 * dep_c)
                        trk.id_votes[sid] += max(0.62, vote_w)
                        if "-" in sid:
                            pref = sid.split("-")[0]
                            if pref.isalpha():
                                self._inferred_prefix_votes[pref] += 1
                    hit_any = True
                    if sconf >= 0.78 and "-" in sid:
                        break
            if hit_any:
                trk.best_ocr_crop = None
                if gal:
                    gal.clear()
                rescued += 1

        if dump_dir is not None:
            self._dump_unread_crops(ordered_cands, dump_dir)
        return rescued

    def _dump_unread_crops(self, cands: Sequence[TrackedVehicle], dump_dir: Path) -> None:
        """可选诊断导出（默认关闭，仅传 `--save-unread-crops` 触发）：保存仍未读清的目标裁图便于离线复盘。"""
        still_unread = [
            t
            for t in cands
            if (t.best_id()[0] is None or t.best_id()[1] < 0.55)
            and (
                self.classify_zone_membership(t)["illegal_parking"]
                or self.classify_zone_membership(t)["in_function_zone"]
            )
            and (t.best_ocr_crop is not None or bool(getattr(t, "ocr_crop_gallery", None)))
        ]
        if not still_unread:
            return
        try:
            out_path = Path(dump_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            manifest: list[dict[str, Any]] = []
            for trk in still_unread[:16]:
                gal = getattr(trk, "ocr_crop_gallery", None) or {}
                items: list[tuple[str, tuple[np.ndarray, tuple[int, int, int, int], tuple[int, int, int, int] | None, float]]] = [
                    (b, gal[b][1]) for b in ("plaque", "mid", "close") if b in gal
                ]
                if trk.best_ocr_crop is not None and all(trk.best_ocr_crop[0] is not p[0] for _, p in items):
                    items.append(("best", trk.best_ocr_crop))
                saved_files: list[str] = []
                for b_name, (sub_bgr, _bbox, _plq, dep_c) in items:
                    if sub_bgr is None or sub_bgr.size == 0:
                        continue
                    fname = f"T{trk.track_id:02d}_{b_name}_d{dep_c:.1f}_x{trk.x:.1f}_y{trk.y:.1f}.jpg"
                    if cv2.imwrite(str(out_path / fname), sub_bgr):
                        saved_files.append(fname)
                if saved_files:
                    manifest.append(
                        {
                            "track_id": trk.track_id,
                            "x": round(trk.x, 2),
                            "y": round(trk.y, 2),
                            "seen_frames": trk.seen_frames,
                            "has_plaque_hits": trk.has_plaque_hits,
                            "best_depth_m": round(trk.best_depth_m, 2),
                            "body_color": trk.best_body_color()[0],
                            "vehicle_type": trk.best_vehicle_type()[0],
                            "far_id_votes": dict(trk.far_id_votes),
                            "files": saved_files,
                        }
                    )
            if manifest:
                (out_path / "manifest.json").write_text(
                    json.dumps(manifest, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
        except Exception:
            pass

    def snapshot_moving_npcs(
        self,
        current_frame: int,
        *,
        current_time: float | None = None,
    ) -> list[tuple[float, float, float, float, float, int]]:
        """导出当前活跃移动 NPC 快照 `(x, y, vx, vy, last_seen_time, last_seen_frame)` 供 30Hz VO/TTC 防撞评估。"""
        out: list[tuple[float, float, float, float, float, int]] = []
        for t in self.tracks:
            if current_time is not None and t.last_seen_time >= 0.0:
                if (current_time - t.last_seen_time) > 1.2:
                    continue
            elif (current_frame - t.last_seen_frame) > 22:
                continue
            in_normal_bay = any(
                _point_in_box(t.x, t.y, r, pad=-0.35) for r in self.regions if r.kind == "NORMAL_PARKING"
            )
            if in_normal_bay and not (t.npc_confirmed_moving and t.kalman_speed >= 2.8):
                continue
            net_d = dist(t.x, t.y, t.first_x, t.first_y) if t.near_anchor_set else t.max_disp
            win_spd_ok = (len(t.vel_hist) < 2) or (t.recent_window_motion()[2] >= 1.85)
            if (
                t.is_moving_npc
                or (
                    (not t.static_confirmed)
                    and (not t.id_votes)
                    and t.has_plaque_hits == 0
                    and t.near_seen_frames >= 4
                    and t.kalman_speed >= 2.3
                    and t.max_disp >= 1.8
                    and net_d >= 1.5
                    and win_spd_ok
                )
            ):
                out.append((t.x, t.y, t.vx, t.vy, t.last_seen_time, t.last_seen_frame))
        return out

    def export_static_obstacle_boxes(
        self,
        current_frame: int,
        *,
        use_physical_volume: bool = False,
    ) -> list[StaticBox2D]:
        """ST-Occupancy 动静分离静态障碍导出：剔除移动 NPC 与空间雕刻空地幽灵轨，支持导出类别化物理碰撞体积核！"""
        out: list[StaticBox2D] = []
        car_centers: list[tuple[float, float]] = []
        # 优先保留近景且观测帧数多的真实静态车，并按 2.6m 做空间去重
        cands = [
            t
            for t in self.tracks
            if (not t.is_moving_npc)
            and (not t.is_evicted_ghost)
            and (t.static_confirmed or (t.kalman_speed < 1.3 and t.max_disp < 3.0))
            and t.seen_frames >= 3
            and t.best_depth_m <= 11.5
            and not (t.has_plaque_hits == 0 and (not t.id_votes) and t.seen_frames < 5 and (current_frame - t.last_seen_frame) > 120)
        ]
        cands.sort(key=lambda t: (t.best_depth_m, -t.seen_frames))
        for trk in cands:
            if any(dist(trk.x, trk.y, cx, cy) < 2.6 for cx, cy in car_centers):
                continue
            car_centers.append((trk.x, trk.y))
            car_sz = planning_core_size_for_class(trk.dominant_cls) if use_physical_volume else 4.4
            out.append(
                StaticBox2D(
                    id=f"vis_car_{trk.track_id}",
                    name=trk.best_id()[0] or f"car_{trk.track_id}",
                    kind="VIS_CAR",
                    x=trk.x,
                    y=trk.y,
                    z=0.0,
                    yaw_rad=0.0,
                    length=car_sz,
                    width=car_sz,
                )
            )
        for idx, hz in enumerate(self.hazards):
            # 红色水马与交通锥为纯静态设施：全任务周期 (~3000帧/200s) 持久化保留，杜绝阶段一建图后在补拍期过期导致 A* 穿入水马区！
            if hz.seen_count >= 2 and (current_frame - hz.last_frame) <= 3000:
                if any(dist(hz.x, hz.y, cx, cy) < 2.0 for cx, cy in car_centers):
                    continue
                hz_sz = planning_core_size_for_class(hz.kind) if use_physical_volume else 2.6
                out.append(
                    StaticBox2D(
                        id=f"vis_hz_{idx}",
                        name=hz.kind,
                        kind="VIS_HAZARD",
                        x=hz.x,
                        y=hz.y,
                        z=0.0,
                        yaw_rad=0.0,
                        length=hz_sz,
                        width=hz_sz,
                    )
                )
        return out

    def classify_zone_membership(self, trk: TrackedVehicle) -> dict[str, Any]:
        """判定静态目标车位于哪类静态 `RegionInfo` 以及是否存在 2.2 违停几何/视觉证据。"""
        in_restricted = any(_point_in_box(trk.x, trk.y, r, pad=0.45) for r in self.regions if r.kind == "RESTRICTED_PARKING")
        # 正常区放宽 1.65m 边缘容差，根除单目深度误差 ~1.1m 把正常车位端部合法车（如 x=10.1）误判为区外乱停 (H-05 误报)！
        in_normal = any(_point_in_box(trk.x, trk.y, r, pad=1.65) for r in self.regions if r.kind == "NORMAL_PARKING")
        in_func = any(_point_in_box(trk.x, trk.y, r, pad=1.00) for r in self.regions if r.kind == "FUNCTION_ZONE")

        # 若视觉观测到车底为高占比禁停黄黑格，作为禁停区双保险
        if not in_restricted and trk.yellow_ground_ema >= 0.16 and not in_normal:
            in_restricted = True

        # 正常区压线视觉判定：要求至少 6 帧近景持续检出车底纵向贯穿分隔白线且比例 >=0.85，杜绝正常车误报！
        straddle_ratio = (
            trk.line_straddle_votes / float(trk.line_straddle_samples)
            if trk.line_straddle_samples >= 6
            else 0.0
        )
        is_straddling = in_normal and (straddle_ratio >= 0.85)
        # 仅当目标远离所有合法停车区边界（pad=2.2m 外）且非功能区才判为区外乱停
        near_any_normal = any(_point_in_box(trk.x, trk.y, r, pad=2.20) for r in self.regions if r.kind == "NORMAL_PARKING")
        outside_all_normal = (
            any(r.kind == "NORMAL_PARKING" for r in self.regions)
            and (not near_any_normal)
            and (not in_func)
        )

        return {
            "in_restricted": in_restricted,
            "in_normal": in_normal,
            "in_function_zone": in_func,
            "is_straddling": is_straddling,
            "illegal_parking": in_restricted or is_straddling or outside_all_normal,
        }

    def is_id_reliably_confirmed(self, trk: TrackedVehicle) -> bool:
        """判断轨迹编号是否已可靠锁定：过滤单位截断（如 C-1）、错/缺前缀（如 E-04/04）及跨车 (>5m) 编号冲突，防止补拍提前中止！"""
        if trk.is_moving_npc:
            return False
        sid, sc = trk.best_id()
        if sid is None or sc < 1.65:
            return False
        width_votes: dict[int, int] = defaultdict(int)
        prefix_votes: dict[str, int] = defaultdict(int)
        for other in self.tracks:
            if other.is_moving_npc:
                continue
            osid, osc = other.best_id()
            if osid is not None and osc >= 0.90 and "-" in osid:
                opref, onum = osid.split("-", 1)
                if onum.isdigit():
                    width_votes[len(onum)] += 1
                if opref.isascii() and opref.isalpha():
                    prefix_votes[opref] += 1
        dom_width = max(width_votes, key=lambda k: width_votes[k]) if width_votes else None
        dom_prefix = (
            max(prefix_votes, key=lambda k: prefix_votes[k])
            if prefix_votes and max(prefix_votes.values()) >= 2
            else None
        )
        if dom_width is not None and dom_width >= 2 and "-" in sid and len(sid.split("-")[-1]) < dom_width and sc < 2.3:
            return False
        if dom_prefix is not None and (("-" not in sid) or (sid.split("-", 1)[0] != dom_prefix)) and sc < 2.2:
            return False
        if sc < 3.5:
            for other in self.tracks:
                if other is trk or other.is_moving_npc:
                    continue
                osid, osc = other.best_id()
                if osid == sid and osc >= sc - 0.15 and dist(trk.x, trk.y, other.x, other.y) > 5.0:
                    return False
        return True

    def merge_duplicate_id_tracks(self) -> list[TrackedVehicle]:
        """去重汇总已确认的静态目标车（自动合并同编号邻近簇，并剔除与邻近高置信双位 ID 冲突的截断噪声如 B-0/B-2）。"""
        merged: list[TrackedVehicle] = []
        by_id: dict[str, TrackedVehicle] = {}
        # 远距召回票净化：仅当邻近 3.4m 内存在已有高置信正票编号 (id_votes>=0.80) 的同车簇时才清除远距票，
        # 严禁被仅有黄牌但 id_votes 为空的同车分裂簇抹杀唯一兜底远距编号！
        for t_far in self.tracks:
            if t_far.far_id_votes and not t_far.id_votes:
                if any(
                    o is not t_far
                    and (not o.is_moving_npc)
                    and dist(t_far.x, t_far.y, o.x, o.y) <= 3.4
                    and bool(o.id_votes)
                    and o.best_id()[1] >= 0.80
                    for o in self.tracks
                ):
                    t_far.far_id_votes.clear()
        # 统计同场高置信编号的主导数字位数、主导字母前缀与真实 10~19 号段密度
        width_votes: dict[int, int] = defaultdict(int)
        prefix_votes: dict[str, int] = defaultdict(int)
        zero_pad_hi_cnt = 0
        teens_hi_tracks: list[tuple[str, TrackedVehicle]] = []
        claimed_zero_ids: list[tuple[str, float, float, float]] = []
        for trk in self.tracks:
            if trk.is_moving_npc:
                continue
            sid, sc = trk.best_id()
            if sid is not None and sc >= 0.90 and "-" in sid:
                pref, num_part = sid.split("-", 1)
                if num_part.isdigit():
                    width_votes[len(num_part)] += 1
                    if sc >= 1.5 and len(num_part) >= 2 and num_part.startswith("0"):
                        zero_pad_hi_cnt += 1
                        claimed_zero_ids.append((sid, sc, trk.x, trk.y))
                    elif sc >= 2.0 and len(num_part) == 2 and num_part.startswith("1"):
                        if not any(dist(trk.x, trk.y, ox.x, ox.y) <= 3.5 for _, ox in teens_hi_tracks):
                            teens_hi_tracks.append((sid, trk))
                if pref.isascii() and pref.isalpha():
                    prefix_votes[pref] += 1
        dom_width = max(width_votes, key=lambda k: width_votes[k]) if width_votes else None
        dom_prefix = (
            max(prefix_votes, key=lambda k: prefix_votes[k])
            if prefix_votes and max(prefix_votes.values()) >= 2
            else None
        )
        any_prefix = max(prefix_votes, key=lambda k: prefix_votes[k]) if prefix_votes else None

        # 按最高编号置信度降序处理，确保高置信真车（如 C-06 sc=2.01）先占位，再吸收 3.2m 内低分误识克隆簇（如 C-05/C-08）！
        ordered_tracks = sorted(
            (t for t in self.tracks if not t.is_moving_npc),
            key=lambda t: (t.best_id()[1], t.seen_frames),
            reverse=True,
        )
        normal_regs = [r for r in self.regions if r.kind == "NORMAL_PARKING"]

        def _absorb(dst: TrackedVehicle, src: TrackedVehicle, *, copy_ids: bool) -> None:
            if copy_ids:
                for k, v in src.id_votes.items():
                    dst.id_votes[k] += v
                for k, v in src.far_id_votes.items():
                    dst.far_id_votes[k] += v
            elif not dst.id_votes:
                for k, v in src.far_id_votes.items():
                    dst.far_id_votes[k] += v
            for k, v in src.body_color_votes.items():
                dst.body_color_votes[k] += v
            for k, v in src.vlm_body_color_votes.items():
                dst.vlm_body_color_votes[k] += v
            for k, v in src.sticker_color_votes.items():
                dst.sticker_color_votes[k] += v
            for k, v in src.type_votes.items():
                dst.type_votes[k] += v
            for k, v in src.vlm_type_votes.items():
                dst.vlm_type_votes[k] += v
            for op_k, op_vals in src.open_prompt_scores.items():
                dst.open_prompt_scores[op_k].extend(op_vals)
            dst.vlm_scored_frames += src.vlm_scored_frames
            if src.best_vlm_crop is not None and (
                dst.best_vlm_crop is None or src.best_vlm_crop_score > dst.best_vlm_crop_score
            ):
                dst.best_vlm_crop = src.best_vlm_crop
                dst.best_vlm_crop_score = src.best_vlm_crop_score
            dst.yellow_ground_ema = max(dst.yellow_ground_ema, src.yellow_ground_ema)
            dst.line_straddle_votes += src.line_straddle_votes
            dst.line_straddle_samples += src.line_straddle_samples

        for trk in ordered_tracks:
            sid, sc = trk.best_id()
            # 1) 若同场明确为双位编号，彻底清除低分单位截断碎片（如 B-2 仅 0.8 分），防止后续汇总复活
            if (
                sid is not None
                and dom_width is not None
                and dom_width >= 2
                and "-" in sid
                and len(sid.split("-")[-1]) < dom_width
                and sc < 1.8
            ):
                trk.id_votes.pop(sid, None)
                sid, sc = trk.best_id()
            # 2) 若同场明确有主导字母前缀（如 >=2 辆 C-xx / B-xx），彻底清除低分错前缀误识（如 E-04 / H-05）及无前缀纯数字残片
            if sid is not None and dom_prefix is not None and sc < 1.5:
                if ("-" not in sid) or (sid.split("-", 1)[0] != dom_prefix):
                    trk.id_votes.pop(sid, None)
                    sid, sc = trk.best_id()
            # 3) 二次兜底：若清理后仍为低分异前缀残片，彻底清空该簇投票
            if sid is not None and dom_prefix is not None and sc < 1.5:
                if ("-" not in sid) or (sid.split("-", 1)[0] != dom_prefix):
                    trk.id_votes.clear()
                    sid, sc = None, 0.0
            # 3b) 若同场存在带前缀编号 (如 B-06)，丢弃低分无前缀纯数字截断片段 (如 06 sc=0.84)
            if sid is not None and any_prefix is not None and ("-" not in sid) and sc < 1.6:
                trk.id_votes.pop(sid, None)
                sid, sc = trk.best_id()
            # 3c-typo) 若同场已有 >=2 辆高置信前导零双位编号 (如 B-01/B-05/C-03/C-04)：
            #   ① 丢弃单帧低分十位畸变误识 (如 C-96 sc=0.80 / C-83 sc=0.96)；
            #   ② 对 064459.log 中斜拍反光将 '04' 误识成 '14' (B-14 sc=2.58) 的孤立 1x 误读（场内无 >=2 辆真实 10+ 序列车），
            #     若对应 '0x' (B-04) 尚未被其他远车高置信占用则自动纠偏回 B-04，否则剔除该孤立假阳性！
            if (
                sid is not None
                and zero_pad_hi_cnt >= 2
                and "-" in sid
            ):
                pref_p, num_p = sid.split("-", 1)
                if num_p.isdigit() and len(num_p) >= 2:
                    if num_p[0] in "23456789" and sc < 1.35:
                        trk.id_votes.pop(sid, None)
                        sid, sc = trk.best_id()
                    elif (
                        len(num_p) == 2
                        and num_p[0] == "1"
                        and num_p[1] in "123456789"
                        and len(teens_hi_tracks) < 2
                        and sc < 3.20
                    ):
                        cand_0x = f"{pref_p}-0{num_p[1]}"
                        other_claimed = any(
                            c_id == cand_0x and c_sc >= 1.80 and dist(trk.x, trk.y, cx, cy) > 4.5
                            for c_id, c_sc, cx, cy in claimed_zero_ids
                        )
                        v_1x = trk.id_votes.pop(sid, 0.0)
                        if not other_claimed:
                            trk.id_votes[cand_0x] += v_1x * 0.92
                        sid, sc = trk.best_id()
            if sid is not None and sc >= 0.55:
                existing = by_id.get(sid)
                if existing is not None:
                    # 严格空间门禁：仅当两簇确为同一物理车（<=5.0m）才合并属性与投票！
                    # 若相距 >5.0m（如 20m 外的蓝轿车误读成绿三轮车的编号 C-01），严禁将蓝轿车的 52 帧属性覆写到三轮车上导致整条规则归零！
                    if dist(existing.x, existing.y, trk.x, trk.y) <= 5.0:
                        _absorb(existing, trk, copy_ids=True)
                        continue
                    # 尝试采用该物理车的次优无冲突候选编号，保留其自身真实颜色与车型
                    alt_votes = [(k, v) for k, v in trk.id_votes.items() if k != sid and v >= 0.55 and k not in by_id]
                    if alt_votes:
                        alt_sid, _ = max(alt_votes, key=lambda kv: kv[1])
                        trk.id_votes.pop(sid, None)
                        by_id[alt_sid] = trk
                        merged.append(trk)
                    continue
                # 3c) 若无前缀纯数字编号 (如 '06') 与已有带前缀编号 (如 'B-06') 尾号完全一致，视为同一车残片直接吸收
                if "-" not in sid:
                    suf_match = next(
                        (m for m_id, m in by_id.items() if "-" in m_id and m_id.split("-", 1)[1].lstrip("0") == sid.lstrip("0")),
                        None,
                    )
                    if suf_match is not None:
                        _absorb(suf_match, trk, copy_ids=False)
                        continue
                # 3) 空间去重吸收：同一物理车（<=2.9m，紧凑车位 <=2.1m，三轮车/摩托 <=1.75m）若已由高置信主簇确权，吸收其低分单帧形近误识克隆
                in_tight_norm = any(_point_in_box(trk.x, trk.y, r, pad=0.8) for r in normal_regs)
                confusable_pairs = {
                    ("6", "8"), ("8", "6"), ("3", "8"), ("8", "3"), ("5", "6"), ("6", "5"),
                    ("0", "8"), ("8", "0"), ("0", "9"), ("9", "0"), ("1", "7"), ("7", "1"),
                    ("0", "1"), ("1", "0"),
                    ("0", "O"), ("O", "0"), ("0", "D"), ("D", "0"), ("2", "Z"), ("Z", "2"),
                    ("5", "S"), ("S", "5"), ("8", "B"), ("B", "8"),
                }
                vt_t, vtc_t = trk.best_vehicle_type()
                parent_m: TrackedVehicle | None = None
                for m in merged:
                    m_sid, m_sc = m.best_id()
                    if m_sid is None or m_sc < 1.5:
                        continue
                    vt_m, vtc_m = m.best_vehicle_type()
                    is_compact_veh = (
                        (vt_t in ("tricycle", "motorcycle") and vtc_t >= 0.55)
                        or (vt_m in ("tricycle", "motorcycle") and vtc_m >= 0.55)
                    )
                    dup_rad = 1.75 if is_compact_veh else (2.1 if in_tight_norm else 2.9)
                    d_tm = dist(trk.x, trk.y, m.x, m.y)
                    if d_tm <= dup_rad:
                        diffs = [(a, b) for a, b in zip(sid, m_sid) if a != b] if len(sid) == len(m_sid) else []
                        one_char_diff = (len(sid) == len(m_sid)) and (len(diffs) <= 1)
                        is_ocr_confusable = (len(diffs) == 1) and (diffs[0] in confusable_pairs)
                        # 属性一致性门禁（2.3 若两邻车已高置信确认为不同颜色/车型，则绝不跨车合并）
                        bc_t, bcc_t = trk.best_body_color()
                        bc_m, bcc_m = m.best_body_color()
                        attr_conflict = (
                            (bc_t != "unknown" and bc_m != "unknown" and bcc_t >= 0.70 and bcc_m >= 0.70 and bc_t != bc_m)
                            or (vtc_t >= 0.75 and vtc_m >= 0.75 and vt_t != vt_m)
                        )
                        if (not attr_conflict) and (
                            (sc < 1.40 and (d_tm <= 1.75 or "-" not in sid or sc < 0.92))
                            or (one_char_diff and m_sc >= 1.5 * sc)
                            or ((not in_tight_norm) and d_tm <= 2.9 and is_ocr_confusable and m_sc >= 1.15 * sc and sc < 1.85)
                        ):
                            parent_m = m
                            break
                if parent_m is not None:
                    _absorb(parent_m, trk, copy_ids=False)
                    continue
                by_id[sid] = trk
                merged.append(trk)
            elif trk.has_plaque_hits >= 2:
                # 仅保留不与已确认编号车重叠 (>3.0m) 的未识别目标；若邻近 3.2m 同车分裂簇有远距票则合并吸收作兜底
                near_m = next((m for m in merged if dist(trk.x, trk.y, m.x, m.y) <= 3.0), None)
                if near_m is None:
                    merged.append(trk)
                elif not near_m.id_votes and trk.far_id_votes:
                    _absorb(near_m, trk, copy_ids=False)
            elif trk.far_id_votes and not trk.id_votes:
                near_m = next((m for m in merged if dist(trk.x, trk.y, m.x, m.y) <= 3.2), None)
                if near_m is not None and not near_m.id_votes:
                    _absorb(near_m, trk, copy_ids=False)
        return merged

    def fz_inner_ratio(self, t: TrackedVehicle) -> float | None:
        """目标位于功能区时返回其相对区中心的按轴归一化切比雪夫半径 `max(|lx|/L, |ly|/W)`（兼容任意长宽比矩形与 80×80m 大区）。"""
        for r in self.regions:
            if r.kind == "FUNCTION_ZONE" and _point_in_box(t.x, t.y, r, pad=0.6):
                c, s = math.cos(-r.yaw_rad), math.sin(-r.yaw_rad)
                dx, dy = t.x - r.x, t.y - r.y
                lx = dx * c - dy * s
                ly = dx * s + dy * c
                return max(abs(lx) / max(1.0, r.length), abs(ly) / max(1.0, r.width))
        return None

    def is_inner_ghost(self, t: TrackedVehicle) -> bool:
        """功能区内无编号的虚假/游走簇：位于中心通道 (<0.25*min(L,W)) 且未高帧确权静止、或未确权静止且位移 >=3.0m —— 不得进入补拍队列。"""
        ratio = self.fz_inner_ratio(t)
        if ratio is None:
            return False
        if t.best_id()[1] >= 0.8:
            return False
        if ratio < 0.25:
            # 位于功能区中心通道且无任何有效编号读数：即使偶发背景黄斑触发 1~2 次 plq (如移动 NPC 过境 #21/#38 @x=10.8m)，
            # 也必须高帧确权静止 (>=10帧且位移 <1.0m) 才放行，根除追逐已驶离 NPC 残影！
            if t.has_plaque_hits == 0:
                return True
            return not (t.static_confirmed and t.seen_frames >= 10 and t.max_disp < 1.0)
        if t.has_plaque_hits >= 1:
            return False
        # 靠墙外围停放车（ratio >= 0.30，如角落红车 #15 @(-19.1,11.1)）在经过时会因单目深度收敛产生 3.0~4.0m 视位移：
        # 若已持续观测 >=10 帧且当前静止 (kalman_speed < 1.2) 且位移 <4.2m，属于真实外围静车而非幽灵，严禁误杀踢出补拍队列！
        if ratio >= 0.30 and t.seen_frames >= 10 and t.kalman_speed < 1.2 and t.max_disp < 4.2:
            return False
        return (not t.static_confirmed) and t.max_disp >= 3.0

    def pending_closeup_targets(self, ego_x: float, ego_y: float) -> list[TrackedVehicle]:
        """返回禁停/功能区内尚未读清的静态目标车，按 3.4m 空间去重杜绝已读清车辆的邻近重复簇抢占补拍队列！"""
        confirmed = [
            t
            for t in self.tracks
            if self.is_id_reliably_confirmed(t) and t.best_id()[1] >= 1.8
        ]
        target_regs = [r for r in self.regions if r.kind in ("RESTRICTED_PARKING", "FUNCTION_ZONE")]

        def _in_target_reg(t: TrackedVehicle) -> bool:
            if any(_point_in_box(t.x, t.y, r, pad=0.6) for r in target_regs):
                return True
            # 2.2 泛化：正常区压线违停或区外乱停带牌静车同样纳入补拍确权队列
            z = self.classify_zone_membership(t)
            return bool((z["is_straddling"] or z["illegal_parking"]) and t.has_plaque_hits >= 1)

        # 检测跨车 (>5.0m) 编号冲突：若两辆不同物理车同时暂定为同一编号，把低分那辆加入补拍复核（避免 1.92 分误读躲过补拍）
        conflict_ids: set[int] = set()
        id_groups: dict[str, list[TrackedVehicle]] = defaultdict(list)
        for t in self.tracks:
            if t.is_moving_npc:
                continue
            sid_g, sc_g = t.best_id()
            if sid_g is not None and sc_g >= 0.8:
                id_groups[sid_g].append(t)
        for grp in id_groups.values():
            if len(grp) < 2:
                continue
            grp.sort(key=lambda t: t.best_id()[1], reverse=True)
            lead = grp[0]
            for other in grp[1:]:
                if dist(lead.x, lead.y, other.x, other.y) > 5.0 and other.best_id()[1] < 3.5:
                    conflict_ids.add(other.track_id)

        raw = [
            t
            for t in self.tracks
            if (not t.is_moving_npc)
            and (not t.is_evicted_ghost)
            and ((not self.is_id_reliably_confirmed(t)) or t.track_id in conflict_ids)
            and not self.is_inner_ghost(t)
            and not (
                self.traffic_map is not None
                and self.traffic_map.has_dynamic_traffic
                and t.best_id()[1] < 0.8
                and (
                    (
                        (not t.static_confirmed)
                        and t.seen_frames < 12
                        and (
                            self.traffic_map.traffic_risk_at(t.x, t.y) >= 0.48
                            or (
                                t.seen_frames < 9
                                and any(
                                    self.traffic_map.combined_risk_at(t.x, t.y, r) >= 0.50
                                    for r in target_regs
                                    if r.kind in ("FUNCTION_ZONE", "RESTRICTED_PARKING")
                                )
                            )
                        )
                    )
                    or (
                        t.has_plaque_hits == 0
                        and t.empty_sight_hits >= 2
                        and self.traffic_map.traffic_risk_at(t.x, t.y) >= 0.40
                    )
                )
            )
            and (
                _in_target_reg(t)
                and (
                    t.has_plaque_hits >= 2
                    or (t.has_plaque_hits >= 1 and t.seen_frames >= 3 and (t.static_confirmed or t.max_disp < 3.4))
                    or (
                        t.seen_frames >= 6
                        and t.best_depth_m <= 13.5
                        and (
                            t.static_confirmed
                            or t.max_disp < (4.2 if (self.fz_inner_ratio(t) or 0.0) >= 0.30 else 3.9)
                        )
                    )
                )
            )
            and (
                t.track_id in conflict_ids
                or all(dist(t.x, t.y, c.x, c.y) > 3.8 for c in confirmed)
            )
        ]
        raw.sort(key=lambda t: dist(ego_x, ego_y, t.x, t.y))
        dedup: list[TrackedVehicle] = []
        for t in raw:
            if all(dist(t.x, t.y, d.x, d.y) > 3.4 for d in dedup):
                dedup.append(t)
        return dedup
