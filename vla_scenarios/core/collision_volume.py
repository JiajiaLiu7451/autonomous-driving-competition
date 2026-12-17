"""双层车辆碰撞体积模型（Dual-Envelope Collision Volume Model）：

1. 自车阿克曼曲率扫掠碰撞体积 (`EgoCollisionVolume`)：
   - 基于后轴旋转中心与前悬外摆几何，精确建模大转角下车头外侧扫掠圆弧与车身内侧内轮差切角（满舵扫掠环宽 ~3.18m，远超直行 1.94m 隧道）；
   - 同时支持前进 (D) 与倒车 (R) 双向曲率扫掠 OBB 包络求交，根除转弯侧向/前角盲区刮蹭。
2. 障碍物按类别物理碰撞体积 (`ObstacleVolume2D` / `CLASS_VOLUME_PROFILES`)：
   - 实时防撞层：利用 4 路相机接地底边多点投影还原障碍车真实可见立面宽度与朝向，并沿视线方向外推车身厚度，构成有向 2D 碰撞盒；
   - 路径规划层：采用贴合物理尺寸的类别化规划核（轿车 2.75m、三轮车 2.10m、大车 3.45m、锥桶/水马 1.45m），配合 A* 1.35m 自车半宽安全膨胀，
     既严保防刮蹭净距，又彻底打通 >=3.8m 双车夹缝通道，杜绝旧版 7.8m×7.8m 巨墙封死园区迫使绕行场外。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from .control_bridge import Point2D, StaticBox2D, clamp, dist, obb_corners, obb_overlap


@dataclass(frozen=True)
class ObstacleClassProfile:
    """不同类别道路障碍物的真实物理尺寸、实时防撞半尺寸与 A* 规划核尺寸。"""

    phys_length_m: float
    phys_width_m: float
    swept_box_l_m: float
    swept_box_w_m: float
    ray_depth_ext_m: float
    plan_core_m: float


CLASS_VOLUME_PROFILES: dict[str, ObstacleClassProfile] = {
    "car": ObstacleClassProfile(4.55, 1.94, 2.55, 2.35, 1.15, 2.75),
    "tricycle": ObstacleClassProfile(2.75, 1.35, 1.85, 1.65, 0.78, 2.10),
    "motorcycle": ObstacleClassProfile(2.20, 0.95, 1.60, 1.30, 0.65, 1.95),
    "bicycle": ObstacleClassProfile(1.85, 0.75, 1.45, 1.20, 0.55, 1.85),
    "truck": ObstacleClassProfile(5.80, 2.35, 3.30, 2.75, 1.45, 3.45),
    "bus": ObstacleClassProfile(6.20, 2.42, 3.45, 2.85, 1.55, 3.55),
    "special": ObstacleClassProfile(5.20, 2.20, 3.05, 2.55, 1.35, 3.20),
    "person": ObstacleClassProfile(0.85, 0.85, 1.10, 1.10, 0.40, 1.55),
    "cone": ObstacleClassProfile(0.55, 0.55, 0.95, 0.95, 0.28, 1.40),
    "barrier": ObstacleClassProfile(1.30, 0.65, 1.25, 1.10, 0.35, 1.55),
}


def profile_for_class(cls_name: str) -> ObstacleClassProfile:
    key = (cls_name or "car").strip().lower()
    if key in CLASS_VOLUME_PROFILES:
        return CLASS_VOLUME_PROFILES[key]
    if "bus" in key:
        return CLASS_VOLUME_PROFILES["bus"]
    if "truck" in key:
        return CLASS_VOLUME_PROFILES["truck"]
    if "tri" in key or "moto" in key:
        return CLASS_VOLUME_PROFILES["tricycle"]
    if "cone" in key:
        return CLASS_VOLUME_PROFILES["cone"]
    if "barrier" in key or "hz" in key or "hazard" in key:
        return CLASS_VOLUME_PROFILES["barrier"]
    if "person" in key:
        return CLASS_VOLUME_PROFILES["person"]
    return CLASS_VOLUME_PROFILES["car"]


def planning_core_size_for_class(cls_name: str) -> float:
    """返回供 A* `CampusPlanner2D(inflate_m=1.35)` 使用的类别化规划核边长 (m)。"""
    return profile_for_class(cls_name).plan_core_m


@dataclass(frozen=True)
class ObstacleVolume2D:
    """障碍物二维有向碰撞体积（同时缓存包围圆半径与 4 顶点多边形供 O(1) 预筛 + 精确 SAT 检测）。"""

    tag: str
    cx: float
    cy: float
    yaw_rad: float
    length_m: float
    width_m: float
    anchor_xy: Point2D
    bound_radius_m: float
    corners_poly: tuple[Point2D, Point2D, Point2D, Point2D]

    @classmethod
    def create(
        cls,
        tag: str,
        cx: float,
        cy: float,
        yaw_rad: float,
        length_m: float,
        width_m: float,
        *,
        anchor_xy: Point2D | None = None,
    ) -> "ObstacleVolume2D":
        L = max(0.30, float(length_m))
        W = max(0.30, float(width_m))
        pts = obb_corners(cx, cy, yaw_rad, L, W)
        rad = 0.5 * math.hypot(L, W)
        return cls(
            tag=tag,
            cx=cx,
            cy=cy,
            yaw_rad=yaw_rad,
            length_m=L,
            width_m=W,
            anchor_xy=anchor_xy if anchor_xy is not None else (cx, cy),
            bound_radius_m=rad,
            corners_poly=(pts[0], pts[1], pts[2], pts[3]),
        )


def obstacle_volume_from_camera_det(
    cls_name: str,
    wx: float,
    wy: float,
    edge_world_pts: Sequence[Point2D],
    cam_wx: float,
    cam_wy: float,
    *,
    tag_prefix: str = "vis",
) -> ObstacleVolume2D:
    """由单帧相机检测目标的接地边缘点集构建真实二维有向碰撞体积：
    - 可见底边端点 `(p_left, p_right)` 锁定面向自车一侧的真实物理跨度与切向朝向；
    - 沿相机视线向背光侧外推 `ray_depth_ext_m` 还原车辆实体厚度，避免把 4.5m 轿车简化为单点导致转弯切角碰撞。
    """
    prof = profile_for_class(cls_name)
    rx, ry = wx - cam_wx, wy - cam_wy
    r_norm = math.hypot(rx, ry)
    if r_norm > 1e-4:
        ux, uy = rx / r_norm, ry / r_norm
    else:
        ux, uy = 1.0, 0.0

    # 计算可见底边最大跨度及方向
    best_span = 0.0
    p_a: Point2D = (wx, wy)
    p_b: Point2D = (wx, wy)
    pts = list(edge_world_pts) if edge_world_pts else [(wx, wy)]
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            sp = dist(pts[i][0], pts[i][1], pts[j][0], pts[j][1])
            if sp > best_span:
                best_span = sp
                p_a, p_b = pts[i], pts[j]

    # 限制极远斜投影的异常拉伸，同时保留近中景真实车侧/车头跨度
    span_clamped = clamp(best_span, min(0.85, prof.swept_box_w_m * 0.65), prof.phys_length_m + 0.55)
    if best_span >= 0.45:
        tx, ty = (p_b[0] - p_a[0]) / best_span, (p_b[1] - p_a[1]) / best_span
        mx, my = 0.5 * (p_a[0] + p_b[0]), 0.5 * (p_a[1] + p_b[1])
        # 法线取背离相机方向，将碰撞盒中心从可见近表面向车体内部推入半厚度
        nx, ny = -ty, tx
        if nx * ux + ny * uy < 0.0:
            nx, ny = -nx, -ny
        ext = prof.ray_depth_ext_m
        cx = mx + nx * (0.72 * ext)
        cy = my + ny * (0.72 * ext)
        yaw = math.atan2(ty, tx)
        box_l = max(span_clamped, prof.swept_box_w_m * 0.82)
        box_w = max(1.05, 1.55 * ext)
    else:
        ext = prof.ray_depth_ext_m
        cx = wx + ux * (0.70 * ext)
        cy = wy + uy * (0.70 * ext)
        yaw = math.atan2(uy, ux)
        box_l = prof.swept_box_w_m * 0.85
        box_w = prof.swept_box_w_m * 0.85

    return ObstacleVolume2D.create(
        tag=f"{tag_prefix}_{cls_name}",
        cx=cx,
        cy=cy,
        yaw_rad=yaw,
        length_m=box_l,
        width_m=box_w,
        anchor_xy=(wx, wy),
    )


def obstacle_volume_from_static_box(box: StaticBox2D, *, scale: float = 0.88) -> ObstacleVolume2D:
    """将已建图静态障碍盒 (`VIS_CAR` / `VIS_HAZARD`) 转为 30Hz 扫掠碰撞体积，填补转弯时相机接缝盲区。"""
    if box.kind == "VIS_HAZARD":
        L = min(1.35, max(0.85, box.length * 0.72))
        W = min(1.35, max(0.85, box.width * 0.72))
        tag = f"map_{box.name or 'hazard'}"
    else:
        L = clamp(box.length * scale, 1.75, 3.35)
        W = clamp(box.width * scale, 1.75, 3.05)
        tag = f"map_{box.name or 'car'}"
    return ObstacleVolume2D.create(
        tag=tag,
        cx=box.x,
        cy=box.y,
        yaw_rad=box.yaw_rad,
        length_m=L,
        width_m=W,
        anchor_xy=(box.x, box.y),
    )


@dataclass(frozen=True)
class EgoCollisionVolume:
    """自车有向 OBB + 阿克曼曲率扫掠碰撞体积模型。"""

    length_m: float = 4.82
    width_m: float = 1.94
    wheelbase_m: float = 2.80
    rear_to_center_m: float = 1.40
    base_lon_pad_m: float = 0.14
    base_lat_pad_m: float = 0.20
    turn_lat_extra_m: float = 0.14
    max_steer_rad: float = 0.58

    @classmethod
    def from_config(cls, cfg: Any) -> "EgoCollisionVolume":
        return cls(
            length_m=float(getattr(cfg, "ego_collision_length_m", 4.82)),
            width_m=float(getattr(cfg, "ego_collision_width_m", 1.94)),
            wheelbase_m=float(getattr(cfg, "wheelbase", 2.80)),
            rear_to_center_m=0.5 * float(getattr(cfg, "wheelbase", 2.80)),
            base_lat_pad_m=max(0.16, float(getattr(cfg, "collision_lat_pad_m", 0.25)) * 0.82),
            max_steer_rad=float(getattr(cfg, "max_steer_rad", 0.58)),
        )

    def curvature_from_steer(self, steer_signed: float) -> float:
        delta = clamp(float(steer_signed), -1.0, 1.0) * self.max_steer_rad
        return math.tan(delta) / max(1.0, self.wheelbase_m)

    def effective_dims(self, steer_signed: float = 0.0, speed_mps: float = 0.0) -> tuple[float, float]:
        s_abs = clamp(abs(float(steer_signed)), 0.0, 1.0)
        v_pad = clamp(0.03 * max(0.0, float(speed_mps)), 0.0, 0.14)
        eff_l = self.length_m + 2.0 * (self.base_lon_pad_m + 0.5 * v_pad)
        eff_w = self.width_m + 2.0 * (self.base_lat_pad_m + self.turn_lat_extra_m * s_abs + 0.4 * v_pad)
        return eff_l, eff_w

    def swept_poses(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        steer_signed: float,
        *,
        gear: int = 1,
        horizon_m: float = 7.6,
        step_m: float = 0.42,
    ) -> list[tuple[float, float, float, float]]:
        """沿后轴阿克曼圆弧外推 `(arc_s, center_x, center_y, yaw)` 序列（覆盖车头外摆与内侧后翼子板内轮差）。"""
        dir_sign = -1.0 if gear == 2 else 1.0
        kappa = self.curvature_from_steer(steer_signed)
        c0, s0 = math.cos(ego_yaw), math.sin(ego_yaw)
        rx0 = ego_x - self.rear_to_center_m * c0
        ry0 = ego_y - self.rear_to_center_m * s0

        n_steps = max(2, int(math.ceil(max(0.5, horizon_m) / max(0.20, step_m))))
        poses: list[tuple[float, float, float, float]] = []
        for idx in range(1, n_steps + 1):
            arc_s = min(horizon_m, idx * step_m)
            ds_signed = dir_sign * arc_s
            if abs(kappa) < 1e-4:
                yaw_k = ego_yaw
                rx_k = rx0 + c0 * ds_signed
                ry_k = ry0 + s0 * ds_signed
            else:
                d_theta = kappa * ds_signed
                yaw_k = ego_yaw + d_theta
                inv_k = 1.0 / kappa
                rx_k = rx0 + inv_k * (math.sin(yaw_k) - s0)
                ry_k = ry0 - inv_k * (math.cos(yaw_k) - c0)
            cx_k = rx_k + self.rear_to_center_m * math.cos(yaw_k)
            cy_k = ry_k + self.rear_to_center_m * math.sin(yaw_k)
            poses.append((arc_s, cx_k, cy_k, yaw_k))
        return poses

    def swept_clearance_to_obstacles(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        steer_signed: float,
        obstacles: Sequence[ObstacleVolume2D],
        *,
        gear: int = 1,
        horizon_m: float = 8.4,
        step_m: float = 0.40,
        speed_mps: float = 0.0,
    ) -> tuple[float, str, Point2D | None]:
        """计算自车沿当前舵角阿克曼扫掠包络与障碍物碰撞体积集合的最短弧长净距 (m)。

        关键方向门禁：仅拦截随扫掠步进正在逼近（或位于运动前半球扫掠走廊内）的障碍物，
        确保自车在贴近侧方静车时仍允许打轮朝远离障碍的一侧顺畅脱困，绝不自锁！
        """
        if not obstacles:
            return float("inf"), "", None

        eff_l, eff_w = self.effective_dims(steer_signed=steer_signed, speed_mps=speed_mps)
        ego_rad = 0.5 * math.hypot(eff_l, eff_w)
        dir_sign = -1.0 if gear == 2 else 1.0
        motion_x = math.cos(ego_yaw) * dir_sign
        motion_y = math.sin(ego_yaw) * dir_sign

        nearby: list[tuple[ObstacleVolume2D, float]] = []
        max_reach = horizon_m + ego_rad + 1.2
        for ob in obstacles:
            d0 = dist(ego_x, ego_y, ob.cx, ob.cy)
            if d0 <= max_reach + ob.bound_radius_m:
                nearby.append((ob, d0))
        if not nearby:
            return float("inf"), "", None

        poses = self.swept_poses(
            ego_x,
            ego_y,
            ego_yaw,
            steer_signed,
            gear=gear,
            horizon_m=horizon_m,
            step_m=step_m,
        )
        for arc_s, cx_k, cy_k, yaw_k in poses:
            epoly = obb_corners(cx_k, cy_k, yaw_k, eff_l, eff_w)
            for ob, d0 in nearby:
                dk = dist(cx_k, cy_k, ob.cx, ob.cy)
                if dk > ego_rad + ob.bound_radius_m + 0.08:
                    continue
                # 方向性防自锁：若障碍在当前运动后半球且扫掠步并未缩短与障碍中心距离，则属于正在驶离的身后/侧后障碍，直接放行
                rel_along = (ob.cx - ego_x) * motion_x + (ob.cy - ego_y) * motion_y
                if rel_along < -0.55 and dk >= d0 - 0.04:
                    continue
                if dk >= d0 + 0.08 and arc_s <= 1.25:
                    continue
                if obb_overlap(epoly, list(ob.corners_poly)):
                    clr = max(0.0, arc_s - 0.5 * step_m)
                    return clr, ob.tag, ob.anchor_xy
        return float("inf"), "", None


__all__ = [
    "CLASS_VOLUME_PROFILES",
    "EgoCollisionVolume",
    "ObstacleClassProfile",
    "ObstacleVolume2D",
    "obstacle_volume_from_camera_det",
    "obstacle_volume_from_static_box",
    "planning_core_size_for_class",
    "profile_for_class",
]
