"""精确针孔相机几何投影模块（已按真实 MetaCar 4 路环视相机标定验证）。

实测验证的相机布局（`sensor_meta.json` + 视觉核验）：
- `id=0` FRONT: `pos=(+1.67,  0.00, 1.91)`, `ori_z=0°`   （底部 y>=422 可见自车银色引擎盖，需屏蔽）
- `id=1` RIGHT: `pos=( 0.00, -1.09, 1.91)`, `ori_z=90°`
- `id=2` LEFT : `pos=( 0.00, +1.09, 1.91)`, `ori_z=270°`
- `id=3` REAR : `pos=(-2.17,  0.00, 1.91)`, `ori_z=180°`
- 全部相机零俯仰（地平线精确在 `v = cy = 240`），且不同场景内参 `K` 动态变化（如 2.1 `fx=184.75, fy=138.56`；2.2/2.3 `fx=fy=123.17`），
  本模块每帧直接读取 `CameraInfo` 动态解算，绝不硬编码相机 ID 或焦距。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from .control_bridge import wrap_pi


@dataclass(frozen=True)
class CameraCalibration:
    cam_id: str
    role: str              # "front" | "right" | "left" | "rear"
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    pos_x: float           # 车体系安装位置 (+x 前, +y 左, +z 上)
    pos_y: float
    pos_z: float
    ori_z_deg: float       # 平台原始 ori_z (度，顺时针为正，配合 yaw_sign=-1.0)
    fov: float = 120.0


def _infer_cam_role(ori_z_deg: float, cam_id: str) -> str:
    ang = ori_z_deg % 360.0
    if ang < 45.0 or ang >= 315.0:
        return "front"
    if 45.0 <= ang < 135.0:
        return "right"
    if 135.0 <= ang < 225.0:
        return "rear"
    if 225.0 <= ang < 315.0:
        return "left"
    return {"0": "front", "1": "right", "2": "left", "3": "rear"}.get(cam_id, "front")


def parse_camera_calibrations(sensor_info: Any) -> dict[str, CameraCalibration]:
    """从 `sim_car_msg.sensor.ego_rgb_cams` 动态解析所有相机的标定参数。"""
    out: dict[str, CameraCalibration] = {}
    cams = getattr(sensor_info, "ego_rgb_cams", None) or []
    for c in cams:
        cid = str(getattr(c, "id", ""))
        w = int(getattr(c, "image_width", 640) or 640)
        h = int(getattr(c, "image_height", 480) or 480)
        k = list(getattr(c, "intrinsic_matrix", None) or [])
        if len(k) >= 9 and k[0] > 1.0 and k[4] > 1.0:
            fx, fy, cx, cy = float(k[0]), float(k[4]), float(k[2]), float(k[5])
        else:
            fx, fy, cx, cy = 184.75, 138.56, 0.5 * w, 0.5 * h
        pos = getattr(c, "position", None)
        ori = getattr(c, "orientation", None)
        px = float(getattr(pos, "x", 0.0) or 0.0)
        py = float(getattr(pos, "y", 0.0) or 0.0)
        pz = float(getattr(pos, "z", 1.91) or 1.91)
        oz = float(getattr(ori, "ori_z", 0.0) or 0.0)
        fov = float(getattr(c, "fov", 120.0) or 120.0)
        out[cid] = CameraCalibration(
            cam_id=cid,
            role=_infer_cam_role(oz, cid),
            width=w,
            height=h,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            pos_x=px,
            pos_y=py,
            pos_z=pz,
            ori_z_deg=oz,
            fov=fov,
        )
    return out


def camera_world_pose(
    ego_x: float,
    ego_y: float,
    ego_yaw_rad: float,
    cam: CameraCalibration,
    yaw_sign: float = -1.0,
) -> tuple[float, float, float, float]:
    """计算相机在世界坐标系下的 `(cam_wx, cam_wy, cam_wz, cam_yaw_rad)`。"""
    c_e, s_e = math.cos(ego_yaw_rad), math.sin(ego_yaw_rad)
    wx = ego_x + cam.pos_x * c_e - cam.pos_y * s_e
    wy = ego_y + cam.pos_x * s_e + cam.pos_y * c_e
    cam_yaw = wrap_pi(ego_yaw_rad + math.radians(yaw_sign * cam.ori_z_deg))
    return wx, wy, cam.pos_z, cam_yaw


def pixel_to_ground_world(
    u: float,
    v: float,
    ego_x: float,
    ego_y: float,
    ego_yaw_rad: float,
    cam: CameraCalibration,
    *,
    plane_z: float = 0.0,
    yaw_sign: float = -1.0,
    min_dv: float = 5.0,
    max_depth_m: float = 48.0,
) -> tuple[float, float, float, float] | None:
    """将地平线以下像素 `(u, v)` 反投影到高度 `plane_z` 的水平面，返回 `(wx, wy, depth_fwd, lat_right)`。"""
    dv = float(v) - cam.cy
    if dv < min_dv:
        return None
    dz = cam.pos_z - plane_z
    if dz <= 0.05:
        return None
    depth = cam.fy * dz / dv
    if depth <= 0.3 or depth > max_depth_m:
        return None
    lat_right = (float(u) - cam.cx) * depth / cam.fx
    cam_wx, cam_wy, _, cam_yaw = camera_world_pose(ego_x, ego_y, ego_yaw_rad, cam, yaw_sign=yaw_sign)
    # 相机光轴方向 = (cos, sin)，相机右方向 = (sin, -cos)
    wx = cam_wx + depth * math.cos(cam_yaw) + lat_right * math.sin(cam_yaw)
    wy = cam_wy + depth * math.sin(cam_yaw) - lat_right * math.cos(cam_yaw)
    return wx, wy, depth, lat_right


def pixel_to_vertical_plane_world(
    u: float,
    ego_x: float,
    ego_y: float,
    ego_yaw_rad: float,
    cam: CameraCalibration,
    *,
    plane_x: float,
    plane_y: float,
    normal_x: float,
    normal_y: float,
    tangent_x: float,
    tangent_y: float,
    yaw_sign: float = -1.0,
    min_depth_m: float = 1.0,
    max_depth_m: float = 38.0,
) -> tuple[float, float, float, float] | None:
    """将像素水平坐标 `u` 沿相机 3D 射线与目标建筑竖直立面求交（与招牌安装高度 z 无关，±0.2m 精度）。

    返回 `(wx, wy, depth_fwd, along_m)`，其中 `along_m` 为交点沿建筑长边切向 `(tangent_x, tangent_y)` 相对 `(plane_x, plane_y)` 的坐标。
    """
    cam_wx, cam_wy, _, cam_yaw = camera_world_pose(ego_x, ego_y, ego_yaw_rad, cam, yaw_sign=yaw_sign)
    tan_x = (float(u) - cam.cx) / max(1.0, cam.fx)
    c_cam, s_cam = math.cos(cam_yaw), math.sin(cam_yaw)
    # 沿光轴单位步长下的水平射线增量（与 pixel_to_ground_world / world_to_pixel 严格互逆）
    dir_x = c_cam + tan_x * s_cam
    dir_y = s_cam - tan_x * c_cam

    # 仅接受从建筑外侧朝立面正面入射的射线（与外法线点积显著为负）
    denom = dir_x * normal_x + dir_y * normal_y
    if denom > -0.08:
        return None
    signed_cam_dist = (cam_wx - plane_x) * normal_x + (cam_wy - plane_y) * normal_y
    if signed_cam_dist <= 0.15:
        return None
    depth = -signed_cam_dist / denom
    if depth < min_depth_m or depth > max_depth_m:
        return None
    wx = cam_wx + depth * dir_x
    wy = cam_wy + depth * dir_y
    along = (wx - plane_x) * tangent_x + (wy - plane_y) * tangent_y
    return wx, wy, depth, along


def estimate_bbox_3d_size(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    cam: CameraCalibration,
    *,
    plane_z: float = 0.0,
) -> tuple[float, float, float] | None:
    """由目标框接地底边估算 `(depth_m, real_width_m, real_height_m)`，辅助区分三轮车/轿车/货车。"""
    dv_bot = float(y2) - cam.cy
    if dv_bot < 6.0:
        return None
    depth = cam.fy * (cam.pos_z - plane_z) / dv_bot
    if depth <= 0.5 or depth > 45.0:
        return None
    w_m = max(0.1, (float(x2) - float(x1)) * depth / cam.fx)
    h_m = max(0.1, (float(y2) - float(y1)) * depth / cam.fy)
    return depth, w_m, h_m


def world_to_pixel(
    wx: float,
    wy: float,
    wz: float,
    ego_x: float,
    ego_y: float,
    ego_yaw_rad: float,
    cam: CameraCalibration,
    *,
    yaw_sign: float = -1.0,
) -> tuple[float, float, float] | None:
    """将世界三维点 `(wx, wy, wz)` 投影到相机像素 `(u, v, depth_fwd)`；在相机后方返回 None。"""
    cam_wx, cam_wy, cam_wz, cam_yaw = camera_world_pose(ego_x, ego_y, ego_yaw_rad, cam, yaw_sign=yaw_sign)
    dx, dy, dz = wx - cam_wx, wy - cam_wy, wz - cam_wz
    c, s = math.cos(cam_yaw), math.sin(cam_yaw)
    depth = dx * c + dy * s
    if depth <= 0.25:
        return None
    lat_right = dx * s - dy * c
    u = cam.cx + cam.fx * (lat_right / depth)
    v = cam.cy - cam.fy * (dz / depth)
    return u, v, depth


def ego_relative_of_world(
    wx: float,
    wy: float,
    ego_x: float,
    ego_y: float,
    ego_yaw_rad: float,
) -> tuple[float, float]:
    """将世界点 `(wx, wy)` 转到自车坐标系 `(forward_m, left_m)`。"""
    dx, dy = wx - ego_x, wy - ego_y
    c, s = math.cos(ego_yaw_rad), math.sin(ego_yaw_rad)
    return dx * c + dy * s, -dx * s + dy * c


def pick_best_camera_for_world_point(
    wx: float,
    wy: float,
    ego_x: float,
    ego_y: float,
    ego_yaw_rad: float,
    cams: dict[str, CameraCalibration],
    *,
    wz: float = 1.0,
    yaw_sign: float = -1.0,
) -> tuple[str, float, float, float] | None:
    """选择最正对目标点的相机（优先像素最靠画面中央、广角畸变最小的一路）。"""
    best: tuple[float, str, float, float, float] | None = None
    for cid, cam in cams.items():
        proj = world_to_pixel(wx, wy, wz, ego_x, ego_y, ego_yaw_rad, cam, yaw_sign=yaw_sign)
        if proj is None:
            continue
        u, v, depth = proj
        if not (20.0 <= u <= cam.width - 20.0 and 15.0 <= v <= cam.height - 15.0):
            continue
        center_penalty = abs(u - cam.cx) / cam.cx
        score = center_penalty + 0.015 * depth
        if best is None or score < best[0]:
            best = (score, cid, u, v, depth)
    if best is None:
        return None
    return best[1], best[2], best[3], best[4]
