"""结构化真值感知层（对齐 MetaCar V0.4.0，含自车/障碍物轻量 Kalman 滤波、三参考点解耦与真实转角/踏板反馈）。

核心升级亮点：
1. 三参考点明确分离：
   - `(rear_x, rear_y)`：后轴中心（供横向转向纯跟踪 / Stanley / LQR 与泊车运动学使用）；
   - `(center_x, center_y)` / `(x, y)`：几何/裁判中心（供 02 停止、04 距前车中心 5m、21~24 车位中心使用）；
   - `(front_x, front_y)`：车头保险杠中心（供 18/19/20/25 红灯 0~3m 停止线判据使用）。
2. 带位移滞回的 `signed_speed` + 1D 运动学 `[v, a]` 卡尔曼滤波：
   - 彻底根除上坡微溜时 `8mm` 单帧阈值正负翻转制造 `±15 m/s^2` 假尖峰导致断油卡滞 17 秒的顽疾！
3. 2D 障碍物恒速（CV）卡尔曼滤波 + 世界系位移差分交叉校验：
   - 自动免疫平台单帧 `dt` 速度毛刺以及潜在的“车体系/世界系 `vel_x` 混用”风险。
4. 接入原生 `main_vehicle.steering / throttle / brake` 真实执行器反馈与 `route[i].z` 静态坡道高程前瞻。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .geometry import Point2D, clamp, dist, obb_corners, obb_overlap, simple_box_overlap, wrap_pi
from .map_topology import MapTopology

VEHICLE_TYPES = {6, 18, 19, 20, 22}    # 小汽车、卡车、公交、特种车、动态障碍
VULNERABLE_TYPES = {4, 8, 17, 21, 27}  # 行人(4)、自行车(8/27)、骑手(17)、摩托(21) —— 20题碰行人直接0分！
STATIC_BLOCK_TYPES = {7, 29}           # 静态障碍(7)、道路障碍(29)
SPEED_LIMIT_SIGN_TYPE = 26             # 限速标志 "SpeedLimit|20"
PARKING_SLOT_TYPE = 30                 # 停车位


def _wrap_deg(deg: float) -> float:
    """把任意角度折回 [-180, 180]°，防平台以 [0, 360) 输出时 -0.1° 变成 359.9° 被误判为陡坡。"""
    return (deg + 180.0) % 360.0 - 180.0


def enum_value(val: Any, default: int = 0) -> int:
    """安全取出 Enum 或整数的底层值。"""
    if val is None:
        return default
    raw = getattr(val, "value", val)
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


@dataclass
class EgoState:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    rear_x: float = 0.0         # 后轴中心世界 X（转向运动学基准）
    rear_y: float = 0.0         # 后轴中心世界 Y
    center_x: float = 0.0       # 车辆几何中心世界 X（定点停车/车位裁判基准）
    center_y: float = 0.0       # 车辆几何中心世界 Y
    front_x: float = 0.0        # 车头中心世界 X（停止线裁判基准）
    front_y: float = 0.0        # 车头中心世界 Y
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    speed: float = 0.0          # 当前车速 >=0 (m/s)
    signed_speed: float = 0.0   # 前进 >0，倒车 <0 (m/s)
    yaw: float = 0.0            # 航向角 (rad)
    pitch_deg: float = 0.0      # 真实坡度角 (度)，正为上坡、负为下坡
    map_pitch_ahead_deg: float | None = None  # 静态 3D 地图前瞻坡度角 (度)
    roll_deg: float = 0.0
    raw_ori_x: float = 0.0
    raw_ori_y: float = 0.0
    length: float = 4.60
    width: float = 1.92
    gear: int = 1
    accel_lon: float = 0.0      # 卡尔曼最优纵向加速度估计 (m/s^2)
    accel_lon_raw: float = 0.0  # 带位移符号滞回保护的瞬时加速度估计 dv/dt (m/s^2)
    rear_offset: float = 0.0    # GNSS 定位点在后轴前方多少米（后轴定位=0.0，中心定位≈1.40）
    rear_offset_confirmed: bool = False
    actual_steering: float = 0.0     # main_vehicle.steering 真实反馈 [-1, 1]
    has_steer_feedback: bool = False # 平台是否填充了非零 steering 反馈
    actual_throttle: float = 0.0     # main_vehicle.throttle 真实反馈 [0, 1]
    actual_brake: float = 0.0        # main_vehicle.brake 真实反馈 [0, 1]
    has_pedal_feedback: bool = False


@dataclass
class PerceivedObject:
    id: int
    type: int
    x: float
    y: float
    z: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    speed: float = 0.0
    yaw: float = 0.0
    pitch_deg: float = 0.0
    length: float = 4.5
    width: float = 1.9
    extra_info: str = ""
    forward: float = 0.0        # 在主车前方多少米（负值表示在车后）
    lateral: float = 0.0        # 在主车左侧多少米（正为左，负为右）
    is_occupied: bool = False   # 仅对车位(type=30)有效


@dataclass
class TrafficLightObs:
    valid: bool = False
    id: str = ""
    road_id: str = ""
    x: float = 0.0
    y: float = 0.0
    straight: int = 2           # 1=红灯, 2=绿灯, 3=黄灯
    straight_remain: float = 99.0
    left: int = 2
    left_remain: float = 99.0
    right: int = 2
    right_remain: float = 99.0
    forward: float = 999.0
    front_to_stop_line: float | None = None  # 主车【车头】距停止线距离 (m)


@dataclass
class FrameObservation:
    ego: EgoState = field(default_factory=EgoState)
    vehicles: list[PerceivedObject] = field(default_factory=list)
    vulnerable_users: list[PerceivedObject] = field(default_factory=list)
    static_obstacles: list[PerceivedObject] = field(default_factory=list)
    all_obstacles: list[PerceivedObject] = field(default_factory=list)
    parking_slots: list[PerceivedObject] = field(default_factory=list)
    free_parking_slots: list[PerceivedObject] = field(default_factory=list)
    light: TrafficLightObs = field(default_factory=TrafficLightObs)
    front_to_stop_line: float | None = None
    stop_line_center: Point2D | None = None
    speed_limit_mps: float | None = None
    speed_limit_signs: list[tuple[Point2D, float]] = field(default_factory=list)
    scene_name: str = ""
    end_point: Point2D | None = None
    used_time: float = 0.0
    time_limit: float = 200.0
    dt: float = 0.033


@dataclass
class _ObsKalmanTrack:
    """单个动态障碍物的 2D 恒速（CV）卡尔曼跟踪器状态。"""

    last_frame: int
    last_time: float
    x: float
    y: float
    vx: float
    vy: float
    raw_x: float
    raw_y: float
    vel_hist: list[tuple[float, float]] = field(default_factory=list)


class StructuredPerception:
    """结构化真值感知与状态滤波模块。"""

    def __init__(self, topology: MapTopology, cfg: Any) -> None:
        self.topology = topology
        self.cfg = cfg
        self._prev_signed_speed: float | None = None
        self._acc_dt_accum: float = 0.0
        self._prev_z: float | None = None
        self._prev_xy: Point2D | None = None
        self._prev_yaw: float | None = None
        self._prev_gear: int | None = None
        self._motion_sign: float = 1.0
        self._disp_accum: float = 0.0

        # 1D 运动学 [v, a] 卡尔曼滤波器状态与协方差
        self._kf_init: bool = False
        self._kf_v: float = 0.0
        self._kf_a: float = 0.0
        self._kf_p00: float = 0.1
        self._kf_p01: float = 0.0
        self._kf_p11: float = 1.0

        self._accel_raw: float = 0.0
        self._pitch_ema: float = 0.0
        self._slope_ref_xy: Point2D | None = None
        self._slope_ref_z: float | None = None
        self._dz_slope_deg: float = 0.0
        self._dz_slope_valid: bool = False
        self._pitch_sign: float = 1.0
        self._latched_speed_limit: float | None = None
        self._seen_speed_signs: dict[int, tuple[Point2D, float]] = {}

        self._rear_offset_est: float = self._initial_rear_offset()
        self._rear_offset_samples: list[float] = []
        self._rear_offset_confirmed: bool = cfg.gnss_ref_mode in ("rear", "center")
        self._rear_ref_xy: Point2D | None = None
        self._rear_ref_yaw: float | None = None
        self._rear_ref_gear: int | None = None

        self._has_steer_fb: bool = False
        self._has_pedal_fb: bool = False
        self._obs_tracks: dict[tuple[int, int], _ObsKalmanTrack] = {}
        self._frame_seq: int = 0
        self._sim_clock: float = 0.0

    def _initial_rear_offset(self) -> float:
        if self.cfg.gnss_ref_mode == "center":
            return 0.5 * self.cfg.wheelbase
        return 0.0

    def reset(self) -> None:
        self._prev_signed_speed = None
        self._acc_dt_accum = 0.0
        self._prev_z = None
        self._prev_xy = None
        self._prev_yaw = None
        self._prev_gear = None
        self._motion_sign = 1.0
        self._disp_accum = 0.0
        self._kf_init = False
        self._kf_v = 0.0
        self._kf_a = 0.0
        self._kf_p00, self._kf_p01, self._kf_p11 = 0.1, 0.0, 1.0
        self._accel_raw = 0.0
        self._pitch_ema = 0.0
        self._slope_ref_xy = None
        self._slope_ref_z = None
        self._dz_slope_deg = 0.0
        self._dz_slope_valid = False
        self._pitch_sign = 1.0
        self._latched_speed_limit = None
        self._seen_speed_signs.clear()
        self._rear_offset_est = self._initial_rear_offset()
        self._rear_offset_samples = []
        self._rear_offset_confirmed = self.cfg.gnss_ref_mode in ("rear", "center")
        self._rear_ref_xy = None
        self._rear_ref_yaw = None
        self._rear_ref_gear = None
        self._has_steer_fb = False
        self._has_pedal_fb = False
        self._obs_tracks.clear()
        self._frame_seq = 0
        self._sim_clock = 0.0

    def soft_reset(self) -> None:
        """连续场景切关时仅清除上一子场景锁存的限速标志，保留卡尔曼状态、坡度滤波、执行器反馈标志与后轴偏置标定。"""
        self._latched_speed_limit = None
        self._seen_speed_signs.clear()

    def _update_rear_offset(self, x: float, y: float, yaw: float, gear: int) -> None:
        """基于转弯圆弧弦几何在线辨识 GNSS 参考点距后轴距离 d = d_lat / (2*sin(dyaw/2))。"""
        if self.cfg.gnss_ref_mode != "auto":
            return
        if self._rear_ref_xy is None or self._rear_ref_yaw is None or self._rear_ref_gear != gear:
            self._rear_ref_xy = (x, y)
            self._rear_ref_yaw = yaw
            self._rear_ref_gear = gear
            return
        dx = x - self._rear_ref_xy[0]
        dy = y - self._rear_ref_xy[1]
        chord = math.hypot(dx, dy)
        dyaw = wrap_pi(yaw - self._rear_ref_yaw)
        if chord > 3.0 or (chord > 1.2 and abs(dyaw) < 0.030):
            self._rear_ref_xy = (x, y)
            self._rear_ref_yaw = yaw
            self._rear_ref_gear = gear
            return
        if abs(dyaw) < 0.030 or chord < 0.06:
            return
        mid_yaw = wrap_pi(self._rear_ref_yaw + 0.5 * dyaw)
        d_lat = -dx * math.sin(mid_yaw) + dy * math.cos(mid_yaw)
        denom = 2.0 * math.sin(0.5 * dyaw)
        if abs(denom) > 1e-4:
            raw_d = clamp(d_lat / denom, 0.0, 0.6 * self.cfg.wheelbase)
            self._rear_offset_samples.append(raw_d)
            if len(self._rear_offset_samples) > 12:
                self._rear_offset_samples.pop(0)
            ordered = sorted(self._rear_offset_samples)
            med = ordered[len(ordered) // 2]
            self._rear_offset_est = 0.0 if med < 0.38 else med
            if len(self._rear_offset_samples) >= 2:
                self._rear_offset_confirmed = True
        self._rear_ref_xy = (x, y)
        self._rear_ref_yaw = yaw
        self._rear_ref_gear = gear

    def _update_ego_kalman(self, signed_speed: float, dt: float) -> float:
        """2 状态运动学卡尔曼滤波器 [v, a]，低延迟滤除速度量化台阶噪声。"""
        dt_e = clamp(dt, 0.005, 0.20)
        if not self._kf_init:
            self._kf_v = signed_speed
            self._kf_a = 0.0
            self._kf_p00, self._kf_p01, self._kf_p11 = 0.02, 0.0, 1.0
            self._kf_init = True
            return 0.0

        # 状态预测: v_k = v_{k-1} + a_{k-1}*dt, a_k = 0.96*a_{k-1}
        decay = 0.96
        v_pred = self._kf_v + self._kf_a * dt_e
        a_pred = decay * self._kf_a
        p00 = self._kf_p00 + 2.0 * dt_e * self._kf_p01 + (dt_e * dt_e) * self._kf_p11 + 0.03 * dt_e
        p01 = decay * (self._kf_p01 + dt_e * self._kf_p11)
        p11 = (decay * decay) * self._kf_p11 + 5.5 * dt_e

        # 量测更新: z = signed_speed
        r_meas = 0.0020
        innov = signed_speed - v_pred
        s_cov = p00 + r_meas
        k0 = p00 / s_cov
        k1 = p01 / s_cov
        self._kf_v = v_pred + k0 * innov
        self._kf_a = clamp(a_pred + k1 * innov, -15.0, 15.0)
        self._kf_p00 = max(1e-6, (1.0 - k0) * p00)
        self._kf_p01 = (1.0 - k0) * p01
        self._kf_p11 = max(1e-5, p11 - k1 * p01)
        return self._kf_a

    def _filter_obstacle_velocity(
        self,
        ob_id: int,
        ob_type: int,
        ox: float,
        oy: float,
        ob_yaw: float,
        raw_vx: float,
        raw_vy: float,
    ) -> tuple[float, float]:
        """2D 恒速卡尔曼跟踪 + 世界系位移差分交叉校验（自动纠偏可能出现的车体系速度与单帧毛刺）。"""
        key = (ob_id, ob_type)
        trk = self._obs_tracks.get(key)
        if trk is None or (self._frame_seq - trk.last_frame) > 4 or dist(ox, oy, trk.raw_x, trk.raw_y) > 8.0:
            self._obs_tracks[key] = _ObsKalmanTrack(
                last_frame=self._frame_seq,
                last_time=self._sim_clock,
                x=ox,
                y=oy,
                vx=raw_vx,
                vy=raw_vy,
                raw_x=ox,
                raw_y=oy,
                vel_hist=[(raw_vx, raw_vy)],
            )
            return raw_vx, raw_vy

        dt_ob = clamp(self._sim_clock - trk.last_time, 0.01, 0.35)
        trk.vel_hist.append((raw_vx, raw_vy))
        if len(trk.vel_hist) > 3:
            trk.vel_hist.pop(0)
        if len(trk.vel_hist) == 3:
            med_vx = sorted((trk.vel_hist[0][0], trk.vel_hist[1][0], trk.vel_hist[2][0]))[1]
            med_vy = sorted((trk.vel_hist[0][1], trk.vel_hist[1][1], trk.vel_hist[2][1]))[1]
        else:
            med_vx, med_vy = raw_vx, raw_vy

        # 与世界坐标位置差分速度交叉验证：若上报速度与实际世界位移方向夹角 >65°，自动旋转或回退世界差分速度
        fd_vx = (ox - trk.raw_x) / dt_ob
        fd_vy = (oy - trk.raw_y) / dt_ob
        fd_spd = math.hypot(fd_vx, fd_vy)
        rep_spd = math.hypot(med_vx, med_vy)
        meas_vx, meas_vy = med_vx, med_vy
        if fd_spd > 1.2 and rep_spd > 1.2 and fd_spd < 35.0:
            cos_ang = (fd_vx * med_vx + fd_vy * med_vy) / (fd_spd * rep_spd)
            if cos_ang < math.cos(math.radians(65.0)):
                # 检查是否为车体系纵向速度 (vel_x = v_lon, vel_y = v_lat)
                rot_vx = med_vx * math.cos(ob_yaw) - med_vy * math.sin(ob_yaw)
                rot_vy = med_vx * math.sin(ob_yaw) + med_vy * math.cos(ob_yaw)
                cos_rot = (fd_vx * rot_vx + fd_vy * rot_vy) / (fd_spd * max(1e-3, math.hypot(rot_vx, rot_vy)))
                if cos_rot > 0.75:
                    meas_vx, meas_vy = rot_vx, rot_vy
                else:
                    meas_vx, meas_vy = fd_vx, fd_vy

        # 轻量 alpha-beta (稳态 CV Kalman) 融合位置创新与速度量测
        pred_x = trk.x + trk.vx * dt_ob
        pred_y = trk.y + trk.vy * dt_ob
        rx = ox - pred_x
        ry = oy - pred_y
        trk.x = pred_x + 0.65 * rx
        trk.y = pred_y + 0.65 * ry
        vel_from_pos_x = trk.vx + (0.22 / dt_ob) * rx
        vel_from_pos_y = trk.vy + (0.22 / dt_ob) * ry
        trk.vx = 0.70 * meas_vx + 0.30 * vel_from_pos_x
        trk.vy = 0.70 * meas_vy + 0.30 * vel_from_pos_y
        trk.raw_x = ox
        trk.raw_y = oy
        trk.last_frame = self._frame_seq
        trk.last_time = self._sim_clock
        return trk.vx, trk.vy

    def update(self, msg: Any, dt: float) -> FrameObservation:
        dt_eff = clamp(dt, 1e-3, 0.25)
        self._sim_clock += dt_eff
        gnss = msg.pose_gnss
        mv = msg.main_vehicle
        yaw_sign = float(getattr(self.cfg, "yaw_sign", 1.0))
        yaw_deg = yaw_sign * float(getattr(gnss, "ori_z", 0.0)) + self.cfg.yaw_offset_deg
        yaw = math.radians(yaw_deg)
        cos_y, sin_y = math.cos(yaw), math.sin(yaw)

        x = float(gnss.pos_x)
        y = float(gnss.pos_y)
        pos_z = float(getattr(gnss, "pos_z", 0.0))
        vx = float(getattr(gnss, "vel_x", 0.0))
        vy = float(getattr(gnss, "vel_y", 0.0))
        vz = float(getattr(gnss, "vel_z", 0.0))
        raw_speed = abs(float(getattr(mv, "speed", math.hypot(vx, vy))))
        gear = enum_value(getattr(mv, "gear", 1), default=1)

        # 读取平台原生执行器真实反馈（自动检测平台是否有非零反馈，兼容离线仿真桩）
        fb_steer = float(getattr(mv, "steering", 0.0) or 0.0)
        fb_thr = float(getattr(mv, "throttle", 0.0) or 0.0)
        fb_brk = float(getattr(mv, "brake", 0.0) or 0.0)
        if abs(fb_steer) > 1e-3:
            self._has_steer_fb = True
        if fb_thr > 1e-3 or fb_brk > 1e-3:
            self._has_pedal_fb = True

        # 【修复实车日志 174142.csv 上坡 ±15m/s^2 假尖峰】带累计位移滞回的有符号速度判定：
        # 绝不用单帧 8mm 阈值在 -raw_speed 与 +raw_speed 间来回跳变！
        gear_nom_sign = -1.0 if gear == 2 else 1.0
        if self._prev_gear != gear and raw_speed < 0.15:
            self._motion_sign = gear_nom_sign
            self._disp_accum = 0.0
        self._prev_gear = gear

        disp_proj = 0.0
        if self._prev_xy is not None:
            dx_p, dy_p = x - self._prev_xy[0], y - self._prev_xy[1]
            step_d = math.hypot(dx_p, dy_p)
            if step_d < 4.0:
                disp_proj = dx_p * cos_y + dy_p * sin_y
            else:
                self._disp_accum = 0.0
        if raw_speed < 0.03:
            self._disp_accum = 0.0
            self._motion_sign = gear_nom_sign
        else:
            self._disp_accum = clamp(self._disp_accum * 0.85 + disp_proj, -0.25, 0.25)
            # 只有连续真实反向位移累计超过 30mm 才确认溜车变号；正向累计恢复 >18mm 才切回挡位方向
            if self._disp_accum * gear_nom_sign < -0.030:
                self._motion_sign = -gear_nom_sign
            elif self._disp_accum * gear_nom_sign > 0.018:
                self._motion_sign = gear_nom_sign
        signed_speed = raw_speed * self._motion_sign

        # 1) 瞬时加速度（>=30ms 窗口差分，供诊断与超限监控）
        if self._prev_signed_speed is None:
            self._prev_signed_speed = signed_speed
            self._acc_dt_accum = 0.0
        else:
            self._acc_dt_accum += dt_eff
            if self._acc_dt_accum >= 0.030:
                self._accel_raw = clamp((signed_speed - self._prev_signed_speed) / self._acc_dt_accum, -15.0, 15.0)
                self._prev_signed_speed = signed_speed
                self._acc_dt_accum = 0.0

        # 2) 卡尔曼最优纵向加速度估计
        kf_acc = self._update_ego_kalman(signed_speed, dt_eff)

        # 3) 在线更新后轴偏置估计
        self._update_rear_offset(x, y, yaw, gear)

        # 4) 坡度估计（融合静态 3D 地图高程前瞻 + GNSS dz/ds + 欧拉角，消除 3° 硬跳变）
        raw_ori_y = float(getattr(gnss, "ori_y", 0.0))
        raw_ori_x = float(getattr(gnss, "ori_x", 0.0))
        ori_y = _wrap_deg(raw_ori_y)
        ori_x = _wrap_deg(raw_ori_x)

        if self._slope_ref_xy is None or self._slope_ref_z is None:
            self._slope_ref_xy = (x, y)
            self._slope_ref_z = pos_z
        else:
            seg_xy = math.hypot(x - self._slope_ref_xy[0], y - self._slope_ref_xy[1])
            if seg_xy > 8.0:
                self._slope_ref_xy = (x, y)
                self._slope_ref_z = pos_z
                self._dz_slope_deg = 0.0
                self._dz_slope_valid = False
            elif seg_xy >= 0.80 and abs(signed_speed) > 0.15:
                slope_sign = 1.0 if signed_speed >= 0.0 else -1.0
                dz_deg = clamp(math.degrees(math.atan2((pos_z - self._slope_ref_z) * slope_sign, seg_xy)), -25.0, 25.0)
                self._dz_slope_deg = 0.55 * self._dz_slope_deg + 0.45 * dz_deg if self._dz_slope_valid else dz_deg
                self._dz_slope_valid = True
                self._slope_ref_xy = (x, y)
                self._slope_ref_z = pos_z

        cand_y = ori_y if abs(ori_y) <= 35.0 else 0.0
        cand_x = ori_x if abs(ori_x) <= 35.0 else 0.0
        raw_euler_pitch = cand_y if (abs(cand_y) >= 1.0 or abs(cand_x) < 3.0) else cand_x

        if self._dz_slope_valid:
            if abs(self._dz_slope_deg) < 2.0 and abs(raw_euler_pitch) > 4.0:
                raw_pitch = 0.0
            elif abs(self._dz_slope_deg) >= 3.0 and abs(raw_euler_pitch) >= 3.0:
                self._pitch_sign = -1.0 if (raw_euler_pitch * self._dz_slope_deg < 0.0) else 1.0
                raw_pitch = raw_euler_pitch * self._pitch_sign
            elif abs(raw_euler_pitch) < 1.0:
                raw_pitch = self._dz_slope_deg
            else:
                raw_pitch = raw_euler_pitch * self._pitch_sign
        else:
            raw_pitch = raw_euler_pitch * self._pitch_sign if abs(raw_euler_pitch) >= 2.0 else 0.0

        self._pitch_ema = 0.72 * self._pitch_ema + 0.28 * raw_pitch if self._prev_xy is not None else raw_pitch
        # 连续软死区（1.5°~3.5° 线性平滑过渡，彻底消除 3.0° 处 0 -> 0.5 m/s^2 的阶跃跳变）
        abs_p = abs(self._pitch_ema)
        if abs_p <= 1.5:
            pitch_deg = 0.0
        elif abs_p < 3.5:
            fade_w = (abs_p - 1.5) / 2.0
            pitch_deg = clamp(self._pitch_ema * fade_w, -25.0, 25.0)
        else:
            pitch_deg = clamp(self._pitch_ema, -25.0, 25.0)

        map_pitch_ahead = self.topology.preview_route_pitch_deg(x, y, ahead_m=3.5)

        self._prev_z = pos_z
        self._prev_xy = (x, y)
        self._prev_yaw = yaw

        ego_len = float(getattr(mv, "length", 0.0) or 0.0)
        ego_wid = float(getattr(mv, "width", 0.0) or 0.0)
        ego_len = ego_len if ego_len >= 1.5 else self.cfg.default_length
        ego_wid = ego_wid if ego_wid >= 0.8 else self.cfg.default_width

        d_rear = self._rear_offset_est
        rear_x = x - d_rear * cos_y
        rear_y = y - d_rear * sin_y
        front_x = x + 0.5 * ego_len * cos_y
        front_y = y + 0.5 * ego_len * sin_y

        ego = EgoState(
            x=x,
            y=y,
            z=pos_z,
            rear_x=rear_x,
            rear_y=rear_y,
            center_x=x,
            center_y=y,
            front_x=front_x,
            front_y=front_y,
            vx=vx,
            vy=vy,
            vz=vz,
            speed=raw_speed,
            signed_speed=signed_speed,
            yaw=yaw,
            pitch_deg=pitch_deg,
            map_pitch_ahead_deg=map_pitch_ahead,
            roll_deg=ori_x,
            raw_ori_x=raw_ori_x,
            raw_ori_y=raw_ori_y,
            length=ego_len,
            width=ego_wid,
            gear=gear,
            accel_lon=kf_acc,
            accel_lon_raw=self._accel_raw,
            rear_offset=d_rear,
            rear_offset_confirmed=self._rear_offset_confirmed,
            actual_steering=fb_steer,
            has_steer_feedback=self._has_steer_fb,
            actual_throttle=fb_thr,
            actual_brake=fb_brk,
            has_pedal_feedback=self._has_pedal_fb,
        )

        vehicles: list[PerceivedObject] = []
        vulnerable: list[PerceivedObject] = []
        statics: list[PerceivedObject] = []
        slots: list[PerceivedObject] = []
        self._frame_seq += 1

        tl_positions: list[tuple[float, float]] = []
        for grp in getattr(msg, "traffic_light_groups", None) or []:
            for lt in getattr(grp, "traffic_lights", None) or []:
                pos = getattr(lt, "position", None)
                if pos is not None:
                    tl_positions.append((float(pos.x), float(pos.y)))

        for ob in getattr(msg, "obstacles", None) or []:
            ob_type = enum_value(getattr(ob, "type", 0), default=0)
            extra = getattr(ob, "extra_info", "") or ""
            ob_id = int(getattr(ob, "id", 0))
            ox, oy = float(ob.pos_x), float(ob.pos_y)
            if ob_type == SPEED_LIMIT_SIGN_TYPE and extra:
                parsed = _parse_speed_limit_mps(extra)
                if parsed is not None:
                    self._seen_speed_signs[ob_id] = ((ox, oy), parsed)
                    fwd_s = (ox - ego.x) * cos_y + (oy - ego.y) * sin_y
                    if fwd_s > -8.0:
                        self._latched_speed_limit = (
                            parsed if self._latched_speed_limit is None else min(self._latched_speed_limit, parsed)
                        )
                continue

            if ob_type == 7 and tl_positions and any(math.hypot(ox - tx, oy - ty) <= 2.0 for tx, ty in tl_positions):
                continue
            raw_ovx = float(getattr(ob, "vel_x", 0.0))
            raw_ovy = float(getattr(ob, "vel_y", 0.0))
            ob_yaw = math.radians(yaw_sign * float(getattr(ob, "ori_z", 0.0)) + self.cfg.yaw_offset_deg)
            if ob_type != PARKING_SLOT_TYPE:
                ovx, ovy = self._filter_obstacle_velocity(ob_id, ob_type, ox, oy, ob_yaw, raw_ovx, raw_ovy)
            else:
                ovx, ovy = raw_ovx, raw_ovy

            dx, dy = ox - ego.x, oy - ego.y
            item = PerceivedObject(
                id=ob_id,
                type=ob_type,
                x=ox,
                y=oy,
                z=float(getattr(ob, "pos_z", 0.0)),
                vx=ovx,
                vy=ovy,
                speed=math.hypot(ovx, ovy),
                yaw=ob_yaw,
                pitch_deg=float(getattr(ob, "ori_y", 0.0)) or float(getattr(ob, "ori_x", 0.0)),
                length=float(getattr(ob, "length", 4.5) or 4.5),
                width=float(getattr(ob, "width", 1.9) or 1.9),
                extra_info=extra,
                forward=dx * cos_y + dy * sin_y,
                lateral=-dx * sin_y + dy * cos_y,
            )
            if ob_type == PARKING_SLOT_TYPE:
                slots.append(item)
            elif ob_type in VULNERABLE_TYPES:
                vulnerable.append(item)
            elif ob_type in VEHICLE_TYPES:
                vehicles.append(item)
            elif ob_type in STATIC_BLOCK_TYPES:
                statics.append(item)

        all_obs = vehicles + vulnerable + statics
        if len(self._obs_tracks) > 64:
            self._obs_tracks = {
                k: v for k, v in self._obs_tracks.items() if (self._frame_seq - v.last_frame) <= 12
            }

        free_slots: list[PerceivedObject] = []
        use_obb = self.cfg.parking_level in ("L2", "L3")
        for slot in slots:
            occupied = False
            if use_obb:
                slot_poly = obb_corners(slot.x, slot.y, slot.yaw, slot.length * 0.82, slot.width * 0.80)
                for blocker in all_obs:
                    if math.hypot(blocker.x - slot.x, blocker.y - slot.y) > max(slot.length, blocker.length):
                        continue
                    b_poly = obb_corners(blocker.x, blocker.y, blocker.yaw, blocker.length * 0.85, blocker.width * 0.85)
                    if obb_overlap(slot_poly, b_poly):
                        occupied = True
                        break
            else:
                for blocker in all_obs:
                    if simple_box_overlap(slot.x, slot.y, slot.yaw, slot.length * 0.95, slot.width * 0.95, blocker.x, blocker.y):
                        occupied = True
                        break
            slot.is_occupied = occupied
            if not occupied:
                free_slots.append(slot)

        front_stop_dist, stop_center, stop_road_id = self._nearest_stop_line_ahead(ego)
        light_obs = self._nearest_light_ahead(msg, ego, front_stop_dist, stop_road_id=stop_road_id, stop_center=stop_center)
        st = msg.scene_status
        ep = getattr(st, "end_point", None)
        end_pt = (float(ep.x), float(ep.y)) if ep is not None else None

        return FrameObservation(
            ego=ego,
            vehicles=vehicles,
            vulnerable_users=vulnerable,
            static_obstacles=statics,
            all_obstacles=all_obs,
            parking_slots=slots,
            free_parking_slots=free_slots,
            light=light_obs,
            front_to_stop_line=front_stop_dist,
            stop_line_center=stop_center,
            speed_limit_mps=self._latched_speed_limit,
            speed_limit_signs=list(self._seen_speed_signs.values()),
            scene_name=str(getattr(st, "sub_scene_name", "") or ""),
            end_point=end_pt,
            used_time=float(getattr(st, "used_time", 0.0)),
            time_limit=float(getattr(st, "time_limit", 200.0) or 200.0),
            dt=dt_eff,
        )

    def _nearest_stop_line_ahead(self, ego: EgoState) -> tuple[float | None, Point2D | None, str]:
        cos_y, sin_y = math.cos(ego.yaw), math.sin(ego.yaw)
        best_front_d: float | None = None
        best_center: Point2D | None = None
        best_road_id: str = ""
        half_len = 0.5 * ego.length
        for seg in self.topology.stop_lines:
            if seg.approach_yaw is not None and abs(wrap_pi(ego.yaw - seg.approach_yaw)) > math.radians(65.0):
                continue
            cx, cy = seg.center
            dx, dy = cx - ego.x, cy - ego.y
            front_d = (dx * cos_y + dy * sin_y) - half_len
            lat_center = -dx * sin_y + dy * cos_y
            if -0.8 <= front_d <= 48.0 and abs(lat_center) <= 7.5:
                if best_front_d is None or front_d < best_front_d:
                    best_front_d = front_d
                    best_center = seg.center
                    best_road_id = seg.road_id
        return best_front_d, best_center, best_road_id

    def _nearest_light_ahead(
        self,
        msg: Any,
        ego: EgoState,
        front_stop_dist: float | None,
        stop_road_id: str = "",
        stop_center: Point2D | None = None,
    ) -> TrafficLightObs:
        cos_y, sin_y = math.cos(ego.yaw), math.sin(ego.yaw)
        cur_lane = self.topology.find_nearest_lane(ego.x, ego.y, ego.yaw)
        cur_road_id = cur_lane.road_id if cur_lane is not None else ""
        sl_fwd: float | None = None
        if stop_center is not None:
            sl_fwd = (stop_center[0] - ego.x) * cos_y + (stop_center[1] - ego.y) * sin_y

        all_lights: list[tuple[Any, str, float, float, float]] = []
        for group in getattr(msg, "traffic_light_groups", None) or []:
            for lt in getattr(group, "traffic_lights", None) or []:
                dx = float(lt.position.x) - ego.x
                dy = float(lt.position.y) - ego.y
                fwd = dx * cos_y + dy * sin_y
                lat = -dx * sin_y + dy * cos_y
                d = math.hypot(dx, dy)
                rid = str(getattr(lt, "road_id", "") or "")
                all_lights.append((lt, rid, fwd, lat, d))

        if not all_lights:
            return TrafficLightObs(valid=False, front_to_stop_line=front_stop_dist)

        best = None
        best_fwd = 0.0

        for want_rid in (stop_road_id, cur_road_id):
            if not want_rid:
                continue
            matched = [item for item in all_lights if item[1] == want_rid]
            if matched:
                ahead_matched = [item for item in matched if item[2] > -2.0]
                pool = ahead_matched if ahead_matched else matched
                chosen = min(pool, key=lambda it: (abs(it[3]), it[4]))
                best, _, best_fwd, _, _ = chosen
                break

        if best is None:
            min_fwd = (sl_fwd + 2.0) if sl_fwd is not None else -1.0
            cands = [it for it in all_lights if it[2] > min_fwd and abs(it[3]) <= 28.0]
            if not cands:
                cands = [it for it in all_lights if it[2] > -1.0 and abs(it[3]) <= 28.0]
            if cands:
                chosen = min(cands, key=lambda it: abs(it[3]) * 2.5 + 0.12 * max(0.0, it[2]))
                best, _, best_fwd, _, _ = chosen

        if best is None:
            return TrafficLightObs(valid=False, front_to_stop_line=front_stop_dist)

        if front_stop_dist is not None:
            est_stop: float | None = front_stop_dist
        elif not self.topology.stop_lines:
            est_stop = max(0.0, best_fwd - 0.5 * ego.length - 6.0)
        else:
            est_stop = None

        return TrafficLightObs(
            valid=True,
            id=str(getattr(best, "id", "")),
            road_id=str(getattr(best, "road_id", "")),
            x=float(best.position.x),
            y=float(best.position.y),
            straight=enum_value(getattr(best, "straight_state", 2), default=2),
            straight_remain=float(getattr(best, "straight_remaining_time", 99.0)),
            left=enum_value(getattr(best, "left_state", 2), default=2),
            left_remain=float(getattr(best, "left_remaining_time", 99.0)),
            right=enum_value(getattr(best, "right_state", 2), default=2),
            right_remain=float(getattr(best, "right_remaining_time", 99.0)),
            forward=best_fwd,
            front_to_stop_line=est_stop,
        )


def _parse_speed_limit_mps(extra: str) -> float | None:
    try:
        kmh = float(extra.split("|")[-1].strip())
    except (ValueError, IndexError):
        return None
    return kmh / 3.6 if kmh > 0.0 else None
