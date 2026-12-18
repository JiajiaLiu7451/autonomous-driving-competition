"""D / E 泊位两阶段自适应入库交付规划器（优先顺向一把平滑入位，受限或被拒自动切单次倒车修姿）。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

from ..config import LogisticsConfig, VehicleProfile
from ..perception.geometry import (
    clamp,
    cumulative_arc_lengths,
    dist,
    obb_corners,
    obb_overlap,
    resample_polyline,
    wrap_pi,
)
from ..perception.world_state import BerthTarget, EgoKinematicState, TrackedObstacle
from ..protocol.models import Point2D


@dataclass
class DockingDirective:
    mode: str  # "FORWARD_DOCK" | "REVERSE_PULLOUT" | "FORWARD_REALIGN" | "HOLD_DELIVER"
    path: list[Point2D] = field(default_factory=list)
    s_table: list[float] = field(default_factory=list)
    gear: int = 1  # 1=DRIVE, 2=REVERSE, 3=PARKING
    target_speed_mps: float = 0.0
    stop_dist_m: float = 0.0
    ready_for_deliver: bool = False
    reason: str = ""


@dataclass
class _TruckDockSession:
    berth_id: str
    phase: str = "FORWARD_DOCK"
    reverse_goal_xy: Point2D | None = None
    reverse_path: list[Point2D] = field(default_factory=list)
    adjust_attempts: int = 0


class AdaptiveBerthDocker:
    """越过 4.08 m 泊位偏置入口后的卡车末段精确停靠与回正状态机。"""

    def __init__(self, cfg: LogisticsConfig) -> None:
        self.cfg = cfg
        self._sessions: dict[str, _TruckDockSession] = {}

    def reset_vehicle(self, vehicle_id: str) -> None:
        self._sessions.pop(vehicle_id, None)

    def notify_deliver_rejected(self, vehicle_id: str, berth_id: str, message: str) -> None:
        """当 interact(deliver) 因姿态或角度偏差被拒绝时，自动触发单次倒车拉直微调。"""
        sess = self._sessions.get(vehicle_id)
        if sess is None or sess.berth_id != berth_id:
            sess = _TruckDockSession(berth_id=berth_id)
            self._sessions[vehicle_id] = sess
        if sess.adjust_attempts < 2:
            sess.phase = "TRIGGER_REVERSE"
            sess.adjust_attempts += 1

    def plan_docking(
        self,
        ego: EgoKinematicState,
        berth: BerthTarget,
        obstacles: Sequence[TrackedObstacle],
    ) -> DockingDirective | None:
        """当运输车距已精确解锁的目标泊位 <= 18 m 时接管末段入库控制；否则返回 None 交由干线+窄口规划。"""
        if not berth.is_exact or berth.position is None:
            return None

        bx, by = berth.position
        d_center = dist(ego.center_xy[0], ego.center_xy[1], bx, by)
        if d_center > 18.5:
            return None

        sess = self._sessions.get(ego.vehicle_id)
        if sess is None or sess.berth_id != berth.object_id:
            sess = _TruckDockSession(berth_id=berth.object_id)
            self._sessions[ego.vehicle_id] = sess

        # 若卡车与泊位之间仍隔着泊位入口偏置锥桶 (4.08m 门洞)，先交由 NarrowCorridorPlanner 精确居中穿门后再接管入位
        if sess.phase == "FORWARD_DOCK" and d_center > 4.2 and obstacles:
            ux = (bx - ego.center_xy[0]) / max(1e-6, d_center)
            uy = (by - ego.center_xy[1]) / max(1e-6, d_center)
            for ob in obstacles:
                if not ob.is_static or ob.is_closure_fence:
                    continue
                rx_ob, ry_ob = ob.x - ego.center_xy[0], ob.y - ego.center_xy[1]
                lon = rx_ob * ux + ry_ob * uy
                lat = abs(-uy * rx_ob + ux * ry_ob)
                if -0.7 <= lon <= d_center - 1.2 and lat <= 2.6:
                    return None

        target_yaw = berth.yaw if berth.yaw is not None else math.atan2(by - ego.center_xy[1], bx - ego.center_xy[0])
        yaw_err = abs(wrap_pi(ego.pose.yaw - target_yaw))
        ax_x, ax_y = math.cos(target_yaw), math.sin(target_yaw)
        dx_b, dy_b = bx - ego.center_xy[0], by - ego.center_xy[1]
        lon_rem = dx_b * ax_x + dy_b * ax_y
        lat_rem = -ax_y * dx_b + ax_x * dy_b

        # 满足 3 m 交付半径内的严苛停稳阈值（中心 <= 0.72m，或纵向已到泊位轴线/已停稳对正且中心 <= 1.38m 避免长卡车末段急打方向甩尾压边线）
        tol_m = self.cfg.berth_primary_target_tol_m if sess.adjust_attempts == 0 else self.cfg.berth_deliver_radius_m
        is_nearly_stopped = abs(ego.speed_mps) <= 0.08
        reached_spot = (
            (d_center <= tol_m)
            or (abs(lon_rem) <= 0.55 and d_center <= 1.55)
            or (is_nearly_stopped and d_center <= 1.38 and abs(lat_rem) <= 0.75 and yaw_err <= math.radians(15.0))
        )
        heading_ok = (berth.yaw is None) or (yaw_err <= math.radians(22.0)) or (sess.adjust_attempts >= 2)
        if sess.phase != "TRIGGER_REVERSE" and sess.phase != "REVERSE_PULLOUT":
            if reached_spot and heading_ok:
                sess.phase = "HOLD_DELIVER"
                is_stopped = abs(ego.speed_mps) <= 0.05
                return DockingDirective(
                    mode="HOLD_DELIVER",
                    path=[ego.center_xy, (bx, by)],
                    s_table=[0.0, max(0.01, d_center)],
                    gear=3 if is_stopped else 1,
                    target_speed_mps=0.0,
                    stop_dist_m=0.0,
                    ready_for_deliver=is_stopped,
                    reason=f"dock_hold(d={d_center:.2f}m,stopped={is_stopped})",
                )

        # 检查是否需要启动单次倒车修姿（顺向进近角度过陡、已滑过泊位轴线 >1.38m 无法前进回位、或刚被 deliver 拒绝）
        need_reverse = sess.phase == "TRIGGER_REVERSE" or (
            sess.phase == "FORWARD_DOCK"
            and sess.adjust_attempts < 2
            and (
                (d_center < 4.2 and berth.yaw is not None and yaw_err > math.radians(38.0))
                or (lon_rem < -1.38 and is_nearly_stopped)
            )
        )
        if need_reverse:
            pull_dist = 5.6
            rx = bx - math.cos(target_yaw) * pull_dist
            ry = by - math.sin(target_yaw) * pull_dist
            rev_pts = self._build_smooth_curve(ego.center_xy, ego.pose.yaw + math.pi, (rx, ry), target_yaw + math.pi)
            if self._curve_collision_free(rev_pts, ego.profile, obstacles, reverse=True):
                sess.phase = "REVERSE_PULLOUT"
                sess.reverse_goal_xy = (rx, ry)
                sess.reverse_path = rev_pts
                sess.adjust_attempts = max(1, sess.adjust_attempts)
            else:
                sess.phase = "FORWARD_DOCK"

        if sess.phase == "REVERSE_PULLOUT" and sess.reverse_goal_xy is not None:
            d_rev = dist(ego.center_xy[0], ego.center_xy[1], sess.reverse_goal_xy[0], sess.reverse_goal_xy[1])
            if d_rev <= 0.85:
                sess.phase = "FORWARD_REALIGN"
            else:
                s_tab = cumulative_arc_lengths(sess.reverse_path)
                return DockingDirective(
                    mode="REVERSE_PULLOUT",
                    path=sess.reverse_path,
                    s_table=s_tab,
                    gear=2,
                    target_speed_mps=min(self.cfg.reverse_dock_speed_mps, max(0.45, 0.45 * d_rev)),
                    stop_dist_m=d_rev,
                    ready_for_deliver=False,
                    reason=f"reverse_realign(rem={d_rev:.2f}m)",
                )

        # 顺向一把平滑 Hermite 入位轨迹（限制末段横向最大斜率 <= 0.11，彻底杜绝 6.8m 长卡车近距急折线导致后悬外摆压边线）
        max_lat_pull = max(0.10, 0.11 * max(0.0, lon_rem))
        clamped_lat = clamp(lat_rem, -max_lat_pull, max_lat_pull)
        aim_x = bx - (-ax_y) * (lat_rem - clamped_lat)
        aim_y = by - ax_x * (lat_rem - clamped_lat)
        fwd_pts = self._build_smooth_curve(ego.center_xy, ego.pose.yaw, (aim_x, aim_y), target_yaw)
        if not self._curve_collision_free(fwd_pts, ego.profile, obstacles, reverse=False):
            # 若曲线受侧面障碍限制，退化为对准安全目标点的低速直连走廊
            fwd_pts = resample_polyline([ego.center_xy, (aim_x, aim_y)], step=0.45)
        s_tab = cumulative_arc_lengths(fwd_pts)
        rem_s = s_tab[-1] if s_tab else d_center
        v_cmd = min(self.cfg.berth_approach_speed_mps, math.sqrt(2.0 * 1.15 * max(0.0, rem_s - 0.15)))
        if rem_s <= 0.35:
            v_cmd = 0.0
        return DockingDirective(
            mode=sess.phase,
            path=fwd_pts,
            s_table=s_tab,
            gear=1,
            target_speed_mps=v_cmd,
            stop_dist_m=rem_s,
            ready_for_deliver=(d_center <= tol_m and abs(ego.speed_mps) <= 0.05),
            reason=f"forward_dock(rem={rem_s:.2f}m)",
        )

    @staticmethod
    def _build_smooth_curve(p0: Point2D, yaw0: float, p1: Point2D, yaw1: float) -> list[Point2D]:
        chord = dist(p0[0], p0[1], p1[0], p1[1])
        if chord < 0.5:
            return [p0, p1]
        scale = 0.85 * chord
        t0x, t0y = math.cos(yaw0) * scale, math.sin(yaw0) * scale
        t1x, t1y = math.cos(yaw1) * scale, math.sin(yaw1) * scale
        raw: list[Point2D] = []
        steps = max(10, int(math.ceil(chord / 0.45)))
        for k in range(steps + 1):
            u = k / steps
            u2 = u * u
            u3 = u2 * u
            h00 = 2.0 * u3 - 3.0 * u2 + 1.0
            h10 = u3 - 2.0 * u2 + u
            h01 = -2.0 * u3 + 3.0 * u2
            h11 = u3 - u2
            raw.append((
                h00 * p0[0] + h10 * t0x + h01 * p1[0] + h11 * t1x,
                h00 * p0[1] + h10 * t0y + h01 * p1[1] + h11 * t1y,
            ))
        return resample_polyline(raw, step=0.45)

    @staticmethod
    def _curve_collision_free(
        pts: Sequence[Point2D],
        profile: VehicleProfile,
        obstacles: Sequence[TrackedObstacle],
        *,
        reverse: bool = False,
    ) -> bool:
        if len(pts) < 2 or not obstacles:
            return True
        near_obs = [
            ob.corners(pad_l=0.08, pad_w=0.08)
            for ob in obstacles
            if dist(pts[0][0], pts[0][1], ob.x, ob.y) <= 24.0
        ]
        if not near_obs:
            return True
        for i in range(0, len(pts), 2):
            j = min(i + 1, len(pts) - 1)
            k = max(0, j - 1)
            seg_yaw = math.atan2(pts[j][1] - pts[k][1], pts[j][0] - pts[k][0])
            veh_yaw = wrap_pi(seg_yaw + math.pi) if reverse else seg_yaw
            ego_box = obb_corners(pts[i][0], pts[i][1], veh_yaw, profile.length, profile.width)
            for ob_poly in near_obs:
                if obb_overlap(ego_box, ob_poly):
                    return False
        return True
