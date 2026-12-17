"""L3 控制桥接层：复接 scenarios_27_tiered 已实车标定的底盘控制、感知滤波与 OBB 碰撞保护盾。

设计要点：
1. 自动把同级 `scenarios_27_tiered/` 纳入 import 路径，零拷贝复用 L3 `TieredController`、`PowertrainAdapter`、
   `StructuredPerception` 和几何库；
2. 强制覆盖 VLA 评分红线（硬限速 <= 28.4 km/h < 30 km/h，合加速度预算 <= 3.6 m/s² < 5.0 m/s²）；
3. 内置建筑 + 障碍物 OBB 前瞻碰撞护栏，确保探针与三类 VLA 任务全程零碰撞 (-100)。
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from ..config import VLAConfig, WORKSPACE_ROOT


def ensure_tiered_importable() -> Path:
    """确保 `scenarios_27_tiered` 包可被导入（兼容嵌套目录与打包后的扁平目录）。"""
    candidates = [
        WORKSPACE_ROOT / "scenarios_27_tiered",  # 当前工作区：智能驾驶比赛/scenarios_27_tiered/scenarios_27_tiered/
        WORKSPACE_ROOT,                          # 若未来扁平放置于根目录
    ]
    for root in candidates:
        if (root / "scenarios_27_tiered" / "__init__.py").is_file():
            root_str = str(root)
            if root_str not in sys.path:
                sys.path.insert(0, root_str)
            return root
    raise ImportError(
        "未找到 scenarios_27_tiered 包，请确认 `scenarios_27_tiered/scenarios_27_tiered/` 与 `vla_scenarios/` 位于同一工作区。"
    )


ensure_tiered_importable()

from scenarios_27_tiered.common.base_scenario import sim_dt  # noqa: E402
from scenarios_27_tiered.common.controller import PlanCmd, TieredController  # noqa: E402
from scenarios_27_tiered.common.geometry import (  # noqa: E402
    Point2D,
    clamp,
    cumulative_arc_lengths,
    dist,
    obb_corners,
    obb_overlap,
    point_at_arc_length,
    project_onto_path,
    resample_polyline,
    signed_curvature,
    wrap_pi,
)
from scenarios_27_tiered.common.map_topology import MapTopology  # noqa: E402
from scenarios_27_tiered.common.perception import (  # noqa: E402
    FrameObservation,
    PARKING_SLOT_TYPE,
    StructuredPerception,
)
from scenarios_27_tiered.config import TieredConfig, make_config  # noqa: E402


@dataclass(frozen=True)
class StaticBox2D:
    """统一的二维旋转矩形（用于 BuildingInfo / RegionInfo / ObstacleInfo）。"""

    id: str
    name: str
    kind: str
    x: float
    y: float
    z: float
    yaw_rad: float
    length: float
    width: float
    height: float = 0.0
    raw_ori_z_deg: float = 0.0

    def corners(self, pad_l: float = 0.0, pad_w: float = 0.0) -> list[Point2D]:
        return obb_corners(
            self.x,
            self.y,
            self.yaw_rad,
            max(0.1, self.length + 2.0 * pad_l),
            max(0.1, self.width + 2.0 * pad_w),
        )


def extract_vla_boxes(static_data: Any, cfg: VLAConfig) -> tuple[list[StaticBox2D], list[StaticBox2D]]:
    """从 `SceneStaticData.vla_extension` 提取建筑与区域的 2D 旋转框列表。"""
    ext = getattr(static_data, "vla_extension", None)
    if ext is None:
        return [], []

    buildings: list[StaticBox2D] = []
    for b in getattr(ext, "buildings", None) or []:
        raw_oz = float(getattr(b, "ori_z", 0.0))
        yaw = math.radians(cfg.yaw_sign * raw_oz + cfg.yaw_offset_deg)
        buildings.append(
            StaticBox2D(
                id=str(getattr(b, "id", "")),
                name=str(getattr(b, "name", "")),
                kind="BUILDING",
                x=float(b.pos_x),
                y=float(b.pos_y),
                z=float(getattr(b, "pos_z", 0.0)),
                yaw_rad=yaw,
                length=float(b.length),
                width=float(b.width),
                height=float(getattr(b, "height", 0.0)),
                raw_ori_z_deg=raw_oz,
            )
        )

    regions: list[StaticBox2D] = []
    for r in getattr(ext, "regions", None) or []:
        raw_oz = float(getattr(r, "ori_z", 0.0))
        yaw = math.radians(cfg.yaw_sign * raw_oz + cfg.yaw_offset_deg)
        rtype = getattr(r, "type", 0)
        rtype_name = getattr(rtype, "name", str(rtype))
        regions.append(
            StaticBox2D(
                id=str(getattr(r, "id", "")),
                name=rtype_name,
                kind=rtype_name,
                x=float(r.pos_x),
                y=float(r.pos_y),
                z=float(getattr(r, "pos_z", 0.0)),
                yaw_rad=yaw,
                length=float(r.length),
                width=float(r.width),
                height=0.0,
                raw_ori_z_deg=raw_oz,
            )
        )
    return buildings, regions


def build_vla_tiered_config(vla_cfg: VLAConfig) -> TieredConfig:
    """构造带 VLA 安全红线锁的 L3 TieredConfig。"""
    cfg = make_config(level=3, profile="max_score")
    cfg.yaw_sign = vla_cfg.yaw_sign
    cfg.steer_sign = vla_cfg.steer_sign
    cfg.yaw_offset_deg = vla_cfg.yaw_offset_deg
    cfg.max_steer_rad = vla_cfg.max_steer_rad
    cfg.wheelbase = vla_cfg.wheelbase
    cfg.gnss_ref_mode = vla_cfg.gnss_ref_mode
    cfg.chassis_mode = vla_cfg.chassis_mode
    cfg.hard_speed_ceiling = vla_cfg.hard_speed_ceiling_mps
    cfg.cruise_speed = min(vla_cfg.cruise_speed_mps, vla_cfg.hard_speed_ceiling_mps)
    cfg.max_accel = vla_cfg.max_accel_mps2
    cfg.comfort_decel = vla_cfg.comfort_decel_mps2
    cfg.emergency_decel = vla_cfg.emergency_decel_mps2
    cfg.total_acc_budget = vla_cfg.total_acc_budget_mps2
    cfg.a_lat_max = vla_cfg.a_lat_max_mps2
    return cfg


class VLAControlBridge:
    """统一封装 VLA 感知状态更新、路径跟踪、OBB 防撞护栏与 L3 踏板/转向执行。"""

    def __init__(self, static_data: Any, vla_cfg: VLAConfig | None = None) -> None:
        self.vla_cfg = vla_cfg or VLAConfig.from_env()
        self.tiered_cfg = build_vla_tiered_config(self.vla_cfg)
        self.topology = MapTopology(static_data)
        self.perception = StructuredPerception(self.topology, self.tiered_cfg)
        self.controller = TieredController(self.tiered_cfg)
        self.buildings, self.regions = extract_vla_boxes(static_data, self.vla_cfg)
        self._building_polys: list[tuple[StaticBox2D, list[Point2D], float]] = [
            (b, b.corners(), 0.5 * math.hypot(b.length, b.width)) for b in self.buildings
        ]
        self._start_xy: Point2D | None = None
        self.yaw_self_check_done: bool = False
        self.yaw_self_check_ok: bool | None = None
        self.yaw_self_check_gap_deg: float | None = None
        self._upshift_wall_s: float = 0.0
        self._standstill_s: float = 0.0
        self._last_cmd_gear: int = 1
        self._last_cmd_steer: float = 0.0
        self._v21_post_upshift_s: float = 0.0
        self._v21_gear2_stall_s: float = 0.0
        self._v21_gear2_latched: bool = False

    def reset(self) -> None:
        self.perception.reset()
        self.controller.reset()
        self._start_xy = None
        self.yaw_self_check_done = False
        self.yaw_self_check_ok = None
        self.yaw_self_check_gap_deg = None
        self._upshift_wall_s = 0.0
        self._standstill_s = 0.0
        self._last_cmd_gear = 1
        self._last_cmd_steer = 0.0
        self._v21_post_upshift_s = 0.0
        self._v21_gear2_stall_s = 0.0
        self._v21_gear2_latched = False

    def soft_reset_for_restart(self) -> None:
        """同进程重开/切关重置：保留高增益底盘标定与合理起步静摩擦估计，防止重启带速漂移误锁 normal_chassis 或 launch_thr_est=0.0018。"""
        pt = self.controller.lon_state.pt
        was_hg = pt.high_gain_chassis or (self.tiered_cfg.chassis_mode == "high_gain")
        est = max(0.0068, pt.launch_thr_est) if was_hg else 0.0068
        self.perception.reset()
        self.controller.reset()
        if was_hg:
            self.controller.lon_state.pt.high_gain_chassis = True
            self.controller.lon_state.pt.normal_chassis = False
            self.controller.lon_state.pt.launch_thr_est = est
        self._start_xy = None
        self.yaw_self_check_done = False
        self.yaw_self_check_ok = None
        self.yaw_self_check_gap_deg = None
        self._upshift_wall_s = 0.0
        self._standstill_s = 0.0
        self._last_cmd_gear = 1
        self._last_cmd_steer = 0.0
        self._v21_post_upshift_s = 0.0
        self._v21_gear2_stall_s = 0.0
        self._v21_gear2_latched = False

    def update_state(self, msg: Any, dt: float) -> FrameObservation:
        """解析一帧 `SimCarMsg`，并自动完成移动 >=2m 后的平台航向正负号自检。"""
        obs = self.perception.update(msg, dt)
        if self._start_xy is None:
            self._start_xy = (obs.ego.x, obs.ego.y)
        elif not self.yaw_self_check_done and obs.ego.gear == 1:
            moved = dist(obs.ego.x, obs.ego.y, self._start_xy[0], self._start_xy[1])
            if moved >= 2.0:
                vd = math.atan2(obs.ego.y - self._start_xy[1], obs.ego.x - self._start_xy[0])
                gap_deg = math.degrees(wrap_pi(obs.ego.yaw - vd))
                self.yaw_self_check_gap_deg = gap_deg
                self.yaw_self_check_ok = abs(gap_deg) <= 45.0
                self.yaw_self_check_done = True
        return obs

    def min_corridor_clearance(
        self,
        obs: FrameObservation,
        gear: int = 1,
        horizon_m: float = 8.0,
        ignore_obstacle_ids: set[int] | None = None,
    ) -> tuple[float, str]:
        """沿当前朝向做多步车身 OBB 扫掠，返回距最近建筑/障碍物的最小净距 (m) 及触发源。"""
        ego = obs.ego
        dir_sign = -1.0 if gear == 2 else 1.0
        cos_y, sin_y = math.cos(ego.yaw) * dir_sign, math.sin(ego.yaw) * dir_sign
        step_m = 0.75
        n_steps = max(2, int(math.ceil(horizon_m / step_m)))
        ego_l = ego.length + 0.20
        ego_w = ego.width + 2.0 * self.vla_cfg.collision_lat_pad_m
        ego_r = 0.5 * math.hypot(ego_l, ego_w)
        ignore = ignore_obstacle_ids or set()

        # 收集附近候选静态/动态障碍物（不含车位 type=30）
        cand_polys: list[tuple[str, float, float, float, list[Point2D]]] = []
        for b, poly, br in self._building_polys:
            if dist(ego.x, ego.y, b.x, b.y) <= horizon_m + ego_r + br + 2.0:
                cand_polys.append((f"building:{b.name or b.id}", b.x, b.y, br, poly))
        for ob in obs.all_obstacles:
            if ob.type == PARKING_SLOT_TYPE or ob.id in ignore:
                continue
            orad = 0.5 * math.hypot(ob.length, ob.width)
            if dist(ego.x, ego.y, ob.x, ob.y) <= horizon_m + ego_r + orad + 2.0:
                opoly = obb_corners(ob.x, ob.y, ob.yaw, ob.length, ob.width)
                cand_polys.append((f"obs:{ob.id}(t={ob.type})", ob.x, ob.y, orad, opoly))

        if not cand_polys:
            return float("inf"), ""

        for i in range(1, n_steps + 1):
            d_probe = i * step_m
            px = ego.center_x + cos_y * d_probe
            py = ego.center_y + sin_y * d_probe
            epoly = obb_corners(px, py, ego.yaw, ego_l, ego_w)
            for tag, ox, oy, orad, opoly in cand_polys:
                if dist(px, py, ox, oy) > ego_r + orad + 0.3:
                    continue
                if obb_overlap(epoly, opoly):
                    return max(0.0, d_probe - step_m), tag
        return float("inf"), ""

    def apply_safety_shield(
        self,
        obs: FrameObservation,
        cmd: PlanCmd,
        ignore_obstacle_ids: set[int] | None = None,
        enable_collision_shield: bool = True,
    ) -> PlanCmd:
        """强制施加 VLA 30km/h 红线限速与 OBB 前向碰撞护栏。"""
        cap = min(cmd.speed_ceiling, self.vla_cfg.hard_speed_ceiling_mps)
        cmd.speed_ceiling = cap
        cmd.target_speed = min(cmd.target_speed, cap)

        if not enable_collision_shield or cmd.mode in ("HOLD", "STOP") and cmd.target_speed <= 0.01:
            return cmd

        v = obs.ego.speed
        horizon = max(4.0, v * 1.15 + self.vla_cfg.collision_stop_margin_m + 1.5)
        clearance, hit_tag = self.min_corridor_clearance(
            obs,
            gear=cmd.gear,
            horizon_m=horizon,
            ignore_obstacle_ids=ignore_obstacle_ids,
        )
        margin = self.vla_cfg.collision_stop_margin_m
        if math.isfinite(clearance):
            rem = clearance - margin
            if rem <= 0.15:
                cmd.mode = "HOLD"
                cmd.target_speed = 0.0
                cmd.stop_dist = 0.0
                cmd.reason = f"shield_stop:{hit_tag}"
            else:
                safe_v = math.sqrt(max(0.0, 2.0 * self.vla_cfg.comfort_decel_mps2 * rem))
                if safe_v < cmd.target_speed:
                    cmd.target_speed = safe_v
                    cmd.stop_dist = rem
                    cmd.reason = f"shield_slow({rem:.1f}m):{hit_tag}"
        return cmd

    def track_polyline_cmd(
        self,
        obs: FrameObservation,
        path: Sequence[Point2D],
        s_table: Sequence[float],
        hint_idx: int,
        target_speed: float,
        *,
        loop: bool = False,
        stop_at_end: bool = False,
        reverse: bool = False,
        reason: str = "vla_track",
    ) -> tuple[PlanCmd, int, float]:
        """沿任意 2D 折线生成 L3 跟踪 `PlanCmd`（支持前进与直线倒车），返回 `(cmd, new_hint_idx, remaining_dist)`。"""
        if len(path) < 2:
            return PlanCmd(mode="HOLD", target_speed=0.0, gear=3, reason="empty_path"), 0, 0.0

        ego = obs.ego
        total_s = s_table[-1]
        back_w = 15 if not loop else len(path)
        fwd_w = 45 if not loop else len(path)
        proj = project_onto_path(path, s_table, ego.rear_x, ego.rear_y, hint_idx, back_w, fwd_w)
        new_hint = proj.idx
        rem_dist = max(0.0, total_s - proj.s)

        # 速度自适应预瞄距离（园区低速急弯/倒车需较短预瞄，避免切楼角）
        if reverse:
            ld = clamp(2.4 + 0.35 * ego.speed, 2.2, 5.0)
        else:
            ld = clamp(2.8 + 0.45 * ego.speed, 2.8, 9.5)
        target_s = proj.s + ld
        if loop and total_s > 1e-3:
            target_s = target_s % total_s
        else:
            target_s = min(total_s, target_s)
        lx, ly, target_yaw = point_at_arc_length(path, s_table, target_s)

        # 局部曲率 + 航向折角联合限速：2.1 保持已获 1000 满分的高速过弯标定，2.2/2.3 园区采用三次贝塞尔预瞄导引平滑转向！
        is_task_21 = str(reason).startswith("21_")
        bez_ff_kappa: float | None = None
        if (not is_task_21) and (not reverse):
            from .bezier_motion import cubic_bezier_pursuit_target

            (bx_p, by_p), bez_ff_kappa = cubic_bezier_pursuit_target(
                ego.rear_x,
                ego.rear_y,
                ego.yaw,
                (lx, ly),
                target_yaw,
                eval_t=0.52,
            )
            lx, ly = bx_p, by_p
        v_curve = target_speed
        max_kappa = 0.0
        ds_samples = (1.5, 3.5, 5.5, 7.5, 9.5) if is_task_21 else (0.8, 2.0, 3.8, 6.0, 9.0, 11.5)
        span_ds = 1.8 if is_task_21 else 1.3
        for ds in ds_samples:
            s_q = (proj.s + ds) % total_s if (loop and total_s > 1e-3) else min(total_s, proj.s + ds)
            p_prev = point_at_arc_length(path, s_table, max(0.0, s_q - span_ds))[:2]
            p_mid = point_at_arc_length(path, s_table, s_q)[:2]
            p_nxt = point_at_arc_length(path, s_table, min(total_s, s_q + span_ds))[:2]
            k_abs = abs(signed_curvature(p_prev, p_mid, p_nxt))
            if k_abs > max_kappa:
                max_kappa = k_abs
        if is_task_21:
            if max_kappa > 0.02:
                v_curve = min(v_curve, math.sqrt(1.25 / max_kappa))
            # 2.1 高速巡航弯前密采样运动学提前减速包络（步长 2.0m < 2*span_ds 零漏采！）：
            # 26km/h->10km/h 柔和减速 ~17m，杜绝临近 90° 弯才重刹触发 -6.3m/s² 滞后尖峰或大半径甩尾逼近建筑护栏
            for ds_far in (11.5, 13.5, 15.5, 17.5, 19.5, 21.5):
                s_q = (proj.s + ds_far) % total_s if (loop and total_s > 1e-3) else min(total_s, proj.s + ds_far)
                p_prev = point_at_arc_length(path, s_table, max(0.0, s_q - span_ds))[:2]
                p_mid = point_at_arc_length(path, s_table, s_q)[:2]
                p_nxt = point_at_arc_length(path, s_table, min(total_s, s_q + span_ds))[:2]
                k_far = abs(signed_curvature(p_prev, p_mid, p_nxt))
                if k_far > 0.02:
                    v_corner = math.sqrt(1.25 / k_far)
                    v_entry = math.sqrt(v_corner * v_corner + 2.0 * 1.30 * max(0.0, ds_far - 3.5))
                    v_curve = min(v_curve, v_entry)
            # 弯中航向折角联合限速：过弯心尚未回正时防止提前放开目标速度导致转向角被压小、大半径冲出车道外侧
            ref_heading = wrap_pi(ego.yaw + math.pi) if reverse else ego.yaw
            la_ang = math.atan2(ly - ego.rear_y, lx - ego.rear_x)
            head_err = abs(wrap_pi(la_ang - ref_heading))
            if head_err >= math.radians(16.0):
                kappa_head = 2.0 * math.sin(min(0.5 * math.pi, head_err)) / max(2.8, ld)
                v_curve = min(v_curve, max(1.60, math.sqrt(1.25 / max(0.02, 0.85 * kappa_head))))
        else:
            ref_heading = wrap_pi(ego.yaw + math.pi) if reverse else ego.yaw
            la_ang = math.atan2(ly - ego.rear_y, lx - ego.rear_x)
            head_err = abs(wrap_pi(la_ang - ref_heading))
            kappa_head = 2.0 * math.sin(min(0.5 * math.pi, head_err)) / max(2.4, ld)
            eff_kappa = max(max_kappa, 0.80 * kappa_head if head_err >= math.radians(14.0) else 0.0)
            a_lat_lim = (
                float(getattr(self.vla_cfg, "turn_a_lat_patrol_mps2", 0.76))
                if target_speed <= 4.5
                else self.vla_cfg.a_lat_max_mps2
            )
            if eff_kappa > 0.02:
                v_curve = min(v_curve, max(0.95, math.sqrt(a_lat_lim / eff_kappa)))

        # 末端停稳包络（2.1 仅在距终点 <=26m 进入末段减速时再置 stop_dist，确保长直道可正常触发 1->2 升挡；2.2/2.3 保持原柔和减速度）
        mode = "PARK" if reverse else "TRACK"
        stop_d: float | None = None
        v_cmd = min(target_speed, v_curve, self.vla_cfg.hard_speed_ceiling_mps)
        if stop_at_end and not loop:
            if is_task_21 and (not reverse) and rem_dist > 26.0:
                stop_d = None
            else:
                stop_d = rem_dist
            if rem_dist <= 0.30:
                mode = "HOLD"
                v_cmd = 0.0
            else:
                if is_task_21:
                    decel_eff = min(1.05, self.vla_cfg.comfort_decel_mps2 * 0.66)
                    stop_margin = 0.55 if not reverse else 0.15
                else:
                    decel_eff = float(getattr(self.vla_cfg, "patrol_max_decel_mps2", 1.30)) * 0.80
                    stop_margin = 0.15
                v_stop = math.sqrt(max(0.0, 2.0 * decel_eff * max(0.0, rem_dist - stop_margin)))
                v_cmd = min(v_cmd, v_stop)

        # 当前参考点局部曲率供 L3 前馈使用（2.2/2.3 融合三次贝塞尔局部过渡前馈曲率，转向更顺滑）
        p0 = point_at_arc_length(path, s_table, max(0.0, proj.s - 1.2))[:2]
        p1 = point_at_arc_length(path, s_table, proj.s)[:2]
        p2 = point_at_arc_length(path, s_table, min(total_s, proj.s + 1.2))[:2]
        cur_kappa = signed_curvature(p0, p1, p2)
        if bez_ff_kappa is not None:
            cur_kappa = 0.55 * cur_kappa + 0.45 * bez_ff_kappa

        desired_gear = 3 if (mode == "HOLD" and ego.speed < 0.24) else (2 if reverse else 1)
        cmd = PlanCmd(
            mode=mode,
            target_speed=v_cmd,
            speed_ceiling=self.vla_cfg.hard_speed_ceiling_mps,
            lookahead=(lx, ly),
            lat_err=proj.lat_err,
            path_yaw=proj.path_yaw,
            path_curvature=cur_kappa,
            has_rev_ref=reverse,
            stop_dist=stop_d,
            gear=desired_gear,
            reason=reason,
        )
        return cmd, new_hint, rem_dist

    def compute_control(
        self,
        obs: FrameObservation,
        cmd: PlanCmd,
        dt: float,
        metacar_mod: Any = None,
        *,
        ignore_obstacle_ids: set[int] | None = None,
        enable_collision_shield: bool = True,
    ):
        """施加安全护栏、VLA 底盘防锯齿/防升挡墙自愈保护，并调用 L3 TieredController 输出 `metacar.VehicleControl`。"""
        orig_is_21 = str(cmd.reason).startswith("21_")
        safe_cmd = self.apply_safety_shield(
            obs,
            cmd,
            ignore_obstacle_ids=ignore_obstacle_ids,
            enable_collision_shield=enable_collision_shield,
        )
        pt = self.controller.lon_state.pt

        # 防护 1：高增益实车禁止因刹车释放毛刺把静摩擦估计 launch_thr_est 误锁死在 0.0018（根除 98s 龟速锯齿！）
        if pt.high_gain_chassis or self.tiered_cfg.chassis_mode == "high_gain":
            if pt.launch_thr_est < 0.0066:
                pt.launch_thr_est = 0.0068

        # 防护 2：若意外误锁 normal_chassis 且持续卡在 4.78m/s (17.2km/h) 1->2 升挡墙，自动自愈切回高增益脉冲升挡
        if (
            pt.normal_chassis
            and self.tiered_cfg.chassis_mode != "linear"
            and safe_cmd.mode == "TRACK"
            and safe_cmd.stop_dist is None
            and safe_cmd.target_speed >= 6.2
            and 4.60 <= obs.ego.speed <= 5.05
            and pt.prev_throttle >= 0.25
            and abs(obs.ego.accel_lon) < 0.22
        ):
            self._upshift_wall_s += dt
            if self._upshift_wall_s >= 0.45:
                pt.normal_chassis = False
                pt.high_gain_chassis = True
                pt.launch_thr_est = max(0.0068, pt.launch_thr_est)
                pt.upshift_stall_s = max(pt.upshift_stall_s, 0.40)
                self._upshift_wall_s = 0.0
        else:
            self._upshift_wall_s = max(0.0, self._upshift_wall_s - 2.0 * dt)

        # 防护 2b：实车验证 (142238/142439.csv)：MetaCar 升入 2 挡后减速甚至停稳仍会保持在 2 挡！
        # 严禁在 <=3.8m/s 主动清零 in_high_gear（否则 1 挡 0.0078 小油门推不动 2 挡导致半路滑停死）；
        # 反之仅在已确认本段 D 挡曾进过 2 挡 (_v21_gear2_latched) 时，若被暂停清零后持续失速/不动，自动恢复 in_high_gear=True 自愈！
        if orig_is_21:
            if safe_cmd.gear != 1 or self._last_cmd_gear != 1:
                self._v21_gear2_latched = False
            elif pt.in_high_gear or obs.ego.speed >= 5.35:
                self._v21_gear2_latched = True
            elif (
                obs.ego.speed < 2.2
                and 0.0015 <= pt.recent_peak_thr <= 0.020
                and obs.ego.accel_lon_raw >= 1.35
            ):
                self._v21_gear2_latched = False
        if (
            orig_is_21
            and self._v21_gear2_latched
            and (pt.high_gain_chassis or self.tiered_cfg.chassis_mode == "high_gain")
            and (not pt.in_high_gear)
            and safe_cmd.mode == "TRACK"
            and safe_cmd.gear == 1
            and (safe_cmd.stop_dist is None or safe_cmd.stop_dist > 0.8)
            and safe_cmd.target_speed >= 0.8
            and (safe_cmd.target_speed - obs.ego.speed) >= 0.45
            and obs.ego.speed < 4.5
            and pt.prev_throttle >= 0.0068
            and obs.ego.accel_lon <= 0.05
            and obs.ego.accel_lon_raw <= 0.15
        ):
            self._v21_gear2_stall_s += dt
            need_stall_s = 0.80 if obs.ego.speed > 0.12 else 1.25
            if self._v21_gear2_stall_s >= need_stall_s:
                pt.in_high_gear = True
                self._v21_gear2_stall_s = 0.0
        else:
            self._v21_gear2_stall_s = max(0.0, self._v21_gear2_stall_s - 2.0 * dt)

        vc = self.controller.compute(obs, safe_cmd, dt, metacar_mod=metacar_mod)

        # 防护 3：高增益底盘低速满打轮/倒挡抗阻力托底（禁止静止首帧直接跳高油门破静摩擦，避免 60Hz 物理帧爆发 +5m/s²！）
        is_hg = pt.high_gain_chassis or (self.tiered_cfg.chassis_mode == "high_gain")
        is_emg_stop = ("collision_shield_stop" in safe_cmd.reason)
        if obs.ego.speed <= 0.05:
            self._standstill_s += max(0.0, dt)
        else:
            self._standstill_s = 0.0

        # 先施加分段平滑转向角速度与向心加速度联合限幅（2.1 保持已验证满分入库敏捷度，2.2/2.3 强化急弯摩擦圆与回正阻尼）
        is_cmd_21 = str(safe_cmd.reason).startswith("21_")
        dt_c = clamp(dt, 0.01, 0.12)
        if is_cmd_21:
            max_dstr = (2.6 if obs.ego.speed >= 1.5 else 4.0) * dt_c
        elif obs.ego.speed >= 2.3:
            max_dstr = 1.50 * dt_c
        elif obs.ego.speed >= 1.15:
            max_dstr = 1.95 * dt_c
        else:
            max_dstr = 3.45 * dt_c
        if is_hg and not is_emg_stop:
            if is_cmd_21:
                if obs.ego.speed >= 1.45:
                    max_delta = math.atan(1.80 * self.vla_cfg.wheelbase / max(1.0, obs.ego.speed * obs.ego.speed))
                    steer_cap = clamp(max_delta / max(0.20, self.vla_cfg.max_steer_rad), 0.25, 1.0)
                    if abs(vc.steering) > steer_cap:
                        vc.steering = math.copysign(steer_cap, vc.steering)
                vc.steering = clamp(vc.steering, self._last_cmd_steer - max_dstr, self._last_cmd_steer + max_dstr)
            else:
                if obs.ego.speed >= 1.10:
                    lat_steer_budget = 1.08 if safe_cmd.target_speed <= 4.5 else 1.50
                    max_delta = math.atan(lat_steer_budget * self.vla_cfg.wheelbase / max(1.0, obs.ego.speed * obs.ego.speed))
                    steer_cap = clamp(max_delta / max(0.20, self.vla_cfg.max_steer_rad), 0.22, 1.0)
                    if abs(vc.steering) > steer_cap:
                        vc.steering = math.copysign(steer_cap, vc.steering)
                # 回正阻尼 + 三次贝塞尔 S 形舵角变化滤波：消除左右高频抖舵与急打轮横向加速度尖峰
                if obs.ego.speed >= 0.90 and abs(vc.steering) < abs(self._last_cmd_steer) - 0.02 and vc.throttle > 0.0:
                    eff_dstr = min(max_dstr, 1.60 * dt_c)
                else:
                    eff_dstr = max_dstr
                raw_diff = vc.steering - self._last_cmd_steer
                if abs(raw_diff) > 1e-4:
                    from .bezier_motion import bezier_scurve_ease

                    ratio = min(1.0, abs(raw_diff) / max(0.04, eff_dstr))
                    step_mag = min(abs(raw_diff), eff_dstr * (0.35 + 0.65 * bezier_scurve_ease(ratio)))
                    vc.steering = self._last_cmd_steer + math.copysign(step_mag, raw_diff)

        steer_abs = abs(vc.steering)
        steer_frac = clamp((steer_abs - 0.45) / 0.55, 0.0, 1.0)
        steer_unwinding = (abs(self._last_cmd_steer) - steer_abs >= 0.04) and (obs.ego.speed >= 0.80)
        kappa_now = math.tan(steer_abs * self.vla_cfg.max_steer_rad) / max(1.0, self.vla_cfg.wheelbase)
        a_lat_now = (obs.ego.speed * obs.ego.speed) * kappa_now
        is_yield_or_stop = any(k in safe_cmd.reason for k in ("yield", "stop", "gap_wait", "wait"))
        # 满舵完全静止脱困识别：v<=0.05 且满打轮停滞 >=0.45s 时需破除满舵静摩擦，防止油门顶死 0.0090 永远不动（075324 12s 卡死根因）
        full_lock_breakaway = (
            is_hg
            and not pt.in_high_gear
            and safe_cmd.mode == "TRACK"
            and safe_cmd.gear == 1
            and (not is_yield_or_stop)
            and safe_cmd.target_speed >= 1.0
            and (safe_cmd.stop_dist is None or safe_cmd.stop_dist > 2.0)
            and obs.ego.speed <= 0.05
            and self._standstill_s >= 0.45
            and steer_abs >= 0.65
            and obs.ego.accel_lon_raw < 0.50
            and vc.brake <= 0.0
        )
        if (
            is_hg
            and not pt.in_high_gear
            and abs(obs.ego.pitch_deg) < 4.5
            and safe_cmd.mode in ("TRACK", "PARK")
            and safe_cmd.gear in (1, 2)
            and (not is_yield_or_stop)
            and (safe_cmd.stop_dist is None or safe_cmd.stop_dist > (0.8 if is_cmd_21 else 1.8))
            and safe_cmd.target_speed >= 1.0
            and vc.brake <= 0.0
            and 0.0005 < vc.throttle < 0.0115
        ):
            sustain_floor = 0.0
            if safe_cmd.gear == 2:
                if (
                    (obs.ego.speed >= 0.08 or pt.launch_stuck_s >= 0.35)
                    and obs.ego.speed < 0.72
                    and obs.ego.accel_lon < 0.22
                    and obs.ego.accel_lon_raw < 1.00
                ):
                    sustain_floor = 0.0104 if steer_abs >= 0.45 else 0.0094
            elif full_lock_breakaway:
                ramp = clamp((self._standstill_s - 0.45) / 0.80, 0.0, 1.0)
                sustain_floor = 0.0094 + 0.0014 * ramp
            elif steer_abs >= 0.45 and (
                (not steer_unwinding)
                or (is_cmd_21 and steer_abs >= 0.65 and obs.ego.accel_lon < 0.35 and obs.ego.accel_lon_raw < 0.80)
            ):
                if is_cmd_21:
                    # 2.1 专属大舵角弯道抗侧偏拖滞托底：实测满舵 0.0081 仍掉速至 2.2km/h，按舵角线性补偿至 0.0092 稳住弯心速度
                    max_turn_v = min(2.40, max(1.05, safe_cmd.target_speed - 0.10))
                    if (
                        (obs.ego.speed >= 0.10 or pt.launch_stuck_s >= 0.25)
                        and obs.ego.speed < max_turn_v
                        and (safe_cmd.stop_dist is None or safe_cmd.stop_dist > 2.0)
                    ):
                        if obs.ego.accel_lon < 0.55 and obs.ego.accel_lon_raw < 1.15:
                            sustain_floor = 0.0076 + 0.0016 * steer_frac
                        elif obs.ego.accel_lon < 0.85 and obs.ego.accel_lon_raw < 1.45:
                            sustain_floor = 0.0068 + 0.0012 * steer_frac
                else:
                    # 满打轮抗轮胎侧偏拖滞（-0.55m/s²）低速托底：仅在 <1.22m/s 未回正时维持 >=0.0072 防 1.6km/h 锯齿，中速或回正期立即撤除托底防冲刺！
                    max_turn_v = min(1.22, max(0.82, safe_cmd.target_speed - 0.15))
                    if (
                        (obs.ego.speed >= 0.12 or pt.launch_stuck_s >= 0.35)
                        and obs.ego.speed < max_turn_v
                        and (safe_cmd.stop_dist is None or safe_cmd.stop_dist > 2.0)
                    ):
                        if obs.ego.accel_lon < 0.65 and obs.ego.accel_lon_raw < 1.15:
                            sustain_floor = 0.0068 + 0.0010 * steer_frac
                        elif obs.ego.accel_lon < 0.90 and obs.ego.accel_lon_raw < 1.45:
                            sustain_floor = 0.0062 + 0.0008 * steer_frac
            elif is_cmd_21 and safe_cmd.gear == 1 and safe_cmd.mode == "TRACK":
                # 2.1 专属低速直行滑行低谷温和托底（严守原 0.0070~0.0074 稳健阈值，防止 1 挡破摩出现 4.3m/s² 高尖峰）
                if (
                    obs.ego.speed < 0.06
                    and self._standstill_s >= 0.35
                    and obs.ego.accel_lon_raw < 0.25
                    and safe_cmd.target_speed >= 1.5
                    and (safe_cmd.stop_dist is None or safe_cmd.stop_dist > 2.5)
                ):
                    sustain_floor = 0.0072
                elif (
                    0.25 <= obs.ego.speed < 2.20
                    and (safe_cmd.target_speed - obs.ego.speed) >= 0.45
                    and (safe_cmd.stop_dist is None or safe_cmd.stop_dist > 0.85)
                ):
                    if safe_cmd.stop_dist is not None and safe_cmd.stop_dist <= 2.5:
                        if obs.ego.accel_lon < 0.0 and obs.ego.accel_lon_raw < 0.15:
                            sustain_floor = 0.0068
                    elif obs.ego.speed < 0.90 and obs.ego.accel_lon < 0.20 and obs.ego.accel_lon_raw < 0.40:
                        sustain_floor = 0.0068
                    elif obs.ego.speed < 1.55 and obs.ego.accel_lon < 0.35 and obs.ego.accel_lon_raw < 0.60:
                        sustain_floor = 0.0070
                    elif obs.ego.speed >= 1.55 and obs.ego.accel_lon < 0.50 and obs.ego.accel_lon_raw < 0.85:
                        sustain_floor = 0.0073
            else:
                if (
                    (obs.ego.speed >= 0.08 or pt.launch_stuck_s >= 0.35)
                    and obs.ego.speed < 0.72
                    and obs.ego.accel_lon < 0.22
                    and obs.ego.accel_lon_raw < 1.00
                ):
                    sustain_floor = 0.0062
            if sustain_floor > vc.throttle:
                vc.throttle = sustain_floor
                pt.prev_throttle = vc.throttle

        # 防护 4：高增益底盘全速域防急刹、防运动/无停顿换挡、防 P 挡棘爪锁死冲击与摩擦圆转向扭矩预算（严守 60Hz 单帧 ||a|| < 5.0 m/s²！）
        if is_hg and not is_emg_stop:
            d_gear_val = getattr(metacar_mod.GearMode, "DRIVE", 1) if metacar_mod is not None else 1
            r_gear_val = getattr(metacar_mod.GearMode, "REVERSE", 2) if metacar_mod is not None else 2
            p_gear_val = getattr(metacar_mod.GearMode, "PARKING", 3) if metacar_mod is not None else 3
            gear_map = {1: d_gear_val, 2: r_gear_val, 3: p_gear_val}
            is_warmup_hold = (
                safe_cmd.mode == "HOLD"
                and obs.ego.speed <= 0.25
                and any(k in safe_cmd.reason for k in ("warmup", "wait_rule_board", "wait_sign_texture"))
            )

            # 4a) 下调正向加速度与油门上限（2.1 专属放行 1->2 升挡脉冲与 2 挡巡航过渡，2.2/2.3 严守原 ~1.15m/s² 保守包络）
            if (not is_cmd_21) or pt.in_high_gear or obs.ego.speed < 3.80 or vc.brake > 0.0 or safe_cmd.stop_dist is not None:
                self._v21_post_upshift_s = 0.0
            elif self._v21_post_upshift_s > 0.0:
                self._v21_post_upshift_s = max(0.0, self._v21_post_upshift_s - dt_c)

            if vc.throttle > 0.0:
                is_21_upshift_pulse = (
                    is_cmd_21
                    and (not pt.in_high_gear)
                    and safe_cmd.mode == "TRACK"
                    and safe_cmd.gear == 1
                    and safe_cmd.stop_dist is None
                    and safe_cmd.target_speed >= 6.8
                    and vc.throttle >= 0.70
                    and 4.45 <= obs.ego.speed <= 5.25
                    and steer_abs < 0.28
                    and obs.ego.accel_lon_raw < 2.20
                    and a_lat_now < 1.20
                )
                if is_21_upshift_pulse:
                    # 原样放行 powertrain.py 的 0.860 1->2 升挡脉冲，并保持 pt.prev_throttle=0.0 防止滑行结束后高油门暴冲！
                    self._v21_post_upshift_s = 4.0
                    pt.prev_throttle = 0.0
                else:
                    # 若 powertrain 刚发 0.860 升挡脉冲却被大舵角/高加速度拦截，立刻清零本次滑行与 2.5s 冷却，待回正后立刻重试！
                    if is_cmd_21 and (not pt.in_high_gear) and vc.throttle >= 0.70:
                        pt.upshift_pulse_s = 0.0
                        pt.upshift_coast_s = 0.0
                        pt.upshift_cd_s = 0.0
                    # 2.1 专属 1->2 升挡后 2 挡低速接力（滑行后车速常微降至 ~4.35m/s，4.15~5.65m/s 平滑接力快速跨入 in_high_gear）
                    in_21_handoff = False
                    if (
                        is_cmd_21
                        and self._v21_post_upshift_s > 0.0
                        and (not pt.in_high_gear)
                        and pt.upshift_pulse_s <= 0.0
                        and pt.upshift_coast_s <= 0.0
                        and safe_cmd.mode == "TRACK"
                        and safe_cmd.gear == 1
                        and safe_cmd.stop_dist is None
                        and safe_cmd.target_speed >= 6.8
                        and 4.15 <= obs.ego.speed < 5.65
                        and steer_abs < 0.25
                        and obs.ego.accel_lon < 1.40
                        and obs.ego.accel_lon_raw < 1.85
                    ):
                        if obs.ego.speed <= 4.82 and pt.prev_throttle >= 0.065 and obs.ego.accel_lon < 0.12:
                            # 若物理上意外未进 2 挡仍撞 1 挡墙，立即撤销接力交回 powertrain 重新发升挡脉冲
                            self._v21_post_upshift_s = 0.0
                        else:
                            handoff_thr = min(0.165, max(vc.throttle, 0.055, pt.prev_throttle + 0.30 * dt_c))
                            vc.throttle = handoff_thr
                            in_21_handoff = True
                    if is_cmd_21:
                        in_turn_21 = (steer_abs >= 0.22) or (a_lat_now >= 0.85)
                        if obs.ego.speed < 2.2:
                            base_a_max = 1.45
                            a_raw_lim_cap = 1.85
                            vec_lim = 2.45
                        elif in_turn_21:
                            # 复现 142439.csv f=123：弯中严守纵横摩擦圆 (a_vec=5.01 根因)，弯内禁止猛踩油门叠加横向加速度！
                            base_a_max = 1.35
                            a_raw_lim_cap = 1.75
                            vec_lim = 2.55
                        else:
                            base_a_max = 2.00
                            a_raw_lim_cap = 2.55
                            vec_lim = 3.00
                        a_lon_fc = math.sqrt(max(0.45 * 0.45, (base_a_max + 0.08) ** 2 - min(1.45, a_lat_now) ** 2))
                        a_lim = min(base_a_max, a_lon_fc)
                        a_raw_lim = min(a_raw_lim_cap, a_lon_fc + (0.35 if (obs.ego.speed < 2.2 or in_turn_21) else 0.50))
                        unwind_raw_lim = 1.40
                    else:
                        in_turn_21 = False
                        base_a_max = float(getattr(self.vla_cfg, "patrol_max_accel_mps2", 1.05)) + 0.12
                        a_lon_fc = math.sqrt(max(0.50 * 0.50, (base_a_max + 0.06) ** 2 - min(1.25, a_lat_now) ** 2))
                        a_lim = min(base_a_max, a_lon_fc)
                        a_raw_lim = min(1.52, a_lon_fc + 0.34)
                        vec_lim = float(getattr(self.vla_cfg, "turn_vec_acc_limit_mps2", 2.35))
                        unwind_raw_lim = 1.02
                    vec_acc_est = math.hypot(max(0.0, obs.ego.accel_lon_raw), a_lat_now)
                    if (
                        obs.ego.accel_lon >= a_lim
                        or obs.ego.accel_lon_raw >= a_raw_lim
                        or vec_acc_est >= vec_lim
                        or (steer_unwinding and obs.ego.accel_lon_raw >= unwind_raw_lim)
                    ):
                        if is_cmd_21:
                            if obs.ego.accel_lon_raw >= 3.00 or vec_acc_est >= 3.25:
                                vc.throttle = 0.0
                            elif not pt.in_high_gear:
                                vc.throttle = min(vc.throttle, 0.0042 if obs.ego.speed < 2.2 else 0.0065)
                            else:
                                vc.throttle = vc.throttle * 0.45
                        else:
                            vc.throttle = min(vc.throttle, 0.0040 if not pt.in_high_gear else vc.throttle * 0.40)
                    elif not pt.in_high_gear:
                        low_spd_steer_extra = (0.0009 * steer_frac) if (obs.ego.speed < 0.88 and not steer_unwinding) else 0.0
                        if full_lock_breakaway:
                            thr_cap = 0.0110
                        elif is_cmd_21:
                            if safe_cmd.gear == 2:
                                thr_cap = 0.0106 if obs.ego.speed < 0.85 else 0.0102
                            elif obs.ego.speed < 0.85:
                                thr_cap = 0.0072 if steer_abs < 0.30 else (0.0078 + 0.0018 * steer_frac)
                            elif obs.ego.speed < 1.45:
                                thr_cap = 0.0071 if steer_abs < 0.30 else (0.0076 + 0.0016 * steer_frac)
                            elif obs.ego.speed < 2.2:
                                thr_cap = 0.0076 if steer_abs < 0.30 else (0.0078 + 0.0012 * steer_frac)
                            elif obs.ego.speed < 3.6:
                                thr_cap = 0.0120 if in_turn_21 else 0.0155
                            elif obs.ego.speed < 4.5 and (not in_21_handoff):
                                thr_cap = 0.0145 if in_turn_21 else 0.0205
                            else:
                                # 1->2 升挡后的 2 挡低速过渡区（含滑行后 4.15~5.6m/s 接力），放行渐变油门至 0.17
                                thr_cap = 0.170
                        elif obs.ego.speed < 0.85:
                            thr_cap = (
                                0.0106
                                if safe_cmd.gear == 2
                                else (0.0068 if steer_abs < 0.30 else (0.0072 + low_spd_steer_extra))
                            )
                        elif obs.ego.speed < 1.45:
                            thr_cap = (
                                0.0102
                                if safe_cmd.gear == 2
                                else (0.0065 if steer_unwinding else (0.0069 if steer_abs < 0.30 else 0.0072))
                            )
                        elif obs.ego.speed < 2.2:
                            thr_cap = (
                                0.0102
                                if safe_cmd.gear == 2
                                else (0.0068 if steer_unwinding else (0.0074 if steer_abs < 0.30 else 0.0073))
                            )
                        elif obs.ego.speed < 3.6:
                            thr_cap = 0.0112
                        else:
                            thr_cap = 0.0142
                        vc.throttle = min(vc.throttle, thr_cap)
                    elif is_cmd_21 and pt.in_high_gear:
                        if in_turn_21:
                            vc.throttle = min(vc.throttle, 0.115)
                        elif obs.ego.speed < 2.2:
                            vc.throttle = min(vc.throttle, 0.130)
                    pt.prev_throttle = vc.throttle

            # 4c) 零冲击全速域防急刹 + 严苛零速停顿换挡互锁 + 严禁中间停顿误切 P 挡 (gear=3) 棘爪砸停 (-12m/s² 实证根因！)
            req_g_int = int(getattr(vc.gear, "value", vc.gear))
            # longitudinal.py 在 HOLD 低速时会自动注入 gear=3；凡上层未显式请求 gear=3 的一切中间停顿，严禁进入 P 挡！
            if req_g_int == 3 and safe_cmd.gear != 3:
                req_g_int = self._last_cmd_gear if self._last_cmd_gear in (1, 2) else 1
                vc.gear = gear_map[req_g_int]

            if is_warmup_hold:
                vc.gear = d_gear_val
                vc.throttle = 0.0
                vc.brake = 0.015
                pt.prev_throttle = 0.0
                pt.prev_brake = 0.015
            else:
                # 任何挡位切换（D<->R 或最终切入 P）必须满足连续完全静止，且切入 P 挡前必须先回正方向盘防悬架扭转弹跳！
                if req_g_int != self._last_cmd_gear:
                    if req_g_int == 3:
                        # 最终泊车入 P 挡前先回正前轮并静止（2.1 已回正稳停 0.25s 即可入 P，2.2/2.3 保持 0.50s），杜绝满舵入 P 挡冲击！
                        vc.steering = clamp(0.0, self._last_cmd_steer - max_dstr, self._last_cmd_steer + max_dstr)
                        p_wait_s = 0.25 if is_cmd_21 else 0.50
                        if self._standstill_s < p_wait_s or abs(vc.steering) > 0.08:
                            vc.gear = gear_map.get(self._last_cmd_gear, d_gear_val)
                            vc.throttle = 0.0
                            vc.brake = 0.022
                            pt.prev_throttle = 0.0
                            pt.prev_brake = 0.022
                    elif self._standstill_s < 0.22:
                        vc.gear = gear_map.get(self._last_cmd_gear, d_gear_val)
                        vc.throttle = 0.0
                        vc.brake = min(max(vc.brake, 0.016), 0.022)
                        pt.prev_throttle = 0.0
                        pt.prev_brake = vc.brake

                if safe_cmd.mode == "HOLD":
                    vc.throttle = 0.0
                    if obs.ego.speed > 0.15:
                        steer_drag_deduct = 0.015 * abs(vc.steering)
                        hold_brk_cap = (
                            max(0.006, 0.018 - steer_drag_deduct)
                            if obs.ego.speed >= 0.45
                            else max(0.007, 0.016 - 0.010 * abs(vc.steering))
                        )
                        if obs.ego.accel_lon <= -1.85 or obs.ego.accel_lon_raw <= -2.20:
                            hold_brk_cap = 0.0
                        elif obs.ego.accel_lon <= -1.45:
                            hold_brk_cap = min(hold_brk_cap, 0.005)
                        vc.brake = min(vc.brake, hold_brk_cap)
                    else:
                        vc.brake = min(vc.brake, 0.020)
                    pt.prev_throttle = 0.0
                    pt.prev_brake = vc.brake
                elif obs.ego.speed > 0.02 and vc.brake > 0.0:
                    # 复现 142238.csv f=206：brk=0.042 液压建压滞后会砸出 -6.30m/s²！2.1 高速制动严守 <=0.030，低速 <=0.027/0.020
                    is_brk_21 = is_cmd_21 or (orig_is_21 and "shield_" in str(safe_cmd.reason))
                    steer_drag_deduct = 0.016 * abs(vc.steering)
                    if obs.ego.speed >= 4.0:
                        brk_cap = max(0.010, (0.030 if is_brk_21 else 0.024) - steer_drag_deduct)
                    elif obs.ego.speed >= 1.2:
                        brk_cap = max(0.010, (0.027 if is_brk_21 else 0.023) - steer_drag_deduct)
                    else:
                        brk_cap = 0.020 if is_brk_21 else max(0.007, 0.017 - 0.010 * abs(vc.steering))
                    vec_brk_est = math.hypot(min(0.0, obs.ego.accel_lon_raw), a_lat_now)
                    neg_lim = -2.05 if is_brk_21 else -1.95
                    neg_raw_lim = -2.40 if is_brk_21 else -2.30
                    vec_brk_lim = 2.65 if is_brk_21 else 2.50
                    if obs.ego.accel_lon <= neg_lim or obs.ego.accel_lon_raw <= neg_raw_lim or vec_brk_est >= vec_brk_lim:
                        brk_cap = 0.0
                    elif obs.ego.accel_lon <= (neg_lim + 0.35) or vec_brk_est >= (vec_brk_lim - 0.40):
                        brk_cap = min(brk_cap, 0.014 if is_brk_21 else 0.005)
                    if vc.brake > brk_cap:
                        vc.brake = brk_cap
                        pt.prev_brake = vc.brake

        self._last_cmd_gear = int(getattr(vc.gear, "value", vc.gear))
        self._last_cmd_steer = float(vc.steering)
        return vc


__all__ = [
    "FrameObservation",
    "PlanCmd",
    "StaticBox2D",
    "VLAControlBridge",
    "cumulative_arc_lengths",
    "dist",
    "ensure_tiered_importable",
    "extract_vla_boxes",
    "obb_corners",
    "obb_overlap",
    "resample_polyline",
    "sim_dt",
    "wrap_pi",
]
