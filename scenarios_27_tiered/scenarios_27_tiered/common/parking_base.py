"""四类泊车公共状态机基类（21 垂直 / 22 平行 / 23 异形 / 24 斜坡 共用）。

把泊车拆成学生一眼就懂的「驾校科目二四阶段」：
1. APPROACH（前进找预备点）：沿行车道开到车位前方的倒车起点 P_stage 停稳；
2. REVERSE_IN（挂倒挡入库）：调用 `algorithms/parking_geom.py` 生成的轨迹慢速倒进车位；
   - L2/L3：若平台是车辆中心定位（rear_offset≈1.4m），入库首 0.2s 自动辨识后轴偏置并即时校准倒车轨迹！
3. STRAIGHTEN（自动修方向，L2/L3 启用）：倒歪了或前后偏了，自动往前/往后微调拉正再停稳；
4. HOLD（挂 P 挡满刹保持 5.35 秒）：防坡道溜车，稳拿 210 满分！
"""

from __future__ import annotations

import math
from typing import Any

from ..algorithms.parking_geom import ParkingPlan, build_parking_plan
from .base_scenario import BaseScenario
from .controller import PlanCmd
from .geometry import (
    Point2D,
    clamp,
    cumulative_arc_lengths,
    dist,
    point_at_arc_length,
    project_onto_path,
    resample_polyline,
    wrap_pi,
)
from .perception import FrameObservation, PerceivedObject


class ParkingScenarioBase(BaseScenario):
    """四类泊车通用状态机基类：APPROACH -> REVERSE_IN -> (STRAIGHTEN / CENTER_ADJUST) -> HOLD。"""

    PARKING_STYLE: str = "perpendicular"  # "perpendicular" | "parallel" | "angled"
    DEFAULT_SLOT_ANGLE_DEG: float = 90.0

    def __init__(self, topology, cfg=None) -> None:
        super().__init__(topology, cfg)
        self._phase: str = "APPROACH"
        self._target_slot: PerceivedObject | None = None
        self._plan: ParkingPlan | None = None
        self._rev_s: list[float] = []
        self._rev_hint: int = 0
        self._adjust_count: int = 0
        self._recalibrated_rear: bool = False
        self._pullup_goal: Point2D = (0.0, 0.0)
        self._lane_yaw: float = 0.0
        self._aisle_proj: Point2D = (0.0, 0.0)
        self._base_approach_path: list[Point2D] = []
        self._parallel_pulled_fwd: bool = False

    def reset(self) -> None:
        super().reset()
        self._phase = "APPROACH"
        self._target_slot = None
        self._plan = None
        self._rev_s = []
        self._rev_hint = 0
        self._adjust_count = 0
        self._recalibrated_rear = False
        self._base_approach_path = []
        self._parallel_pulled_fwd = False

    def _build_aisle_lane_path(self, obs: FrameObservation) -> list[Point2D]:
        """优先沿高精地图当前行车道拼接直通通道参考线，避免 MetaCar 泊车场景 static.route 拐进车位或压双黄线。"""
        cur_lane = self.topology.find_nearest_lane(obs.ego.x, obs.ego.y, obs.ego.yaw)
        if cur_lane is None:
            return []
        chain = self.topology.stitch_lane_chain(cur_lane)
        if len(chain) < 2:
            return []
        # 仅保留自车后方 4m 起的向前段，并确保末端再顺直延伸 20m，防止短车道截断预备点投影
        s_tab = cumulative_arc_lengths(chain)
        ego_p = project_onto_path(chain, s_tab, obs.ego.x, obs.ego.y, 0, 0, len(chain))
        trimmed = [p for i, p in enumerate(chain) if s_tab[i] >= max(0.0, ego_p.s - 4.0)]
        if len(trimmed) < 2:
            trimmed = list(chain)
        ex0, ey0 = trimmed[-2]
        ex1, ey1 = trimmed[-1]
        end_yaw = math.atan2(ey1 - ey0, ex1 - ex0)
        trimmed.append((ex1 + math.cos(end_yaw) * 20.0, ey1 + math.sin(end_yaw) * 20.0))
        return resample_polyline(trimmed, step=0.8)

    def _extend_approach_to_stage(self, obs: FrameObservation, stage_pt: Point2D) -> None:
        """沿真实行车道平滑横向过渡到倒车预备点 P_stage，并保持平行于车位外侧直行，绝不斜切撞旁车或压双黄线。"""
        base = self._base_approach_path or self.path
        if len(base) < 2:
            return
        base_s = cumulative_arc_lengths(base)
        st_proj = project_onto_path(base, base_s, stage_pt[0], stage_pt[1], 0, 0, len(base))
        ego_p = project_onto_path(base, base_s, obs.ego.x, obs.ego.y, 0, 0, len(base))
        sl_p = project_onto_path(base, base_s, self._target_slot.x, self._target_slot.y, 0, 0, len(base))

        # 若预备点就在参考线末段内且横向偏差极小，直接保持原车道中心线
        if st_proj.s < base_s[-1] - 2.5 and abs(st_proj.lat_err) <= 0.25:
            self.set_path(base)
            return

        # 在车位前做平滑余弦横向过渡至目标横向偏置 lat_target：
        # 连续场景长直道平行泊车须提前在后方停放车尾部前（sl_p.s - 10.5m）用 20m 缓变曲线完成侧移，
        # 彻底避免高速进近切弯滞后擦碰后方停放车角；短距单场景保持原有 11m 过渡区间。
        lat_target = st_proj.lat_err
        s_end = max(st_proj.s + 3.5, ego_p.s + 6.0)
        is_cont_long = len(self.topology.route_pts) >= 700
        lead_before_slot = 10.5 if (is_cont_long and self.PARKING_STYLE == "parallel") else 7.5
        s_shift_end = max(ego_p.s + 4.0, min(st_proj.s - 2.0, sl_p.s - lead_before_slot))
        shift_len = 20.0 if (is_cont_long and s_shift_end - ego_p.s >= 22.0) else 11.0
        s_shift_start = max(ego_p.s + 1.5, s_shift_end - shift_len)
        if s_shift_end <= s_shift_start + 1.0:
            s_shift_start = ego_p.s
            s_shift_end = max(ego_p.s + 3.0, st_proj.s - 1.0)

        s_start = max(0.0, ego_p.s - 2.0)
        pts: list[Point2D] = []
        s_cur = s_start
        while s_cur <= s_end + 1e-3:
            if s_cur <= base_s[-1]:
                bx, by, byaw = point_at_arc_length(base, base_s, s_cur)
            else:
                bx0, by0, byaw = point_at_arc_length(base, base_s, base_s[-1])
                extra = s_cur - base_s[-1]
                bx = bx0 + math.cos(byaw) * extra
                by = by0 + math.sin(byaw) * extra
            if s_cur <= s_shift_start:
                lat = 0.0
            elif s_cur >= s_shift_end:
                lat = lat_target
            else:
                u = (s_cur - s_shift_start) / max(1e-3, s_shift_end - s_shift_start)
                lat = lat_target * 0.5 * (1.0 - math.cos(math.pi * u))
            pts.append((bx - math.sin(byaw) * lat, by + math.cos(byaw) * lat))
            s_cur += 0.6
        if len(pts) >= 2:
            self.set_path(resample_polyline(pts, step=0.6), allow_corridor_smooth=False)

    def _build_plan_with_offset(self, obs: FrameObservation, rear_offset: float) -> None:
        assert self._target_slot is not None
        r = self.p("turn_radius", self.cfg.parking_turn_radius)
        cur_ln = self.topology.find_nearest_lane(self._aisle_proj[0], self._aisle_proj[1], self._lane_yaw)
        half_lim = max(2.25, 0.5 * cur_ln.width) if cur_ln is not None else 2.65
        plan = build_parking_plan(
            style=self.PARKING_STYLE,
            slot_x=self._target_slot.x,
            slot_y=self._target_slot.y,
            slot_yaw=self._target_slot.yaw,
            lane_yaw=self._lane_yaw,
            aisle_proj_x=self._aisle_proj[0],
            aisle_proj_y=self._aisle_proj[1],
            level=self.cfg.parking_level,
            turn_radius=r,
            rear_offset=rear_offset,
            obstacles=obs.all_obstacles,
            ego_length=obs.ego.length,
            ego_width=obs.ego.width,
            aisle_half_limit=half_lim,
        )
        self._plan = plan
        self._rev_s = cumulative_arc_lengths(plan.rev_path)
        self._rev_hint = 0
        self._extend_approach_to_stage(obs, plan.stage_center_pt)

    def _select_and_plan_slot(self, obs: FrameObservation) -> bool:
        if self._target_slot is not None and self._plan is not None:
            return True
        if len(self.path) < 2:
            return False

        # 优先使用高精地图真实行车道中心线作为泊车通道基准（彻底免疫 static.route 拐入车位或压黄线）
        aisle_lane = self._build_aisle_lane_path(obs)
        if len(aisle_lane) >= 2:
            self.set_path(aisle_lane, allow_corridor_smooth=False)
        self._base_approach_path = list(self.path)
        cand_slots = obs.free_parking_slots
        chosen: PerceivedObject | None = None
        if cand_slots:
            if obs.end_point is not None:
                chosen = min(cand_slots, key=lambda s: dist(s.x, s.y, obs.end_point[0], obs.end_point[1]))
            else:
                ahead = [s for s in cand_slots if s.forward > -4.0]
                pool = ahead if ahead else cand_slots
                chosen = min(pool, key=lambda s: dist(obs.ego.x, obs.ego.y, s.x, s.y))
        elif obs.end_point is not None:
            ep_proj = project_onto_path(self.path, self.s_table, obs.end_point[0], obs.end_point[1], 0, 0, len(self.path))
            if abs(ep_proj.lat_err) > 1.2:
                sign_side = 1.0 if ep_proj.lat_err < 0.0 else -1.0
                yaw_guess = (
                    ep_proj.path_yaw
                    if self.PARKING_STYLE == "parallel"
                    else ep_proj.path_yaw + sign_side * math.radians(self.DEFAULT_SLOT_ANGLE_DEG)
                )
                chosen = PerceivedObject(
                    id=-1, type=30, x=obs.end_point[0], y=obs.end_point[1], yaw=yaw_guess, length=5.4, width=2.5
                )

        if chosen is None:
            return False

        # 连续场景中若平台终点 end_point 与车位中心存在 0.15~0.70m 细微偏移，取中点以同时满足车位四角不压线与终点距离判据
        if obs.end_point is not None:
            d_ep = dist(chosen.x, chosen.y, obs.end_point[0], obs.end_point[1])
            if 0.15 < d_ep < 0.70:
                chosen = PerceivedObject(
                    id=chosen.id,
                    type=chosen.type,
                    x=0.5 * (chosen.x + obs.end_point[0]),
                    y=0.5 * (chosen.y + obs.end_point[1]),
                    z=chosen.z,
                    yaw=chosen.yaw,
                    length=chosen.length,
                    width=chosen.width,
                    extra_info=chosen.extra_info,
                )

        self._target_slot = chosen
        sl_proj = project_onto_path(self.path, self.s_table, chosen.x, chosen.y, 0, 0, len(self.path))
        self._lane_yaw = sl_proj.path_yaw
        self._aisle_proj = (sl_proj.proj_x, sl_proj.proj_y)
        self._build_plan_with_offset(obs, obs.ego.rear_offset)
        slots_info = [
            f"id={s.id}@({s.x:.2f},{s.y:.2f},yaw={math.degrees(s.yaw):.1f}°,L={s.length:.1f},W={s.width:.1f},occ={s.is_occupied})"
            for s in obs.parking_slots[:8]
        ]
        near_lanes = sorted(
            self.topology.lanes.values(),
            key=lambda ln: min(dist(chosen.x, chosen.y, ln.centerline[0][0], ln.centerline[0][1]), dist(chosen.x, chosen.y, ln.centerline[-1][0], ln.centerline[-1][1])),
        )[:8]
        lanes_info = [
            f"{ln.road_id}/{ln.lane_id}(w={ln.width:.1f},L={ln.left_line_type},R={ln.right_line_type},p0=({ln.centerline[0][0]:.1f},{ln.centerline[0][1]:.1f}),p1=({ln.centerline[-1][0]:.1f},{ln.centerline[-1][1]:.1f}))"
            for ln in near_lanes
        ]
        near_obs = [
            f"id={o.id}(t={o.type})@({o.x:.1f},{o.y:.1f},yaw={math.degrees(o.yaw):.0f}°,L={o.length:.1f},W={o.width:.1f})"
            for o in obs.all_obstacles
            if dist(chosen.x, chosen.y, o.x, o.y) <= 22.0
        ][:10]
        rt = self.topology.route_pts
        rt_info = (
            f"n={len(rt)} [({rt[0][0]:.2f},{rt[0][1]:.2f}),({rt[len(rt)//3][0]:.2f},{rt[len(rt)//3][1]:.2f}),({rt[2*len(rt)//3][0]:.2f},{rt[2*len(rt)//3][1]:.2f}),({rt[-1][0]:.2f},{rt[-1][1]:.2f})]"
            if len(rt) >= 4
            else f"n={len(rt)} {rt}"
        )
        print(
            f"[泊车地图自检] S{self.SCENARIO_ID} slot=({chosen.x:.2f},{chosen.y:.2f},yaw={math.degrees(chosen.yaw):.1f}°) "
            f"aisle=({self._aisle_proj[0]:.2f},{self._aisle_proj[1]:.2f},yaw={math.degrees(self._lane_yaw):.1f}°) "
            f"stage=({self._plan.stage_center_pt[0]:.2f},{self._plan.stage_center_pt[1]:.2f}) "
            f"park_yaw={math.degrees(self._plan.park_yaw):.1f}° | route:{rt_info}\n"
            f"  slots({len(obs.parking_slots)})={slots_info}\n"
            f"  near_lanes({len(self.topology.lanes)})={lanes_info}\n"
            f"  near_obs={near_obs}",
            flush=True,
        )
        return True

    def _rear_axle_xy(self, obs: FrameObservation) -> Point2D:
        d_rear = self._plan.planned_rear_offset if self._plan is not None else obs.ego.rear_offset
        return (
            obs.ego.x - d_rear * math.cos(obs.ego.yaw),
            obs.ego.y - d_rear * math.sin(obs.ego.yaw),
        )

    def step(self, msg: Any, obs: FrameObservation) -> PlanCmd:
        if not self.ensure_default_path(msg, obs):
            return PlanCmd(mode="HOLD", target_speed=0.0, reason="park_no_path")

        self._select_and_plan_slot(obs)
        if self._target_slot is None or self._plan is None:
            return self.track_path_cmd(
                obs, max_speed=self.cfg.parking_approach_speed * 1.4, reason=f"s{self.SCENARIO_ID}_search_slot"
            )

        slot = self._target_slot
        rev_speed = self.p("reverse_speed", self.cfg.parking_maneuver_speed)

        # ==================== 阶段 1：前进至倒车预备点 P_stage ====================
        if self._phase == "APPROACH":
            # 进近途中若已首次辨识出平台中心 GNSS 偏置（~1.5m），趁尚未停车提前更新预备点实现一次丝滑到位
            if (
                not self._recalibrated_rear
                and obs.ego.rear_offset_confirmed
                and abs(obs.ego.rear_offset - self._plan.planned_rear_offset) > 0.35
            ):
                self._recalibrated_rear = True
                self._build_plan_with_offset(obs, obs.ego.rear_offset)
            st_proj = project_onto_path(
                self.path, self.s_table, self._plan.stage_center_pt[0], self._plan.stage_center_pt[1], 0, 0, len(self.path)
            )
            ego_proj = self.project_ego(obs)
            rem = st_proj.s - ego_proj.s
            slope_tol = 0.30 if abs(obs.ego.pitch_deg) >= 5.0 else 0.18
            if (rem <= slope_tol and obs.ego.speed < 0.18) or (rem < -0.15 and obs.ego.speed < 0.25):
                self._phase = "REVERSE_IN"
                self._rev_hint = 0
            else:
                if len(self.topology.route_pts) >= 700 and rem > 6.0 and abs(obs.ego.pitch_deg) < 5.0:
                    # 连续场景泊车前导路段可达 60~250m：远处按巡航速高速接近，在距待泊点 5.5m 处平滑收敛至 2.2m/s（零阶跃衔接精确寻位）
                    v_far = math.sqrt(self.cfg.parking_approach_speed ** 2 + 2.0 * 1.95 * max(0.0, rem - 5.5))
                    approach_v = min(self.cfg.cruise_speed, max(self.cfg.parking_approach_speed, v_far))
                    return self.track_path_cmd(
                        obs,
                        max_speed=approach_v,
                        stop_dist=None,
                        mode="TRACK",
                        right_blinker=False,
                        use_border_repulsion=(rem > 28.0),
                        reason=f"s{self.SCENARIO_ID}_approach_fast(rem={rem:.2f}m)",
                    )
                eff_stop_dist = 0.0 if (abs(obs.ego.pitch_deg) >= 5.0 and rem <= slope_tol) else max(0.0, rem)
                return self.track_path_cmd(
                    obs,
                    max_speed=self.cfg.parking_approach_speed,
                    stop_dist=eff_stop_dist,
                    mode="STOP" if rem < 4.0 else "TRACK",
                    right_blinker=True,
                    use_border_repulsion=False,
                    reason=f"s{self.SCENARIO_ID}_approach(rem={rem:.2f}m)",
                )

        # ==================== 阶段 2：挂倒挡沿规划曲线倒进库心 ====================
        if self._phase == "REVERSE_IN":
            # L2/L3 在线后轴校准：若入库初段首次测出平台 GNSS 在车辆中心（~1.4m），立刻用真实后轴重建精准轨迹！
            if (
                not self._recalibrated_rear
                and obs.ego.rear_offset_confirmed
                and abs(obs.ego.rear_offset - self._plan.planned_rear_offset) > 0.35
            ):
                self._recalibrated_rear = True
                self._build_plan_with_offset(obs, obs.ego.rear_offset)
                # 垂直/异形车位需要向前多开 1.4m 让后轴对齐圆弧起点；平行车位直接原位继续倒车即可！
                if self.PARKING_STYLE != "parallel":
                    st_proj = project_onto_path(
                        self.path, self.s_table, self._plan.stage_center_pt[0], self._plan.stage_center_pt[1], 0, 0, len(self.path)
                    )
                    ego_proj = self.project_ego(obs)
                    if st_proj.s - ego_proj.s > 0.55:
                        self._phase = "APPROACH"
                        return self.track_path_cmd(
                            obs,
                            max_speed=1.5,
                            stop_dist=st_proj.s - ego_proj.s,
                            mode="STOP",
                            right_blinker=True,
                            reason=f"s{self.SCENARIO_ID}_realign_center_ref",
                        )

            rx, ry = self._rear_axle_xy(obs)
            r_proj = project_onto_path(self._plan.rev_path, self._rev_s, rx, ry, self._rev_hint, 6, 70)
            self._rev_hint = r_proj.idx
            tx_r, ty_r = self._plan.slot_rear_target
            goal_proj = project_onto_path(self._plan.rev_path, self._rev_s, tx_r, ty_r, 0, 0, len(self._plan.rev_path))
            rem_rev = goal_proj.s - r_proj.s
            d_center = dist(obs.ego.x, obs.ego.y, slot.x, slot.y)
            yaw_err = abs(wrap_pi(obs.ego.yaw - self._plan.park_yaw))

            slope_park = self.PARKING_STYLE == "parallel" and abs(obs.ego.pitch_deg) >= 5.0
            rem_done = 0.14 if slope_park else 0.10
            cen_done = 0.18 if slope_park else 0.14
            # 1) 垂直/异形入库半途修方向（L2/L3）：歪了 >10° 或侧偏 >0.25m 自动拉直一把
            if (
                self._plan.allow_straighten
                and self.PARKING_STYLE != "parallel"
                and self._adjust_count < self._plan.max_adjustments
                and 0.35 <= rem_rev <= 1.65
                and (yaw_err > math.radians(10.0) or abs(r_proj.lat_err) > 0.25)
            ):
                self._adjust_count += 1
                self._pullup_goal = (
                    slot.x + math.cos(self._plan.park_yaw) * 3.0,
                    slot.y + math.sin(self._plan.park_yaw) * 3.0,
                )
                self._phase = "STRAIGHTEN"
            # 2) 到达库底判定（必须同时确认车速已降至 <0.30 m/s 才允许切 HOLD，防止带余速滑过库心！）
            elif rem_rev <= rem_done or d_center <= cen_done:
                if obs.ego.speed >= 0.30:
                    return PlanCmd(
                        mode="STOP",
                        target_speed=0.0,
                        speed_ceiling=max(1.2, rev_speed + 0.5),
                        lookahead=(tx_r, ty_r),
                        lat_err=r_proj.lat_err,
                        path_yaw=r_proj.path_yaw,
                        has_rev_ref=True,
                        stop_dist=0.0,
                        gear=2,
                        hazard=True,
                        reason=f"s{self.SCENARIO_ID}_slot_brake(v={obs.ego.speed:.2f})",
                    )
                # L3 精细居中检查：平路 2.5m 窄车位须同时校验横向偏置 <=0.13m 且偏航 <=3.2° 防车角出线！
                slot_lat_err = abs(
                    -(obs.ego.x - slot.x) * math.sin(self._plan.park_yaw)
                    + (obs.ego.y - slot.y) * math.cos(self._plan.park_yaw)
                )
                need_recenter = d_center > 0.28 or (
                    not slope_park
                    and (slot_lat_err > 0.13 or yaw_err > math.radians(3.2))
                )
                if (
                    self._plan.allow_straighten
                    and need_recenter
                    and self._adjust_count < self._plan.max_adjustments
                ):
                    self._adjust_count += 1
                    if self.PARKING_STYLE == "parallel":
                        # 平行车位内微调：按车位纵轴方向往前挪正，绝不撞前车
                        self._pullup_goal = (
                            slot.x + math.cos(self._plan.park_yaw) * 0.45,
                            slot.y + math.sin(self._plan.park_yaw) * 0.45,
                        )
                        self._parallel_pulled_fwd = False
                        self._phase = "PARALLEL_ADJUST"
                    else:
                        self._pullup_goal = (
                            slot.x + math.cos(self._plan.park_yaw) * 2.8,
                            slot.y + math.sin(self._plan.park_yaw) * 2.8,
                        )
                        self._phase = "STRAIGHTEN"
                else:
                    self._phase = "HOLD"
                    self._hold_elapsed = 0.0
            else:
                if self.PARKING_STYLE != "parallel" and rem_rev <= 1.25 and yaw_err <= math.radians(10.0):
                    # 垂直/异形库内末段 1.25m 改为沿车位纵轴远瞄 3.5m 笔直退入，避免短视距 Pure Pursuit 放大横向误差拧歪车身！
                    c_p, s_p = math.cos(self._plan.park_yaw), math.sin(self._plan.park_yaw)
                    return PlanCmd(
                        mode="PARK",
                        target_speed=rev_speed,
                        speed_ceiling=max(1.3, rev_speed + 0.6),
                        lookahead=(tx_r - c_p * 3.5, ty_r - s_p * 3.5),
                        lat_err=0.0,
                        path_yaw=wrap_pi(self._plan.park_yaw + math.pi),
                        has_rev_ref=True,
                        stop_dist=max(0.0, rem_rev),
                        gear=2,
                        hazard=True,
                        reason=f"s{self.SCENARIO_ID}_reverse_straight(rem={rem_rev:.2f}m)",
                    )
                ld_rev = clamp(1.50 + 0.38 * obs.ego.speed, 1.40, 2.50)
                lx, ly, _ = point_at_arc_length(self._plan.rev_path, self._rev_s, r_proj.s + ld_rev)
                rev_cmd_v = (
                    max(rev_speed, 1.35)
                    if (len(self.topology.route_pts) >= 700 and abs(obs.ego.pitch_deg) < 5.0 and rem_rev > 2.0)
                    else rev_speed
                )
                return PlanCmd(
                    mode="PARK",
                    target_speed=rev_cmd_v,
                    speed_ceiling=max(1.4, rev_cmd_v + 0.5),
                    lookahead=(lx, ly),
                    lat_err=r_proj.lat_err,
                    path_yaw=r_proj.path_yaw,
                    has_rev_ref=True,
                    stop_dist=max(0.0, rem_rev),
                    gear=2,
                    hazard=True,
                    reason=f"s{self.SCENARIO_ID}_reverse_in(rem={rem_rev:.2f}m)",
                )

        # ==================== 阶段 3A：垂直/异形车位向前拉直一把 ====================
        if self._phase == "STRAIGHTEN":
            c, s = math.cos(self._plan.park_yaw), math.sin(self._plan.park_yaw)
            lon_from_slot = (obs.ego.x - slot.x) * c + (obs.ego.y - slot.y) * s
            d_pull = dist(obs.ego.x, obs.ego.y, self._pullup_goal[0], self._pullup_goal[1])
            yaw_err = abs(wrap_pi(obs.ego.yaw - self._plan.park_yaw))
            # 拉直完成条件：已到拉直点、或车身已基本顺直且拉出库口、或拉出距离已达上限（绝不越跑越远！）
            if d_pull <= 0.35 or lon_from_slot >= 2.85 or (yaw_err <= math.radians(3.5) and lon_from_slot >= 1.6):
                rx, ry = self._rear_axle_xy(obs)
                tx_r, ty_r = self._plan.slot_rear_target
                straight_rev = resample_polyline(
                    [(rx, ry), (tx_r, ty_r), (tx_r - c * 0.35, ty_r - s * 0.35)], step=0.20
                )
                self._plan.rev_path = straight_rev
                self._rev_s = cumulative_arc_lengths(straight_rev)
                self._rev_hint = 0
                self._phase = "REVERSE_IN"
            else:
                tx = self._pullup_goal[0] + c * 1.5
                ty = self._pullup_goal[1] + s * 1.5
                return PlanCmd(
                    mode="PARK",
                    target_speed=0.75,
                    speed_ceiling=1.4,
                    lookahead=(tx, ty),
                    path_yaw=self._plan.park_yaw,
                    stop_dist=max(0.0, 2.85 - lon_from_slot),
                    gear=1,
                    hazard=True,
                    reason=f"s{self.SCENARIO_ID}_straighten({self._adjust_count})",
                )

        # ==================== 阶段 3B：平行车位库内微调居中（含偏航/侧偏拉正，防 2.5m 窄库车角压线） ====================
        if self._phase == "PARALLEL_ADJUST":
            c, s = math.cos(self._plan.park_yaw), math.sin(self._plan.park_yaw)
            lon_err = (obs.ego.x - slot.x) * c + (obs.ego.y - slot.y) * s
            slot_lat_err = abs(-(obs.ego.x - slot.x) * s + (obs.ego.y - slot.y) * c)
            d_center = dist(obs.ego.x, obs.ego.y, slot.x, slot.y)
            yaw_err = abs(wrap_pi(obs.ego.yaw - self._plan.park_yaw))
            pose_ok = yaw_err <= math.radians(3.2) and slot_lat_err <= 0.13
            if d_center <= 0.16 and abs(lon_err) <= 0.12 and pose_ok:
                self._phase = "HOLD"
                self._hold_elapsed = 0.0
            elif not pose_ok:
                # 车身偏航 >3.2° 或横偏 >0.13m：先在安全前距内向前微挪把车头顺正进库轴，再笔直倒回库心
                front_clear = min(
                    (
                        v.forward - 0.5 * obs.ego.length - 0.5 * v.length
                        for v in obs.all_obstacles
                        if v.forward > 0.0 and abs(v.lateral) < 1.35
                    ),
                    default=5.0,
                )
                max_fwd_lon = min(0.55, lon_err + max(0.0, front_clear - 0.35))
                if not self._parallel_pulled_fwd and lon_err < max_fwd_lon - 0.06 and front_clear > 0.42:
                    tx = slot.x + c * 1.9
                    ty = slot.y + s * 1.9
                    return PlanCmd(
                        mode="PARK",
                        target_speed=0.55,
                        speed_ceiling=1.0,
                        lookahead=(tx, ty),
                        path_yaw=self._plan.park_yaw,
                        stop_dist=max(0.0, max_fwd_lon - lon_err),
                        gear=1,
                        hazard=True,
                        reason=f"s{self.SCENARIO_ID}_parallel_straighten_fwd(yaw={math.degrees(yaw_err):.1f}deg)",
                    )
                self._parallel_pulled_fwd = True
                rx, ry = self._rear_axle_xy(obs)
                tx_r, ty_r = self._plan.slot_rear_target
                self._plan.rev_path = resample_polyline(
                    [(rx, ry), (tx_r, ty_r), (tx_r - c * 0.5, ty_r - s * 0.5)], step=0.20
                )
                self._rev_s = cumulative_arc_lengths(self._plan.rev_path)
                self._rev_hint = 0
                self._phase = "REVERSE_IN"
            elif lon_err < -0.10:
                # 车停在车位中心偏后 -> 缓慢前进对准中心
                tx = slot.x + c * 2.5
                ty = slot.y + s * 2.5
                return PlanCmd(
                    mode="PARK",
                    target_speed=0.55,
                    speed_ceiling=1.0,
                    lookahead=(tx, ty),
                    path_yaw=self._plan.park_yaw,
                    stop_dist=abs(lon_err),
                    gear=1,
                    hazard=True,
                    reason=f"s{self.SCENARIO_ID}_parallel_fwd_center(err={lon_err:+.2f}m)",
                )
            else:
                # 车停在车位中心偏前 -> 缓慢笔直倒回中心
                rx, ry = self._rear_axle_xy(obs)
                tx_r, ty_r = self._plan.slot_rear_target
                self._plan.rev_path = resample_polyline(
                    [(rx, ry), (tx_r, ty_r), (tx_r - c * 0.3, ty_r - s * 0.3)], step=0.20
                )
                self._rev_s = cumulative_arc_lengths(self._plan.rev_path)
                self._rev_hint = 0
                self._phase = "REVERSE_IN"

        # ==================== 阶段 4：库心停稳保持满 5 秒（挂 P 挡 + 满刹双保险） ====================
        if obs.ego.speed < 0.12:
            self._hold_elapsed += obs.dt
        return PlanCmd(
            mode="HOLD",
            target_speed=0.0,
            speed_ceiling=0.5,
            lookahead=(obs.ego.x, obs.ego.y),
            direct_steer=0.0,
            stop_dist=0.0,
            gear=3 if self._hold_elapsed >= 0.4 else 2,
            hazard=True,
            reason=f"s{self.SCENARIO_ID}_parked_hold({self._hold_elapsed:.1f}s)",
        )
