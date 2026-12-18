"""2.2(三) 移动障碍物违停检测专用控制器：顺流三次贝塞尔安全内枢环 + 双段贝塞尔花瓣内侧补拍 + 四维 OBB 主动闪避。"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

from vla_scenarios.config import VLAConfig
from vla_scenarios.core.bezier_motion import (
    Point2D,
    plan_cubic_bezier_static_bypass,
    prepend_cubic_bezier_leadin,
    smooth_polyline_cubic_bezier,
)
from vla_scenarios.core.camera_proj import CameraCalibration
from vla_scenarios.core.control_bridge import (
    FrameObservation,
    PlanCmd,
    StaticBox2D,
    VLAControlBridge,
    cumulative_arc_lengths,
    dist,
    resample_polyline,
    wrap_pi,
)
from vla_scenarios.core.ocr_engine import OfflineOCREngine
from vla_scenarios.core.vision_det import YOLOv8ONNXDetector
from vla_scenarios.core.world_tracker import predict_dynamic_npc_risk
from vla_scenarios.tasks.task_illegal_parking import TaskIllegalParking

from .bezier_planner_s3 import (
    build_flow_aligned_bezier_sanctuary_ring,
    extract_all_moving_threats,
    pick_safe_sanctuary_axes,
    plan_4d_bezier_moving_evasion,
    plan_bezier_petal_excursion,
    scurve_slew_speed,
)
from .config_s3 import Stage3BezierParams
from .teb_guard_s3 import TebGuardMixin


class Task22Stage3Bezier(TebGuardMixin, TaskIllegalParking):
    """专用于 2.2(三) 动态移动 NPC 违停场景的三次贝塞尔避障与花瓣巡检状态机。"""

    TASK_NAME = "2.2_stage3_bezier_dynamic"

    def __init__(
        self,
        bridge: VLAControlBridge,
        ocr: OfflineOCREngine,
        detector: YOLOv8ONNXDetector,
        cfg: VLAConfig,
        params: Stage3BezierParams | None = None,
    ) -> None:
        super().__init__(bridge, ocr, detector, cfg)
        self.tracker.fast_live_ocr = True
        self._orig_submit_merged_recog = getattr(self._recog_worker, "submit_merged_recog", None)
        if callable(self._orig_submit_merged_recog):
            orig_submit = self._orig_submit_merged_recog
            self._recog_worker.submit_merged_recog = (  # type: ignore[method-assign]
                lambda pkg, max_ocr=3, max_vlm=2: orig_submit(pkg, max_ocr=max_ocr, max_vlm=max_vlm)
            )
        self.s3 = params or Stage3BezierParams()
        self._flow_sense: int = -1  # 默认顺时针 CW（与 MetaCar 2.2(三) 双环 NPC 同向顺流）
        self._flow_locked: bool = False
        self._sanctuary_path: list[Point2D] = []
        self._sanctuary_s: list[float] = []
        self._sanctuary_hint: int = 0
        self._petal_path: list[Point2D] = []
        self._petal_s: list[float] = []
        self._petal_hint: int = 0
        self._petal_rejoin_idx: int = 0
        self._petal_active: bool = False
        self._petal_elapsed_s: float = 0.0
        self._hub_cruise_s: float = 0.0
        self._sector_stall_s: float = 0.0
        self._extra_recon_count: int = 0
        self._gear_settle_s: float = 0.0
        self._prev_cmd_gear: int = 1
        self._slew_v_ref: float = 0.0
        self._evade_return_state: str = "PATROL_SWEEP"
        self._approach_replan_cnt: int = 0

    def close(self) -> None:
        orig_submit = getattr(self, "_orig_submit_merged_recog", None)
        rw = getattr(self, "_recog_worker", None)
        if orig_submit is not None and rw is not None:
            rw.submit_merged_recog = orig_submit  # type: ignore[method-assign]
        self._orig_submit_merged_recog = None
        super().close()

    def _build_stage3_bezier_approach(self, ego_x: float, ego_y: float, reg: StaticBox2D) -> bool:
        """生成经三次贝塞尔大圆角平滑的零 NPC 风险外侧接近路径，终点朝向顺时针 CW 切入角（严禁越出北墙 y=52.5！）。"""
        c, s = math.cos(reg.yaw_rad), math.sin(reg.yaw_rad)
        c_i, s_i = math.cos(-reg.yaw_rad), math.sin(-reg.yaw_rad)
        hl, hw = 0.5 * reg.length, 0.5 * reg.width

        def _to_w(lx: float, ly: float) -> Point2D:
            return (reg.x + lx * c - ly * s, reg.y + lx * s + ly * c)

        def _to_l(wx: float, wy: float) -> Point2D:
            dx, dy = wx - reg.x, wy - reg.y
            return (dx * c_i - dy * s_i, dx * s_i + dy * c_i)

        wps: list[Point2D] = [(ego_x, ego_y)]
        normal_regs = [r for r in self.bridge.regions if r.kind == "NORMAL_PARKING"]
        cur_pt = (ego_x, ego_y)
        if normal_regs:
            nr = normal_regs[0]
            cn, sn = math.cos(nr.yaw_rad), math.sin(nr.yaw_rad)
            h_long = 0.5 * max(nr.length, nr.width)
            h_short = 0.5 * min(nr.length, nr.width)
            dx_r, dy_r = reg.x - nr.x, reg.y - nr.y
            reg_ny = -dx_r * sn + dy_r * cn
            safe_ny = -(h_short + 3.6) if reg_ny >= 0.0 else +(h_short + 3.6)

            def _nw(lx: float, ly: float) -> Point2D:
                return (nr.x + lx * cn - ly * sn, nr.y + lx * sn + ly * cn)

            p_a = _nw(-h_long - 2.8, safe_ny)
            p_b = _nw(+h_long + 4.4, safe_ny)
            if dist(ego_x, ego_y, p_a[0], p_a[1]) <= dist(ego_x, ego_y, p_b[0], p_b[1]):
                wps.extend([p_a, p_b])
            else:
                wps.extend([p_b, p_a])
            cur_pt = wps[-1]

        cur_lx, cur_ly = _to_l(cur_pt[0], cur_pt[1])
        hl_s, hw_s = pick_safe_sanctuary_axes(
            reg, self.traffic_map, self._snap_static_obs, default_ratio=self.s3.s22_sanctuary_ratio
        )
        # 零碰撞广角外坪顺流切入：沿东/西外坪 hl+7.4m（x=53.6m <=54.5m，彻底避开 x=47.8m 外圈 NPC）
        # 顺流平顺切入待机点 (49.5, 22.9)，~46s 零险情入环，省出 30s 给内枢与四象限花瓣补拍
        sgn_x = -1.0 if cur_lx < -4.0 else 1.0
        apron_lx = sgn_x * (hl + 7.4)
        stage_lx = sgn_x * (hl + 3.3)
        stage_ly = -3.2 if cur_ly <= 0.0 else +3.2
        w_turn1 = _to_w(apron_lx, max(-hw - 4.0, min(hw - 4.0, cur_ly + 6.5)))
        w_turn2 = _to_w(apron_lx, stage_ly - 4.2 if cur_ly <= 0.0 else stage_ly + 4.2)
        w_out = _to_w(sgn_x * (hl + 6.8), stage_ly)
        w_stage = _to_w(stage_lx, stage_ly)
        w_cross = _to_w(sgn_x * (hl - 1.5), stage_ly * 0.7)
        wps.extend([w_turn1, w_turn2, w_out, w_stage])
        self._entry_path = resample_polyline(smooth_polyline_cubic_bezier(wps, max_cut_m=4.2), step=0.6)
        self._entry_s = cumulative_arc_lengths(self._entry_path)
        self._entry_hint = 0
        self._entry_stage_pt = w_stage
        self._entry_cross_pt = w_cross
        self._entry_inward_yaw = math.atan2(w_cross[1] - w_stage[1], w_cross[0] - w_stage[0])
        self._entry_hold_s = 0.0
        self._entry_wait_s = 0.0
        self._ring_hlhw = (hl_s, hw_s)
        self._using_safe_inner_ring = True
        print(
            f"[2.2-S3 BEZIER-INIT] 移动障碍物专用模式：三次贝塞尔接近线={self._entry_s[-1]:.1f}m "
            f"待机点=({w_stage[0]:.1f},{w_stage[1]:.1f}) 顺流内枢=±({hl_s:.1f},{hw_s:.1f})m",
            flush=True,
        )
        return True

    def _rebuild_cw_sanctuary_ring(self, obs: FrameObservation, *, extra_laps: float = 1.15) -> None:
        reg = self._primary_restricted
        if reg is None:
            return
        sense = self.traffic_map.estimate_npc_flow_sense(reg)
        if sense != 0:
            self._flow_sense = sense
            self._flow_locked = True
        now_t = float(getattr(obs, "used_time", 0.0) or 0.0)
        jam_boxes = [
            StaticBox2D(f"jam_{idx}", f"jam_{idx}", "VIS_CAR", jx, jy, 0.0, 0.0, 2.8, 2.8)
            for idx, (jx, jy, exp) in enumerate(getattr(self, "_petal_jam_zones", []))
            if exp > now_t
        ]
        ring_obs = [*self._snap_static_obs, *self._active_mem_obs(obs), *jam_boxes]
        hl_s, hw_s = pick_safe_sanctuary_axes(
            reg, self.traffic_map, ring_obs, default_ratio=self.s3.s22_sanctuary_ratio
        )
        self._ring_hlhw = (hl_s, hw_s)
        path, s_arr = build_flow_aligned_bezier_sanctuary_ring(
            obs.ego.x,
            obs.ego.y,
            obs.ego.yaw,
            reg,
            hl_ring=hl_s,
            hw_ring=hw_s,
            flow_sense=self._flow_sense,
            corner_cut_m=self.s3.ring_corner_cut_m,
            extra_laps=extra_laps,
            avoid_obs=ring_obs,
        )
        self._patrol_path = path
        self._patrol_s = s_arr
        self._patrol_hint = 0
        self._sanctuary_path = list(path)
        self._sanctuary_s = list(s_arr)
        self._sanctuary_hint = 0

    def _is_target_covered(self, tid: int | None) -> bool:
        if tid is None:
            return True
        if tid in getattr(self, "_snap_done_ids", ()):
            return True
        xy = getattr(self, "_snap_track_xy", {}).get(tid)
        if xy is None:
            return False
        plq_n = getattr(self, "_snap_track_plaque", {}).get(tid, 0)
        sf_n = getattr(self, "_snap_track_sf", {}).get(tid, 0)
        cov_r = 2.15 if (plq_n >= 3 and sf_n >= 22) else 3.10
        return any(dist(xy[0], xy[1], cx, cy) <= cov_r for cx, cy in getattr(self, "_snap_confirmed_xys", ()))

    def _enqueue_flow_sorted_petals(self, obs: FrameObservation) -> bool:
        """按与 NPC 同向（CW）的环向角排序全部未确权疑似违停车，供枢纽-花瓣贝塞尔内侧切向补拍使用。"""
        reg = self._primary_restricted
        if reg is None:
            return False
        raw_cands = [
            tid
            for tid in self._snap_pending_ids
            if tid not in self._closeup_visited
            and not self._is_target_covered(tid)
            and (self._snap_track_plaque.get(tid, 0) >= 1 or self._snap_track_sf.get(tid, 0) >= 5)
            and tid in self._snap_track_xy
        ]
        if not raw_cands:
            return False

        # 2.45m 空间去重（保留并排双违停车，带黄牌高帧数优先）
        raw_cands.sort(
            key=lambda tid: (1 if self._snap_track_plaque.get(tid, 0) >= 1 else 0, self._snap_track_sf.get(tid, 0)),
            reverse=True,
        )
        dedup: list[int] = []
        pts_seen: list[Point2D] = []
        for tid in raw_cands:
            xy = self._snap_track_xy[tid]
            if all(dist(xy[0], xy[1], px, py) > 2.45 for px, py in pts_seen):
                dedup.append(tid)
                pts_seen.append(xy)

        ego_ang = math.atan2(obs.ego.y - reg.y, obs.ego.x - reg.x)

        def _flow_angle_delta(tid: int) -> tuple[int, float]:
            xy = self._snap_track_xy[tid]
            t_ang = math.atan2(xy[1] - reg.y, xy[0] - reg.x)
            da = ((ego_ang - t_ang) if self._flow_sense <= 0 else (t_ang - ego_ang)) % (2.0 * math.pi)
            has_plq = 0 if self._snap_track_plaque.get(tid, 0) >= 1 else 1
            return (has_plq, da)

        dedup.sort(key=_flow_angle_delta)
        self._closeup_queue = dedup[:10]
        self._active_closeup_id = None
        self._petal_active = False
        if len(self._sanctuary_path) < 8:
            self._rebuild_cw_sanctuary_ring(obs, extra_laps=1.35)
        print(
            f"[2.2-S3 PETAL-QUEUE] 顺流({ 'CW' if self._flow_sense <= 0 else 'CCW' })贝塞尔花瓣补拍序列={self._closeup_queue}",
            flush=True,
        )
        return bool(self._closeup_queue)

    def _try_bezier_static_bypass(self, obs: FrameObservation) -> bool:
        """优先使用双段 `G¹` 三次贝塞尔曲线向内侧安全区平滑绕过静态障碍车/锥桶，失败时回退 4 参数正弦局部避让。"""
        if len(self._patrol_path) < 8:
            return False
        static_all = [*self._snap_static_obs, *self._active_mem_obs(obs), *self.bridge.buildings]
        is_haz = any(k in (self._front_clr_tag or "").lower() for k in ("cone", "barrier", "hazard"))
        for step_span in (18, 26, 34):
            rejoin_idx = min(len(self._patrol_path) - 1, self._patrol_hint + step_span)
            bez_pts = plan_cubic_bezier_static_bypass(
                (obs.ego.x, obs.ego.y),
                obs.ego.yaw,
                self._patrol_path,
                self._patrol_hint,
                rejoin_idx,
                static_all,
                self._front_blocker_xy,
                prefer_inward_zone=self._primary_restricted,
                traffic_risk_fn=self._traffic_risk,
                is_hazard=is_haz,
                max_kappa=0.34,
            )
            if bez_pts is not None and len(bez_pts) >= 4:
                self._detour_path = bez_pts
                self._detour_s = cumulative_arc_lengths(bez_pts)
                self._detour_hint = 0
                self._detour_rejoin_idx = rejoin_idx
                self._detour_elapsed_s = 0.0
                self.state = "DETOUR"
                print(f"[2.2-S3 BEZIER-BYPASS] 双段三次贝塞尔静态绕障 -> 汇入点#{rejoin_idx} 长={self._detour_s[-1]:.1f}m", flush=True)
                return True
        rejoin_fb = min(len(self._patrol_path) - 1, self._patrol_hint + 22)
        if self._try_local_lateral_detour(obs, rejoin_fb, static_all, self._front_blocker_xy):
            self.state = "DETOUR"
            return True
        return False

    def _try_start_extra_recon_22(self, obs: FrameObservation, t_lim: float) -> bool:
        """若 2.2(三) 已确权车辆过少且余时充足，追加一轮顺流内枢环补扫而不提前停报。"""
        if getattr(self, "_extra_recon_count", 0) >= 1 or self._primary_restricted is None:
            return False
        if obs.used_time >= t_lim - 54.0:
            return False
        done_ids = getattr(self, "_snap_done_ids", set())
        if len(done_ids) >= 3:
            return False
        self._extra_recon_count = int(getattr(self, "_extra_recon_count", 0)) + 1
        self._closeup_visited.clear()
        self._closeup_queue = []
        self._closeup_pass_count = 0
        self._active_closeup_id = None
        self._petal_active = False
        self._sector_stall_s = 0.0
        self._rebuild_cw_sanctuary_ring(obs, extra_laps=1.02)
        self._ring_patrol_elapsed_s = 20.0
        self.state = "PATROL_SWEEP"
        print(
            f"[2.2-S3 EXTRA-RECON] t={obs.used_time:.1f}s 已确权车不足 ({len(done_ids)}辆) -> 追加一轮顺流补扫",
            flush=True,
        )
        return True

    # ------------------------------------------------------------------ TEB 守护钩子
    _TEB_TAG = "22s3"
    _TEB_FENCED = False

    def _teb_zone(self) -> StaticBox2D | None:
        return self._primary_restricted

    def _teb_inside_fn(self, obs: FrameObservation) -> Callable[[float, float], float] | None:
        reg = self._teb_zone()
        if reg is None:
            return None

        rp_c = math.cos(-reg.yaw_rad)
        rp_s = math.sin(-reg.yaw_rad)
        rp_hx = 0.5 * reg.length
        rp_hy = 0.5 * reg.width
        pad_pos_x = 5.8
        pad_neg_x = 5.8
        pad_pos_y = 5.8
        pad_neg_y = 5.8

        stage_pt = getattr(self, "_entry_stage_pt", None)
        if getattr(self, "state", "") == "SAFE_APPROACH" and stage_pt is not None:
            sdx = float(stage_pt[0]) - reg.x
            sdy = float(stage_pt[1]) - reg.y
            st_lx = sdx * rp_c - sdy * rp_s
            st_ly = sdx * rp_s + sdy * rp_c
            if abs(st_lx) > rp_hx:
                if st_lx > 0.0:
                    pad_pos_x = 8.6
                else:
                    pad_neg_x = 8.6
            if abs(st_ly) > rp_hy:
                if st_ly > 0.0:
                    pad_pos_y = 8.6
                else:
                    pad_neg_y = 8.6

        normal_boxes = [
            (
                nr.x,
                nr.y,
                math.cos(-nr.yaw_rad),
                math.sin(-nr.yaw_rad),
                0.5 * nr.length + 8.5,
                0.5 * nr.width + 8.5,
            )
            for nr in self.bridge.regions
            if nr.kind == "NORMAL_PARKING"
        ]
        entry_path = getattr(self, "_entry_path", None)
        p0 = (float(entry_path[0][0]), float(entry_path[0][1])) if entry_path else None

        def _excess(x: float, y: float) -> float:
            dx = x - reg.x
            dy = y - reg.y
            lx = dx * rp_c - dy * rp_s
            ly = dx * rp_s + dy * rp_c
            ex_x = (lx - (rp_hx + pad_pos_x)) if lx >= 0.0 else (-lx - (rp_hx + pad_neg_x))
            ex_y = (ly - (rp_hy + pad_pos_y)) if ly >= 0.0 else (-ly - (rp_hy + pad_neg_y))
            best = max(ex_x, ex_y)
            for nx, ny, nc, ns, nhx, nhy in normal_boxes:
                ndx = x - nx
                ndy = y - ny
                nlx = ndx * nc - ndy * ns
                nly = ndx * ns + ndy * nc
                ex_nr = max(abs(nlx) - nhx, abs(nly) - nhy)
                if ex_nr < best:
                    best = ex_nr
            if p0 is not None:
                ex_start = dist(x, y, p0[0], p0[1]) - 10.5
                if ex_start < best:
                    best = ex_start
            return best

        return _excess

    def _teb_static_base(self) -> list[StaticBox2D]:
        normal_boxes = [
            StaticBox2D(
                r.id,
                r.name,
                r.kind,
                r.x,
                r.y,
                r.z,
                r.yaw_rad,
                max(1.0, r.length - 0.3),
                max(1.0, r.width - 0.3),
            )
            for r in self.bridge.regions
            if r.kind == "NORMAL_PARKING"
        ]
        return [*self._snap_static_obs, *self.bridge.buildings, *normal_boxes]

    def _teb_on_repeated_block(self, obs: FrameObservation, repeat_count: int) -> None:
        if repeat_count < 2:
            return
        if self.state == "SAFE_APPROACH" and len(self._entry_path) > 4:
            self._entry_hint = min(len(self._entry_path) - 2, self._entry_hint + 12)
        elif self.state == "PATROL_SWEEP" and len(self._patrol_path) > 4:
            self._patrol_hint = min(len(self._patrol_path) - 2, self._patrol_hint + 14)
        elif self.state == "PETAL_CLOSEUP":
            if self._is_near_active_petal_target(obs) or repeat_count >= 3:
                tid = getattr(self, "_active_closeup_id", None)
                if tid is not None:
                    self._closeup_visited.add(tid)
                    print(
                        f"[2.2-S3 PETAL-SKIP] track#{tid} 连续 {repeat_count} 次触发倒车 -> 立即跳至下一花瓣目标",
                        flush=True,
                    )
                self._active_closeup_id = None
                self._petal_active = False
            if getattr(self, "_sanctuary_path", None) and len(self._sanctuary_path) > 4:
                self._sanctuary_hint = (int(getattr(self, "_sanctuary_hint", 0) or 0) + 16) % len(self._sanctuary_path)

    def _apply_stage3_avoidance(self, obs: FrameObservation, cmd: PlanCmd, dt: float, frame_id: int) -> PlanCmd:
        """滚动时域 TEB：每帧基于最新 NPC 时空预测重新求解（让行/横向绕行/紧急倒车/卡滞脱困统一处理）。"""
        return self._teb_guarded_cmd(obs, cmd, dt, frame_id)

    def step(
        self,
        obs: FrameObservation,
        msg: Any,
        frames: Sequence[Any],
        cams: dict[str, CameraCalibration],
        dt: float,
        frame_id: int,
        metacar_mod: Any,
    ) -> tuple[PlanCmd, Any | None]:
        cmd, out = self._step_core(obs, msg, frames, cams, dt, frame_id, metacar_mod)
        return self._gear_interlock(obs, cmd, dt), out

    def _step_core(
        self,
        obs: FrameObservation,
        msg: Any,
        frames: Sequence[Any],
        cams: dict[str, CameraCalibration],
        dt: float,
        frame_id: int,
        metacar_mod: Any,
    ) -> tuple[PlanCmd, Any | None]:
        # 阶段 0：贴图预热后直接进入三次贝塞尔外围安全接近线
        if self.state == "WARMUP":
            if obs.used_time >= 1.3:
                reg = self._primary_restricted
                if reg is not None and self._build_stage3_bezier_approach(obs.ego.x, obs.ego.y, reg):
                    self.state = "SAFE_APPROACH"
                else:
                    return super().step(obs, msg, frames, cams, dt, frame_id, metacar_mod)
            return self._hold(obs, 1, "22s3_warmup"), None

        # 后台 15Hz GPU 四路视觉追踪投递
        if (
            self.state
            in (
                "SAFE_APPROACH",
                "OBSERVE_ENTRY",
                "PATROL_SWEEP",
                "DETOUR",
                "BEZIER_EVADE",
                "PETAL_CLOSEUP",
                "RECOVER_BACK",
                "EXIT_TO_SAFE_STOP",
            )
            and hasattr(self._vision_worker, "submit")
        ):
            frames_ref = [
                type("_CF", (), {"id": str(getattr(cf, "id", "")), "frame": getattr(cf, "frame")})()
                for cf in frames
                if getattr(cf, "frame", None) is not None
            ]
            if frames_ref:
                steer_signed = self.bridge._last_cmd_steer * self.cfg.steer_sign
                turn_side = "left" if steer_signed > 0.25 else ("right" if steer_signed < -0.25 else None)
                self._vision_worker.submit(
                    {
                        "ego_x": obs.ego.x,
                        "ego_y": obs.ego.y,
                        "ego_yaw": obs.ego.yaw,
                        "ego_speed": obs.ego.speed,
                        "steer_signed": steer_signed,
                        "frames": frames_ref,
                        "cams": dict(cams),
                        "frame_id": frame_id,
                        "run_ocr": True,
                        "used_time": obs.used_time,
                        "wide_turn": (self.state in ("PETAL_CLOSEUP", "BEZIER_EVADE")) or (abs(self.bridge._last_cmd_steer) >= 0.32),
                        "turn_side": turn_side,
                    },
                    replace_pending=True,
                )
        self._update_quadrant_coverage(obs.ego.x, obs.ego.y)

        t_lim = max(200.0, float(getattr(obs, "time_limit", 200.0) or 200.0))
        t_hard_submit = max(45.0, t_lim - 10.5)
        t_force_stop = max(35.0, t_lim - 17.5)
        t_petal_cutoff = max(30.0, t_lim - 23.0)
        if obs.used_time >= t_hard_submit and self.state not in ("PRE_REPORT_STOP", "HOLD_REPORT"):
            self.state = "PRE_REPORT_STOP"
        elif obs.used_time >= t_force_stop and self.state not in ("EXIT_TO_SAFE_STOP", "PRE_REPORT_STOP", "HOLD_REPORT", "RECOVER_BACK"):
            self._enter_safe_exit_or_stop(obs)

        unread_near = any(dist(obs.ego.x, obs.ego.y, ux, uy) <= 9.8 for ux, uy in self._snap_unread_centers)

        # 阶段 1A：沿正常车位南侧与无 NPC 三侧外坪走廊贝塞尔接近待机点（0 碰撞读取压线/外围违规车）
        if self.state == "SAFE_APPROACH":
            passing_normal = 9.0 <= obs.ego.x <= 44.0 and abs(obs.ego.y) <= 8.2
            app_v = 2.20 if (unread_near or passing_normal) else min(2.55, self.cfg.patrol_speed_mps)
            cmd, self._entry_hint, rem = self.bridge.track_polyline_cmd(
                obs, self._entry_path, self._entry_s, self._entry_hint, target_speed=app_v, loop=False, stop_at_end=True, reason="22s3_safe_approach"
            )
            at_stage = (rem <= 1.45) or (
                self._entry_stage_pt is not None and dist(obs.ego.x, obs.ego.y, self._entry_stage_pt[0], self._entry_stage_pt[1]) <= 3.5
            )
            if at_stage or (obs.used_time >= 72.0 and rem <= 12.0):
                self.state = "OBSERVE_ENTRY"
                self._entry_hold_s = 0.0
                self._entry_wait_s = 0.0
                print(f"[2.2-S3 OBSERVE] 抵达外侧待机点 ({obs.ego.x:.1f},{obs.ego.y:.1f})，锁定 NPC 环流方向与安全切入窗口...", flush=True)
                return self._hold(obs, 1, "22s3_observe_hold"), None
            if (
                obs.used_time >= 28.0
                and rem > 20.0
                and self._approach_replan_cnt < 2
                and obs.ego.speed < 0.2
                and self._entry_stage_pt is not None
            ):
                self._approach_replan_cnt += 1
                res_ap = self.planner.plan(
                    (obs.ego.x, obs.ego.y),
                    self._entry_stage_pt,
                    extra_obstacles=self._snap_static_obs,
                    resample_step=0.6,
                )
                if res_ap.ok and len(res_ap.points) >= 4:
                    sm_pts = resample_polyline(smooth_polyline_cubic_bezier(res_ap.points, max_cut_m=3.6), step=0.6)
                    self._entry_path = sm_pts
                    self._entry_s = cumulative_arc_lengths(sm_pts)
                    self._entry_hint = 0
                    self._teb_ensure()
                    self.teb.reset()
                    print(
                        f"[2.2-S3 APPROACH-REPLAN] 接近线第{self._approach_replan_cnt}次动态绕障重规划 长={self._entry_s[-1]:.1f}m",
                        flush=True,
                    )
            return self._apply_stage3_avoidance(obs, cmd, dt, frame_id), None

        # 阶段 1B：锁定顺流方向 + 间隙穿越直接汇入顺时针无 NPC 安全内枢环（绝不逆行进入 ±10m 内圈 NPC 轨道！）
        if self.state == "OBSERVE_ENTRY":
            self._entry_hold_s += dt
            self._entry_wait_s += dt
            live_threats = extract_all_moving_threats(
                self.tracker, self._snap_moving_npcs, frame_id, obs.used_time, lock=self._tracker_lock
            )
            cross_pt = self._entry_cross_pt or (obs.ego.x - 4.5, obs.ego.y)
            safe_gap, ttc_g = self.traffic_map.evaluate_crossing_gap(
                cross_pt, live_threats, obs.used_time, current_frame=frame_id, lookahead_s=4.0, safe_radius_m=6.0
            )
            ready = (self._entry_hold_s >= 1.2) and safe_gap and (self._front_clr_m > 6.5)
            if ready or self._entry_wait_s >= 6.0:
                self._rebuild_cw_sanctuary_ring(obs, extra_laps=1.15)
                self._ring_patrol_elapsed_s = 0.0
                self.state = "PATROL_SWEEP"
                print(
                    f"[2.2-S3 ENTER-SANCTUARY] 间隙安全(ttc={ttc_g:.1f}s) -> 顺流({'CW' if self._flow_sense <= 0 else 'CCW'})切入三次贝塞尔安全内枢环 "
                    f"±({self._ring_hlhw[0]:.1f},{self._ring_hlhw[1]:.1f})m 总长={self._patrol_s[-1]:.1f}m",
                    flush=True,
                )
            return self._hold(obs, 1, f"22s3_observe_wait({self._entry_hold_s:.1f}s)"), None

        # 阶段 2：顺流安全内枢环全向建图与近中景识读
        if self.state == "PATROL_SWEEP":
            self._ring_patrol_elapsed_s += dt
            if (not self._flow_locked) and self._primary_restricted is not None:
                s_est = self.traffic_map.estimate_npc_flow_sense(self._primary_restricted)
                if s_est != 0 and s_est != self._flow_sense:
                    self._flow_sense = s_est
                    self._flow_locked = True
                    self._rebuild_cw_sanctuary_ring(obs, extra_laps=1.12)
                    print(f"[2.2-S3 FLOW-ALIGN] 在线对齐 NPC 环流={'CW' if s_est < 0 else 'CCW'}", flush=True)

            sw_v = 1.95 if unread_near else min(2.45, self.cfg.patrol_speed_mps)
            cmd, self._patrol_hint, rem = self.bridge.track_polyline_cmd(
                obs, self._patrol_path, self._patrol_s, self._patrol_hint, target_speed=sw_v, loop=False, stop_at_end=False, reason="22s3_sanctuary_sweep"
            )
            ring_t_cap = 38.0 if (self._primary_restricted is None or max(self._primary_restricted.length, self._primary_restricted.width) <= 52.0) else 56.0
            if rem <= 1.8 or self._ring_patrol_elapsed_s >= ring_t_cap:
                if obs.used_time < t_petal_cutoff and self._enqueue_flow_sorted_petals(obs):
                    self.state = "PETAL_CLOSEUP"
                elif not self._try_start_extra_recon_22(obs, t_lim):
                    self._enter_safe_exit_or_stop(obs)
                return self._apply_stage3_avoidance(obs, cmd, dt, frame_id), None
            return self._apply_stage3_avoidance(obs, cmd, dt, frame_id), None

        # 阶段 2.3：四维贝塞尔主动闪避轨迹承诺执行段
        if self.state == "BEZIER_EVADE":
            self._detour_elapsed_s += dt
            cmd, self._detour_hint, rem = self.bridge.track_polyline_cmd(
                obs, self._detour_path, self._detour_s, self._detour_hint, target_speed=2.30, loop=False, stop_at_end=False, reason="22s3_bezier_evade"
            )
            if rem <= 1.5 or self._detour_elapsed_s >= 5.2 or self._evade_active_s <= 0.0:
                self._evade_active_s = 0.0
                if self._evade_return_state == "PETAL_CLOSEUP":
                    self._rebuild_cw_sanctuary_ring(obs, extra_laps=1.25)
                    self.state = "PETAL_CLOSEUP"
                else:
                    self._rebuild_cw_sanctuary_ring(obs, extra_laps=0.95)
                    self.state = "PATROL_SWEEP"
            return self._apply_stage3_avoidance(obs, cmd, dt, frame_id), None

        # 阶段 2.5：双段贝塞尔静态绕障段
        if self.state == "DETOUR":
            self._detour_elapsed_s += dt
            cmd, self._detour_hint, rem = self.bridge.track_polyline_cmd(
                obs, self._detour_path, self._detour_s, self._detour_hint, target_speed=1.90, loop=False, stop_at_end=False, reason="22s3_bezier_detour"
            )
            if rem <= 1.6 or self._detour_elapsed_s >= 10.0:
                if self._patrol_path:
                    s0 = min(self._patrol_hint, len(self._patrol_path) - 1)
                    s1 = min(len(self._patrol_path), max(s0 + 26, self._detour_rejoin_idx + 22))
                    self._patrol_hint = min(
                        range(s0, s1), key=lambda i: dist(obs.ego.x, obs.ego.y, self._patrol_path[i][0], self._patrol_path[i][1])
                    )
                self.state = "PATROL_SWEEP"
            return self._apply_stage3_avoidance(obs, cmd, dt, frame_id), None

        # 阶段 2.8：短距安全倒车脱困（带零速稳停切挡互锁 + 实时后方动态 NPC 安全中断）
        if self.state == "RECOVER_BACK":
            if getattr(self, "_active_gear", 1) != 2:
                # 尚未真正挂入 R（互锁制动/稳停中）：倒车计程与计时从真正开始倒车时起算
                self._recover_start_xy = (obs.ego.x, obs.ego.y)
                self._recover_s = 0.0
            self._recover_s += dt
            backed = dist(obs.ego.x, obs.ego.y, self._recover_start_xy[0], self._recover_start_xy[1]) if self._recover_start_xy else 0.0
            live_rev_npc = False
            if self._recover_s >= 0.25 and hasattr(self, "tracker"):
                rev_threats = extract_all_moving_threats(
                    self.tracker,
                    getattr(self, "_snap_moving_npcs", []),
                    frame_id,
                    obs.used_time,
                    lock=getattr(self, "_tracker_lock", None),
                )
                if self._has_rear_sector_npc_threat(obs, rev_threats) and any(
                    dist(obs.ego.x, obs.ego.y, float(it[0]), float(it[1])) <= 4.6 for it in rev_threats
                ):
                    live_rev_npc = True
            if (
                backed >= self._recover_target_back_m
                or self._recover_s >= 5.8
                or (self._recover_s >= 0.3 and (self._rear_clr_m < 1.45 or live_rev_npc))
            ):
                if obs.ego.speed > 0.08 and self._recover_s < 6.8:
                    return self._hold(obs, 2, "22s3_rev_settle"), None
                self._post_recover_grace_s = 1.8
                ret = self._recover_return_state
                if ret in ("SAFE_APPROACH", "EXIT_TO_SAFE_STOP"):
                    self.state = ret
                elif (
                    ret == "PATROL_SWEEP"
                    and getattr(self, "_same_spot_rev_cnt", 0) >= 2
                    and getattr(self, "_ring_patrol_elapsed_s", 0.0) >= 36.0
                    and obs.used_time < t_petal_cutoff
                    and self._enqueue_flow_sorted_petals(obs)
                ):
                    self._petal_active = False
                    self.state = "PETAL_CLOSEUP"
                else:
                    self._rebuild_cw_sanctuary_ring(obs, extra_laps=1.10)
                    if getattr(self, "_same_spot_rev_cnt", 0) >= 2:
                        if ret == "PATROL_SWEEP" and len(self._patrol_path) > 4:
                            self._patrol_hint = min(max(0, len(self._patrol_path) - 2), 14)
                        elif ret == "PETAL_CLOSEUP" and len(self._sanctuary_path) > 4:
                            self._sanctuary_hint = min(max(0, len(self._sanctuary_path) - 2), 10)
                    self._petal_active = False  # 保留当前补拍目标，重新规划花瓣
                    self.state = "PETAL_CLOSEUP" if ret == "PETAL_CLOSEUP" else "PATROL_SWEEP"
                self._teb_ensure()
                self.teb.reset()
                return self._hold(obs, 1, "22s3_recover_done"), None
            c_y, s_y = math.cos(obs.ego.yaw), math.sin(obs.ego.yaw)
            steer_s = float(getattr(self, "_recover_steer_side", 0.0) or 0.0)
            lat_off = 2.2 * steer_s
            bx = obs.ego.x - c_y * 5.0 - s_y * lat_off
            by = obs.ego.y - s_y * 5.0 + c_y * lat_off
            return (
                PlanCmd(
                    mode="PARK",
                    target_speed=1.05,
                    speed_ceiling=self.cfg.hard_speed_ceiling_mps,
                    lookahead=(bx, by),
                    path_yaw=math.atan2(by - obs.ego.y, bx - obs.ego.x),
                    has_rev_ref=(abs(steer_s) < 1e-3),
                    gear=2,
                    reason=f"22s3_recover_rev({backed:.1f}m)",
                ),
                None,
            )

        # 阶段 3：枢纽-花瓣（Hub-and-Petal）双段三次贝塞尔内侧切向补拍（绝不沿外圈 NPC 走廊跨场行驶！）
        if self.state == "PETAL_CLOSEUP":
            reg = self._primary_restricted
            if reg is None or obs.used_time >= t_petal_cutoff:
                self._enter_safe_exit_or_stop(obs)
            else:
                if self._active_closeup_id is not None and self._is_target_covered(self._active_closeup_id):
                    self._active_closeup_id = None
                    self._petal_active = False

                if self._active_closeup_id is None:
                    pick_tid = self._select_next_petal_target(obs, reg)
                    if pick_tid is None and self._closeup_pass_count < 1 and obs.used_time < t_lim - 56.0:
                        self._closeup_pass_count += 1
                        self._closeup_visited.clear()
                        if self._enqueue_flow_sorted_petals(obs):
                            pick_tid = self._select_next_petal_target(obs, reg)
                    if pick_tid is not None:
                        self._closeup_visited.add(pick_tid)
                        self._active_closeup_id = pick_tid
                        self._petal_active = False
                        self._hub_cruise_s = 0.0
                        self._sector_stall_s = 0.0
                    elif self._active_closeup_id is None and not self._closeup_queue:
                        if self._try_start_extra_recon_22(obs, t_lim):
                            cmd_er, self._patrol_hint, _ = self.bridge.track_polyline_cmd(
                                obs,
                                self._patrol_path,
                                self._patrol_s,
                                self._patrol_hint,
                                target_speed=min(2.45, self.cfg.patrol_speed_mps),
                                loop=False,
                                stop_at_end=False,
                                reason="22s3_extra_recon",
                            )
                            return self._apply_stage3_avoidance(obs, cmd_er, dt, frame_id), None
                        self._enter_safe_exit_or_stop(obs)

                if self.state == "PETAL_CLOSEUP" and self._active_closeup_id is not None:
                    tx, ty = self._snap_track_xy.get(self._active_closeup_id, (reg.x, reg.y))
                    d_to_tgt = dist(obs.ego.x, obs.ego.y, tx, ty)
                    if not self._petal_active:
                        self._hub_cruise_s += dt
                        da_flow = self._petal_flow_da(obs, reg, tx, ty)
                        if self._maybe_preempt_petal_target(obs, reg, da_flow):
                            tx, ty = self._snap_track_xy.get(self._active_closeup_id, (reg.x, reg.y))
                            d_to_tgt = dist(obs.ego.x, obs.ego.y, tx, ty)
                            da_flow = self._petal_flow_da(obs, reg, tx, ty)
                        max_launch_d = max(27.5, 0.62 * max(reg.length, reg.width))
                        in_launch_sector = (da_flow <= math.radians(108.0) or da_flow >= math.radians(342.0)) and d_to_tgt <= max_launch_d
                        if in_launch_sector:
                            self._sector_stall_s = getattr(self, "_sector_stall_s", 0.0) + dt
                        else:
                            self._sector_stall_s = max(0.0, getattr(self, "_sector_stall_s", 0.0) - 0.5 * dt)
                        if in_launch_sector:
                            live_threats = extract_all_moving_threats(
                                self.tracker, self._snap_moving_npcs, frame_id, obs.used_time, lock=self._tracker_lock
                            )
                            petal = plan_bezier_petal_excursion(
                                obs.ego.x,
                                obs.ego.y,
                                obs.ego.yaw,
                                (tx, ty),
                                reg,
                                self._sanctuary_path,
                                self._sanctuary_hint,
                                [*self._snap_static_obs, *self._active_mem_obs(obs), *self.bridge.buildings],
                                is_fenced_zone=False,
                                standoff_m=self.s3.petal_standoff_m,
                                max_kappa=self.s3.petal_max_kappa,
                                max_ring_lead_m=11.5,
                                traffic_risk_fn=self._traffic_risk,
                            )
                            if petal is not None:
                                p_pts, rj_idx, apex_xy = petal
                                safe_p, _ = self.traffic_map.evaluate_crossing_gap(
                                    apex_xy, live_threats, obs.used_time, current_frame=frame_id, lookahead_s=3.4, safe_radius_m=5.4
                                )
                                if safe_p:
                                    self._petal_path = p_pts
                                    self._petal_s = cumulative_arc_lengths(p_pts)
                                    self._petal_hint = 0
                                    self._petal_rejoin_idx = rj_idx
                                    self._petal_active = True
                                    self._petal_elapsed_s = 0.0
                                    print(
                                        f"[2.2-S3 BEZIER-PETAL] 花瓣切向补拍 track#{self._active_closeup_id} @({tx:.1f},{ty:.1f}) "
                                        f"切点=({apex_xy[0]:.1f},{apex_xy[1]:.1f}) 长={self._petal_s[-1]:.1f}m",
                                        flush=True,
                                    )
                        if not self._petal_active:
                            if getattr(self, "_sector_stall_s", 0.0) >= 9.0 or self._hub_cruise_s >= 38.0:
                                self._active_closeup_id = None
                                self._sector_stall_s = 0.0
                            if len(self._sanctuary_path) < 8:
                                self._rebuild_cw_sanctuary_ring(obs, extra_laps=1.30)
                            cmd_h, self._sanctuary_hint, rem_h = self.bridge.track_polyline_cmd(
                                obs,
                                self._sanctuary_path,
                                self._sanctuary_s,
                                self._sanctuary_hint,
                                target_speed=2.25,
                                loop=True,
                                stop_at_end=False,
                                reason=f"22s3_hub_to#{self._active_closeup_id}",
                            )
                            if rem_h <= 2.0:
                                self._rebuild_cw_sanctuary_ring(obs, extra_laps=1.30)
                            return self._apply_stage3_avoidance(obs, cmd_h, dt, frame_id), None

                    if self._petal_active:
                        self._petal_elapsed_s += dt
                        p_v = 1.60 if d_to_tgt <= 7.5 else 2.05
                        cmd_p, self._petal_hint, rem_p = self.bridge.track_polyline_cmd(
                            obs,
                            self._petal_path,
                            self._petal_s,
                            self._petal_hint,
                            target_speed=p_v,
                            loop=False,
                            stop_at_end=False,
                            reason=f"22s3_petal#{self._active_closeup_id}",
                        )
                        if rem_p <= 1.4 or self._petal_elapsed_s >= 15.0 or self._is_target_covered(self._active_closeup_id):
                            self._sanctuary_hint = min(max(0, self._petal_rejoin_idx), max(0, len(self._sanctuary_path) - 1))
                            self._petal_active = False
                            self._active_closeup_id = None
                        return self._apply_stage3_avoidance(obs, cmd_p, dt, frame_id), None

        if self.state == "EXIT_TO_SAFE_STOP":
            self._safe_exit_elapsed_s += dt
            cmd_ex, self._safe_exit_hint, rem_ex = self.bridge.track_polyline_cmd(
                obs,
                self._safe_exit_path,
                self._safe_exit_s,
                self._safe_exit_hint,
                target_speed=2.10,
                loop=False,
                stop_at_end=True,
                reason="22s3_exit_safe_stop",
            )
            if rem_ex <= 1.2 or self._safe_exit_elapsed_s >= 12.0:
                self.state = "PRE_REPORT_STOP"
            return self._apply_stage3_avoidance(obs, cmd_ex, dt, frame_id), None

        if self.state == "PRE_REPORT_STOP":
            cur_g = int(getattr(self, "_active_gear", 1) or 1)
            if obs.ego.speed > 0.04 and obs.used_time < t_lim - 4.0:
                return self._hold(obs, cur_g, "22s3_pre_report_stop"), None
            self._final_output = self._finalize_report(metacar_mod, obs.used_time)
            self.state = "HOLD_REPORT"
            return self._hold(obs, 1, f"22s3_hold_report(n={len(getattr(self, '_reported_ids', []))})"), self._final_output

        if self.state == "HOLD_REPORT":
            return self._hold(obs, 1, f"22s3_hold_report(n={len(getattr(self, '_reported_ids', []))})"), getattr(self, "_final_output", None)

        return super().step(obs, msg, frames, cams, dt, frame_id, metacar_mod)
