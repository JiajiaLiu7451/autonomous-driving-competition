"""2.3(三) 移动障碍物功能区合规检查专用控制器：顺流三次贝塞尔安全内环 + 双段贝塞尔花瓣内侧补拍 + 四维 OBB 主动闪避。"""

from __future__ import annotations

import copy
import math
from typing import Any, Sequence

from vla_scenarios.config import VLAConfig
from vla_scenarios.core.bezier_motion import (
    Point2D,
    plan_cubic_bezier_static_bypass,
    sample_cubic_bezier,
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
from vla_scenarios.tasks.task_function_zone import TaskFunctionZone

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


class Task23Stage3Bezier(TebGuardMixin, TaskFunctionZone):
    """专用于 2.3(三) 动态移动 NPC 功能区场景的三次贝塞尔避障与花瓣内侧补拍状态机。"""

    TASK_NAME = "2.3_stage3_bezier_dynamic"

    def __init__(
        self,
        bridge: VLAControlBridge,
        ocr: OfflineOCREngine,
        detector: YOLOv8ONNXDetector,
        cfg: VLAConfig,
        params: Stage3BezierParams | None = None,
    ) -> None:
        # 2.3(三) 低频 MobileCLIP2-S0 视觉编码器强制放 CPU (+0 MiB GPU 显存，~43ms/次异步执行)，
        # 把有限的 RTX 5060 8 GB 显存全部让给高频 YOLOv8n + PP-OCRv6 GPU:CUDA 与 MetaCar 3D 渲染，防止 WDDM 掉至 12fps！
        cfg_vlm = copy.copy(cfg)
        cfg_vlm.require_gpu = False
        ort_mod = None
        orig_get_provs = None
        try:
            import onnxruntime as ort  # type: ignore

            ort_mod = ort
            orig_get_provs = ort.get_available_providers
            ort.get_available_providers = lambda: ["CPUExecutionProvider"]
        except Exception:
            ort_mod = None
        try:
            super().__init__(bridge, ocr, detector, cfg_vlm)
        finally:
            if ort_mod is not None and orig_get_provs is not None:
                ort_mod.get_available_providers = orig_get_provs
        self.cfg = cfg
        self.tracker.fast_live_ocr = True
        self._orig_submit_merged_recog = getattr(self._recog_worker, "submit_merged_recog", None)
        if callable(self._orig_submit_merged_recog):
            orig_submit = self._orig_submit_merged_recog
            self._recog_worker.submit_merged_recog = (  # type: ignore[method-assign]
                lambda pkg, max_ocr=3, max_vlm=2: orig_submit(pkg, max_ocr=max_ocr, max_vlm=max_vlm)
            )
        self.s3 = params or Stage3BezierParams()
        self._flow_sense: int = -1  # 默认顺时针 CW（与 2.3(三) 外围 NPC 环流同向）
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
        self._ring_elapsed_s: float = 0.0
        self._gear_settle_s: float = 0.0
        self._prev_cmd_gear: int = 1
        self._slew_v_ref: float = 0.0
        self._evade_active_s: float = 0.0
        self._last_bezier_evade_t: float = -99.0
        self._evade_return_state: str = "PATROL_SWEEP"
        self._gate_cross_xy: Point2D | None = None
        self._gate_wait_s: float = 0.0
        self._s3_vlm_inflight: set[int] = set()
        self._orig_update_tracks_fast = self.tracker.update_tracks_fast
        self.tracker.update_tracks_fast = self._s3_update_tracks_fast  # type: ignore[method-assign]

    def close(self) -> None:
        orig_submit = getattr(self, "_orig_submit_merged_recog", None)
        rw = getattr(self, "_recog_worker", None)
        if orig_submit is not None and rw is not None:
            rw.submit_merged_recog = orig_submit  # type: ignore[method-assign]
        self._orig_submit_merged_recog = None
        orig_fn = getattr(self, "_orig_update_tracks_fast", None)
        if orig_fn is not None and getattr(self, "tracker", None) is not None:
            self.tracker.update_tracks_fast = orig_fn  # type: ignore[method-assign]
        self._orig_update_tracks_fast = None
        super().close()
        vlm = getattr(self, "vlm", None)
        if vlm is not None:
            vlm._vision_sess = None
            vlm._text_sess = None
            vlm._tokenizer = None
            vlm.available = False

    def _is_outside_or_in_gate(self, obs: FrameObservation, margin_inside_m: float = 3.8) -> bool:
        """判断自车是否仍在有围栏功能区外或狭小入口闸门通道内（此区域内须保持直行锁通道）。"""
        reg = self._teb_zone()
        if reg is None:
            return False
        dx, dy = obs.ego.x - reg.x, obs.ego.y - reg.y
        c_i, s_i = math.cos(-reg.yaw_rad), math.sin(-reg.yaw_rad)
        lx = dx * c_i - dy * s_i
        ly = dx * s_i + dy * c_i
        return abs(lx) > 0.5 * reg.length - margin_inside_m or abs(ly) > 0.5 * reg.width - margin_inside_m

    def _build_gate_to_bezier_sanctuary(self, obs: FrameObservation, reg: StaticBox2D) -> None:
        """从入口闸门直进段经四控制点三次贝塞尔大圆角平顺汇入 ±8.2m 顺流安全内环（支持从场外任意偏置位垂直对准闸口进场！）。"""
        hl_s, hw_s = pick_safe_sanctuary_axes(
            reg, self.traffic_map, self._snap_static_obs, default_ratio=self.s3.s23_sanctuary_ratio, min_half_m=6.5
        )
        self._ring_reg = reg
        self._ring_hlhw = (hl_s, hw_s)
        self._using_safe_inner_ring = True

        c_w, s_w = math.cos(reg.yaw_rad), math.sin(reg.yaw_rad)
        c_i, s_i = math.cos(-reg.yaw_rad), math.sin(-reg.yaw_rad)
        hl, hw = 0.5 * reg.length, 0.5 * reg.width

        def _to_w(lx: float, ly: float) -> Point2D:
            return (reg.x + lx * c_w - ly * s_w, reg.y + lx * s_w + ly * c_w)

        def _to_l(wx: float, wy: float) -> Point2D:
            dx, dy = wx - reg.x, wy - reg.y
            return (dx * c_i - dy * s_i, dx * s_i + dy * c_i)

        sx_sp, sy_sp = self._read_start_xy or (obs.ego.x, obs.ego.y)
        elx, ely = _to_l(sx_sp, sy_sp)
        cur_lx, cur_ly = _to_l(obs.ego.x, obs.ego.y)

        # 基于生成/读牌基准点判定主导入口边（+X / -X / +Y / -Y 对称泛化适配任意尺寸与朝向）
        if abs(elx) / max(1.0, hl) >= abs(ely) / max(1.0, hw):
            sgn_x = 1.0 if elx >= 0.0 else -1.0
            gate_out = _to_w(sgn_x * (hl + 2.4), ely)
            gate_in = _to_w(sgn_x * max(hl_s + 1.5, hl - 4.4), ely)
            gate_cross = _to_w(sgn_x * max(hl_s + 1.0, hl - 5.4), ely)
            r_lx, r_ly = sgn_x * hl_s, max(-hw_s, min(hw_s, ely))
        else:
            sgn_y = 1.0 if ely >= 0.0 else -1.0
            gate_out = _to_w(elx, sgn_y * (hw + 2.4))
            gate_in = _to_w(elx, sgn_y * max(hw_s + 1.5, hw - 4.4))
            gate_cross = _to_w(elx, sgn_y * max(hw_s + 1.0, hw - 5.4))
            r_lx, r_ly = max(-hl_s, min(hl_s, elx)), sgn_y * hw_s
        self._gate_cross_xy = gate_cross

        ring_entry = _to_w(r_lx, r_ly)
        if self._flow_sense <= 0:
            corners = [_to_w(+hl_s, -hw_s), _to_w(-hl_s, -hw_s), _to_w(-hl_s, +hw_s), _to_w(+hl_s, +hw_s)]
        else:
            corners = [_to_w(+hl_s, +hw_s), _to_w(-hl_s, +hw_s), _to_w(-hl_s, -hw_s), _to_w(+hl_s, -hw_s)]
        si = min(range(4), key=lambda idx: dist(ring_entry[0], ring_entry[1], corners[idx][0], corners[idx][1]))

        outside_fence = max(abs(cur_lx) - hl, abs(cur_ly) - hw) > -0.5
        if outside_fence and dist(obs.ego.x, obs.ego.y, gate_out[0], gate_out[1]) >= 1.2:
            lead_wps = [(obs.ego.x, obs.ego.y), gate_out, gate_in, ring_entry]
        else:
            lead_wps = [(obs.ego.x, obs.ego.y), gate_in, ring_entry]
        macro_wps = [*lead_wps, *[corners[(si + k) % 4] for k in range(5)], ring_entry]
        path = resample_polyline(smooth_polyline_cubic_bezier(macro_wps, max_cut_m=self.s3.ring_corner_cut_m), step=0.65)
        s_arr = cumulative_arc_lengths(path)
        self._patrol_path = path
        self._patrol_s = s_arr
        self._patrol_hint = 0

        # 同时预生成纯闭环顺流安全内环供阶段 3 枢纽-花瓣补拍巡航复用
        hub_macro = [*[corners[(si + k) % 4] for k in range(6)]]
        hub_path = resample_polyline(smooth_polyline_cubic_bezier(hub_macro, max_cut_m=self.s3.ring_corner_cut_m), step=0.65)
        self._sanctuary_path = hub_path
        self._sanctuary_s = cumulative_arc_lengths(hub_path)
        self._sanctuary_hint = 0
        print(
            f"[2.3-S3 BEZIER-RING] 移动障碍物专用模式：顺流({'CW' if self._flow_sense <= 0 else 'CCW'})三次贝塞尔安全内环 "
            f"±({hl_s:.1f},{hw_s:.1f})m 总长={s_arr[-1]:.1f}m",
            flush=True,
        )

    def _rebuild_cw_sanctuary_ring(self, obs: FrameObservation, *, extra_laps: float = 1.20) -> None:
        reg = self._ring_reg
        if reg is None:
            return
        now_t = float(getattr(obs, "used_time", 0.0) or 0.0)
        jam_boxes = [
            StaticBox2D(f"jam_{idx}", f"jam_{idx}", "VIS_CAR", jx, jy, 0.0, 0.0, 2.8, 2.8)
            for idx, (jx, jy, exp) in enumerate(getattr(self, "_petal_jam_zones", []))
            if exp > now_t
        ]
        ring_obs = [*self._snap_static_obs, *self._active_mem_obs(obs), *jam_boxes]
        hl_s, hw_s = pick_safe_sanctuary_axes(
            reg, self.traffic_map, ring_obs, default_ratio=self.s3.s23_sanctuary_ratio, min_half_m=6.5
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

    def _enqueue_flow_sorted_petals(self, obs: FrameObservation) -> bool:
        """按顺流（CW）环向角排序未确权疑似违规车（跳过已 MobileCLIP2 确权合规车），供双段三次贝塞尔花瓣内侧补拍使用。"""
        reg = self._ring_reg
        if reg is None:
            return False
        cand_ids = list(dict.fromkeys([*self._snap_pending_ids, *self._snap_gap_ids]))
        filtered = [
            tid
            for tid in cand_ids
            if tid not in self._closeup_visited
            and not self._is_target_covered(tid)
            and self._snap_track_suspect.get(tid, True)
            and tid in self._snap_track_xy
            and (
                self._snap_track_plaque.get(tid, 0) >= 1
                or self._snap_track_sf.get(tid, 0) >= 5
                or self._snap_track_likely_viol.get(tid, False)
            )
        ]
        if not filtered:
            return False

        uncovered_set = getattr(self, "_snap_uncovered_rule_tids", set())
        filtered.sort(
            key=lambda tid: (
                1 if tid in uncovered_set else 0,
                1 if self._snap_track_likely_viol.get(tid, False) else 0,
                1 if self._snap_track_plaque.get(tid, 0) >= 1 else 0,
                self._snap_track_sf.get(tid, 0),
            ),
            reverse=True,
        )
        dedup: list[int] = []
        pts_seen: list[Point2D] = []
        for tid in filtered:
            xy = self._snap_track_xy[tid]
            if all(dist(xy[0], xy[1], px, py) > 3.4 for px, py in pts_seen):
                dedup.append(tid)
                pts_seen.append(xy)

        likely_only = [tid for tid in dedup if self._snap_track_likely_viol.get(tid, False) or tid in uncovered_set]
        if likely_only:
            dedup = likely_only

        ego_ang = math.atan2(obs.ego.y - reg.y, obs.ego.x - reg.x)

        def _flow_key(tid: int) -> tuple[int, float]:
            xy = self._snap_track_xy[tid]
            t_ang = math.atan2(xy[1] - reg.y, xy[0] - reg.x)
            da = ((ego_ang - t_ang) if self._flow_sense <= 0 else (t_ang - ego_ang)) % (2.0 * math.pi)
            prio = 0 if (tid in uncovered_set or self._snap_track_likely_viol.get(tid, False)) else 1
            return (prio, da)

        dedup.sort(key=_flow_key)
        self._closeup_queue = dedup[:8]
        self._active_closeup_id = None
        self._petal_active = False
        self._rebuild_cw_sanctuary_ring(obs, extra_laps=1.35)
        print(
            f"[2.3-S3 PETAL-QUEUE] 顺流({'CW' if self._flow_sense <= 0 else 'CCW'})贝塞尔花瓣内侧补拍序列={self._closeup_queue}",
            flush=True,
        )
        return bool(self._closeup_queue)

    def _try_bezier_static_bypass(self, obs: FrameObservation) -> bool:
        """优先使用双段 `G¹` 三次贝塞尔曲线平滑绕过静态水马/停放车，失败时回退 4 参数局部避让。"""
        if len(self._patrol_path) < 8:
            return False
        static_all = [*self._snap_static_obs, *self._active_mem_obs(obs), *self._fence_walls, *self.bridge.buildings]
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
                prefer_inward_zone=self._ring_reg,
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
                print(f"[2.3-S3 BEZIER-BYPASS] 双段三次贝塞尔静态绕障 -> 汇入点#{rejoin_idx} 长={self._detour_s[-1]:.1f}m", flush=True)
                return True
        rejoin_fb = min(len(self._patrol_path) - 1, self._patrol_hint + 22)
        if self._try_local_lateral_detour(obs, rejoin_fb, static_all, self._front_blocker_xy):
            self.state = "DETOUR"
            return True
        return False

    def _enter_sanctuary_stop_23(self, obs: FrameObservation) -> None:
        """交卷前若自车处于外侧/靠近 r≈10.8m NPC 环道，沿三次贝塞尔引导弧平滑退回无 NPC 安全内环后再刹停上报。"""
        reg = self._ring_reg
        hl_s = self._ring_hlhw[0] if self._ring_hlhw else 7.6
        if reg is not None:
            c_i, s_i = math.cos(-reg.yaw_rad), math.sin(-reg.yaw_rad)
            dx, dy = obs.ego.x - reg.x, obs.ego.y - reg.y
            lx = dx * c_i - dy * s_i
            ly = dx * s_i + dy * c_i
            max_abs_l = max(abs(lx), abs(ly))
        else:
            max_abs_l = 0.0
        if reg is not None and (
            self._traffic_risk(obs.ego.x, obs.ego.y) >= 0.25 or max_abs_l > (hl_s + 1.4)
        ):
            ang = math.atan2(obs.ego.y - reg.y, obs.ego.x - reg.x)
            safe_pt = (reg.x + math.cos(ang) * hl_s * 0.88, reg.y + math.sin(ang) * hl_s * 0.88)
            d_s = dist(obs.ego.x, obs.ego.y, safe_pt[0], safe_pt[1])
            if d_s >= 2.0:
                to_yaw = math.atan2(safe_pt[1] - obs.ego.y, safe_pt[0] - obs.ego.x)
                arm = min(3.8, max(1.2, 0.38 * d_s))
                p0 = (obs.ego.x, obs.ego.y)
                p1 = (obs.ego.x + arm * math.cos(obs.ego.yaw), obs.ego.y + arm * math.sin(obs.ego.yaw))
                p2 = (safe_pt[0] - arm * math.cos(to_yaw), safe_pt[1] - arm * math.sin(to_yaw))
                raw_exit_pts, _ = sample_cubic_bezier(p0, p1, p2, safe_pt, n_samples=14)
                pts_s = resample_polyline(raw_exit_pts, step=0.55)
                self._safe_exit_path = pts_s
                self._safe_exit_s = cumulative_arc_lengths(pts_s)
                self._safe_exit_hint = 0
                self._safe_exit_elapsed_s = 0.0
                self.state = "EXIT_TO_SAFE_STOP"
                print(f"[2.3-S3 SAFE-EXIT] 三次贝塞尔退回安全内环驻停位 ({safe_pt[0]:.1f},{safe_pt[1]:.1f})", flush=True)
                return
        self.state = "PRE_REPORT_STOP"

    def _try_start_extra_recon_23(self, obs: FrameObservation, t_lim: float) -> bool:
        """若仍有 FORBID 规则 0 确权命中且余时充足，禁止过早空卷提交，追加一轮顺流内环补扫。"""
        if getattr(self, "_extra_recon_count", 0) >= 1 or self._ring_reg is None:
            return False
        if obs.used_time >= t_lim - 52.0:
            return False
        forbid_rules = [r for r in getattr(self, "_rules", []) if getattr(r, "mode", "") == "FORBID"]
        done_ids = getattr(self, "_snap_done_ids", set())
        need_more = (
            (not getattr(self, "_snap_all_rules_matched", True))
            or bool(getattr(self, "_snap_uncovered_rule_tids", set()))
            or (bool(forbid_rules) and len(done_ids) < len(forbid_rules))
            or (len(done_ids) == 0)
        )
        if not need_more:
            return False
        self._extra_recon_count = int(getattr(self, "_extra_recon_count", 0)) + 1
        self._closeup_visited.clear()
        self._closeup_queue = []
        self._closeup_pass_count = 0
        self._active_closeup_id = None
        self._petal_active = False
        self._sector_stall_s = 0.0
        self._rebuild_cw_sanctuary_ring(obs, extra_laps=1.02)
        self._ring_elapsed_s = 26.0
        self.state = "PATROL_SWEEP"
        print(
            f"[2.3-S3 EXTRA-RECON] t={obs.used_time:.1f}s 尚有规则未确权命中且余时充足 -> 追加一轮顺流补扫",
            flush=True,
        )
        return True

    # ------------------------------------------------------------------ TEB 守护钩子
    _TEB_TAG = "23s3"
    _TEB_FENCED = True

    def _teb_zone(self) -> StaticBox2D | None:
        return self._ring_reg or next((r for r in self.bridge.regions if r.kind == "FUNCTION_ZONE"), None)

    def _teb_static_base(self) -> list[StaticBox2D]:
        return [*self._snap_static_obs, *self._fence_walls, *self.bridge.buildings]

    def _teb_corridor_locked(self, obs: FrameObservation) -> bool:
        return self._is_outside_or_in_gate(obs, margin_inside_m=3.6)

    def _teb_inside_fn(self, obs: FrameObservation):
        """内枢环巡航期间（非进出闸门、非主动花瓣外探）禁止 TEB 向外偏入 x≈10.7m 移动 NPC 车道，只允许向安全中心绕障！"""
        reg = self._teb_zone()
        if reg is None:
            return None
        c, s = math.cos(-reg.yaw_rad), math.sin(-reg.yaw_rad)
        rx, ry = reg.x, reg.y
        cap_x = 0.5 * reg.length - 2.5
        cap_y = 0.5 * reg.width - 2.5
        st = getattr(self, "state", "")
        in_hub_cruise = (
            st == "PATROL_SWEEP" and not self._is_outside_or_in_gate(obs, margin_inside_m=6.0)
        ) or (st == "PETAL_CLOSEUP" and not getattr(self, "_petal_active", False))
        if in_hub_cruise:
            hl_s, hw_s = getattr(self, "_ring_hlhw", None) or (7.6, 7.6)
            dx_e, dy_e = obs.ego.x - rx, obs.ego.y - ry
            elx = abs(dx_e * c - dy_e * s)
            ely = abs(dx_e * s + dy_e * c)
            if max(elx, ely) <= max(hl_s, hw_s) + 2.8:
                hub_cap_x = max(hl_s + 1.15, 0.5 * reg.length * 0.35)
                hub_cap_y = max(hw_s + 1.15, 0.5 * reg.width * 0.35)
                cap_x = min(cap_x, hub_cap_x)
                cap_y = min(cap_y, hub_cap_y)

        def _excess(x: float, y: float) -> float:
            dx, dy = x - rx, y - ry
            return max(abs(dx * c - dy * s) - cap_x, abs(dx * s + dy * c) - cap_y)

        return _excess

    def _teb_on_repeated_block(self, obs: FrameObservation, repeat_count: int) -> None:
        if repeat_count < 2:
            return
        if self.state == "PATROL_SWEEP" and (not self._is_outside_or_in_gate(obs, margin_inside_m=2.5)) and len(self._patrol_path) > 4:
            self._patrol_hint = min(len(self._patrol_path) - 2, self._patrol_hint + 14)
        elif self.state == "PETAL_CLOSEUP":
            if self._is_near_active_petal_target(obs) or repeat_count >= 3:
                tid = getattr(self, "_active_closeup_id", None)
                if tid is not None:
                    self._closeup_visited.add(tid)
                    print(
                        f"[2.3-S3 PETAL-SKIP] track#{tid} 连续 {repeat_count} 次触发倒车 -> 立即跳至下一花瓣目标",
                        flush=True,
                    )
                self._active_closeup_id = None
                self._petal_active = False
            if getattr(self, "_sanctuary_path", None) and len(self._sanctuary_path) > 4:
                self._sanctuary_hint = (int(getattr(self, "_sanctuary_hint", 0) or 0) + 16) % len(self._sanctuary_path)

    # ------------------------------------------------------------------ 2.3(三) 高频追踪吞吐保护（无侵入）
    @staticmethod
    def _track_vlm_satisfied(trk: Any) -> bool:
        if trk is None or bool(getattr(trk, "is_moving_npc", False)):
            return True
        vlm_n = int(getattr(trk, "vlm_scored_frames", 0) or 0)
        if vlm_n >= 2:
            return True
        if vlm_n < 1:
            return False
        b_col, b_conf = trk.best_body_color()
        vt, vt_conf = trk.best_vehicle_type()
        return b_col != "unknown" and b_conf >= 0.88 and vt != "unknown" and vt_conf >= 0.88

    def _filter_s3_recog_pkg(self, recog_pkg: dict[str, Any] | None, *, mark_inflight: bool = False) -> dict[str, Any] | None:
        if not recog_pkg:
            return recog_pkg
        s3_inflight = getattr(self, "_s3_vlm_inflight", None)
        if s3_inflight is None:
            s3_inflight = set()
            self._s3_vlm_inflight = s3_inflight
        lock = getattr(self, "_tracker_lock", None)

        def _do_filter() -> dict[str, Any]:
            by_tid = {t.track_id: t for t in self.tracker.tracks}
            inflight_vlm = getattr(self.tracker, "_inflight_vlm_until", None)
            inflight_ocr = getattr(self.tracker, "_inflight_ocr_until", None)
            max_vlm = 1 if getattr(self, "state", "") == "PATROL_SWEEP" else 2

            kept_vlm: list[Any] = []
            for item in (recog_pkg.get("vlm_jobs") or []):
                tid_v = item[0]
                trk_v = by_tid.get(tid_v)
                if tid_v in s3_inflight or self._track_vlm_satisfied(trk_v) or len(kept_vlm) >= max_vlm:
                    if inflight_vlm is not None and tid_v not in s3_inflight:
                        inflight_vlm.pop(tid_v, None)
                    continue
                kept_vlm.append(item)
                if mark_inflight:
                    s3_inflight.add(tid_v)

            active_tid = getattr(self, "_active_closeup_id", None)
            uncovered = getattr(self, "_snap_uncovered_rule_tids", set())
            valid_ocr: list[Any] = []
            for it in (recog_pkg.get("ocr_jobs") or []):
                tid_c = it[0]
                trk_c = by_tid.get(tid_c)
                if trk_c is None or getattr(trk_c, "is_moving_npc", False) or self.tracker.is_id_reliably_confirmed(trk_c):
                    if inflight_ocr is not None:
                        inflight_ocr.pop(tid_c, None)
                    continue
                valid_ocr.append(it)

            best_far_tid: int | None = None
            best_far_key: tuple[int, int, float] | None = None
            for tid_c, _bgr_c, _bbox_c, _plq_c, depth_c, far_c in valid_ocr:
                if not far_c:
                    continue
                key = (0 if tid_c == active_tid else 1, 0 if tid_c in uncovered else 1, float(depth_c))
                if best_far_key is None or key < best_far_key:
                    best_far_key = key
                    best_far_tid = tid_c

            kept_ocr: list[Any] = []
            far_used = False
            close_cnt = 0
            for tid_c, bgr_c, bbox_c, plq_c, depth_c, far_c in valid_ocr:
                if far_c:
                    if (not far_used) and tid_c == best_far_tid:
                        far_used = True
                        kept_ocr.append((tid_c, bgr_c, bbox_c, plq_c, depth_c, True))
                    elif ((plq_c is not None) or ((bbox_c[2] - bbox_c[0]) >= 30)) and close_cnt < 2:
                        kept_ocr.append((tid_c, bgr_c, bbox_c, plq_c, depth_c, False))
                        close_cnt += 1
                    else:
                        if inflight_ocr is not None:
                            inflight_ocr.pop(tid_c, None)
                else:
                    if close_cnt < 2:
                        kept_ocr.append((tid_c, bgr_c, bbox_c, plq_c, depth_c, False))
                        close_cnt += 1
                    else:
                        if inflight_ocr is not None:
                            inflight_ocr.pop(tid_c, None)

            out_pkg = dict(recog_pkg)
            out_pkg["vlm_jobs"] = kept_vlm
            out_pkg["ocr_jobs"] = kept_ocr
            return out_pkg

        if lock is not None:
            with lock:
                return _do_filter()
        return _do_filter()

    def _s3_update_tracks_fast(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        if kwargs.get("enable_far_recall", False):
            st = getattr(self, "state", "")
            cyc = int(getattr(self, "_track_cycles", 0) or 0)
            if st in ("PATROL_SWEEP", "DETOUR", "BEZIER_EVADE"):
                kwargs["enable_far_recall"] = (cyc % 4) == 0
            elif st == "PETAL_CLOSEUP":
                kwargs["enable_far_recall"] = (cyc % 2) == 0
        orig_fn = getattr(self, "_orig_update_tracks_fast", None) or self.tracker.update_tracks_fast
        pkg = orig_fn(*args, **kwargs)
        return self._filter_s3_recog_pkg(pkg, mark_inflight=False) or {
            "vlm_jobs": [],
            "ocr_jobs": [],
            "open_prompts": [],
            "expected_prefix": None,
        }

    def _worker_recog(self, job: dict[str, Any]) -> None:
        filtered = self._filter_s3_recog_pkg(job, mark_inflight=True)
        if not filtered or (not filtered.get("vlm_jobs") and not filtered.get("ocr_jobs")):
            return None
        vlm_tids = [it[0] for it in (filtered.get("vlm_jobs") or [])]
        try:
            self.tracker.run_recognition_jobs(filtered, lock=self._tracker_lock)
        finally:
            if vlm_tids:
                lock = getattr(self, "_tracker_lock", None)
                s3_inflight = getattr(self, "_s3_vlm_inflight", None)
                if s3_inflight is not None:
                    if lock is not None:
                        with lock:
                            s3_inflight.difference_update(vlm_tids)
                    else:
                        s3_inflight.difference_update(vlm_tids)
        return None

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
        # 阶段 1：复用父类已加固的无幽灵规则入口牌识读；一旦锁定立即切入三次贝塞尔顺流安全内环！
        if self.state == "READ_RULES":
            cmd_r, out_r = super().step(obs, msg, frames, cams, dt, frame_id, metacar_mod)
            if self.state == "PATROL_SWEEP":
                fz_regs = [r for r in self.bridge.regions if r.kind == "FUNCTION_ZONE" and min(r.length, r.width) >= 18.0]
                if fz_regs:
                    self._build_gate_to_bezier_sanctuary(obs, fz_regs[0])
                    self._ring_elapsed_s = 0.0
            return cmd_r, out_r

        # 后台 15Hz GPU 四路视觉 + MobileCLIP2 投递
        if (
            self.state
            in ("PATROL_SWEEP", "DETOUR", "BEZIER_EVADE", "PETAL_CLOSEUP", "RECOVER_BACK", "EXIT_TO_SAFE_STOP")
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
                        "kind": "patrol",
                        "ego_x": obs.ego.x,
                        "ego_y": obs.ego.y,
                        "ego_yaw": obs.ego.yaw,
                        "ego_speed": obs.ego.speed,
                        "steer_signed": steer_signed,
                        "frames": frames_ref,
                        "cams": dict(cams),
                        "frame_id": frame_id,
                        "used_time": obs.used_time,
                        "observe_only": False,
                        "wide_turn": (self.state in ("PETAL_CLOSEUP", "BEZIER_EVADE")) or (abs(self.bridge._last_cmd_steer) >= 0.32),
                        "turn_side": turn_side,
                    },
                    replace_pending=True,
                )

        t_lim = max(200.0, float(getattr(obs, "time_limit", 200.0) or 200.0))
        t_hard_submit = max(45.0, t_lim - 10.5)
        t_force_stop = max(35.0, t_lim - 17.5)
        t_petal_cutoff = max(30.0, t_lim - 23.0)
        if obs.used_time >= t_hard_submit and self.state not in ("PRE_REPORT_STOP", "HOLD_REPORT"):
            self.state = "PRE_REPORT_STOP"
        elif obs.used_time >= t_force_stop and self.state not in ("EXIT_TO_SAFE_STOP", "PRE_REPORT_STOP", "HOLD_REPORT", "RECOVER_BACK"):
            self._enter_sanctuary_stop_23(obs)

        unread_near = any(dist(obs.ego.x, obs.ego.y, ux, uy) <= 9.8 for ux, uy in self._snap_unread_centers)

        # 阶段 2：顺流三次贝塞尔安全内环侦察建图 + 外围车颜色/车型初筛
        if self.state == "PATROL_SWEEP":
            self._ring_elapsed_s += dt
            # 进闸门前稳停让行外圈横穿 NPC：直轮稳停，绝不原地倒车撞墙或打死方向盘
            if self._is_outside_or_in_gate(obs, margin_inside_m=1.0) and self._gate_cross_xy is not None:
                live_threats = extract_all_moving_threats(
                    self.tracker, self._snap_moving_npcs, frame_id, obs.used_time, lock=self._tracker_lock
                )
                safe_g, ttc_g = self.traffic_map.evaluate_crossing_gap(
                    self._gate_cross_xy, live_threats, obs.used_time, current_frame=frame_id, lookahead_s=2.8, safe_radius_m=5.0, reg=self._ring_reg
                )
                if (not safe_g) and self._gate_wait_s < 6.5:
                    self._gate_wait_s += dt
                    self._slew_v_ref = 0.0
                    return self._hold(obs, 1, f"23s3_gate_wait_npc(ttc={ttc_g:.1f}s)"), None
            else:
                self._gate_wait_s = 0.0

            if (not self._flow_locked) and self._ring_reg is not None and self._ring_elapsed_s <= 25.0:
                s_est = self.traffic_map.estimate_npc_flow_sense(self._ring_reg)
                if s_est != 0:
                    self._flow_locked = True
                    if s_est != self._flow_sense and (not self._is_outside_or_in_gate(obs, margin_inside_m=2.5)):
                        self._flow_sense = s_est
                        self._rebuild_cw_sanctuary_ring(obs, extra_laps=1.08)
                        print(f"[2.3-S3 FLOW-ALIGN] 在线对齐外围 NPC 环流={'CW' if s_est < 0 else 'CCW'}", flush=True)

            sw_v = 2.00 if unread_near else min(2.45, self.cfg.patrol_speed_mps)
            cmd, self._patrol_hint, rem = self.bridge.track_polyline_cmd(
                obs, self._patrol_path, self._patrol_s, self._patrol_hint, target_speed=sw_v, loop=False, stop_at_end=False, reason="23s3_sanctuary_sweep"
            )
            if rem <= 1.6 or self._ring_elapsed_s >= 64.0:
                t_el = max(0.5, obs.used_time - (self._track_t0 or obs.used_time))
                print(
                    f"[2.3-S3 PHASE-1 DONE] t={obs.used_time:.1f}s track={self._track_cycles / t_el:.1f}Hz | "
                    f"NPC轨迹: {self.traffic_map.summary_str(self._ring_reg)}",
                    flush=True,
                )
                if obs.used_time < t_petal_cutoff and self._enqueue_flow_sorted_petals(obs):
                    self.state = "PETAL_CLOSEUP"
                elif not self._try_start_extra_recon_23(obs, t_lim):
                    self._enter_sanctuary_stop_23(obs)
                return self._apply_stage3_avoidance(obs, cmd, dt, frame_id), None
            return self._apply_stage3_avoidance(obs, cmd, dt, frame_id), None

        # 阶段 2.3：四维贝塞尔主动闪避承诺段
        if self.state == "BEZIER_EVADE":
            self._detour_elapsed_s += dt
            cmd, self._detour_hint, rem = self.bridge.track_polyline_cmd(
                obs, self._detour_path, self._detour_s, self._detour_hint, target_speed=2.30, loop=False, stop_at_end=False, reason="23s3_bezier_evade"
            )
            if rem <= 1.5 or self._detour_elapsed_s >= 5.2 or self._evade_active_s <= 0.0:
                self._evade_active_s = 0.0
                if self._ring_reg is not None and self._is_outside_or_in_gate(obs, margin_inside_m=2.5):
                    self._build_gate_to_bezier_sanctuary(obs, self._ring_reg)
                    self.state = "PATROL_SWEEP"
                elif self._evade_return_state == "PETAL_CLOSEUP":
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
                obs, self._detour_path, self._detour_s, self._detour_hint, target_speed=1.90, loop=False, stop_at_end=False, reason="23s3_bezier_detour"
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

        # 阶段 2.8：短距安全倒车脱困（带零速切挡互锁 + 实时后方动态 NPC 安全中断）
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
                    return self._hold(obs, 2, "23s3_rev_settle"), None
                self._post_recover_grace_s = 1.8
                ret = self._recover_return_state
                if ret == "EXIT_TO_SAFE_STOP":
                    self.state = ret
                elif self._ring_reg is not None and self._is_outside_or_in_gate(obs, margin_inside_m=2.5):
                    # 仍在围栏外或闸门通道内：严禁直接生成闭合内环穿墙，必须保留 gate_out -> gate_in 引导段！
                    self._build_gate_to_bezier_sanctuary(obs, self._ring_reg)
                    self.state = "PATROL_SWEEP"
                elif (
                    ret == "PATROL_SWEEP"
                    and getattr(self, "_same_spot_rev_cnt", 0) >= 2
                    and getattr(self, "_ring_elapsed_s", 0.0) >= 40.0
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
                return self._hold(obs, 1, "23s3_recover_done"), None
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
                    reason=f"23s3_recover_rev({backed:.1f}m)",
                ),
                None,
            )

        # 阶段 3：枢纽-花瓣（Hub-and-Petal）双段三次贝塞尔内侧切向补拍
        # 彻底解决 203436.log 跨场 CLOSEUP 驶上 r≈19m 外圈 NPC 车道被侧撞与贴近 ±25m 围栏触发 FENCE-GUARD！
        if self.state == "PETAL_CLOSEUP":
            reg = self._ring_reg
            if reg is None or obs.used_time >= t_petal_cutoff:
                self._enter_sanctuary_stop_23(obs)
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
                        if self._try_start_extra_recon_23(obs, t_lim):
                            cmd_er, self._patrol_hint, _ = self.bridge.track_polyline_cmd(
                                obs,
                                self._patrol_path,
                                self._patrol_s,
                                self._patrol_hint,
                                target_speed=min(2.45, self.cfg.patrol_speed_mps),
                                loop=False,
                                stop_at_end=False,
                                reason="23s3_extra_recon",
                            )
                            return self._apply_stage3_avoidance(obs, cmd_er, dt, frame_id), None
                        self._enter_sanctuary_stop_23(obs)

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
                        max_launch_d = max(28.5, 0.62 * max(reg.length, reg.width))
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
                                [*self._snap_static_obs, *self._active_mem_obs(obs), *self._fence_walls, *self.bridge.buildings],
                                is_fenced_zone=True,
                                standoff_m=self.s3.petal_standoff_m,
                                max_kappa=self.s3.petal_max_kappa,
                                max_ring_lead_m=11.5,
                                traffic_risk_fn=self._traffic_risk,
                            )
                            if petal is not None:
                                p_pts, rj_idx, apex_xy = petal
                                safe_p, _ = self.traffic_map.evaluate_crossing_gap(
                                    apex_xy, live_threats, obs.used_time, current_frame=frame_id, lookahead_s=3.6, safe_radius_m=5.5, reg=reg
                                )
                                if safe_p:
                                    self._petal_path = p_pts
                                    self._petal_s = cumulative_arc_lengths(p_pts)
                                    self._petal_hint = 0
                                    self._petal_rejoin_idx = rj_idx
                                    self._petal_active = True
                                    self._petal_elapsed_s = 0.0
                                    print(
                                        f"[2.3-S3 BEZIER-PETAL] 花瓣内侧补拍 track#{self._active_closeup_id} @({tx:.1f},{ty:.1f}) "
                                        f"内侧切点=({apex_xy[0]:.1f},{apex_xy[1]:.1f}) 长={self._petal_s[-1]:.1f}m",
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
                                target_speed=2.30,
                                loop=True,
                                stop_at_end=False,
                                reason=f"23s3_hub_to#{self._active_closeup_id}",
                            )
                            if rem_h <= 2.0:
                                self._rebuild_cw_sanctuary_ring(obs, extra_laps=1.30)
                            return self._apply_stage3_avoidance(obs, cmd_h, dt, frame_id), None

                    if self._petal_active:
                        self._petal_elapsed_s += dt
                        p_v = 1.60 if d_to_tgt <= 7.8 else 2.05
                        cmd_p, self._petal_hint, rem_p = self.bridge.track_polyline_cmd(
                            obs,
                            self._petal_path,
                            self._petal_s,
                            self._petal_hint,
                            target_speed=p_v,
                            loop=False,
                            stop_at_end=False,
                            reason=f"23s3_petal#{self._active_closeup_id}",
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
                reason="23s3_exit_safe_stop",
            )
            if rem_ex <= 1.2 or self._safe_exit_elapsed_s >= 12.0:
                self.state = "PRE_REPORT_STOP"
            return self._apply_stage3_avoidance(obs, cmd_ex, dt, frame_id), None

        if self.state == "PRE_REPORT_STOP":
            cur_g = int(getattr(self, "_active_gear", 1) or 1)
            if obs.ego.speed > 0.04 and obs.used_time < t_lim - 4.0:
                return self._hold(obs, cur_g, "23s3_pre_report_stop"), None
            self._final_output = self._finalize_report(metacar_mod, obs.used_time)
            self.state = "HOLD_REPORT"
            return self._hold(obs, 1, f"23s3_hold_report(rules={len(getattr(self, '_rules', []))})"), self._final_output

        if self.state == "HOLD_REPORT":
            return self._hold(obs, 1, f"23s3_hold_report(rules={len(getattr(self, '_rules', []))})"), getattr(self, "_final_output", None)

        return super().step(obs, msg, frames, cams, dt, frame_id, metacar_mod)
