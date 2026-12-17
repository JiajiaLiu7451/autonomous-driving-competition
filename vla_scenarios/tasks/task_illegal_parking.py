"""任务 2.2：停车区违规检测状态机（100% 纯视觉全泛化方案，零 `obstacles` 真值依赖）。

基于阶段一实测的关键设计：
1. 平台在 2.2 中 `obstacles=[]`，且场地存在 2~3 辆无编号移动干扰 SUV 与静物交通锥；
2. 沿 `NORMAL_PARKING` + `RESTRICTED_PARKING` 自动生成间距 10.5m 的全覆盖蛇形巡检路线，
   保证场地任意角落的每辆停放车均进入 <=5.5m 清晰贴纸识读半径；
3. 实时运行 `WorldVehicleTracker`（YOLOv8n ONNX + 车顶黄牌正反双翻 PP-OCRv6 + 车门白字 PP-OCRv6 + 视觉碰撞盾）：
   - 遇到移动 NPC SUV 横穿前方自动减速让行；
   - 遇到静止车辆/交通锥阻塞巡检线自动用 `CampusPlanner2D` 局域绕行（顺便获得最佳 4m 侧拍视角！）；
4. 巡检结束后对仍有黄牌但 ID 置信度不足的车辆执行定向补拍，最终按禁停区占用 / 正常区压线 / 区外乱停去重上报 `ParkingResult`。
"""

from __future__ import annotations

import math
import threading
from typing import Any, Sequence

from ..config import VLAConfig
from ..core.bezier_motion import (
    plan_cubic_bezier_npc_dodge,
    plan_cubic_bezier_static_bypass,
    prepend_cubic_bezier_leadin,
)
from ..core.camera_proj import CameraCalibration
from ..core.collision_volume import (
    EgoCollisionVolume,
    ObstacleVolume2D,
    obstacle_volume_from_static_box,
)
from ..core.control_bridge import (
    FrameObservation,
    PlanCmd,
    StaticBox2D,
    VLAControlBridge,
    clamp,
    cumulative_arc_lengths,
    dist,
    resample_polyline,
    wrap_pi,
)
from ..core.ocr_engine import AsyncOCRWorker, OfflineOCREngine
from ..core.planner_2d import CampusPlanner2D
from ..core.traffic_map import DynamicTrafficMap
from ..core.vision_det import YOLOv8ONNXDetector
from ..core.world_tracker import (
    TrackedVehicle,
    WorldVehicleTracker,
    compute_fast_clearance,
    predict_dynamic_npc_risk,
)
from .base_vla_task import (
    BaseVLATask,
    Point2D,
    _round_corners_bezier,
    build_heading_leadout_arc,
    build_perimeter_and_interior_patrol,
    build_serpentine_patrol_path,
    plan_nbv_tsp_tour,
)


class TaskIllegalParking(BaseVLATask):
    """任务 2.2：停车区违规检测（纯视觉蛇形巡检 + 动态绕障 + 定向补拍 + F1 满分投票）。"""

    TASK_NAME = "2.2_illegal_parking"

    def __init__(
        self,
        bridge: VLAControlBridge,
        ocr: OfflineOCREngine,
        detector: YOLOv8ONNXDetector,
        cfg: VLAConfig,
    ) -> None:
        super().__init__(bridge, ocr, detector, cfg)
        self.state = "WARMUP"
        self.traffic_map = DynamicTrafficMap()
        self.tracker = WorldVehicleTracker(
            detector=detector,
            ocr=ocr,
            regions=bridge.regions,
            yaw_sign=cfg.yaw_sign,
            expected_id_prefix=None,  # 完全自适应前缀（B-01 / A-01 / 纯数字均可）
            traffic_map=self.traffic_map,
        )
        self._ego_volume = EgoCollisionVolume.from_config(cfg)
        self.tracker._ego_volume = self._ego_volume
        # 严格保留 437.97 (857.14 检测率) 基线的 0.80m 栅格与 1.70m 防撞膨胀，零主线程卡顿且严禁穿入正常停车区！
        static_nogo = list(bridge.buildings) + [r for r in bridge.regions if r.kind == "NORMAL_PARKING"]
        self.planner = CampusPlanner2D(static_nogo, resolution=0.80, inflate_m=1.70, soft_buffer_m=0.8)

        self._patrol_path: list[Point2D] = []
        self._patrol_s: list[float] = []
        self._patrol_hint: int = 0
        self._interior_wps: list[Point2D] = []
        self._interior_done: bool = False
        self._interior_elapsed_s: float = 0.0
        self._ring_patrol_elapsed_s: float = 0.0

        # 局部绕障 / 倒车脱困 / 定向补拍子路径
        self._detour_path: list[Point2D] = []
        self._detour_s: list[float] = []
        self._detour_hint: int = 0
        self._detour_rejoin_idx: int = 0
        self._detour_return_state: str = "PATROL_SWEEP"
        self._detour_elapsed_s: float = 0.0
        self._off_track_rejoin_tries: int = 0
        self._unread_crops_dir: Any | None = None
        self._blocked_hold_s: float = 0.0
        self._recover_s: float = 0.0
        self._recover_start_xy: Point2D | None = None
        self._recover_steer_side: float = 1.0
        self._recover_return_state: str = "PATROL_SWEEP"
        self._recover_blocker_xy: Point2D | None = None
        self._last_recover_xy: Point2D | None = None
        self._spot_recover_count: int = 0
        self._zone_recover_anchor: Point2D | None = None
        self._zone_recover_streaks: int = 0
        self._post_recover_grace_s: float = 0.0
        self._closeup_elapsed_s: float = 0.0
        self._closeup_min_dist: float = float("inf")

        self._closeup_queue: list[int] = []
        self._nbv_plan_map: dict[int, tuple[Point2D, Point2D]] = {}
        self._active_closeup_id: int | None = None
        self._closeup_visited: set[int] = set()
        self._closeup_retries: dict[int, int] = {}
        self._closeup_pass_count: int = 0
        self._final_output: Any | None = None
        self._reported_ids: list[str] = []
        self._tracker_lock = threading.Lock()
        # 统一高频两线程架构（消除重复 _safety_det 争核）：
        # 1) _vision_worker：4 路并行无自旋 YOLOv8n (~13~15Hz)，单次推理同步产出全向追踪 + 前/后/转弯内侧安全净距；
        # 2) _recog_worker：无自旋低并发异步 PP-OCRv6 识读回写。
        self._safety_det = None
        self._safety_worker = None
        self._vision_worker = AsyncOCRWorker(self._worker_process_frames, name="vla_22_vision")
        self._recog_worker = AsyncOCRWorker(self._worker_recog, name="vla_22_recog")
        self._track_cycles: int = 0
        self._track_t0: float | None = None
        self._front_clr_m: float = float("inf")
        self._front_clr_tag: str = ""
        self._front_blocker_xy: Point2D | None = None
        self._rear_clr_m: float = float("inf")
        # 无锁不可变快照（由后台线程写、主控制循环零等待读取，根除 CLOSEUP 主线程锁阻塞 600ms 致 ±7m/s² 扣分！）
        self._snap_static_obs: list[StaticBox2D] = []
        self._snap_static_volumes: list[ObstacleVolume2D] = []
        self._snap_static_centers: list[Point2D] = []
        self._snap_unread_centers: list[Point2D] = []
        self._snap_done_ids: set[int] = set()
        self._snap_evicted_ids: set[int] = set()
        self._snap_confirmed_xys: list[Point2D] = []
        self._snap_track_xy: dict[int, Point2D] = {}
        self._snap_track_plaque: dict[int, int] = {}
        self._snap_track_sf: dict[int, int] = {}
        self._snap_track_best_depth: dict[int, float] = {}
        self._snap_pending_ids: list[int] = []
        self._snap_moving_npcs: list[tuple[float, float, float, float, float, int]] = []
        self._known_blockers: list[Point2D] = []
        self._yield_persist_s: float = 0.0
        self._gap_wait_s: float = 0.0
        self._recover_gap_wait_s: float = 0.0
        self._npc_yield_active: bool = False
        self._vo_yield_latch_s: float = 0.0
        self._evade_active_s: float = 0.0
        self._last_bezier_evade_t: float = -99.0
        self._closeup_stuck_s: float = 0.0
        self._closeup_anchor_xy: Point2D | None = None
        self._move_stuck_s: float = 0.0
        self._rear_static_s: float = 0.0
        self._rear_static_ref_m: float = float("inf")
        self._rear_wait_s: float = 0.0
        self._recover_target_back_m: float = 2.8
        self._recover_static_rear: bool = False
        # 阶段一安全外围观察 + 间隙穿越 + 安全内环学习状态（镜像 2.3 三 1072.81 满分架构）
        restricted_regs = [r for r in bridge.regions if r.kind == "RESTRICTED_PARKING"]
        self._primary_restricted: StaticBox2D | None = (
            max(restricted_regs, key=lambda r: r.length * r.width) if restricted_regs else None
        )
        self._using_safe_inner_ring: bool = False
        self._ring_hlhw: tuple[float, float] | None = None
        self._visited_quadrants: set[tuple[int, int]] = set()
        self._entry_path: list[Point2D] = []
        self._entry_s: list[float] = []
        self._entry_hint: int = 0
        self._entry_stage_pt: Point2D | None = None
        self._entry_cross_pt: Point2D | None = None
        self._entry_inward_yaw: float | None = None
        self._entry_hold_s: float = 0.0
        self._entry_wait_s: float = 0.0
        self._safe_exit_path: list[Point2D] = []
        self._safe_exit_s: list[float] = []
        self._safe_exit_hint: int = 0
        self._safe_exit_elapsed_s: float = 0.0

    def close(self) -> None:
        if self._safety_worker is not None:
            self._safety_worker.close()
        self._vision_worker.close()
        self._recog_worker.close()

    def _worker_recog(self, job: dict[str, Any]) -> None:
        self.tracker.run_recognition_jobs(job, lock=self._tracker_lock)
        return None

    def _worker_safety(self, job: dict[str, Any]) -> None:
        f_clr, f_tag, f_blk, r_clr = compute_fast_clearance(
            self._safety_det,
            job["ego_x"],
            job["ego_y"],
            job["ego_yaw"],
            job["frames"],
            job["cams"],
            yaw_sign=self.cfg.yaw_sign,
            want_rear=job["want_rear"],
            wide_turn_corridor=bool(job.get("wide_turn", False)),
            turn_side=job.get("turn_side"),
            steer_signed=float(job.get("steer_signed", 0.0)),
            ego_speed=float(job.get("ego_speed", 0.0)),
        )
        self._front_clr_m = f_clr
        self._front_clr_tag = f_tag
        self._front_blocker_xy = f_blk
        if job["want_rear"]:
            self._rear_clr_m = r_clr
        return None

    def _worker_process_frames(self, job: dict[str, Any]) -> None:
        t_u = job.get("used_time")
        if self._track_t0 is None and t_u is not None:
            self._track_t0 = float(t_u)
        self._track_cycles += 1
        prio_ids = {self._active_closeup_id} if self._active_closeup_id is not None else set()
        # 严格保留 437.97 (857.14 检测率) 基线的快速 4 路 GPU OCR 节奏（不开启阻塞队列的全帧 far_recall），同时向快线程传入实时舵角执行四路视觉曲率避障！
        ocr_b = 4 if (self.ocr is not None and str(getattr(self.ocr, "backend_tag", "")).startswith("GPU:")) else 3
        recog_pkg = self.tracker.update_tracks_fast(
            job["ego_x"],
            job["ego_y"],
            job["ego_yaw"],
            job["frames"],
            job["cams"],
            job["frame_id"],
            run_ocr=job["run_ocr"],
            classify_attributes=False,
            ocr_budget=ocr_b,
            ocr_max_depth=13.5,
            priority_track_ids=prio_ids,
            timestamp=t_u,
            wide_turn_corridor=bool(job.get("wide_turn", False)),
            turn_side=job.get("turn_side"),
            steer_signed=float(job.get("steer_signed", 0.0)),
            ego_speed=float(job.get("ego_speed", 0.0)),
            check_parking_lines=True,
            lock=self._tracker_lock,
        )
        self._front_clr_m = self.tracker.front_min_clearance_m
        self._front_clr_tag = self.tracker.front_clearance_tag
        self._front_blocker_xy = self.tracker.front_blocker_xy
        self._rear_clr_m = self.tracker.rear_min_clearance_m
        with self._tracker_lock:
            self._snap_static_obs = self.tracker.export_static_obstacle_boxes(job["frame_id"])
            self._snap_moving_npcs = self.tracker.snapshot_moving_npcs(
                job["frame_id"],
                current_time=job.get("used_time"),
            )
            # 仅将已确权静止车纳入静物中心表，杜绝刚出现 2 帧的移动 NPC SUV 触发误绕障/倒车！
            self._snap_static_centers = [
                (t.x, t.y)
                for t in self.tracker.tracks
                if t.static_confirmed
                or ((not t.is_moving_npc) and t.seen_frames >= 6 and t.kalman_speed < 0.8 and t.max_disp < 1.5)
            ]
            self._snap_done_ids = {
                t.track_id for t in self.tracker.tracks if self.tracker.is_id_reliably_confirmed(t)
            }
            self._snap_confirmed_xys = [
                (t.x, t.y)
                for t in self.tracker.tracks
                if self.tracker.is_id_reliably_confirmed(t) and t.best_id()[1] >= 1.8
            ]
            # 排除已确权车辆 3.4m 内同车分裂残影，避免已读清车辆拖慢直道巡检速度
            self._snap_unread_centers = [
                (t.x, t.y)
                for t in self.tracker.tracks
                if (not t.is_moving_npc)
                and (not self.tracker.is_id_reliably_confirmed(t))
                and self.tracker.classify_zone_membership(t)["illegal_parking"]
                and (t.has_plaque_hits >= 1 or t.best_depth_m <= 12.0)
                and all(dist(t.x, t.y, cx, cy) > 3.4 for cx, cy in self._snap_confirmed_xys)
            ]
            self._snap_track_xy = {t.track_id: (t.x, t.y) for t in self.tracker.tracks if not t.is_moving_npc}
            self._snap_track_plaque = {t.track_id: t.has_plaque_hits for t in self.tracker.tracks if not t.is_moving_npc}
            self._snap_track_sf = {t.track_id: t.seen_frames for t in self.tracker.tracks if not t.is_moving_npc}
            self._snap_track_best_depth = {t.track_id: t.best_depth_m for t in self.tracker.tracks if not t.is_moving_npc}
            self._snap_pending_ids = [
                t.track_id for t in self.tracker.pending_closeup_targets(job["ego_x"], job["ego_y"])
            ]
        if recog_pkg and (recog_pkg.get("vlm_jobs") or recog_pkg.get("ocr_jobs")):
            if hasattr(self._recog_worker, "submit_merged_recog"):
                self._recog_worker.submit_merged_recog(recog_pkg)
            elif hasattr(self._recog_worker, "submit"):
                self._recog_worker.submit(recog_pkg, replace_pending=True)
        return None

    def _traffic_risk(self, x: float, y: float) -> float:
        return self.traffic_map.combined_risk_at(x, y, self._primary_restricted)

    def _body_traffic_risk(self, x: float, y: float, yaw: float) -> float:
        return self.traffic_map.body_risk_at(x, y, yaw, self._primary_restricted)

    def _update_quadrant_coverage(self, ego_x: float, ego_y: float) -> None:
        """记录自车在主禁停区 4 个象限的近景覆盖进度，防止局部绕障/跳点后遗漏整个南/西象限违停车。"""
        reg = getattr(self, "_primary_restricted", None)
        if reg is None:
            return
        v_quads = getattr(self, "_visited_quadrants", None)
        if v_quads is None:
            v_quads = set()
            self._visited_quadrants = v_quads
        c_i, s_i = math.cos(-reg.yaw_rad), math.sin(-reg.yaw_rad)
        lx = (ego_x - reg.x) * c_i - (ego_y - reg.y) * s_i
        ly = (ego_x - reg.x) * s_i + (ego_y - reg.y) * c_i
        hl_q, hw_q = 0.25 * reg.length, 0.25 * reg.width
        cov_rad = max(11.5, 0.31 * min(reg.length, reg.width))
        for qx, cx_q in ((0, -hl_q), (1, +hl_q)):
            for qy, cy_q in ((0, -hw_q), (1, +hw_q)):
                if math.hypot(lx - cx_q, ly - cy_q) <= cov_rad:
                    v_quads.add((qx, qy))

    def _path_stays_in_apron(
        self,
        pts: Sequence[Point2D],
        *,
        max_apron_m: float = 11.0,
        max_len_m: float | None = None,
    ) -> bool:
        """围裙边界护栏：禁止绕障或补拍路径脱离禁停区外围 >11m 跨全图绕过 NORMAL_PARKING（根除 124845 绕到 y=-11.1 浪费 45s）。"""
        if len(pts) < 2:
            return False
        reg = getattr(self, "_primary_restricted", None)
        if reg is None:
            return True
        arc_l = cumulative_arc_lengths(pts)[-1]
        cap_l = max_len_m if max_len_m is not None else max(48.0, 1.35 * max(reg.length, reg.width))
        if arc_l > cap_l:
            return False
        c_i, s_i = math.cos(-reg.yaw_rad), math.sin(-reg.yaw_rad)
        hl, hw = 0.5 * reg.length, 0.5 * reg.width

        def _out_margin(px: float, py: float) -> float:
            lx = (px - reg.x) * c_i - (py - reg.y) * s_i
            ly = (px - reg.x) * s_i + (py - reg.y) * c_i
            return max(0.0, abs(lx) - hl, abs(ly) - hw)

        allow_out = max(max_apron_m, _out_margin(pts[0][0], pts[0][1]) + 3.5, _out_margin(pts[-1][0], pts[-1][1]) + 3.5)
        for px, py in pts:
            if _out_margin(px, py) > allow_out:
                return False
        return True

    def _build_safe_entry_and_inner_ring(self, ego_x: float, ego_y: float, reg: StaticBox2D) -> bool:
        """为大尺寸禁停区（如 40×40m）构造「正常车位外沿快扫 -> 正对垂直入场待机 -> 间隙快穿 -> 安全内环巡检」全泛化路线。

        100% 通用（基于 reg / NORMAL_PARKING 局部坐标，零硬编码）：
        - 若存在 NORMAL_PARKING，先沿其远离禁停区的外沿 (+3.4m 净空) 高速直扫一遍，兼顾压线违停检测与起步无急弯；
        - 自动选出离当前位置最近且避开 NORMAL_PARKING/建筑物的开阔进场侧，通过 `w_turn -> w_outer(hl+8.4) -> w_st(hl+3.4)`
          让车头在待机点正对垂直指向禁停区中心（偏角 <5°），暂停观察并等待安全间隙后垂直快穿入 `±0.25*min(L,W)` (40×40m 即 `±10.0m`) 安全内环！
        """
        c, s = math.cos(reg.yaw_rad), math.sin(reg.yaw_rad)
        hl, hw = 0.5 * reg.length, 0.5 * reg.width

        def _to_world(lx: float, ly: float) -> Point2D:
            return (reg.x + lx * c - ly * s, reg.y + lx * s + ly * c)

        def _to_local(wx: float, wy: float) -> Point2D:
            dx, dy = wx - reg.x, wy - reg.y
            return (dx * c + dy * s, -dx * s + dy * c)

        normal_regs = [r for r in self.bridge.regions if r.kind == "NORMAL_PARKING"]
        buildings = list(getattr(self.bridge, "buildings", []) or [])
        approach_wps: list[Point2D] = [(ego_x, ego_y)]
        cur_pt: Point2D = (ego_x, ego_y)

        # 阶段 1A-0：若起步附近存在 NORMAL_PARKING，先沿其远离禁停区的外沿顺滑快扫，捕获压线/跨线车且避免起步 90° 急拐！
        near_norm = min(normal_regs, key=lambda nr: dist(ego_x, ego_y, nr.x, nr.y)) if normal_regs else None
        if near_norm is not None and dist(ego_x, ego_y, near_norm.x, near_norm.y) <= max(55.0, 0.85 * max(reg.length, reg.width) + 20.0):
            # 对齐 NORMAL_PARKING 长轴 (u) 与短轴 (v)，完全兼容任意旋转角度与长宽比
            if near_norm.length >= near_norm.width:
                long_yaw = near_norm.yaw_rad
                long_half, short_half = 0.5 * near_norm.length, 0.5 * near_norm.width
            else:
                long_yaw = near_norm.yaw_rad + 0.5 * math.pi
                long_half, short_half = 0.5 * near_norm.width, 0.5 * near_norm.length
            cn, sn = math.cos(long_yaw), math.sin(long_yaw)

            def _nr_to_world(lu: float, lv: float) -> Point2D:
                return (near_norm.x + lu * cn - lv * sn, near_norm.y + lu * sn + lv * cn)

            def _nr_to_local(wx: float, wy: float) -> Point2D:
                dx, dy = wx - near_norm.x, wy - near_norm.y
                return (dx * cn + dy * sn, -dx * sn + dy * cn)

            _, reg_nv = _nr_to_local(reg.x, reg.y)
            ego_nu, _ = _nr_to_local(ego_x, ego_y)
            out_sgn = -1.0 if reg_nv >= 0.0 else +1.0
            lat_v = out_sgn * (short_half + 3.4)
            u_near_sgn = -1.0 if ego_nu <= 0.0 else +1.0
            p_n1 = _nr_to_world(u_near_sgn * (long_half + 2.5), lat_v)
            p_n2 = _nr_to_world(-u_near_sgn * (long_half + 3.5), lat_v)
            if not any(dist(p_n2[0], p_n2[1], b.x, b.y) < 0.5 * max(b.length, b.width) + 2.5 for b in buildings):
                approach_wps.extend([p_n1, p_n2])
                cur_pt = p_n2

        cur_lx, cur_ly = _to_local(cur_pt[0], cur_pt[1])
        # 评估 4 个外侧（-X, +X, -Y, +Y）中离当前末端最近且不被 NORMAL_PARKING/建筑物阻挡的安全进场侧
        cand_sides: list[tuple[str, float, float, float, float]] = [
            ("-X", -(hl + 3.4), 0.0, -(hl - 2.0), 0.0),
            ("+X", +(hl + 3.4), 0.0, +(hl - 2.0), 0.0),
            ("-Y", 0.0, -(hw + 3.4), 0.0, -(hw - 2.0)),
            ("+Y", 0.0, +(hw + 3.4), 0.0, +(hw - 2.0)),
        ]
        best_side = None
        best_cost = 1e9
        for name, st_lx, st_ly, cr_lx, cr_ly in cand_sides:
            w_st = _to_world(st_lx, st_ly)
            w_cr = _to_world(cr_lx, cr_ly)
            out_lx = (-(hl + 8.4) if name == "-X" else (+(hl + 8.4) if name == "+X" else 0.0))
            out_ly = (-(hw + 8.4) if name == "-Y" else (+(hw + 8.4) if name == "+Y" else 0.0))
            w_out = _to_world(out_lx, out_ly)
            nr_pen = 0.0
            for nr in normal_regs:
                if dist(w_st[0], w_st[1], nr.x, nr.y) < 0.5 * max(nr.length, nr.width) + 6.0:
                    if abs(_to_local(nr.x, nr.y)[1] - st_ly) < 10.0 and name in ("-Y", "+Y"):
                        nr_pen += 80.0
                    if abs(_to_local(nr.x, nr.y)[0] - st_lx) < 10.0 and name in ("-X", "+X"):
                        nr_pen += 80.0
            b_pen = 0.0
            for b in buildings:
                br = 0.5 * max(b.length, b.width) + 2.5
                if dist(w_st[0], w_st[1], b.x, b.y) < br or dist(w_out[0], w_out[1], b.x, b.y) < br:
                    b_pen += 120.0
            cost = dist(cur_pt[0], cur_pt[1], w_st[0], w_st[1]) + nr_pen + b_pen
            if cost < best_cost:
                best_cost = cost
                best_side = (name, st_lx, st_ly, cr_lx, cr_ly, w_st, w_cr, w_out)
        if best_side is None:
            return False

        side_name, st_lx, st_ly, cr_lx, cr_ly, w_st, w_cr, w_out = best_side
        # 构造正对垂直对准末段（w_turn -> w_out -> w_st，末段 5.0m 沿法向直对禁停区中心，确保抵达待机点偏角 <5°！）
        if side_name in ("-X", "+X"):
            apron_lx = -(hl + 8.4) if side_name == "-X" else +(hl + 8.4)
            sgn_y = -1.0 if cur_ly < 0.0 else +1.0
            lead_ly = max(-hw - 6.0, min(hw + 6.0, cur_ly + 8.0 * (-sgn_y)))
            turn_ly = 6.5 * sgn_y
            if abs(cur_ly) > 9.0:
                approach_wps.append(_to_world(apron_lx, lead_ly))
            if abs(lead_ly - turn_ly) >= 2.0 or abs(cur_ly) <= 9.0:
                approach_wps.append(_to_world(apron_lx, turn_ly))
            approach_wps.extend([w_out, w_st])
        else:
            apron_ly = -(hw + 8.4) if side_name == "-Y" else +(hw + 8.4)
            sgn_x = -1.0 if cur_lx < 0.0 else +1.0
            lead_lx = max(-hl - 6.0, min(hl + 6.0, cur_lx + 8.0 * (-sgn_x)))
            turn_lx = 6.5 * sgn_x
            if abs(cur_lx) > 9.0:
                approach_wps.append(_to_world(lead_lx, apron_ly))
            if abs(lead_lx - turn_lx) >= 2.0 or abs(cur_lx) <= 9.0:
                approach_wps.append(_to_world(turn_lx, apron_ly))
            approach_wps.extend([w_out, w_st])

        self._entry_path = resample_polyline(_round_corners_bezier(approach_wps, max_cut_m=3.2), step=0.6)
        self._entry_s = cumulative_arc_lengths(self._entry_path)
        self._entry_hint = 0
        self._entry_stage_pt = w_st
        self._entry_cross_pt = w_cr
        self._entry_inward_yaw = math.atan2(w_cr[1] - w_st[1], w_cr[0] - w_st[0])
        self._entry_hold_s = 0.0
        self._entry_wait_s = 0.0

        # 全尺度光学内缩：40×40m 保持已验证 ±10.0m；80×80m 自动外展至 ±27.5m（仍距外沿内缩 12.5m、外圈车 6~10m 黄金识读窗！）
        inset_l = min(12.5, max(8.0, 0.25 * reg.length))
        inset_w = min(12.5, max(8.0, 0.25 * reg.width))
        hl_in = max(7.2, min(hl - 6.0, hl - inset_l))
        hw_in = max(7.2, min(hw - 6.0, hw - inset_w))
        if side_name == "-X":
            ring_wps = [
                w_st,
                _to_world(-hl_in, 0.0),
                _to_world(-hl_in + 3.8, -hw_in),
                _to_world(+hl_in, -hw_in),
                _to_world(+hl_in, +hw_in),
                _to_world(-hl_in, +hw_in),
                _to_world(-hl_in, -hw_in + 1.2),
            ]
        elif side_name == "+X":
            ring_wps = [
                w_st,
                _to_world(+hl_in, 0.0),
                _to_world(+hl_in - 3.8, +hw_in),
                _to_world(-hl_in, +hw_in),
                _to_world(-hl_in, -hw_in),
                _to_world(+hl_in, -hw_in),
                _to_world(+hl_in, +hw_in - 1.2),
            ]
        elif side_name == "-Y":
            ring_wps = [
                w_st,
                _to_world(0.0, -hw_in),
                _to_world(+hl_in, -hw_in + 3.8),
                _to_world(+hl_in, +hw_in),
                _to_world(-hl_in, +hw_in),
                _to_world(-hl_in, -hw_in),
                _to_world(+hl_in - 1.2, -hw_in),
            ]
        else:
            ring_wps = [
                w_st,
                _to_world(0.0, +hw_in),
                _to_world(-hl_in, +hw_in - 3.8),
                _to_world(-hl_in, -hw_in),
                _to_world(+hl_in, -hw_in),
                _to_world(+hl_in, +hw_in),
                _to_world(-hl_in + 1.2, +hw_in),
            ]
        self._patrol_path = resample_polyline(_round_corners_bezier(ring_wps, max_cut_m=4.0), step=0.7)
        self._patrol_s = cumulative_arc_lengths(self._patrol_path)
        self._patrol_hint = 0
        # 40~50m 场地单环即可覆盖全区；>=60m 超大场地（hl_in/hw_in > 13.5m）保留中心穿行查漏以防中心腹地盲区
        self._interior_done = (min(hl_in, hw_in) <= 13.5)
        self._using_safe_inner_ring = True
        self._ring_hlhw = (hl_in, hw_in)
        print(
            f"[2.2 SAFE-RECON] 大禁停区两阶段安全巡检：待机观察点=({w_st[0]:.1f},{w_st[1]:.1f}) "
            f"内环半径=±({hl_in:.1f},{hw_in:.1f})m 总长={self._patrol_s[-1]:.1f}m",
            flush=True,
        )
        return True

    def _build_static_outer_perimeter_from_stage(self, ego_x: float, ego_y: float, reg: StaticBox2D) -> None:
        """2.2(二) 等大尺寸静态禁停区：外侧待机确认零移动 NPC 后，切回无车无障碍外围黄金走廊（复刻 153523.log 1000 满分路线，绝不扎进 ±10m 腹地车堆死锁！）。"""
        c, s = math.cos(reg.yaw_rad), math.sin(reg.yaw_rad)
        hl, hw = 0.5 * reg.length, 0.5 * reg.width
        inset_p = min(4.2, max(2.0, 0.088 * min(reg.length, reg.width)))
        hl_p = max(7.5, hl - inset_p)
        hw_p = max(7.5, hw - inset_p)

        def _to_w(lx: float, ly: float) -> Point2D:
            return (reg.x + lx * c - ly * s, reg.y + lx * s + ly * c)

        dx_e, dy_e = ego_x - reg.x, ego_y - reg.y
        elx = dx_e * c + dy_e * s
        ely = -dx_e * s + dy_e * c
        if abs(elx) >= abs(ely):
            sx = +1.0 if elx >= 0.0 else -1.0
            entry_pt = _to_w(sx * hl_p, max(-hw_p * 0.65, min(hw_p * 0.65, ely)))
            if sx > 0:
                loop_local = [(+hl_p, +hw_p), (-hl_p, +hw_p), (-hl_p, -hw_p), (+hl_p, -hw_p), (+hl_p, +hw_p * 0.45)]
            else:
                loop_local = [(-hl_p, -hw_p), (+hl_p, -hw_p), (+hl_p, +hw_p), (-hl_p, +hw_p), (-hl_p, -hw_p * 0.45)]
        else:
            sy = +1.0 if ely >= 0.0 else -1.0
            entry_pt = _to_w(max(-hl_p * 0.65, min(hl_p * 0.65, elx)), sy * hw_p)
            if sy > 0:
                loop_local = [(-hl_p, +hw_p), (-hl_p, -hw_p), (+hl_p, -hw_p), (+hl_p, +hw_p), (-hl_p * 0.45, +hw_p)]
            else:
                loop_local = [(+hl_p, -hw_p), (+hl_p, +hw_p), (-hl_p, +hw_p), (-hl_p, -hw_p), (+hl_p * 0.45, -hw_p)]

        wps_out = [(ego_x, ego_y), entry_pt, *[_to_w(lx, ly) for lx, ly in loop_local]]
        self._patrol_path = resample_polyline(_round_corners_bezier(wps_out, max_cut_m=4.0), step=0.7)
        self._patrol_s = cumulative_arc_lengths(self._patrol_path)
        self._patrol_hint = 0
        self._using_safe_inner_ring = False
        self._interior_done = False
        print(
            f"[2.2 STATIC-OUTER] 待机确认无移动 NPC -> 启用无障碍外围黄金巡检环 ±({hl_p:.1f},{hw_p:.1f})m 总长={self._patrol_s[-1]:.1f}m",
            flush=True,
        )

    def _enter_safe_exit_or_stop(self, obs: FrameObservation) -> None:
        """上报停车前确保自车不在已学 NPC 车道内（若处于高风险车道则先平滑移入无 NPC 内侧安全区再刹停）。"""
        if self.traffic_map.has_dynamic_traffic and self._traffic_risk(obs.ego.x, obs.ego.y) >= 0.25 and self._primary_restricted is not None:
            reg = self._primary_restricted
            ang = math.atan2(reg.y - obs.ego.y, reg.x - obs.ego.x)
            best_pt: Point2D | None = None
            for d_step in (5.0, 6.8, 8.5):
                for a_off in (0.0, 0.45, -0.45, 0.9, -0.9):
                    cand = (obs.ego.x + math.cos(ang + a_off) * d_step, obs.ego.y + math.sin(ang + a_off) * d_step)
                    if self._traffic_risk(cand[0], cand[1]) < 0.15 and all(dist(cand[0], cand[1], b.x, b.y) >= 3.8 for b in self._snap_static_obs):
                        best_pt = cand
                        break
                if best_pt is not None:
                    break
            if best_pt is not None:
                res = self.planner.plan(
                    (obs.ego.x, obs.ego.y),
                    best_pt,
                    extra_obstacles=list(self._snap_static_obs),
                    resample_step=0.6,
                    soft_cost_fn=self._traffic_risk,
                )
                if res.ok and len(res.points) >= 2:
                    self._safe_exit_path = resample_polyline(_round_corners_bezier(res.points, max_cut_m=2.6), step=0.6)
                    self._safe_exit_s = cumulative_arc_lengths(self._safe_exit_path)
                    self._safe_exit_hint = 0
                    self._safe_exit_elapsed_s = 0.0
                    self.state = "EXIT_TO_SAFE_STOP"
                    print(f"[2.2 SAFE-STOP] 驶离 NPC 走廊至无车安全停车位 ({best_pt[0]:.1f},{best_pt[1]:.1f})", flush=True)
                    return
        self.state = "PRE_REPORT_STOP"

    def _plan_interior_sweep(self, obs: FrameObservation, frame_id: int) -> bool:
        """阶段二：利用阶段一外围环扫已建图的全部静物车辆/水马，择优挑选最宽敞且覆盖最多未读车辆的内部走廊（零倒车拉锯）。"""
        dyn_obs = list(self._snap_static_obs)
        unread_pts = list(self._snap_unread_centers)
        restricted = [r for r in self.bridge.regions if r.kind == "RESTRICTED_PARKING" and min(r.length, r.width) >= 18.0]
        if restricted:
            best_chain: list[Point2D] | None = None
            best_score = -1e9
            for reg in restricted[:1]:
                c, s = math.cos(reg.yaw_rad), math.sin(reg.yaw_rad)
                hl = 0.5 * reg.length + 0.5
                hw = 0.5 * reg.width - 2.5

                def _w(lx: float, ly: float) -> Point2D:
                    return (reg.x + lx * c - ly * s, reg.y + lx * s + ly * c)

                cand_lanes: list[tuple[Point2D, Point2D]] = []
                for frac in (0.0, -0.42, +0.42, -0.72, +0.72):
                    ly = frac * hw
                    p_e, p_w = _w(+hl, ly), _w(-hl, ly)
                    if dist(obs.ego.x, obs.ego.y, p_e[0], p_e[1]) <= dist(obs.ego.x, obs.ego.y, p_w[0], p_w[1]):
                        cand_lanes.append((p_e, p_w))
                    else:
                        cand_lanes.append((p_w, p_e))
                for frac in (0.0, -0.45, +0.45):
                    lx = frac * hl
                    p_s, p_n = _w(lx, -hw), _w(lx, +hw)
                    if dist(obs.ego.x, obs.ego.y, p_s[0], p_s[1]) <= dist(obs.ego.x, obs.ego.y, p_n[0], p_n[1]):
                        cand_lanes.append((p_s, p_n))
                    else:
                        cand_lanes.append((p_n, p_s))

                normal_regs = [r for r in self.bridge.regions if r.kind == "NORMAL_PARKING"]
                for box_sz in (3.8, 3.0):
                    plan_obs = [
                        StaticBox2D(
                            id=b.id, name=b.name, kind=b.kind, x=b.x, y=b.y, z=b.z,
                            yaw_rad=b.yaw_rad, length=box_sz, width=box_sz,
                        )
                        if b.kind == "VIS_CAR"
                        else b
                        for b in dyn_obs
                    ]
                    for p_in, p_out in cand_lanes:
                        if any(dist(p_in[0], p_in[1], b.x, b.y) < 3.5 for b in dyn_obs):
                            continue
                        if any(dist(p_out[0], p_out[1], b.x, b.y) < 3.5 for b in dyn_obs):
                            continue
                        if any(abs(p_in[1] - nr.y) < 0.5 * nr.width + 6.0 and abs(p_in[0] - nr.x) <= 0.5 * nr.length + 3.0 for nr in normal_regs):
                            continue
                        t_risk_in = self._traffic_risk if self.traffic_map.has_dynamic_traffic else None
                        r1 = self.planner.plan(
                            (obs.ego.x, obs.ego.y),
                            p_in,
                            extra_obstacles=plan_obs,
                            resample_step=0.7,
                            soft_cost_fn=t_risk_in,
                            soft_cost_weight=6.0,
                        )
                        if not (r1.ok and len(r1.points) >= 2):
                            continue
                        r2 = self.planner.plan(
                            r1.points[-1],
                            p_out,
                            extra_obstacles=plan_obs,
                            resample_step=0.7,
                            soft_cost_fn=t_risk_in,
                            soft_cost_weight=6.0,
                        )
                        if not (r2.ok and len(r2.points) >= 2):
                            continue
                        pts = [*r1.points, *r2.points[1:]]
                        min_clr = min((min(dist(p[0], p[1], b.x, b.y) for b in dyn_obs) for p in pts), default=12.0)
                        unread_cov = sum(
                            1 for ux, uy in unread_pts if any(dist(p[0], p[1], ux, uy) <= 7.5 for p in pts)
                        )
                        core_d = min(dist(p[0], p[1], reg.x, reg.y) for p in pts)
                        tot_l = cumulative_arc_lengths(pts)[-1]
                        init_ang = math.atan2(pts[min(4, len(pts) - 1)][1] - obs.ego.y, pts[min(4, len(pts) - 1)][0] - obs.ego.x)
                        head_pen = 26.0 if abs(wrap_pi(init_ang - obs.ego.yaw)) > math.radians(100.0) else 0.0
                        score = unread_cov * 12.0 + min(min_clr, 6.0) * 3.0 - 0.16 * core_d - 0.08 * tot_l - head_pen
                        if score > best_score:
                            best_score = score
                            best_chain = pts
                    if best_chain is not None:
                        break
            if best_chain is not None and len(best_chain) >= 4:
                self._patrol_path = resample_polyline(_round_corners_bezier(best_chain, max_cut_m=4.0), step=0.7)
                self._patrol_s = cumulative_arc_lengths(self._patrol_path)
                self._patrol_hint = 0
                self._interior_elapsed_s = 0.0
                print(
                    f"[2.2 INTERIOR] 择优规划无碰撞宽净距内部穿行（障碍={len(dyn_obs)} 未读={len(unread_pts)}）：总长={self._patrol_s[-1]:.1f}m score={best_score:.2f}",
                    flush=True,
                )
                return True

        if not self._interior_wps:
            return False
        chain: list[Point2D] = [(obs.ego.x, obs.ego.y)]
        cur = (obs.ego.x, obs.ego.y)
        for wp in self._interior_wps:
            cand_wp = wp
            if any(dist(wp[0], wp[1], b.x, b.y) < 3.4 for b in dyn_obs):
                for dy_off in (4.2, -4.2, 6.0, -6.0):
                    alt = (wp[0], wp[1] + dy_off)
                    if all(dist(alt[0], alt[1], b.x, b.y) >= 3.4 for b in dyn_obs):
                        cand_wp = alt
                        break
            res = self.planner.plan(cur, cand_wp, extra_obstacles=dyn_obs, resample_step=0.7)
            if res.ok and len(res.points) >= 2:
                chain.extend(res.points[1:])
                cur = res.points[-1]
        if len(chain) < 4:
            return False
        self._patrol_path = resample_polyline(chain, step=0.7)
        self._patrol_s = cumulative_arc_lengths(self._patrol_path)
        self._patrol_hint = 0
        print(
            f"[2.2 INTERIOR] 基于 {len(dyn_obs)} 个已建图静物障碍规划无碰撞内部穿行：总长={self._patrol_s[-1]:.1f}m",
            flush=True,
        )
        return True

    def _try_local_lateral_detour(
        self,
        obs: FrameObservation,
        target_idx: int,
        dyn_obs: Sequence[StaticBox2D],
        blk: Point2D | None,
    ) -> bool:
        """安全内环/巡检遇静物车或水马时，优先生成 2.4~4.6m 正弦局部横向滑移（动态场景优先向内侧避开外围 NPC 车道），免除整车倒车。"""
        if not self._patrol_path:
            return False
        i0 = min(self._patrol_hint, len(self._patrol_path) - 1)
        i1 = min(len(self._patrol_path) - 1, max(i0 + 6, target_idx))
        base = self._patrol_path[i0 : i1 + 1]
        if len(base) < 8:
            return False
        s_arr = cumulative_arc_lengths(base)
        total = max(1e-3, s_arr[-1])
        normals: list[Point2D] = []
        for k in range(len(base)):
            a = base[max(0, k - 1)]
            b = base[min(len(base) - 1, k + 1)]
            tx, ty = b[0] - a[0], b[1] - a[1]
            n = math.hypot(tx, ty)
            normals.append((-ty / n, tx / n) if n > 1e-6 else (0.0, 0.0))
        zone = self._primary_restricted
        out_sign = 1.0
        if zone is not None:
            mid = base[len(base) // 2]
            nm = normals[len(base) // 2]
            out_sign = 1.0 if (nm[0] * (mid[0] - zone.x) + nm[1] * (mid[1] - zone.y)) >= 0.0 else -1.0
        hz_like = ("cone" in self._front_clr_tag) or ("barrier" in self._front_clr_tag)
        use_traffic = self.traffic_map.has_dynamic_traffic
        # 优先使用 G¹ 航向对齐的双段三次贝塞尔 S 形横向绕障曲线（起点切线严格对齐当前 ego.yaw，消除正弦折线切入急打轮与近距误拒！）
        bez_bypass = plan_cubic_bezier_static_bypass(
            (obs.ego.x, obs.ego.y),
            obs.ego.yaw,
            self._patrol_path,
            i0,
            i1,
            dyn_obs,
            blk,
            prefer_inward_zone=(zone if (self._using_safe_inner_ring or use_traffic) else None),
            traffic_risk_fn=(self._traffic_risk if use_traffic else None),
            is_hazard=hz_like,
        )
        if bez_bypass is not None and len(bez_bypass) >= 4:
            self._detour_path = bez_bypass
            self._detour_s = cumulative_arc_lengths(bez_bypass)
            self._detour_hint = 0
            self._detour_rejoin_idx = i1
            self._detour_return_state = "PATROL_SWEEP"
            self._detour_elapsed_s = 0.0
            print(f"[2.2 BEZIER-BYPASS] 双段三次贝塞尔平滑横向绕障 -> 汇入点#{i1} (长={self._detour_s[-1]:.1f}m)", flush=True)
            return True

        def _valid(path: list[Point2D]) -> bool:
            for px, py in path:
                for b in dyn_obs:
                    thr = 3.6 if b.kind == "VIS_CAR" else 2.8
                    if dist(px, py, b.x, b.y) < thr:
                        return False
                if blk is not None and dist(px, py, blk[0], blk[1]) < (2.8 if hz_like else 3.6):
                    return False
                if use_traffic and self._traffic_risk(px, py) >= 0.45:
                    return False
            return True

        # 安全内环或动态场景优先向内侧 (-out_sign) 滑移，绝不向外挤入外围 NPC 环道！
        sgn_order = (-out_sign, out_sign) if (self._using_safe_inner_ring or use_traffic) else (out_sign, -out_sign)
        for mag in (2.4, 3.2, 4.0, 4.6):
            for sgn in sgn_order:
                cand: list[Point2D] = []
                for k, (px, py) in enumerate(base):
                    w_k = math.sin(math.pi * (s_arr[k] / total))
                    cand.append((px + normals[k][0] * sgn * mag * w_k, py + normals[k][1] * sgn * mag * w_k))
                cand[0] = (obs.ego.x, obs.ego.y)
                if _valid(cand[2:]):
                    self._detour_path = resample_polyline(_round_corners_bezier(cand, max_cut_m=2.6), step=0.6)
                    self._detour_s = cumulative_arc_lengths(self._detour_path)
                    self._detour_hint = 0
                    self._detour_rejoin_idx = i1
                    self._detour_return_state = "PATROL_SWEEP"
                    self._detour_elapsed_s = 0.0
                    print(
                        f"[2.2 DETOUR-LOCAL] 局部横向避让 {sgn * mag:+.1f}m ({'外侧' if sgn == out_sign else '内侧'}) -> 汇入点#{i1}",
                        flush=True,
                    )
                    return True
        return False

    def _plan_detour_around_front(
        self,
        obs: FrameObservation,
        frame_id: int,
        *,
        extra_blocker_xy: Point2D | None = None,
        rejoin_ahead_m: float = 12.5,
    ) -> bool:
        """当前视被静止车辆/交通锥堵住时，优先局部横向滑移，次选 A* 动态绕行；末段临近终点时直接返回 False 防止死循环！"""
        if not self._patrol_path:
            return False
        cur_s = self._patrol_s[min(self._patrol_hint, len(self._patrol_s) - 1)]
        target_idx = len(self._patrol_path) - 1
        for idx in range(self._patrol_hint, len(self._patrol_path)):
            if self._patrol_s[idx] - cur_s >= rejoin_ahead_m:
                target_idx = idx
                break
        target_pt = self._patrol_path[target_idx]
        # 巡检末段死锁破除：若汇入点已抵末端 3 点且距终点 <=8.5m，不再原地 DETOUR<->RECOVER 循环，直接转入 CLOSEUP！
        if target_idx >= len(self._patrol_path) - 3 and dist(obs.ego.x, obs.ego.y, target_pt[0], target_pt[1]) <= 8.5:
            return False

        dyn_obs = list(self._snap_static_obs)
        for bi, (kbx, kby) in enumerate(self._known_blockers):
            dyn_obs.append(
                StaticBox2D(
                    id=f"vis_det_kb_{bi}", name=f"det_kb_{bi}", kind="VIS_CAR",
                    x=kbx, y=kby, z=0.0, yaw_rad=0.0, length=5.2, width=5.2,
                )
            )
        blk = extra_blocker_xy or self._front_blocker_xy
        if blk is not None:
            dyn_obs.append(
                StaticBox2D(
                    id="vis_front_blocker",
                    name="front_blocker",
                    kind="VIS_CAR",
                    x=blk[0],
                    y=blk[1],
                    z=0.0,
                    yaw_rad=0.0,
                    length=4.8,
                    width=4.8,
                )
            )

        if self._try_local_lateral_detour(obs, target_idx, dyn_obs, blk):
            return True

        t_cost_fn = self._traffic_risk if self.traffic_map.has_dynamic_traffic else None
        res = self.planner.plan((obs.ego.x, obs.ego.y), target_pt, extra_obstacles=dyn_obs, resample_step=0.6, soft_cost_fn=t_cost_fn)
        if not res.ok or len(res.points) < 2:
            # 尝试更远的汇入点（如障碍正好停在 12.5m 汇入点上）
            for extra_m in (18.0, 24.0):
                t_idx2 = len(self._patrol_path) - 1
                for idx in range(self._patrol_hint, len(self._patrol_path)):
                    if self._patrol_s[idx] - cur_s >= extra_m:
                        t_idx2 = idx
                        break
                res = self.planner.plan((obs.ego.x, obs.ego.y), self._patrol_path[t_idx2], extra_obstacles=dyn_obs, resample_step=0.6, soft_cost_fn=t_cost_fn)
                if res.ok and len(res.points) >= 2:
                    target_idx = t_idx2
                    target_pt = self._patrol_path[target_idx]
                    break
        if not res.ok or len(res.points) < 2:
            return False
        sm_det = _round_corners_bezier(res.points, max_cut_m=3.4, obstacles=dyn_obs)
        sm_det = prepend_cubic_bezier_leadin((obs.ego.x, obs.ego.y), obs.ego.yaw, sm_det, obstacles=dyn_obs)
        self._detour_path = resample_polyline(sm_det, step=0.6)
        self._detour_s = cumulative_arc_lengths(self._detour_path)
        self._detour_hint = 0
        self._detour_rejoin_idx = target_idx
        self._detour_return_state = "PATROL_SWEEP"
        self._detour_elapsed_s = 0.0
        print(f"[2.2 DETOUR] 动态绕行前方静物障碍 -> 汇入点#{target_idx}=({target_pt[0]:.1f},{target_pt[1]:.1f})", flush=True)
        return True

    def _plan_closeup_for_xy(
        self,
        obs: FrameObservation,
        tid: int,
        tx: float,
        ty: float,
        *,
        extra_blocker_xy: Point2D | None = None,
        flip_side: bool = False,
    ) -> bool:
        """优先采用 NBV+TSP 预选的高净空侧拍位，辅以 4 方位开阔侧掠过补拍（全程无锁零阻塞）。"""
        ang = math.atan2(obs.ego.y - ty, obs.ego.x - tx) + (math.pi if flip_side else 0.0)
        # 对非当前补拍目标的其他车辆保持 4.3m 防撞膨胀（对齐 vis_stop 净距，杜绝补拍途中贴脸刹停！），仅对目标车自身放宽至 3.4m
        dyn_obs = [
            StaticBox2D(
                id=b.id, name=b.name, kind=b.kind, x=b.x, y=b.y, z=b.z,
                yaw_rad=b.yaw_rad,
                length=(3.4 if dist(b.x, b.y, tx, ty) <= 2.2 else 4.3),
                width=(3.4 if dist(b.x, b.y, tx, ty) <= 2.2 else 4.3),
            )
            if b.kind == "VIS_CAR"
            else b
            for b in self._snap_static_obs
        ]
        # 持久化注入历史静物阻挡点（排除当前补拍目标自身），彻底杜绝跨目标后反复撞进同一遮挡车死角！
        kb_sz = 7.0 if int(getattr(self, "_spot_recover_count", 0)) >= 2 else 5.8
        for bi, (kbx, kby) in enumerate(getattr(self, "_known_blockers", ())):
            if dist(kbx, kby, tx, ty) > 2.4:
                dyn_obs.append(
                    StaticBox2D(
                        id=f"vis_kb_{bi}", name=f"kb_{bi}", kind="VIS_CAR",
                        x=kbx, y=kby, z=0.0, yaw_rad=0.0, length=kb_sz, width=kb_sz,
                    )
                )
        if extra_blocker_xy is not None and dist(extra_blocker_xy[0], extra_blocker_xy[1], tx, ty) > 2.2:
            dyn_obs.append(
                StaticBox2D(
                    id="vis_closeup_blk", name="closeup_blk", kind="VIS_CAR",
                    x=extra_blocker_xy[0], y=extra_blocker_xy[1], z=0.0, yaw_rad=0.0, length=6.2, width=6.2,
                )
            )
        cand_pairs: list[tuple[Point2D, Point2D, float, bool]] = []
        nbv_pair = self._nbv_plan_map.get(tid) if not flip_side else None
        if nbv_pair is not None:
            cand_pairs.append((nbv_pair[0], nbv_pair[1], 4.6, False))
        for a_off, p_off, rad in ((+0.50, -0.80, 4.0), (-0.50, +0.80, 4.0), (+0.55, -0.85, 4.7), (-0.55, +0.85, 4.7), (+1.35, -0.35, 5.2), (-1.35, +0.35, 5.2)):
            cand_pairs.append(
                (
                    (tx + math.cos(ang + a_off) * rad, ty + math.sin(ang + a_off) * rad),
                    (tx + math.cos(ang + p_off) * rad, ty + math.sin(ang + p_off) * rad),
                    rad,
                    False,
                )
            )
        t_cost_fn = self._traffic_risk if self.traffic_map.has_dynamic_traffic else None
        if self._primary_restricted is not None and self.traffic_map.has_dynamic_traffic:
            reg0 = self._primary_restricted
            c_i, s_i = math.cos(-reg0.yaw_rad), math.sin(-reg0.yaw_rad)
            c_w, s_w = math.cos(reg0.yaw_rad), math.sin(reg0.yaw_rad)
            lx_t = (tx - reg0.x) * c_i - (ty - reg0.y) * s_i
            ly_t = (tx - reg0.x) * s_i + (ty - reg0.y) * c_i
            if abs(lx_t) >= abs(ly_t):
                sx_f = 1.0 if lx_t >= 0.0 else -1.0
                n_in_l = (-sx_f, 0.0)
                t_cw_l = (0.0, -sx_f)
            else:
                sy_f = 1.0 if ly_t >= 0.0 else -1.0
                n_in_l = (0.0, -sy_f)
                t_cw_l = (sy_f, 0.0)
            n_in_w = (n_in_l[0] * c_w - n_in_l[1] * s_w, n_in_l[0] * s_w + n_in_l[1] * c_w)
            t_cw_w = (t_cw_l[0] * c_w - t_cw_l[1] * s_w, t_cw_l[0] * s_w + t_cw_l[1] * c_w)
            t_ccw_w = (-t_cw_w[0], -t_cw_w[1])
            flow_sense = self.traffic_map.estimate_npc_flow_sense(reg0)
            pref_t = t_ccw_w if flow_sense > 0 else t_cw_w
            alt_t = t_cw_w if flow_sense > 0 else t_ccw_w
            t_order = (alt_t, pref_t) if flip_side else (pref_t, alt_t)
            axes_t = self.traffic_map.estimate_npc_ring_axes(reg0) if self.traffic_map.has_ring_topology(reg0) else None
            r_npc_face = (axes_t[0] if abs(lx_t) >= abs(ly_t) else axes_t[1]) if axes_t is not None else self.traffic_map.estimate_npc_ring_radius(reg0)
            r_tgt = abs(lx_t) if abs(lx_t) >= abs(ly_t) else abs(ly_t)
            tan_pairs: list[tuple[Point2D, Point2D, float, bool]] = []
            for d_st in (3.7, 4.1, 4.4):
                d_eff = max(3.45, min(d_st, r_tgt - (r_npc_face + 2.25))) if (r_npc_face is not None and r_tgt >= r_npc_face + 3.2) else d_st
                p_mid = (tx + n_in_w[0] * d_eff, ty + n_in_w[1] * d_eff)
                for tv in t_order:
                    fallback_tan: tuple[Point2D, Point2D, float, bool] | None = None
                    added_tan = False
                    for pre_l, post_l in ((5.4, 3.8), (4.2, 3.2), (3.2, 2.5)):
                        pa = (p_mid[0] - tv[0] * pre_l, p_mid[1] - tv[1] * pre_l)
                        pp = (p_mid[0] + tv[0] * post_l, p_mid[1] + tv[1] * post_l)
                        fallback_tan = (pa, pp, d_eff, True)
                        if self._traffic_risk(pa[0], pa[1]) >= 0.52 or self._traffic_risk(pp[0], pp[1]) >= 0.52:
                            continue
                        tan_pairs.append((pa, pp, d_eff, True))
                        added_tan = True
                        break
                    if (not added_tan) and fallback_tan is not None:
                        tan_pairs.append(fallback_tan)
            cand_pairs = [*tan_pairs, *cand_pairs]
        if t_cost_fn is not None and len(cand_pairs) > 1:
            def _cand_key(item: tuple[Point2D, Point2D, float, bool]) -> tuple[float, float]:
                pa, pp, _, is_tan = item
                fy = math.atan2(pp[1] - pa[1], pp[0] - pa[0])
                pm_x, pm_y = 0.5 * (pa[0] + pp[0]), 0.5 * (pa[1] + pp[1])
                br = (
                    self._body_traffic_risk(pa[0], pa[1], fy)
                    + self._body_traffic_risk(pm_x, pm_y, fy)
                    + self._body_traffic_risk(pp[0], pp[1], fy)
                )
                tan_b = -0.85 if is_tan else 0.0
                return (round(br + tan_b, 2), dist(obs.ego.x, obs.ego.y, pa[0], pa[1]))

            cand_pairs.sort(key=_cand_key)
        t_weight = 14.0 if self.traffic_map.has_dynamic_traffic else 7.0
        reg_hub = self._primary_restricted
        axes_hub = (
            self.traffic_map.estimate_npc_ring_axes(reg_hub)
            if (reg_hub is not None and self.traffic_map.has_dynamic_traffic and self.traffic_map.has_ring_topology(reg_hub))
            else None
        )
        for p_approach, p_pass, rad, _ in cand_pairs:
            use_hub = False
            p_stage: Point2D | None = None
            if reg_hub is not None and axes_hub is not None and min(axes_hub[0], axes_hub[1]) >= 9.0:
                rl_h, rw_h = axes_hub
                ci_h, si_h = math.cos(-reg_hub.yaw_rad), math.sin(-reg_hub.yaw_rad)
                cw_h, sw_h = math.cos(reg_hub.yaw_rad), math.sin(reg_hub.yaw_rad)
                elx_h = (obs.ego.x - reg_hub.x) * ci_h - (obs.ego.y - reg_hub.y) * si_h
                ely_h = (obs.ego.x - reg_hub.x) * si_h + (obs.ego.y - reg_hub.y) * ci_h
                alx_h = (p_approach[0] - reg_hub.x) * ci_h - (p_approach[1] - reg_hub.y) * si_h
                aly_h = (p_approach[0] - reg_hub.x) * si_h + (p_approach[1] - reg_hub.y) * ci_h
                ego_out_d = (abs(elx_h) - rl_h) if (abs(elx_h) / rl_h >= abs(ely_h) / rw_h) else (abs(ely_h) - rw_h)
                app_out_d = (abs(alx_h) - rl_h) if (abs(alx_h) / rl_h >= abs(aly_h) / rw_h) else (abs(aly_h) - rw_h)
                same_outer_face = (
                    ego_out_d >= 1.8
                    and dist(obs.ego.x, obs.ego.y, p_approach[0], p_approach[1]) <= 24.0
                    and (
                        (abs(elx_h) / rl_h >= abs(ely_h) / rw_h and abs(alx_h) / rl_h >= abs(aly_h) / rw_h and elx_h * alx_h > 0.0)
                        or (abs(ely_h) / rw_h > abs(elx_h) / rl_h and abs(aly_h) / rw_h > abs(alx_h) / rl_h and ely_h * aly_h > 0.0)
                    )
                )
                if app_out_d >= 1.4 and (not same_outer_face):
                    r_safe_l = max(4.8, min(rl_h - 3.3, 0.5 * reg_hub.length - 6.0))
                    r_safe_w = max(4.8, min(rw_h - 3.3, 0.5 * reg_hub.width - 6.0))
                    slx = max(-r_safe_l, min(r_safe_l, alx_h))
                    sly = max(-r_safe_w, min(r_safe_w, aly_h))
                    p_stage = (reg_hub.x + slx * cw_h - sly * sw_h, reg_hub.y + slx * sw_h + sly * cw_h)
                    use_hub = dist(obs.ego.x, obs.ego.y, p_stage[0], p_stage[1]) >= 2.2
            first_goal = p_stage if (use_hub and p_stage is not None) else p_approach
            lead_arc = build_heading_leadout_arc(
                (obs.ego.x, obs.ego.y),
                obs.ego.yaw,
                first_goal,
                dyn_obs,
                traffic_risk_fn=t_cost_fn,
            )
            plan_start = lead_arc[-1] if lead_arc else (obs.ego.x, obs.ego.y)
            if use_hub and p_stage is not None:
                res_a = self.planner.plan(
                    plan_start, p_stage, extra_obstacles=dyn_obs, resample_step=0.6,
                    max_nodes=18000, soft_cost_fn=t_cost_fn, soft_cost_weight=t_weight,
                )
                res_b = (
                    self.planner.plan(
                        p_stage, p_approach, extra_obstacles=dyn_obs, resample_step=0.6,
                        max_nodes=15000, max_goal_snap_m=2.1, soft_cost_fn=t_cost_fn, soft_cost_weight=7.0,
                    )
                    if (res_a.ok and len(res_a.points) >= 2)
                    else None
                )
                if (
                    res_a.ok
                    and res_b is not None
                    and res_b.ok
                    and len(res_b.points) >= 2
                    and dist(res_b.points[-1][0], res_b.points[-1][1], p_approach[0], p_approach[1]) <= 2.2
                ):
                    res_pts = [*lead_arc[:-1], *res_a.points, *res_b.points[1:]] if lead_arc else [*res_a.points, *res_b.points[1:]]
                else:
                    res_fb = self.planner.plan(
                        plan_start, p_approach, extra_obstacles=dyn_obs, resample_step=0.6,
                        max_nodes=15000, max_goal_snap_m=2.1, soft_cost_fn=t_cost_fn, soft_cost_weight=t_weight,
                    )
                    if not (
                        res_fb.ok
                        and len(res_fb.points) >= 2
                        and dist(res_fb.points[-1][0], res_fb.points[-1][1], p_approach[0], p_approach[1]) <= 2.2
                    ):
                        continue
                    res_pts = [*lead_arc[:-1], *res_fb.points] if lead_arc else res_fb.points
            else:
                res = self.planner.plan(
                    plan_start, p_approach, extra_obstacles=dyn_obs, resample_step=0.6,
                    max_nodes=15000, max_goal_snap_m=2.1, soft_cost_fn=t_cost_fn, soft_cost_weight=t_weight,
                )
                if not (
                    res.ok
                    and len(res.points) >= 2
                    and dist(res.points[-1][0], res.points[-1][1], p_approach[0], p_approach[1]) <= 2.2
                ):
                    continue
                res_pts = [*lead_arc[:-1], *res.points] if lead_arc else res.points
            res2 = self.planner.plan(
                p_approach, p_pass, extra_obstacles=dyn_obs, resample_step=0.6,
                max_nodes=12000, max_goal_snap_m=2.4, soft_cost_fn=t_cost_fn, soft_cost_weight=4.0,
            )
            raw_pts = [*res_pts, *res2.points[1:]] if (res2.ok and len(res2.points) >= 2) else res_pts
            # 防止软代价把补拍路径推到禁停区 10m 外的荒野（根除 134644 绕行至 (-0.9,59.9) 跑飞 40m！）
            if reg_hub is not None:
                ci_b, si_b = math.cos(-reg_hub.yaw_rad), math.sin(-reg_hub.yaw_rad)
                hl_b, hw_b = 0.5 * reg_hub.length, 0.5 * reg_hub.width

                def _out_d(pt_q: Point2D) -> float:
                    lx_q = (pt_q[0] - reg_hub.x) * ci_b - (pt_q[1] - reg_hub.y) * si_b
                    ly_q = (pt_q[0] - reg_hub.x) * si_b + (pt_q[1] - reg_hub.y) * ci_b
                    return max(0.0, abs(lx_q) - hl_b, abs(ly_q) - hw_b)

                max_allow_out = max(10.5, _out_d(raw_pts[0]) + 4.0, _out_d(raw_pts[-1]) + 4.0)
                if any(_out_d(pt_q) > max_allow_out for pt_q in raw_pts):
                    continue
                if cumulative_arc_lengths(raw_pts)[-1] > max(48.0, 1.30 * max(reg_hub.length, reg_hub.width)):
                    continue
            bez_cut = 3.0 if self.traffic_map.has_dynamic_traffic else 3.8
            sm_cu = _round_corners_bezier(raw_pts, max_cut_m=bez_cut, obstacles=dyn_obs)
            sm_cu = prepend_cubic_bezier_leadin((obs.ego.x, obs.ego.y), obs.ego.yaw, sm_cu, obstacles=dyn_obs)
            full = resample_polyline(sm_cu, step=0.6)
            self._detour_path = full
            self._detour_s = cumulative_arc_lengths(full)
            self._detour_hint = 0
            self._active_closeup_id = tid
            self._closeup_min_dist = dist(obs.ego.x, obs.ego.y, tx, ty)
            self._closeup_anchor_xy = (obs.ego.x, obs.ego.y)
            self._closeup_stuck_s = 0.0
            print(f"[2.2 CLOSEUP] NBV定向补拍 track#{tid} @({tx:.1f},{ty:.1f}) r={rad:.1f}m", flush=True)
            return True
        return False

    def _is_target_covered(self, tid: int | None) -> bool:
        if tid is None:
            return True
        if tid in self._snap_done_ids:
            return True
        xy = self._snap_track_xy.get(tid)
        if xy is None:
            return False
        return any(dist(xy[0], xy[1], cx, cy) <= 3.4 for cx, cy in self._snap_confirmed_xys)

    def _enqueue_nbv_closeup(self, obs: FrameObservation, pending: Sequence[int]) -> bool:
        filtered = [tid for tid in pending if not self._is_target_covered(tid)]
        if not filtered:
            return False
        # 优先补拍近景真实目标（带黄牌或 best_depth<=8.8m），并按 3.8m 空间去重杜绝同车双簇浪费 25s！
        dep_map = getattr(self, "_snap_track_best_depth", {})
        ranked_22 = sorted(
            filtered,
            key=lambda tid: (
                1 if self._snap_track_plaque.get(tid, 0) >= 1 else 0,
                1 if dep_map.get(tid, 6.0) <= 8.8 else 0,
                self._snap_track_sf.get(tid, 0),
                -dep_map.get(tid, 6.0),
            ),
            reverse=True,
        )
        dedup_22: list[int] = []
        dedup_pts: list[Point2D] = []
        for tid in ranked_22:
            xy_t = self._snap_track_xy.get(tid)
            if xy_t is None:
                continue
            if all(dist(xy_t[0], xy_t[1], px, py) > 3.8 for px, py in dedup_pts):
                dedup_22.append(tid)
                dedup_pts.append(xy_t)
        plaque_tids = [tid for tid in dedup_22 if self._snap_track_plaque.get(tid, 0) >= 1]
        other_tids = [tid for tid in dedup_22 if tid not in plaque_tids and self._snap_track_sf.get(tid, 0) >= 5]
        kb_boxes = [
            StaticBox2D(id=f"kb_{i}", name=f"kb_{i}", kind="VIS_CAR", x=bx, y=by, z=0.0, yaw_rad=0.0, length=4.8, width=4.8)
            for i, (bx, by) in enumerate(self._known_blockers)
        ]
        obs_all = [*self._snap_static_obs, *kb_boxes]
        t_risk_fn = self._traffic_risk if self.traffic_map.has_dynamic_traffic else None
        tour_p = plan_nbv_tsp_tour((obs.ego.x, obs.ego.y), plaque_tids[:6], self._snap_track_xy, obs_all, standoff_m=4.3, traffic_risk_fn=t_risk_fn) if plaque_tids else []
        last_xy = tour_p[-1][2] if tour_p else (obs.ego.x, obs.ego.y)
        tour_o = plan_nbv_tsp_tour(last_xy, other_tids[:5], self._snap_track_xy, obs_all, standoff_m=4.3, traffic_risk_fn=t_risk_fn) if other_tids else []
        tour = [*tour_p, *tour_o]
        if not tour:
            return False
        self._nbv_plan_map = {tid: (p_app, p_pas) for tid, p_app, p_pas in tour}
        self._closeup_queue = [tid for tid, _, _ in tour]
        print(f"[2.2 NBV+TSP] 最短补拍序列={self._closeup_queue} (带牌优先={len(tour_p)})", flush=True)
        return True

    def _finalize_report(self, metacar_mod: Any, used_time: float) -> Any:
        self._vision_worker.wait_idle(timeout_s=0.4)
        self._recog_worker.wait_idle(timeout_s=0.9)
        with self._tracker_lock:
            if hasattr(self.tracker, "ensure_ocr_for_unread_tracks"):
                rescued_ocr = self.tracker.ensure_ocr_for_unread_tracks(
                    max_rescue=28,
                    dump_dir=getattr(self, "_unread_crops_dir", None),
                )
                if rescued_ocr > 0:
                    print(f"[2.2 OCR-RESCUE] 终报前同步救回 {rescued_ocr} 辆近景未确权车编号", flush=True)
            merged = self.tracker.merge_duplicate_id_tracks()
            zones = [self.tracker.classify_zone_membership(trk) for trk in merged]
            n_total = len(self.tracker.tracks)
            n_npc = sum(1 for t in self.tracker.tracks if t.is_moving_npc)
            merged_ids = {m.track_id for m in merged}
            extra_dbg = [
                (t.track_id, t.x, t.y, t.seen_frames, t.best_depth_m, t.has_plaque_hits, t.max_disp, t.best_id(), self.tracker.classify_zone_membership(t))
                for t in self.tracker.tracks
                if (not t.is_moving_npc) and (t.track_id not in merged_ids) and t.seen_frames >= 3 and t.best_depth_m <= 12.5
            ]
        violating: list[str] = []
        t_el = max(0.5, used_time - (self._track_t0 or used_time))
        hz_tr = self._track_cycles / t_el if self._track_cycles > 0 else 0.0
        print("=" * 72, flush=True)
        print(
            f"[2.2 FINAL REPORT] t={used_time:.2f}s | track={hz_tr:.1f}Hz({self._track_cycles}次, avg={getattr(self._vision_worker, 'avg_ms', 0.0):.0f}ms) | "
            f"静态目标车={len(merged)} (总轨={n_total}, NPC={n_npc}, traffic={self.traffic_map.summary_str(self._primary_restricted)})",
            flush=True,
        )
        for tid_d, xd, yd, sf_d, dep_d, plq_d, md_d, id_d, zd in extra_dbg[:8]:
            print(
                f"  [UNMERGED] #{tid_d:02d} pos=({xd:.1f},{yd:.1f}) sf={sf_d} dep={dep_d:.1f} plq={plq_d} disp={md_d:.1f} id={id_d[0]}({id_d[1]:.2f}) ill={zd['illegal_parking']} no_p={zd['in_restricted']} str={zd['is_straddling']}",
                flush=True,
            )
        for trk, zone in zip(merged, zones):
            sid, sc = trk.best_id()
            status = "ILLEGAL" if zone["illegal_parking"] else "legal"
            print(
                f"  track#{trk.track_id:02d} pos=({trk.x:.1f},{trk.y:.1f}) id={sid}(sc={sc:.2f}) "
                f"no_park={zone['in_restricted']} norm={zone['in_normal']} straddle={zone['is_straddling']} => {status}",
                flush=True,
            )
            if zone["illegal_parking"] and sid is not None and sc >= 0.55:
                if sid not in violating:
                    violating.append(sid)
        violating.sort()
        self._reported_ids = violating
        print(f"[2.2 SUBMIT] violating_sticker_ids = {violating}", flush=True)
        print("=" * 72, flush=True)
        return metacar_mod.VLAExtensionOutput(
            parking_result=metacar_mod.ParkingResult(violating_sticker_ids=violating)
        )

    def _is_front_blocker_static(self) -> bool:
        if self._front_blocker_xy is None:
            return False
        if "cone" in self._front_clr_tag or "barrier" in self._front_clr_tag:
            return True
        bx, by = self._front_blocker_xy
        if any(dist(bx, by, nx, ny) <= 3.4 for nx, ny, _, _, _, _ in self._snap_moving_npcs):
            return False
        return any(dist(bx, by, tx, ty) <= 3.4 for tx, ty in self._snap_static_centers)

    def _apply_visual_yield(self, obs: FrameObservation, cmd: PlanCmd, dt: float, frame_id: int) -> PlanCmd:
        """融合纯实时四路相机曲率扫掠净距 + 扩大裕度 360° VO/TTC 动态避障 + 提前横向平滑绕障（零历史建图幽灵墙误锁）！"""
        clr = self._front_clr_m
        tag = self._front_clr_tag
        if self._post_recover_grace_s > 0.0:
            self._post_recover_grace_s = max(0.0, self._post_recover_grace_s - dt)
        self._npc_yield_active = False

        vo = predict_dynamic_npc_risk(
            obs.ego.x,
            obs.ego.y,
            obs.ego.yaw,
            obs.ego.speed,
            self._snap_moving_npcs,
            current_time=obs.used_time,
            current_frame=frame_id,
            horizon_s=2.8,
        )
        # 区分“后方高速逼近的移动 NPC”与“后方 1.5~5.2m 稳定停放的静止车/围栏”，根除 22_wait_rear_npc 死等与 vo_rear_clear 误加速撞车！
        rear_st_s = float(getattr(self, "_rear_static_s", 0.0))
        rear_st_ref = float(getattr(self, "_rear_static_ref_m", float("inf")))
        if obs.ego.speed < 0.55 and (not vo["rear_threat"]) and 1.45 <= self._rear_clr_m <= 5.20:
            if abs(self._rear_clr_m - rear_st_ref) <= 0.50:
                rear_st_s += dt
            else:
                rear_st_ref = self._rear_clr_m
                rear_st_s = 0.0
        else:
            rear_st_s = 0.0
            rear_st_ref = float("inf")
        self._rear_static_s = rear_st_s
        self._rear_static_ref_m = rear_st_ref
        rear_is_confirmed_static = (rear_st_s >= 1.2) and (not vo["rear_threat"])

        rear_npc_danger = vo["rear_threat"] or (
            self.traffic_map.has_dynamic_traffic and self._rear_clr_m < 4.5 and (not rear_is_confirmed_static)
        )
        rear_danger = rear_npc_danger or (self._rear_clr_m < 2.05)

        # ---------- 三次贝塞尔移动障碍物（NPC）主动横向躲避 ----------
        # 当自车位于逼近移动 NPC 的 ±3.45m 碰撞管内时，原地刹停必被固定轨迹 NPC 撞飞（112611/134302/134644 @(31.0,35.8) 根因）！
        # 立即生成并承诺执行四控制点三次贝塞尔横向闪避 S 曲线，主动滑出 NPC 速度走廊！
        evade_rem_s = float(getattr(self, "_evade_active_s", 0.0))
        if evade_rem_s > 0.0:
            if clr <= 2.35 or self.state not in ("DETOUR", "CLOSEUP"):
                evade_rem_s = 0.0
            else:
                evade_rem_s = max(0.0, evade_rem_s - dt)
            self._evade_active_s = evade_rem_s

        t_now_u = float(getattr(obs, "used_time", 0.0) or 0.0)
        snap_mv22 = list(getattr(self, "_snap_moving_npcs", ()) or ())
        if (
            evade_rem_s <= 0.0
            and snap_mv22
            and self.state in ("PATROL_SWEEP", "DETOUR", "CLOSEUP")
            and clr > 2.65
            and (t_now_u - float(getattr(self, "_last_bezier_evade_t", -99.0))) >= 1.8
        ):
            static_all = [
                *getattr(self, "_snap_static_obs", ()),
                *(getattr(self.bridge, "buildings", None) or ()),
                *(r for r in (getattr(self.bridge, "regions", None) or ()) if r.kind == "NORMAL_PARKING"),
            ]
            dodge_res = plan_cubic_bezier_npc_dodge(
                (obs.ego.x, obs.ego.y),
                obs.ego.yaw,
                obs.ego.speed,
                snap_mv22,
                static_all,
                current_time=obs.used_time,
                current_frame=frame_id,
                zone_box=getattr(self, "_primary_restricted", None),
                front_clr_m=clr,
            )
            if dodge_res is not None:
                ev_pts, ev_spd, ev_ttc = dodge_res
                self._detour_path = ev_pts
                self._detour_s = cumulative_arc_lengths(ev_pts)
                self._detour_hint = 0
                self._detour_elapsed_s = 0.0
                if self.state == "PATROL_SWEEP" and getattr(self, "_patrol_path", None):
                    end_ev = ev_pts[-1]
                    st_i = min(self._patrol_hint, len(self._patrol_path) - 1)
                    en_i = min(len(self._patrol_path), st_i + 36)
                    self._detour_rejoin_idx = min(
                        range(st_i, en_i),
                        key=lambda i: dist(end_ev[0], end_ev[1], self._patrol_path[i][0], self._patrol_path[i][1]),
                    )
                    self._detour_return_state = "PATROL_SWEEP"
                    self.state = "DETOUR"
                elif self.state == "CLOSEUP":
                    # 闪避完成后必须返回 CLOSEUP 重新规划补拍线（绝不可切回已结束的 PATROL_SWEEP 陷入 DETOUR<->RECOVER 死循环！）
                    if self._active_closeup_id is not None:
                        self._closeup_queue.insert(0, self._active_closeup_id)
                        self._closeup_visited.discard(self._active_closeup_id)
                        self._active_closeup_id = None
                    self._detour_rejoin_idx = self._patrol_hint
                    self._detour_return_state = "CLOSEUP"
                    self.state = "DETOUR"
                self._evade_active_s = min(2.8, max(1.5, self._detour_s[-1] / max(1.6, ev_spd)))
                self._last_bezier_evade_t = t_now_u
                self._vo_yield_latch_s = 0.0
                self._gap_wait_s = 0.0
                print(
                    f"[2.2 BEZIER-EVADE] 主动三次贝塞尔横向闪避逼近移动 NPC (ttc={ev_ttc:.1f}s, 长={self._detour_s[-1]:.1f}m, v={ev_spd:.2f}m/s)",
                    flush=True,
                )
                trk_fn = getattr(self.bridge, "track_polyline_cmd", None)
                if callable(trk_fn):
                    ev_cmd, self._detour_hint, _ = trk_fn(
                        obs,
                        self._detour_path,
                        self._detour_s,
                        0,
                        target_speed=ev_spd,
                        loop=False,
                        stop_at_end=False,
                        reason=f"22_bezier_evade_npc(ttc={ev_ttc:.1f}s)",
                    )
                else:
                    la_pt = self._detour_path[min(5, len(self._detour_path) - 1)]
                    ev_cmd = PlanCmd(
                        mode="TRACK",
                        target_speed=ev_spd,
                        lookahead=la_pt,
                        gear=1,
                        reason=f"22_bezier_evade_npc(ttc={ev_ttc:.1f}s)",
                    )
                return ev_cmd

        if float(getattr(self, "_evade_active_s", 0.0)) > 0.0 and cmd.mode == "TRACK" and clr > 2.65:
            cmd.target_speed = max(cmd.target_speed, min(2.35, self.cfg.patrol_speed_mps))
            cmd.reason = "22_bezier_evade_commit"
            return cmd

        # 提前主动避障：前方 <=8.2m 发现确权静态障碍时提前 0.15s 平滑切入正弦局部横向绕障，避免贴近至 1m 才刹停倒车！
        if (not vo["cross_threat"]) and self.state == "PATROL_SWEEP" and 2.8 <= clr <= 8.2:
            self._yield_persist_s += dt
            is_st_det = self._is_front_blocker_static()
            if (is_st_det and self._yield_persist_s >= 0.15) or (self._yield_persist_s >= 2.4 and not vo["head_on_threat"]):
                if self._plan_detour_around_front(obs, frame_id):
                    self.state = "DETOUR"
                    self._blocked_hold_s = 0.0
                    self._yield_persist_s = 0.0
                    return cmd
        else:
            self._yield_persist_s = 0.0

        # 间隙同步穿越护栏（扩大安全穿越半径至 5.8m、前瞻 4.6s）
        if (
            self.traffic_map.has_dynamic_traffic
            and cmd.mode == "TRACK"
            and cmd.lookahead is not None
            and self.state in ("PATROL_SWEEP", "DETOUR", "CLOSEUP")
        ):
            c_y_g, s_y_g = math.cos(obs.ego.yaw), math.sin(obs.ego.yaw)
            ego_c_risk = self._traffic_risk(obs.ego.x, obs.ego.y)
            ego_f_risk = self._traffic_risk(obs.ego.x + c_y_g * 2.2, obs.ego.y + s_y_g * 2.2)
            probe_x = obs.ego.x + c_y_g * 3.6
            probe_y = obs.ego.y + s_y_g * 3.6
            la_risk = max(
                self._traffic_risk(probe_x, probe_y),
                self._traffic_risk(cmd.lookahead[0], cmd.lookahead[1]),
            )
            if ego_c_risk < 0.50 and ego_f_risk < 0.85 and la_risk >= 0.45 and self._gap_wait_s < 6.8:
                safe_gap, ttc_gap = self.traffic_map.evaluate_crossing_gap(
                    (probe_x, probe_y),
                    self._snap_moving_npcs,
                    obs.used_time,
                    current_frame=frame_id,
                    lookahead_s=4.6,
                    safe_radius_m=5.8,
                    reg=self._primary_restricted,
                )
                if not safe_gap:
                    self._gap_wait_s += dt
                    self._npc_yield_active = True
                    if obs.ego.speed <= 0.30:
                        cmd.mode = "HOLD"
                        cmd.target_speed = 0.0
                        cmd.stop_dist = 0.0
                    else:
                        cmd.target_speed = 0.0
                        cmd.stop_dist = 1.2
                    cmd.reason = f"22_gap_wait(ttc={ttc_gap:.1f}s)"
                    return cmd
                self._gap_wait_s = 0.0
            else:
                self._gap_wait_s = 0.0
                if ego_c_risk >= 0.45 and clr > 8.0 and (not vo["cross_threat"]) and (not vo["head_on_threat"]):
                    cmd.target_speed = max(cmd.target_speed, min(2.05, self.cfg.patrol_speed_mps))

        vo_latch = float(getattr(self, "_vo_yield_latch_s", 0.0))
        vo_threat = bool(vo["cross_threat"] or vo["head_on_threat"])
        if vo_threat and not (bool(vo["rear_threat"]) and clr > 6.0 and vo["min_ttc"] > 1.4 and (not vo["head_on_threat"])):
            self._vo_yield_latch_s = 0.65
            self._npc_yield_active = True
            v_cap = 0.0 if vo["head_on_threat"] else float(vo["safe_speed_cap"])
            if v_cap <= 0.15:
                if obs.ego.speed <= 0.30:
                    cmd.mode = "HOLD"
                    cmd.target_speed = 0.0
                    cmd.stop_dist = 0.0
                else:
                    cmd.target_speed = 0.0
                    cmd.stop_dist = max(0.9, float(vo["stop_dist"]))
            else:
                cmd.target_speed = min(cmd.target_speed, v_cap)
            cmd.reason = f"22_vo_yield(ttc={vo['min_ttc']:.1f}s,d={vo['min_d']:.1f}m)"
        elif vo_latch > 0.0:
            self._vo_yield_latch_s = max(0.0, vo_latch - dt)
            if not (bool(vo["rear_threat"]) and clr > 6.0):
                self._npc_yield_active = True
                if obs.ego.speed <= 0.30:
                    cmd.mode = "HOLD"
                    cmd.target_speed = 0.0
                    cmd.stop_dist = 0.0
                else:
                    cmd.target_speed = 0.0
                    cmd.stop_dist = 1.2
                cmd.reason = "22_vo_yield_hold"

        # 仅当真实移动 NPC 从后方追尾逼近 (vo["rear_threat"]==True) 且前方完全开阔 (>6.5m) 时才顺势以 <=2.4m/s 让道；
        # 严禁因后方停着静止车 (_rear_clr_m<4.5) 误触发 22_vo_rear_clear 强推油门撞向侧前车辆（112611 -400分根因）！
        if bool(vo["rear_threat"]) and clr > 6.5 and (not vo["cross_threat"]) and (not vo["head_on_threat"]) and cmd.mode == "TRACK":
            cmd.target_speed = max(cmd.target_speed, min(2.4, self.cfg.patrol_speed_mps))
            cmd.reason = f"22_vo_rear_clear(r={self._rear_clr_m:.1f}m)"

        base_margin = 2.80 if ("cone" in tag or "barrier" in tag) else (2.65 if obs.ego.speed <= 1.8 else 3.05)
        stop_margin = 2.15 if self._post_recover_grace_s > 0.0 else base_margin
        if clr < 9.8:
            rem = clr - stop_margin
            if rem <= 0.30:
                # 严禁车速 >0.45m/s 仍在滑行时就累计停滞计时并提前挂倒挡，必须先刹停至近静止再腾挪！
                if obs.ego.speed <= 0.45:
                    self._blocked_hold_s += dt
                if obs.ego.speed <= 0.30:
                    cmd.mode = "HOLD"
                    cmd.target_speed = 0.0
                    cmd.stop_dist = 0.0
                else:
                    cmd.target_speed = 0.0
                    cmd.stop_dist = max(0.35, clr - 1.25)
                cmd.reason = f"22_vis_stop({clr:.1f}m):{tag}"
                is_static_blk = self._is_front_blocker_static()
                near_unread_cu = False
                act_cu_id = getattr(self, "_active_closeup_id", None)
                if self.state == "CLOSEUP" and act_cu_id is not None and not self._is_target_covered(act_cu_id):
                    xy_cu = self._snap_track_xy.get(act_cu_id)
                    if xy_cu is not None and dist(obs.ego.x, obs.ego.y, xy_cu[0], xy_cu[1]) <= 7.2 and self._body_traffic_risk(obs.ego.x, obs.ego.y, obs.ego.yaw) < 0.45:
                        near_unread_cu = True
                hold_lim = (2.05 if near_unread_cu else 0.85) if is_static_blk else 4.8
                if self._blocked_hold_s >= hold_lim:
                    if rear_danger:
                        if (not rear_npc_danger) and (not vo["rear_threat"]):
                            self._rear_wait_s = float(getattr(self, "_rear_wait_s", 0.0)) + dt
                            if self._rear_wait_s >= 3.0:
                                self._rear_wait_s = 0.0
                                self._blocked_hold_s = 0.0
                                blk_box = self._front_blocker_xy or (
                                    obs.ego.x + math.cos(obs.ego.yaw) * (clr + 2.2),
                                    obs.ego.y + math.sin(obs.ego.yaw) * (clr + 2.2),
                                )
                                if all(dist(blk_box[0], blk_box[1], kx, ky) > 1.2 for kx, ky in self._known_blockers):
                                    self._known_blockers.append(blk_box)
                                if self.state == "CLOSEUP":
                                    self._active_closeup_id = None
                                    print(f"[2.2 BOXED-ESCAPE] 前({clr:.1f}m)后({self._rear_clr_m:.1f}m)静物夹死 -> 切下一补拍目标", flush=True)
                                    return cmd
                                if self._plan_detour_around_front(obs, frame_id, extra_blocker_xy=blk_box, rejoin_ahead_m=16.5):
                                    self.state = "DETOUR"
                                    return cmd
                        else:
                            self._rear_wait_s = 0.0
                        cmd.mode = "HOLD"
                        cmd.target_speed = 0.0
                        cmd.stop_dist = 0.0
                        cmd.reason = f"22_wait_rear_npc({self._rear_clr_m:.1f}m)"
                        return cmd
                    self._rear_wait_s = 0.0
                    self._blocked_hold_s = 0.0
                    self._recover_s = 0.0
                    self._recover_static_rear = rear_is_confirmed_static
                    self._recover_target_back_m = (
                        max(1.15, min(2.8, self._rear_clr_m - 1.35)) if rear_is_confirmed_static else 2.8
                    )
                    self._recover_start_xy = (obs.ego.x, obs.ego.y)
                    if self._last_recover_xy is not None and dist(obs.ego.x, obs.ego.y, self._last_recover_xy[0], self._last_recover_xy[1]) <= 6.0:
                        self._spot_recover_count += 1
                    else:
                        self._spot_recover_count = 1
                    self._last_recover_xy = (obs.ego.x, obs.ego.y)
                    if self.state in ("PATROL_SWEEP", "DETOUR"):
                        z_anc = getattr(self, "_zone_recover_anchor", None)
                        if z_anc is not None and dist(obs.ego.x, obs.ego.y, z_anc[0], z_anc[1]) <= 8.5:
                            self._zone_recover_streaks = int(getattr(self, "_zone_recover_streaks", 0)) + 1
                        else:
                            self._zone_recover_anchor = (obs.ego.x, obs.ego.y)
                            self._zone_recover_streaks = 1
                    self._recover_return_state = self.state
                    blk = self._front_blocker_xy or (
                        obs.ego.x + math.cos(obs.ego.yaw) * (clr + 2.2),
                        obs.ego.y + math.sin(obs.ego.yaw) * (clr + 2.2),
                    )
                    self._recover_blocker_xy = blk
                    if is_static_blk or (self.state == "CLOSEUP" and not vo_threat) or self._spot_recover_count >= 2:
                        # 同时封存投影阻挡点与车头正前 2.2m 实堵点，彻底根除同一车尾/矮水马反复前顶 5 次！
                        front_pt = (
                            obs.ego.x + math.cos(obs.ego.yaw) * max(1.6, min(3.0, clr + 1.0)),
                            obs.ego.y + math.sin(obs.ego.yaw) * max(1.6, min(3.0, clr + 1.0)),
                        )
                        for b_pt in (blk, front_pt):
                            if all(dist(b_pt[0], b_pt[1], kx, ky) > 1.2 for kx, ky in self._known_blockers):
                                self._known_blockers.append(b_pt)
                    lat_blk = -(blk[0] - obs.ego.x) * math.sin(obs.ego.yaw) + (blk[1] - obs.ego.y) * math.cos(obs.ego.yaw)
                    self._recover_steer_side = +1.0 if lat_blk >= 0.0 else -1.0
                    self.state = "RECOVER_BACK"
                    print(
                        f"[2.2 RECOVER] {self._recover_return_state} 前方受阻({clr:.1f}m:{tag}) -> 带转向倒车 {self._recover_target_back_m:.1f}m 腾挪绕障",
                        flush=True,
                    )
            else:
                self._blocked_hold_s = 0.0 if obs.ego.speed >= 0.45 else max(0.0, self._blocked_hold_s - 0.45 * dt)
                # 下调视觉避障减速度斜率至 ~0.68 m/s²，提前在 9.8m 柔和收油制动，消除急刹与过冲碰撞！
                safe_v = math.sqrt(max(0.0, 2.0 * 0.68 * rem))
                cmd.target_speed = min(cmd.target_speed, safe_v)
                if clr < 7.2 and obs.ego.speed > safe_v + 0.12:
                    cmd.stop_dist = min(cmd.stop_dist, max(0.7, rem)) if cmd.stop_dist is not None else max(0.7, rem)
                cmd.reason = f"22_vis_yield({clr:.1f}m):{tag}"
        else:
            self._blocked_hold_s = 0.0 if obs.ego.speed >= 0.45 else max(0.0, self._blocked_hold_s - 0.45 * dt)

        if (
            self.state in ("PATROL_SWEEP", "DETOUR", "CLOSEUP")
            and (not self._npc_yield_active)
            and self._gap_wait_s <= 0.0
            and cmd.mode == "TRACK"
            and cmd.target_speed >= 0.8
            and obs.ego.speed < 0.08
        ):
            self._move_stuck_s += dt
            if self._move_stuck_s >= 3.2 and not rear_danger:
                self._move_stuck_s = 0.0
                self._recover_s = 0.0
                self._recover_start_xy = (obs.ego.x, obs.ego.y)
                self._recover_return_state = self.state
                self._recover_blocker_xy = (
                    obs.ego.x + math.cos(obs.ego.yaw) * 2.4,
                    obs.ego.y + math.sin(obs.ego.yaw) * 2.4,
                )
                self._recover_steer_side = 0.0
                self.state = "RECOVER_BACK"
                print(f"[2.2 RECOVER-STUCK] {self._recover_return_state} 静止卡滞 >=3.2s -> 直线倒车脱困", flush=True)
        else:
            self._move_stuck_s = 0.0
        return cmd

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
        # ---------- 阶段 1：等待首帧贴纸贴图加载（1.5s）并生成两阶段安全巡检路线 ----------
        if self.state == "WARMUP":
            if obs.used_time >= 1.5:
                reg = self._primary_restricted
                if reg is not None and min(reg.length, reg.width) >= 35.0 and self._build_safe_entry_and_inner_ring(obs.ego.x, obs.ego.y, reg):
                    self.state = "SAFE_APPROACH"
                else:
                    self._patrol_path, self._patrol_s, self._interior_wps = build_perimeter_and_interior_patrol(
                        obs.ego.x,
                        obs.ego.y,
                        self.bridge.regions,
                        lane_spacing_m=12.5,
                    )
                    self._patrol_hint = 0
                    self._interior_done = False
                    self.state = "PATROL_SWEEP"
                    print(
                        f"[2.2 PATROL] 生成外围无障碍环扫路线：总长={self._patrol_s[-1]:.1f}m 点数={len(self._patrol_path)} "
                        f"| 内部穿行锚点={len(self._interior_wps)}",
                        flush=True,
                    )
            return PlanCmd(mode="HOLD", target_speed=0.0, gear=1, reason="22_warmup_textures"), None

        # 统一高频 4 路并行追踪 + 前/后/转弯内侧安全净距线程（单槽最新帧邮箱覆盖，零帧间空转等待！）
        if (
            self.state in ("SAFE_APPROACH", "OBSERVE_ENTRY", "PATROL_SWEEP", "DETOUR", "CLOSEUP", "RECOVER_BACK", "EXIT_TO_SAFE_STOP")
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
                        "wide_turn": (self.state == "CLOSEUP") or (abs(self.bridge._last_cmd_steer) >= 0.35),
                        "turn_side": turn_side,
                    },
                    replace_pending=True,
                )
        self._update_quadrant_coverage(obs.ego.x, obs.ego.y)

        # 时间安全闸随 obs.time_limit 向上自适应（2.2/2.3 官方时长 >=200s，MetaCar 偶发下发 time_limit=120s 绝不可在 88s 提前掐断！）
        t_lim = max(200.0, float(getattr(obs, "time_limit", 200.0) or 200.0))
        t_force_report = max(30.0, t_lim - 32.0)
        t_closeup_cutoff = max(25.0, t_lim - 44.0)
        t_closeup_patrol = max(25.0, t_lim - 42.0)
        t_interior_cutoff = max(25.0, t_lim - 68.0)
        t_interior_cap = max(25.0, t_lim - 85.0)
        t_adapt_cutoff = max(40.0, 0.425 * t_lim)

        if obs.used_time >= t_force_report and self.state not in ("PRE_REPORT_STOP", "HOLD_REPORT"):
            self.state = "PRE_REPORT_STOP"

        # 仅在进入 <=9.8m 黄金 OCR 贴纸视窗时缓行至 2.15 m/s (~7.7 km/h) 拍清编号，空旷路段稳健提速至 ~3.35 m/s (~12.1 km/h) 留足补拍与时间分预算
        unread_near = any(dist(obs.ego.x, obs.ego.y, ux, uy) <= 9.8 for ux, uy in self._snap_unread_centers)
        sweep_v = min(2.15, self.cfg.patrol_speed_mps) if unread_near else min(3.35, self.cfg.patrol_speed_mps)

        # ---------- 阶段 1A：沿正常车位外沿稳速扫掠并驶抵禁停区正对垂直观察待机点（零 NPC 风险） ----------
        if self.state == "SAFE_APPROACH":
            rem_app_est = (
                self._entry_s[-1] - self._entry_s[min(self._entry_hint, len(self._entry_s) - 1)]
                if self._entry_s
                else 0.0
            )
            app_v = min(2.35, self.cfg.patrol_speed_mps) if unread_near else min(3.45, self.cfg.patrol_speed_mps)
            cmd, self._entry_hint, rem = self.bridge.track_polyline_cmd(
                obs,
                self._entry_path,
                self._entry_s,
                self._entry_hint,
                target_speed=app_v,
                loop=False,
                stop_at_end=(rem_app_est <= 4.5),
                reason="22_safe_approach",
            )
            t_approach_cap = min(0.35 * t_lim, max(42.0, (self._entry_s[-1] / 1.5 + 15.0) if self._entry_s else 42.0))
            if rem <= 1.6 or obs.used_time >= t_approach_cap:
                self.state = "OBSERVE_ENTRY"
                self._entry_hold_s = 0.0
                self._entry_wait_s = 0.0
                print(
                    f"[2.2 OBSERVE] 抵达外侧待机点 ({obs.ego.x:.1f},{obs.ego.y:.1f})，观察外围 NPC 来车并等待安全穿越间隙...",
                    flush=True,
                )
                return PlanCmd(mode="HOLD", target_speed=0.0, gear=1, reason="22_observe_hold"), None
            return self._apply_visual_yield(obs, cmd, dt, frame_id), None

        # ---------- 阶段 1B：安全外侧短暂观察 + 间隙同步垂直快穿进入无 NPC 安全内环 ----------
        if self.state == "OBSERVE_ENTRY":
            self._entry_hold_s += dt
            self._entry_wait_s += dt
            obs_yaw = self._entry_inward_yaw if self._entry_inward_yaw is not None else obs.ego.yaw
            cross_pt = self._entry_cross_pt or (obs.ego.x + math.cos(obs_yaw) * 6.0, obs.ego.y + math.sin(obs_yaw) * 6.0)
            vo_e = predict_dynamic_npc_risk(
                obs.ego.x,
                obs.ego.y,
                obs_yaw,
                2.8,
                self._snap_moving_npcs,
                current_time=obs.used_time,
                current_frame=frame_id,
                horizon_s=2.8,
            )
            safe_gap, ttc_g = self.traffic_map.evaluate_crossing_gap(
                cross_pt,
                self._snap_moving_npcs,
                obs.used_time,
                current_frame=frame_id,
                lookahead_s=3.8,
                safe_radius_m=5.8,
            )
            no_dyn_seen = (not self.traffic_map.has_dynamic_traffic) and (not self._snap_moving_npcs)
            # 静态场景确认零移动 NPC 后直接切入外围黄金环（转向沿外沿行进），不再被 8.9m 外静止违停车卡住 front_ok 白等 10s！
            front_ok = True if no_dyn_seen else (self._front_clr_m > 7.5)
            min_obs_hold = 1.4 if no_dyn_seen else 2.2
            ready = (self._entry_hold_s >= min_obs_hold) and safe_gap and (not vo_e["cross_threat"]) and front_ok
            if ready or self._entry_wait_s >= 10.0:
                if no_dyn_seen and self._primary_restricted is not None:
                    self._build_static_outer_perimeter_from_stage(obs.ego.x, obs.ego.y, self._primary_restricted)
                else:
                    self._patrol_hint = 0
                    print(
                        f"[2.2 ENTER-RING] 间隙安全(ttc={ttc_g:.1f}s clr={self._front_clr_m:.1f}m traffic={self.traffic_map.summary_str(self._primary_restricted)}) -> 垂直快穿入安全内环！",
                        flush=True,
                    )
                self.state = "PATROL_SWEEP"
            return PlanCmd(mode="HOLD", target_speed=0.0, gear=1, reason=f"22_observe_wait({self._entry_hold_s:.1f}s,ttc={ttc_g:.1f}s)"), None

        # ---------- 阶段 2：主巡检（安全内环 / 外围环扫） ----------
        if self.state == "PATROL_SWEEP":
            z_anc_cur = getattr(self, "_zone_recover_anchor", None)
            if z_anc_cur is not None and dist(obs.ego.x, obs.ego.y, z_anc_cur[0], z_anc_cur[1]) > 9.5:
                self._zone_recover_anchor = None
                self._zone_recover_streaks = 0
            # 若在中小场地外围环扫中在线发现活跃 NPC 流，仅当当前剩余外围路线确实与 NPC 走廊冲突 (risk_frac>=0.20) 且内环足够宽敞 (>=7.0m) 时才切内环！
            # 彻底根除 211914.log 中 30×30m 外围 ±13.8m 原本完全在 NPC 环 (r≈8.5m) 外侧安全畅通，却误切入 ±6.3m 中心车堆死锁 92 秒！
            if (
                (not self._using_safe_inner_ring)
                and self.traffic_map.has_dynamic_traffic
                and self._primary_restricted is not None
                and min(self._primary_restricted.length, self._primary_restricted.width) >= 22.0
                and obs.used_time < t_adapt_cutoff
            ):
                reg = self._primary_restricted
                rem_pts = self._patrol_path[min(self._patrol_hint, len(self._patrol_path)) :] if self._patrol_path else []
                risk_frac = (
                    sum(1 for px, py in rem_pts if self._traffic_risk(px, py) >= 0.40) / float(len(rem_pts))
                    if rem_pts
                    else 1.0
                )
                hl_s, hw_s, r_est = self.traffic_map.pick_safe_patrol_ring(reg, self._snap_static_obs)
                if risk_frac >= 0.20 and min(hl_s, hw_s) >= 7.0:
                    c_r, s_r = math.cos(reg.yaw_rad), math.sin(reg.yaw_rad)
                    ring_c = [
                        (reg.x + hl_s * c_r - (-hw_s) * s_r, reg.y + hl_s * s_r + (-hw_s) * c_r),
                        (reg.x + hl_s * c_r - (+hw_s) * s_r, reg.y + hl_s * s_r + (+hw_s) * c_r),
                        (reg.x + (-hl_s) * c_r - (+hw_s) * s_r, reg.y + (-hl_s) * s_r + (+hw_s) * c_r),
                        (reg.x + (-hl_s) * c_r - (-hw_s) * s_r, reg.y + (-hl_s) * s_r + (-hw_s) * c_r),
                    ]
                    s_i = min(range(4), key=lambda k: dist(obs.ego.x, obs.ego.y, ring_c[k][0], ring_c[k][1]))
                    new_wps = [(obs.ego.x, obs.ego.y)] + [ring_c[(s_i + k) % 4] for k in range(5)]
                    self._patrol_path = resample_polyline(_round_corners_bezier(new_wps, max_cut_m=3.6), step=0.7)
                    self._patrol_s = cumulative_arc_lengths(self._patrol_path)
                    self._patrol_hint = 0
                    self._using_safe_inner_ring = True
                    self._ring_hlhw = (hl_s, hw_s)
                    self._interior_done = True
                    print(
                        f"[2.2 ADAPT-RING] 外围与 NPC 走廊冲突({risk_frac:.0%}, r≈{r_est}) -> 动态切换至无 NPC 安全内环 ±({hl_s:.1f},{hw_s:.1f})m！",
                        flush=True,
                    )
            # 抗内环重合变体：若 NPC 环道恰好与当前安全内环重合 (<2.2m)，在线迁移巡检环（兼容正方形与非正方形矩形）
            if (
                self._using_safe_inner_ring
                and self._primary_restricted is not None
                and self._ring_hlhw is not None
                and self.traffic_map.has_ring_topology(self._primary_restricted)
                and len(self.traffic_map.segments) >= 8
            ):
                axes_chk = self.traffic_map.estimate_npc_ring_axes(self._primary_restricted)
                cur_hl, cur_hw = self._ring_hlhw
                if axes_chk is not None and min(abs(cur_hl - axes_chk[0]), abs(cur_hw - axes_chk[1])) < 2.2:
                    hl_s, hw_s, _ = self.traffic_map.pick_safe_patrol_ring(self._primary_restricted, self._snap_static_obs)
                    if max(abs(hl_s - cur_hl), abs(hw_s - cur_hw)) >= 1.5:
                        reg = self._primary_restricted
                        c_r, s_r = math.cos(reg.yaw_rad), math.sin(reg.yaw_rad)
                        ring_c = [
                            (reg.x + hl_s * c_r - (-hw_s) * s_r, reg.y + hl_s * s_r + (-hw_s) * c_r),
                            (reg.x + hl_s * c_r - (+hw_s) * s_r, reg.y + hl_s * s_r + (+hw_s) * c_r),
                            (reg.x + (-hl_s) * c_r - (+hw_s) * s_r, reg.y + (-hl_s) * s_r + (+hw_s) * c_r),
                            (reg.x + (-hl_s) * c_r - (-hw_s) * s_r, reg.y + (-hl_s) * s_r + (-hw_s) * c_r),
                        ]
                        s_i = min(range(4), key=lambda k: dist(obs.ego.x, obs.ego.y, ring_c[k][0], ring_c[k][1]))
                        new_wps = [(obs.ego.x, obs.ego.y)] + [ring_c[(s_i + k) % 4] for k in range(5)]
                        self._patrol_path = resample_polyline(_round_corners_bezier(new_wps, max_cut_m=3.4), step=0.7)
                        self._patrol_s = cumulative_arc_lengths(self._patrol_path)
                        self._patrol_hint = 0
                        self._ring_hlhw = (hl_s, hw_s)
                        print(
                            f"[2.2 RING-RELOC] 检测到 NPC 环道 ({axes_chk[0]:.1f},{axes_chk[1]:.1f})m 与初始内环重合 -> 自动迁移至安全环 ±({hl_s:.1f},{hw_s:.1f})m",
                            flush=True,
                        )
            if self._interior_done and not self._using_safe_inner_ring:
                self._interior_elapsed_s += dt
            if self._using_safe_inner_ring:
                self._ring_patrol_elapsed_s = float(getattr(self, "_ring_patrol_elapsed_s", 0.0)) + dt
            cmd, self._patrol_hint, rem = self.bridge.track_polyline_cmd(
                obs,
                self._patrol_path,
                self._patrol_s,
                self._patrol_hint,
                target_speed=sweep_v,
                loop=False,
                stop_at_end=True,
                reason="22_patrol_read" if unread_near else "22_patrol_sweep",
            )
            # 防飞出场地保护 + 内部穿心 32s/t>=115s 时间闸 + 大场地安全内环 68s 时间闸（预留充裕 >=55s 给 NBV+TSP 精准补拍剩余漏网车！）
            end_pt = self._patrol_path[-1] if self._patrol_path else (obs.ego.x, obs.ego.y)
            cur_pt = self._patrol_path[min(self._patrol_hint, len(self._patrol_path) - 1)] if self._patrol_path else end_pt
            off_track = dist(obs.ego.x, obs.ego.y, cur_pt[0], cur_pt[1]) > 12.0 and dist(obs.ego.x, obs.ego.y, end_pt[0], end_pt[1]) > 12.0
            interior_cap = (self._interior_done and not self._using_safe_inner_ring) and (self._interior_elapsed_s >= 32.0 or obs.used_time >= t_interior_cap)
            snap_pend_now = getattr(self, "_snap_pending_ids", ())
            ring_cap = (
                self._using_safe_inner_ring
                and len(snap_pend_now) >= 1
                and (float(getattr(self, "_ring_patrol_elapsed_s", 0.0)) >= 68.0 or obs.used_time >= max(95.0, t_lim - 78.0))
            )
            if off_track and (not (rem <= 1.4 or interior_cap or ring_cap)) and self._patrol_path:
                # 巡检尚未扫完 3/4 边时若因避让偏离主线 >12m，优先经 A* 平滑重汇巡检线而非提前中止（避免漏扫北/西两整侧！）
                if self._patrol_hint < int(0.78 * len(self._patrol_path)) and int(getattr(self, "_off_track_rejoin_tries", 0)) < 2:
                    rej_idx = min(len(self._patrol_path) - 1, self._patrol_hint + 10)
                    rej_pt = self._patrol_path[rej_idx]
                    t_cost_rj = self._traffic_risk if self.traffic_map.has_dynamic_traffic else None
                    res_rj = self.planner.plan(
                        (obs.ego.x, obs.ego.y),
                        rej_pt,
                        extra_obstacles=list(self._snap_static_obs),
                        resample_step=0.6,
                        max_nodes=12000,
                        soft_cost_fn=t_cost_rj,
                    )
                    if res_rj.ok and len(res_rj.points) >= 2 and self._path_stays_in_apron(res_rj.points):
                        sm_rj = _round_corners_bezier(res_rj.points, max_cut_m=3.0, obstacles=self._snap_static_obs)
                        sm_rj = prepend_cubic_bezier_leadin((obs.ego.x, obs.ego.y), obs.ego.yaw, sm_rj, obstacles=self._snap_static_obs)
                        self._detour_path = resample_polyline(sm_rj, step=0.6)
                        self._detour_s = cumulative_arc_lengths(self._detour_path)
                        self._detour_hint = 0
                        self._detour_rejoin_idx = rej_idx
                        self._detour_return_state = "PATROL_SWEEP"
                        self._detour_elapsed_s = 0.0
                        self._off_track_rejoin_tries = int(getattr(self, "_off_track_rejoin_tries", 0)) + 1
                        self.state = "DETOUR"
                        print(f"[2.2 REJOIN] 偏离主巡检线 -> A* 平滑重汇至点#{rej_idx}=({rej_pt[0]:.1f},{rej_pt[1]:.1f})", flush=True)
                        return self._apply_visual_yield(obs, cmd, dt, frame_id), None
            if rem <= 1.4 or off_track or interior_cap or ring_cap:
                # <=34m 中小禁停区（如 30×30m）四边外围环扫已 100% 覆盖中心 <=14m 检出视野：只要已有待补拍车即直接进入 NBV+TSP 补拍（立省 40 秒冲附加分！）
                pending = [tid for tid in snap_pend_now if tid not in self._closeup_visited and tid not in self._snap_done_ids]
                small_zone_covered = (
                    self._primary_restricted is not None
                    and min(self._primary_restricted.length, self._primary_restricted.width) <= 34.0
                    and len(pending) >= 1
                )
                if (not self._interior_done) and (not small_zone_covered) and (len(pending) >= 2 or not pending):
                    self._interior_done = True
                    if obs.used_time < t_interior_cutoff and self._plan_interior_sweep(obs, frame_id):
                        return cmd, None
                if pending and obs.used_time < t_closeup_patrol and self._enqueue_nbv_closeup(obs, pending):
                    self._interior_done = True
                    self.state = "CLOSEUP"
                else:
                    self._enter_safe_exit_or_stop(obs)
            else:
                return self._apply_visual_yield(obs, cmd, dt, frame_id), None

        # ---------- 阶段 2.2：带转向安全倒车腾挪（动态场景倒过 NPC 车道前先等间隙且绝不停死在 NPC 车道中央！） ----------
        if self.state == "RECOVER_BACK":
            c_y, s_y = math.cos(obs.ego.yaw), math.sin(obs.ego.yaw)
            backed_m = (
                dist(obs.ego.x, obs.ego.y, self._recover_start_xy[0], self._recover_start_xy[1])
                if self._recover_start_xy is not None
                else 0.0
            )
            ego_center_risk = self._traffic_risk(obs.ego.x, obs.ego.y) if self.traffic_map.has_dynamic_traffic else 0.0
            ego_rear_risk = (
                self._traffic_risk(obs.ego.x - c_y * 2.2, obs.ego.y - s_y * 2.2)
                if self.traffic_map.has_dynamic_traffic
                else 0.0
            )
            ego_body_risk = self._body_traffic_risk(obs.ego.x, obs.ego.y, obs.ego.yaw) if self.traffic_map.has_dynamic_traffic else 0.0
            if (
                self.traffic_map.has_dynamic_traffic
                and self._recover_gap_wait_s < 8.5
                and ego_center_risk < 0.65
                and ego_rear_risk < 0.90
            ):
                rp_x, rp_y = obs.ego.x - c_y * 3.2, obs.ego.y - s_y * 3.2
                rp2_x, rp2_y = obs.ego.x - c_y * 4.5, obs.ego.y - s_y * 4.5
                rear_risk_rev = max(self._traffic_risk(rp_x, rp_y), self._traffic_risk(rp2_x, rp2_y))
                if rear_risk_rev >= 0.45:
                    safe_rg, ttc_rg = self.traffic_map.evaluate_crossing_gap(
                        (rp_x, rp_y),
                        self._snap_moving_npcs,
                        obs.used_time,
                        current_frame=frame_id,
                        lookahead_s=5.0,
                        safe_radius_m=5.5,
                        reg=self._primary_restricted,
                    )
                    if not safe_rg:
                        self._recover_gap_wait_s += dt
                        return (
                            PlanCmd(
                                mode="HOLD",
                                target_speed=0.0,
                                stop_dist=0.0,
                                gear=1,
                                reason=f"22_rev_gap_wait(ttc={ttc_rg:.1f}s)",
                            ),
                            None,
                        )
            self._recover_s += dt
            in_npc_lane = ego_body_risk >= 0.50
            # 至少等待 0.30s 让后台安全线程刷新真实后视帧；动态场景位于 NPC 车道内时直倒穿越至安全区！
            vo_rev = predict_dynamic_npc_risk(
                obs.ego.x,
                obs.ego.y,
                obs.ego.yaw,
                obs.ego.speed,
                self._snap_moving_npcs,
                current_time=obs.used_time,
                current_frame=frame_id,
                horizon_s=2.0,
            )
            static_rear_rev = bool(getattr(self, "_recover_static_rear", False))
            rear_lim = 1.55 if static_rear_rev else (2.50 if in_npc_lane else (3.60 if self.traffic_map.has_dynamic_traffic else 2.50))
            rear_blocked = (self._recover_s >= 0.30) and (self._rear_clr_m < rear_lim or ((not in_npc_lane) and vo_rev["rear_threat"]))
            base_back_m = 4.0 if self._spot_recover_count >= 2 else 2.8
            target_back_m = min(base_back_m, float(getattr(self, "_recover_target_back_m", base_back_m)))
            done_back = (
                (backed_m >= 6.4 or self._recover_s >= 12.0)
                if in_npc_lane
                else (backed_m >= target_back_m or self._recover_s >= 6.4)
            )
            if done_back or rear_blocked:
                # 倒车到位后必须先在 R 挡柔刹稳停至 <=0.22 m/s 再切回 D 挡，彻底根除带后溜速度挂前进挡产生 +15m/s² 冲击与倒滑碰擦！
                if obs.ego.speed > 0.22 and self._recover_s < 8.0:
                    return (
                        PlanCmd(mode="HOLD", target_speed=0.0, stop_dist=0.0, gear=2, reason="22_rev_settle"),
                        None,
                    )
                self._recover_s = 0.0
                self._recover_gap_wait_s = 0.0
                self._blocked_hold_s = 0.0
                self._post_recover_grace_s = 1.4
                if self._recover_return_state == "SAFE_APPROACH":
                    self.state = "SAFE_APPROACH"
                elif self._recover_return_state == "EXIT_TO_SAFE_STOP":
                    self.state = "PRE_REPORT_STOP"
                elif self._recover_return_state == "DETOUR" and getattr(self, "_detour_return_state", "PATROL_SWEEP") == "CLOSEUP":
                    # CLOSEUP 期间触发闪避 DETOUR 后遇阻倒车：直接返回 CLOSEUP 重排目标，彻底根除 085746.log 55s 死循环！
                    self._detour_return_state = "PATROL_SWEEP"
                    self._active_closeup_id = None
                    self.state = "CLOSEUP"
                elif self._recover_return_state == "CLOSEUP":
                    # 若距目标仍 >4.6m 且重试次数 <2，注入新阻挡物（第 2 次自动翻转对侧视角）继续补拍，绝不轻易丢弃违停车！
                    tid_cur = self._active_closeup_id
                    xy_cur = self._snap_track_xy.get(tid_cur) if tid_cur is not None else None
                    retries = self._closeup_retries.get(tid_cur, 0) if tid_cur is not None else 99
                    if (
                        self._spot_recover_count <= 2
                        and tid_cur is not None
                        and xy_cur is not None
                        and tid_cur not in self._snap_done_ids
                        and self._closeup_min_dist > 5.8
                        and dist(obs.ego.x, obs.ego.y, xy_cur[0], xy_cur[1]) > 5.8
                        and retries < 1
                        and self._plan_closeup_for_xy(
                            obs,
                            tid_cur,
                            xy_cur[0],
                            xy_cur[1],
                            extra_blocker_xy=self._recover_blocker_xy,
                            flip_side=True,
                        )
                    ):
                        self._closeup_retries[tid_cur] = retries + 1
                        self._closeup_elapsed_s = 0.0
                    else:
                        self._active_closeup_id = None
                    self.state = "CLOSEUP"
                elif (
                    (not rear_blocked)
                    and self._spot_recover_count <= 2
                    and int(getattr(self, "_zone_recover_streaks", 0)) <= 2
                    and self._plan_detour_around_front(obs, frame_id, extra_blocker_xy=self._recover_blocker_xy, rejoin_ahead_m=16.5)
                ):
                    self.state = "DETOUR"
                elif self._interior_done and not self._using_safe_inner_ring:
                    # 阶段二内部穿行若遇双车死角受阻 >=2 次，立刻转入 NBV+TSP 定向补拍从开阔侧逐一读清，绝不原地死磕！
                    self._spot_recover_count = 0
                    pending = [tid for tid in self._snap_pending_ids if tid not in self._closeup_visited and tid not in self._snap_done_ids]
                    if pending and obs.used_time < t_closeup_cutoff and self._enqueue_nbv_closeup(obs, pending):
                        self.state = "CLOSEUP"
                        print(f"[2.2 SKIP->CLOSEUP] 内部段受阻 -> 切 NBV+TSP 补拍队列 {self._closeup_queue}", flush=True)
                    else:
                        self._enter_safe_exit_or_stop(obs)
                else:
                    # 外围段/安全内环同处受阻 >=2 次直接跳过死角段（若 8.5m 邻域累计 >=3 次受阻则要求跳出该阻塞带 >=9.5m 或直接转入补拍，根除 7 连 DETOUR 死循环！）
                    self._spot_recover_count = 0
                    z_streaks = int(getattr(self, "_zone_recover_streaks", 0))
                    z_anc_jmp = getattr(self, "_zone_recover_anchor", None)
                    min_jump_s = 20.0 if z_streaks >= 3 else 14.0
                    cur_s = self._patrol_s[min(self._patrol_hint, len(self._patrol_s) - 1)] if self._patrol_s else 0.0
                    jumped = False
                    if z_streaks < 4:
                        for idx in range(self._patrol_hint, len(self._patrol_path)):
                            if self._patrol_s[idx] - cur_s < min_jump_s:
                                continue
                            if z_streaks >= 3 and z_anc_jmp is not None:
                                if dist(self._patrol_path[idx][0], self._patrol_path[idx][1], z_anc_jmp[0], z_anc_jmp[1]) < 9.5:
                                    continue
                            self._patrol_hint = idx
                            jumped = True
                            break
                    if jumped:
                        self.state = "PATROL_SWEEP"
                        print(f"[2.2 SKIP] 同处双车受阻 -> 跳过死角段，推进巡检点 #{self._patrol_hint}", flush=True)
                    else:
                        pending = [tid for tid in self._snap_pending_ids if tid not in self._closeup_visited and tid not in self._snap_done_ids]
                        self._interior_done = True
                        if pending and obs.used_time < t_closeup_cutoff and self._enqueue_nbv_closeup(obs, pending):
                            self.state = "CLOSEUP"
                            print(f"[2.2 SKIP->CLOSEUP] 巡检死角逃逸 -> 直接切入 NBV+TSP 补拍 {self._closeup_queue}", flush=True)
                        else:
                            self._enter_safe_exit_or_stop(obs)
                return PlanCmd(mode="HOLD", target_speed=0.0, gear=1, reason="22_recover_done"), None
            # 动态场景处于 NPC 车道内时回正方向盘直线快穿至安全区，否则中度打轮 2.0m 丝滑摆头
            lat_off = 0.0 if (in_npc_lane and backed_m >= 0.8) else (2.0 * self._recover_steer_side)
            bx = obs.ego.x - c_y * 6.0 - s_y * lat_off
            by = obs.ego.y - s_y * 6.0 + c_y * lat_off
            return (
                PlanCmd(
                    mode="PARK",
                    target_speed=1.95 if in_npc_lane else 1.50,
                    speed_ceiling=self.cfg.hard_speed_ceiling_mps,
                    lookahead=(bx, by),
                    path_yaw=wrap_pi(obs.ego.yaw + math.pi),
                    has_rev_ref=True,
                    gear=2,
                    reason=f"22_recover_rev({backed_m:.1f}m)",
                ),
                None,
            )

        # ---------- 阶段 2.5：动态绕障 ----------
        if self.state == "DETOUR":
            self._detour_elapsed_s += dt
            if self._using_safe_inner_ring:
                self._ring_patrol_elapsed_s = float(getattr(self, "_ring_patrol_elapsed_s", 0.0)) + dt
            cmd, self._detour_hint, rem = self.bridge.track_polyline_cmd(
                obs,
                self._detour_path,
                self._detour_s,
                self._detour_hint,
                target_speed=1.95,
                loop=False,
                stop_at_end=False,
                reason="22_detour",
            )
            if rem <= 1.8 or self._detour_elapsed_s >= 14.0:
                if getattr(self, "_detour_return_state", "PATROL_SWEEP") == "CLOSEUP":
                    self._detour_return_state = "PATROL_SWEEP"
                    self.state = "CLOSEUP"
                    return PlanCmd(mode="HOLD", target_speed=0.0, gear=1, reason="22_evade_to_closeup"), None
                # 仅在局部前向窗口 [patrol_hint, rejoin_idx + 25] 内重投影汇入，绝不跨半个闭环误跳到终边末点！
                if self._patrol_path:
                    start_search = min(self._patrol_hint, len(self._patrol_path) - 1)
                    end_search = min(len(self._patrol_path), max(start_search + 28, self._detour_rejoin_idx + 25))
                    nearest_idx = min(
                        range(start_search, end_search),
                        key=lambda i: dist(obs.ego.x, obs.ego.y, self._patrol_path[i][0], self._patrol_path[i][1]),
                    )
                    if dist(obs.ego.x, obs.ego.y, self._patrol_path[nearest_idx][0], self._patrol_path[nearest_idx][1]) <= 12.0:
                        self._patrol_hint = max(self._patrol_hint, nearest_idx)
                    else:
                        self._patrol_hint = max(self._patrol_hint, min(self._detour_rejoin_idx, len(self._patrol_path) - 1))
                self.state = "PATROL_SWEEP"
            return self._apply_visual_yield(obs, cmd, dt, frame_id), None

        # ---------- 阶段 3：低置信度目标定向补拍 ----------
        if self.state == "CLOSEUP":
            if self._active_closeup_id is None:
                self._closeup_elapsed_s = 0.0
                while self._closeup_queue:
                    flow_s = (
                        self.traffic_map.estimate_npc_flow_sense(self._primary_restricted)
                        if (self.traffic_map.has_dynamic_traffic and self._primary_restricted is not None)
                        else 0
                    )
                    if flow_s != 0 and self._primary_restricted is not None:
                        ang_ego = math.atan2(obs.ego.y - self._primary_restricted.y, obs.ego.x - self._primary_restricted.x)

                        def _ring_key_22(qi: int) -> tuple[int, float]:
                            tid_q = self._closeup_queue[qi]
                            xy_q = self._snap_track_xy.get(tid_q)
                            if xy_q is None:
                                return (2, 1e6)
                            high_ev = self._snap_track_plaque.get(tid_q, 0) >= 1 or self._snap_track_sf.get(tid_q, 0) >= 10
                            ang_q = math.atan2(xy_q[1] - self._primary_restricted.y, xy_q[0] - self._primary_restricted.x)
                            da = ((ang_ego - ang_q) if flow_s < 0 else (ang_q - ang_ego)) % (2.0 * math.pi)
                            if da > 2.0 * math.pi - 0.25:
                                da = 0.0
                            return (0 if high_ev else 1, da * 20.0 + dist(obs.ego.x, obs.ego.y, xy_q[0], xy_q[1]) * 0.25)

                        tid = self._closeup_queue.pop(min(range(len(self._closeup_queue)), key=_ring_key_22))
                    else:
                        tid = self._closeup_queue.pop(0)
                    self._closeup_visited.add(tid)
                    xy = self._snap_track_xy.get(tid)
                    if xy is not None and not self._is_target_covered(tid):
                        if self._plan_closeup_for_xy(obs, tid, xy[0], xy[1]):
                            self._spot_recover_count = 0
                            break
                if self._active_closeup_id is None:
                    # 第一轮 NBV+TSP 补拍后若时间充裕 (<142s) 且禁停区仍有未读清车，允许换对侧再补拍 1 轮，冲击 4/4=1000 满分！
                    if self._closeup_pass_count < 1 and obs.used_time < 142.0:
                        still_unread = [tid for tid in self._snap_pending_ids if not self._is_target_covered(tid)]
                        if still_unread and self._enqueue_nbv_closeup(obs, still_unread):
                            self._closeup_pass_count += 1
                            self._closeup_visited.clear()
                            while self._closeup_queue:
                                tid = self._closeup_queue.pop(0)
                                self._closeup_visited.add(tid)
                                xy = self._snap_track_xy.get(tid)
                                if xy is not None and not self._is_target_covered(tid):
                                    if self._plan_closeup_for_xy(obs, tid, xy[0], xy[1], flip_side=True):
                                        break
                    if self._active_closeup_id is None:
                        self._enter_safe_exit_or_stop(obs)
            if self.state == "CLOSEUP":
                # 合法等待 NPC 间隙（22_gap_wait / 22_vo_yield）期间暂停卡滞与超时计数，杜绝高密度 NPC 场景误弃目标！
                waiting_npc_gap = (self._gap_wait_s > 0.0) or getattr(self, "_npc_yield_active", False)
                if not waiting_npc_gap:
                    self._closeup_elapsed_s += dt
                if (
                    waiting_npc_gap
                    or self._closeup_anchor_xy is None
                    or dist(obs.ego.x, obs.ego.y, self._closeup_anchor_xy[0], self._closeup_anchor_xy[1]) >= 0.55
                ):
                    self._closeup_anchor_xy = (obs.ego.x, obs.ego.y)
                    self._closeup_stuck_s = 0.0
                else:
                    self._closeup_stuck_s += dt
                xy_tgt = self._snap_track_xy.get(self._active_closeup_id) if self._active_closeup_id is not None else None
                d_tgt = dist(obs.ego.x, obs.ego.y, xy_tgt[0], xy_tgt[1]) if xy_tgt is not None else 0.0
                if xy_tgt is not None and d_tgt < self._closeup_min_dist:
                    self._closeup_min_dist = d_tgt
                cu_speed = 2.55 if d_tgt > 9.5 else (1.65 if d_tgt > 6.5 else 1.35)
                cmd, self._detour_hint, rem = self.bridge.track_polyline_cmd(
                    obs,
                    self._detour_path,
                    self._detour_s,
                    self._detour_hint,
                    target_speed=cu_speed,
                    loop=False,
                    stop_at_end=False,
                    reason=f"22_closeup#{self._active_closeup_id}",
                )
                done_ocr = self._is_target_covered(self._active_closeup_id)
                cu_timeout = 21.0
                if rem <= 1.4 or done_ocr or self._closeup_elapsed_s >= cu_timeout or self._closeup_stuck_s >= 6.5:
                    self._active_closeup_id = None
                    self._closeup_stuck_s = 0.0
                return self._apply_visual_yield(obs, cmd, dt, frame_id), None

        # ---------- 阶段 3.5：驶离 NPC 走廊进入安全驻停位 ----------
        if self.state == "EXIT_TO_SAFE_STOP":
            self._safe_exit_elapsed_s += dt
            cmd, self._safe_exit_hint, rem = self.bridge.track_polyline_cmd(
                obs,
                self._safe_exit_path,
                self._safe_exit_s,
                self._safe_exit_hint,
                target_speed=2.00,
                loop=False,
                stop_at_end=True,
                reason="22_safe_exit",
            )
            if rem <= 1.0 or self._safe_exit_elapsed_s >= 9.0 or self._traffic_risk(obs.ego.x, obs.ego.y) < 0.15:
                self.state = "PRE_REPORT_STOP"
            else:
                return self._apply_visual_yield(obs, cmd, dt, frame_id), None

        # ---------- 阶段 3.8：先纯轻刹稳停至完全静止 (v<=0.02m/s, 严禁给正油门！)，再汇总上报 ----------
        if self.state == "PRE_REPORT_STOP":
            if obs.ego.speed > 0.02:
                return (
                    PlanCmd(
                        mode="HOLD",
                        target_speed=0.0,
                        stop_dist=0.0,
                        gear=1,
                        reason="22_pre_report_stop",
                    ),
                    None,
                )
            self._final_output = self._finalize_report(metacar_mod, obs.used_time)
            self.state = "HOLD_REPORT"

        # ---------- 阶段 4：D 挡轻刹稳停后持续上报（避免 2.2 末帧 P 挡棘爪机械冲击） ----------
        return (
            PlanCmd(
                mode="HOLD",
                target_speed=0.0,
                gear=1,
                reason=f"22_hold_report(n={len(self._reported_ids)})",
            ),
            self._final_output,
        )
