"""任务 2.3：功能区合规审查状态机（入口规则多帧锁读 + 纯视觉蛇形巡检 + 颜色/车型抗干扰分类 + 逐规则分组上报）。

基于阶段一真实抓包的关键设计：
1. 入口龙门规则牌在 `t=0` 为纯黑贴图（约 1.5~3.5s 加载完成），状态机先稳守入口前视锁读，
   用 PP-OCRv6 精确读出全部规则行（如 `R01 不允许蓝色小轿车`、`R02 禁止三轮车`），原样保留 `R01`/`R02` 编号；
2. 50×50m 功能区无 `obstacles` 真值，且地板呈亮蓝紫色 + 含红水马/交通锥 + 含无标移动干扰 SUV：
   - 用 `WorldVehicleTracker` 实现全覆盖 11m 蛇形巡检 + 视觉避障绕行 + 过滤移动 NPC SUV；
   - 颜色分类自动屏蔽蓝紫地板与车顶黄牌，准确区分钴蓝轿车、红车、金褐色车、绿蓬三轮车；
   - 车型分类融合 YOLO 类别 + 针孔 3D 物理尺寸先验识别三轮车/轿车/货车/客车/摩托；
3. 按每条规则独立计算违规列表并去重（无违规的规则亦显式上报 `sticker_ids=[]` 以拿满 Ar=Br=0 -> 1.0）。
"""

from __future__ import annotations

import math
import re
import threading
from collections import defaultdict
from typing import Any, Sequence

from ..config import VLAConfig
from ..core.bezier_motion import (
    plan_cubic_bezier_npc_dodge,
    plan_cubic_bezier_static_bypass,
    prepend_cubic_bezier_leadin,
)
from ..core.camera_proj import CameraCalibration
from ..core.control_bridge import (
    FrameObservation,
    PlanCmd,
    StaticBox2D,
    VLAControlBridge,
    cumulative_arc_lengths,
    dist,
    resample_polyline,
    wrap_pi,
)
from ..core.local_llm import OfflineLocalLLM
from ..core.ocr_engine import AsyncOCRWorker, OfflineOCREngine
from ..core.open_vocab_vlm import OfflineOpenVocabVLM
from ..core.planner_2d import CampusPlanner2D
from ..core.text_parser import ComplianceRule, normalize_compliance_ocr_text, parse_compliance_rules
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
    build_function_zone_fence_boxes,
    build_heading_leadout_arc,
    build_perimeter_and_interior_patrol,
    build_serpentine_patrol_path,
    plan_nbv_tsp_tour,
)


class TaskFunctionZone(BaseVLATask):
    """任务 2.3：功能区合规审查。"""

    TASK_NAME = "2.3_function_zone"

    def __init__(
        self,
        bridge: VLAControlBridge,
        ocr: OfflineOCREngine,
        detector: YOLOv8ONNXDetector,
        cfg: VLAConfig,
    ) -> None:
        super().__init__(bridge, ocr, detector, cfg)
        self.state = "READ_RULES"
        self.vlm = OfflineOpenVocabVLM(require_gpu=cfg.require_gpu)
        self.llm = OfflineLocalLLM()
        self.traffic_map = DynamicTrafficMap()
        self.tracker = WorldVehicleTracker(
            detector=detector,
            ocr=ocr,
            regions=bridge.regions,
            yaw_sign=cfg.yaw_sign,
            expected_id_prefix=None,
            vlm=self.vlm,
            traffic_map=self.traffic_map,
        )
        print(
            f"[2.3 MODELS] MobileCLIP2-S0={getattr(self.vlm, 'backend_tag', 'OK' if self.vlm.available else 'OFF')} "
            f"| Qwen2.5-0.5B={'OK' if self.llm.available else 'OFF'}",
            flush=True,
        )
        self.planner = CampusPlanner2D(bridge.buildings, resolution=0.80, inflate_m=1.65, soft_buffer_m=0.8)
        self._fence_walls: list[StaticBox2D] = []
        self._yield_persist_s: float = 0.0

        # 入口规则牌多帧投票
        self._rule_votes: dict[str, float] = defaultdict(float)
        self._rule_hits: dict[str, int] = defaultdict(int)
        self._rules: list[ComplianceRule] = []
        self._read_start_xy: Point2D | None = None
        self._read_init_yaw: float = 0.0
        self._last_rule_dbg_s: float = -10.0

        # 巡检、避障、倒车脱困与补拍状态
        self._patrol_path: list[Point2D] = []
        self._patrol_s: list[float] = []
        self._patrol_hint: int = 0
        self._interior_wps: list[Point2D] = []
        self._interior_done: bool = False
        self._detour_path: list[Point2D] = []
        self._detour_s: list[float] = []
        self._detour_hint: int = 0
        self._detour_rejoin_idx: int = 0
        self._detour_return_state: str = "PATROL_SWEEP"
        self._detour_elapsed_s: float = 0.0
        self._unread_crops_dir: Any | None = None
        self._blocked_hold_s: float = 0.0
        self._recover_s: float = 0.0
        self._recover_start_xy: Point2D | None = None
        self._recover_steer_side: float = 1.0
        self._recover_return_state: str = "PATROL_SWEEP"
        self._recover_blocker_xy: Point2D | None = None
        self._last_recover_xy: Point2D | None = None
        self._spot_recover_count: int = 0
        self._post_recover_grace_s: float = 0.0
        self._closeup_elapsed_s: float = 0.0
        self._closeup_min_dist: float = float("inf")
        self._closeup_queue: list[int] = []
        self._nbv_plan_map: dict[int, tuple[Point2D, Point2D]] = {}
        self._active_closeup_id: int | None = None
        self._raw_rule_text: str = ""
        self._llm_thread: threading.Thread | None = None
        self._closeup_visited: set[int] = set()
        self._closeup_retries: dict[int, int] = {}
        self._closeup_pass_count: int = 0
        self._final_output: Any | None = None
        self._tracker_lock = threading.Lock()
        # 统一高频两线程架构（彻底消除重复 _safety_det 争核）：
        # 1) _vision_worker：4 路并行无自旋 YOLOv8n (~13~15Hz)，单次推理同步产出全向追踪 + 前/后/转弯内侧安全净距；
        # 2) _recog_worker：无自旋低并发异步 MobileCLIP2 + PP-OCRv6 识读回写。
        self._safety_det = None
        self._safety_worker = None
        self._vision_worker = AsyncOCRWorker(self._worker_run, name="vla_23_vision")
        self._recog_worker = AsyncOCRWorker(self._worker_recog, name="vla_23_recog")
        self._track_cycles: int = 0
        self._track_t0: float | None = None
        self._front_clr_m: float = float("inf")
        self._front_clr_tag: str = ""
        self._front_blocker_xy: Point2D | None = None
        self._rear_clr_m: float = float("inf")
        self._snap_static_obs: list[StaticBox2D] = []
        self._snap_static_centers: list[Point2D] = []
        self._snap_unread_centers: list[Point2D] = []
        self._snap_done_ids: set[int] = set()
        self._snap_confirmed_xys: list[Point2D] = []
        self._snap_compliant_xys: list[Point2D] = []
        self._snap_track_xy: dict[int, Point2D] = {}
        self._snap_track_plaque: dict[int, int] = {}
        self._snap_track_sf: dict[int, int] = {}
        self._snap_track_best_depth: dict[int, float] = {}
        self._snap_track_static_conf: dict[int, bool] = {}
        self._snap_track_suspect: dict[int, bool] = {}
        self._snap_track_likely_viol: dict[int, bool] = {}
        self._snap_uncovered_rule_tids: set[int] = set()
        self._snap_pending_ids: list[int] = []
        self._snap_moving_npcs: list[tuple[float, float, float, float, float, int]] = []
        self._known_blockers: list[Point2D] = []
        self._closeup_stuck_s: float = 0.0
        self._closeup_anchor_xy: Point2D | None = None
        self._move_stuck_s: float = 0.0
        self._rear_static_s: float = 0.0
        self._rear_static_ref_m: float = float("inf")
        self._rear_wait_s: float = 0.0
        self._recover_target_back_m: float = 2.8
        self._recover_static_rear: bool = False
        # 阶段一在线动态 NPC 巡检学习状态
        self._obs_stage_pt: Point2D | None = None
        self._obs_hold_s: float = 0.0
        self._obs_total_s: float = 0.0
        self._using_safe_inner_ring: bool = False
        self._gap_wait_s: float = 0.0
        self._recover_gap_wait_s: float = 0.0
        self._npc_yield_active: bool = False
        self._vo_yield_latch_s: float = 0.0
        self._max_rule_codes_seen: int = 0
        self._rule_code_votes: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self._rule_code_hits: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._rule_code_objs: dict[str, dict[str, ComplianceRule]] = defaultdict(dict)
        self._safe_exit_path: list[Point2D] = []
        self._safe_exit_s: list[float] = []
        self._safe_exit_hint: int = 0
        self._safe_exit_elapsed_s: float = 0.0
        # P1 漏角补扫 / 同向顺流 / 局部横向避让 / 实测偏航率圆弧预测
        self._snap_gap_ids: list[int] = []
        self._snap_all_rules_matched: bool = True
        self._visit_pts: list[Point2D] = []
        self._gap_sweep_done: bool = False
        self._gap_sweep_active: bool = False
        self._ring_reg: StaticBox2D | None = None
        self._ring_hlhw: tuple[float, float] | None = None
        self._ring_sense: int = -1
        self._flow_checked: bool = False
        self._prev_yaw: float | None = None
        self._prev_yaw_t: float = 0.0
        self._yaw_rate: float = 0.0

    def close(self) -> None:
        if self._safety_worker is not None:
            self._safety_worker.close()
        self._vision_worker.close()
        self._recog_worker.close()

    def _worker_recog(self, job: dict[str, Any]) -> None:
        self.tracker.run_recognition_jobs(job, lock=self._tracker_lock)
        return None

    def _traffic_risk(self, x: float, y: float) -> float:
        return self.traffic_map.combined_risk_at(x, y, self._ring_reg)

    def _body_traffic_risk(self, x: float, y: float, yaw: float) -> float:
        return self.traffic_map.body_risk_at(x, y, yaw, self._ring_reg)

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
        )
        self._front_clr_m = f_clr
        self._front_clr_tag = f_tag
        self._front_blocker_xy = f_blk
        if job["want_rear"]:
            self._rear_clr_m = r_clr
        return None

    def _worker_run(self, job: dict[str, Any]) -> Any:
        kind = job["kind"]
        if kind == "rules":
            hits = []
            allow_edge = bool(job.get("allow_edge", False))
            for role, bgr, w in job["imgs"]:
                _, lines, conf, b_box = self.ocr.read_signboard(bgr, try_flip=True, min_board_area=900)
                if not lines or conf < 0.65:
                    continue
                if (not allow_edge) and b_box is not None and (b_box[1] <= 3 or b_box[0] <= 3 or b_box[2] >= w - 3):
                    continue
                hits.append((role, lines, conf))
            return {"kind": "rules", "hits": hits} if hits else None

        if kind == "patrol":
            obs_only = bool(job.get("observe_only", False))
            recog_pkg: dict[str, Any] | None = None
            t_u = job.get("used_time")
            if self._track_t0 is None and t_u is not None:
                self._track_t0 = float(t_u)
            self._track_cycles += 1
            prio_ids: set[int] = set(self._snap_uncovered_rule_tids)
            if self._active_closeup_id is not None:
                prio_ids.add(self._active_closeup_id)
            # 4 路并行 YOLO 在锁外运行，仅在 <1ms 关联/快照阶段持锁，零阻塞 _recog_worker 回写；原生 GPU OCR 下单周期预算提升至 4 路
            ocr_b = 4 if (self.ocr is not None and str(getattr(self.ocr, "backend_tag", "")).startswith("GPU:")) else 3
            recog_pkg = self.tracker.update_tracks_fast(
                job["ego_x"],
                job["ego_y"],
                job["ego_yaw"],
                job["frames"],
                job["cams"],
                job["frame_id"],
                run_ocr=(not obs_only),
                classify_attributes=(not obs_only),
                ocr_budget=(0 if obs_only else ocr_b),
                enable_far_recall=(not obs_only),
                priority_track_ids=prio_ids,
                timestamp=t_u,
                wide_turn_corridor=bool(job.get("wide_turn", False)),
                turn_side=job.get("turn_side"),
                steer_signed=float(job.get("steer_signed", 0.0)),
                ego_speed=float(job.get("ego_speed", 0.0)),
                check_parking_lines=False,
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
                # 仅将已确权静态停放车纳入静物中心表，杜绝刚出现 2 帧的移动 NPC 被误判为静物而触发盲目绕障/倒车！
                self._snap_static_centers = [
                    (t.x, t.y)
                    for t in self.tracker.tracks
                    if t.static_confirmed
                    or ((not t.is_moving_npc) and t.seen_frames >= 6 and t.kalman_speed < 0.8 and t.max_disp < 1.5)
                ]
                self._snap_done_ids = {
                    t.track_id for t in self.tracker.tracks if self.tracker.is_id_reliably_confirmed(t)
                }
                hi_conf = [
                    t
                    for t in self.tracker.tracks
                    if self.tracker.is_id_reliably_confirmed(t) and t.best_id()[1] >= 1.8
                ]
                hi_xys = [(t.x, t.y) for t in hi_conf]
                # 同步纳入 5.0m 内同编号车头/车尾簇（如 #02 与 #22 同为 C-03），根除对已锁三轮车另一端克隆簇 (#19) 做 22s 掉头补拍！
                for t in self.tracker.tracks:
                    if t.is_moving_npc or t in hi_conf:
                        continue
                    tid_s, tsc = t.best_id()
                    if tid_s is not None and tsc >= 0.65:
                        if any(hc.best_id()[0] == tid_s and dist(t.x, t.y, hc.x, hc.y) <= 5.0 for hc in hi_conf):
                            hi_xys.append((t.x, t.y))
                self._snap_confirmed_xys = hi_xys
                self._snap_track_xy = {t.track_id: (t.x, t.y) for t in self.tracker.tracks if not t.is_moving_npc}
                self._snap_track_plaque = {t.track_id: t.has_plaque_hits for t in self.tracker.tracks if not t.is_moving_npc}
                self._snap_track_sf = {t.track_id: t.seen_frames for t in self.tracker.tracks if not t.is_moving_npc}
                self._snap_track_best_depth = {t.track_id: t.best_depth_m for t in self.tracker.tracks if not t.is_moving_npc}
                self._snap_track_static_conf = {t.track_id: t.static_confirmed for t in self.tracker.tracks if not t.is_moving_npc}
                self._snap_track_suspect = {
                    t.track_id: self._track_may_violate_any_rule(t)
                    for t in self.tracker.tracks
                    if not t.is_moving_npc
                }
                # 排除已确权车辆 3.4m 内残影及已确认合规车，让已解决路段恢复满速巡检以抢夺时间附加分！
                self._snap_unread_centers = [
                    (t.x, t.y)
                    for t in self.tracker.tracks
                    if (not t.is_moving_npc)
                    and (not self.tracker.is_id_reliably_confirmed(t))
                    and self._snap_track_suspect.get(t.track_id, True)
                    and (t.has_plaque_hits >= 1 or t.best_depth_m <= 11.0)
                    and all(dist(t.x, t.y, cx, cy) > 3.4 for cx, cy in hi_xys)
                ]
                self._snap_track_likely_viol = {
                    t.track_id: self._track_likely_violates_rule(t)
                    for t in self.tracker.tracks
                    if not t.is_moving_npc
                }
                self._snap_compliant_xys = [
                    (t.x, t.y)
                    for t in self.tracker.tracks
                    if (not t.is_moving_npc) and (not self._snap_track_suspect.get(t.track_id, True))
                ]
                self._snap_pending_ids = [
                    t.track_id for t in self.tracker.pending_closeup_targets(job["ego_x"], job["ego_y"])
                ]
                # 漏角补扫/补拍门禁：功能区外围的静止未读车（即使 plq==0）也进入第二轮；
                # 同步剔除已学 NPC 走廊残影 (如 #19 @(11.8,11.9))、已确权合规车 3.2m 内克隆簇 (如棕车旁 #13) 与同车 3.8m 重复簇！
                raw_gap = [
                    t
                    for t in self.tracker.tracks
                    if (not t.is_moving_npc)
                    and t.needs_closeup_ocr
                    and t.seen_frames >= 3
                    and t.best_depth_m <= 12.8
                    and (
                        t.static_confirmed
                        or (t.max_disp < 2.8 and t.seen_frames >= 6)
                        or (t.seen_frames >= 10 and t.has_plaque_hits >= 1 and t.kalman_speed < 0.8)
                    )
                    and (self.tracker.fz_inner_ratio(t) is not None)
                    and (not self.tracker.is_inner_ghost(t))
                    and not (
                        self.traffic_map.has_dynamic_traffic
                        and t.best_id()[1] < 0.8
                        and (not t.static_confirmed)
                        and t.seen_frames < 10
                        and self._traffic_risk(t.x, t.y) >= 0.50
                    )
                    and all(dist(t.x, t.y, cx, cy) > 3.8 for cx, cy in self._snap_confirmed_xys)
                    and (
                        t.has_plaque_hits >= 1
                        or all(dist(t.x, t.y, gx, gy) > 3.2 for gx, gy in self._snap_compliant_xys)
                    )
                ]
                raw_gap.sort(key=lambda t: (t.has_plaque_hits > 0, t.seen_frames, -t.best_depth_m), reverse=True)
                kept_pts = [self._snap_track_xy[tid] for tid in self._snap_pending_ids if tid in self._snap_track_xy]
                dedup_gap: list[int] = []
                for t in raw_gap:
                    if t.track_id in self._snap_pending_ids:
                        continue
                    if all(dist(t.x, t.y, px, py) > 3.4 for px, py in kept_pts):
                        dedup_gap.append(t.track_id)
                        kept_pts.append((t.x, t.y))
                self._snap_gap_ids = dedup_gap
                # 检查是否每条 FORBID 规则目前在场内均至少检出 1 辆匹配候选车，并标记“当前 0 确权命中的空缺规则”对应待补拍轨（如 500 分独苗三轮车！）
                uncovered_tids: set[int] = set()
                if self._rules:
                    all_m = True
                    for rule in self._rules:
                        if rule.mode != "FORBID":
                            continue
                        matched_r = False
                        confirmed_r = False
                        rule_cand_tids: list[int] = []
                        for t in self.tracker.tracks:
                            if t.is_moving_npc or t.seen_frames < 2:
                                continue
                            b_col, b_cf = t.best_body_color()
                            s_col, _ = t.best_sticker_color()
                            vt, _ = t.best_vehicle_type()
                            col_v = s_col if rule.color_source == "sticker" else b_col
                            if (b_cf >= 0.42 or not rule.colors) and rule.violates(color=col_v, vehicle_type=vt):
                                matched_r = True
                                if t.track_id in self._snap_done_ids:
                                    confirmed_r = True
                                else:
                                    rule_cand_tids.append(t.track_id)
                        if not matched_r:
                            all_m = False
                        if not confirmed_r:
                            uncovered_tids.update(rule_cand_tids)
                    self._snap_all_rules_matched = all_m
                else:
                    self._snap_all_rules_matched = True
                self._snap_uncovered_rule_tids = uncovered_tids
            if recog_pkg and (recog_pkg.get("vlm_jobs") or recog_pkg.get("ocr_jobs")):
                if hasattr(self._recog_worker, "submit_merged_recog"):
                    self._recog_worker.submit_merged_recog(recog_pkg)
                elif hasattr(self._recog_worker, "submit"):
                    self._recog_worker.submit(recog_pkg, replace_pending=True)
        return None

    def _plan_interior_sweep(self, obs: FrameObservation, frame_id: int) -> bool:
        """阶段二：利用阶段一内围环扫已建图的全部静物车辆/水马，择优规划无碰撞覆盖功能区中心及未读车辆的内部路线。"""
        dyn_obs = list(self._snap_static_obs)
        unread_pts = list(self._snap_unread_centers)
        func_regs = [r for r in self.bridge.regions if r.kind == "FUNCTION_ZONE" and min(r.length, r.width) >= 18.0]
        if func_regs and self._interior_wps:
            # 50x50m 功能区有围栏，严格沿 _interior_wps（内缩 4.6m 后生成）用 3.8m/3.0m 静物障碍规避串联多条中心车道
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
                chain: list[Point2D] = [(obs.ego.x, obs.ego.y)]
                cur = (obs.ego.x, obs.ego.y)
                for wp in self._interior_wps:
                    cand_wp = wp
                    if any(dist(wp[0], wp[1], b.x, b.y) < 3.2 for b in dyn_obs):
                        for dy_off in (4.0, -4.0, 5.8, -5.8):
                            alt = (wp[0], wp[1] + dy_off)
                            if all(dist(alt[0], alt[1], b.x, b.y) >= 3.2 for b in dyn_obs):
                                cand_wp = alt
                                break
                    res = self.planner.plan(cur, cand_wp, extra_obstacles=plan_obs, resample_step=0.7)
                    if res.ok and len(res.points) >= 2:
                        chain.extend(res.points[1:])
                        cur = res.points[-1]
                if len(chain) >= 4:
                    self._patrol_path = resample_polyline(chain, step=0.7)
                    self._patrol_s = cumulative_arc_lengths(self._patrol_path)
                    self._patrol_hint = 0
                    print(
                        f"[2.3 INTERIOR] 基于 {len(dyn_obs)} 个静物障碍(box={box_sz}m, 未读={len(unread_pts)})规划内部穿行：总长={self._patrol_s[-1]:.1f}m",
                        flush=True,
                    )
                    return True
            return False
        if not self._interior_wps:
            return False
        chain = [(obs.ego.x, obs.ego.y)]
        cur = (obs.ego.x, obs.ego.y)
        for wp in self._interior_wps:
            res = self.planner.plan(cur, wp, extra_obstacles=dyn_obs, resample_step=0.7)
            if res.ok and len(res.points) >= 2:
                chain.extend(res.points[1:])
                cur = res.points[-1]
        if len(chain) < 4:
            return False
        self._patrol_path = resample_polyline(chain, step=0.7)
        self._patrol_s = cumulative_arc_lengths(self._patrol_path)
        self._patrol_hint = 0
        print(
            f"[2.3 INTERIOR] 基于 {len(dyn_obs)} 个已建图静物障碍规划无碰撞内部穿行：总长={self._patrol_s[-1]:.1f}m",
            flush=True,
        )
        return True

    @staticmethod
    def _is_garbled_color_rule(rule: ComplianceRule) -> bool:
        """检测如 '不允许题色小轿车' / '不允许面售小轿车' / '001不允许蓝色小帮' 这类颜色或车型尾部残缺的损坏规则，禁止其抢先锁读！"""
        if rule.colors:
            if (not rule.vehicle_types) and (not rule.forbid_unmarked):
                m_tail = re.search(r"[红蓝黄绿白黑橙紫灰粉青银棕](?:色)?\s*([\u4e00-\u9fff]{1,4})\s*$", rule.raw_text)
                if m_tail:
                    tail = m_tail.group(1)
                    valid_generic = ("车辆", "标识", "贴纸", "标签", "停放", "进入", "通行", "行驶", "入内", "停入", "以外", "之外")
                    if tail not in ("车", "标") and not any(vg in tail for vg in valid_generic):
                        return True
            return False
        if re.search(r"[^红蓝黄绿白黑橙紫灰粉青银棕颜特无有该本此全单双多杂纯浅深]色", rule.raw_text):
            return True
        if rule.vehicle_types:
            m_mid = re.search(
                r"(?:不允许|不充许|不分许|不知许|禁止|不得|严禁|不可|仅允许|只允许|仅限)\s*([\u4e00-\u9fff]{1,3})\s*(?:小?轿车|小?汽车|三轮车|货车|卡车|大巴|客车|公交车|摩托车|自行车|特种车|车辆)",
                rule.raw_text,
            )
            if m_mid:
                mid = m_mid.group(1)
                clean_mods = (
                    "任何", "所有", "一切", "各类", "全部", "停放", "停入", "进入", "通行", "行驶",
                    "大型", "小型", "电动", "工程", "社会", "外来", "机动", "非机动", "无标", "未贴",
                    "贴标", "载货", "营运", "公务", "新能源", "两轮", "三轮", "四轮", "厢式", "封闭",
                )
                if not any(mid == cm or mid in cm for cm in clean_mods):
                    return True
        return False

    @staticmethod
    def _rule_code_num(code: str) -> int:
        digits = re.sub(r"\D+", "", code or "")
        if not digits:
            return 99
        m_r0x = re.fullmatch(r"[08]0([1-9])", digits)
        if m_r0x:
            return int(m_r0x.group(1))
        return int(digits)

    def _assemble_per_code_rules(self, *, min_hits: int = 1) -> list[ComplianceRule]:
        """按每条规则序号独立聚合各帧最佳无损解析结果（自动合并 R001/R1/R01 同序号桶，彻底根除幽灵规则 R001！）。"""
        code_votes = getattr(self, "_rule_code_votes", None)
        code_hits = getattr(self, "_rule_code_hits", None)
        code_objs = getattr(self, "_rule_code_objs", None)
        if not code_votes or not code_hits or not code_objs:
            return []
        prefer_two_digit = any(
            re.fullmatch(r"R0\d", str(c).upper()) is not None for c in code_votes.keys()
        )
        by_num_votes: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        by_num_hits: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        by_num_objs: dict[int, dict[str, ComplianceRule]] = defaultdict(dict)
        for code, cand_map in code_votes.items():
            if not cand_map:
                continue
            r_num = self._rule_code_num(code)
            if r_num <= 0 or r_num > 12:
                continue
            canon_code = f"R{r_num:02d}" if (prefer_two_digit and r_num <= 9) else (
                code.upper() if str(code).upper().startswith("R") else f"R{r_num:02d}"
            )
            for sig, w_v in cand_map.items():
                obj = code_objs[code].get(sig)
                if obj is None:
                    continue
                c_sig = f"{canon_code}|{obj.mode}|{obj.colors}|{obj.vehicle_types}|{obj.forbid_unmarked}"
                by_num_votes[r_num][c_sig] += float(w_v)
                by_num_hits[r_num][c_sig] += int(code_hits[code].get(sig, 0))
                if c_sig not in by_num_objs[r_num] or obj.rule_code == canon_code:
                    by_num_objs[r_num][c_sig] = (
                        obj
                        if obj.rule_code == canon_code
                        else ComplianceRule(
                            rule_code=canon_code,
                            raw_text=obj.raw_text,
                            mode=obj.mode,
                            colors=obj.colors,
                            vehicle_types=obj.vehicle_types,
                            forbid_unmarked=obj.forbid_unmarked,
                            color_source=obj.color_source,
                            clip_prompts=obj.clip_prompts,
                        )
                    )
        assembled: list[ComplianceRule] = []
        for r_num in sorted(by_num_votes.keys()):
            cand_map = by_num_votes[r_num]
            if not cand_map:
                continue
            best_sig = max(cand_map, key=lambda k: cand_map[k])
            if by_num_hits[r_num].get(best_sig, 0) < min_hits:
                continue
            obj = by_num_objs[r_num].get(best_sig)
            if obj is not None:
                assembled.append(obj)
        return assembled

    def _try_read_rule_board(
        self,
        frames: Sequence[Any],
        cams: dict[str, CameraCalibration],
        frame_id: int,
        used_time: float = 0.0,
    ) -> list[ComplianceRule] | None:
        if not hasattr(self, "_max_rule_codes_seen"):
            self._max_rule_codes_seen = 0
        if not hasattr(self, "_rule_code_votes"):
            self._rule_code_votes = defaultdict(lambda: defaultdict(float))
            self._rule_code_hits = defaultdict(lambda: defaultdict(int))
            self._rule_code_objs = defaultdict(dict)
        # 1) 消费异步规则牌 OCR 结果
        for res in self._vision_worker.poll_all():
            if res.get("kind") != "rules":
                continue
            for role, lines, conf in res["hits"]:
                raw_multiline = "\n".join(lines)
                norm_multiline = normalize_compliance_ocr_text(raw_multiline)
                if used_time - self._last_rule_dbg_s >= 1.5:
                    self._last_rule_dbg_s = used_time
                    print(f"[2.3 RULE OCR] t={used_time:.1f}s cam={role} conf={conf:.2f} lines={lines}", flush=True)
                parsed = parse_compliance_rules(norm_multiline)
                # 抗陌生车型变体 + 防单字噪点 ('G'/'V'/'1') 污染：识别规范化后的全部 R0x 编号（含 RO1->R01 修正与跨帧编号并集），
                # 只要任意帧见过 R02 即锁死 _max_rule_codes_seen>=2，绝不在 t=9.0s 误锁单条规则丢掉 500 分！
                raw_code_hits = {
                    m.upper().replace(" ", "")
                    for m in re.findall(r"(?<![A-Za-z0-9])R\s*\d+(?!\d)", norm_multiline, flags=re.I)
                }
                if not parsed and not raw_code_hits:
                    continue
                if not hasattr(self, "_seen_rule_codes"):
                    self._seen_rule_codes = set()
                for c_hit in raw_code_hits:
                    n_hit = self._rule_code_num(c_hit)
                    if 1 <= n_hit <= 6:
                        self._seen_rule_codes.add(f"R{n_hit:02d}")
                for r_p in parsed:
                    if r_p.rule_code.upper().startswith("R"):
                        n_rp = self._rule_code_num(r_p.rule_code)
                        if 1 <= n_rp <= 6:
                            self._seen_rule_codes.add(f"R{n_rp:02d}")
                if self._seen_rule_codes:
                    max_num_seen = max(
                        (self._rule_code_num(c) for c in self._seen_rule_codes),
                        default=1,
                    )
                    self._max_rule_codes_seen = max(
                        self._max_rule_codes_seen,
                        len(self._seen_rule_codes),
                        min(max_num_seen, 6),
                    )
                # 按规则编号独立入桶投票（跳过如“不允许题色小轿车”等颜色字损坏规则，避免污染正票！）
                clean_parsed: list[ComplianceRule] = []
                for r_item in parsed:
                    r_sig = f"{r_item.rule_code}|{r_item.mode}|{r_item.colors}|{r_item.vehicle_types}|{r_item.forbid_unmarked}"
                    if self._is_garbled_color_rule(r_item):
                        self._rule_code_votes[r_item.rule_code][r_sig] += conf * 0.15
                        self._rule_code_objs[r_item.rule_code].setdefault(r_sig, r_item)
                        continue
                    clean_parsed.append(r_item)
                    self._rule_code_votes[r_item.rule_code][r_sig] += conf * (1.4 if (r_item.colors and r_item.vehicle_types) else 1.0)
                    self._rule_code_hits[r_item.rule_code][r_sig] += 1
                    self._rule_code_objs[r_item.rule_code][r_sig] = r_item

                need_codes = max(1, self._max_rule_codes_seen, len(raw_code_hits))
                has_garble = len(clean_parsed) < len(parsed)
                if not clean_parsed or has_garble or (len(clean_parsed) < need_codes and used_time < 11.5):
                    if len(raw_multiline.strip()) >= 5 and (not has_garble):
                        self._rule_votes[raw_multiline] += conf * 0.55
                    # 若通过跨帧分编号聚合，所有已见规则编号均已达成 >=2 帧无损一致确认，则立即锁定全量规则！
                    cross_ok = self._assemble_per_code_rules(min_hits=2)
                    if len(cross_ok) >= need_codes and conf >= 0.78:
                        return cross_ok
                    continue
                nums = [int("".join(ch for ch in r.rule_code if ch.isdigit()) or "1") for r in clean_parsed]
                if max(nums) > len(clean_parsed) or 1 not in nums:
                    self._rule_votes[raw_multiline] += conf * 0.35
                    continue
                sig = "\n".join(f"{r.rule_code}|{r.mode}|{r.colors}|{r.vehicle_types}|{r.forbid_unmarked}" for r in clean_parsed)
                self._rule_votes[raw_multiline] += conf * len(clean_parsed) * 1.5
                self._rule_hits[sig] += 1
                # 严禁单帧远景高置信误识（如“蓝色->紫色”）抢先锁死，必须整板 >=2 帧一致命中或每条编号均 >=2 帧无损命中！
                cross_ok = self._assemble_per_code_rules(min_hits=2)
                if (self._rule_hits[sig] >= 2 or len(cross_ok) >= need_codes) and conf >= 0.78 and len(clean_parsed) >= need_codes:
                    if len(cross_ok) >= need_codes:
                        return cross_ok
                    return clean_parsed

        # 2) 非阻塞提交前/侧/后相机图像
        if frame_id % max(2, self.cfg.ocr_interval_frames - 1) == 0 and not self._vision_worker.busy:
            imgs = []
            for cf in frames:
                cam = cams.get(str(getattr(cf, "id", "")))
                bgr = getattr(cf, "frame", None)
                if cam is not None and cam.role in ("front", "right", "left") and bgr is not None:
                    imgs.append((cam.role, bgr.copy(), cam.width))
            if imgs:
                self._vision_worker.submit(
                    {"kind": "rules", "imgs": imgs, "allow_edge": used_time >= 5.0},
                    drop_if_busy=True,
                )
        return None

    def _blind_sweep_targets(self, obs: FrameObservation) -> list[Point2D]:
        """检查功能区四侧/四角外围（如西侧 (-19,+9)、西南角 (-8,-17)）是否存在「轨迹未近距经过 (>11.2m) 且附近无检出车」的盲区，返回安全观测点 (±12.2m)。"""
        reg = self._ring_reg
        if reg is None:
            return []
        c, s = math.cos(reg.yaw_rad), math.sin(reg.yaw_rad)
        hl, hw = 0.5 * reg.length, 0.5 * reg.width
        q_hl = max(4.5, hl - min(12.8, max(4.6, 0.256 * reg.length)))
        q_hw = max(4.5, hw - min(12.8, max(4.6, 0.256 * reg.width)))

        def _w(lx: float, ly: float) -> Point2D:
            return (reg.x + lx * c - ly * s, reg.y + lx * s + ly * c)

        # 全尺度自适应探测点（50×50m 保持 (±12,±18)/(±18,±12)/四边中点；>=60m 大场地自动增加长边四分点与中心盲区点！）
        c_in_l = min(13.0, 0.52 * hl)
        c_in_w = min(13.0, 0.52 * hw)
        w_in_l = min(7.0, 0.28 * hl)
        w_in_w = min(7.0, 0.28 * hw)
        probes: list[tuple[float, float]] = (
            [(sx * (hl - c_in_l), sy * (hw - w_in_w)) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)]
            + [(sx * (hl - w_in_l), sy * (hw - c_in_w)) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)]
            + [(sx * (hl - w_in_l), 0.0) for sx in (-1.0, 1.0)]
            + [(0.0, sy * (hw - w_in_w)) for sy in (-1.0, 1.0)]
        )
        if max(hl, hw) >= 30.0:
            probes.extend(
                [(0.0, 0.0)]
                + [(sx * (0.48 * hl), sy * (hw - w_in_w)) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)]
                + [(sx * (hl - w_in_l), sy * (0.48 * hw)) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)]
            )
        out: list[Point2D] = []
        for lx, ly in probes:
            wp = _w(lx, ly)
            # 侧视相机的外围可靠检出净距为 ~8.5m（±8.6m 内环距 x=-18 约 9.4~10.6m，原 11.2m 阈值会误判西侧已被覆盖！）
            if self._visit_pts and min(dist(wp[0], wp[1], vx, vy) for vx, vy in self._visit_pts) <= 8.5:
                continue
            if any(dist(wp[0], wp[1], cx, cy) <= 7.0 for cx, cy in self._snap_confirmed_xys):
                continue
            if any(dist(wp[0], wp[1], gx, gy) <= 6.5 for gx, gy in getattr(self, "_snap_compliant_xys", ())):
                continue
            # 仅跳过已确权合规或已入队待补拍的轨迹；对 id=None 的未读角落车绝不误判为“已覆盖”而跳过查漏！
            pending_set = set(getattr(self, "_snap_pending_ids", ()))
            if any(
                tid_s in pending_set and dist(wp[0], wp[1], tx, ty) <= 6.5
                for tid_s, (tx, ty) in self._snap_track_xy.items()
            ):
                continue
            q = _w(max(-q_hl, min(q_hl, lx)), max(-q_hw, min(q_hw, ly)))
            if any(dist(q[0], q[1], b.x, b.y) < 4.5 for b in self._snap_static_obs):
                continue
            if all(dist(q[0], q[1], ox, oy) > 6.0 for ox, oy in out):
                out.append(q)
        return out

    def _plan_blind_check(self, obs: FrameObservation, max_pts: int = 3) -> bool:
        """为静态场景规划定向盲区查漏短路径（自动脱墙起步，优先探访尚无车辆检出的空侧如西侧 ±12.2m）。"""
        blind_pts = self._blind_sweep_targets(obs)
        if not blind_pts:
            return False
        cur_p = (obs.ego.x, obs.ego.y)
        start_p = cur_p
        if self._ring_reg is not None:
            rr = self._ring_reg
            cr, sr = math.cos(-rr.yaw_rad), math.sin(-rr.yaw_rad)
            elx = (cur_p[0] - rr.x) * cr - (cur_p[1] - rr.y) * sr
            ely = (cur_p[0] - rr.x) * sr + (cur_p[1] - rr.y) * cr
            if abs(elx) > 0.5 * rr.length - 3.6 or abs(ely) > 0.5 * rr.width - 3.6:
                vx, vy = rr.x - cur_p[0], rr.y - cur_p[1]
                vn = max(1e-3, math.hypot(vx, vy))
                start_p = (cur_p[0] + vx / vn * 2.5, cur_p[1] + vy / vn * 2.5)
        rem_pts = list(blind_pts)
        chain_b: list[Point2D] = [cur_p]
        c_now = start_p
        t_risk_b = self._traffic_risk if self.traffic_map.has_dynamic_traffic else None
        visited_b = 0
        while rem_pts and visited_b < max_pts:
            # 最近邻顺环串联盲区点，消除按起点距离排序导致的南北折返锯齿，确保对侧角落（如西北角红车）可被单圈顺扫覆盖
            bi = min(range(len(rem_pts)), key=lambda i: dist(c_now[0], c_now[1], rem_pts[i][0], rem_pts[i][1]))
            q = rem_pts.pop(bi)
            rb = self.planner.plan(
                c_now,
                q,
                extra_obstacles=list(self._snap_static_obs),
                resample_step=0.7,
                soft_cost_fn=t_risk_b,
                soft_cost_weight=6.0,
            )
            if rb.ok and len(rb.points) >= 2:
                dup0 = dist(chain_b[-1][0], chain_b[-1][1], rb.points[0][0], rb.points[0][1]) < 0.25
                chain_b.extend(rb.points[1:] if dup0 else rb.points)
                c_now = q
                visited_b += 1
        if len(chain_b) < 4:
            return False
        self._patrol_path = resample_polyline(_round_corners_bezier(chain_b, max_cut_m=3.2), step=0.7)
        self._patrol_s = cumulative_arc_lengths(self._patrol_path)
        self._patrol_hint = 0
        self._gap_sweep_active = True
        self._closeup_pass_count = 0
        print(
            f"[2.3 BLIND-CHECK] 定向探访 {visited_b} 处未覆盖盲区 -> 总长={self._patrol_s[-1]:.1f}m",
            flush=True,
        )
        return True

    def _plan_gap_sweep(self, obs: FrameObservation) -> bool:
        """静态场景（阶段一确认无动态 NPC）下，沿黄金外环（50×50m 即 ±12.0m，距外围车 4.5~6.5m 黄金 OCR 距）顺车头走 1 圈补齐全部外围漏读车！"""
        reg = self._ring_reg
        if reg is None:
            return False
        c, s = math.cos(reg.yaw_rad), math.sin(reg.yaw_rad)
        # 50×50m 采用 ±10.8m（内缩 28.4%）：距外围停放车 5.5~7.5m 黄金 OCR 距，同时留足转弯过冲净距杜绝擦停东南角车头！
        hl_o = max(4.5, 0.5 * reg.length - min(14.2, max(4.6, 0.284 * reg.length)))
        hw_o = max(4.5, 0.5 * reg.width - min(14.2, max(4.6, 0.284 * reg.width)))

        def _w(lx: float, ly: float) -> Point2D:
            return (reg.x + lx * c - ly * s, reg.y + lx * s + ly * c)

        raw_cw = [(+hl_o, -hw_o), (-hl_o, -hw_o), (-hl_o, +hw_o), (+hl_o, +hw_o)]
        # 若某个角点恰靠静物 <3.8m，轻微内收 1.6m 保绝对安全
        cw_w: list[Point2D] = []
        for lx, ly in raw_cw:
            pt = _w(lx, ly)
            if any(dist(pt[0], pt[1], b.x, b.y) < 3.8 for b in self._snap_static_obs):
                pt = _w(lx * 0.86, ly * 0.86)
            cw_w.append(pt)
        ccw_w = list(reversed(cw_w))

        best: tuple[float, list[Point2D]] | None = None
        for seq in (cw_w, ccw_w):
            for k in range(4):
                rot = [seq[(k + j) % 4] for j in range(4)]
                first = rot[0]
                d0 = dist(obs.ego.x, obs.ego.y, first[0], first[1])
                if d0 < 3.0:
                    continue
                ang_err = abs(wrap_pi(math.atan2(first[1] - obs.ego.y, first[0] - obs.ego.x) - obs.ego.yaw))
                score = ang_err * 18.0 + d0
                if best is None or score < best[0]:
                    best = (score, rot)
        if best is None:
            return False
        ring = best[1]
        # 从当前车头平顺切入第 1 角点，走完 4 条边后在第 4 边中段收尾（全覆盖南/西/北/东四侧且零原地掉头！），每段经 A* 避开已建图内侧静车！
        p_end = (0.5 * (ring[3][0] + ring[0][0]), 0.5 * (ring[3][1] + ring[0][1]))
        wps = [(obs.ego.x, obs.ego.y), *ring, p_end]
        obs_gap = list(self._snap_static_obs) + [
            StaticBox2D(id=f"gs_kb_{i}", name=f"gs_kb_{i}", kind="VIS_CAR", x=kx, y=ky, z=0.0, yaw_rad=0.0, length=4.8, width=4.8)
            for i, (kx, ky) in enumerate(self._known_blockers)
        ]
        chain_g: list[Point2D] = [wps[0]]
        for idx_g in range(len(wps) - 1):
            rg = self.planner.plan(wps[idx_g], wps[idx_g + 1], extra_obstacles=obs_gap, resample_step=0.7)
            if rg.ok and len(rg.points) >= 2:
                dup_g = dist(chain_g[-1][0], chain_g[-1][1], rg.points[0][0], rg.points[0][1]) < 0.25
                chain_g.extend(rg.points[1:] if dup_g else rg.points)
            else:
                chain_g.append(wps[idx_g + 1])
        path = resample_polyline(_round_corners_bezier(chain_g, max_cut_m=3.6), step=0.7)
        s_arr = cumulative_arc_lengths(path)
        self._patrol_path = path
        self._patrol_s = s_arr
        self._patrol_hint = 0
        self._gap_sweep_active = True
        self._closeup_pass_count = 0
        print(f"[2.3 GAP-SWEEP] 静态场景 A* 黄金外环补扫 ±({hl_o:.1f},{hw_o:.1f})m 总长={s_arr[-1]:.1f}m", flush=True)
        return True

    def _maybe_align_ring_flow(self, obs: FrameObservation) -> None:
        """若在环扫初段学到 NPC 环流方向与自车环扫方向相反，且车头到新顺流角点夹角 <60°（无需掉头），则重建同向顺流环。"""
        if self._flow_checked or (not self._using_safe_inner_ring) or self._ring_hlhw is None or self._ring_reg is None:
            return
        t_lim_f = max(200.0, float(getattr(obs, "time_limit", 200.0) or 200.0))
        if obs.used_time >= max(40.0, 0.22 * t_lim_f):
            self._flow_checked = True
            return
        sense = self.traffic_map.estimate_npc_flow_sense(self._ring_reg)
        if sense == 0:
            return
        self._flow_checked = True
        tag = "CCW" if sense > 0 else "CW"
        if sense == self._ring_sense:
            print(f"[2.3 FLOW] NPC 环流={tag} 与自车环扫同向，保持不变", flush=True)
            return
        prog = self._patrol_s[min(self._patrol_hint, len(self._patrol_s) - 1)]
        if prog > 0.25 * self._patrol_s[-1]:
            print(f"[2.3 FLOW] NPC 环流={tag} 与自车反向，但环扫已过 25% 不掉头，维持原方向", flush=True)
            return
        reg = self._ring_reg
        hl, hw = self._ring_hlhw
        c, s = math.cos(reg.yaw_rad), math.sin(reg.yaw_rad)

        def _w(lx: float, ly: float) -> Point2D:
            return (reg.x + lx * c - ly * s, reg.y + lx * s + ly * c)

        cw_local = [(+hl, -hw), (-hl, -hw), (-hl, +hw), (+hl, +hw)]
        order_local = cw_local if sense < 0 else list(reversed(cw_local))
        order_w = [_w(lx, ly) for lx, ly in order_local]
        best: tuple[float, list[Point2D]] | None = None
        for k in range(4):
            rot = [order_w[(k + j) % 4] for j in range(4)]
            first = rot[0]
            if dist(obs.ego.x, obs.ego.y, first[0], first[1]) < 2.5:
                continue
            err = abs(wrap_pi(math.atan2(first[1] - obs.ego.y, first[0] - obs.ego.x) - obs.ego.yaw))
            if best is None or err < best[0]:
                best = (err, rot)
        if best is None or best[0] > math.radians(60.0):
            print(f"[2.3 FLOW] NPC 环流={tag} 与自车反向，但需掉头，维持原方向（避免原地 U-turn 阻塞）", flush=True)
            return
        wps = [(obs.ego.x, obs.ego.y), *best[1], best[1][0]]
        self._patrol_path = resample_polyline(_round_corners_bezier(wps, max_cut_m=4.2), step=0.7)
        self._patrol_s = cumulative_arc_lengths(self._patrol_path)
        self._patrol_hint = 0
        self._ring_sense = sense
        print(f"[2.3 FLOW] NPC 环流={tag} -> 自车内环改为同向顺流巡检（降低相对速度）", flush=True)

    def _try_local_lateral_detour(
        self,
        obs: FrameObservation,
        target_idx: int,
        dyn_obs: Sequence[StaticBox2D],
        blk: Point2D | None,
    ) -> bool:
        """静态小障碍优先做沿巡检线的小幅正弦横向偏移（偏离量 2.4~4.6m，优先朝外侧以保留外围车辆视野），避免 A* 一把向内切偏丢失外侧车。"""
        if not self._patrol_path:
            return False
        i0 = min(self._patrol_hint, len(self._patrol_path) - 1)
        i1 = max(i0 + 6, min(len(self._patrol_path) - 1, target_idx))
        i1 = min(i1, len(self._patrol_path) - 1)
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
        zone = self._ring_reg or next((r for r in self.bridge.regions if r.kind == "FUNCTION_ZONE"), None)
        out_sign = 1.0
        if zone is not None:
            mid = base[len(base) // 2]
            nm = normals[len(base) // 2]
            out_sign = 1.0 if (nm[0] * (mid[0] - zone.x) + nm[1] * (mid[1] - zone.y)) >= 0.0 else -1.0
        hz_like = ("cone" in self._front_clr_tag) or ("barrier" in self._front_clr_tag)
        use_traffic = self.traffic_map.has_dynamic_traffic
        # 优先使用 G¹ 航向对齐双段三次贝塞尔 S 形横向绕障（同步校验功能区围栏净距 >=3.4m）
        bez23 = plan_cubic_bezier_static_bypass(
            (obs.ego.x, obs.ego.y),
            obs.ego.yaw,
            self._patrol_path,
            i0,
            i1,
            dyn_obs,
            blk,
            prefer_inward_zone=(zone if (self._gap_sweep_active or use_traffic) else None),
            traffic_risk_fn=(self._traffic_risk if use_traffic else None),
            is_hazard=hz_like,
        )
        if bez23 is not None and len(bez23) >= 4:
            in_fence_ok = True
            if zone is not None:
                cz_b, sz_b = math.cos(-zone.yaw_rad), math.sin(-zone.yaw_rad)
                for px_b, py_b in bez23[1:]:
                    lx_b = (px_b - zone.x) * cz_b - (py_b - zone.y) * sz_b
                    ly_b = (px_b - zone.x) * sz_b + (py_b - zone.y) * cz_b
                    if abs(lx_b) > 0.5 * zone.length - 3.4 or abs(ly_b) > 0.5 * zone.width - 3.4:
                        in_fence_ok = False
                        break
            if in_fence_ok:
                self._detour_path = bez23
                self._detour_s = cumulative_arc_lengths(bez23)
                self._detour_hint = 0
                self._detour_rejoin_idx = i1
                self._detour_return_state = "PATROL_SWEEP"
                self._detour_elapsed_s = 0.0
                print(f"[2.3 BEZIER-BYPASS] 双段三次贝塞尔平滑横向绕障 -> 汇入点#{i1} (长={self._detour_s[-1]:.1f}m)", flush=True)
                return True

        def _valid(path: list[Point2D]) -> bool:
            for px, py in path:
                for b in dyn_obs:
                    thr = 3.7 if b.kind == "VIS_CAR" else 2.9
                    if dist(px, py, b.x, b.y) < thr:
                        return False
                if blk is not None and dist(px, py, blk[0], blk[1]) < (2.9 if hz_like else 3.7):
                    return False
                if zone is not None:
                    cz, sz = math.cos(-zone.yaw_rad), math.sin(-zone.yaw_rad)
                    lx = (px - zone.x) * cz - (py - zone.y) * sz
                    ly = (px - zone.x) * sz + (py - zone.y) * cz
                    if abs(lx) > 0.5 * zone.length - 3.4 or abs(ly) > 0.5 * zone.width - 3.4:
                        return False
                if use_traffic and self._traffic_risk(px, py) >= 0.45:
                    return False
            return True

        sgn_order = (-out_sign, out_sign) if self._gap_sweep_active else (out_sign, -out_sign)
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
                        f"[2.3 DETOUR-LOCAL] 局部横向避让 {sgn * mag:+.1f}m ({'外侧' if sgn == out_sign else '内侧'}) -> 汇入点#{i1}",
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
        if not self._patrol_path:
            return False
        cur_s = self._patrol_s[min(self._patrol_hint, len(self._patrol_s) - 1)]
        target_idx = len(self._patrol_path) - 1
        for idx in range(self._patrol_hint, len(self._patrol_path)):
            if self._patrol_s[idx] - cur_s >= rejoin_ahead_m:
                target_idx = idx
                break
        target_pt = self._patrol_path[target_idx]
        dyn_obs = list(self._snap_static_obs)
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
                    length=5.4,
                    width=5.4,
                )
            )
        if self._try_local_lateral_detour(obs, target_idx, dyn_obs, blk):
            return True
        res = self.planner.plan((obs.ego.x, obs.ego.y), target_pt, extra_obstacles=dyn_obs, resample_step=0.6)
        if not res.ok or len(res.points) < 2:
            for extra_m in (18.0, 24.0):
                t_idx2 = len(self._patrol_path) - 1
                for idx in range(self._patrol_hint, len(self._patrol_path)):
                    if self._patrol_s[idx] - cur_s >= extra_m:
                        t_idx2 = idx
                        break
                res = self.planner.plan((obs.ego.x, obs.ego.y), self._patrol_path[t_idx2], extra_obstacles=dyn_obs, resample_step=0.6)
                if res.ok and len(res.points) >= 2:
                    target_idx = t_idx2
                    target_pt = self._patrol_path[target_idx]
                    break
        if not res.ok or len(res.points) < 2:
            return False
        # 对 A* 绕障折线执行 Bézier 圆角平滑，根除锯齿直角引发 1.4 km/h 龟速耗掉 25s！
        smooth_det = resample_polyline(_round_corners_bezier(res.points, max_cut_m=3.2), step=0.6)
        self._detour_path = smooth_det
        self._detour_s = cumulative_arc_lengths(self._detour_path)
        self._detour_hint = 0
        self._detour_rejoin_idx = target_idx
        self._detour_return_state = "PATROL_SWEEP"
        self._detour_elapsed_s = 0.0
        print(f"[2.3 DETOUR] 绕开前方静物/水马 -> 汇入点#{target_idx}=({target_pt[0]:.1f},{target_pt[1]:.1f})", flush=True)
        return True

    def _enrich_rules_with_llm_async(self, raw_text: str) -> None:
        """在后台线程用离线 Qwen2.5-0.5B 解析复杂/陌生规则并生成开放词汇英文 CLIP 提示词（绝不阻塞起步与主循环）。"""
        if not self.llm.available or not raw_text.strip():
            return

        def _job() -> None:
            llm_rules = self.llm.parse_compliance_rules_llm(raw_text)
            if not llm_rules:
                return
            by_code = {r.rule_code.upper(): r for r in llm_rules}
            by_num = {self._rule_code_num(r.rule_code): r for r in llm_rules if 1 <= self._rule_code_num(r.rule_code) <= 12}
            updated: list[ComplianceRule] = []
            all_prompts: list[str] = []
            for base_r in self._rules:
                lr = by_code.get(base_r.rule_code.upper()) or by_num.get(self._rule_code_num(base_r.rule_code))
                if lr is not None:
                    # 保留正则已可靠解析的字段；若正则缺失颜色/车型（陌生车型如叉车/洒水车）则由 Qwen2.5 + CLIP 补齐！
                    cols = base_r.colors or lr.colors
                    vts = base_r.vehicle_types or lr.vehicle_types
                    prompts = lr.clip_prompts
                    updated.append(
                        ComplianceRule(
                            rule_code=base_r.rule_code,
                            raw_text=base_r.raw_text,
                            mode=base_r.mode,
                            colors=cols,
                            vehicle_types=vts,
                            forbid_unmarked=base_r.forbid_unmarked or lr.forbid_unmarked,
                            color_source=base_r.color_source,
                            clip_prompts=prompts,
                        )
                    )
                    for p in prompts:
                        if p not in all_prompts:
                            all_prompts.append(p)
                else:
                    updated.append(base_r)
            # 若 Qwen2.5 发现正则完全漏掉的额外规则序号（严禁添加同序号变体如 '001'/'R001' 造成幽灵规则翻倍扣分！）
            seen_codes = {r.rule_code.upper() for r in updated}
            seen_nums = {self._rule_code_num(r.rule_code) for r in updated}
            prefer_2d = any(re.fullmatch(r"R0\d", r.rule_code.upper()) is not None for r in updated) or True
            for lr in llm_rules:
                lr_num = self._rule_code_num(lr.rule_code)
                if lr_num <= 0 or lr_num > 6 or lr_num in seen_nums or lr.rule_code.upper() in seen_codes:
                    continue
                canon_c = f"R{lr_num:02d}" if (prefer_2d and lr_num <= 9) else f"R{lr_num}"
                lr_clean = (
                    lr
                    if lr.rule_code == canon_c
                    else ComplianceRule(
                        rule_code=canon_c,
                        raw_text=lr.raw_text,
                        mode=lr.mode,
                        colors=lr.colors,
                        vehicle_types=lr.vehicle_types,
                        forbid_unmarked=lr.forbid_unmarked,
                        color_source=lr.color_source,
                        clip_prompts=lr.clip_prompts,
                    )
                )
                updated.append(lr_clean)
                seen_codes.add(canon_c)
                seen_nums.add(lr_num)
                for p in lr.clip_prompts:
                    if p not in all_prompts:
                        all_prompts.append(p)
            # 仅把需要开放词汇兜底的规则（标准颜色/车型正则均为空）推送给 CLIP 逐帧匹配，零额外开销
            need_open_prompts: list[str] = []
            for rr in updated:
                if (not rr.colors) and (not rr.vehicle_types) and rr.clip_prompts:
                    for p in rr.clip_prompts:
                        if p not in need_open_prompts:
                            need_open_prompts.append(p)
            self._rules = updated
            with self._tracker_lock:
                self.tracker.open_rule_prompts = need_open_prompts
            print(f"[2.3 LLM ENRICH] Qwen2.5-0.5B 补充开放词汇提示: {all_prompts} (启用开放匹配={len(need_open_prompts)})", flush=True)

        self._llm_thread = threading.Thread(target=_job, name="vla_23_qwen", daemon=True)
        self._llm_thread.start()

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
        ang = math.atan2(obs.ego.y - ty, obs.ego.x - tx) + (math.pi if flip_side else 0.0)
        dyn_obs = [
            StaticBox2D(
                id=b.id, name=b.name, kind=b.kind, x=b.x, y=b.y, z=b.z,
                yaw_rad=b.yaw_rad,
                length=(3.2 if dist(b.x, b.y, tx, ty) <= 2.2 else 4.3),
                width=(3.2 if dist(b.x, b.y, tx, ty) <= 2.2 else 4.3),
            )
            if b.kind == "VIS_CAR"
            else b
            for b in self._snap_static_obs
        ]
        kb_sz = 6.2 if int(getattr(self, "_spot_recover_count", 0)) >= 2 else 5.4
        for bi, (kbx, kby) in enumerate(getattr(self, "_known_blockers", ())):
            if dist(kbx, kby, tx, ty) > 2.4:
                dyn_obs.append(
                    StaticBox2D(
                        id=f"vis_fz_kb_{bi}", name=f"fz_kb_{bi}", kind="VIS_CAR",
                        x=kbx, y=kby, z=0.0, yaw_rad=0.0, length=kb_sz, width=kb_sz,
                    )
                )
        if extra_blocker_xy is not None and dist(extra_blocker_xy[0], extra_blocker_xy[1], tx, ty) > 2.2:
            dyn_obs.append(
                StaticBox2D(
                    id="vis_closeup_blk", name="closeup_blk", kind="VIS_CAR",
                    x=extra_blocker_xy[0], y=extra_blocker_xy[1], z=0.0, yaw_rad=0.0, length=5.6, width=5.6,
                )
            )
        cand_pairs: list[tuple[Point2D, Point2D, float, bool]] = []
        nbv_pair = self._nbv_plan_map.get(tid) if not flip_side else None
        if nbv_pair is not None:
            cand_pairs.append((nbv_pair[0], nbv_pair[1], 4.6, False))
        for a_off, p_off, rad in ((+0.55, -0.95, 4.4), (-0.55, +0.95, 4.4), (+1.35, -0.35, 4.9), (-1.35, +0.35, 4.9)):
            cand_pairs.append(
                (
                    (tx + math.cos(ang + a_off) * rad, ty + math.sin(ang + a_off) * rad),
                    (tx + math.cos(ang + p_off) * rad, ty + math.sin(ang + p_off) * rad),
                    rad,
                    False,
                )
            )
        # 严格保持补拍点位于功能区围栏内缩 5.2m 的开阔内侧（50×50m 即 ±19.8m），并优先选更靠近区域中心的内侧视角，绝不钻入车与围栏的死角！
        func_regs = [r for r in self.bridge.regions if r.kind == "FUNCTION_ZONE" and min(r.length, r.width) >= 16.0]

        def _pt_inside_safe_fz(pt: Point2D) -> bool:
            if not func_regs:
                return True
            for r in func_regs:
                dx, dy = pt[0] - r.x, pt[1] - r.y
                c_r, s_r = math.cos(-r.yaw_rad), math.sin(-r.yaw_rad)
                lx = dx * c_r - dy * s_r
                ly = dx * s_r + dy * c_r
                margin = min(5.2, 0.22 * min(r.length, r.width))
                if abs(lx) <= 0.5 * r.length - margin and abs(ly) <= 0.5 * r.width - margin:
                    return True
            return False

        if func_regs:
            fz0 = func_regs[0]
            # 顺流切向侧掠主选：沿最近围栏边平行滑过目标车（车宽仅 ±0.95m 绝不垂停把车尾探进 NPC 车道，零停零倒车 3.8m 高清侧拍！）
            c_i, s_i = math.cos(-fz0.yaw_rad), math.sin(-fz0.yaw_rad)
            c_w, s_w = math.cos(fz0.yaw_rad), math.sin(fz0.yaw_rad)
            lx_t = (tx - fz0.x) * c_i - (ty - fz0.y) * s_i
            ly_t = (tx - fz0.x) * s_i + (ty - fz0.y) * c_i
            # 按归一化贴墙比例选择最近围栏面，天然兼容 60×30m 非正方形矩形与 80×80m 大场地！
            on_x_face = (abs(lx_t) / max(1.0, 0.5 * fz0.length)) >= (abs(ly_t) / max(1.0, 0.5 * fz0.width))
            if on_x_face:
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
            flow_sense = self.traffic_map.estimate_npc_flow_sense(fz0) if self.traffic_map.has_dynamic_traffic else 0
            pref_t = t_ccw_w if flow_sense > 0 else t_cw_w
            alt_t = t_cw_w if flow_sense > 0 else t_ccw_w
            t_order = (alt_t, pref_t) if flip_side else (pref_t, alt_t)
            axes_t = self.traffic_map.estimate_npc_ring_axes(fz0) if (self.traffic_map.has_dynamic_traffic and self.traffic_map.has_ring_topology(fz0)) else None
            r_npc_face = (axes_t[0] if on_x_face else axes_t[1]) if axes_t is not None else (self.traffic_map.estimate_npc_ring_radius(fz0) if self.traffic_map.has_dynamic_traffic else None)
            r_tgt = abs(lx_t) if on_x_face else abs(ly_t)
            dist_to_wall = (0.5 * fz0.length - abs(lx_t)) if on_x_face else (0.5 * fz0.width - abs(ly_t))
            tangent_pairs: list[tuple[Point2D, Point2D, float, bool]] = []
            # 阿克曼可转弯上游切向引道：贴近至 3.45~4.0m 远离 NPC 车道；优先过滤探入垂直弯角 NPC 走廊的端点，但绝不丢光所有切向候选导致绕进车后围栏死胡同！
            for d_st in (3.7, 4.1, 4.4):
                d_eff = d_st
                if r_npc_face is not None and r_tgt >= r_npc_face + 3.2:
                    d_eff = max(3.45, min(d_st, r_tgt - (r_npc_face + 2.25)))
                p_mid = (tx + n_in_w[0] * d_eff, ty + n_in_w[1] * d_eff)
                for tv in t_order:
                    fallback_tan: tuple[Point2D, Point2D, float, bool] | None = None
                    added_tan = False
                    for pre_l, post_l in ((5.4, 3.8), (4.2, 3.2), (3.2, 2.5)):
                        pa = (p_mid[0] - tv[0] * pre_l, p_mid[1] - tv[1] * pre_l)
                        pp = (p_mid[0] + tv[0] * post_l, p_mid[1] + tv[1] * post_l)
                        if not (_pt_inside_safe_fz(pa) and _pt_inside_safe_fz(pp)):
                            continue
                        fallback_tan = (pa, pp, d_eff, True)
                        if self.traffic_map.has_dynamic_traffic and (
                            self._traffic_risk(pa[0], pa[1]) >= 0.52 or self._traffic_risk(pp[0], pp[1]) >= 0.52
                        ):
                            continue
                        tangent_pairs.append((pa, pp, d_eff, True))
                        added_tan = True
                        break
                    if (not added_tan) and fallback_tan is not None:
                        tangent_pairs.append(fallback_tan)
            # 若目标紧贴围栏 (距墙 <=11.0m，物理常量兼容 50×50m/60×30m/80×80m)，严禁绕到车与围栏之间死胡同！
            is_perim_tgt = dist_to_wall <= 11.0

            def _not_behind_car(pt: Point2D) -> bool:
                if not is_perim_tgt:
                    return True
                lx_p = (pt[0] - fz0.x) * c_i - (pt[1] - fz0.y) * s_i
                ly_p = (pt[0] - fz0.x) * s_i + (pt[1] - fz0.y) * c_i
                if on_x_face:
                    sgn_f = 1.0 if lx_t >= 0.0 else -1.0
                    return not (lx_p * sgn_f > abs(lx_t) + 0.4 and abs(ly_p - ly_t) < 9.0)
                sgn_f = 1.0 if ly_t >= 0.0 else -1.0
                return not (ly_p * sgn_f > abs(ly_t) + 0.4 and abs(lx_p - lx_t) < 9.0)

            # 兜底保留原内侧短弧，防止极端角落切向两端被相邻车辆完全堵死
            in_ang = math.atan2(fz0.y - ty, fz0.x - tx) + (0.65 if flip_side else 0.0)
            for rad_in in (4.6, 3.9):
                for a_s, p_s in ((+0.45, -0.45), (-0.45, +0.45)):
                    cand_pairs.insert(
                        0,
                        (
                            (tx + math.cos(in_ang + a_s) * rad_in, ty + math.sin(in_ang + a_s) * rad_in),
                            (tx + math.cos(in_ang + p_s) * rad_in, ty + math.sin(in_ang + p_s) * rad_in),
                            rad_in,
                            False,
                        ),
                    )
            cand_pairs = [
                cp for cp in [*tangent_pairs, *cand_pairs]
                if _not_behind_car(cp[0]) and _not_behind_car(cp[1])
            ] or [*tangent_pairs, *cand_pairs]
            hx, hy = math.cos(obs.ego.yaw), math.sin(obs.ego.yaw)

            def _cand_cost(item: tuple[Point2D, Point2D, float, bool]) -> float:
                p_app, p_pas, _, is_tan = item
                d_center = dist(p_app[0], p_app[1], fz0.x, fz0.y)
                vx_a, vy_a = p_app[0] - obs.ego.x, p_app[1] - obs.ego.y
                na = max(1e-3, math.hypot(vx_a, vy_a))
                fwd_pen = 10.0 if (vx_a * hx + vy_a * hy) / na < -0.25 else 0.0
                vx_p, vy_p = p_pas[0] - p_app[0], p_pas[1] - p_app[1]
                np_len = max(1e-3, math.hypot(vx_p, vy_p))
                fly_yaw = math.atan2(vy_p, vx_p)
                turn_pen = 6.0 if (vx_a * vx_p + vy_a * vy_p) / (na * np_len) < -0.35 else 0.0
                # 整车（含 ±2.2m 前后杠）交通风险惩罚：切向平行走廊几乎为 0，垂停/落入 NPC 车道核心立即重罚！
                if self.traffic_map.has_dynamic_traffic:
                    pm_x, pm_y = 0.5 * (p_app[0] + p_pas[0]), 0.5 * (p_app[1] + p_pas[1])
                    br_a = self._body_traffic_risk(p_app[0], p_app[1], fly_yaw)
                    br_m = self._body_traffic_risk(pm_x, pm_y, fly_yaw)
                    br_p = self._body_traffic_risk(p_pas[0], p_pas[1], fly_yaw)
                    t_pen = br_a * 32.0 + br_m * 36.0 + br_p * 24.0 + (60.0 if max(br_a, br_m) >= 0.65 else 0.0)
                else:
                    t_pen = 0.0
                tangent_bonus = -24.0 if is_tan else 0.0
                flow_dot = (vx_p * pref_t[0] + vy_p * pref_t[1]) / np_len
                # 动态 NPC 场景严禁选逆流侧掠（如在东侧北行迎撞南下 NPC），顺流加分、逆流重罚 +40！
                flow_pen = (-6.0 if flow_dot > 0.6 else (40.0 if flow_dot < -0.4 else 0.0)) if flow_sense != 0 else 0.0
                d_pas_center = dist(p_pas[0], p_pas[1], fz0.x, fz0.y)
                corner_trap_pen = 0.0 if is_tan else (8.0 if d_pas_center > d_center + 2.5 else 0.0)
                center_w = 0.35 if is_tan else 1.2
                return center_w * d_center + fwd_pen + turn_pen + t_pen + corner_trap_pen + tangent_bonus + flow_pen

            cand_pairs.sort(key=_cand_cost)

        t_cost_fn = self._traffic_risk if self.traffic_map.has_dynamic_traffic else None
        t_weight = 35.0 if self.traffic_map.has_dynamic_traffic else 7.0
        fz_hub = func_regs[0] if func_regs else None
        _is_perim_close = False
        _on_x_close = True
        if fz_hub is not None:
            _ci_p, _si_p = math.cos(-fz_hub.yaw_rad), math.sin(-fz_hub.yaw_rad)
            _lxt_p = (tx - fz_hub.x) * _ci_p - (ty - fz_hub.y) * _si_p
            _lyt_p = (tx - fz_hub.x) * _si_p + (ty - fz_hub.y) * _ci_p
            _on_x_close = (abs(_lxt_p) / max(1.0, 0.5 * fz_hub.length)) >= (abs(_lyt_p) / max(1.0, 0.5 * fz_hub.width))
            _wall_d_p = (0.5 * fz_hub.length - abs(_lxt_p)) if _on_x_close else (0.5 * fz_hub.width - abs(_lyt_p))
            _is_perim_close = _wall_d_p <= 11.0

        def _behind_perim_car(pt: Point2D) -> bool:
            if not _is_perim_close or fz_hub is None:
                return False
            lx_p = (pt[0] - fz_hub.x) * _ci_p - (pt[1] - fz_hub.y) * _si_p
            ly_p = (pt[0] - fz_hub.x) * _si_p + (pt[1] - fz_hub.y) * _ci_p
            if _on_x_close:
                sgn_f = 1.0 if _lxt_p >= 0.0 else -1.0
                return (lx_p * sgn_f > abs(_lxt_p) + 0.4) and (abs(ly_p - _lyt_p) < 9.0)
            sgn_f = 1.0 if _lyt_p >= 0.0 else -1.0
            return (ly_p * sgn_f > abs(_lyt_p) + 0.4) and (abs(lx_p - _lxt_p) < 9.0)

        def _cu_soft_cost(px: float, py: float) -> float:
            c_v = float(t_cost_fn(px, py)) if t_cost_fn is not None else 0.0
            if _behind_perim_car((px, py)):
                c_v += 4.0
            return c_v

        cu_cost_fn = _cu_soft_cost if (t_cost_fn is not None or _is_perim_close) else None
        axes_hub = (
            self.traffic_map.estimate_npc_ring_axes(fz_hub)
            if (fz_hub is not None and self.traffic_map.has_dynamic_traffic and self.traffic_map.has_ring_topology(fz_hub))
            else None
        )
        for p_approach, p_pass, rad, _ in cand_pairs:
            if not _pt_inside_safe_fz(p_approach):
                continue
            # Hub-and-Spoke 安全内环转场：动态场景跨面前往外围目标时，先严格在安全内环 (r_safe <= r_npc-3.3m) 航行至正对目标的起跳点 p_stage，
            # 再做单次正交直线快穿 NPC 车道（兼容正方形与旋转非正方形矩形变体！），彻底根除 A* 沿 NPC 车道逆行！
            use_hub = False
            p_stage: Point2D | None = None
            if fz_hub is not None and axes_hub is not None and min(axes_hub[0], axes_hub[1]) >= 9.0:
                rl_h, rw_h = axes_hub
                ci_h, si_h = math.cos(-fz_hub.yaw_rad), math.sin(-fz_hub.yaw_rad)
                cw_h, sw_h = math.cos(fz_hub.yaw_rad), math.sin(fz_hub.yaw_rad)
                elx_h = (obs.ego.x - fz_hub.x) * ci_h - (obs.ego.y - fz_hub.y) * si_h
                ely_h = (obs.ego.x - fz_hub.x) * si_h + (obs.ego.y - fz_hub.y) * ci_h
                alx_h = (p_approach[0] - fz_hub.x) * ci_h - (p_approach[1] - fz_hub.y) * si_h
                aly_h = (p_approach[0] - fz_hub.x) * si_h + (p_approach[1] - fz_hub.y) * ci_h
                ego_out_d = (abs(elx_h) - rl_h) if (abs(elx_h) / rl_h >= abs(ely_h) / rw_h) else (abs(ely_h) - rw_h)
                app_out_d = (abs(alx_h) - rl_h) if (abs(alx_h) / rl_h >= abs(aly_h) / rw_h) else (abs(aly_h) - rw_h)
                # 若已在同一外侧安全走廊且距 p_approach <=24m，直接顺外侧切向串行直滑免折返进内环！
                same_outer_face = (
                    ego_out_d >= 1.8
                    and dist(obs.ego.x, obs.ego.y, p_approach[0], p_approach[1]) <= 24.0
                    and (
                        (abs(elx_h) / rl_h >= abs(ely_h) / rw_h and abs(alx_h) / rl_h >= abs(aly_h) / rw_h and elx_h * alx_h > 0.0)
                        or (abs(ely_h) / rw_h > abs(elx_h) / rl_h and abs(aly_h) / rw_h > abs(alx_h) / rl_h and ely_h * aly_h > 0.0)
                    )
                )
                if app_out_d >= 1.4 and (not same_outer_face):
                    r_safe_l = max(4.8, min(rl_h - 3.3, 0.5 * fz_hub.length - 6.0))
                    r_safe_w = max(4.8, min(rw_h - 3.3, 0.5 * fz_hub.width - 6.0))
                    slx = max(-r_safe_l, min(r_safe_l, alx_h))
                    sly = max(-r_safe_w, min(r_safe_w, aly_h))
                    p_stage = (fz_hub.x + slx * cw_h - sly * sw_h, fz_hub.y + slx * sw_h + sly * cw_h)
                    use_hub = dist(obs.ego.x, obs.ego.y, p_stage[0], p_stage[1]) >= 2.2

            # 非完整约束前向引出弧：当首段目标在车尾 >85° 侧后方时，先沿无碰/低风险前向圆弧转向再接 A*，彻底根除 180° 满舵甩尾撞中岛！
            first_goal = p_stage if (use_hub and p_stage is not None) else p_approach
            lead_arc = build_heading_leadout_arc(
                (obs.ego.x, obs.ego.y),
                obs.ego.yaw,
                first_goal,
                dyn_obs,
                bounds_fn=_pt_inside_safe_fz,
                traffic_risk_fn=t_cost_fn,
            )
            plan_start = lead_arc[-1] if lead_arc else (obs.ego.x, obs.ego.y)

            if use_hub and p_stage is not None:
                res_a = self.planner.plan(
                    plan_start,
                    p_stage,
                    extra_obstacles=dyn_obs,
                    resample_step=0.6,
                    max_nodes=18000,
                    soft_cost_fn=cu_cost_fn,
                    soft_cost_weight=t_weight,
                )
                res_b = (
                    self.planner.plan(
                        p_stage,
                        p_approach,
                        extra_obstacles=dyn_obs,
                        resample_step=0.6,
                        max_nodes=15000,
                        max_goal_snap_m=2.1,
                        soft_cost_fn=cu_cost_fn,
                        soft_cost_weight=7.0,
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
                        plan_start,
                        p_approach,
                        extra_obstacles=dyn_obs,
                        resample_step=0.6,
                        max_nodes=15000,
                        max_goal_snap_m=2.1,
                        soft_cost_fn=cu_cost_fn,
                        soft_cost_weight=t_weight,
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
                    plan_start,
                    p_approach,
                    extra_obstacles=dyn_obs,
                    resample_step=0.6,
                    max_nodes=15000,
                    max_goal_snap_m=2.1,
                    soft_cost_fn=cu_cost_fn,
                    soft_cost_weight=t_weight,
                )
                if not (
                    res.ok
                    and len(res.points) >= 2
                    and dist(res.points[-1][0], res.points[-1][1], p_approach[0], p_approach[1]) <= 2.2
                ):
                    continue
                res_pts = [*lead_arc[:-1], *res.points] if lead_arc else res.points

            if _is_perim_close and any(_behind_perim_car(pt) for pt in res_pts[1:]):
                continue

            res2 = (
                self.planner.plan(
                    p_approach,
                    p_pass,
                    extra_obstacles=dyn_obs,
                    resample_step=0.6,
                    max_nodes=12000,
                    max_goal_snap_m=2.4,
                    soft_cost_fn=cu_cost_fn,
                    soft_cost_weight=4.0,
                )
                if _pt_inside_safe_fz(p_pass)
                else None
            )
            res2_ok = (
                res2 is not None
                and res2.ok
                and len(res2.points) >= 2
                and (not (_is_perim_close and any(_behind_perim_car(pt) for pt in res2.points)))
            )
            raw_pts = [*res_pts, *res2.points[1:]] if res2_ok else res_pts
            bez_cut = 2.8 if self.traffic_map.has_dynamic_traffic else 3.8
            full = resample_polyline(_round_corners_bezier(raw_pts, max_cut_m=bez_cut), step=0.6)
            self._detour_path = full
            self._detour_s = cumulative_arc_lengths(full)
            self._detour_hint = 0
            self._active_closeup_id = tid
            self._closeup_min_dist = dist(obs.ego.x, obs.ego.y, tx, ty)
            self._closeup_anchor_xy = (obs.ego.x, obs.ego.y)
            self._closeup_stuck_s = 0.0
            print(f"[2.3 CLOSEUP] NBV定向补拍 track#{tid} @({tx:.1f},{ty:.1f}) r={rad:.1f}m", flush=True)
            return True
        return False

    def _track_likely_violates_rule(self, trk: TrackedVehicle) -> bool:
        """当前视觉颜色/车型证据是否直接命中任意 FORBID 规则（用于把已命中的红车/三轮车/蓝车排在不确定合规车之前优先补拍！）。"""
        if not self._rules:
            return False
        b_col, b_cf = trk.best_body_color()
        s_col, _ = trk.best_sticker_color()
        vt, _ = trk.best_vehicle_type()
        for rule in self._rules:
            if rule.mode != "FORBID" or rule.forbid_unmarked or (rule.clip_prompts and not rule.colors and not rule.vehicle_types):
                return True
            col_val = s_col if rule.color_source == "sticker" else b_col
            if (b_cf >= 0.45 or not rule.colors) and rule.violates(color=col_val, vehicle_type=vt):
                return True
        return False

    def _track_may_violate_any_rule(self, trk: TrackedVehicle) -> bool:
        """判断轨迹是否可能违反任意一条规则（仅当 HSV+YOLO 与 MobileCLIP2 均高置信确权合规时才豁免补拍！）。"""
        if not self._rules:
            return True
        b_col, b_cf = trk.best_body_color()
        s_col, s_cf = trk.best_sticker_color()
        vt, v_cf = trk.best_vehicle_type()
        vlm_ready = (not self.vlm.available) or (trk.vlm_scored_frames >= 1)
        if (not vlm_ready) or trk.seen_frames < 4 or trk.best_depth_m > 13.8 or b_cf < 0.72 or v_cf < 0.72:
            return True
        for rule in self._rules:
            if rule.mode != "FORBID" or rule.forbid_unmarked or (rule.clip_prompts and not rule.colors and not rule.vehicle_types):
                return True
            col_val = s_col if rule.color_source == "sticker" else b_col
            if rule.violates(color=col_val, vehicle_type=vt):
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
        # 4.2m 同车首尾去重（4.5m 车身头尾聚类中心可相差 ~4.0m），避免对已高置信锁定车重复补拍耗掉 25s！
        if any(dist(xy[0], xy[1], cx, cy) <= 4.2 for cx, cy in self._snap_confirmed_xys):
            return True
        # 已确权合规车（如棕色轿车）3.2m 内无黄牌且未命中违规规则的克隆簇直接跳过；若该轨本身已命中违规规则则绝不提前中止补拍！
        if (
            self._snap_track_plaque.get(tid, 0) == 0
            and (not self._snap_track_likely_viol.get(tid, False))
            and any(dist(xy[0], xy[1], gx, gy) <= 3.2 for gx, gy in self._snap_compliant_xys)
        ):
            return True
        return False

    def _enqueue_nbv_closeup(self, obs: FrameObservation, pending: Sequence[int]) -> bool:
        filtered = [tid for tid in pending if not self._is_target_covered(tid)]
        if not filtered:
            return False
        # 仅补拍“疑似违规或属性未确权”的静态车辆（绝不因其他车有黄牌而丢弃 plq==0 但已连续 6+ 帧检出的真实违规车如侧向/背向蓝车！）
        suspects = [
            tid
            for tid in filtered
            if self._snap_track_suspect.get(tid, True)
            and (
                self._snap_track_plaque.get(tid, 0) >= 1
                or self._snap_track_sf.get(tid, 0) >= 6
                or (self._snap_track_likely_viol.get(tid, False) and self._snap_track_sf.get(tid, 0) >= 4)
                or tid in self._snap_gap_ids
            )
        ]
        if not suspects:
            suspects = [tid for tid in filtered if self._snap_track_suspect.get(tid, True)]
        if not suspects:
            print(f"[2.3 FAST-FINISH] 其余 {len(filtered)} 辆未满置信车均已双重确权合规 -> 零冗余补拍直奔交卷！", flush=True)
            return False
        # 按平滑航向转角代价优先选顺向目标（0°->0m, 90°->19m, 180°->38m），彻底根除误选 150° 背后车导致 21s 满舵掉头！
        def _fwd_biased_start(tids: list[int]) -> list[int]:
            if len(tids) <= 1:
                return tids
            best_first = min(
                tids,
                key=lambda tid: (
                    dist(obs.ego.x, obs.ego.y, self._snap_track_xy[tid][0], self._snap_track_xy[tid][1])
                    + abs(
                        wrap_pi(
                            math.atan2(
                                self._snap_track_xy[tid][1] - obs.ego.y,
                                self._snap_track_xy[tid][0] - obs.ego.x,
                            )
                            - obs.ego.yaw
                        )
                    )
                    * 12.0
                ),
            )
            return [best_first, *[t for t in tids if t != best_first]]

        # 按规则空缺优先（0 确权命中的 500 分规则独苗排首位！）+ 规则命中 + 近景真实实测 (<=8.8m) 优于远距 11~12.6m 过冲鬼影，做 4.2m 同车去重！
        uncovered_set = getattr(self, "_snap_uncovered_rule_tids", set())
        dep_map = getattr(self, "_snap_track_best_depth", {})

        def _evidence(tid: int) -> tuple[int, int, int, int, int]:
            return (
                1 if tid in uncovered_set else 0,
                1 if self._snap_track_likely_viol.get(tid, False) else 0,
                1 if self._snap_track_plaque.get(tid, 0) >= 1 else 0,
                1 if dep_map.get(tid, 6.0) <= 8.8 else 0,
                self._snap_track_sf.get(tid, 0),
            )

        ranked_raw = sorted(suspects, key=_evidence, reverse=True)
        ranked: list[int] = []
        ranked_pts: list[Point2D] = []
        for tid in ranked_raw:
            xy_t = self._snap_track_xy.get(tid)
            if xy_t is None:
                continue
            if all(dist(xy_t[0], xy_t[1], px, py) > 4.2 for px, py in ranked_pts):
                ranked.append(tid)
                ranked_pts.append(xy_t)
        # 若已有明确命中规则的待补拍车，优先仅对其执行精准补拍（避免被大量未满 VLM 的合规车耗尽 80s！）
        likely_only = [tid for tid in ranked if self._snap_track_likely_viol.get(tid, False) or tid in uncovered_set]
        if likely_only:
            ranked = likely_only
        uncov_first = [tid for tid in ranked[:10] if tid in uncovered_set]
        rest_ranked = [tid for tid in ranked[:10] if tid not in uncovered_set]
        suspects = [*_fwd_biased_start(uncov_first), *_fwd_biased_start(rest_ranked)]
        obs_all = [*self._snap_static_obs, *self._fence_walls]
        t_risk_fn = self._traffic_risk if self.traffic_map.has_dynamic_traffic else None
        tour = plan_nbv_tsp_tour((obs.ego.x, obs.ego.y), suspects[:10], self._snap_track_xy, obs_all, standoff_m=4.6, traffic_risk_fn=t_risk_fn)
        if not tour:
            return False
        self._nbv_plan_map = {tid: (p_app, p_pas) for tid, p_app, p_pas in tour}
        self._closeup_queue = [tid for tid, _, _ in tour]
        print(f"[2.3 NBV+TSP] 精简疑似违规补拍序列={self._closeup_queue} (跳过已确权合规={len(filtered) - len(suspects)})", flush=True)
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
                    print(f"[2.3 OCR-RESCUE] 终报前同步救回 {rescued_ocr} 辆近景未确权车编号", flush=True)
            merged = self.tracker.merge_duplicate_id_tracks()
            zones = [self.tracker.classify_zone_membership(trk) for trk in merged]
            n_total_trks = len(self.tracker.tracks)
            n_npc_trks = sum(1 for t in self.tracker.tracks if t.is_moving_npc)
            n_plq_trks = sum(1 for t in self.tracker.tracks if (not t.is_moving_npc) and (t.has_plaque_hits >= 1 or bool(t.id_votes)))
            merged_ids = {m.track_id for m in merged}
            extra_dbg = [
                (
                    t.track_id,
                    t.x,
                    t.y,
                    t.seen_frames,
                    t.best_depth_m,
                    t.has_plaque_hits,
                    t.max_disp,
                    t.best_id(),
                    t.best_body_color()[0],
                    t.best_vehicle_type()[0],
                )
                for t in self.tracker.tracks
                if (not t.is_moving_npc)
                and (t.track_id not in merged_ids)
                and t.seen_frames >= 3
                and t.best_depth_m <= 12.0
                and self.tracker.classify_zone_membership(t)["in_function_zone"]
            ]
        # 终报前零漏网 MobileCLIP2 复核（车已停稳，耗时 ~25ms/车）：杜绝 vlm=0 的棕车被蓝紫地板映成蓝车误报！
        if hasattr(self.tracker, "ensure_vlm_for_tracks"):
            rescued_vlm = self.tracker.ensure_vlm_for_tracks(merged)
            if rescued_vlm > 0:
                print(f"[2.3 VLM-RESCUE] 终报前同步补全 {rescued_vlm} 辆候选车 MobileCLIP2-S0 颜色/车型复核", flush=True)
        violations_out = []
        print("=" * 72, flush=True)
        print(
            f"[2.3 FINAL REPORT] t={used_time:.2f}s | 规则数={len(self._rules)} | 静态目标车={len(merged)} "
            f"(总轨={n_total_trks}, NPC={n_npc_trks}, 静态带牌={n_plq_trks})",
            flush=True,
        )
        for tid_d, xd, yd, sf_d, dep_d, plq_d, md_d, id_d, col_d, vt_d in extra_dbg[:8]:
            print(
                f"  [UNMERGED] #{tid_d:02d} pos=({xd:.1f},{yd:.1f}) sf={sf_d} dep={dep_d:.1f} plq={plq_d} disp={md_d:.1f} id={id_d[0]}({id_d[1]:.2f}) {col_d}/{vt_d}",
                flush=True,
            )

        valid_zone_cars: list[tuple[str, str, str, str, TrackedVehicle]] = []
        for trk, zone in zip(merged, zones):
            sid, sc = trk.best_id()
            b_col, b_cf = trk.best_body_color()
            s_col, s_cf = trk.best_sticker_color()
            vtype, v_cf = trk.best_vehicle_type()
            in_fz = zone["in_function_zone"] or (not self.bridge.regions)
            print(
                f"  track#{trk.track_id:02d} pos=({trk.x:.1f},{trk.y:.1f}) id={sid}(sc={sc:.2f}) "
                f"body={b_col}({b_cf:.2f}) sticker={s_col}({s_cf:.2f}) type={vtype}({v_cf:.2f}) vlm={trk.vlm_scored_frames} in_fz={in_fz}",
                flush=True,
            )
            if in_fz and sid is not None and sc >= 0.55:
                valid_zone_cars.append((sid, b_col, s_col, vtype, trk))

        for rule in self._rules:
            viol_ids: list[str] = []
            for sid, b_col, s_col, vtype, trk in valid_zone_cars:
                col_val = s_col if rule.color_source == "sticker" else b_col
                hit = rule.violates(color=col_val, vehicle_type=vtype)
                # 陌生规则兜底：若规则仅由开放词汇 CLIP 提示描述（无标准颜色/车型关键词），启用 MobileCLIP2-S0 零样本判定
                if (not hit) and rule.clip_prompts and (not rule.colors) and (not rule.vehicle_types):
                    op_sc = max((trk.best_open_prompt_score(p) for p in rule.clip_prompts), default=0.0)
                    hit = (op_sc >= 0.65) if rule.mode == "FORBID" else (op_sc < 0.40)
                if hit:
                    if sid not in viol_ids:
                        viol_ids.append(sid)
            viol_ids.sort()
            violations_out.append(
                metacar_mod.FunctionZoneViolation(rule_code=rule.rule_code, sticker_ids=viol_ids)
            )
            print(f"  [RULE {rule.rule_code}] '{rule.raw_text}' => {viol_ids}", flush=True)
        print("=" * 72, flush=True)
        return metacar_mod.VLAExtensionOutput(
            function_zone_result=metacar_mod.FunctionZoneResult(violations=violations_out)
        )

    def _is_front_blocker_static(self) -> bool:
        if self._front_blocker_xy is None:
            return False
        if "cone" in self._front_clr_tag or "barrier" in self._front_clr_tag:
            return True
        bx, by = self._front_blocker_xy
        # 若阻挡点紧邻活跃移动 NPC，绝不可误判为静态障碍而切绕障进 NPC 车道！
        if any(dist(bx, by, nx, ny) <= 3.4 for nx, ny, _, _, _, _ in self._snap_moving_npcs):
            return False
        return any(dist(bx, by, tx, ty) <= 3.4 for tx, ty in self._snap_static_centers)

    def _is_near_zone_gate(self, obs: FrameObservation) -> bool:
        """判断自车是否正处于有围栏功能区的狭小入口闸门通道内（此处严禁横向绕障撞门柱，遇横穿 NPC 应原地让行）。"""
        for r in self.bridge.regions:
            if r.kind != "FUNCTION_ZONE" or min(r.length, r.width) < 16.0:
                continue
            dx, dy = obs.ego.x - r.x, obs.ego.y - r.y
            c_r, s_r = math.cos(-r.yaw_rad), math.sin(-r.yaw_rad)
            lx = dx * c_r - dy * s_r
            ly = dx * s_r + dy * c_r
            if abs(lx) > 0.5 * r.length - 4.5 or abs(ly) > 0.5 * r.width - 4.5:
                return True
        return False

    def _apply_visual_yield(self, obs: FrameObservation, cmd: PlanCmd, dt: float, frame_id: int) -> PlanCmd:
        clr = self._front_clr_m
        tag = self._front_clr_tag
        near_gate = self._is_near_zone_gate(obs)
        if self._post_recover_grace_s > 0.0:
            self._post_recover_grace_s = max(0.0, self._post_recover_grace_s - dt)
        self._npc_yield_active = False

        # 30Hz 360° 速度障碍物 (VO/TTC) 实时预测：提前礼让横穿 NPC，且遇后方高速追近 NPC 时严禁停死或倒车！
        # 实测偏航角速度（EMA）供 VO 按真实转向圆弧预测自车未来轨迹
        if self._prev_yaw is not None and 0.0 < obs.used_time - self._prev_yaw_t <= 0.3:
            w_inst = wrap_pi(obs.ego.yaw - self._prev_yaw) / (obs.used_time - self._prev_yaw_t)
            self._yaw_rate = 0.6 * self._yaw_rate + 0.4 * max(-1.2, min(1.2, w_inst))
        elif self._prev_yaw is not None and obs.used_time - self._prev_yaw_t > 0.3:
            self._yaw_rate = 0.0
        self._prev_yaw = obs.ego.yaw
        self._prev_yaw_t = obs.used_time
        vo = predict_dynamic_npc_risk(
            obs.ego.x,
            obs.ego.y,
            obs.ego.yaw,
            obs.ego.speed,
            self._snap_moving_npcs,
            current_time=obs.used_time,
            current_frame=frame_id,
            horizon_s=2.4,
            ego_yaw_rate=self._yaw_rate,
        )
        # 区分“后方高速逼近的移动 NPC”与“后方 2.0~4.8m 稳定停放的静止车/围栏”，彻底根除 23_wait_rear_npc(3.3m) 死等 47 秒！
        rear_st_s = float(getattr(self, "_rear_static_s", 0.0))
        rear_st_ref = float(getattr(self, "_rear_static_ref_m", float("inf")))
        if obs.ego.speed < 0.28 and (not vo["rear_threat"]) and 1.50 <= self._rear_clr_m <= 5.20:
            if abs(self._rear_clr_m - rear_st_ref) <= 0.45:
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
            self.traffic_map.has_dynamic_traffic and self._rear_clr_m < 4.8 and (not rear_is_confirmed_static)
        )
        rear_danger = rear_npc_danger or (self._rear_clr_m < 1.90)

        # 三次贝塞尔移动障碍物（NPC）围栏内主动横向躲避（拒绝在 NPC 环道上停死被撞！）
        evade23_s = float(getattr(self, "_evade_active_s", 0.0))
        if evade23_s > 0.0:
            if clr <= 2.35 or self.state not in ("DETOUR", "CLOSEUP"):
                evade23_s = 0.0
            else:
                evade23_s = max(0.0, evade23_s - dt)
            self._evade_active_s = evade23_s
        t_u23 = float(getattr(obs, "used_time", 0.0) or 0.0)
        snap_mv23 = list(getattr(self, "_snap_moving_npcs", ()) or ())
        ring_reg23 = getattr(self, "_ring_reg", None)
        if (
            (not near_gate)
            and evade23_s <= 0.0
            and snap_mv23
            and self.state in ("PATROL_SWEEP", "DETOUR", "CLOSEUP")
            and clr > 2.65
            and (t_u23 - float(getattr(self, "_last_bezier_evade_t", -99.0))) >= 1.8
        ):
            dodge23 = plan_cubic_bezier_npc_dodge(
                (obs.ego.x, obs.ego.y),
                obs.ego.yaw,
                obs.ego.speed,
                snap_mv23,
                list(getattr(self, "_snap_static_obs", ())),
                current_time=obs.used_time,
                current_frame=frame_id,
                zone_box=ring_reg23,
                fence_box=ring_reg23,
                front_clr_m=clr,
            )
            if dodge23 is not None:
                ev_pts, ev_spd, ev_ttc = dodge23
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
                    if self._active_closeup_id is not None:
                        self._closeup_queue.insert(0, self._active_closeup_id)
                        self._closeup_visited.discard(self._active_closeup_id)
                        self._active_closeup_id = None
                    self._detour_rejoin_idx = self._patrol_hint
                    self._detour_return_state = "CLOSEUP"
                    self.state = "DETOUR"
                self._evade_active_s = min(2.8, max(1.5, self._detour_s[-1] / max(1.6, ev_spd)))
                self._last_bezier_evade_t = t_u23
                self._vo_yield_latch_s = 0.0
                self._gap_wait_s = 0.0
                print(
                    f"[2.3 BEZIER-EVADE] 主动三次贝塞尔横向闪避逼近移动 NPC (ttc={ev_ttc:.1f}s, 长={self._detour_s[-1]:.1f}m)",
                    flush=True,
                )
                trk_fn23 = getattr(self.bridge, "track_polyline_cmd", None)
                if callable(trk_fn23):
                    ev_cmd, self._detour_hint, _ = trk_fn23(
                        obs,
                        self._detour_path,
                        self._detour_s,
                        0,
                        target_speed=ev_spd,
                        loop=False,
                        stop_at_end=False,
                        reason=f"23_bezier_evade_npc(ttc={ev_ttc:.1f}s)",
                    )
                else:
                    la_pt23 = self._detour_path[min(5, len(self._detour_path) - 1)]
                    ev_cmd = PlanCmd(
                        mode="TRACK",
                        target_speed=ev_spd,
                        lookahead=la_pt23,
                        gear=1,
                        reason=f"23_bezier_evade_npc(ttc={ev_ttc:.1f}s)",
                    )
                return ev_cmd
        if float(getattr(self, "_evade_active_s", 0.0)) > 0.0 and cmd.mode == "TRACK" and clr > 2.65:
            cmd.target_speed = max(cmd.target_speed, min(2.35, self.cfg.patrol_speed_mps))
            cmd.reason = "23_bezier_evade_commit"
            return cmd

        # 仅在前方为确权静态障碍（水马/锥桶/静止车）时立即平滑绕障；若前方是未确权移动 NPC，礼让 2.8s 绝不盲目切入 NPC 车道！
        if (
            (not near_gate)
            and (not vo["cross_threat"])
            and self.state == "PATROL_SWEEP"
            and 2.5 <= clr <= 7.8
        ):
            self._yield_persist_s += dt
            is_st_det = self._is_front_blocker_static()
            if (is_st_det and self._yield_persist_s >= 0.18) or (self._yield_persist_s >= 2.8 and not vo["head_on_threat"]):
                if self._plan_detour_around_front(obs, frame_id, rejoin_ahead_m=14.0):
                    self.state = "DETOUR"
                    self._blocked_hold_s = 0.0
                    self._yield_persist_s = 0.0
                    return cmd
        else:
            self._yield_persist_s = 0.0

        # 间隙同步穿越护栏：当自车尚在无 NPC 安全区，而前方 3.5m 即将踏入已学 NPC 走廊时，先在安全区外等待间隙 (>3.2s) 再快穿！
        if (
            self.traffic_map.has_dynamic_traffic
            and cmd.mode == "TRACK"
            and cmd.lookahead is not None
            and self.state in ("PATROL_SWEEP", "DETOUR", "CLOSEUP")
        ):
            c_y_g, s_y_g = math.cos(obs.ego.yaw), math.sin(obs.ego.yaw)
            ego_c_risk = self._traffic_risk(obs.ego.x, obs.ego.y)
            ego_f_risk = self._traffic_risk(obs.ego.x + c_y_g * 2.2, obs.ego.y + s_y_g * 2.2)
            probe_x = obs.ego.x + c_y_g * 3.4
            probe_y = obs.ego.y + s_y_g * 3.4
            la_risk = max(
                self._traffic_risk(probe_x, probe_y),
                self._traffic_risk(cmd.lookahead[0], cmd.lookahead[1]),
            )
            # 只要车心尚在安全内区且前杠未侵入 NPC 物理核心 (<0.85)，全程保持跨弯角间隙护栏激活，绝不在距车道 4m 处提前关闭！
            if ego_c_risk < 0.50 and ego_f_risk < 0.85 and la_risk >= 0.45 and self._gap_wait_s < 6.5:
                safe_gap, ttc_gap = self.traffic_map.evaluate_crossing_gap(
                    (probe_x, probe_y),
                    self._snap_moving_npcs,
                    obs.used_time,
                    current_frame=frame_id,
                    lookahead_s=4.2,
                    safe_radius_m=5.2,
                    reg=self._ring_reg,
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
                        cmd.stop_dist = 1.0
                    cmd.reason = f"23_gap_wait(ttc={ttc_gap:.1f}s)"
                    return cmd
                self._gap_wait_s = 0.0
            else:
                self._gap_wait_s = 0.0
                # 仅当车心正位于 NPC 车道且前方开阔 >7.5m 时维持稳健 2.35m/s 快穿（绝不飙到 3.9m/s 冲出车道刹车不及撞静车！）
                if ego_c_risk >= 0.45 and clr > 7.5 and (not vo["cross_threat"]) and (not vo["head_on_threat"]):
                    cmd.target_speed = max(cmd.target_speed, min(2.35, self.cfg.patrol_speed_mps))

        # VO-1：若前方/侧向有横穿或正碰 NPC 轨迹冲突，立即稳刹让 NPC 掠过（并保持 0.45s 零滑行锁存，杜绝 0.35m/s 溜车撞车！）
        vo_latch = float(getattr(self, "_vo_yield_latch_s", 0.0))
        vo_threat = bool(vo["cross_threat"] or vo["head_on_threat"])
        if vo_threat and not (rear_npc_danger and clr > 5.0 and vo["min_ttc"] > 1.2 and (not vo["head_on_threat"])):
            self._vo_yield_latch_s = 0.45
            self._npc_yield_active = True
            v_cap = 0.0 if vo["head_on_threat"] else float(vo["safe_speed_cap"])
            if v_cap <= 0.15:
                if obs.ego.speed <= 0.30:
                    cmd.mode = "HOLD"
                    cmd.target_speed = 0.0
                    cmd.stop_dist = 0.0
                else:
                    cmd.target_speed = 0.0
                    cmd.stop_dist = max(0.8, float(vo["stop_dist"]))
            else:
                cmd.target_speed = min(cmd.target_speed, v_cap)
            cmd.reason = f"23_vo_yield(ttc={vo['min_ttc']:.1f}s,d={vo['min_d']:.1f}m)"
        elif vo_latch > 0.0:
            self._vo_yield_latch_s = max(0.0, vo_latch - dt)
            if not (rear_npc_danger and clr > 5.0):
                self._npc_yield_active = True
                if obs.ego.speed <= 0.30:
                    cmd.mode = "HOLD"
                    cmd.target_speed = 0.0
                    cmd.stop_dist = 0.0
                else:
                    cmd.target_speed = 0.0
                    cmd.stop_dist = 1.0
                cmd.reason = "23_vo_yield_hold"

        # VO-2：仅当真实移动 NPC 从后方追近 (vo["rear_threat"]==True) 且前方完全开阔 (>6.2m) 时顺势前行让道，杜绝后方静止车误触发冲撞！
        if bool(vo["rear_threat"]) and clr > 6.2 and (not vo["cross_threat"]) and (not vo["head_on_threat"]) and cmd.mode == "TRACK":
            cmd.target_speed = max(cmd.target_speed, min(3.2, self.cfg.patrol_speed_mps))
            cmd.reason = f"23_vo_rear_clear(r={self._rear_clr_m:.1f}m)"

        base_margin = 2.55 if obs.ego.speed <= 2.0 else 2.95
        stop_margin = 2.05 if self._post_recover_grace_s > 0.0 else base_margin
        if clr < 9.5:
            rem = clr - stop_margin
            if rem <= 0.30:
                if obs.ego.speed <= 0.45:
                    self._blocked_hold_s += dt
                if obs.ego.speed <= 0.30:
                    cmd.mode = "HOLD"
                    cmd.target_speed = 0.0
                    cmd.stop_dist = 0.0
                else:
                    cmd.target_speed = 0.0
                    cmd.stop_dist = max(0.40, clr - 1.35)
                cmd.reason = f"23_vis_stop({clr:.1f}m):{tag}"
                # 入口闸门通道或前方为移动 NPC（非已确权静态车/水马）时给予充分礼让，动态场景中绝不盲目在 NPC 车道内倒车被追尾！
                is_static_blk = self._is_front_blocker_static()
                # 若在补拍目标近旁 (<=6.2m) 且安全处于 NPC 车道外，稳停 1.55s 给足 5~6 帧高清静态 OCR 窗口再腾挪！
                near_unread_cu = False
                act_cu_id = getattr(self, "_active_closeup_id", None)
                if self.state == "CLOSEUP" and act_cu_id is not None and not self._is_target_covered(act_cu_id):
                    xy_cu = self._snap_track_xy.get(act_cu_id)
                    if xy_cu is not None and dist(obs.ego.x, obs.ego.y, xy_cu[0], xy_cu[1]) <= 7.2 and self._body_traffic_risk(obs.ego.x, obs.ego.y, obs.ego.yaw) < 0.45:
                        near_unread_cu = True
                hold_lim = 3.8 if near_gate else ((2.05 if near_unread_cu else 0.90) if is_static_blk else (5.2 if self.traffic_map.has_dynamic_traffic else 4.2))
                if self._blocked_hold_s >= hold_lim:
                    # 倒车前严格区分：移动后车威胁 -> 稳停避让；后方紧贴静物 (<1.9m) 超 3.0s 夹死 -> 主动放弃死角目标脱困！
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
                                if all(dist(blk_box[0], blk_box[1], kx, ky) > 1.5 for kx, ky in self._known_blockers):
                                    self._known_blockers.append(blk_box)
                                if self.state == "CLOSEUP":
                                    self._active_closeup_id = None
                                    print(f"[2.3 BOXED-ESCAPE] 前({clr:.1f}m)后({self._rear_clr_m:.1f}m)静物夹死 -> 切下一补拍目标", flush=True)
                                    return cmd
                                if self._plan_detour_around_front(obs, frame_id, extra_blocker_xy=blk_box, rejoin_ahead_m=16.5):
                                    self.state = "DETOUR"
                                    return cmd
                        else:
                            self._rear_wait_s = 0.0
                        cmd.mode = "HOLD"
                        cmd.target_speed = 0.0
                        cmd.stop_dist = 0.0
                        cmd.reason = f"23_wait_rear_npc({self._rear_clr_m:.1f}m)"
                        return cmd
                    self._rear_wait_s = 0.0
                    self._blocked_hold_s = 0.0
                    self._recover_s = 0.0
                    self._recover_gap_wait_s = 0.0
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
                    self._recover_return_state = self.state
                    blk = self._front_blocker_xy or (
                        obs.ego.x + math.cos(obs.ego.yaw) * (clr + 2.2),
                        obs.ego.y + math.sin(obs.ego.yaw) * (clr + 2.2),
                    )
                    self._recover_blocker_xy = blk
                    if is_static_blk or (self.state == "CLOSEUP" and not vo_threat) or self._spot_recover_count >= 2:
                        front_pt = (
                            obs.ego.x + math.cos(obs.ego.yaw) * max(1.6, min(3.0, clr + 1.0)),
                            obs.ego.y + math.sin(obs.ego.yaw) * max(1.6, min(3.0, clr + 1.0)),
                        )
                        for b_pt in (blk, front_pt):
                            if all(dist(b_pt[0], b_pt[1], kx, ky) > 1.3 for kx, ky in self._known_blockers):
                                self._known_blockers.append(b_pt)
                    lat_blk = -(blk[0] - obs.ego.x) * math.sin(obs.ego.yaw) + (blk[1] - obs.ego.y) * math.cos(obs.ego.yaw)
                    self._recover_steer_side = 0.0 if near_gate else (+1.0 if lat_blk >= 0.0 else -1.0)
                    self.state = "RECOVER_BACK"
                    print(
                        f"[2.3 RECOVER] {self._recover_return_state} 前方受阻({clr:.1f}m:{tag}) -> {'直线' if near_gate else '带转向'}倒车 {self._recover_target_back_m:.1f}m 腾挪绕障",
                        flush=True,
                    )
            else:
                self._blocked_hold_s = 0.0 if obs.ego.speed >= 0.45 else max(0.0, self._blocked_hold_s - 0.45 * dt)
                safe_v = math.sqrt(max(0.0, 2.0 * 0.85 * rem))
                cmd.target_speed = min(cmd.target_speed, safe_v)
                if clr < 6.8 and obs.ego.speed > safe_v + 0.15:
                    cmd.stop_dist = min(cmd.stop_dist, max(0.6, rem)) if cmd.stop_dist is not None else max(0.6, rem)
                cmd.reason = f"23_vis_yield({clr:.1f}m):{tag}"
        else:
            self._blocked_hold_s = 0.0 if obs.ego.speed >= 0.45 else max(0.0, self._blocked_hold_s - 0.45 * dt)

        # 通用静止卡滞兜底（覆盖巡检/绕障/补拍）：若非等待 NPC 让行而连续 >=3.2s 纹丝不动，后方安全时主动直线倒车脱困！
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
                self._recover_gap_wait_s = 0.0
                self._recover_start_xy = (obs.ego.x, obs.ego.y)
                self._recover_return_state = self.state
                self._recover_blocker_xy = (
                    obs.ego.x + math.cos(obs.ego.yaw) * 2.4,
                    obs.ego.y + math.sin(obs.ego.yaw) * 2.4,
                )
                self._recover_steer_side = 0.0
                self.state = "RECOVER_BACK"
                print(f"[2.3 RECOVER-STUCK] {self._recover_return_state} 静止卡滞 >=3.2s -> 直线倒车脱困", flush=True)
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
        # ---------- 阶段 1：入口读取规则说明牌（等黑贴图加载后高置信锁定） ----------
        if self.state == "READ_RULES":
            if self._read_start_xy is None:
                self._read_start_xy = (obs.ego.x, obs.ego.y)
                self._read_init_yaw = obs.ego.yaw

            rules = self._try_read_rule_board(frames, cams, frame_id, used_time=obs.used_time)
            moved_read = dist(obs.ego.x, obs.ego.y, self._read_start_xy[0], self._read_start_xy[1])
            need_codes_now = max(1, int(getattr(self, "_max_rule_codes_seen", 0)))
            if rules is None and (obs.used_time >= 9.0 or moved_read >= 7.1):
                # 优先按分编号无损投票拼全全部规则（绝不在 t=8.5s 误锁单帧错字残缺子集如“不允许题色小轿车”！）
                assembled_clean = self._assemble_per_code_rules(min_hits=1)
                if len(assembled_clean) >= need_codes_now:
                    rules = assembled_clean
                elif obs.used_time >= 12.2:
                    if assembled_clean:
                        rules = assembled_clean
                    elif self._rule_votes:
                        valid_votes = {k: v for k, v in self._rule_votes.items() if parse_compliance_rules(k)}
                        if valid_votes:
                            best_txt = max(valid_votes, key=lambda k: valid_votes[k])
                            rules = parse_compliance_rules(best_txt)
                        else:
                            best_txt = max(self._rule_votes, key=lambda k: self._rule_votes[k])
                            rules = self.llm.parse_compliance_rules_llm(best_txt) or []

            if rules:
                self._rules = rules
                clean_joined = "\n".join(f"{r.rule_code} {r.raw_text}" if not r.raw_text.upper().startswith(r.rule_code.upper()) else r.raw_text for r in rules)
                if clean_joined.strip():
                    self._raw_rule_text = clean_joined
                    self._enrich_rules_with_llm_async(self._raw_rule_text)
                elif self._rule_votes:
                    valid_votes = {k: v for k, v in self._rule_votes.items() if parse_compliance_rules(k)}
                    vote_src = valid_votes if valid_votes else self._rule_votes
                    self._raw_rule_text = max(vote_src, key=lambda k: vote_src[k])
                    self._enrich_rules_with_llm_async(self._raw_rule_text)
                print(
                    f"[2.3 RULES LOCKED] t={obs.used_time:.2f}s | {[(r.rule_code, r.mode, r.colors, r.vehicle_types) for r in rules]}",
                    flush=True,
                )
                sx_spawn, sy_spawn = self._read_start_xy or (obs.ego.x, obs.ego.y)
                self._fence_walls = build_function_zone_fence_boxes(self.bridge.regions, sx_spawn, sy_spawn)
                if self._fence_walls:
                    self.planner = CampusPlanner2D(
                        [*self.bridge.buildings, *self._fence_walls],
                        resolution=0.80,
                        inflate_m=1.65,
                        soft_buffer_m=0.8,
                    )
                self._patrol_path, self._patrol_s, self._interior_wps = build_perimeter_and_interior_patrol(
                    obs.ego.x,
                    obs.ego.y,
                    self.bridge.regions,
                    lane_spacing_m=15.0,
                )
                print(
                    f"[2.3 PATROL] 3车道围栏内全覆盖路线：总长={self._patrol_s[-1]:.1f}m 围栏墙={len(self._fence_walls)}",
                    flush=True,
                )
                self._patrol_hint = 0
                self._interior_done = False
                self._using_safe_inner_ring = False
                # 大型围栏功能区阶段一：直接驶入安全内环（半边长 0.165*L，50x50m 即 ±8.25m——位于中心岛台外侧与外围 NPC 环道内侧之间），
                # ~30s 无碰撞 360° 巡检一圈同步完成：① 全圈移动 NPC 轨迹建图 (DynamicTrafficMap)、② 中心水马/静物建图、③ 外围全车辆初筛与预读！
                fz_regs = [r for r in self.bridge.regions if r.kind == "FUNCTION_ZONE" and min(r.length, r.width) >= 18.0]
                if fz_regs:
                    r0 = fz_regs[0]
                    # 全尺度光学内缩：50×50m 采用已验证零绕障满分 ±8.6m (内缩 16.4m)；80×80m 自动外展至 ±23.1m (距外墙 16.9m)！
                    inset_l_r = min(16.9, max(4.8, 0.328 * r0.length))
                    inset_w_r = min(16.9, max(4.8, 0.328 * r0.width))
                    hl_r = max(5.5, min(0.5 * r0.length - 4.8, 0.5 * r0.length - inset_l_r))
                    hw_r = max(5.5, min(0.5 * r0.width - 4.8, 0.5 * r0.width - inset_w_r))
                    c_w, s_w = math.cos(r0.yaw_rad), math.sin(r0.yaw_rad)
                    c_i, s_i = math.cos(-r0.yaw_rad), math.sin(-r0.yaw_rad)

                    def _rw_init(lx: float, ly: float) -> Point2D:
                        return (r0.x + lx * c_w - ly * s_w, r0.y + lx * s_w + ly * c_w)

                    dx_s, dy_s = sx_spawn - r0.x, sy_spawn - r0.y
                    elx = dx_s * c_i - dy_s * s_i
                    ely = dx_s * s_i + dy_s * c_i
                    # 正交穿门进入安全内环入口点（完整保留 gate_in -> gate_mid -> ring_entry 直进段，严禁斜切甩开入口侧车辆！）
                    g_lx = max(-(0.5 * r0.length - 3.5), min(0.5 * r0.length - 3.5, elx))
                    g_ly = max(-(0.5 * r0.width - 3.5), min(0.5 * r0.width - 3.5, ely))
                    r_lx = max(-hl_r, min(hl_r, elx))
                    r_ly = max(-hw_r, min(hw_r, ely))
                    gate_in = _rw_init(g_lx, g_ly)
                    gate_mid = _rw_init(0.5 * (g_lx + r_lx), 0.5 * (g_ly + r_ly))
                    ring_entry = _rw_init(r_lx, r_ly)
                    corners = [_rw_init(+hl_r, -hw_r), _rw_init(-hl_r, -hw_r), _rw_init(-hl_r, +hw_r), _rw_init(+hl_r, +hw_r)]
                    si = min(range(4), key=lambda idx: dist(ring_entry[0], ring_entry[1], corners[idx][0], corners[idx][1]))
                    # 若入环点紧邻首个角点 (<=5.5m，如 50×50m (8.6,-4.0) 距 (8.6,-8.6) 仅 4.6m)，跳过短折腿从 gate_mid 顺滑切角，
                    # 避免 90° 朝南直冲南侧违停车触发 18s BEZIER-BYPASS（完整保留 gate_in -> gate_mid 正交穿门读东侧三轮车！）
                    if dist(ring_entry[0], ring_entry[1], corners[si][0], corners[si][1]) <= 5.5:
                        wps_recon = [(obs.ego.x, obs.ego.y), gate_in, gate_mid, *[corners[(si + k) % 4] for k in range(4)], ring_entry]
                    else:
                        wps_recon = [(obs.ego.x, obs.ego.y), gate_in, gate_mid, ring_entry, *[corners[(si + k) % 4] for k in range(4)], ring_entry]
                    self._patrol_path = resample_polyline(_round_corners_bezier(wps_recon, max_cut_m=3.6), step=0.7)
                    self._patrol_s = cumulative_arc_lengths(self._patrol_path)
                    self._patrol_hint = 0
                    # 不再在侦察开始就锁死 _interior_done：环扫完成后需要有机会执行漏角补扫 + 补拍队列净化
                    self._interior_done = False
                    self._using_safe_inner_ring = True
                    self._ring_reg = r0
                    self._ring_hlhw = (hl_r, hw_r)
                    self._ring_sense = -1
                    self._flow_checked = False
                    print(
                        f"[2.3 PHASE-1 RECON] 启用安全内环侦察巡检 ±({hl_r:.1f},{hw_r:.1f})m 总长={self._patrol_s[-1]:.1f}m "
                        f"(同步学习全圈移动NPC轨迹+静物建图+外围车预筛)",
                        flush=True,
                    )
                self.state = "PATROL_SWEEP"
            else:
                moved = dist(obs.ego.x, obs.ego.y, self._read_start_xy[0], self._read_start_xy[1])
                # 前 2.0s 原地等入口规则牌贴图加载，随后以 1.15m/s 缓进 7.2m（多采 6~8 帧高清近景 OCR，避免高速飞过龙门牌！）
                if obs.used_time < 2.0 or moved >= 7.2:
                    return PlanCmd(mode="HOLD", target_speed=0.0, gear=1, reason="23_wait_rule_board"), None
                lx = obs.ego.x + math.cos(self._read_init_yaw) * 5.0
                ly = obs.ego.y + math.sin(self._read_init_yaw) * 5.0
                return (
                    PlanCmd(
                        mode="TRACK",
                        target_speed=1.15,
                        speed_ceiling=self.cfg.hard_speed_ceiling_mps,
                        lookahead=(lx, ly),
                        path_yaw=self._read_init_yaw,
                        gear=1,
                        reason="23_creep_read_rules",
                    ),
                    None,
                )

        # 统一高频 4 路并行追踪 + 前/后/转弯内侧安全净距线程（单槽最新帧邮箱覆盖，零帧间空转等待！）
        if self.state in ("OBSERVE_TRAFFIC", "PATROL_SWEEP", "DETOUR", "CLOSEUP", "RECOVER_BACK"):
            if (not self._visit_pts) or dist(obs.ego.x, obs.ego.y, self._visit_pts[-1][0], self._visit_pts[-1][1]) >= 1.5:
                self._visit_pts.append((obs.ego.x, obs.ego.y))
        if (
            self.state in ("OBSERVE_TRAFFIC", "PATROL_SWEEP", "DETOUR", "CLOSEUP", "RECOVER_BACK", "EXIT_TO_SAFE_STOP")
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
                        "observe_only": (self.state == "OBSERVE_TRAFFIC"),
                        "wide_turn": (self.state == "CLOSEUP") or (abs(self.bridge._last_cmd_steer) >= 0.45),
                        "turn_side": turn_side,
                    },
                    replace_pending=True,
                )

        t_lim = max(200.0, float(getattr(obs, "time_limit", 200.0) or 200.0))
        t_force_report = max(30.0, t_lim - 32.0)
        t_closeup_cutoff = max(25.0, t_lim - 44.0)
        t_interior_cutoff = max(25.0, t_lim - 62.0)
        t_blind_cutoff = max(25.0, t_lim - 90.0)

        if obs.used_time >= t_force_report and self.state not in ("EXIT_TO_SAFE_STOP", "PRE_REPORT_STOP", "HOLD_REPORT"):
            self.state = "PRE_REPORT_STOP"

        # ---------- 阶段 1.5：功能区中心 360° 全景侦察移动 NPC 轨迹，完成后自动生成无 NPC 安全巡检环 ----------
        if self.state == "OBSERVE_TRAFFIC":
            self._obs_total_s += dt
            pt_obs = self._obs_stage_pt or (obs.ego.x, obs.ego.y)
            d_obs = dist(obs.ego.x, obs.ego.y, pt_obs[0], pt_obs[1])
            at_obs = d_obs <= 2.2 or self._obs_total_s >= 11.0
            if at_obs:
                self._obs_hold_s += dt
            has_dyn = self.traffic_map.has_dynamic_traffic
            # 静态场景：在中心全景静止观测 4.5s 确认零 NPC 即刻退出；动态场景：持续观察 12~14s 完整测绘全圈四侧 NPC 轨迹！
            done_static = (not has_dyn) and self._obs_hold_s >= 4.5
            done_dyn = has_dyn and (
                self._obs_hold_s >= 14.0 or (len(self.traffic_map.segments) >= 26 and self._obs_hold_s >= 9.0)
            )
            if done_static or done_dyn or self._obs_total_s >= 24.0:
                fz_regs = [r for r in self.bridge.regions if r.kind == "FUNCTION_ZONE" and min(r.length, r.width) >= 18.0]
                if has_dyn and fz_regs:
                    r0 = fz_regs[0]
                    hl_s, hw_s, _ = self.traffic_map.pick_safe_patrol_ring(r0, self._snap_static_obs)
                    c_w, s_w = math.cos(r0.yaw_rad), math.sin(r0.yaw_rad)

                    def _rw(lx: float, ly: float) -> Point2D:
                        return (r0.x + lx * c_w - ly * s_w, r0.y + lx * s_w + ly * c_w)

                    corners = [_rw(+hl_s, -hw_s), _rw(-hl_s, -hw_s), _rw(-hl_s, +hw_s), _rw(+hl_s, +hw_s)]
                    si = min(range(4), key=lambda idx: dist(obs.ego.x, obs.ego.y, corners[idx][0], corners[idx][1]))
                    ring = [corners[(si + k) % 4] for k in range(4)]
                    wps = [(obs.ego.x, obs.ego.y), *ring, ring[0]]
                    self._patrol_path = resample_polyline(_round_corners_bezier(wps, max_cut_m=3.0), step=0.7)
                    self._patrol_s = cumulative_arc_lengths(self._patrol_path)
                    self._patrol_hint = 0
                    self._interior_done = True
                    self._using_safe_inner_ring = True
                    xs_n = [p[0] for p in self.traffic_map.sample_points]
                    ys_n = [p[1] for p in self.traffic_map.sample_points]
                    bbox_s = f"x=[{min(xs_n):.1f},{max(xs_n):.1f}] y=[{min(ys_n):.1f},{max(ys_n):.1f}]" if xs_n else ""
                    print(
                        f"[2.3 TRAFFIC LEARNED] {self.traffic_map.summary_str(r0)} {bbox_s} -> "
                        f"自动切换无NPC安全内环 ±({hl_s:.1f},{hw_s:.1f})m 总长={self._patrol_s[-1]:.1f}m",
                        flush=True,
                    )
                else:
                    # 静态场景（如 2.3 一/二）：从当前中心点就近接回默认黄金外围环
                    self._patrol_path, self._patrol_s, self._interior_wps = build_perimeter_and_interior_patrol(
                        obs.ego.x,
                        obs.ego.y,
                        self.bridge.regions,
                        lane_spacing_m=15.0,
                    )
                    self._patrol_hint = 0
                    print(
                        f"[2.3 OBSERVE DONE] 中心全景确认无活跃移动NPC ({self.traffic_map.summary_str()}) -> 按默认黄金环巡检",
                        flush=True,
                    )
                self.state = "PATROL_SWEEP"
                return PlanCmd(mode="HOLD", target_speed=0.0, gear=1, reason="23_observe_to_patrol"), None

            if at_obs:
                return (
                    PlanCmd(
                        mode="HOLD",
                        target_speed=0.0,
                        stop_dist=0.0,
                        gear=1,
                        reason=f"23_observe_traffic(segs={len(self.traffic_map.segments)})",
                    ),
                    None,
                )
            cmd_obs = PlanCmd(
                mode="TRACK",
                target_speed=min(3.5, math.sqrt(max(0.5, 2.0 * 1.15 * d_obs))),
                speed_ceiling=self.cfg.hard_speed_ceiling_mps,
                lookahead=pt_obs,
                path_yaw=math.atan2(pt_obs[1] - obs.ego.y, pt_obs[0] - obs.ego.x),
                stop_dist=d_obs,
                gear=1,
                reason="23_enter_observe_center",
            )
            return self._apply_visual_yield(obs, cmd_obs, dt, frame_id), None

        unread_near = any(dist(obs.ego.x, obs.ego.y, ux, uy) <= 9.8 for ux, uy in self._snap_unread_centers)
        in_phase1_recon = self._using_safe_inner_ring and (not self._interior_done)
        is_large_zone = self._ring_reg is not None and max(self._ring_reg.length, self._ring_reg.width) >= 65.0
        no_dyn_23 = (not self.traffic_map.has_dynamic_traffic) and (not self._snap_moving_npcs)
        p1_fast_v = 3.35 if is_large_zone else (3.30 if no_dyn_23 else 2.65)
        sweep_v = (
            min(2.20 if unread_near else p1_fast_v, self.cfg.patrol_speed_mps)
            if in_phase1_recon
            else (min(2.35, self.cfg.patrol_speed_mps) if unread_near else min(3.35, self.cfg.patrol_speed_mps))
        )

        # ---------- 阶段 2：功能区全覆盖巡检（若巡检中首次发现动态 NPC 轨迹，立即动态切入无 NPC 安全内环！） ----------
        if self.state == "PATROL_SWEEP":
            # 若在静态黄金外环补扫途中突现移动 NPC，立刻中止外环转入交通感知 CLOSEUP，绝不与 NPC 抢道！
            if self._gap_sweep_active and self.traffic_map.has_dynamic_traffic:
                self._gap_sweep_active = False
                cand_ids = list(dict.fromkeys([*self._snap_pending_ids, *self._snap_gap_ids]))
                pending = [tid for tid in cand_ids if tid not in self._closeup_visited and tid not in self._snap_done_ids]
                print("[2.3 GAP-SWEEP] 途中检出动态 NPC -> 立即脱离外环切入交通感知补拍", flush=True)
                if pending and obs.used_time < t_closeup_cutoff and self._enqueue_nbv_closeup(obs, pending):
                    self.state = "CLOSEUP"
                else:
                    self.state = "PRE_REPORT_STOP"
                return PlanCmd(mode="HOLD", target_speed=0.0, gear=1, reason="23_abort_gap_for_npc"), None
            if (not self._using_safe_inner_ring) and self.traffic_map.has_dynamic_traffic:
                fz_regs = [r for r in self.bridge.regions if r.kind == "FUNCTION_ZONE" and min(r.length, r.width) >= 18.0]
                if fz_regs:
                    r0 = fz_regs[0]
                    hl_s, hw_s, _ = self.traffic_map.pick_safe_patrol_ring(r0, self._snap_static_obs)
                    c_w, s_w = math.cos(r0.yaw_rad), math.sin(r0.yaw_rad)

                    def _rw2(lx: float, ly: float) -> Point2D:
                        return (r0.x + lx * c_w - ly * s_w, r0.y + lx * s_w + ly * c_w)

                    corners = [_rw2(+hl_s, -hw_s), _rw2(-hl_s, -hw_s), _rw2(-hl_s, +hw_s), _rw2(+hl_s, +hw_s)]
                    si = min(range(4), key=lambda idx: dist(obs.ego.x, obs.ego.y, corners[idx][0], corners[idx][1]))
                    ring = [corners[(si + k) % 4] for k in range(4)]
                    wps = [(obs.ego.x, obs.ego.y), *ring, ring[0]]
                    self._patrol_path = resample_polyline(_round_corners_bezier(wps, max_cut_m=3.0), step=0.7)
                    self._patrol_s = cumulative_arc_lengths(self._patrol_path)
                    self._patrol_hint = 0
                    self._interior_done = True
                    self._using_safe_inner_ring = True
                    print(
                        f"[2.3 LIVE-ADAPT] 巡检途中检出移动NPC ({self.traffic_map.summary_str(r0)}) -> 即时切入安全内环 ±({hl_s:.1f},{hw_s:.1f})m",
                        flush=True,
                    )
            # 抗内环重演变体：若在阶段一学到移动 NPC 恰好运行在当前内环半径附近 (<2.2m)，自动调用 pick_safe_patrol_ring 动态移环避让！
            if (
                self._using_safe_inner_ring
                and (not self._interior_done)
                and self._ring_reg is not None
                and self._ring_hlhw is not None
                and self.traffic_map.has_ring_topology(self._ring_reg)
                and len(self.traffic_map.segments) >= 8
            ):
                axes_chk = self.traffic_map.estimate_npc_ring_axes(self._ring_reg)
                cur_hl, cur_hw = self._ring_hlhw
                if axes_chk is not None and min(abs(cur_hl - axes_chk[0]), abs(cur_hw - axes_chk[1])) < 2.2:
                    hl_s, hw_s, _ = self.traffic_map.pick_safe_patrol_ring(self._ring_reg, self._snap_static_obs)
                    if max(abs(hl_s - cur_hl), abs(hw_s - cur_hw)) >= 1.5:
                        r0 = self._ring_reg
                        c_w, s_w = math.cos(r0.yaw_rad), math.sin(r0.yaw_rad)
                        corners = [
                            (r0.x + lx * c_w - ly * s_w, r0.y + lx * s_w + ly * c_w)
                            for lx, ly in ((+hl_s, -hw_s), (-hl_s, -hw_s), (-hl_s, +hw_s), (+hl_s, +hw_s))
                        ]
                        si = min(range(4), key=lambda idx: dist(obs.ego.x, obs.ego.y, corners[idx][0], corners[idx][1]))
                        ring = [corners[(si + k) % 4] for k in range(4)]
                        wps = [(obs.ego.x, obs.ego.y), *ring, ring[0]]
                        self._patrol_path = resample_polyline(_round_corners_bezier(wps, max_cut_m=3.4), step=0.7)
                        self._patrol_s = cumulative_arc_lengths(self._patrol_path)
                        self._patrol_hint = 0
                        self._ring_hlhw = (hl_s, hw_s)
                        print(
                            f"[2.3 RING-RELOC] 检测到 NPC 环道 ({axes_chk[0]:.1f},{axes_chk[1]:.1f})m 与初始内环重合 -> 自动迁移至安全环 ±({hl_s:.1f},{hw_s:.1f})m",
                            flush=True,
                        )
            self._maybe_align_ring_flow(obs)
            cmd, self._patrol_hint, rem = self.bridge.track_polyline_cmd(
                obs,
                self._patrol_path,
                self._patrol_s,
                self._patrol_hint,
                target_speed=sweep_v,
                loop=False,
                stop_at_end=True,
                reason="23_patrol_read" if unread_near else "23_patrol_sweep",
            )
            if rem <= 1.4:
                fz_r0 = next((r for r in self.bridge.regions if r.kind == "FUNCTION_ZONE"), None)
                t_el = max(0.5, obs.used_time - (self._track_t0 or obs.used_time))
                hz_tr = self._track_cycles / t_el
                print(
                    f"[2.3 PHASE-1 DONE] t={obs.used_time:.1f}s track={hz_tr:.1f}Hz({self._track_cycles}次, avg={getattr(self._vision_worker, 'avg_ms', 0.0):.0f}ms) | "
                    f"NPC轨迹: {self.traffic_map.summary_str(fz_r0)}",
                    flush=True,
                )
                if (not self._interior_done) and (not self._using_safe_inner_ring):
                    self._interior_done = True
                    if obs.used_time < t_interior_cutoff and self._plan_interior_sweep(obs, frame_id):
                        return cmd, None
                self._interior_done = True
                # 静态场景盲区兜底补扫：仅当阶段一未检出任何待补拍疑似违规车且外围确有盲区时才外环补扫；
                # >=62m 超大功能区（如 80×80m）即使有动态 NPC 也会按软代价查漏中心盲区，避免中心腹地漏检！
                cand_ids = list(dict.fromkeys([*self._snap_pending_ids, *self._snap_gap_ids]))
                pending = [tid for tid in cand_ids if tid not in self._closeup_visited and tid not in self._snap_done_ids]
                unread_suspects = [
                    tid for tid in pending if (not self._is_target_covered(tid)) and self._snap_track_suspect.get(tid, True)
                ]
                huge_center_blind = (
                    self._ring_reg is not None
                    and min(self._ring_reg.length, self._ring_reg.width) >= 62.0
                    and (
                        (not self._visit_pts)
                        or min(dist(self._ring_reg.x, self._ring_reg.y, vx, vy) for vx, vy in self._visit_pts) > 13.5
                    )
                )
                # 静态场景高效收敛（复刻 175552.log 1000分与 145836.log 1072.81分）：
                # 若阶段一已完成全圈侦察且已发现疑似违规车且所有 FORBID 规则均有候选命中，直接把充裕 ~110s 交给 NBV+TSP 定向补拍，
                # 彻底消除 090127.log 冗余跑第二圈 ±10.8m 外环白耗 71s 导致补拍来不及读全蓝车！
                # 仅当「无任何待补拍车 / 存在 0 匹配空缺规则 / >=62m 超大区中心盲区」时才执行定向盲区补扫。
                if (
                    (not self._gap_sweep_done)
                    and self._using_safe_inner_ring
                    and obs.used_time < t_blind_cutoff
                ):
                    if (
                        ((not self.traffic_map.has_dynamic_traffic) and ((not unread_suspects) or (not self._snap_all_rules_matched)))
                        or huge_center_blind
                    ):
                        self._gap_sweep_done = True
                        blind_max = 6 if ((not self.traffic_map.has_dynamic_traffic) and (not self._snap_all_rules_matched)) else 3
                        if self._plan_blind_check(obs, max_pts=blind_max):
                            return cmd, None
                self._gap_sweep_active = False
                if pending and obs.used_time < t_closeup_cutoff and self._enqueue_nbv_closeup(obs, pending):
                    self.state = "CLOSEUP"
                else:
                    self.state = "PRE_REPORT_STOP"
            else:
                return self._apply_visual_yield(obs, cmd, dt, frame_id), None

        # ---------- 阶段 2.2：带转向安全倒车腾挪（实测倒够 2.8m；动态场景倒过 NPC 车道前先等间隙且绝不停在车道中央！） ----------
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
            # 只要车尾尚未侵入 NPC 物理碰撞核心 (ego_rear_risk < 0.90) 且继续倒车将进入 NPC 车道，每一帧持续监测来车间隙，绝不因 backed_m>=0.5 放任倒进第二辆 NPC！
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
                        reg=self._ring_reg,
                    )
                    if not safe_rg:
                        self._recover_gap_wait_s += dt
                        return (
                            PlanCmd(
                                mode="HOLD",
                                target_speed=0.0,
                                stop_dist=0.0,
                                gear=1,
                                reason=f"23_rev_gap_wait(ttc={ttc_rg:.1f}s)",
                            ),
                            None,
                        )
            self._recover_s += dt
            in_npc_lane = ego_body_risk >= 0.50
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
            rear_lim = 1.35 if static_rear_rev else (2.2 if in_npc_lane else (3.6 if self.traffic_map.has_dynamic_traffic else 2.2))
            rear_blocked = (self._recover_s >= 0.25) and (
                self._rear_clr_m < rear_lim or ((not in_npc_lane) and vo_rev["rear_threat"])
            )
            base_back_m = 3.0 if (self._recover_return_state == "CLOSEUP" and not self.traffic_map.has_dynamic_traffic) else 2.8
            target_back_m = min(base_back_m, float(getattr(self, "_recover_target_back_m", base_back_m)))
            done_back = (
                (backed_m >= 6.4 or self._recover_s >= 12.0)
                if in_npc_lane
                else (backed_m >= target_back_m or self._recover_s >= 6.4)
            )
            if done_back or rear_blocked:
                # 倒车到位后先在 R 挡稳停至 <=0.22 m/s 再切前进挡，杜绝带倒滑速度切 D 挡引发加速度尖峰
                if obs.ego.speed > 0.22 and self._recover_s < 8.0:
                    return (
                        PlanCmd(mode="HOLD", target_speed=0.0, stop_dist=0.0, gear=2, reason="23_rev_settle"),
                        None,
                    )
                self._recover_s = 0.0
                self._recover_gap_wait_s = 0.0
                self._blocked_hold_s = 0.0
                self._post_recover_grace_s = 1.4
                # 黄金外环补扫若单角连续受阻 >=2 次：优先沿外环前跳 16m 扫完其余无阻挡边，仅剩末尾不足 16m 时才中止转入补拍队列！
                sweep_abort = False
                if self._gap_sweep_active and self._spot_recover_count >= 2:
                    cur_gs = self._patrol_s[min(self._patrol_hint, len(self._patrol_s) - 1)] if self._patrol_s else 0.0
                    jumped_gs = False
                    for idx_gs in range(self._patrol_hint, len(self._patrol_path)):
                        if self._patrol_s[idx_gs] - cur_gs >= 16.0:
                            self._patrol_hint = idx_gs
                            self._spot_recover_count = 0
                            self.state = "PATROL_SWEEP"
                            jumped_gs = True
                            print(f"[2.3 GAP-SWEEP] 局部角点受阻 -> 跳过阻塞角推进外环点 #{self._patrol_hint} 继续扫其余侧", flush=True)
                            break
                    if jumped_gs:
                        return PlanCmd(mode="HOLD", target_speed=0.0, gear=1, reason="23_recover_done"), None
                    sweep_abort = True
                    self._gap_sweep_active = False
                    self._interior_done = True
                    print("[2.3 GAP-SWEEP] 末段连续受阻 -> 中止补扫，转入补拍队列", flush=True)
                if self._recover_return_state == "DETOUR" and getattr(self, "_detour_return_state", "PATROL_SWEEP") == "CLOSEUP":
                    self._detour_return_state = "PATROL_SWEEP"
                    self._active_closeup_id = None
                    self.state = "CLOSEUP"
                elif self._recover_return_state == "CLOSEUP":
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
                    and (not sweep_abort)
                    and self._spot_recover_count <= 2
                    and self._plan_detour_around_front(obs, frame_id, extra_blocker_xy=self._recover_blocker_xy, rejoin_ahead_m=16.5)
                ):
                    self.state = "DETOUR"
                elif self._interior_done:
                    self._spot_recover_count = 0
                    self._gap_sweep_active = False
                    pending = [tid for tid in dict.fromkeys([*self._snap_pending_ids, *self._snap_gap_ids]) if tid not in self._closeup_visited and tid not in self._snap_done_ids]
                    if pending and obs.used_time < t_closeup_cutoff and self._enqueue_nbv_closeup(obs, pending):
                        self.state = "CLOSEUP"
                        print(f"[2.3 SKIP->CLOSEUP] 内部段受阻 -> 切 NBV+TSP 补拍队列 {self._closeup_queue}", flush=True)
                    else:
                        self.state = "PRE_REPORT_STOP"
                else:
                    self._spot_recover_count = 0
                    cur_s = self._patrol_s[min(self._patrol_hint, len(self._patrol_s) - 1)]
                    jumped = False
                    for idx in range(self._patrol_hint, len(self._patrol_path)):
                        if self._patrol_s[idx] - cur_s >= 18.0:
                            self._patrol_hint = idx
                            jumped = True
                            break
                    if not jumped and self._patrol_path:
                        self._patrol_hint = len(self._patrol_path) - 1
                    self.state = "PATROL_SWEEP"
                    print(f"[2.3 SKIP] 同处双车受阻 -> 跳过死角段，推进巡检点 #{self._patrol_hint}", flush=True)
                return PlanCmd(mode="HOLD", target_speed=0.0, gear=1, reason="23_recover_done"), None
            lat_off = 0.0 if (in_npc_lane and backed_m >= 0.8) else (2.0 * self._recover_steer_side)
            bx = obs.ego.x - c_y * 6.0 - s_y * lat_off
            by = obs.ego.y - s_y * 6.0 + c_y * lat_off
            return (
                PlanCmd(
                    mode="PARK",
                    target_speed=2.6 if in_npc_lane else 2.0,
                    speed_ceiling=self.cfg.hard_speed_ceiling_mps,
                    lookahead=(bx, by),
                    path_yaw=wrap_pi(obs.ego.yaw + math.pi),
                    has_rev_ref=True,
                    gear=2,
                    reason=f"23_recover_rev({backed_m:.1f}m)",
                ),
                None,
            )

        # ---------- 阶段 2.5：局域避障 ----------
        if self.state == "DETOUR":
            self._detour_elapsed_s += dt
            cmd, self._detour_hint, rem = self.bridge.track_polyline_cmd(
                obs,
                self._detour_path,
                self._detour_s,
                self._detour_hint,
                target_speed=min(2.55, sweep_v + 0.15) if unread_near else min(3.2, sweep_v + 0.2),
                loop=False,
                stop_at_end=False,
                reason="23_detour",
            )
            if rem <= 1.8 or self._detour_elapsed_s >= 14.0:
                if getattr(self, "_detour_return_state", "PATROL_SWEEP") == "CLOSEUP":
                    self._detour_return_state = "PATROL_SWEEP"
                    self.state = "CLOSEUP"
                    return PlanCmd(mode="HOLD", target_speed=0.0, gear=1, reason="23_evade_to_closeup"), None
                self._patrol_hint = max(self._patrol_hint, self._detour_rejoin_idx)
                self.state = "PATROL_SWEEP"
            return self._apply_visual_yield(obs, cmd, dt, frame_id), None

        # ---------- 阶段 3：低置信度车辆定向补拍 ----------
        if self.state == "CLOSEUP":
            if self._active_closeup_id is None:
                self._closeup_elapsed_s = 0.0
                hx_c, hy_c = math.cos(obs.ego.yaw), math.sin(obs.ego.yaw)
                while self._closeup_queue:
                    # 动态 NPC 场景按顺流环向角进度挑选下一目标（一圈 CW/CCW 顺扫绝不折返拉锯）；静态场景按距离+航向转角择优
                    flow_s = (
                        self.traffic_map.estimate_npc_flow_sense(self._ring_reg)
                        if (self.traffic_map.has_dynamic_traffic and self._ring_reg is not None)
                        else 0
                    )
                    uncovered_set = getattr(self, "_snap_uncovered_rule_tids", set())
                    if flow_s != 0 and self._ring_reg is not None:
                        ang_ego = math.atan2(obs.ego.y - self._ring_reg.y, obs.ego.x - self._ring_reg.x)

                        def _ring_order_key(qi: int) -> tuple[int, float]:
                            tid_q = self._closeup_queue[qi]
                            xy_q = self._snap_track_xy.get(tid_q)
                            if xy_q is None:
                                return (3, 1e6)
                            # 四级证据分层：Tier 0=当前0确权命中的空缺规则独苗（500分！），Tier 1=其他命中违规近景真实静车，Tier 2=远距(>9.0m)或待甄别车，Tier 3=低帧残影！
                            dep_q = getattr(self, "_snap_track_best_depth", {}).get(tid_q, 6.0)
                            high_ev = (
                                self._snap_track_static_conf.get(tid_q, False)
                                or self._snap_track_plaque.get(tid_q, 0) >= 1
                                or (self._snap_track_sf.get(tid_q, 0) >= 10 and dep_q <= 9.0)
                            )
                            likely_v = self._snap_track_likely_viol.get(tid_q, False)
                            is_uncov = tid_q in uncovered_set
                            if is_uncov and high_ev:
                                tier = 0
                            elif likely_v and high_ev:
                                tier = 1
                            elif likely_v or high_ev or is_uncov:
                                tier = 2
                            else:
                                tier = 3
                            ang_q = math.atan2(xy_q[1] - self._ring_reg.y, xy_q[0] - self._ring_reg.x)
                            da = ((ang_ego - ang_q) if flow_s < 0 else (ang_q - ang_ego)) % (2.0 * math.pi)
                            if da > 2.0 * math.pi - 0.25:
                                da = 0.0
                            return (tier, da * 20.0 + dist(obs.ego.x, obs.ego.y, xy_q[0], xy_q[1]) * 0.25)

                        best_qi = min(range(len(self._closeup_queue)), key=_ring_order_key)
                    else:
                        def _static_order_key(qi: int) -> tuple[int, float]:
                            tid_q = self._closeup_queue[qi]
                            xy_q = self._snap_track_xy.get(tid_q)
                            if xy_q is None:
                                return (4, 1e6)
                            dep_q = getattr(self, "_snap_track_best_depth", {}).get(tid_q, 6.0)
                            high_ev = (
                                self._snap_track_static_conf.get(tid_q, False)
                                or self._snap_track_plaque.get(tid_q, 0) >= 1
                                or (self._snap_track_sf.get(tid_q, 0) >= 10 and dep_q <= 9.0)
                            )
                            likely_v = self._snap_track_likely_viol.get(tid_q, False)
                            is_uncov = tid_q in uncovered_set
                            if is_uncov and high_ev:
                                tier = 0
                            elif likely_v and high_ev:
                                tier = 1
                            elif is_uncov or likely_v or high_ev:
                                tier = 2
                            else:
                                tier = 3
                            d_ang = abs(
                                wrap_pi(
                                    math.atan2(xy_q[1] - obs.ego.y, xy_q[0] - obs.ego.x) - obs.ego.yaw
                                )
                            )
                            return (tier, dist(obs.ego.x, obs.ego.y, xy_q[0], xy_q[1]) + d_ang * 12.0)

                        best_qi = min(range(len(self._closeup_queue)), key=_static_order_key)
                    tid = self._closeup_queue.pop(best_qi)
                    self._closeup_visited.add(tid)
                    xy = self._snap_track_xy.get(tid)
                    if xy is not None and (not self._is_target_covered(tid)) and self._snap_track_suspect.get(tid, True):
                        if self._plan_closeup_for_xy(obs, tid, xy[0], xy[1]):
                            self._spot_recover_count = 0
                            break
                if self._active_closeup_id is None:
                    if self._closeup_pass_count < 1 and obs.used_time < t_closeup_cutoff:
                        # 二次复拍仅针对仍未读清的疑似违规真实静车（带黄牌或连续 >=6 帧），绝不重复追踪低帧数 NPC 残影！
                        still_unread = [
                            tid
                            for tid in dict.fromkeys([*self._snap_pending_ids, *self._snap_gap_ids])
                            if (not self._is_target_covered(tid))
                            and self._snap_track_suspect.get(tid, True)
                            and (self._snap_track_plaque.get(tid, 0) >= 1 or self._snap_track_sf.get(tid, 0) >= 6 or tid in self._snap_gap_ids)
                        ]
                        if still_unread and self._enqueue_nbv_closeup(obs, still_unread):
                            self._closeup_pass_count += 1
                            self._closeup_visited.clear()
                            while self._closeup_queue:
                                tid = self._closeup_queue.pop(0)
                                self._closeup_visited.add(tid)
                                xy = self._snap_track_xy.get(tid)
                                if xy is not None and (not self._is_target_covered(tid)) and self._snap_track_suspect.get(tid, True):
                                    if self._plan_closeup_for_xy(obs, tid, xy[0], xy[1], flip_side=True):
                                        break
                    if self._active_closeup_id is None:
                        # 补拍完毕后兜底核查：若仍有规则 0 匹配（如角落红车漏读）且时间充裕，强制执行盲区边界查漏，绝不 t=93s 带着 R01=[] 提前交卷！
                        t_blind_fallback = max(30.0, t_lim - 55.0)
                        if (
                            (not self._gap_sweep_done)
                            and ((not self._snap_all_rules_matched) or ((not self.traffic_map.has_dynamic_traffic) and len(self._snap_confirmed_xys) < 3))
                            and obs.used_time < t_blind_fallback
                        ):
                            self._gap_sweep_done = True
                            blind_max = 6 if ((not self.traffic_map.has_dynamic_traffic) and (not self._snap_all_rules_matched)) else 3
                            if self._plan_blind_check(obs, max_pts=blind_max):
                                self.state = "PATROL_SWEEP"
                                return PlanCmd(mode="HOLD", target_speed=0.0, gear=1, reason="23_to_blind_check"), None
                        # 若当前停在已学 NPC 走廊内，先退回无 NPC 安全中心再稳停上报，防止交卷停车期间被追尾！
                        fz_regs = [r for r in self.bridge.regions if r.kind == "FUNCTION_ZONE" and min(r.length, r.width) >= 18.0]
                        if (
                            self.traffic_map.has_dynamic_traffic
                            and fz_regs
                            and self._traffic_risk(obs.ego.x, obs.ego.y) >= 0.30
                            and obs.used_time < max(30.0, t_lim - 38.0)
                        ):
                            fz0 = fz_regs[0]
                            vx_in, vy_in = fz0.x - obs.ego.x, fz0.y - obs.ego.y
                            dn = max(1e-3, math.hypot(vx_in, vy_in))
                            pull_d = min(4.5, dn)
                            safe_pt = (obs.ego.x + vx_in / dn * pull_d, obs.ego.y + vy_in / dn * pull_d)
                            res_s = self.planner.plan(
                                (obs.ego.x, obs.ego.y),
                                safe_pt,
                                extra_obstacles=self._snap_static_obs,
                                resample_step=0.6,
                                soft_cost_fn=self._traffic_risk,
                            )
                            if res_s.ok and len(res_s.points) >= 2:
                                self._safe_exit_path = res_s.points
                                self._safe_exit_s = cumulative_arc_lengths(res_s.points)
                                self._safe_exit_hint = 0
                                self._safe_exit_elapsed_s = 0.0
                                self.state = "EXIT_TO_SAFE_STOP"
                                print(f"[2.3 SAFE-EXIT] 脱离 NPC 走廊移至安全停靠点 ({safe_pt[0]:.1f},{safe_pt[1]:.1f}) 后交卷", flush=True)
                            else:
                                self.state = "PRE_REPORT_STOP"
                        else:
                            self.state = "PRE_REPORT_STOP"
            if self.state == "CLOSEUP":
                # 在安全等待 NPC 间隙（gap_wait / vo_yield）期间暂停卡滞与超时计数，杜绝高密度 NPC 变体因合法等车误弃目标！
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
                cu_speed = 2.6 if d_tgt > 9.5 else (1.75 if d_tgt > 6.5 else 1.45)
                cmd, self._detour_hint, rem = self.bridge.track_polyline_cmd(
                    obs,
                    self._detour_path,
                    self._detour_s,
                    self._detour_hint,
                    target_speed=cu_speed,
                    loop=False,
                    stop_at_end=False,
                    reason=f"23_closeup#{self._active_closeup_id}",
                )
                done_ocr = self._is_target_covered(self._active_closeup_id)
                cu_timeout = 22.0
                # 绝对围栏硬墙护栏 + 防偏离补拍线保护（零延迟生效，50×50m/80×80m 距墙 <=4.2m 且朝向围栏外时立即刹停倒回场内，严禁冲穿围栏！）
                cur_det = self._detour_path[min(self._detour_hint, len(self._detour_path) - 1)] if self._detour_path else (obs.ego.x, obs.ego.y)
                off_det = (self._closeup_elapsed_s >= 2.0) and (dist(obs.ego.x, obs.ego.y, cur_det[0], cur_det[1]) > 8.5)
                fence_danger = False
                if self._ring_reg is not None:
                    rr = self._ring_reg
                    cr, sr = math.cos(-rr.yaw_rad), math.sin(-rr.yaw_rad)
                    elx_c = (obs.ego.x - rr.x) * cr - (obs.ego.y - rr.y) * sr
                    ely_c = (obs.ego.x - rr.x) * sr + (obs.ego.y - rr.y) * cr
                    head_lx = math.cos(obs.ego.yaw) * cr - math.sin(obs.ego.yaw) * sr
                    head_ly = math.cos(obs.ego.yaw) * sr + math.sin(obs.ego.yaw) * cr
                    f_margin = min(4.2, 0.16 * min(rr.length, rr.width))
                    hl_lim = 0.5 * rr.length - f_margin
                    hw_lim = 0.5 * rr.width - f_margin
                    fence_danger = (
                        (elx_c > hl_lim and head_lx > 0.15)
                        or (elx_c < -hl_lim and head_lx < -0.15)
                        or (ely_c > hw_lim and head_ly > 0.15)
                        or (ely_c < -hw_lim and head_ly < -0.15)
                        or (abs(elx_c) > 0.5 * rr.length - 2.4)
                        or (abs(ely_c) > 0.5 * rr.width - 2.4)
                    )
                if fence_danger:
                    print(f"[2.3 FENCE-GUARD] 临近围栏外沿 ({obs.ego.x:.1f},{obs.ego.y:.1f}) -> 立即刹停并倒回场内！", flush=True)
                    self._active_closeup_id = None
                    self._closeup_stuck_s = 0.0
                    if self._rear_clr_m >= 1.85:
                        self._recover_s = 0.0
                        self._recover_gap_wait_s = 0.0
                        self._recover_start_xy = (obs.ego.x, obs.ego.y)
                        self._recover_return_state = "CLOSEUP"
                        self._recover_blocker_xy = (
                            obs.ego.x + math.cos(obs.ego.yaw) * 2.4,
                            obs.ego.y + math.sin(obs.ego.yaw) * 2.4,
                        )
                        self._recover_steer_side = 0.0
                        self._recover_target_back_m = min(2.6, max(1.4, self._rear_clr_m - 1.35))
                        self.state = "RECOVER_BACK"
                    return (
                        PlanCmd(
                            mode="HOLD",
                            target_speed=0.0,
                            stop_dist=0.0,
                            gear=1,
                            reason="23_fence_hard_stop",
                        ),
                        None,
                    )
                reached_end = (rem <= 1.2) and (self._closeup_elapsed_s >= 1.8 or done_ocr)
                if reached_end or done_ocr or off_det or self._closeup_elapsed_s >= cu_timeout or self._closeup_stuck_s >= 6.5:
                    if off_det:
                        print(f"[2.3 CLOSEUP-GUARD] 偏离补拍线 ({obs.ego.x:.1f},{obs.ego.y:.1f}) -> 中止并重排下一目标", flush=True)
                    self._active_closeup_id = None
                    self._closeup_stuck_s = 0.0
                    if off_det:
                        return PlanCmd(mode="HOLD", target_speed=0.0, stop_dist=0.0, gear=1, reason="23_closeup_off_hold"), None
                return self._apply_visual_yield(obs, cmd, dt, frame_id), None

        # ---------- 阶段 3.6：脱离 NPC 走廊至无 NPC 安全停靠区后再稳停上报 ----------
        if self.state == "EXIT_TO_SAFE_STOP":
            self._safe_exit_elapsed_s += dt
            cmd, self._safe_exit_hint, rem = self.bridge.track_polyline_cmd(
                obs,
                self._safe_exit_path,
                self._safe_exit_s,
                self._safe_exit_hint,
                target_speed=3.0,
                loop=False,
                stop_at_end=True,
                reason="23_exit_safe_stop",
            )
            if rem <= 1.0 or self._safe_exit_elapsed_s >= 4.5 or self._traffic_risk(obs.ego.x, obs.ego.y) < 0.15:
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
                        reason="23_pre_report_stop",
                    ),
                    None,
                )
            self._final_output = self._finalize_report(metacar_mod, obs.used_time)
            self.state = "HOLD_REPORT"

        # ---------- 阶段 4：D 挡轻刹稳停后持续上报（避免 2.3 末帧 P 挡棘爪机械冲击） ----------
        return (
            PlanCmd(
                mode="HOLD",
                target_speed=0.0,
                gear=1,
                reason=f"23_hold_report(rules={len(self._rules)})",
            ),
            self._final_output,
        )
