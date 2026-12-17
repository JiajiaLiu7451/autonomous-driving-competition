"""VLA 自动任务分流器：根据 `vla_extension` 与子场景名无缝路由 2.1 / 2.2 / 2.3（兼容单题与连续 VLA 切关）。"""

from __future__ import annotations

from typing import Any, Sequence

from ..config import VLAConfig
from ..tasks.base_vla_task import BaseVLATask
from ..tasks.task_function_zone import TaskFunctionZone
from ..tasks.task_illegal_parking import TaskIllegalParking
from ..tasks.task_nav_park import TaskNavPark
from .camera_proj import CameraCalibration, parse_camera_calibrations
from .control_bridge import FrameObservation, PlanCmd, VLAControlBridge
from .ocr_engine import OfflineOCREngine
from .vision_det import YOLOv8ONNXDetector


def resolve_vla_task_kind(static_data: Any, sub_scene_name: str = "") -> str:
    """结合 `vla_extension` 区域类型与子场景名自动判别 2.1 / 2.2 / 2.3。"""
    ext = getattr(static_data, "vla_extension", None)
    name = (sub_scene_name or "").lower()
    if ext is not None:
        regions = getattr(ext, "regions", None) or []
        rtypes = {getattr(getattr(r, "type", None), "name", str(getattr(r, "type", ""))) for r in regions}
        if "FUNCTION_ZONE" in rtypes or "2" in rtypes:
            return "2.3"
        if "RESTRICTED_PARKING" in rtypes or "1" in rtypes:
            return "2.2"
        if getattr(ext, "buildings", None):
            return "2.1"

    if any(k in name for k in ("compliance", "zonecompliance", "功能区", "合规")):
        return "2.3"
    if any(k in name for k in ("illegalparking", "违规", "违停")):
        return "2.2"
    return "2.1"


class VLADispatcher:
    """管理 VLA 感知引擎复用、任务实例路由、子场景切换重置与底盘红线控制。"""

    def __init__(
        self,
        static_data: Any,
        cfg: VLAConfig | None = None,
        *,
        forced_task: str | None = None,
    ) -> None:
        self.cfg = cfg or VLAConfig.from_env()
        self.static_data = static_data
        self.forced_task = forced_task
        self.bridge = VLAControlBridge(static_data, vla_cfg=self.cfg)
        self.ocr = OfflineOCREngine(self.cfg.ocr_models_dir, require_gpu=self.cfg.require_gpu)
        self.detector = YOLOv8ONNXDetector(
            self.cfg.det_model_path,
            require_gpu=self.cfg.require_gpu,
            cuda_workers=self.cfg.yolo_cuda_workers,
        )

        sub_names = [str(getattr(s, "name", "") or "") for s in (getattr(static_data, "sub_scenes", None) or [])]
        init_name = sub_names[0] if sub_names else ""
        self.task_kind = forced_task or resolve_vla_task_kind(static_data, init_name)
        self.active_task: BaseVLATask = self._create_task(self.task_kind)
        self._cams: dict[str, CameraCalibration] = {}
        self._prev_scene_name = ""
        self._prev_used_time = -1.0

    def _create_task(self, kind: str) -> BaseVLATask:
        if kind == "2.3":
            return TaskFunctionZone(self.bridge, self.ocr, self.detector, self.cfg)
        if kind == "2.2":
            return TaskIllegalParking(self.bridge, self.ocr, self.detector, self.cfg)
        return TaskNavPark(self.bridge, self.ocr, self.detector, self.cfg)

    def close(self) -> None:
        """优雅关闭当前活动任务的后台异步推理线程与并行检测池。"""
        try:
            self.active_task.close()
        except Exception:
            pass
        try:
            self.detector.close()
        except Exception:
            pass

    def step_frame(
        self,
        msg: Any,
        frames: Sequence[Any],
        dt: float,
        frame_id: int,
        metacar_mod: Any,
    ) -> tuple[FrameObservation, PlanCmd, Any, Any | None]:
        cur_name = str(getattr(msg.scene_status, "sub_scene_name", "") or "")
        cur_used = float(getattr(msg.scene_status, "used_time", 0.0))

        # 兼容连续 VLA 切关或单题重开：保留实车高增益底盘标定，防止重开带速漂移误锁 normal_chassis 或急刹 -15 m/s²
        restarted = (self._prev_used_time >= 0.0) and (cur_used + 0.5 < self._prev_used_time)
        switched = (self._prev_scene_name != "" and cur_name != self._prev_scene_name)
        if restarted or switched:
            self.active_task.close()
            self.bridge.soft_reset_for_restart()
            self.task_kind = self.forced_task or resolve_vla_task_kind(self.static_data, cur_name)
            self.active_task = self._create_task(self.task_kind)
            self._cams.clear()
            print(f"[VLA DISPATCH] 重置/切关 -> task={self.task_kind} ({self.active_task.TASK_NAME}) sub='{cur_name}'", flush=True)

        self._prev_scene_name = cur_name
        self._prev_used_time = cur_used

        if not self._cams:
            self._cams = parse_camera_calibrations(getattr(msg, "sensor", None))

        obs = self.bridge.update_state(msg, dt)
        cmd, vla_ext_out = self.active_task.step(obs, msg, frames, self._cams, dt, frame_id, metacar_mod)

        # 仅在 2.1 车位末段泊入时放宽建筑前向碰撞盾；楼门口任务全阶段（含 FINAL_APPROACH）强制开启防撞盾！
        is_slot_final = (
            self.task_kind == "2.1"
            and self.active_task.state == "FINAL_APPROACH"
            and bool(getattr(self.active_task, "_is_slot_mode", False))
        )
        vc = self.bridge.compute_control(
            obs,
            cmd,
            dt,
            metacar_mod=metacar_mod,
            enable_collision_shield=(self.task_kind == "2.1" and not is_slot_final),
        )
        return obs, cmd, vc, vla_ext_out
