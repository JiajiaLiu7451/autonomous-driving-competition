"""后台非阻塞 5Hz JPEG 录像与静态真值数据转储器（Phase 0 离线评测工具链）。

设计目标：
1. 主循环 (`main_loop`) 内只做节流判断 + 非阻塞队列投递 (`put_nowait`)，队列满时自动丢帧计数，
   绝不阻塞仿真控制循环（实测单次调用 < 2ms）。
2. 所有磁盘文件结构与 `tests/replay_captures.py` / `tools/vla_probe.py` 完全兼容：
   - `static_data.json`（含 `python_fields` 与 `wire_aliases`，`Enum` 转标量值）
   - `sensor_meta.json`（首帧写入相机内参/外参）
   - `frames_log.jsonl`（每行含 `frame_id`、`used_time`、`ego_calibrated.yaw_deg` 等）
   - `images/f00001_<cam_id>.jpg`（默认 5Hz JPEG，quality=90）
"""

from __future__ import annotations

import json
import math
import queue
import re
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np


_TASK_GUESS_MAP = {
    "2.1": "2.1_nav_park",
    "2.2": "2.2_illegal_parking",
    "2.3": "2.3_function_zone",
}


def _safe_dump(obj: Any, *, by_alias: bool = False) -> Any:
    """将 Pydantic 模型、Enum、dataclass 或普通 Python 对象安全转为可 JSON 序列化结构。"""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json", by_alias=by_alias)
    if hasattr(obj, "value") and not isinstance(obj, (dict, list, tuple)):
        return obj.value
    if isinstance(obj, dict):
        return {str(k): _safe_dump(v, by_alias=by_alias) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe_dump(v, by_alias=by_alias) for v in obj]
    if hasattr(obj, "__dict__"):
        return {k: _safe_dump(v, by_alias=by_alias) for k, v in obj.__dict__.items() if not k.startswith("_")}
    return str(obj)


def _sanitize_name(text: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff_-]+", "_", (text or "").strip())
    return cleaned.strip("_") or "vla_scene"


@dataclass
class _RecordItem:
    frame_id: int
    used_time: float
    state: str
    reason: str
    scene_name: str
    ego_calibrated: dict[str, float]
    cam_images: list[tuple[str, str, np.ndarray]]
    sensor_payload: dict[str, Any] | None = None


class RunRecorder:
    """5Hz 非阻塞后台守护线程录像器，输出与 replay_captures 完全兼容的录制目录。"""

    def __init__(
        self,
        out_dir: str | Path,
        *,
        period_s: float = 0.2,
        jpeg_quality: int = 90,
        queue_max: int = 8,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.img_dir = self.out_dir / "images"
        self.img_dir.mkdir(parents=True, exist_ok=True)

        self.period_s = max(0.0, float(period_s))
        self.jpeg_quality = int(max(10, min(100, jpeg_quality)))
        self.queue_max = int(max(1, queue_max))

        self._queue: queue.Queue[_RecordItem | None] = queue.Queue(maxsize=self.queue_max)
        self._stop_event = threading.Event()
        self._closed = False
        self._last_record_t: float | None = None
        self._sensor_enqueued = False
        self._sensor_written = False

        self.saved_frames = 0
        self.dropped_frames = 0
        self.errors = 0

        self._thread = threading.Thread(
            target=self._worker_loop,
            name="vla-run-recorder",
            daemon=True,
        )
        self._thread.start()

    def write_static(
        self,
        static_data: Any,
        *,
        task_kind: str = "",
        sub_scene_name: str = "",
    ) -> Path:
        """写入 `static_data.json`（保留 Python 字段名及原始 wire 别名）。"""
        task_guess = _TASK_GUESS_MAP.get(task_kind, task_kind or "vla_unknown")
        payload = {
            "captured_at": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "task_kind": task_kind,
            "task_guess": task_guess,
            "sub_scene_name": sub_scene_name,
            "has_vla_extension": getattr(static_data, "vla_extension", None) is not None,
            "python_fields": _safe_dump(static_data, by_alias=False),
            "wire_aliases": _safe_dump(static_data, by_alias=True),
        }
        out_path = self.out_dir / "static_data.json"
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return out_path

    def maybe_record(
        self,
        *,
        frame_id: int,
        msg: Any,
        obs: Any,
        frames: Sequence[Any],
        state: str = "",
        reason: str = "",
    ) -> bool:
        """按固定周期节流采集并异步投递至后台写盘队列；队列满则直接丢帧不阻塞。"""
        if self._closed:
            return False

        used_time = float(getattr(obs, "used_time", 0.0) or 0.0)
        if self._last_record_t is not None:
            dt_since = used_time - self._last_record_t
            if 0.0 <= dt_since < (self.period_s - 1e-4):
                return False

        if self._queue.full():
            self.dropped_frames += 1
            return False

        ego = getattr(obs, "ego", None)
        ego_calibrated = {
            "x": round(float(getattr(ego, "x", 0.0)), 3),
            "y": round(float(getattr(ego, "y", 0.0)), 3),
            "z": round(float(getattr(ego, "z", 0.0)), 3),
            # obs.ego.yaw 已为校准后弧度，统一以角度写入，对齐 replay_captures.py 读取口径
            "yaw_deg": round(math.degrees(float(getattr(ego, "yaw", 0.0))), 2),
            "speed": round(float(getattr(ego, "speed", 0.0)), 3),
            "accel_lon": round(float(getattr(ego, "accel_lon", 0.0)), 3),
        }

        cam_images: list[tuple[str, str, np.ndarray]] = []
        for idx, cf in enumerate(frames or ()):
            arr = getattr(cf, "frame", None)
            if isinstance(arr, np.ndarray) and arr.size > 0:
                cid_raw = str(getattr(cf, "id", f"cam{idx}"))
                cid_safe = _sanitize_name(cid_raw)
                cam_images.append((cid_raw, cid_safe, np.ascontiguousarray(arr).copy()))

        sensor_payload: dict[str, Any] | None = None
        if not self._sensor_enqueued and msg is not None:
            sensor_obj = getattr(msg, "sensor", None)
            if sensor_obj is not None:
                sensor_payload = {
                    "sensor": _safe_dump(sensor_obj, by_alias=False),
                    "sensor_wire": _safe_dump(sensor_obj, by_alias=True),
                    "sdk_decode_note": "RunRecorder 5Hz JPEG snapshot (BGR uint8)",
                }

        item = _RecordItem(
            frame_id=int(frame_id),
            used_time=round(used_time, 3),
            state=str(state or ""),
            reason=str(reason or ""),
            scene_name=str(getattr(obs, "scene_name", "") or ""),
            ego_calibrated=ego_calibrated,
            cam_images=cam_images,
            sensor_payload=sensor_payload,
        )

        try:
            self._queue.put_nowait(item)
        except queue.Full:
            self.dropped_frames += 1
            return False

        self._last_record_t = used_time
        if sensor_payload is not None:
            self._sensor_enqueued = True
        return True

    def _write_item(self, item: _RecordItem, log_fp: Any) -> None:
        if item.sensor_payload is not None and not self._sensor_written:
            sensor_path = self.out_dir / "sensor_meta.json"
            sensor_path.write_text(
                json.dumps(item.sensor_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            self._sensor_written = True

        saved_images: dict[str, str] = {}
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
        for cid_raw, cid_safe, arr in item.cam_images:
            rel = f"images/f{item.frame_id:05d}_{cid_safe}.jpg"
            out_img = self.out_dir / rel
            ok_enc, enc_buf = cv2.imencode(".jpg", arr, encode_params)
            if ok_enc:
                enc_buf.tofile(str(out_img))
                saved_images[cid_raw] = rel
            else:
                self.errors += 1

        record = {
            "frame_id": item.frame_id,
            "used_time": item.used_time,
            "state": item.state,
            "reason": item.reason,
            "sub_scene_name": item.scene_name,
            "ego_calibrated": item.ego_calibrated,
            "saved_images": saved_images,
        }
        log_fp.write(json.dumps(record, ensure_ascii=False) + "\n")
        log_fp.flush()
        self.saved_frames += 1

    def _worker_loop(self) -> None:
        log_path = self.out_dir / "frames_log.jsonl"
        with log_path.open("a", encoding="utf-8") as log_fp:
            while True:
                if self._stop_event.is_set() and self._queue.empty():
                    break
                try:
                    item = self._queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if item is None:
                    self._queue.task_done()
                    break
                try:
                    self._write_item(item, log_fp)
                except Exception:
                    self.errors += 1
                finally:
                    self._queue.task_done()

    def close(self, timeout_s: float = 3.0) -> None:
        """优雅关闭后台线程并等待已入队帧落盘完成。"""
        if self._closed:
            return
        self._closed = True
        try:
            self._queue.put(None, timeout=max(0.1, min(1.0, timeout_s * 0.5)))
        except queue.Full:
            self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=max(0.2, float(timeout_s)))
