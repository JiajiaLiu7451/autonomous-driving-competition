"""纯 ONNX Runtime 轻量视觉检测模块（零 PyTorch 运行时依赖）+ 障碍物/水马/雪糕筒/车顶黄牌检测。

设计亮点：
1. `YOLOv8ONNXDetector` 直接通过 `onnxruntime` 加载本地 `vla_scenarios/models/det/yolov8n.onnx`，
   支持 RTX GPU (CUDAExecutionProvider) 与纯 CPU 无缝回退；
2. 内建前视相机 `cam=0` 自车引擎盖底部屏蔽（`y >= 422`），杜绝把自家车头当障碍物急刹；
3. 同时检测 COCO 车辆类（car/motorcycle/bus/truck/bicycle）与 MetaCar 场景中非 COCO 静物（红色水马、橙白雪糕筒、车顶黄牌），
   用于 2.2/2.3 的视觉避障与静态/动态目标区分。
"""

from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from ..config import MODELS_DIR
from .ocr_engine import detect_yellow_boards

# COCO 80 类中与道路目标相关的类别映射
COCO_VEHICLE_CLASSES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}
_COCO_VEHICLE_IDS = np.array([0, 1, 2, 3, 5, 7], dtype=np.int32)
_COCO_VEHICLE_COLS = _COCO_VEHICLE_IDS + 4
_COCO_VEHICLE_NAMES = ("person", "bicycle", "car", "motorcycle", "bus", "truck")


@dataclass
class VisualDetection:
    cls_name: str                       # "car" | "motorcycle" | "truck" | "bus" | "bicycle" | "person" | "barrier" | "cone"
    conf: float
    bbox: tuple[int, int, int, int]     # (x1, y1, x2, y2)
    plaque_box: tuple[int, int, int, int] | None = None

    @property
    def width(self) -> int:
        return max(1, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> int:
        return max(1, self.bbox[3] - self.bbox[1])

    @property
    def bottom_center(self) -> tuple[float, float]:
        return (0.5 * (self.bbox[0] + self.bbox[2]), float(self.bbox[3]))

    @property
    def center(self) -> tuple[float, float]:
        return (0.5 * (self.bbox[0] + self.bbox[2]), 0.5 * (self.bbox[1] + self.bbox[3]))


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def _letterbox(img: np.ndarray, new_size: int = 640) -> tuple[np.ndarray, float, int, int]:
    h, w = img.shape[:2]
    scale = min(new_size / float(w), new_size / float(h))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_w = (new_size - nw) // 2
    pad_h = (new_size - nh) // 2
    canvas = np.full((new_size, new_size, 3), 114, dtype=np.uint8)
    canvas[pad_h : pad_h + nh, pad_w : pad_w + nw] = resized
    return canvas, scale, pad_w, pad_h


_ORT_DLLS_PRELOADED = False
_ORT_PRELOAD_LOCK = threading.Lock()
_ORT_DLL_DIR_HANDLES: list[object] = []
CUDA_EP_OPTIONS: dict[str, str] = {
    "arena_extend_strategy": "kSameAsRequested",
    "cudnn_conv_algo_search": "HEURISTIC",
    "use_tf32": "1",
}


def preload_ort_cuda_dlls() -> None:
    """在首次创建 ONNX Runtime GPU 会话前预加载原生 CUDA/cuDNN 运行库（注册 pip nvidia 与系统 CUDA_PATH DLL 目录）。"""
    global _ORT_DLLS_PRELOADED
    if _ORT_DLLS_PRELOADED:
        return
    with _ORT_PRELOAD_LOCK:
        if _ORT_DLLS_PRELOADED:
            return
        try:
            import onnxruntime as ort  # type: ignore

            if hasattr(ort, "set_default_logger_severity"):
                ort.set_default_logger_severity(3)
            # Windows 下显式注册 site-packages/nvidia/**/bin 与 CUDA_PATH/bin，确保任意启动方式均可定位 CUDA/cuDNN DLL
            if hasattr(os, "add_dll_directory"):
                cand_dirs: list[Path] = []
                nv_root = Path(ort.__file__).resolve().parent.parent / "nvidia"
                if nv_root.is_dir():
                    for sub in nv_root.rglob("bin"):
                        if sub.is_dir():
                            cand_dirs.append(sub)
                            x64 = sub / "x86_64"
                            if x64.is_dir():
                                cand_dirs.append(x64)
                cuda_env = os.environ.get("CUDA_PATH", "").strip()
                if cuda_env:
                    c_bin = Path(cuda_env) / "bin"
                    if c_bin.is_dir():
                        cand_dirs.append(c_bin)
                seen_dirs: set[str] = set()
                for d_path in cand_dirs:
                    key = str(d_path).lower()
                    if key in seen_dirs:
                        continue
                    seen_dirs.add(key)
                    try:
                        _ORT_DLL_DIR_HANDLES.append(os.add_dll_directory(str(d_path)))
                    except Exception:
                        pass
            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls()
        except Exception:
            pass
        _ORT_DLLS_PRELOADED = True


def verify_ort_gpu_ready() -> str:
    """强制 GPU 启动自检：确认 ONNX Runtime 已激活原生 CUDA 或 DirectML GPU 执行器，否则立即报错阻止静默退回 CPU。"""
    preload_ort_cuda_dlls()
    import onnxruntime as ort  # type: ignore

    avail = list(ort.get_available_providers())
    if "CUDAExecutionProvider" in avail:
        return "GPU:CUDA"
    if "DmlExecutionProvider" in avail:
        return "GPU:DML"
    raise RuntimeError(
        f"[VLA GPU] 强制 GPU 模式启动失败：当前 onnxruntime 仅检测到 {avail}，未找到 CUDAExecutionProvider / DmlExecutionProvider。"
        "请确认已激活安装 onnxruntime-gpu + CUDA/cuDNN 的环境，或显式传入 --allow-cpu / VLA_REQUIRE_GPU=0 降级。"
    )


class YOLOv8ONNXDetector:
    """纯 ONNX Runtime 推理的 YOLOv8n 车辆检测器（支持 4 路并行无自旋推理、自动匹配车顶黄牌 + 屏蔽前视自车引擎盖）。"""

    def __init__(
        self,
        model_path: Path | None = None,
        *,
        conf_thresh: float = 0.20,
        iou_thresh: float = 0.48,
        imgsz: int = 640,
        intra_threads: int | None = None,
        parallel_workers: int | None = None,
        require_gpu: bool = False,
        cuda_workers: int = 2,
    ) -> None:
        self.model_path = Path(model_path) if model_path else (MODELS_DIR / "det" / "yolov8n.onnx")
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.imgsz = imgsz
        self.require_gpu = bool(require_gpu)
        self._cuda_workers = max(1, min(4, int(cuda_workers)))
        ncpu = os.cpu_count() or 4
        if parallel_workers is not None:
            self._target_workers = max(1, min(4, int(parallel_workers)))
        elif ncpu >= 8:
            self._target_workers = 4
        elif ncpu >= 4:
            self._target_workers = 2
        else:
            self._target_workers = 1
        if intra_threads is not None:
            self.intra_threads = max(1, int(intra_threads))
        elif self._target_workers >= 4:
            # 为仿真器/主循环/异步 OCR 预留余量，18 核 -> 4×4=16 无自旋线程，8 核 -> 4×2=8
            self.intra_threads = min(4, max(2, (ncpu - 2) // self._target_workers))
        else:
            self.intra_threads = min(4, max(2, ncpu // 2))
        self._session = None
        self._input_name = ""
        self._providers: list[str] = ["CPUExecutionProvider"]
        self._is_cpu_ep: bool = True
        self._is_cuda_ep: bool = False
        self._is_dml_ep: bool = False
        self._dml_lock = threading.Lock()
        self._pool_lock = threading.Lock()
        self._worker_sessions: list[object] = []
        self._worker_bufs: list[np.ndarray] = []
        self._pool: ThreadPoolExecutor | None = None
        self._tls = threading.local()
        self._load_session()

    @property
    def available(self) -> bool:
        return self._session is not None

    @property
    def backend_tag(self) -> str:
        if self._session is None:
            return "OFF"
        active = list(self._session.get_providers())
        ep = active[0] if active else "CPUExecutionProvider"
        if ep == "CUDAExecutionProvider":
            return f"GPU:CUDAx{self._target_workers}" if self._target_workers > 1 else "GPU:CUDA"
        if ep == "DmlExecutionProvider":
            return "GPU:DML"
        return f"CPUx{self._target_workers}"

    def _create_ort_session(self, intra_threads: int, providers: list[str] | None = None) -> object:
        import onnxruntime as ort  # type: ignore

        provs = providers or self._providers
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.intra_op_num_threads = max(1, int(intra_threads))
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if "DmlExecutionProvider" in provs:
            # DirectML 官方要求关闭 mem_pattern 防止长时运行显存异常
            opts.enable_mem_pattern = False
        # 关闭 ORT 线程池忙等自旋，彻底根除多路并行 YOLO + 异步 OCR/VLM + 仿真器争核塌方
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
        ep_list: list[object] = [
            ("CUDAExecutionProvider", dict(CUDA_EP_OPTIONS)) if p == "CUDAExecutionProvider" else p
            for p in provs
        ]
        return ort.InferenceSession(str(self.model_path), sess_options=opts, providers=ep_list)

    def _load_session(self) -> None:
        if not self.model_path.is_file():
            return
        preload_ort_cuda_dlls()
        import onnxruntime as ort  # type: ignore

        avail = ort.get_available_providers()
        preferred = ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider")
        self._providers = [p for p in preferred if p in avail] or ["CPUExecutionProvider"]
        try:
            self._session = self._create_ort_session(self.intra_threads, self._providers)
        except Exception:
            self._providers = ["CPUExecutionProvider"]
            self._session = self._create_ort_session(self.intra_threads, self._providers)
        self._input_name = self._session.get_inputs()[0].name
        active_eps = list(self._session.get_providers())
        self._is_cpu_ep = (not active_eps) or (active_eps[0] == "CPUExecutionProvider")
        self._is_cuda_ep = bool(active_eps) and (active_eps[0] == "CUDAExecutionProvider")
        self._is_dml_ep = bool(active_eps) and (active_eps[0] == "DmlExecutionProvider")
        if self._is_cpu_ep:
            if self.require_gpu:
                raise RuntimeError(
                    f"[VLA GPU] YOLOv8n 未能启用 GPU（active_providers={active_eps}，available={avail}）。"
                    "当前已强制要求 GPU 运行，请检查 CUDA/cuDNN 环境或显式传入 --allow-cpu / VLA_REQUIRE_GPU=0。"
                )
            # GPU EP 初始化静默回退到 CPU 时锁定 CPUExecutionProvider，防止并行池重复触发 CUDA DLL 报错
            self._providers = ["CPUExecutionProvider"]
        elif self._is_cuda_ep:
            self._providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            self._target_workers = self._cuda_workers
        else:
            # DirectML 保持单会话加锁，避免 D3D12 跨线程冲突
            self._target_workers = 1

    def _ensure_parallel_pool(self, n_items: int) -> tuple[ThreadPoolExecutor | None, list[object], list[np.ndarray]]:
        """按需懒初始化多路并行 ORT 会话池（复用主会话作为 worker #0；原生 CUDA 与 CPU 均支持多流并发，DirectML 保持单流）。"""
        want = min(self._target_workers, max(1, int(n_items)))
        if want <= 1 or self._session is None or self._is_dml_ep:
            return None, [], []
        if self._pool is not None and len(self._worker_sessions) >= want:
            return self._pool, self._worker_sessions, self._worker_bufs
        with self._pool_lock:
            if self._pool is None:
                self._worker_sessions = [self._session]
                self._worker_bufs = [np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)]
                while len(self._worker_sessions) < self._target_workers:
                    self._worker_sessions.append(self._create_ort_session(self.intra_threads))
                    self._worker_bufs.append(np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8))
                self._pool = ThreadPoolExecutor(
                    max_workers=self._target_workers,
                    thread_name_prefix="vla_yolo",
                )
        return self._pool, self._worker_sessions, self._worker_bufs

    def close(self) -> None:
        with self._pool_lock:
            if self._pool is not None:
                self._pool.shutdown(wait=False)
                self._pool = None
            self._worker_sessions.clear()
            self._worker_bufs.clear()

    def _get_tls_canvas(self) -> np.ndarray:
        buf = getattr(self._tls, "canvas", None)
        if buf is None or buf.shape[0] != self.imgsz or buf.shape[1] != self.imgsz:
            buf = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
            self._tls.canvas = buf
        return buf

    def _detect_with_session(
        self,
        sess: object,
        canvas: np.ndarray,
        bgr: np.ndarray,
        *,
        cam_role: str = "front",
        attach_plaques: bool = True,
    ) -> list[VisualDetection]:
        if sess is None or bgr is None or bgr.size == 0:
            return []
        h, w = bgr.shape[:2]
        sz = self.imgsz
        is_front = cam_role == "front"

        # 640×480 原生零缩放零拷快路径：直接写入复用 letterbox 画布并顺手遮蔽前视自车引擎盖
        if w == sz and h <= sz:
            scale = 1.0
            pad_w = 0
            pad_h = (sz - h) // 2
            if pad_h > 0:
                canvas[:pad_h, :] = 114
                canvas[pad_h + h :, :] = 114
            if is_front:
                hood_y = int(h * 0.875)
                canvas[pad_h : pad_h + hood_y, :] = bgr[:hood_y]
                canvas[pad_h + hood_y : pad_h + h, :] = 114
            else:
                canvas[pad_h : pad_h + h, :] = bgr
        else:
            scale = min(sz / float(w), sz / float(h))
            nw, nh = int(round(w * scale)), int(round(h * scale))
            resized = bgr if (nw == w and nh == h) else cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
            pad_w = (sz - nw) // 2
            pad_h = (sz - nh) // 2
            canvas.fill(114)
            canvas[pad_h : pad_h + nh, pad_w : pad_w + nw] = resized
            if is_front:
                hood_y = pad_h + int(nh * 0.875)
                canvas[hood_y : pad_h + nh, pad_w : pad_w + nw] = 114

        blob = cv2.dnn.blobFromImage(canvas, scalefactor=1.0 / 255.0, swapRB=True, crop=False)
        if self._is_dml_ep:
            with self._dml_lock:
                raw = sess.run(None, {self._input_name: blob})[0]
        else:
            raw = sess.run(None, {self._input_name: blob})[0]
        # YOLOv8 输出形状通常为 (1, 84, 8400)：先仅切片 6 个车辆/行人类列，避免扫描全部 80 类×8400 锚框
        pred = raw[0]
        if pred.shape[0] < pred.shape[1]:
            cls_scores = pred[_COCO_VEHICLE_COLS, :]
            best_local = np.argmax(cls_scores, axis=0)
            confs = cls_scores[best_local, np.arange(cls_scores.shape[1])]
            valid_mask = confs >= self.conf_thresh
            if not np.any(valid_mask):
                return []
            boxes_c = pred[:4, valid_mask]
            cx = (boxes_c[0] - pad_w) / scale
            cy = (boxes_c[1] - pad_h) / scale
            bw = boxes_c[2] / scale
            bh = boxes_c[3] / scale
            local_ids = best_local[valid_mask]
            confs = confs[valid_mask]
        else:
            cls_scores = pred[:, _COCO_VEHICLE_COLS]
            best_local = np.argmax(cls_scores, axis=1)
            confs = cls_scores[np.arange(pred.shape[0]), best_local]
            valid_mask = confs >= self.conf_thresh
            if not np.any(valid_mask):
                return []
            boxes_xywh = pred[valid_mask, :4]
            cx = (boxes_xywh[:, 0] - pad_w) / scale
            cy = (boxes_xywh[:, 1] - pad_h) / scale
            bw = boxes_xywh[:, 2] / scale
            bh = boxes_xywh[:, 3] / scale
            local_ids = best_local[valid_mask]
            confs = confs[valid_mask]

        x1 = np.clip(cx - 0.5 * bw, 0, w - 1)
        y1 = np.clip(cy - 0.5 * bh, 0, h - 1)
        x2 = np.clip(cx + 0.5 * bw, 1, w)
        y2 = np.clip(cy + 0.5 * bh, 1, h)

        # OpenCV class-agnostic NMS（防同一辆三轮车同时报 car 和 motorcycle）
        xywh_cv = [[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in zip(x1, y1, x2, y2)]
        keep = cv2.dnn.NMSBoxes(xywh_cv, confs.tolist(), self.conf_thresh, self.iou_thresh)
        if len(keep) == 0:
            return []

        min_y2 = int(h * 0.48)
        max_front_y1 = int(h * 0.84)
        dets: list[VisualDetection] = []
        for idx in np.array(keep).reshape(-1):
            bx1, by1, bx2, by2 = int(round(x1[idx])), int(round(y1[idx])), int(round(x2[idx])), int(round(y2[idx]))
            # 过滤极小远景噪点与完全在地平线以上的天空误检（允许 11~12m 处 12px 车体用于安全内环侦察）
            if (bx2 - bx1) < 15 or (by2 - by1) < 12 or by2 < min_y2:
                continue
            if is_front and by1 > max_front_y1:
                continue
            dets.append(
                VisualDetection(
                    cls_name=_COCO_VEHICLE_NAMES[int(local_ids[idx])],
                    conf=float(confs[idx]),
                    bbox=(bx1, by1, bx2, by2),
                )
            )

        if attach_plaques and dets:
            self._attach_roof_plaques(bgr, dets)
        return dets

    def detect_vehicles(
        self,
        bgr: np.ndarray,
        *,
        cam_role: str = "front",
        attach_plaques: bool = True,
    ) -> list[VisualDetection]:
        """检测单路画面中所有车辆/行人，并可选自动关联每辆车的车顶黄牌框。"""
        if self._session is None or bgr is None or bgr.size == 0:
            return []
        return self._detect_with_session(
            self._session,
            self._get_tls_canvas(),
            bgr,
            cam_role=cam_role,
            attach_plaques=attach_plaques,
        )

    def detect_vehicles_batch(
        self,
        items: Sequence[tuple[np.ndarray, str]],
        *,
        attach_plaques: bool = True,
        include_hazards: bool = False,
    ) -> list[tuple[list[VisualDetection], list[VisualDetection]]]:
        """多路相机并行批量检测：在多核 CPU 上 4 路并发跑无自旋 ORT 会话（4 路总耗时由 135ms 降至 ~60ms，画质零损失）。"""
        n = len(items)
        if n == 0 or self._session is None:
            return [([], []) for _ in range(n)]
        pool, sessions, bufs = self._ensure_parallel_pool(n)
        if pool is None or n == 1:
            out: list[tuple[list[VisualDetection], list[VisualDetection]]] = []
            for bgr, role in items:
                dets = self.detect_vehicles(bgr, cam_role=role, attach_plaques=attach_plaques)
                hz = detect_ground_hazards(bgr, [d.bbox for d in dets], cam_role=role) if include_hazards else []
                out.append((dets, hz))
            return out

        n_w = len(sessions)
        if n <= n_w:
            def _run_one(i: int) -> tuple[list[VisualDetection], list[VisualDetection]]:
                bgr, role = items[i]
                dets = self._detect_with_session(sessions[i], bufs[i], bgr, cam_role=role, attach_plaques=attach_plaques)
                hz = detect_ground_hazards(bgr, [d.bbox for d in dets], cam_role=role) if include_hazards else []
                return dets, hz

            return list(pool.map(_run_one, range(n)))

        # 若相机数 > worker 数，按 worker 均分切片并发执行，保证每条 session 独占不争锁
        buckets: list[list[int]] = [[] for _ in range(n_w)]
        for i in range(n):
            buckets[i % n_w].append(i)
        results: list[tuple[list[VisualDetection], list[VisualDetection]]] = [([], []) for _ in range(n)]

        def _run_bucket(wi: int) -> None:
            sess_w = sessions[wi]
            buf_w = bufs[wi]
            for idx in buckets[wi]:
                bgr, role = items[idx]
                dets = self._detect_with_session(sess_w, buf_w, bgr, cam_role=role, attach_plaques=attach_plaques)
                hz = detect_ground_hazards(bgr, [d.bbox for d in dets], cam_role=role) if include_hazards else []
                results[idx] = (dets, hz)

        list(pool.map(_run_bucket, range(n_w)))
        return results

    @staticmethod
    def _attach_roof_plaques(bgr: np.ndarray, dets: list[VisualDetection]) -> None:
        """把检测到的车顶明黄编号牌按车顶几何中心最优匹配绑定到对应车辆框，根除 2.2 地面黄色网格线面积更大反抢 plaque_box！"""
        h, w = bgr.shape[:2]
        plaques = detect_yellow_boards(bgr, min_area=75, max_y_ratio=0.80, min_aspect=0.65, max_aspect=4.8)
        valid_plaques: list[tuple[int, int, int, int]] = []
        for pb in plaques:
            px1, py1, px2, py2 = pb
            pw, ph = px2 - px1, py2 - py1
            # 排除顶部的巨型龙门任务牌/规则牌以及贴顶外侵横条
            if pw * ph > 12000 or py2 < int(h * 0.34):
                continue
            if py1 <= 2 and (pw > 0.55 * w or (pw / max(1.0, float(ph))) > 3.8):
                continue
            valid_plaques.append(pb)
        if not valid_plaques:
            return
        used_idx: set[int] = set()
        for d in dets:
            dx1, dy1, dx2, dy2 = d.bbox
            dw, dh = max(1, d.width), max(1, d.height)
            best_i = -1
            best_cost = float("inf")
            for idx, pb in enumerate(valid_plaques):
                if idx in used_idx:
                    continue
                px1, py1, px2, py2 = pb
                pw, ph = px2 - px1, py2 - py1
                if pw > 0.78 * dw or ph > 0.48 * dh:
                    continue
                pcx = 0.5 * (px1 + px2)
                pcy = 0.5 * (py1 + py2)
                # 车顶立牌严格位于车顶线上方/紧贴车顶 (pcy <= dy1 + 0.24*dh) 且落在车宽内，彻底滤除车侧地面黄色禁停斜纹！
                if not ((dy1 - 0.48 * dh) <= pcy <= (dy1 + 0.24 * dh)):
                    continue
                x_pad = 0.06 * dw if pcy <= dy1 + 0.06 * dh else -0.04 * dw
                if not ((dx1 - x_pad) <= pcx <= (dx2 + x_pad)):
                    continue
                # 代价：优先贴近车顶正中 (d.center[0], dy1 - 0.04*dh)，惩罚落入车身下方的地面黄条
                below_pen = max(0.0, pcy - dy1) * 1.8
                cost = abs(pcx - d.center[0]) + abs(pcy - (dy1 - 0.04 * dh)) + below_pen
                if cost < best_cost:
                    best_cost = cost
                    best_i = idx
            if best_i >= 0:
                d.plaque_box = valid_plaques[best_i]
                used_idx.add(best_i)


def detect_ground_hazards(
    bgr: np.ndarray,
    vehicle_boxes: Sequence[tuple[int, int, int, int]] = (),
    *,
    cam_role: str = "front",
) -> list[VisualDetection]:
    """检测场景中非车辆静物障碍（红色塑料水马、橙白交通锥），防视觉巡检刮蹭 (-100)。"""
    h, w = bgr.shape[:2]
    y_top = int(h * 0.49)
    y_bot = int(h * 0.87) if cam_role == "front" else int(h * 0.96)
    roi = bgr[y_top:y_bot, :]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # 橙/红高饱和水马与交通锥
    m1 = cv2.inRange(hsv, np.array([0, 135, 105], dtype=np.uint8), np.array([15, 255, 255], dtype=np.uint8))
    m2 = cv2.inRange(hsv, np.array([168, 135, 105], dtype=np.uint8), np.array([180, 255, 255], dtype=np.uint8))
    mask = cv2.bitwise_or(m1, m2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 把已知车辆框外扩 18% 后排除，避免把红色轿车局部边缘误判成红色水马
    expanded_vehs = [
        (
            vb[0] - int(0.18 * (vb[2] - vb[0])),
            vb[1] - int(0.15 * (vb[3] - vb[1])),
            vb[2] + int(0.18 * (vb[2] - vb[0])),
            vb[3] + int(0.12 * (vb[3] - vb[1])),
        )
        for vb in vehicle_boxes
    ]
    hazards: list[VisualDetection] = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw * bh < 220 or bh < 16 or bw < 12:
            continue
        box = (x, y + y_top, x + bw, y + y_top + bh)
        if any(_bbox_iou(box, vb) > 0.08 or (vb[0] <= box[0] and box[2] <= vb[2] and vb[1] <= box[1] and box[3] <= vb[3]) for vb in expanded_vehs):
            continue
        kind = "cone" if bh >= bw * 1.15 else "barrier"
        hazards.append(VisualDetection(cls_name=kind, conf=0.75, bbox=box))
    return hazards
