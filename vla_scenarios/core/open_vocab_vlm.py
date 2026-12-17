"""离线开放词汇视觉-语言分类器（Apple MobileCLIP2-S0 ONNX + CPU 推理 ~15ms）。

解决正式比赛 2.3 功能区合规检测的终极泛化痛点：
- COCO YOLOv8n 仅含 80 类（无三轮车、叉车、洒水车、救护车、房车等），手工 HSV 易受亮蓝地板色偏影响；
- 本模块离线加载 `vla_scenarios/models/clip/` 下的 `vision_model.onnx` + `text_model_quantized.onnx` + `tokenizer.json`；
- 支持对任意车辆裁切执行零样本车型分类、车身颜色分类，以及针对 `Qwen2.5-0.5B` 动态翻译的任意英文视觉提示做开放词汇打分；
- 若权重文件缺失则自动静默退回传统视觉特征，零崩溃。
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from ..config import MODELS_DIR

# 标准车型开放词汇提示词表（对应 text_parser.py 全部标准车型）
VEHICLE_TYPE_PROMPTS: dict[str, tuple[str, ...]] = {
    "car": (
        "a photo of a sedan car",
        "a photo of a passenger SUV car",
    ),
    "tricycle": (
        "a photo of a three-wheeled cargo tricycle",
        "a photo of a covered three-wheeled electric tuk-tuk tricycle cart with a canopy",
    ),
    "truck": (
        "a photo of a commercial box truck",
        "a photo of a pickup truck or cargo lorry",
    ),
    "bus": (
        "a photo of a passenger bus or coach",
        "a photo of a minibus shuttle van",
    ),
    "motorcycle": (
        "a photo of a motorcycle or scooter",
    ),
    "bicycle": (
        "a photo of a bicycle",
    ),
    "special": (
        "a photo of an ambulance, fire truck, police car, or construction vehicle",
        "a photo of a forklift or utility service vehicle",
    ),
}

# 标准车身颜色开放词汇提示词表（抗蓝紫地板反光干扰）
BODY_COLOR_PROMPTS: dict[str, str] = {
    "blue": "a blue colored vehicle",
    "red": "a red colored vehicle",
    "yellow": "a yellow colored vehicle",
    "green": "a green colored vehicle",
    "white": "a white colored vehicle",
    "black": "a black colored vehicle",
    "gray": "a gray or silver colored vehicle",
    "orange": "an orange colored vehicle",
    "brown": "a brown or gold colored vehicle",
    "purple": "a purple colored vehicle",
    "pink": "a pink colored vehicle",
}


class OfflineOpenVocabVLM:
    """MobileCLIP2-S0 ONNX 本地开放词汇零样本分类器（线程安全、文本嵌入永久缓存）。"""

    def __init__(self, clip_dir: Path | None = None, *, require_gpu: bool = False) -> None:
        self.clip_dir = Path(clip_dir) if clip_dir is not None else (MODELS_DIR / "clip")
        self.require_gpu = bool(require_gpu)
        self._vision_sess = None
        self._text_sess = None
        self._tokenizer = None
        self._vision_input_name: str = ""
        self._vision_size: int = 256
        self._text_input_name: str = ""
        self._text_ctx_len: int = 77
        self._text_cache: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()
        self.available: bool = False
        self._try_load()

    @property
    def backend_tag(self) -> str:
        if not self.available or self._vision_sess is None:
            return "OFF"
        active = list(self._vision_sess.get_providers())
        ep = active[0] if active else "CPUExecutionProvider"
        if ep == "CUDAExecutionProvider":
            return "GPU:CUDA"
        if ep == "DmlExecutionProvider":
            return "GPU:DML"
        return "CPU"

    def _try_load(self) -> None:
        v_path = self.clip_dir / "vision_model.onnx"
        t_path = self.clip_dir / "text_model_quantized.onnx"
        if not t_path.is_file():
            t_path = self.clip_dir / "text_model.onnx"
        tok_path = self.clip_dir / "tokenizer.json"
        if not (v_path.is_file() and t_path.is_file() and tok_path.is_file()):
            return
        try:
            from .vision_det import CUDA_EP_OPTIONS, preload_ort_cuda_dlls

            preload_ort_cuda_dlls()
            import onnxruntime as ort
            from tokenizers import Tokenizer

            # 注意：Windows DirectML 多会话跨线程并发易触发 D3D12 access violation；
            # 因此仅在 CUDA 可用时把 MobileCLIP2 放 GPU，DirectML 环境由高频 YOLOv8n 独占 GPU，
            # 低频 MobileCLIP2（每车整局仅算 2 次）放空闲 CPU 核（零争核、零闪退）！
            avail = ort.get_available_providers()
            if "CUDAExecutionProvider" in avail:
                v_provs: list[object] = [("CUDAExecutionProvider", dict(CUDA_EP_OPTIONS)), "CPUExecutionProvider"]
            else:
                v_provs = ["CPUExecutionProvider"]

            v_opts = ort.SessionOptions()
            v_opts.log_severity_level = 3
            v_opts.intra_op_num_threads = 2
            v_opts.inter_op_num_threads = 1
            v_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            v_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            v_opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            v_opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
            try:
                self._vision_sess = ort.InferenceSession(str(v_path), sess_options=v_opts, providers=v_provs)
            except Exception as exc:
                if self.require_gpu:
                    raise RuntimeError(f"[VLA GPU] MobileCLIP2-S0 视觉编码器 CUDA 初始化失败：{exc}") from exc
                self._vision_sess = ort.InferenceSession(str(v_path), sess_options=v_opts, providers=["CPUExecutionProvider"])

            active_v = list(self._vision_sess.get_providers())
            if self.require_gpu and ((not active_v) or active_v[0] == "CPUExecutionProvider"):
                raise RuntimeError(
                    f"[VLA GPU] MobileCLIP2-S0 未能启用 GPU（active_providers={active_v}，available={avail}）。"
                    "请检查 CUDA/cuDNN 环境或显式传入 --allow-cpu / VLA_REQUIRE_GPU=0。"
                )

            # 文本编码器为 INT8 量化且永久内存缓存，固定放 CPU 省显存且零首次编译开销
            t_opts = ort.SessionOptions()
            t_opts.log_severity_level = 3
            t_opts.intra_op_num_threads = 2
            t_opts.inter_op_num_threads = 1
            t_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            t_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            t_opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            t_opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
            self._text_sess = ort.InferenceSession(str(t_path), sess_options=t_opts, providers=["CPUExecutionProvider"])
            self._tokenizer = Tokenizer.from_file(str(tok_path))

            v_in = self._vision_sess.get_inputs()[0]
            self._vision_input_name = v_in.name
            if len(v_in.shape) >= 4 and isinstance(v_in.shape[-1], int) and v_in.shape[-1] > 0:
                self._vision_size = int(v_in.shape[-1])
            t_in = self._text_sess.get_inputs()[0]
            self._text_input_name = t_in.name
            if len(t_in.shape) >= 2 and isinstance(t_in.shape[-1], int) and t_in.shape[-1] > 0:
                self._text_ctx_len = int(t_in.shape[-1])
            self.available = True
        except RuntimeError:
            self._vision_sess = None
            self._text_sess = None
            self._tokenizer = None
            self.available = False
            if self.require_gpu:
                raise
        except Exception:
            self._vision_sess = None
            self._text_sess = None
            self._tokenizer = None
            self.available = False

    def encode_texts(self, prompts: Sequence[str]) -> np.ndarray | None:
        """编码并 L2 归一化一组文本提示（已编码提示直接命中内存缓存）。"""
        if not self.available or not prompts:
            return None
        missing = [p for p in prompts if p not in self._text_cache]
        if missing:
            with self._lock:
                still_missing = [p for p in missing if p not in self._text_cache]
                if still_missing:
                    pad_id = 0
                    ids_batch: list[list[int]] = []
                    for text in still_missing:
                        enc = self._tokenizer.encode(text)
                        ids = list(enc.ids)[: self._text_ctx_len]
                        if len(ids) < self._text_ctx_len:
                            ids.extend([pad_id] * (self._text_ctx_len - len(ids)))
                        ids_batch.append(ids)
                    inp = np.asarray(ids_batch, dtype=np.int64)
                    t_inputs = {self._text_input_name: inp}
                    # 某些导出版本同时接受 attention_mask
                    for extra in self._text_sess.get_inputs()[1:]:
                        if "mask" in extra.name.lower():
                            mask = (inp != pad_id).astype(np.int64)
                            mask[:, 0] = 1
                            t_inputs[extra.name] = mask
                    out = self._text_sess.run(None, t_inputs)[0]
                    out = np.asarray(out, dtype=np.float32)
                    if out.ndim == 3:
                        out = out[:, 0, :]
                    norms = np.linalg.norm(out, axis=-1, keepdims=True)
                    out = out / np.maximum(norms, 1e-6)
                    for text, emb in zip(still_missing, out):
                        self._text_cache[text] = emb
        return np.stack([self._text_cache[p] for p in prompts], axis=0)

    def encode_image_bgr(self, bgr_crop: np.ndarray) -> np.ndarray | None:
        """将车辆 BGR 裁切预处理为 MobileCLIP2 输入并输出 L2 归一化图像嵌入。"""
        if not self.available or bgr_crop is None or bgr_crop.size == 0:
            return None
        sz = self._vision_size
        rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
        # 居中方形填充保持车辆真实纵横比（防止压扁三轮车/货车误判为轿车）
        h, w = rgb.shape[:2]
        side = max(h, w)
        canvas = np.full((side, side, 3), 114, dtype=np.uint8)
        y0 = (side - h) // 2
        x0 = (side - w) // 2
        canvas[y0 : y0 + h, x0 : x0 + w] = rgb
        resized = cv2.resize(canvas, (sz, sz), interpolation=cv2.INTER_LINEAR)
        # MobileCLIP / MobileCLIP2 统一采用 [0, 1] 归一化（mean=0, std=1）
        arr = resized.astype(np.float32) / 255.0
        blob = np.transpose(arr, (2, 0, 1))[None, :, :, :]
        with self._lock:
            out = self._vision_sess.run(None, {self._vision_input_name: blob})[0]
        emb = np.asarray(out, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(emb))
        return emb / max(norm, 1e-6)

    def classify_vehicle_type(self, bgr_crop: np.ndarray, *, img_emb: np.ndarray | None = None) -> tuple[str, float]:
        """零样本识别车辆类型（准确区分 car / tricycle / truck / bus / motorcycle / bicycle / special）。"""
        if img_emb is None:
            img_emb = self.encode_image_bgr(bgr_crop)
        if img_emb is None:
            return "unknown", 0.0
        labels: list[str] = []
        prompts: list[str] = []
        for lbl, plist in VEHICLE_TYPE_PROMPTS.items():
            for p in plist:
                labels.append(lbl)
                prompts.append(p)
        t_embs = self.encode_texts(prompts)
        if t_embs is None:
            return "unknown", 0.0
        sims = t_embs @ img_emb
        # 每类取多模板最高相似度后做温度缩放 softmax
        by_lbl: dict[str, float] = {}
        for lbl, sc in zip(labels, sims.tolist()):
            if lbl not in by_lbl or sc > by_lbl[lbl]:
                by_lbl[lbl] = float(sc)
        keys = list(by_lbl.keys())
        logits = np.asarray([by_lbl[k] * 22.0 for k in keys], dtype=np.float32)
        logits -= float(np.max(logits))
        probs = np.exp(logits)
        probs /= float(np.sum(probs))
        best_i = int(np.argmax(probs))
        return keys[best_i], float(probs[best_i])

    def classify_body_color(self, bgr_crop: np.ndarray, *, img_emb: np.ndarray | None = None) -> tuple[str, float]:
        """零样本识别车身主色（天然忽略地面反光与车顶黄牌）。"""
        if img_emb is None:
            img_emb = self.encode_image_bgr(bgr_crop)
        if img_emb is None:
            return "unknown", 0.0
        keys = list(BODY_COLOR_PROMPTS.keys())
        prompts = [BODY_COLOR_PROMPTS[k] for k in keys]
        t_embs = self.encode_texts(prompts)
        if t_embs is None:
            return "unknown", 0.0
        sims = t_embs @ img_emb
        logits = sims * 22.0
        logits -= float(np.max(logits))
        probs = np.exp(logits)
        probs /= float(np.sum(probs))
        best_i = int(np.argmax(probs))
        return keys[best_i], float(probs[best_i])

    def match_open_prompts(
        self,
        bgr_crop: np.ndarray,
        positive_prompts: Sequence[str],
        negative_prompts: Sequence[str] = (
            "a standard passenger sedan car",
            "a regular SUV car",
            "an empty road",
        ),
        *,
        img_emb: np.ndarray | None = None,
    ) -> float:
        """针对正式赛陌生目标（如 `forklift` / `water sprinkler truck`）计算开放词汇零样本匹配置信度 [0, 1]。"""
        if not positive_prompts:
            return 0.0
        if img_emb is None:
            img_emb = self.encode_image_bgr(bgr_crop)
        if img_emb is None:
            return 0.0
        all_p = list(positive_prompts) + list(negative_prompts)
        t_embs = self.encode_texts(all_p)
        if t_embs is None:
            return 0.0
        sims = t_embs @ img_emb
        n_pos = len(positive_prompts)
        pos_max = float(np.max(sims[:n_pos]))
        neg_max = float(np.max(sims[n_pos:])) if len(sims) > n_pos else 0.0
        # Logistic 边际打分：pos_max 显著高于 neg_max 时输出 >0.65
        margin = (pos_max - neg_max) * 18.0
        return float(1.0 / (1.0 + np.exp(-np.clip(margin, -12.0, 12.0))))
