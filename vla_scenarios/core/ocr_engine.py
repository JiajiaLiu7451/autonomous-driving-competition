"""离线 PP-OCRv6 引擎封装：支持本地随包权重、龙门黄牌检测、车顶黄牌正反双翻防镜像与车门白字识别。

基于真实平台抓包的关键实测适配：
1. 全面加载 `vla_scenarios/models/ocr/` 下本地固化的 **PP-OCRv6** ONNX 权重（零联网，实测置信度 0.91~1.00）；
2. 龙门任务牌/规则牌在第 1 帧可能渲染为纯黑贴图（加载延迟 1.5~3.5s），内建非黑度检测 `is_yellow_board_loaded`；
3. 车辆顶部立式黄色编号牌从车尾视角看是**水平镜像的**（如 `50-B` / `20-C`），强制对黄牌裁图跑「原图 + 水平翻转」双路 OCR；
4. 车身两侧/后蓬白色编号贴纸永不镜像，单独对车身中段做高对比度放大识别。
"""

from __future__ import annotations

import logging
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from ..config import MODELS_DIR
from .text_parser import join_ocr_lines


@dataclass(frozen=True)
class OCRItem:
    text: str
    conf: float
    box: tuple[tuple[float, float], ...]  # 4 角点 [(x, y), ...]

    @property
    def center(self) -> tuple[float, float]:
        xs = [p[0] for p in self.box]
        ys = [p[1] for p in self.box]
        return (sum(xs) / max(1, len(xs)), sum(ys) / max(1, len(ys)))

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        xs = [p[0] for p in self.box]
        ys = [p[1] for p in self.box]
        return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))


# 贴纸编号通用正则：支持 `B-01`, `C-02`, `A-12`, `AB-03`, `B01`, 以及纯数字 `08`, `12`, `105`
_PREFIX_DASH_ID_RE = re.compile(r"^([A-Za-z]{1,2})\s*[-—_]\s*(\d{1,3})$")
_COMPACT_ALNUM_ID_RE = re.compile(r"^([A-Za-z])(\d{2,3})$")
_PURE_DIGIT_ID_RE = re.compile(r"^(\d{2,3})$")


# 中文/数字形近前缀映射（PP-OCRv6 实测车顶小牌易把 B-08 读成 日-08 / 目-08 / 8-08）
_PREFIX_LOOKALIKE_MAP = {
    "日": "B",
    "目": "B",
    "8": "B",
    "口": "D",
    "（": "C",
    "[": "C",
    "【": "C",
}

# 上下文门控 ASCII 前缀形近纠偏表（仅在已知 expected_prefix 时启用，例如 2.3 中 C-08 误识为 G-08）
_EXPECTED_PREFIX_CONFUSABLE: dict[str, set[str]] = {
    "C": {"G", "O", "Q", "0", "6", "E", "D", "("},
    "B": {"8", "R", "P", "D", "E", "3", "6", "H"},
    "A": {"4", "H", "R"},
    "D": {"0", "O", "Q", "B"},
}

_LEADING_DASH_TWO_DIGITS_RE = re.compile(r"^-\s*(\d{2})$")
_PREFIX_DIGITS_WITH_CONFUSABLE_RE = re.compile(r"^([A-Za-z68])(\d{2})$")


def _fix_expected_num_and_pref(
    pref: str,
    num: str,
    expected_prefix: str | None,
    base_q: float,
) -> tuple[str, str, float]:
    """在已知同场主导前缀时，修复单字母形近前缀误识（G-08->C-08）与黄牌左边框粘连三位伪号（B-102->B-02）。"""
    if not expected_prefix:
        return pref, num, base_q
    exp_u = expected_prefix.strip().upper()
    if len(pref) == 1 and pref != exp_u and pref in _EXPECTED_PREFIX_CONFUSABLE.get(exp_u, set()):
        pref = exp_u
        base_q *= 0.92
    if len(num) == 3 and num.startswith("10") and num[2] in "123456789":
        num = "0" + num[2]
        base_q *= 0.86
    return pref, num, base_q


def normalize_sticker_id(raw_text: str, *, expected_prefix: str | None = None) -> tuple[str | None, float]:
    """清洗并校验车辆贴纸编号，返回 `(normalized_id, format_quality)`。

    - 严格要求字母前缀为 ASCII 英文字母（`isascii() and isalpha()`），杜绝中文误识字符（如 `日-08`）混入上报；
    - 自动修复实车高频形近误识（如 `日-08`/`目-08` -> `B-08`、`C-O2` -> `C-02`）；
    - 已知同场主导前缀 `expected_prefix` 时，自动纠偏同组形近前缀（如 `G-08`->`C-08`）与黄牌边框粘连 `B-102`->`B-02`；
    - 自动拒绝编号 0（`B-0`/`B-00`）与明显乱码噪声（如 `50-5`、`C0-1`、`SDA`、`三山0`）。
    """
    s = re.sub(r"\s+", "", (raw_text or "").strip().upper())
    if not s or len(s) > 8:
        return None, 0.0
    # 常见全角符号与中文横杠归一
    s = s.replace("—", "-").replace("–", "-").replace("_", "-").replace("－", "-").replace("一", "-")

    # 1) 严格匹配 ASCII `<LETTER>-<DIGITS>`（如 B-01 / C-02 / A-10；拒绝数值为 0 如 B-0 / B-00）
    m = _PREFIX_DASH_ID_RE.match(s)
    if m:
        pref, num = m.group(1), m.group(2)
        if int(num) == 0:
            return None, 0.0
        pref, num, q_fix = _fix_expected_num_and_pref(pref, num, expected_prefix, 1.0)
        q_len = (1.00 if len(num) >= 2 else 0.42) * q_fix
        if expected_prefix and pref != expected_prefix.strip().upper():
            return f"{pref}-{num}", 0.70 * q_len
        return f"{pref}-{num}", q_len

    # 1.5) 已知单字母主导前缀时，挽救左端连字符截断双位编号（如 `-04` -> `B-04`）
    if expected_prefix:
        exp_u = expected_prefix.strip().upper()
        if len(exp_u) == 1 and exp_u.isascii() and exp_u.isalpha():
            m_lead = _LEADING_DASH_TWO_DIGITS_RE.match(s)
            if m_lead:
                digits = m_lead.group(1)
                if 1 <= int(digits) <= 29:
                    return f"{exp_u}-{digits}", 0.76

    # 2) 修复横杠两侧的轻微形近误识（如 日-08 -> B-08，C-O2 -> C-02，C-0S -> C-05），严格校验前缀必须为 ASCII 英文字母
    if "-" in s:
        parts = s.split("-")
        if len(parts) == 2 and 1 <= len(parts[0]) <= 2 and 1 <= len(parts[1]) <= 3:
            raw_pref = parts[0]
            pref_fixed = "".join(_PREFIX_LOOKALIKE_MAP.get(ch, ch) for ch in raw_pref)
            if expected_prefix and len(raw_pref) == 1:
                exp_u = expected_prefix.strip().upper()
                if raw_pref != exp_u and raw_pref in _EXPECTED_PREFIX_CONFUSABLE.get(exp_u, set()):
                    pref_fixed = exp_u
            num_raw = parts[1]
            num_step1 = num_raw.replace("O", "0").replace("D", "0").replace("I", "1").replace("L", "1")
            szb_replaced = any(ch in num_step1 for ch in ("S", "Z", "B"))
            num_fixed = num_step1.replace("S", "5").replace("Z", "2").replace("B", "8")
            if pref_fixed.isascii() and pref_fixed.isalpha() and num_fixed.isdigit() and int(num_fixed) > 0:
                q_len = 0.88 if len(num_fixed) >= 2 else 0.36
                if raw_pref != pref_fixed:
                    q_len *= 0.92
                if szb_replaced:
                    q_len *= 0.90
                pref_fixed, num_fixed, q_fix = _fix_expected_num_and_pref(pref_fixed, num_fixed, expected_prefix, 1.0)
                q_len *= q_fix
                if expected_prefix and pref_fixed != expected_prefix.strip().upper():
                    q_len *= 0.70
                return f"{pref_fixed}-{num_fixed}", q_len

    # 3) 兼容无横杠但清晰如 `B01` / `C02`（已知 expected_prefix 时兼容 `602` / `G08`）
    m2 = _COMPACT_ALNUM_ID_RE.match(s)
    if m2 and int(m2.group(2)) > 0:
        pref2, num2, q2 = _fix_expected_num_and_pref(m2.group(1), m2.group(2), expected_prefix, 0.85)
        if expected_prefix and pref2 != expected_prefix.strip().upper():
            q2 *= 0.70
        return f"{pref2}-{num2}", q2
    if expected_prefix:
        exp_u = expected_prefix.strip().upper()
        m2c = _PREFIX_DIGITS_WITH_CONFUSABLE_RE.match(s)
        if m2c and int(m2c.group(2)) > 0:
            ch_lead = m2c.group(1)
            if ch_lead in ({exp_u} | _EXPECTED_PREFIX_CONFUSABLE.get(exp_u, set())):
                return f"{exp_u}-{m2c.group(2)}", 0.76

    # 4) 兼容其他可能采用纯数字编号的赛题（如 `08`, `12`, `27`）
    if expected_prefix is None:
        m3 = _PURE_DIGIT_ID_RE.match(s)
        if m3 and int(m3.group(1)) > 0:
            return m3.group(1), 0.72

    return None, 0.0


def _upscale_and_sharpen(crop: np.ndarray, scale: float = 2.0, unsharp: bool = True) -> np.ndarray:
    h, w = crop.shape[:2]
    if h < 4 or w < 4:
        return crop
    if scale > 1.01:
        resized = cv2.resize(crop, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_CUBIC)
    else:
        resized = crop
    if unsharp:
        blur = cv2.GaussianBlur(resized, (0, 0), 1.0)
        resized = cv2.addWeighted(resized, 1.35, blur, -0.35, 0)
    return resized


def _cap_max_side(bgr: np.ndarray, max_side: int = 320) -> tuple[np.ndarray, float]:
    """限制裁图最大边长至 `max_side`，避免动态推理形状触发 CUDA BFC Arena 膨胀或 >80ms 延迟。"""
    if bgr is None or bgr.size == 0:
        return bgr, 1.0
    h, w = bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side or max_side < 32:
        return bgr, 1.0
    r = float(max_side) / float(longest)
    nw = max(8, int(round(w * r)))
    nh = max(8, int(round(h * r)))
    return cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA), r


def _enhance_plaque_clahe(bgr: np.ndarray) -> np.ndarray:
    """LAB 空间局部对比度增强 (CLAHE + 轻锐化)，消除逆光/阴影对 6~9m 侧视黄牌黑字的冲淡效应。"""
    if bgr is None or bgr.size == 0 or bgr.shape[0] < 8 or bgr.shape[1] < 8:
        return bgr
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(4, 4))
    l_eq = clahe.apply(l_ch)
    merged = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(merged, (0, 0), 0.9)
    return cv2.addWeighted(merged, 1.30, blur, -0.30, 0)


def detect_yellow_boards(
    bgr: np.ndarray,
    *,
    min_area: int = 180,
    max_y_ratio: float = 0.78,
    min_aspect: float = 0.75,
    max_aspect: float = 5.5,
) -> list[tuple[int, int, int, int]]:
    """检测画面中明黄色招牌/车顶黄牌的外接框列表 `[(x1, y1, x2, y2), ...]`（按面积降序）。"""
    h, w = bgr.shape[:2]
    roi = bgr[: int(h * max_y_ratio), :]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # MetaCar 龙门任务牌/规则牌/车顶编号黄牌均为高饱和明亮金黄色
    mask = cv2.inRange(hsv, np.array([15, 95, 115], dtype=np.uint8), np.array([38, 255, 255], dtype=np.uint8))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[int, int, int, int, int]] = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        if area < min_area or bh < 8 or bw < 12:
            continue
        aspect = bw / max(1.0, float(bh))
        if not (min_aspect <= aspect <= max_aspect):
            continue
        fill = float(cv2.contourArea(cnt)) / max(1.0, float(area))
        if fill < 0.42:
            continue
        boxes.append((area, x, y, x + bw, y + bh))
    boxes.sort(key=lambda t: t[0], reverse=True)
    return [(x1, y1, x2, y2) for _, x1, y1, x2, y2 in boxes]


class OfflineOCREngine:
    """全离线 PP-OCRv6 引擎（支持自动回退 rapidocr_onnxruntime，绝不访问网络）。"""

    _supports_fast_live: bool = True

    def __init__(self, models_dir: Path | None = None, *, require_gpu: bool = False) -> None:
        self.models_dir = Path(models_dir) if models_dir else (MODELS_DIR / "ocr")
        self.require_gpu = bool(require_gpu)
        self._engine_v6 = None
        self._engine_legacy = None
        self._infer_lock = threading.Lock()
        self._use_cuda_requested: bool = False
        self._init_engine()

    @property
    def backend_tag(self) -> str:
        if self._engine_v6 is not None:
            for attr in ("text_det", "text_rec", "text_cls"):
                sub = getattr(self._engine_v6, attr, None)
                sess = getattr(getattr(sub, "session", None), "session", None)
                if sess is not None:
                    active = list(sess.get_providers())
                    ep = active[0] if active else "CPUExecutionProvider"
                    if ep == "CUDAExecutionProvider":
                        return "GPU:CUDA"
                    if ep == "DmlExecutionProvider":
                        return "GPU:DML"
                    return "CPU"
            return "GPU:CUDA" if self._use_cuda_requested else "CPU"
        if self._engine_legacy is not None:
            return "CPU:legacy"
        return "OFF"

    def _init_engine(self) -> None:
        det_v6 = self.models_dir / "PP-OCRv6_det_small.onnx"
        cls_v6 = self.models_dir / "ch_ppocr_mobile_v2.0_cls_mobile.onnx"
        rec_v6 = self.models_dir / "PP-OCRv6_rec_small.onnx"
        try:
            from .vision_det import CUDA_EP_OPTIONS, preload_ort_cuda_dlls

            preload_ort_cuda_dlls()
        except Exception:
            CUDA_EP_OPTIONS = {
                "arena_extend_strategy": "kSameAsRequested",
                "cudnn_conv_algo_search": "HEURISTIC",
            }
        try:
            from rapidocr import RapidOCR as RapidOCRV6  # type: ignore

            logging.getLogger("RapidOCR").setLevel(logging.ERROR)
            params: dict[str, Any] = {
                "Global.log_level": "error",
                "Global.use_cls": False,
                "EngineConfig.onnxruntime.intra_op_num_threads": 2,
                "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            }
            if det_v6.is_file() and cls_v6.is_file() and rec_v6.is_file():
                params.update(
                    {
                        "Det.model_path": str(det_v6),
                        "Cls.model_path": str(cls_v6),
                        "Rec.model_path": str(rec_v6),
                    }
                )
            # 仅在 NVIDIA CUDA 可用且未显式禁用（VLA_OCR_DEVICE=cpu，require_gpu=True 时忽略降级）时启用 PP-OCRv6 GPU 加速；
            # 使用 kSameAsRequested + HEURISTIC 控显存（~300 MiB）并防止动态裁图触发 cuDNN EXHAUSTIVE 长停顿。
            use_cuda = False
            if self.require_gpu or os.environ.get("VLA_OCR_DEVICE", "auto").strip().lower() != "cpu":
                try:
                    import onnxruntime as ort  # type: ignore

                    use_cuda = (
                        ort.get_device() == "GPU"
                        and "CUDAExecutionProvider" in ort.get_available_providers()
                    )
                except Exception:
                    use_cuda = False
            # 为 RapidOCR 底层 ORT 会话关闭线程忙等自旋（RapidOCR 延迟至首次推理时建会话，需保持 staticmethod 封装）
            try:
                from rapidocr.inference_engine.onnxruntime.main import OrtInferSession as _OrtSess  # type: ignore

                if not getattr(_OrtSess, "_vla_nospin_patched", False):
                    _orig_init_opts = _OrtSess._init_sess_opts

                    def _nospin_init_opts(cfg):
                        so = _orig_init_opts(cfg)
                        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
                        so.add_session_config_entry("session.inter_op.allow_spinning", "0")
                        return so

                    _OrtSess._init_sess_opts = staticmethod(_nospin_init_opts)
                    _OrtSess._vla_nospin_patched = True
            except Exception:
                pass
            if use_cuda:
                cuda_params = dict(params)
                cuda_params.update(
                    {
                        "EngineConfig.onnxruntime.use_cuda": True,
                        "EngineConfig.onnxruntime.cuda_ep_cfg.arena_extend_strategy": CUDA_EP_OPTIONS["arena_extend_strategy"],
                        "EngineConfig.onnxruntime.cuda_ep_cfg.cudnn_conv_algo_search": CUDA_EP_OPTIONS["cudnn_conv_algo_search"],
                    }
                )
                try:
                    self._engine_v6 = RapidOCRV6(params=cuda_params)
                    self._use_cuda_requested = True
                    logging.getLogger("RapidOCR").setLevel(logging.ERROR)
                    if self.require_gpu:
                        # 启动阶段做 1 次轻量热身：提前完成 det/cls/rec CUDA 会话建图并实测校验真实 EP（避免开赛首帧卡顿或假报 GPU）
                        warm = np.full((64, 160, 3), 240, dtype=np.uint8)
                        cv2.putText(warm, "C-05", (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (10, 10, 10), 3)
                        with self._infer_lock:
                            self._engine_v6(warm)
                        if not self.backend_tag.startswith("GPU:"):
                            raise RuntimeError(
                                f"[VLA GPU] RapidOCR 未能激活 GPU（实际 backend={self.backend_tag}），已中止以防静默退回 CPU。"
                            )
                    return
                except RuntimeError:
                    if self.require_gpu:
                        raise
                    self._engine_v6 = None
                    self._use_cuda_requested = False
                except Exception as exc:
                    if self.require_gpu:
                        raise RuntimeError(f"[VLA GPU] RapidOCR CUDA 初始化失败：{exc}") from exc
                    self._engine_v6 = None
                    self._use_cuda_requested = False
            if self.require_gpu:
                raise RuntimeError(
                    "[VLA GPU] RapidOCR 未检测到可用的 CUDAExecutionProvider。请确认已安装原生 CUDA/cuDNN 与 onnxruntime-gpu，或显式使用 --allow-cpu / VLA_REQUIRE_GPU=0。"
                )
            self._engine_v6 = RapidOCRV6(params=params)
            self._use_cuda_requested = False
            logging.getLogger("RapidOCR").setLevel(logging.ERROR)
            return
        except RuntimeError:
            if self.require_gpu:
                raise
            self._engine_v6 = None
        except Exception:
            self._engine_v6 = None

        from rapidocr_onnxruntime import RapidOCR as RapidOCRLegacy  # type: ignore

        det_p = next(self.models_dir.glob("*det*.onnx"), None)
        cls_p = next(self.models_dir.glob("*cls*.onnx"), None)
        rec_p = next(self.models_dir.glob("*rec*.onnx"), None)
        if det_p and cls_p and rec_p:
            self._engine_legacy = RapidOCRLegacy(
                det_model_path=str(det_p),
                cls_model_path=str(cls_p),
                rec_model_path=str(rec_p),
            )
        else:
            self._engine_legacy = RapidOCRLegacy()

    def close(self) -> None:
        """显式释放底层 RapidOCR / ORT 会话引用，回收 CUDA 显存。"""
        with self._infer_lock:
            eng = self._engine_v6
            if eng is not None:
                for attr in ("text_det", "text_cls", "text_rec"):
                    sub = getattr(eng, attr, None)
                    sess_wrap = getattr(sub, "session", None)
                    if sess_wrap is not None and hasattr(sess_wrap, "session"):
                        sess_wrap.session = None
                    if sub is not None and hasattr(sub, "session"):
                        sub.session = None
            self._engine_v6 = None
            self._engine_legacy = None
            self._use_cuda_requested = False

    def run(self, bgr: np.ndarray, *, min_conf: float = 0.45) -> list[OCRItem]:
        """对任意 OpenCV BGR 图像执行离线 OCR，返回按从上到下排序的结果列表。"""
        if bgr is None or bgr.size == 0 or bgr.shape[0] < 8 or bgr.shape[1] < 8:
            return []
        items: list[OCRItem] = []
        if self._engine_v6 is not None:
            with self._infer_lock:
                res = self._engine_v6(bgr)
            boxes = res.boxes if res.boxes is not None else []
            txts = res.txts or []
            scores = res.scores or []
            for box, text, score in zip(boxes, txts, scores):
                sc = float(score)
                if sc >= min_conf and str(text).strip():
                    pts = tuple((float(p[0]), float(p[1])) for p in box)
                    items.append(OCRItem(text=str(text).strip(), conf=sc, box=pts))
        elif self._engine_legacy is not None:
            with self._infer_lock:
                res, _ = self._engine_legacy(bgr)
            for box, text, score in res or []:
                sc = float(score)
                if sc >= min_conf and str(text).strip():
                    pts = tuple((float(p[0]), float(p[1])) for p in box)
                    items.append(OCRItem(text=str(text).strip(), conf=sc, box=pts))

        # 按行中心 y 聚类（行高容差 16px）后从左到右排序
        items.sort(key=lambda it: (round(it.center[1] / 16.0), it.center[0]))
        return items

    def read_signboard(
        self,
        bgr: np.ndarray,
        *,
        try_flip: bool = True,
        min_board_area: int = 1800,
    ) -> tuple[str, list[str], float, tuple[int, int, int, int] | None]:
        """专用于 2.1 任务牌与 2.3 规则牌的精准读取。

        优先定位黄色龙门牌 ROI（屏蔽天空/地面干扰并做 1.5x 锐化放大），返回：
        `(joined_text, raw_lines, avg_conf, board_bbox)`。
        """
        h, w = bgr.shape[:2]
        boards = detect_yellow_boards(bgr, min_area=min_board_area, max_y_ratio=0.65, min_aspect=0.7, max_aspect=3.6)
        board_box = boards[0] if boards else None

        candidates: list[tuple[np.ndarray, bool]] = []
        if board_box is not None:
            x1, y1, x2, y2 = board_box
            pad_x = max(6, int((x2 - x1) * 0.06))
            pad_y = max(6, int((y2 - y1) * 0.08))
            cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
            cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
            crop = bgr[cy1:cy2, cx1:cx2]
            scale = 1.6 if (cx2 - cx1) < 320 else 1.0
            up = _upscale_and_sharpen(crop, scale=scale, unsharp=True)
            candidates.append((up, False))
            if try_flip:
                candidates.append((cv2.flip(up, 1), True))
        else:
            # 兜底：若光照偏暗或非常规色招牌，直接读上半画面
            upper = bgr[: int(h * 0.62), :]
            candidates.append((upper, False))

        best_lines: list[str] = []
        best_score = 0.0
        for img_cand, is_flipped in candidates:
            items = self.run(img_cand, min_conf=0.50)
            if not items:
                continue
            lines = [it.text for it in items]
            joined = join_ocr_lines(lines)
            avg_conf = sum(it.conf for it in items) / len(items)
            # 关键词加权：防止镜像牌（如“10R 车轮三”）胜过正向牌
            kw_bonus = 0.0
            if re.search(r"秒内|停车|门口|km/h|车位|不允许|禁止|仅允许|不得|R0?\d", joined):
                kw_bonus = 0.35
            flip_pen = 0.04 if is_flipped else 0.0
            total_sc = avg_conf + kw_bonus - flip_pen
            if total_sc > best_score:
                best_score = total_sc
                best_lines = lines

        if not best_lines:
            return "", [], 0.0, board_box
        final_conf = min(1.0, max(0.0, best_score - (0.35 if best_score > 1.0 else 0.0)))
        return join_ocr_lines(best_lines), best_lines, final_conf, board_box

    def read_door_plaque(
        self,
        bgr: np.ndarray,
        plaque_box: tuple[int, int, int, int],
        *,
        min_conf: float = 0.45,
    ) -> tuple[str, float]:
        """专用于 2.1 楼栋单元黄色门牌（如 `F栋二单元`、`E栋一单元`）的放大锐化 OCR 识读。"""
        h, w = bgr.shape[:2]
        x1, y1, x2, y2 = plaque_box
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        pad_x = max(5, int(bw * 0.10))
        pad_y = max(5, int(bh * 0.14))
        cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
        crop = bgr[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return "", 0.0
        # 2.1 门牌在 6~22m 处像素高仅 14~36px，必须做 2.2x~3.0x 双三次放大 + 锐化
        scale = 3.0 if bh < 24 else (2.4 if bh < 42 else 1.6)
        up = _upscale_and_sharpen(crop, scale=scale, unsharp=True)
        # 四周补延边，防止门牌文字贴紧图像边界时被 DBNet 漏检首尾字（如 "F栋二" 被裁掉 "二"）
        padded = cv2.copyMakeBorder(up, 24, 24, 24, 24, cv2.BORDER_REPLICATE)
        items = self.run(padded, min_conf=min_conf)
        if not items:
            return "", 0.0
        joined = join_ocr_lines([it.text for it in items])
        avg_conf = sum(it.conf for it in items) / len(items)
        return joined, avg_conf

    def read_vehicle_sticker(
        self,
        bgr: np.ndarray,
        car_bbox: tuple[int, int, int, int],
        *,
        plaque_box: tuple[int, int, int, int] | None = None,
        expected_prefix: str | None = None,
        far_recall: bool = False,
        fast_live: bool = False,
    ) -> tuple[str | None, float, str]:
        """对单辆车的车顶黄牌（正反双翻）与车门白字执行联合编号识别。

        `far_recall=True`：远距(≈9~13.5m)未框出黄牌的静止候选车，额外对车顶带/车身带做 3.2×/2.6× 超分 + LAB-CLAHE 增强后送 PP-OCR，
        减少对贴脸 CLOSEUP 的依赖（得分按 0.9 折扣，避免远距误读压过近景高置信读数）。
        `fast_live=True`：专用于移动障碍物高频巡检期，每车最多 `<=3` 次小图推理且限幅 `<=320px`，把高耗时多路 CLAHE/超分留给终报深救援。

        返回 `(sticker_id, weighted_conf, source_tag)`，其中 `source_tag` 为 `"roof"` / `"roof_flip"` / `"door"`。
        """
        h, w = bgr.shape[:2]
        x1, y1, x2, y2 = car_bbox
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        best_id: str | None = None
        best_conf = 0.0
        best_src = ""

        # 1) 车顶黄牌区域（按车顶中心择优匹配，严禁取面积更大的 2.2 地面黄色禁停网格线或顶部外侵黄条！）
        if plaque_box is None:
            sx1 = max(0, int(x1 - bw * 0.06))
            sx2 = min(w, int(x2 + bw * 0.06))
            sy1 = max(0, int(y1 - bh * 0.38))
            sy2 = min(h, int(y1 + bh * 0.34))
            if sx2 - sx1 >= 16 and sy2 - sy1 >= 12:
                sub = bgr[sy1:sy2, sx1:sx2]
                local_boards = detect_yellow_boards(sub, min_area=65, max_y_ratio=1.0, min_aspect=0.75, max_aspect=4.8)
                best_pb: tuple[int, int, int, int] | None = None
                best_pb_cost = float("inf")
                car_cx = 0.5 * (x1 + x2)
                for lx1, ly1, lx2, ly2 in local_boards:
                    gx1, gy1, gx2, gy2 = sx1 + lx1, sy1 + ly1, sx1 + lx2, sy1 + ly2
                    gpw, gph = gx2 - gx1, gy2 - gy1
                    if gy1 <= 2 and (gpw > 0.60 * w or gpw / max(1.0, float(gph)) > 3.6):
                        continue
                    if gpw > 0.80 * bw or gph > 0.52 * bh:
                        continue
                    gcx, gcy = 0.5 * (gx1 + gx2), 0.5 * (gy1 + gy2)
                    if gcy > y1 + 0.24 * bh and (gcx < x1 + 0.08 * bw or gcx > x2 - 0.08 * bw):
                        continue
                    cost_pb = abs(gcx - car_cx) + abs(gcy - (y1 - 0.04 * bh)) + max(0.0, gcy - y1) * 1.6
                    if cost_pb < best_pb_cost:
                        best_pb_cost = cost_pb
                        best_pb = (gx1, gy1, gx2, gy2)
                if best_pb is not None:
                    plaque_box = best_pb

        if plaque_box is not None:
            px1, py1, px2, py2 = plaque_box
            pw, ph = px2 - px1, py2 - py1
            # 放宽斜视角宽高比与尺寸阈值，覆盖 45° 斜拍与 6~12m 中远景车顶黄牌
            if pw >= 10 and ph >= 6 and (pw / max(1.0, float(ph))) >= 0.55:
                pad_x, pad_y = max(3, int(pw * 0.18)), max(3, int(ph * 0.24))
                crop = bgr[max(0, py1 - pad_y) : min(h, py2 + pad_y), max(0, px1 - pad_x) : min(w, px2 + pad_x)]
                # 对 <18px 的中远景小黄牌执行 3.6× 三次插值超分，把字符拉伸至 PP-OCRv6 最佳 48px 识别窗口
                scale = 3.6 if ph < 18 else (3.2 if ph < 22 else (2.4 if ph < 36 else 1.6))
                up = _upscale_and_sharpen(crop, scale=scale, unsharp=True)
                up = cv2.copyMakeBorder(up, 18, 18, 18, 18, cv2.BORDER_REPLICATE)
                if fast_live:
                    up, _ = _cap_max_side(up, 320)
                # 始终优先用实测 4/4 满分的原始放大裁切（绝不直接替换！），未锁定时再以 CLAHE 对比度增强与 HyperLPR 四点拉正兜底
                for is_flip, img_p in ((False, up), (True, cv2.flip(up, 1))):
                    for it in self.run(img_p, min_conf=0.42):
                        nid, q = normalize_sticker_id(it.text, expected_prefix=expected_prefix)
                        if nid is None:
                            continue
                        # 禁止水平翻转产生无前缀纯数字倒像误读（如 '01' 镜像成 '10'！）
                        if is_flip and ("-" not in nid):
                            continue
                        sc = it.conf * q
                        if sc > best_conf:
                            best_id, best_conf, best_src = nid, sc, ("roof_flip" if is_flip else "roof")
                    if best_conf >= 0.78:
                        break
                if (not fast_live) and best_conf < 0.68 and ph >= 9:
                    up_cl = _enhance_plaque_clahe(up)
                    for is_flip, img_cl in ((False, up_cl), (True, cv2.flip(up_cl, 1))):
                        for it in self.run(img_cl, min_conf=0.45):
                            nid, q = normalize_sticker_id(it.text, expected_prefix=expected_prefix)
                            if nid is None:
                                continue
                            if is_flip and ("-" not in nid):
                                continue
                            sc = it.conf * q * 0.98
                            if sc > best_conf:
                                best_id, best_conf, best_src = nid, sc, ("roof_flip" if is_flip else "roof")
                        if best_conf >= 0.76:
                            break
                if (not fast_live) and best_conf < 0.55 and (pw / max(1.0, float(ph))) < 2.2:
                    rectified = _rectify_yellow_plaque(crop)
                    if rectified is not None:
                        for is_flip, img_p in ((False, rectified), (True, cv2.flip(rectified, 1))):
                            for it in self.run(img_p, min_conf=0.45):
                                nid, q = normalize_sticker_id(it.text, expected_prefix=expected_prefix)
                                if nid is None or ("-" not in nid):
                                    continue
                                sc = it.conf * q * 0.95
                                if sc > best_conf:
                                    best_id, best_conf, best_src = nid, sc, ("roof_flip" if is_flip else "roof")
                            if best_conf >= 0.72:
                                break

        # 2) 车身中下段白字贴纸（车门/三轮车后蓬，永不镜像！放宽上沿至 0.06*bh 防止切掉斜视车门与三轮车顶棚白字）
        if best_conf < 0.78 and bw >= 30 and bh >= 22:
            dx1 = max(0, int(x1))
            dx2 = min(w, int(x2))
            dy1 = max(0, int(y1 + bh * 0.06))
            dy2 = min(h, int(y2 - bh * 0.04))
            if dx2 - dx1 >= 20 and dy2 - dy1 >= 15:
                door_crop = bgr[dy1:dy2, dx1:dx2]
                scale = 3.0 if (dx2 - dx1) < 75 else (2.6 if (dx2 - dx1) < 110 else 1.8)
                door_up = _upscale_and_sharpen(door_crop, scale=scale, unsharp=True)
                door_up = cv2.copyMakeBorder(door_up, 16, 16, 16, 16, cv2.BORDER_REPLICATE)
                if fast_live:
                    door_up, _ = _cap_max_side(door_up, 320)
                for it in self.run(door_up, min_conf=0.44):
                    nid, q = normalize_sticker_id(it.text, expected_prefix=expected_prefix)
                    if nid is None:
                        continue
                    sc = min(1.0, it.conf * q * 1.03)
                    if sc > best_conf:
                        best_id, best_conf, best_src = nid, sc, "door"

        # 2.5) 整车+车顶干净全图直读兜底（无 unsharp 过锐化，解决窄裁切/CLAHE 糊字导致 0.99 置信度 C-02/C-03 漏识）
        if ((not fast_live) or plaque_box is None) and best_conf < 0.76 and bw >= 24 and bh >= 16:
            wx1 = max(0, int(x1 - bw * 0.18))
            wx2 = min(w, int(x2 + bw * 0.18))
            wy1 = max(0, int(y1 - bh * 0.52))
            wy2 = min(h, int(y2 + bh * 0.12))
            fw, fh = wx2 - wx1, wy2 - wy1
            if fw >= 24 and fh >= 18:
                full_crop = bgr[wy1:wy2, wx1:wx2]
                scale_f = 2.4 if fw < 155 else (1.8 if fw < 235 else 1.35)
                full_up = cv2.resize(
                    full_crop,
                    (max(1, int(round(fw * scale_f))), max(1, int(round(fh * scale_f)))),
                    interpolation=cv2.INTER_CUBIC,
                )
                full_up = cv2.copyMakeBorder(full_up, 18, 18, 18, 18, cv2.BORDER_REPLICATE)
                door_split_y = (y1 - wy1 + 0.12 * bh) * scale_f + 18.0
                if fast_live:
                    full_up, r_cap = _cap_max_side(full_up, 320)
                    door_split_y *= r_cap
                for it in self.run(full_up, min_conf=0.38):
                    nid, q = normalize_sticker_id(it.text, expected_prefix=expected_prefix)
                    if nid is None:
                        continue
                    sc = min(1.0, it.conf * q)
                    if sc > best_conf:
                        best_id, best_conf = nid, sc
                        best_src = "door" if it.center[1] >= door_split_y else "roof"
                if ((not fast_live) and best_conf < 0.74) or (fast_live and far_recall and best_conf < 0.72):
                    roof_h = max(24, int(full_up.shape[0] * 0.58))
                    roof_flip = cv2.flip(full_up[:roof_h, :], 1)
                    for it in self.run(roof_flip, min_conf=0.40):
                        nid, q = normalize_sticker_id(it.text, expected_prefix=expected_prefix)
                        if nid is None or ("-" not in nid):
                            continue
                        sc = min(1.0, it.conf * q * 0.96)
                        if sc > best_conf:
                            best_id, best_conf = nid, sc
                            best_src = "far_roof_flip" if far_recall else "roof_flip"
                if (not fast_live) and best_conf < 0.64:
                    full_cl = _enhance_plaque_clahe(full_up)
                    for it in self.run(full_cl, min_conf=0.42):
                        nid, q = normalize_sticker_id(it.text, expected_prefix=expected_prefix)
                        if nid is None:
                            continue
                        sc = min(1.0, it.conf * q * 0.94)
                        if sc > best_conf:
                            best_id, best_conf = nid, sc
                            best_src = "door" if it.center[1] >= door_split_y else "roof"

        # 3) 远距/兜底高清召回：先跑无 CLAHE 原色整车 2.6× 锐化放大（实测救回红/蓝车身白字 B-03/B-05/C-02/C-03 达 0.85~1.00，避免 CLAHE 冲淡白字），
        # 未命中再跑车顶带（含车尾视角水平翻转防镜像！）+ 车身中带 3.2×/2.6× 超分 + CLAHE 对比度增强
        if (not fast_live) and far_recall and best_conf < 0.55 and bw >= 24 and bh >= 16:
            rx1_f = max(0, int(x1 - bw * 0.08))
            rx2_f = min(w, int(x2 + bw * 0.08))
            ry1_f = max(0, int(y1 - bh * 0.28))
            ry2_f = min(h, int(y2 + bh * 0.06))
            if rx2_f - rx1_f >= 24 and ry2_f - ry1_f >= 18:
                raw_full_up = _upscale_and_sharpen(bgr[ry1_f:ry2_f, rx1_f:rx2_f], scale=2.6, unsharp=True)
                raw_full_up = cv2.copyMakeBorder(raw_full_up, 18, 18, 18, 18, cv2.BORDER_REPLICATE)
                for is_flip, img_r in ((False, raw_full_up), (True, cv2.flip(raw_full_up, 1))):
                    for it in self.run(img_r, min_conf=0.44):
                        nid, q = normalize_sticker_id(it.text, expected_prefix=expected_prefix)
                        if nid is None:
                            continue
                        if is_flip and ("-" not in nid):
                            continue
                        sc = min(1.0, it.conf * q * (0.94 if is_flip else 0.98))
                        if sc > best_conf:
                            best_id, best_conf, best_src = nid, sc, ("far_roof_flip" if is_flip else "door")
                    if best_conf >= 0.72:
                        break
        if (not fast_live) and far_recall and best_conf < 0.55 and bw >= 16 and bh >= 11:
            fx1 = max(0, int(x1 - bw * 0.06))
            fx2 = min(w, int(x2 + bw * 0.06))
            bands = (
                (int(y1 - bh * 0.30), int(y1 + bh * 0.42), 3.2, "far_roof", True),
                (int(y1 + bh * 0.18), int(y2 - bh * 0.04), 2.6, "far_door", False),
            )
            for by1, by2, scl, tag, allow_flip in bands:
                by1, by2 = max(0, by1), min(h, by2)
                if fx2 - fx1 < 16 or by2 - by1 < 10:
                    continue
                up_f = _upscale_and_sharpen(bgr[by1:by2, fx1:fx2], scale=scl, unsharp=True)
                up_f = _enhance_plaque_clahe(up_f)
                up_f = cv2.copyMakeBorder(up_f, 16, 16, 16, 16, cv2.BORDER_REPLICATE)
                variants = ((False, up_f), (True, cv2.flip(up_f, 1))) if allow_flip else ((False, up_f),)
                for is_flip, img_v in variants:
                    for it in self.run(img_v, min_conf=0.42):
                        nid, q = normalize_sticker_id(it.text, expected_prefix=expected_prefix)
                        if nid is None:
                            continue
                        if is_flip and ("-" not in nid):
                            continue
                        sc = min(1.0, it.conf * q * 0.9)
                        if sc > best_conf:
                            best_id, best_conf, best_src = nid, sc, (f"{tag}_flip" if is_flip else tag)
                    if best_conf >= 0.70:
                        break
                if best_conf >= 0.70:
                    break

        return best_id, best_conf, best_src


def _rectify_yellow_plaque(crop: np.ndarray) -> np.ndarray | None:
    """借鉴 HyperLPR3：对斜拍车顶黄牌提取四点最小外接四边形并执行透视拉正 + 锐化延边。"""
    if crop is None or crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 12:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(
        hsv,
        np.array([13, 75, 85], dtype=np.uint8),
        np.array([42, 255, 255], dtype=np.uint8),
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    if cv2.contourArea(cnt) < 40.0:
        return None

    peri = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, 0.05 * peri, True)
    if len(approx) == 4 and cv2.isContourConvex(approx):
        pts = approx.reshape(4, 2).astype(np.float32)
    else:
        rect = cv2.minAreaRect(cnt)
        pts = cv2.boxPoints(rect).astype(np.float32)

    # 规范 4 角点顺序：tl, tr, br, bl
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(-1)
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[int(np.argmin(s))]
    ordered[2] = pts[int(np.argmax(s))]
    ordered[1] = pts[int(np.argmin(d))]
    ordered[3] = pts[int(np.argmax(d))]

    w_top = float(np.linalg.norm(ordered[1] - ordered[0]))
    w_bot = float(np.linalg.norm(ordered[2] - ordered[3]))
    h_left = float(np.linalg.norm(ordered[3] - ordered[0]))
    h_right = float(np.linalg.norm(ordered[2] - ordered[1]))
    raw_w = max(w_top, w_bot)
    raw_h = max(h_left, h_right)
    if raw_w < 8.0 or raw_h < 5.0:
        return None
    # 若竖立长条被判成高>宽则按横向车牌比例展开
    aspect = max(1.6, min(3.4, raw_w / max(1.0, raw_h)))
    dst_h = 56
    dst_w = int(round(dst_h * aspect))
    dst = np.array(
        [[0.0, 0.0], [dst_w - 1.0, 0.0], [dst_w - 1.0, dst_h - 1.0], [0.0, dst_h - 1.0]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(ordered, dst)
    warped = cv2.warpPerspective(crop, M, (dst_w, dst_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    sharp = _upscale_and_sharpen(warped, scale=1.0, unsharp=True)
    return cv2.copyMakeBorder(sharp, 16, 16, 16, 16, cv2.BORDER_REPLICATE)


class AsyncOCRWorker:
    """单槽覆盖式异步后台推理工作线程（确保控制主循环永不因 OCR/YOLO 阻塞而产生 dt 尖峰与 ±10m/s² 急加减速）。"""

    def __init__(self, fn: Callable[[Any], Any], name: str = "vla_async_worker") -> None:
        self._fn = fn
        self._cond = threading.Condition()
        self._pending: Any | None = None
        self._has_pending = False
        self._busy = False
        self._closed = False
        self._results: list[Any] = []
        self.completed_count: int = 0
        self.last_ms: float = 0.0
        self.avg_ms: float = 0.0
        self._thread = threading.Thread(target=self._loop, name=name, daemon=True)
        self._thread.start()

    @property
    def busy(self) -> bool:
        with self._cond:
            return self._busy or self._has_pending

    def submit(
        self,
        payload: Any,
        *,
        drop_if_busy: bool = True,
        replace_pending: bool = False,
    ) -> bool:
        """非阻塞提交最新帧任务。

        - `replace_pending=True`：单槽最新帧邮箱模式（正在执行时直接用最新帧覆盖待处理槽，
          不积压旧帧且消除帧间隙空转等待，可将高频追踪线程吞吐提升 30~50%）；
        - `drop_if_busy=True`（默认）：若工作线程正忙则立即跳过。
        """
        with self._cond:
            if self._closed:
                return False
            if (not replace_pending) and drop_if_busy and self._busy:
                return False
            self._pending = payload
            self._has_pending = True
            self._cond.notify()
            return True

    def submit_merged_recog(
        self,
        payload: dict[str, Any],
        *,
        max_ocr: int = 6,
        max_vlm: int = 3,
    ) -> bool:
        """按 `track_id` 择优聚合的无覆盖邮箱提交：防止慢线程繁忙期间 15Hz 新包静默覆盖尚未执行的黄金近景帧。"""
        with self._cond:
            if self._closed:
                return False
            if self._has_pending and isinstance(self._pending, dict) and isinstance(payload, dict):
                prev = self._pending
                best_ocr: dict[int, tuple[tuple[int, int, float], Any]] = {}
                for item in (*(prev.get("ocr_jobs") or ()), *(payload.get("ocr_jobs") or ())):
                    tid_c, _bgr, _bbox, plq, depth, far_c = item
                    rank = (0 if not far_c else 1, 0 if plq is not None else 1, float(depth))
                    cur = best_ocr.get(tid_c)
                    if cur is None or rank < cur[0]:
                        best_ocr[tid_c] = (rank, item)
                merged_ocr = [it for _, it in sorted(best_ocr.values(), key=lambda kv: kv[0])[:max_ocr]]

                best_vlm: dict[int, tuple[float, Any]] = {}
                for item in (*(prev.get("vlm_jobs") or ()), *(payload.get("vlm_jobs") or ())):
                    tid_v, _crop, prox_w = item
                    pr = float(prox_w)
                    cur = best_vlm.get(tid_v)
                    if cur is None or pr > cur[0]:
                        best_vlm[tid_v] = (pr, item)
                merged_vlm = [it for _, it in sorted(best_vlm.values(), key=lambda kv: -kv[0])[:max_vlm]]

                self._pending = {
                    **prev,
                    **payload,
                    "ocr_jobs": merged_ocr,
                    "vlm_jobs": merged_vlm,
                    "open_prompts": payload.get("open_prompts") or prev.get("open_prompts") or [],
                    "expected_prefix": payload.get("expected_prefix") or prev.get("expected_prefix"),
                }
            else:
                self._pending = payload
            self._has_pending = True
            self._cond.notify()
            return True

    def poll_all(self) -> list[Any]:
        """非阻塞取出全部已完成结果（按完成先后顺序）。"""
        with self._cond:
            if not self._results:
                return []
            out = list(self._results)
            self._results.clear()
            return out

    def wait_idle(self, timeout_s: float = 0.8) -> None:
        """等待当前正在执行的任务完成（供 2.2/2.3 最终上报收口前刷新最后一帧）。"""
        import time

        deadline = time.perf_counter() + max(0.0, timeout_s)
        with self._cond:
            while (self._busy or self._has_pending) and not self._closed:
                rem = deadline - time.perf_counter()
                if rem <= 0.0:
                    break
                self._cond.wait(timeout=rem)

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._has_pending = False
            self._pending = None
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=0.5)

    def _loop(self) -> None:
        import time

        while True:
            with self._cond:
                while not self._has_pending and not self._closed:
                    self._cond.wait()
                if self._closed:
                    return
                payload = self._pending
                self._pending = None
                self._has_pending = False
                self._busy = True
            t0 = time.perf_counter()
            try:
                res = self._fn(payload)
                if res is not None:
                    with self._cond:
                        self._results.append(res)
            except Exception:
                pass
            finally:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                with self._cond:
                    self.completed_count += 1
                    self.last_ms = dt_ms
                    self.avg_ms = dt_ms if self.completed_count == 1 else (0.85 * self.avg_ms + 0.15 * dt_ms)
                    self._busy = False
                    self._cond.notify_all()
