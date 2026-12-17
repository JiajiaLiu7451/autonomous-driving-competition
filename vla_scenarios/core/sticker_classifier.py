"""全泛化车辆颜色与车型外观分类器（抗蓝色功能区地板反光 + 兼容车身色与独立贴纸色两种模式）。

设计亮点：
1. 动态采样画面空地背景色（如 2.3 的淡蓝紫功能区地板、2.2 的黄黑禁停格），剔除地板、车窗黑影、轮胎、
   白色编号字与黄色车顶牌像素，仅对核心车身漆面做 HSV + CIE-Lab 双空间颜色分类；
2. 同时支持「独立彩色贴纸模式」（`source="sticker"`：从车体分离高饱和异色补丁）与「车身颜色模式」（`source="body"`）；
3. 车型分类融合 YOLOv8n COCO 类别 + 针孔 3D 实际宽高尺寸先验（区分 `tricycle` / `car` / `truck` / `bus` / `motorcycle`）。
"""

from __future__ import annotations

import cv2
import numpy as np

from .camera_proj import CameraCalibration, estimate_bbox_3d_size


# 规范颜色 HSV + 亮度判别表（兼容日光下金属漆与亚光漆）
def _classify_hsv_pixels(h_arr: np.ndarray, s_arr: np.ndarray, v_arr: np.ndarray) -> tuple[str, float]:
    """对已过滤完背景/车窗/白字/黄牌的核心像素数组执行投票颜色分类。"""
    n = int(h_arr.size)
    if n < 25:
        return "unknown", 0.0

    votes: dict[str, int] = {
        "red": 0,
        "orange": 0,
        "yellow": 0,
        "green": 0,
        "cyan": 0,
        "blue": 0,
        "purple": 0,
        "white": 0,
        "black": 0,
        "gray": 0,
        "brown": 0,
    }

    # 无彩色（黑/灰/白）
    achrom = s_arr < 42
    votes["black"] = int(np.sum(achrom & (v_arr < 68)))
    votes["gray"] = int(np.sum(achrom & (v_arr >= 68) & (v_arr < 185)))
    votes["white"] = int(np.sum(achrom & (v_arr >= 185)))

    # 彩色像素（OpenCV H 范围 0..179）
    chrom = (s_arr >= 42) & (v_arr >= 48)
    hc = h_arr[chrom]
    sc = s_arr[chrom]
    vc = v_arr[chrom]
    if hc.size > 0:
        # 鲜红漆面：高饱和亮红 (V>=120) 或深红 (H>=166)；低亮度暖褐/金铜 (H<=26, V<135) 统一归 brown 避免拆分置信度
        votes["red"] = int(np.sum((((hc <= 7) & (vc >= 120)) | (hc >= 166)) & (sc >= 75)))
        warm_brown = ((hc <= 26) & (vc < 135)) | ((hc > 7) & (hc <= 26) & ((vc < 145) | (sc < 115)))
        votes["brown"] = int(np.sum(warm_brown & (sc >= 45)))
        votes["orange"] = int(np.sum((hc > 7) & (hc <= 20) & (vc >= 145) & (sc >= 115)))
        votes["yellow"] = int(np.sum((hc > 20) & (hc <= 35) & (vc >= 125) & (sc >= 95)))
        votes["green"] = int(np.sum((hc > 35) & (hc <= 88) & (sc >= 42) & (vc >= 45)))
        votes["cyan"] = int(np.sum((hc > 88) & (hc <= 99) & (sc >= 65) & (vc >= 95)))
        # 真实日光蓝色车漆（亮钴蓝/宝蓝 V>=102, S>=85）；严格剔除深蓝车窗反光与蓝地板阴影 (V<102)
        votes["blue"] = int(np.sum((hc > 99) & (hc <= 132) & (sc >= 85) & (vc >= 102)))
        votes["purple"] = int(np.sum((hc > 132) & (hc < 166) & (sc >= 60) & (vc >= 85)))

    # 若高饱和彩色像素占比 >= 28%，优先在彩色里选主色（避免阴影/玻璃反光把蓝色/红色车误判为灰/黑）
    chrom_keys = ("red", "orange", "yellow", "green", "cyan", "blue", "purple", "brown")
    chrom_total = sum(votes[k] for k in chrom_keys)
    if chrom_total >= max(20, int(0.28 * n)):
        best_c = max(chrom_keys, key=lambda k: votes[k])
        return best_c, votes[best_c] / float(max(1, chrom_total))

    best_any = max(votes, key=lambda k: votes[k])
    return best_any, votes[best_any] / float(n)


def classify_vehicle_body_color(
    bgr: np.ndarray,
    bbox: tuple[int, int, int, int],
    *,
    plaque_box: tuple[int, int, int, int] | None = None,
) -> tuple[str, float]:
    """提取车辆核心漆面并分类颜色，严格剔除车顶黄牌、蓝色功能区地板反光、深色车窗与轮胎。"""
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    if bw < 14 or bh < 14:
        return "unknown", 0.0

    # 覆盖车辆受光车顶、机盖与侧门核心区域（缩进边框避免把车外亮蓝功能区地板卷入）
    cx1 = max(0, int(x1 + bw * 0.16))
    cx2 = min(w, int(x2 - bw * 0.16))
    cy1 = max(0, int(y1 + bh * 0.14))
    cy2 = min(h, int(y2 - bh * 0.20))
    if cx2 - cx1 < 8 or cy2 - cy1 < 6:
        return "unknown", 0.0

    crop = bgr[cy1:cy2, cx1:cx2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # 排除暗阴影/轮胎 (V<48)、高亮白字贴纸 (S<34 & V>205)、以及深蓝车窗反光/蓝地板阴影 (H∈[88,136] & V<102)
    dark_blue_glass = (H >= 88) & (H <= 136) & (V < 102)
    valid = (V >= 48) & ~((S < 34) & (V > 205)) & ~dark_blue_glass

    # 若车顶黄牌落入此区域，外扩 6px 显式挖空（含黑边）
    if plaque_box is not None:
        px1 = max(0, plaque_box[0] - cx1 - 6)
        py1 = max(0, plaque_box[1] - cy1 - 6)
        px2 = min(cx2 - cx1, plaque_box[2] - cx1 + 6)
        py2 = min(cy2 - cy1, plaque_box[3] - cy1 + 6)
        if px2 > px1 and py2 > py1:
            valid[py1:py2, px1:px2] = False

    # 动态采样车底下方一条地板颜色（兼容高饱和亮蓝/绿/红等任意彩色功能区地板，移除 S<=155 上限！）
    fy1, fy2 = min(h - 1, y2 + 2), min(h, y2 + max(6, int(bh * 0.12)))
    if fy2 > fy1 + 2:
        floor_strip = bgr[fy1:fy2, cx1:cx2]
        if floor_strip.size > 0:
            fhsv = cv2.cvtColor(floor_strip, cv2.COLOR_BGR2HSV)
            f_med = np.median(fhsv.reshape(-1, 3), axis=0)
            if f_med[1] >= 35 and f_med[2] >= 65:
                dh = np.minimum(np.abs(H.astype(np.int16) - int(f_med[0])), 180 - np.abs(H.astype(np.int16) - int(f_med[0])))
                ds = np.abs(S.astype(np.int16) - int(f_med[1]))
                dv = np.abs(V.astype(np.int16) - int(f_med[2]))
                floor_like = (dh <= 10) & (ds <= 45) & (dv <= 52)
                # 自色保护：若车辆中心核心区域本身高占比 (>=52%) 命中该颜色，说明车身漆面本身与地板同色（如蓝车停在蓝地上），仅挖除边缘背景！
                ch_c, cw_c = H.shape
                cy_a, cy_b = int(ch_c * 0.22), max(int(ch_c * 0.22) + 1, int(ch_c * 0.72))
                cx_a, cx_b = int(cw_c * 0.22), max(int(cw_c * 0.22) + 1, int(cw_c * 0.78))
                core_valid = valid[cy_a:cy_b, cx_a:cx_b]
                core_valid_n = int(np.sum(core_valid))
                core_floor_ratio = (
                    float(np.sum(floor_like[cy_a:cy_b, cx_a:cx_b] & core_valid)) / float(core_valid_n)
                    if core_valid_n >= 16
                    else 0.0
                )
                if core_floor_ratio < 0.52:
                    valid &= ~floor_like
                else:
                    border_mask = np.ones_like(floor_like, dtype=bool)
                    border_mask[cy_a:cy_b, cx_a:cx_b] = False
                    valid &= ~(floor_like & border_mask)

    return _classify_hsv_pixels(H[valid], S[valid], V[valid])


def classify_sticker_patch_color(
    bgr: np.ndarray,
    bbox: tuple[int, int, int, int],
    *,
    plaque_box: tuple[int, int, int, int] | None = None,
) -> tuple[str, float]:
    """若正式赛规则明确要求识别“独立彩色贴纸/标识”（而非车身色），分离与车身主色不同的高饱和色块。"""
    body_color, _ = classify_vehicle_body_color(bgr, bbox, plaque_box=plaque_box)
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    if bw < 20 or bh < 20:
        return body_color, 0.3

    cx1, cx2 = max(0, int(x1 + bw * 0.10)), min(w, int(x2 - bw * 0.10))
    cy1, cy2 = max(0, int(y1 + bh * 0.18)), min(h, int(y2 - bh * 0.18))
    crop = bgr[cy1:cy2, cx1:cx2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # 寻找高饱和彩色连通域（排除车顶黄牌与脚下彩色功能区地板背景）
    sat_mask = ((S >= 110) & (V >= 70)).astype(np.uint8) * 255
    fy1, fy2 = min(h - 1, y2 + 2), min(h, y2 + max(6, int(bh * 0.12)))
    if fy2 > fy1 + 2:
        floor_strip = bgr[fy1:fy2, cx1:cx2]
        if floor_strip.size > 0:
            fhsv = cv2.cvtColor(floor_strip, cv2.COLOR_BGR2HSV)
            f_med = np.median(fhsv.reshape(-1, 3), axis=0)
            if f_med[1] >= 35 and f_med[2] >= 65:
                dh = np.minimum(np.abs(H.astype(np.int16) - int(f_med[0])), 180 - np.abs(H.astype(np.int16) - int(f_med[0])))
                ds = np.abs(S.astype(np.int16) - int(f_med[1]))
                dv = np.abs(V.astype(np.int16) - int(f_med[2]))
                sat_mask[(dh <= 10) & (ds <= 45) & (dv <= 52)] = 0
    if plaque_box is not None:
        px1 = max(0, plaque_box[0] - cx1 - 3)
        py1 = max(0, plaque_box[1] - cy1 - 3)
        px2 = min(cx2 - cx1, plaque_box[2] - cx1 + 3)
        py2 = min(cy2 - cy1, plaque_box[3] - cy1 + 3)
        if px2 > px1 and py2 > py1:
            sat_mask[py1:py2, px1:px2] = 0

    contours, _ = cv2.findContours(sat_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    roi_area = max(1, (cx2 - cx1) * (cy2 - cy1))
    best_patch = ("none", 0.0)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        # 独立贴纸通常占车身投影面积 0.8% ~ 18%
        if not (0.008 * roi_area <= area <= 0.18 * roi_area):
            continue
        cmask = np.zeros_like(sat_mask)
        cv2.drawContours(cmask, [cnt], -1, 255, -1)
        col, conf = _classify_hsv_pixels(H[cmask > 0], S[cmask > 0], V[cmask > 0])
        if col not in ("unknown", "black", "gray", "white") and col != body_color and conf > best_patch[1]:
            best_patch = (col, conf)

    # 若未发现异色小贴纸，则回退为车身主色（兼容把车身当色标的场景）
    if best_patch[0] == "none":
        return body_color, 0.45
    return best_patch


def classify_vehicle_type(
    yolo_cls: str,
    yolo_conf: float,
    bbox: tuple[int, int, int, int],
    cam: CameraCalibration,
    *,
    bgr: np.ndarray | None = None,
) -> tuple[str, float]:
    """融合 YOLO 类别、针孔 3D 物理尺寸与三轮车蓬顶几何特征判定车型。

    返回规范车型名：`car` / `tricycle` / `truck` / `bus` / `motorcycle` / `bicycle`。
    """
    est = estimate_bbox_3d_size(bbox[0], bbox[1], bbox[2], bbox[3], cam)
    bw = max(1.0, float(bbox[2] - bbox[0]))
    bh = max(1.0, float(bbox[3] - bbox[1]))
    hw_ratio = bh / bw

    # 1) 强信号：YOLO 检出 motorcycle / bicycle，且 3D 高度 >= 1.40m（带蓬机动三轮车显著高于普通摩托）
    if yolo_cls in ("motorcycle", "bicycle"):
        if est is not None and est[2] >= 1.40:
            return "tricycle", max(0.80, yolo_conf)
        return yolo_cls, yolo_conf

    # 2) 机动带蓬三轮车（如三轮货/客车）：COCO YOLOv8n 在正/侧/后视角常将其判为 truck 或 bus，
    #    但真实大货车/大巴高度 >2.55m 或车长 >4.2m；机动三轮车 3D 尺寸稳定落在 h∈[1.55, 2.40]m 且 w<=3.60m！
    if est is not None:
        depth, w_m, h_m = est
        if 1.0 <= depth <= 22.0:
            if yolo_cls in ("truck", "bus") and w_m <= 3.85 and 1.50 <= h_m <= 2.55:
                return "tricycle", max(0.82, yolo_conf)
            if yolo_cls == "car" and h_m >= 1.85 and w_m <= 1.85 and hw_ratio >= 0.90:
                return "tricycle", 0.72

    if yolo_cls in ("car", "truck", "bus"):
        return yolo_cls, yolo_conf
    return "car", 0.50
