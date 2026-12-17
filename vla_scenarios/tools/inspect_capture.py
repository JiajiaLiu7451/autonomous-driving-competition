"""VLA 抓包离线核验器：生成俯视地图、障碍物-区域违停初判表、3D->2D 投影验证图与可选 RapidOCR 试跑。

用法：
  python -m vla_scenarios.tools.inspect_capture                       # 自动核验最新一次抓包
  python -m vla_scenarios.tools.inspect_capture vla_scenarios/captures/<目录>
  python -m vla_scenarios.tools.inspect_capture --ocr                 # 若已装 rapidocr-onnxruntime，顺手离线 OCR 全部截图
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vla_scenarios.config import CAPTURES_DIR, VLAConfig  # noqa: E402
from vla_scenarios.core.control_bridge import obb_corners, obb_overlap  # noqa: E402

VEHICLE_TYPES = {6, 18, 19, 20, 21, 22}
SLOT_TYPE = 30


def _point_in_conv_poly(px: float, py: float, poly: list[tuple[float, float]], eps: float = 1e-4) -> bool:
    """判断点是否在凸四边形内（用于检查车辆四角是否全部落入车位内）。"""
    n = len(poly)
    sign = 0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        cross = (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)
        if abs(cross) <= eps:
            continue
        cur = 1 if cross > 0 else -1
        if sign == 0:
            sign = cur
        elif sign != cur:
            return False
    return True


def _resolve_capture_dir(arg_path: str | None) -> Path:
    if arg_path:
        p = Path(arg_path)
        if p.is_dir():
            return p
        alt = CAPTURES_DIR / arg_path
        if alt.is_dir():
            return alt
        raise FileNotFoundError(f"未找到抓包目录：{arg_path}")
    if not CAPTURES_DIR.is_dir():
        raise FileNotFoundError(f"尚未找到抓包根目录：{CAPTURES_DIR}")
    dirs = sorted([d for d in CAPTURES_DIR.iterdir() if d.is_dir()], key=lambda d: d.stat().st_mtime, reverse=True)
    if not dirs:
        raise FileNotFoundError(f"{CAPTURES_DIR} 下还没有任何抓包记录。")
    return dirs[0]


def _yaw_rad(ori_z_deg: float, cfg: VLAConfig) -> float:
    return math.radians(cfg.yaw_sign * float(ori_z_deg) + cfg.yaw_offset_deg)


def _draw_bev_map(
    out_path: Path,
    buildings: list[dict[str, Any]],
    regions: list[dict[str, Any]],
    obstacles: list[dict[str, Any]],
    ego_pts: list[tuple[float, float, str]],
    cfg: VLAConfig,
) -> None:
    """绘制高可读性 2D 俯视图（建筑、正常/禁停/功能区、车位、车辆 OBB、探针轨迹）。"""
    all_x: list[float] = []
    all_y: list[float] = []

    def _collect(poly: list[tuple[float, float]]) -> None:
        for px, py in poly:
            all_x.append(px)
            all_y.append(py)

    b_polys = []
    for b in buildings:
        poly = obb_corners(b["pos_x"], b["pos_y"], _yaw_rad(b["ori_z"], cfg), b["length"], b["width"])
        b_polys.append((b, poly))
        _collect(poly)

    r_polys = []
    for r in regions:
        poly = obb_corners(r["pos_x"], r["pos_y"], _yaw_rad(r["ori_z"], cfg), r["length"], r["width"])
        r_polys.append((r, poly))
        _collect(poly)

    o_polys = []
    for o in obstacles:
        lw_l = max(0.6, float(o.get("length", 4.5) or 4.5))
        lw_w = max(0.6, float(o.get("width", 1.9) or 1.9))
        poly = obb_corners(o["pos_x"], o["pos_y"], _yaw_rad(o.get("ori_z", 0.0), cfg), lw_l, lw_w)
        o_polys.append((o, poly))
        _collect(poly)

    for ex, ey, _ in ego_pts:
        all_x.append(ex)
        all_y.append(ey)

    if not all_x:
        return

    min_x, max_x = min(all_x) - 6.0, max(all_x) + 6.0
    min_y, max_y = min(all_y) - 6.0, max(all_y) + 6.0
    span_x = max(10.0, max_x - min_x)
    span_y = max(10.0, max_y - min_y)
    canvas_w = 1280
    scale = min((canvas_w - 80) / span_x, 900.0 / span_y)
    canvas_h = int(round(span_y * scale)) + 100
    img = np.full((canvas_h, canvas_w, 3), (246, 248, 250), dtype=np.uint8)

    def _to_px(x: float, y: float) -> tuple[int, int]:
        px = int(round(40 + (x - min_x) * scale))
        py = int(round(canvas_h - 40 - (y - min_y) * scale))
        return px, py

    def _poly_px(poly: list[tuple[float, float]]) -> np.ndarray:
        return np.array([_to_px(x, y) for x, y in poly], dtype=np.int32)

    # 1) Regions
    region_colors = {
        0: ((205, 240, 215), (40, 150, 70), "NORM"),
        1: ((210, 215, 250), (40, 50, 210), "NO_PARK"),
        2: ((248, 228, 200), (190, 110, 30), "FUNC"),
    }
    for r, poly in r_polys:
        rt = r.get("type", 0)
        fill_c, edge_c, tag = region_colors.get(rt, ((225, 225, 225), (100, 100, 100), str(rt)))
        pts = _poly_px(poly)
        cv2.fillPoly(img, [pts], fill_c)
        cv2.polylines(img, [pts], True, edge_c, 2, cv2.LINE_AA)
        cx, cy = _to_px(r["pos_x"], r["pos_y"])
        cv2.putText(img, f"{tag}:{r.get('id','')}", (cx - 35, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.48, edge_c, 1, cv2.LINE_AA)

    # 2) Buildings
    for b, poly in b_polys:
        pts = _poly_px(poly)
        cv2.fillPoly(img, [pts], (185, 195, 205))
        cv2.polylines(img, [pts], True, (60, 70, 85), 2, cv2.LINE_AA)
        cx, cy = _to_px(b["pos_x"], b["pos_y"])
        cv2.putText(img, str(b.get("id", "B")), (cx - 18, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (25, 35, 45), 1, cv2.LINE_AA)

    # 3) Parking slots & obstacles
    for o, poly in o_polys:
        pts = _poly_px(poly)
        ot = int(o.get("type", 0))
        cx, cy = _to_px(o["pos_x"], o["pos_y"])
        if ot == SLOT_TYPE:
            cv2.polylines(img, [pts], True, (180, 140, 20), 2, cv2.LINE_AA)
            cv2.putText(img, f"S{o['id']}", (cx - 12, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140, 105, 10), 1, cv2.LINE_AA)
        elif ot in VEHICLE_TYPES:
            cv2.fillPoly(img, [pts], (95, 165, 245))
            cv2.polylines(img, [pts], True, (25, 65, 175), 2, cv2.LINE_AA)
            cv2.putText(img, f"{o['id']}(t{ot})", (cx - 18, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (15, 25, 70), 1, cv2.LINE_AA)
        else:
            cv2.polylines(img, [pts], True, (120, 120, 120), 1, cv2.LINE_AA)

    # 4) Ego trajectory
    if len(ego_pts) >= 2:
        traj = np.array([_to_px(x, y) for x, y, _ in ego_pts], dtype=np.int32)
        cv2.polylines(img, [traj], False, (10, 130, 115), 2, cv2.LINE_AA)
    for idx, (ex, ey, trig) in enumerate(ego_pts):
        px, py = _to_px(ex, ey)
        color = (0, 0, 230) if trig == "manual" else (10, 140, 120)
        cv2.circle(img, (px, py), 4 if trig != "manual" else 6, color, -1)
        if idx == 0 or trig == "manual":
            cv2.putText(img, f"#{idx+1}:{trig}", (px + 6, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1, cv2.LINE_AA)

    cv2.putText(
        img,
        f"BEV Audit | Bld={len(buildings)} Reg={len(regions)} Obs={len(obstacles)} Snaps={len(ego_pts)} | scale={scale:.1f}px/m",
        (16, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (25, 45, 60),
        2,
        cv2.LINE_AA,
    )
    ok_enc, enc_buf = cv2.imencode(".png", img)
    if ok_enc:
        enc_buf.tofile(str(out_path))


def _audit_geometry_violations(
    regions: list[dict[str, Any]],
    obstacles: list[dict[str, Any]],
    cfg: VLAConfig,
) -> list[dict[str, Any]]:
    """基于 3D OBB 做初版违停几何体检（检查是否占用禁停区或未完全停在车位内）。"""
    restricted = [
        (r, obb_corners(r["pos_x"], r["pos_y"], _yaw_rad(r["ori_z"], cfg), r["length"], r["width"]))
        for r in regions
        if r.get("type") == 1
    ]
    func_zones = [
        (r, obb_corners(r["pos_x"], r["pos_y"], _yaw_rad(r["ori_z"], cfg), r["length"], r["width"]))
        for r in regions
        if r.get("type") == 2
    ]
    slots = [
        (
            o,
            obb_corners(
                o["pos_x"],
                o["pos_y"],
                _yaw_rad(o.get("ori_z", 0.0), cfg),
                float(o.get("length", 5.0) or 5.0) + 0.30,
                float(o.get("width", 2.4) or 2.4) + 0.30,
            ),
        )
        for o in obstacles
        if int(o.get("type", 0)) == SLOT_TYPE
    ]

    results: list[dict[str, Any]] = []
    for o in obstacles:
        ot = int(o.get("type", 0))
        if ot not in VEHICLE_TYPES:
            continue
        opoly = obb_corners(
            o["pos_x"],
            o["pos_y"],
            _yaw_rad(o.get("ori_z", 0.0), cfg),
            max(0.8, float(o.get("length", 4.5) or 4.5)),
            max(0.6, float(o.get("width", 1.9) or 1.9)),
        )
        hit_restricted = [r.get("id", "") for r, rpoly in restricted if obb_overlap(opoly, rpoly)]
        in_func = [r.get("id", "") for r, rpoly in func_zones if obb_overlap(opoly, rpoly)]
        fully_in_slot = [
            s["id"] for s, spoly in slots if all(_point_in_conv_poly(cx, cy, spoly) for cx, cy in opoly)
        ]
        results.append(
            {
                "obs_id": o["id"],
                "type": ot,
                "pos": [round(float(o["pos_x"]), 2), round(float(o["pos_y"]), 2)],
                "size": [round(float(o.get("length", 0)), 2), round(float(o.get("width", 0)), 2)],
                "hit_restricted": hit_restricted,
                "in_function_zone": in_func,
                "fully_in_slot_ids": fully_in_slot,
                "prelim_illegal": bool(hit_restricted) or (bool(slots) and not bool(fully_in_slot)),
            }
        )
    return results


def _run_optional_ocr(capture_dir: Path, records: list[dict[str, Any]]) -> dict[str, Any] | None:
    dst = VLAConfig().ocr_models_dir
    engine_v6 = None
    engine_legacy = None
    try:
        from rapidocr import RapidOCR as RapidOCRV6  # type: ignore

        det_v6 = dst / "PP-OCRv6_det_small.onnx"
        cls_v6 = dst / "ch_ppocr_mobile_v2.0_cls_mobile.onnx"
        rec_v6 = dst / "PP-OCRv6_rec_small.onnx"
        if det_v6.is_file() and cls_v6.is_file() and rec_v6.is_file():
            engine_v6 = RapidOCRV6(
                params={
                    "Det.model_path": str(det_v6),
                    "Cls.model_path": str(cls_v6),
                    "Rec.model_path": str(rec_v6),
                }
            )
        else:
            engine_v6 = RapidOCRV6()
    except ImportError:
        try:
            from rapidocr_onnxruntime import RapidOCR as RapidOCRLegacy  # type: ignore

            det_p = next(dst.glob("*det*.onnx"), None)
            cls_p = next(dst.glob("*cls*.onnx"), None)
            rec_p = next(dst.glob("*rec*.onnx"), None)
            if det_p and cls_p and rec_p:
                engine_legacy = RapidOCRLegacy(det_model_path=str(det_p), cls_model_path=str(cls_p), rec_model_path=str(rec_p))
            else:
                engine_legacy = RapidOCRLegacy()
        except ImportError:
            print("[OCR] 未安装 rapidocr / rapidocr-onnxruntime，跳过离线 OCR 试跑。", flush=True)
            return None

    report: dict[str, list[dict[str, Any]]] = {}
    if len(records) <= 20:
        picked = records
    else:
        manual_idxs = [i for i, r in enumerate(records) if r.get("trigger") in ("init", "manual")]
        spread_idxs = [int(i * (len(records) - 1) / 11) for i in range(12)]
        picked = [records[i] for i in sorted(set(manual_idxs[:10] + spread_idxs))[:20]]

    for rec in picked:
        for cam_id, rel in (rec.get("saved_images") or {}).items():
            img_path = capture_dir / rel
            if not img_path.is_file():
                continue
            arr = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if arr is None:
                continue
            items = []
            if engine_v6 is not None:
                res = engine_v6(arr)
                boxes = res.boxes if res.boxes is not None else []
                txts = res.txts or []
                scores = res.scores or []
                for box, text, score in zip(boxes, txts, scores):
                    items.append(
                        {
                            "text": str(text),
                            "conf": round(float(score), 3),
                            "box": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in box],
                        }
                    )
            else:
                res, _ = engine_legacy(arr)
                for box, text, score in res or []:
                    items.append(
                        {
                            "text": str(text),
                            "conf": round(float(score), 3),
                            "box": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in box],
                        }
                    )
            if items:
                report[rel] = items
                ec = rec.get("ego_calibrated") or {}
                print(
                    f"  [OCR] {rel} (cam={cam_id}, pos=({ec.get('x')},{ec.get('y')}), yaw={ec.get('yaw_deg')}) -> "
                    f"{[(x['text'], x['conf']) for x in items]}",
                    flush=True,
                )
    (capture_dir / "audit_ocr.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def inspect_capture(capture_dir: Path, run_ocr: bool = False) -> int:
    cfg = VLAConfig.from_env()
    static_data = json.loads((capture_dir / "static_data.json").read_text(encoding="utf-8"))
    sensor_meta = json.loads((capture_dir / "sensor_meta.json").read_text(encoding="utf-8")) if (capture_dir / "sensor_meta.json").is_file() else {}
    summary = json.loads((capture_dir / "summary.json").read_text(encoding="utf-8")) if (capture_dir / "summary.json").is_file() else {}

    records: list[dict[str, Any]] = []
    jsonl_path = capture_dir / "frames_log.jsonl"
    if jsonl_path.is_file():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))

    py_static = static_data.get("python_fields") or {}
    ext = py_static.get("vla_extension") or {}
    buildings = ext.get("buildings") or []
    regions = ext.get("regions") or []

    # 聚合最新一帧的 obstacles
    latest_obs: list[dict[str, Any]] = []
    ego_pts: list[tuple[float, float, str]] = []
    for rec in records:
        ec = rec.get("ego_calibrated") or {}
        if "x" in ec and "y" in ec:
            ego_pts.append((float(ec["x"]), float(ec["y"]), str(rec.get("trigger", ""))))
        obs_list = (rec.get("sim_car_msg") or {}).get("obstacles") or []
        if obs_list:
            latest_obs = obs_list

    print("=" * 78)
    print(f"[AUDIT] 抓包目录：{capture_dir}")
    print(f"[AUDIT] 推定题型：{static_data.get('task_guess')} | sub_scene='{summary.get('sub_scene_name', '')}' | 抓拍数={len(records)}")
    print(f"[AUDIT] 航向自检：{summary.get('yaw_self_check')}")
    print("-" * 78)
    print(f"1) 相机列表 ({len(sensor_meta.get('frame_stats') or [])}):")
    cams_info = ((sensor_meta.get("sensor") or {}).get("ego_rgb_cams") or [])
    for ci, st in zip(cams_info, sensor_meta.get("frame_stats") or []):
        print(
            f"   - id={ci.get('id')} shape={st.get('shape')} fov={ci.get('fov')} "
            f"pos={ci.get('position')} ori={ci.get('orientation')} K={ci.get('intrinsic_matrix')}"
        )

    print(f"2) 建筑列表 ({len(buildings)}):")
    for b in buildings:
        print(
            f"   - id={b['id']} name='{b['name']}' pos=({b['pos_x']:.2f},{b['pos_y']:.2f}) "
            f"ori_z={b['ori_z']:.1f}° LxWxH=({b['length']:.1f}x{b['width']:.1f}x{b['height']:.1f})"
        )

    print(f"3) 区域列表 ({len(regions)}):")
    for r in regions:
        print(
            f"   - id={r['id']} type={r['type']} pos=({r['pos_x']:.2f},{r['pos_y']:.2f}) "
            f"ori_z={r['ori_z']:.1f}° LxW=({r['length']:.1f}x{r['width']:.1f})"
        )

    geom_audit = _audit_geometry_violations(regions, latest_obs, cfg)
    print(f"4) 障碍物车辆初判 ({len(geom_audit)} 辆车辆 / 总障碍物 {len(latest_obs)} 个):")
    for g in geom_audit:
        flag = "ILLEGAL" if g["prelim_illegal"] else "ok"
        print(
            f"   - obs_id={g['obs_id']} type={g['type']} pos={g['pos']} size={g['size']} "
            f"hit_no_park={g['hit_restricted']} in_slot={g['fully_in_slot_ids']} in_func={g['in_function_zone']} => {flag}"
        )

    bev_path = capture_dir / "audit_bev_map.png"
    _draw_bev_map(bev_path, buildings, regions, latest_obs, ego_pts, cfg)
    (capture_dir / "audit_geometry.json").write_text(
        json.dumps(geom_audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"5) 已生成俯视核验图：{bev_path}")

    if run_ocr:
        print("6) 离线 RapidOCR 试跑：")
        _run_optional_ocr(capture_dir, records)
    print("=" * 78)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="VLA 抓包离线核验工具")
    parser.add_argument("capture_dir", nargs="?", default=None, help="抓包目录路径（留空则自动检查最新一次抓包）")
    parser.add_argument("--ocr", action="store_true", help="同时用 rapidocr-onnxruntime 离线试跑所有抓拍截图")
    args = parser.parse_args()
    target = _resolve_capture_dir(args.capture_dir)
    return inspect_capture(target, run_ocr=args.ocr)


if __name__ == "__main__":
    raise SystemExit(main())
