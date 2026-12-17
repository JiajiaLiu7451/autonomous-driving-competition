"""真实平台抓包端到端离线回放验收脚本（零平台启动，直接验证三类真实场景的 OCR / YOLO / 颜色 / 车型 / 违停精度）。

用法：
  python -m vla_scenarios.tests.replay_captures
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vla_scenarios.config import CAPTURES_DIR, VLAConfig  # noqa: E402
from vla_scenarios.core.camera_proj import CameraCalibration  # noqa: E402
from vla_scenarios.core.control_bridge import StaticBox2D  # noqa: E402
from vla_scenarios.core.ocr_engine import OfflineOCREngine  # noqa: E402
from vla_scenarios.core.text_parser import parse_compliance_rules, parse_navigation_text  # noqa: E402
from vla_scenarios.core.vision_det import YOLOv8ONNXDetector  # noqa: E402
from vla_scenarios.core.world_tracker import WorldVehicleTracker  # noqa: E402


@dataclass
class _MockCamFrame:
    id: str
    frame: np.ndarray


def _load_cams(capture_dir: Path) -> dict[str, CameraCalibration]:
    meta = json.loads((capture_dir / "sensor_meta.json").read_text(encoding="utf-8"))
    out: dict[str, CameraCalibration] = {}
    for c in (meta.get("sensor") or {}).get("ego_rgb_cams") or []:
        cid = str(c["id"])
        k = c["intrinsic_matrix"]
        oz = float(c["orientation"]["ori_z"])
        ang = oz % 360.0
        role = "front" if (ang < 45 or ang >= 315) else ("right" if ang < 135 else ("rear" if ang < 225 else "left"))
        out[cid] = CameraCalibration(
            cam_id=cid,
            role=role,
            width=int(c["image_width"]),
            height=int(c["image_height"]),
            fx=float(k[0]),
            fy=float(k[4]),
            cx=float(k[2]),
            cy=float(k[5]),
            pos_x=float(c["position"]["x"]),
            pos_y=float(c["position"]["y"]),
            pos_z=float(c["position"]["z"]),
            ori_z_deg=oz,
            fov=float(c.get("fov", 120.0)),
        )
    return out


def _load_regions_and_buildings(capture_dir: Path, cfg: VLAConfig) -> tuple[list[StaticBox2D], list[StaticBox2D]]:
    st = json.loads((capture_dir / "static_data.json").read_text(encoding="utf-8"))
    ext = (st.get("python_fields") or {}).get("vla_extension") or {}
    r_names = {0: "NORMAL_PARKING", 1: "RESTRICTED_PARKING", 2: "FUNCTION_ZONE"}
    buildings = [
        StaticBox2D(
            id=str(b["id"]),
            name=str(b["name"]),
            kind="BUILDING",
            x=float(b["pos_x"]),
            y=float(b["pos_y"]),
            z=float(b.get("pos_z", 0.0)),
            yaw_rad=math.radians(cfg.yaw_sign * float(b.get("ori_z", 0.0))),
            length=float(b["length"]),
            width=float(b["width"]),
            height=float(b.get("height", 0.0)),
        )
        for b in (ext.get("buildings") or [])
    ]
    regions = [
        StaticBox2D(
            id=str(r["id"]),
            name=r_names.get(int(r["type"]), str(r["type"])),
            kind=r_names.get(int(r["type"]), str(r["type"])),
            x=float(r["pos_x"]),
            y=float(r["pos_y"]),
            z=float(r.get("pos_z", 0.0)),
            yaw_rad=math.radians(cfg.yaw_sign * float(r.get("ori_z", 0.0))),
            length=float(r["length"]),
            width=float(r["width"]),
        )
        for r in (ext.get("regions") or [])
    ]
    return buildings, regions


def _load_records(capture_dir: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in (capture_dir / "frames_log.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _read_frames(capture_dir: Path, rec: dict[str, Any]) -> list[_MockCamFrame]:
    out = []
    for cid, rel in (rec.get("saved_images") or {}).items():
        p = capture_dir / rel
        if not p.is_file():
            continue
        arr = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
        if arr is not None:
            out.append(_MockCamFrame(id=str(cid), frame=arr))
    return out


def replay_all() -> int:
    cfg = VLAConfig.from_env()
    ocr = OfflineOCREngine(cfg.ocr_models_dir)
    det = YOLOv8ONNXDetector(cfg.det_model_path)
    assert det.available, f"YOLOv8n ONNX 未加载：{cfg.det_model_path}"

    cap_dirs = sorted(
        d for d in CAPTURES_DIR.iterdir()
        if d.is_dir() and (d / "images").is_dir() and any((d / "images").glob("*.png"))
    )
    print(f"[REPLAY] 发现 {len(cap_dirs)} 组带图真实抓包，开始全链路离线回放验证...")

    for d in cap_dirs:
        st = json.loads((d / "static_data.json").read_text(encoding="utf-8"))
        guess = st.get("task_guess", "")
        cams = _load_cams(d)
        buildings, regions = _load_regions_and_buildings(d, cfg)
        recs = _load_records(d)
        print("\n" + "=" * 78)
        print(f"[REPLAY] {d.name} | 题型={guess} | 抓拍组数={len(recs)}")

        if guess == "2.1_nav_park":
            bnames = [b.name for b in buildings]
            hits = []
            for rec in recs[:12]:
                for cf in _read_frames(d, rec):
                    if cams[cf.id].role not in ("front", "rear"):
                        continue
                    joined, lines, conf, _ = ocr.read_signboard(cf.frame, try_flip=False, min_board_area=1200)
                    if joined and conf >= 0.72:
                        parsed = parse_navigation_text(joined, building_names=bnames)
                        if parsed and parsed.location_phrase:
                            hits.append((rec["frame_id"], cf.id, round(conf, 3), parsed))
            print(f"  [2.1 读牌命中数] {len(hits)}")
            for fid, cid, conf, p in hits[:5]:
                print(
                    f"    f={fid} cam={cid} conf={conf} -> ocr='{p.ocr_text}' | time='{p.time_phrase}' "
                    f"| loc='{p.location_phrase}' | act='{p.action_phrase}' | kind={p.task_kind}"
                )
            continue

        # 2.2 / 2.3 回放完整 WorldVehicleTracker
        tracker = WorldVehicleTracker(det, ocr, regions, yaw_sign=cfg.yaw_sign)
        rules_found = []
        for idx, rec in enumerate(recs):
            ec = rec["ego_calibrated"]
            frames = _read_frames(d, rec)
            if guess == "2.3_function_zone" and not rules_found:
                for cf in frames:
                    if cams[cf.id].role == "front":
                        _, lines, conf, b_box = ocr.read_signboard(cf.frame, try_flip=True, min_board_area=1200)
                        if not lines or conf < 0.75:
                            continue
                        if b_box is not None and (b_box[1] <= 3 or b_box[0] <= 3 or b_box[2] >= cams[cf.id].width - 3):
                            continue
                        rs = parse_compliance_rules("\n".join(lines))
                        if rs:
                            nums = [int("".join(ch for ch in r.rule_code if ch.isdigit()) or "1") for r in rs]
                            if max(nums) > len(rs) or 1 not in nums:
                                continue
                            rules_found = rs
                            print(f"  [2.3 规则牌锁定] f={rec['frame_id']} conf={conf:.3f} -> {[(r.rule_code, r.raw_text, r.mode, r.colors, r.vehicle_types) for r in rs]}")
                            break
            tracker.process_frames(
                float(ec["x"]),
                float(ec["y"]),
                math.radians(float(ec["yaw_deg"])),
                frames,
                cams,
                int(rec["frame_id"]),
                run_ocr=True,
                classify_attributes=(guess == "2.3_function_zone"),
                ocr_budget=4,
            )

        merged = tracker.merge_duplicate_id_tracks()
        npcs = [t for t in tracker.tracks if t.is_moving_npc]
        print(f"  [追踪汇总] 合并后静态车={len(merged)} | 识别出移动干扰NPC={len(npcs)} | 静物水马/锥桶={len(tracker.hazards)}")
        for trk in merged:
            sid, sc = trk.best_id()
            bcol, bcf = trk.best_body_color()
            vt, vcf = trk.best_vehicle_type()
            zm = tracker.classify_zone_membership(trk)
            print(
                f"    track#{trk.track_id:02d} pos=({trk.x:5.1f},{trk.y:5.1f}) seen={trk.seen_frames:2d} plaque={trk.has_plaque_hits:2d} "
                f"id={str(sid):5s}(sc={sc:.2f}) body={bcol:7s}({bcf:.2f}) type={vt:9s}({vcf:.2f}) "
                f"zone=(no={zm['in_restricted']},norm={zm['in_normal']},fz={zm['in_function_zone']},illegal={zm['illegal_parking']})"
            )
        if guess == "2.3_function_zone" and rules_found:
            for r in rules_found:
                vids = sorted(
                    {
                        trk.best_id()[0]
                        for trk in merged
                        if trk.best_id()[0]
                        and trk.best_id()[1] >= 0.65
                        and tracker.classify_zone_membership(trk)["in_function_zone"]
                        and r.violates(
                            color=(trk.best_sticker_color()[0] if r.color_source == "sticker" else trk.best_body_color()[0]),
                            vehicle_type=trk.best_vehicle_type()[0],
                        )
                    }
                )
                print(f"  [2.3 规则预测] {r.rule_code} ({r.raw_text}) => {vids}")
    return 0


if __name__ == "__main__":
    raise SystemExit(replay_all())
