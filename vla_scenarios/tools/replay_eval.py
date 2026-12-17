"""离线 5Hz 录制回放评测与诊断工具（Phase 0 离线评测工具链）。

用法：
  python -m vla_scenarios.tools.replay_eval <recording_dir> [--gt <gt.json>] [--out <snapshot.json>]

特点：
1. 复用 `tests/replay_captures.py` 经校验的标定与帧读取器（`_load_cams` / `_load_regions_and_buildings` / `_load_records` / `_read_frames`）。
2. 同时支持 2.2 违停区 与 2.3 功能区（启用 `OfflineOpenVocabVLM` / MobileCLIP2-S0）。
3. 先导出 merge 前无损 `tracks` 快照，再执行 `merge_duplicate_id_tracks()` 生成上报列表，
   完整保留分裂重复轨（DUPLICATE >2.5m）诊断能力并贴合真实上报口径。
4. 结果明确标注“5Hz 回放，近似”，以提醒 5Hz 回放与 15Hz+ 实时建轨存在帧率差异。
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from vla_scenarios.config import VLAConfig
from vla_scenarios.core.ocr_engine import OfflineOCREngine
from vla_scenarios.core.open_vocab_vlm import OfflineOpenVocabVLM
from vla_scenarios.core.text_parser import ComplianceRule, normalize_compliance_ocr_text, parse_compliance_rules
from vla_scenarios.core.vision_det import YOLOv8ONNXDetector
from vla_scenarios.core.world_tracker import WorldVehicleTracker
from vla_scenarios.tests.replay_captures import (
    _load_cams,
    _load_records,
    _load_regions_and_buildings,
    _read_frames,
)
from vla_scenarios.tools.run_snapshot import build_run_snapshot
from vla_scenarios.tools.score_run import format_report, load_json, score_snapshot


@dataclass
class _RuleCandidate:
    rule: ComplianceRule
    score: float = 0.0
    hits: int = 0


def _infer_task_kind(static_payload: dict[str, Any], regions: list[Any], override: str | None) -> str:
    if override in ("2.2", "2.3"):
        return override
    if any(getattr(r, "kind", "") == "FUNCTION_ZONE" for r in regions):
        return "2.3"
    if any(getattr(r, "kind", "") in ("RESTRICTED_PARKING", "NORMAL_PARKING") for r in regions):
        return "2.2"
    tk = str(static_payload.get("task_kind") or static_payload.get("task_guess") or "")
    if tk.startswith("2.3"):
        return "2.3"
    return "2.2"


def _infer_sub_scene_name(static_payload: dict[str, Any], records: list[dict[str, Any]]) -> str:
    s = str(static_payload.get("sub_scene_name") or "").strip()
    if s:
        return s
    pf = static_payload.get("python_fields") or {}
    if isinstance(pf, dict):
        subs = pf.get("sub_scenes") or []
        if subs and isinstance(subs[0], dict):
            s = str(subs[0].get("name") or "").strip()
            if s:
                return s
    for rec in records[:5]:
        s = str(rec.get("sub_scene_name") or "").strip()
        if s:
            return s
        msg = rec.get("sim_car_msg") or {}
        if isinstance(msg, dict):
            s = str(((msg.get("scene_status") or {}).get("sub_scene_name")) or "").strip()
            if s:
                return s
    return ""


def _build_submission_22(tracker: WorldVehicleTracker) -> tuple[list[Any], dict[str, Any]]:
    merged = tracker.merge_duplicate_id_tracks()
    violating: list[str] = []
    rows: list[dict[str, Any]] = []
    for trk in merged:
        zone = tracker.classify_zone_membership(trk)
        sid, sc = trk.best_id()
        if zone["illegal_parking"] and sid is not None and sc >= 0.55:
            if sid not in violating:
                violating.append(sid)
        rows.append(
            {
                "track_id": trk.track_id,
                "x": round(trk.x, 2),
                "y": round(trk.y, 2),
                "id": sid,
                "score": round(sc, 2),
                "illegal": bool(zone["illegal_parking"]),
            }
        )
    violating.sort()
    return rows, {
        "violating_sticker_ids": violating,
        "violations": [],
        "violations_by_rule": {},
        "text_info": None,
    }


def _build_submission_23(
    tracker: WorldVehicleTracker,
    rules: list[ComplianceRule],
    regions: list[Any],
) -> tuple[list[Any], dict[str, Any]]:
    merged = tracker.merge_duplicate_id_tracks()
    if hasattr(tracker, "ensure_vlm_for_tracks"):
        tracker.ensure_vlm_for_tracks(merged)

    valid_zone_cars: list[tuple[str, str, str, str, Any]] = []
    rows: list[dict[str, Any]] = []
    for trk in merged:
        zone = tracker.classify_zone_membership(trk)
        sid, sc = trk.best_id()
        b_col, b_cf = trk.best_body_color()
        s_col, s_cf = trk.best_sticker_color()
        vtype, v_cf = trk.best_vehicle_type()
        in_fz = zone["in_function_zone"] or (not regions)
        if in_fz and sid is not None and sc >= 0.55:
            valid_zone_cars.append((sid, b_col, s_col, vtype, trk))
        rows.append(
            {
                "track_id": trk.track_id,
                "x": round(trk.x, 2),
                "y": round(trk.y, 2),
                "id": sid,
                "score": round(sc, 2),
                "body": f"{b_col}({b_cf:.2f})",
                "sticker": f"{s_col}({s_cf:.2f})",
                "type": f"{vtype}({v_cf:.2f})",
                "in_fz": in_fz,
            }
        )

    violations: list[dict[str, Any]] = []
    violations_by_rule: dict[str, list[str]] = {}
    for rule in rules:
        viol_ids: list[str] = []
        for sid, b_col, s_col, vtype, trk in valid_zone_cars:
            col_val = s_col if rule.color_source == "sticker" else b_col
            hit = rule.violates(color=col_val, vehicle_type=vtype)
            if (not hit) and rule.clip_prompts and (not rule.colors) and (not rule.vehicle_types):
                op_sc = max((trk.best_open_prompt_score(p) for p in rule.clip_prompts), default=0.0)
                hit = (op_sc >= 0.65) if rule.mode == "FORBID" else (op_sc < 0.40)
            if hit and sid not in viol_ids:
                viol_ids.append(sid)
        viol_ids.sort()
        violations.append({"rule_code": rule.rule_code, "sticker_ids": viol_ids})
        violations_by_rule[rule.rule_code] = viol_ids

    return rows, {
        "violating_sticker_ids": [],
        "violations": violations,
        "violations_by_rule": violations_by_rule,
        "text_info": None,
    }


def evaluate_recording(
    recording_dir: Path,
    *,
    gt_path: Path | None = None,
    out_snapshot_path: Path | None = None,
    task_override: str | None = None,
    allow_cpu: bool = False,
) -> dict[str, Any]:
    """离线回放完整录制目录并返回快照、合并结果与可选 GT 评分诊断。"""
    cfg = VLAConfig.from_env()
    if allow_cpu:
        cfg.require_gpu = False

    static_payload = json.loads((recording_dir / "static_data.json").read_text(encoding="utf-8"))
    cams = _load_cams(recording_dir)
    _buildings, regions = _load_regions_and_buildings(recording_dir, cfg)
    records = _load_records(recording_dir)
    if not records:
        raise RuntimeError(f"录制目录 {recording_dir} 中未找到有效 frames_log.jsonl 记录。")

    task_kind = _infer_task_kind(static_payload, regions, task_override)
    sub_scene_name = _infer_sub_scene_name(static_payload, records)

    det = YOLOv8ONNXDetector(require_gpu=cfg.require_gpu, cuda_workers=cfg.yolo_cuda_workers)
    ocr = OfflineOCREngine(require_gpu=cfg.require_gpu)
    vlm = OfflineOpenVocabVLM(require_gpu=cfg.require_gpu) if task_kind == "2.3" else None
    tracker = WorldVehicleTracker(det, ocr, regions, vlm=vlm)

    rule_votes: dict[str, dict[str, _RuleCandidate]] = defaultdict(dict)
    max_v_mps = 0.0
    max_abs_a = 0.0
    last_used_t = 0.0

    for idx, rec in enumerate(records):
        frames = _read_frames(recording_dir, rec)
        if not frames:
            continue
        ec = rec.get("ego_calibrated") or {}
        used_t = float(rec.get("used_time") if rec.get("used_time") is not None else idx * 0.2)
        last_used_t = max(last_used_t, used_t)
        max_v_mps = max(max_v_mps, abs(float(ec.get("speed", 0.0) or 0.0)))
        max_abs_a = max(max_abs_a, abs(float(ec.get("accel_lon", 0.0) or 0.0)))

        # 2.3 前期扫描规则牌（只看前向相机）
        if task_kind == "2.3" and used_t <= 25.0:
            for cf in frames:
                cam = cams.get(str(cf.id))
                if cam is not None and cam.role != "front":
                    continue
                _joined, lines, conf, _bbox = ocr.read_signboard(cf.frame)
                if not lines:
                    continue
                norm = normalize_compliance_ocr_text("\n".join(lines))
                for rule in parse_compliance_rules(norm):
                    key = f"{rule.mode}|{','.join(rule.colors)}|{','.join(rule.vehicle_types)}|{int(rule.forbid_unmarked)}"
                    cand = rule_votes[rule.rule_code].get(key)
                    if cand is None:
                        rule_votes[rule.rule_code][key] = _RuleCandidate(rule=rule, score=conf, hits=1)
                    else:
                        cand.score += conf
                        cand.hits += 1
                        if len(rule.raw_text) > len(cand.rule.raw_text):
                            cand.rule = rule

        tracker.process_frames(
            float(ec["x"]),
            float(ec["y"]),
            math.radians(float(ec["yaw_deg"])),
            frames,
            cams,
            int(rec["frame_id"]),
            run_ocr=True,
            classify_attributes=(task_kind == "2.3"),
            ocr_budget=4,
            timestamp=used_t,
        )

    selected_rules: list[ComplianceRule] = []
    if task_kind == "2.3":
        for rc in sorted(rule_votes.keys()):
            best_cand = max(rule_votes[rc].values(), key=lambda c: (c.score, c.hits))
            selected_rules.append(best_cand.rule)

    # 先构建 merge 前无损快照（保留可能 >2.5m 的 DUPLICATE 轨迹），再执行 merge 生成上报列表
    task_shim = SimpleNamespace(
        tracker=tracker,
        _rules=selected_rules,
        TASK_NAME=str(static_payload.get("task_guess") or task_kind),
    )
    snapshot = build_run_snapshot(
        task_shim,
        None,
        task_kind=task_kind,
        sub_scene_name=sub_scene_name,
        used_time=last_used_t,
        max_v_mps=max_v_mps,
        max_abs_a=max_abs_a,
    )

    if task_kind == "2.2":
        merged_rows, submission = _build_submission_22(tracker)
    else:
        merged_rows, submission = _build_submission_23(tracker, selected_rules, regions)
    snapshot["submission"] = submission

    if out_snapshot_path is not None:
        out_snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        out_snapshot_path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")

    if gt_path is None and sub_scene_name:
        cand = Path("vla_scenarios") / "gt" / f"{sub_scene_name}.json"
        if cand.is_file():
            gt_path = cand

    diag = score_snapshot(snapshot, load_json(gt_path)) if (gt_path is not None and gt_path.is_file()) else None
    return {
        "task_kind": task_kind,
        "sub_scene_name": sub_scene_name,
        "frames_replayed": len(records),
        "elapsed_s": round(last_used_t, 2),
        "rules": selected_rules,
        "merged_rows": merged_rows,
        "snapshot": snapshot,
        "diag": diag,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="5Hz 录制目录离线回放评测与失分归因（5Hz 回放，近似）")
    parser.add_argument("recording_dir", type=Path, help="录制或抓拍目录（含 static_data.json / sensor_meta.json / frames_log.jsonl）")
    parser.add_argument("--gt", type=Path, default=None, help="真值 GT JSON 路径（未指定时按 sub_scene_name 自动查找）")
    parser.add_argument("--out", type=Path, default=None, help="可选：保存导出的诊断快照 JSON 路径")
    parser.add_argument("--task", choices=["2.2", "2.3"], default=None, help="可选：强制指定任务类型")
    parser.add_argument("--allow-cpu", action="store_true", help="显式允许无 GPU 时降级至 CPU 回放")
    args = parser.parse_args(argv)

    res = evaluate_recording(
        args.recording_dir,
        gt_path=args.gt,
        out_snapshot_path=args.out,
        task_override=args.task,
        allow_cpu=args.allow_cpu,
    )

    print("=" * 72)
    print(
        f"[REPLAY EVAL | 5Hz 回放，近似] task={res['task_kind']} sub='{res['sub_scene_name']}' "
        f"frames={res['frames_replayed']} t={res['elapsed_s']:.2f}s "
        f"raw_tracks={len(res['snapshot']['tracks'])} merged={len(res['merged_rows'])}"
    )
    if res["rules"]:
        for r in res["rules"]:
            print(f"  [RULE {r.rule_code}] {r.raw_text} -> mode={r.mode} colors={r.colors} types={r.vehicle_types}")
    for row in res["merged_rows"]:
        print(f"  {row}")
    print(f"  [SUBMISSION] {res['snapshot']['submission']}")
    print("=" * 72)

    if res["diag"] is not None:
        print(format_report(res["diag"], approx_note="5Hz 回放，近似"))
    else:
        print("[REPLAY EVAL] 未找到 GT JSON，仅输出离线跟踪与上报摘要（可通过 --gt <path> 启用打分归因）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
