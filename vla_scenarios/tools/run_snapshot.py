"""运行结果无损诊断快照导出器（Phase 0 离线评测工具链）。

设计原则：
1. 读取 `task.tracker.tracks` 时加 `task._tracker_lock`，保证与异步视觉/识别线程并发安全。
2. 绝不调用 `merge_duplicate_id_tracks()` 等会修改轨迹状态的方法，保持只读无副作用。
3. 导出足够细粒度的字段（每条轨迹的位置、是否移动 NPC、深度、观测帧数、OCR 主投票/远距投票、
   车身/贴纸颜色、车型、区域归属、2.3 锁定的规则、最终上报名单与运动学红线指标），
   供 `tools/score_run.py` 做精准失分归因。
"""

from __future__ import annotations

import contextlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any


def _serialize_track(trk: Any, tracker: Any) -> dict[str, Any]:
    sid, sc = trk.best_id() if hasattr(trk, "best_id") else (None, 0.0)
    b_col, b_cf = trk.best_body_color() if hasattr(trk, "best_body_color") else ("unknown", 0.0)
    s_col, s_cf = trk.best_sticker_color() if hasattr(trk, "best_sticker_color") else ("unknown", 0.0)
    v_type, v_cf = trk.best_vehicle_type() if hasattr(trk, "best_vehicle_type") else ("unknown", 0.0)

    zone_info: dict[str, Any] = {}
    if hasattr(tracker, "classify_zone_membership"):
        try:
            zone_info = dict(tracker.classify_zone_membership(trk))
        except Exception:
            zone_info = {}

    id_votes = {
        str(k): round(float(v), 4)
        for k, v in (getattr(trk, "id_votes", None) or {}).items()
    }
    far_id_votes = {
        str(k): round(float(v), 4)
        for k, v in (getattr(trk, "far_id_votes", None) or {}).items()
    }

    return {
        "track_id": int(getattr(trk, "track_id", -1)),
        "x": round(float(getattr(trk, "x", 0.0)), 3),
        "y": round(float(getattr(trk, "y", 0.0)), 3),
        "is_moving_npc": bool(getattr(trk, "is_moving_npc", False)),
        "static_confirmed": bool(getattr(trk, "static_confirmed", False)),
        "seen_frames": int(getattr(trk, "seen_frames", 0)),
        "best_depth_m": round(float(getattr(trk, "best_depth_m", 0.0)), 3),
        "has_plaque_hits": int(getattr(trk, "has_plaque_hits", 0)),
        "max_disp": round(float(getattr(trk, "max_disp", 0.0)), 3),
        "vlm_scored_frames": int(getattr(trk, "vlm_scored_frames", 0)),
        "best_id": sid,
        "best_id_score": round(float(sc), 4),
        "id_votes": id_votes,
        "far_id_votes": far_id_votes,
        "body_color": str(b_col),
        "body_color_conf": round(float(b_cf), 4),
        "sticker_color": str(s_col),
        "sticker_color_conf": round(float(s_cf), 4),
        "vehicle_type": str(v_type),
        "vehicle_type_conf": round(float(v_cf), 4),
        "zone": zone_info,
    }


def _serialize_submission(vla_out: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "violating_sticker_ids": [],
        "violations": [],
        "violations_by_rule": {},
        "text_info": None,
    }
    if vla_out is None:
        return out

    parking_res = getattr(vla_out, "parking_result", None)
    if parking_res is not None:
        ids = [str(x) for x in (getattr(parking_res, "violating_sticker_ids", None) or [])]
        out["violating_sticker_ids"] = ids

    fz_res = getattr(vla_out, "function_zone_result", None)
    if fz_res is not None:
        viols = []
        by_rule: dict[str, list[str]] = {}
        for v in getattr(fz_res, "violations", None) or []:
            rc = str(getattr(v, "rule_code", ""))
            sids = [str(x) for x in (getattr(v, "sticker_ids", None) or [])]
            viols.append({"rule_code": rc, "sticker_ids": sids})
            by_rule[rc] = sids
        out["violations"] = viols
        out["violations_by_rule"] = by_rule

    text_info = getattr(vla_out, "text_info", None)
    if text_info is not None:
        out["text_info"] = {
            "ocr_text": str(getattr(text_info, "ocr_text", "") or ""),
            "time_phrase": str(getattr(text_info, "time_phrase", "") or ""),
            "location_phrase": str(getattr(text_info, "location_phrase", "") or ""),
            "action_phrase": str(getattr(text_info, "action_phrase", "") or ""),
        }

    return out


def build_run_snapshot(
    task: Any,
    vla_out: Any,
    *,
    task_kind: str = "",
    sub_scene_name: str = "",
    used_time: float = 0.0,
    max_v_mps: float = 0.0,
    max_abs_a: float = 0.0,
    max_abs_a_raw: float = 0.0,
    max_vec_a: float = 0.0,
    collision: bool = False,
) -> dict[str, Any]:
    """构建只读运行快照字典（绝不修改 `task` 或 `tracker` 内部状态）。"""
    tracker = getattr(task, "tracker", None)
    lock = getattr(task, "_tracker_lock", None)
    ctx = lock if lock is not None else contextlib.nullcontext()

    tracks_data: list[dict[str, Any]] = []
    regions_data: list[dict[str, Any]] = []
    if tracker is not None:
        with ctx:
            for trk in getattr(tracker, "tracks", None) or ():
                tracks_data.append(_serialize_track(trk, tracker))
            for reg in getattr(tracker, "regions", None) or ():
                regions_data.append(
                    {
                        "kind": str(getattr(reg, "kind", "")),
                        "name": str(getattr(reg, "name", "")),
                        "x": round(float(getattr(reg, "x", 0.0)), 3),
                        "y": round(float(getattr(reg, "y", 0.0)), 3),
                        "length": round(float(getattr(reg, "length", 0.0)), 3),
                        "width": round(float(getattr(reg, "width", 0.0)), 3),
                        "yaw": round(float(getattr(reg, "yaw_rad", getattr(reg, "yaw", 0.0))), 4),
                    }
                )

    rules_data: list[dict[str, Any]] = []
    for r in getattr(task, "_rules", None) or ():
        rules_data.append(
            {
                "rule_code": str(getattr(r, "rule_code", "")),
                "raw_text": str(getattr(r, "raw_text", "")),
                "mode": str(getattr(r, "mode", "")),
                "colors": list(getattr(r, "colors", ()) or ()),
                "vehicle_types": list(getattr(r, "vehicle_types", ()) or ()),
                "forbid_unmarked": bool(getattr(r, "forbid_unmarked", False)),
                "color_source": str(getattr(r, "color_source", "any")),
                "clip_prompts": list(getattr(r, "clip_prompts", ()) or ()),
            }
        )

    submission = _serialize_submission(vla_out)
    inferred_kind = str(task_kind or "")
    if not inferred_kind:
        if submission["violations"]:
            inferred_kind = "2.3"
        elif submission["violating_sticker_ids"] or getattr(getattr(vla_out, "parking_result", None), "violating_sticker_ids", None) is not None:
            inferred_kind = "2.2"
        elif submission["text_info"] is not None:
            inferred_kind = "2.1"

    max_v_kmh = float(max_v_mps) * 3.6
    return {
        "schema_version": 1,
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "task_kind": inferred_kind,
        "task_name": str(getattr(task, "TASK_NAME", "") or ""),
        "sub_scene_name": str(sub_scene_name or ""),
        "used_time": round(float(used_time), 3),
        "metrics": {
            "max_speed_mps": round(float(max_v_mps), 3),
            "max_speed_kmh": round(max_v_kmh, 3),
            "max_abs_a": round(float(max_abs_a), 3),
            "max_abs_a_raw": round(float(max_abs_a_raw), 3),
            "max_vec_a": round(float(max_vec_a), 3),
            "overspeed": bool(max_v_kmh > 30.0),
            "over_accel": bool(float(max_abs_a) > 5.0),
            "collision": bool(collision),
        },
        "regions": regions_data,
        "rules": rules_data,
        "submission": submission,
        "tracks": tracks_data,
    }


def dump_run_snapshot(
    path: str | Path,
    task: Any,
    vla_out: Any,
    task_kind: str = "",
    sub_scene_name: str = "",
    used_time: float = 0.0,
    *,
    max_v_mps: float = 0.0,
    max_abs_a: float = 0.0,
    max_abs_a_raw: float = 0.0,
    max_vec_a: float = 0.0,
    collision: bool = False,
) -> Path:
    """将无损诊断快照写入指定 JSON 文件。"""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    snap = build_run_snapshot(
        task,
        vla_out,
        task_kind=task_kind,
        sub_scene_name=sub_scene_name,
        used_time=used_time,
        max_v_mps=max_v_mps,
        max_abs_a=max_abs_a,
        max_abs_a_raw=max_abs_a_raw,
        max_vec_a=max_vec_a,
        collision=collision,
    )
    out_path.write_text(json.dumps(snap, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path
