"""VLA 自动化评测套件：历史随机化审计、离线多帧视觉真值提取、接触表可视化与守护进程连续实测。

核心模式：
  1. `--init-baseline`:
     审计 `vla_scenarios/logs/*.log` 证明随机化特性并整理历史基线；
     对已有抓拍目录（如 `captures/scene22_img_*`、`captures/scene23_img_*`）执行离线回放、
     多帧视角高精度 OCR/VLM 真值提取、渲染 `bev_overview.png` + `vehicles_contact_sheet.jpg`、
     输出逐车失败归因，并生成 `vla_scenarios/logs/auto_eval_report.md/.json`。
  2. `--analyze <recording_dir> [--snapshot <snap.json>] [--score <float>]`:
     对单次 `--record` 录制或历史抓拍目录生成 `auto_gt.json`、`auto_diag.json` 与两张可视化诊断图。
     若提供 `--snapshot`，直接读取实车快照（~2s 完成，不重复跑全片 YOLO）。
  3. `--record-score <scene_or_run_id> <score> [--screenshot <path>] [--note <text>]`:
     将平台弹窗分数登记到 `vla_scenarios/logs/platform_scores.json` 并刷新总览报告。
  4. `--daemon [--max-runs N] [--task {2.1,2.2,2.3}]`:
     连续监听守护模式：自动拉起 `python -m vla_scenarios.main --record`，
     每完成一轮网页仿真后自动执行单轮快速分析并刷新汇总看板，随后立即重新挂起监听下一关。
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import subprocess
import sys
from collections import Counter, OrderedDict, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from vla_scenarios.config import CAPTURES_DIR, PACKAGE_ROOT, VLAConfig
from vla_scenarios.core.camera_proj import world_to_pixel
from vla_scenarios.core.ocr_engine import OfflineOCREngine
from vla_scenarios.core.open_vocab_vlm import OfflineOpenVocabVLM
from vla_scenarios.core.text_parser import ComplianceRule
from vla_scenarios.tests.replay_captures import (
    _load_cams,
    _load_records,
    _load_regions_and_buildings,
)
from vla_scenarios.tools.replay_eval import evaluate_recording
from vla_scenarios.tools.score_run import format_report, load_json, score_snapshot


ROOT_DIR = PACKAGE_ROOT
LOGS_DIR = PACKAGE_ROOT / "logs"
RECORDINGS_DIR = PACKAGE_ROOT / "recordings"
PLATFORM_SCORES_PATH = LOGS_DIR / "platform_scores.json"
DASHBOARD_MD_PATH = LOGS_DIR / "auto_eval_report.md"
DASHBOARD_JSON_PATH = LOGS_DIR / "auto_eval_report.json"


def _dist2d(x1: float, y1: float, x2: float, y2: float) -> float:
    return math.hypot(float(x1) - float(x2), float(y1) - float(y2))


def _point_in_local_box(wx: float, wy: float, box: Any, pad: float = 0.0) -> bool:
    dx = float(wx) - float(box.x)
    dy = float(wy) - float(box.y)
    yaw_v = float(getattr(box, "yaw_rad", getattr(box, "yaw", 0.0)))
    c = math.cos(-yaw_v)
    s = math.sin(-yaw_v)
    lx = dx * c - dy * s
    ly = dx * s + dy * c
    return abs(lx) <= float(box.length) * 0.5 + pad and abs(ly) <= float(box.width) * 0.5 + pad


def _fallback_zone_for_point(wx: float, wy: float, regions: list[Any]) -> dict[str, Any]:
    in_res = any(_point_in_local_box(wx, wy, r, pad=0.45) for r in regions if r.kind == "RESTRICTED_PARKING")
    in_norm = any(_point_in_local_box(wx, wy, r, pad=1.65) for r in regions if r.kind == "NORMAL_PARKING")
    in_func = any(_point_in_local_box(wx, wy, r, pad=1.00) for r in regions if r.kind == "FUNCTION_ZONE")
    near_norm = any(_point_in_local_box(wx, wy, r, pad=2.20) for r in regions if r.kind == "NORMAL_PARKING")
    outside_norm = any(r.kind == "NORMAL_PARKING" for r in regions) and (not near_norm) and (not in_func)
    return {
        "in_restricted": in_res,
        "in_normal": in_norm,
        "in_function_zone": in_func,
        "is_straddling": False,
        "illegal_parking": in_res or outside_norm,
    }


def _imdecode_unicode(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    buf = np.fromfile(str(path), dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _imencode_unicode(path: Path, img: np.ndarray, *, jpeg_quality: int = 90) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    else:
        ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError(f"图像编码失败: {path}")
    buf.tofile(str(path))
    return path


# ==============================================================================
# 1. 历史日志解析与随机化审计 (Step 1)
# ==============================================================================
_RE_CONN = re.compile(r"\[VLA MAIN\]\s+已连接 VLA 场景\s*\|\s*任务=([\d.]+).*?buildings=(\d+)\s*\|\s*regions=(\d+)")
_RE_BLD = re.compile(r"\[STATIC BLD\]\s+id=(\S+)\s+name='([^']+)'\s+pos=\(([^,]+),([^)]+)\)\s+L=([\d.]+)\s+W=([\d.]+)")
_RE_REG = re.compile(r"\[STATIC REG\]\s+id=(\S+)\s+kind=(\S+)\s+pos=\(([^,]+),([^)]+)\)\s+L=([\d.]+)\s+W=([\d.]+)")
_RE_21_OCR = re.compile(r"\[2\.1 OCR LOCK\]\s+t=([\d.]+)s\s*\|\s*kind=(\S+)\s*\|\s*bld=([^|]+?)\s*\|\s*unit=([^|]+?)\s*\|\s*ocr='([^']*)'")
_RE_21_ARR = re.compile(r"\[2\.1 ARRIVED(?:-SLOT)?\]\s+t=([\d.]+)s(.*)")
_RE_21_ERR = re.compile(r"goal_err=([\d.]+)m")
_RE_23_LOCK = re.compile(r"\[2\.3 RULES LOCKED\]\s+t=([\d.]+)s\s*\|\s*(\[.*\])")
_RE_23_RULE_OUT = re.compile(r"\[RULE (R\d+)\]\s+'([^']*)'\s*=>\s*(\[.*?\])")
_RE_22_SUB = re.compile(r"\[2\.2 SUBMIT\]\s+violating_sticker_ids\s*=\s*(\[.*?\])")
_RE_TRACK_LINE = re.compile(r"^\s*track#(\d+)\s+pos=\(([^,]+),([^)]+)\)\s+id=([^\s(]+)\(sc=([\d.]+)\)(.*)$")
_RE_SUBMIT_T = re.compile(r"\[VLA SUBMIT\]\s+t=([\d.]+)s")
_RE_DONE = re.compile(
    r"\[VLA DONE\]\s+总帧数=(\d+)\s*\|\s*峰值速度=([\d.]+)\s*km/h.*?峰值\|a\|=([\d.]+)\s*m/s²\s*\(raw=([\d.]+),\s*vec3d=([\d.]+)"
)


def _safe_literal_eval(text: str, default: Any) -> Any:
    try:
        return ast.literal_eval(text)
    except Exception:
        return default


def _parse_single_log(log_path: Path) -> dict[str, Any] | None:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    task_kind = ""
    ts_m = re.search(r"(\d{8}_\d{6})", log_path.name)
    timestamp = ts_m.group(1) if ts_m else log_path.stem

    buildings_count = 0
    regions_count = 0
    buildings: list[dict[str, Any]] = []
    regions: list[dict[str, Any]] = []
    ocr_21: dict[str, str] | None = None
    arrived_21_t: float | None = None
    goal_err_21: float | None = None
    rules_23_locked: list[Any] = []
    rules_23_out: dict[str, dict[str, Any]] = {}
    submit_22_ids: list[str] = []
    tracks: list[dict[str, Any]] = []
    unmerged_count = 0
    submit_t: float | None = None
    done_stats: dict[str, Any] = {}

    for line in lines:
        if m := _RE_CONN.search(line):
            task_kind = m.group(1)
            buildings_count = int(m.group(2))
            regions_count = int(m.group(3))
        elif m := _RE_BLD.search(line):
            buildings.append(
                {
                    "id": m.group(1),
                    "name": m.group(2),
                    "x": float(m.group(3)),
                    "y": float(m.group(4)),
                    "L": float(m.group(5)),
                    "W": float(m.group(6)),
                }
            )
        elif m := _RE_REG.search(line):
            regions.append(
                {
                    "id": m.group(1),
                    "kind": m.group(2),
                    "x": float(m.group(3)),
                    "y": float(m.group(4)),
                    "L": float(m.group(5)),
                    "W": float(m.group(6)),
                }
            )
        elif m := _RE_21_OCR.search(line):
            ocr_21 = {
                "lock_t": m.group(1),
                "kind": m.group(2),
                "bld": m.group(3).strip(),
                "unit": m.group(4).strip(),
                "ocr": m.group(5),
            }
        elif m := _RE_21_ARR.search(line):
            arrived_21_t = float(m.group(1))
            em = _RE_21_ERR.search(m.group(2))
            if em:
                goal_err_21 = float(em.group(1))
        elif m := _RE_23_LOCK.search(line):
            rules_23_locked = _safe_literal_eval(m.group(2), [])
        elif m := _RE_23_RULE_OUT.search(line):
            rc = m.group(1)
            rules_23_out[rc] = {
                "raw_text": m.group(2),
                "ids": _safe_literal_eval(m.group(3), []),
            }
        elif m := _RE_22_SUB.search(line):
            submit_22_ids = _safe_literal_eval(m.group(1), [])
        elif "[UNMERGED]" in line:
            unmerged_count += 1
        elif m := _RE_TRACK_LINE.match(line):
            sid = None if m.group(4) == "None" else m.group(4)
            tracks.append(
                {
                    "track_id": int(m.group(1)),
                    "x": float(m.group(2)),
                    "y": float(m.group(3)),
                    "id": sid,
                    "score": float(m.group(5)),
                    "tail": m.group(6).strip(),
                }
            )
        elif m := _RE_SUBMIT_T.search(line):
            submit_t = float(m.group(1))
        elif m := _RE_DONE.search(line):
            done_stats = {
                "frames": int(m.group(1)),
                "max_speed_kmh": float(m.group(2)),
                "max_abs_a": float(m.group(3)),
                "max_abs_a_raw": float(m.group(4)),
                "max_vec_a": float(m.group(5)),
            }

    if not task_kind:
        km = re.search(r"vla_(2\.[123])_", log_path.name)
        if km:
            task_kind = km.group(1)
        else:
            return None

    # 几何场景签名分组
    scene_group = task_kind
    if task_kind == "2.1":
        n_b = buildings_count or len(buildings)
        kind_tag = ocr_21["kind"] if ocr_21 else "unknown"
        if n_b == 8:
            scene_group = f"2.1_8BLD_{kind_tag}"
        elif n_b >= 15:
            scene_group = f"2.1_{n_b}BLD_{kind_tag}"
        else:
            scene_group = f"2.1_{n_b}BLD_{kind_tag}"
    elif task_kind == "2.2":
        res_regs = [r for r in regions if r["kind"] == "RESTRICTED_PARKING"]
        if res_regs:
            r0 = res_regs[0]
            scene_group = f"2.2_REG_{int(round(r0['L']))}x{int(round(r0['W']))}"
        else:
            scene_group = "2.2_REG_unknown"
    elif task_kind == "2.3":
        fz_regs = [r for r in regions if r["kind"] == "FUNCTION_ZONE"]
        if fz_regs:
            r0 = fz_regs[0]
            scene_group = f"2.3_FUNC_{int(round(r0['L']))}x{int(round(r0['W']))}"
        else:
            scene_group = "2.3_FUNC_unknown"

    unread_tracks = sum(1 for t in tracks if t["id"] is None)
    return {
        "log_name": log_path.name,
        "log_path": str(log_path),
        "task_kind": task_kind,
        "timestamp": timestamp,
        "scene_group": scene_group,
        "buildings_count": buildings_count or len(buildings),
        "first_building": buildings[0] if buildings else None,
        "buildings": buildings,
        "regions_count": regions_count or len(regions),
        "regions": regions,
        "ocr_21": ocr_21,
        "arrived_21_t": arrived_21_t,
        "goal_err_21": goal_err_21,
        "rules_23_locked": rules_23_locked,
        "rules_23_out": rules_23_out,
        "submit_22_ids": submit_22_ids,
        "tracks": tracks,
        "tracked_static_count": len(tracks),
        "unread_static_tracks": unread_tracks,
        "unmerged_count": unmerged_count,
        "submit_t": submit_t,
        "done_stats": done_stats,
        "overspeed": bool(done_stats.get("max_speed_kmh", 0.0) > 30.0),
        "over_accel": bool(done_stats.get("max_abs_a", 0.0) > 5.0),
        "over_accel_raw": bool(done_stats.get("max_abs_a_raw", 0.0) > 5.0),
    }


def audit_historical_logs(logs_dir: Path = LOGS_DIR) -> dict[str, Any]:
    """解析全部历史日志并产出同类场景随机化实证与历史基线表现。"""
    runs: list[dict[str, Any]] = []
    if logs_dir.is_dir():
        for lp in sorted(logs_dir.glob("vla_*.log")):
            parsed = _parse_single_log(lp)
            if parsed is not None:
                runs.append(parsed)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in runs:
        grouped[r["scene_group"]].append(r)

    group_audits: dict[str, Any] = {}
    for grp, grp_runs in sorted(grouped.items()):
        # 只保留完整跑到终点的运行做随机化对比，不足则用全量
        complete = [r for r in grp_runs if r.get("done_stats") or r.get("submit_t") is not None]
        sample = complete if len(complete) >= 2 else grp_runs

        positions_changed = False
        ids_changed = False
        rules_changed = False
        building_coords_changed = False
        examples: list[str] = []

        if len(sample) >= 2:
            # 1) 2.1 建筑/文本变化检查
            if sample[0]["task_kind"] == "2.1":
                bld_sigs = set()
                ocr_sigs = set()
                for r in sample:
                    fb = r.get("first_building")
                    if fb:
                        bld_sigs.add((fb["name"], round(fb["x"], 1), round(fb["y"], 1)))
                    if r.get("ocr_21"):
                        ocr_sigs.add((r["ocr_21"]["kind"], r["ocr_21"]["bld"], r["ocr_21"]["unit"]))
                if len(bld_sigs) > 1:
                    building_coords_changed = True
                    positions_changed = True
                    r_a, r_b = sample[-2], sample[-1]
                    examples.append(
                        f"建筑布局位移: {r_a['log_name']} 首栋={r_a.get('first_building')} vs "
                        f"{r_b['log_name']} 首栋={r_b.get('first_building')}"
                    )
                if len(ocr_sigs) > 1:
                    rules_changed = True
                    examples.append(f"2.1 指令组合出现 {len(ocr_sigs)} 种: {sorted(ocr_sigs)[:3]}")

            # 2) 2.2/2.3 车号位置与规则文本变化检查
            id_pos_by_run: list[dict[str, tuple[float, float]]] = []
            id_sets: list[tuple[str, ...]] = []
            rule_texts: dict[str, list[tuple[str, str]]] = defaultdict(list)
            for r in sample:
                cur_map: dict[str, tuple[float, float]] = {}
                for t in r.get("tracks") or []:
                    if t["id"]:
                        cur_map[str(t["id"])] = (t["x"], t["y"])
                if cur_map:
                    id_pos_by_run.append(cur_map)
                    id_sets.append(tuple(sorted(cur_map.keys())))
                for rc, rv in (r.get("rules_23_out") or {}).items():
                    rt = re.sub(r"\s+", "", rv.get("raw_text", ""))
                    if rt:
                        rule_texts[rc].append((r["log_name"], rt))

            if len(set(id_sets)) > 1:
                ids_changed = True
            seen_pos_pairs: dict[str, tuple[str, tuple[float, float]]] = {}
            for r in sample:
                for t in r.get("tracks") or []:
                    sid = t.get("id")
                    if not sid:
                        continue
                    pos = (t["x"], t["y"])
                    if sid not in seen_pos_pairs:
                        seen_pos_pairs[sid] = (r["log_name"], pos)
                    else:
                        prev_log, prev_pos = seen_pos_pairs[sid]
                        d_m = _dist2d(pos[0], pos[1], prev_pos[0], prev_pos[1])
                        if d_m > 2.0:
                            positions_changed = True
                            if len(examples) < 3:
                                examples.append(
                                    f"同号跨轮移位: {sid} 在 {prev_log} 位于 ({prev_pos[0]:.1f},{prev_pos[1]:.1f})，"
                                    f"而在 {r['log_name']} 位于 ({pos[0]:.1f},{pos[1]:.1f}) (Δ={d_m:.1f}m)"
                                )

            for rc, entries in rule_texts.items():
                unique_texts = sorted({txt for _, txt in entries})
                # 仅比较明显含不同颜色/车型的完整文本（忽略单次错字如蓝售）
                clean_texts = [t for t in unique_texts if "售" not in t and len(t) >= 6]
                if len(clean_texts) >= 2:
                    rules_changed = True
                    sample_logs = {t: ln for ln, t in entries if t in clean_texts}
                    examples.append(
                        f"规则 {rc} 跨轮变化: " + " vs ".join(f"{sample_logs[t]}:'{t}'" for t in clean_texts[:2])
                    )

        group_audits[grp] = {
            "total_runs": len(grp_runs),
            "complete_runs": len(complete),
            "randomized": bool(positions_changed or ids_changed or rules_changed or building_coords_changed),
            "positions_changed": positions_changed,
            "ids_changed": ids_changed,
            "rules_changed": rules_changed,
            "building_coords_changed": building_coords_changed,
            "examples": examples,
            "latest_runs": [
                {
                    "log_name": r["log_name"],
                    "timestamp": r["timestamp"],
                    "submit_t": r["submit_t"],
                    "arrived_21_t": r["arrived_21_t"],
                    "goal_err_21": r["goal_err_21"],
                    "submit_22_ids": r["submit_22_ids"],
                    "rules_23_out": r["rules_23_out"],
                    "tracked_static_count": r["tracked_static_count"],
                    "unread_static_tracks": r["unread_static_tracks"],
                    "done_stats": r["done_stats"],
                    "overspeed": r["overspeed"],
                    "over_accel": r["over_accel"],
                    "over_accel_raw": r["over_accel_raw"],
                }
                for r in grp_runs[-5:]
            ],
        }

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "logs_dir": str(logs_dir),
        "total_logs_parsed": len(runs),
        "groups": group_audits,
    }


# ==============================================================================
# 2. 空间聚类、多帧离线高召回 GT 提取与可视化诊断 (Steps 2-3)
# ==============================================================================
def _cluster_static_tracks(
    tracks: list[dict[str, Any]],
    regions: list[Any],
    *,
    radius_m: float = 2.4,
) -> list[dict[str, Any]]:
    static = [
        t
        for t in tracks
        if (not t.get("is_moving_npc", False)) and int(t.get("seen_frames", 0)) >= 3
    ]
    static.sort(
        key=lambda t: (
            1 if t.get("best_id") else 0,
            int(t.get("seen_frames", 0)),
            -float(t.get("best_depth_m", 99.0)),
        ),
        reverse=True,
    )

    clusters: list[dict[str, Any]] = []
    for t in static:
        tx, ty = float(t.get("x", 0.0)), float(t.get("y", 0.0))
        placed = None
        best_d = radius_m
        for cl in clusters:
            d = _dist2d(tx, ty, cl["x"], cl["y"])
            if d <= best_d:
                best_d = d
                placed = cl
        if placed is None:
            clusters.append(
                {
                    "rep_track_id": int(t["track_id"]),
                    "x": tx,
                    "y": ty,
                    "members": [t],
                }
            )
        else:
            placed["members"].append(t)
            # 帧数加权质心
            ws = [max(1, int(m.get("seen_frames", 1))) for m in placed["members"]]
            tot_w = float(sum(ws))
            placed["x"] = sum(float(m["x"]) * w for m, w in zip(placed["members"], ws)) / tot_w
            placed["y"] = sum(float(m["y"]) * w for m, w in zip(placed["members"], ws)) / tot_w

    out: list[dict[str, Any]] = []
    for idx, cl in enumerate(clusters, start=1):
        members = cl["members"]
        tot_sf = sum(int(m.get("seen_frames", 0)) for m in members)
        tot_plq = sum(int(m.get("has_plaque_hits", 0)) for m in members)
        best_dep = min(float(m.get("best_depth_m", 99.0)) for m in members)

        live_votes: dict[str, float] = defaultdict(float)
        for m in members:
            for k, v in (m.get("id_votes") or {}).items():
                live_votes[str(k)] += float(v)
        live_id: str | None = None
        live_sc = 0.0
        if live_votes:
            live_id = max(live_votes, key=lambda k: live_votes[k])
            live_sc = live_votes[live_id]

        # 区域归属优先继承活轨判定（保留压线/黄黑格视觉证据），缺省则用几何兜底
        merged_zone = _fallback_zone_for_point(cl["x"], cl["y"], regions)
        for m in members:
            z = m.get("zone") or {}
            if z:
                if z.get("in_restricted"):
                    merged_zone["in_restricted"] = True
                if z.get("in_normal"):
                    merged_zone["in_normal"] = True
                if z.get("in_function_zone"):
                    merged_zone["in_function_zone"] = True
                if z.get("is_straddling"):
                    merged_zone["is_straddling"] = True
                if z.get("illegal_parking"):
                    merged_zone["illegal_parking"] = True

        # 颜色与车型综合最高置信成员
        b_cols = [(str(m.get("body_color", "unknown")), float(m.get("body_color_conf", 0.0))) for m in members]
        b_cols = [x for x in b_cols if x[0] not in ("", "unknown")]
        best_b_col, best_b_cf = max(b_cols, key=lambda x: x[1]) if b_cols else ("unknown", 0.0)

        s_cols = [(str(m.get("sticker_color", "unknown")), float(m.get("sticker_color_conf", 0.0))) for m in members]
        s_cols = [x for x in s_cols if x[0] not in ("", "unknown")]
        best_s_col, best_s_cf = max(s_cols, key=lambda x: x[1]) if s_cols else ("unknown", 0.0)

        vtypes = [(str(m.get("vehicle_type", "unknown")), float(m.get("vehicle_type_conf", 0.0))) for m in members]
        vtypes = [x for x in vtypes if x[0] not in ("", "unknown")]
        best_vt, best_vtf = max(vtypes, key=lambda x: x[1]) if vtypes else ("unknown", 0.0)

        out.append(
            {
                "cluster_idx": idx,
                "rep_track_id": cl["rep_track_id"],
                "member_track_ids": [int(m["track_id"]) for m in members],
                "x": round(cl["x"], 3),
                "y": round(cl["y"], 3),
                "seen_frames": tot_sf,
                "has_plaque_hits": tot_plq,
                "best_depth_m": round(best_dep, 3),
                "live_id": live_id,
                "live_score": round(live_sc, 4),
                "zone": merged_zone,
                "body_color": best_b_col,
                "body_color_conf": round(best_b_cf, 4),
                "sticker_color": best_s_col,
                "sticker_color_conf": round(best_s_cf, 4),
                "vehicle_type": best_vt,
                "vehicle_type_conf": round(best_vtf, 4),
            }
        )
    return out


def _infer_dominant_prefix(tracks: list[dict[str, Any]], task_kind: str) -> str:
    votes: Counter[str] = Counter()
    for t in tracks:
        if t.get("is_moving_npc"):
            continue
        bid = str(t.get("best_id") or "")
        sc = float(t.get("best_id_score") or 0.0)
        if "-" in bid and sc >= 0.55:
            pref = bid.split("-", 1)[0].strip()
            if pref.isalpha():
                votes[pref] += 1
    if votes:
        return votes.most_common(1)[0][0]
    return "C" if task_kind == "2.3" else "B"


class _LRUImageCache:
    def __init__(self, recording_dir: Path, max_items: int = 24) -> None:
        self.recording_dir = recording_dir
        self.max_items = max(4, int(max_items))
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()

    def get(self, rel_path: str) -> np.ndarray | None:
        if rel_path in self._cache:
            self._cache.move_to_end(rel_path)
            return self._cache[rel_path]
        img = _imdecode_unicode(self.recording_dir / rel_path)
        if img is None:
            return None
        self._cache[rel_path] = img
        if len(self._cache) > self.max_items:
            self._cache.popitem(last=False)
        return img


def _render_bev_overview(
    out_path: Path,
    *,
    task_kind: str,
    buildings: list[Any],
    regions: list[Any],
    records: list[dict[str, Any]],
    clusters: list[dict[str, Any]],
    illegal_ids_or_map: Any,
) -> Path:
    all_x: list[float] = []
    all_y: list[float] = []

    def _box_poly(box: Any) -> np.ndarray:
        yaw_v = float(getattr(box, "yaw_rad", getattr(box, "yaw", 0.0)))
        c = math.cos(yaw_v)
        s = math.sin(yaw_v)
        hl, hw = float(box.length) * 0.5, float(box.width) * 0.5
        corners = [(-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw)]
        pts = [(float(box.x) + lx * c - ly * s, float(box.y) + lx * s + ly * c) for lx, ly in corners]
        for px, py in pts:
            all_x.append(px)
            all_y.append(py)
        return np.array(pts, dtype=np.float32)

    r_polys = [(r, _box_poly(r)) for r in regions]
    b_polys = [(b, _box_poly(b)) for b in buildings]
    ego_pts: list[tuple[float, float]] = []
    for rec in records:
        ec = rec.get("ego_calibrated") or {}
        if "x" in ec and "y" in ec:
            ex, ey = float(ec["x"]), float(ec["y"])
            ego_pts.append((ex, ey))
            all_x.append(ex)
            all_y.append(ey)
    for cl in clusters:
        all_x.append(float(cl["x"]))
        all_y.append(float(cl["y"]))

    if not all_x:
        all_x, all_y = [-10.0, 10.0], [-10.0, 10.0]

    min_x, max_x = min(all_x) - 6.0, max(all_x) + 6.0
    min_y, max_y = min(all_y) - 6.0, max(all_y) + 6.0
    span_x = max(12.0, max_x - min_x)
    span_y = max(12.0, max_y - min_y)
    canvas_w = 1100
    scale = min((canvas_w - 80) / span_x, 860.0 / span_y)
    canvas_h = int(round(span_y * scale)) + 90
    img = np.full((canvas_h, canvas_w, 3), (246, 248, 250), dtype=np.uint8)

    def _to_px(x: float, y: float) -> tuple[int, int]:
        return int(round(40 + (x - min_x) * scale)), int(round(canvas_h - 40 - (y - min_y) * scale))

    reg_style = {
        "NORMAL_PARKING": ((210, 240, 215), (40, 150, 70), "NORM"),
        "RESTRICTED_PARKING": ((210, 215, 250), (40, 50, 210), "NO_PARK"),
        "FUNCTION_ZONE": ((248, 228, 200), (190, 110, 30), "FUNC"),
    }
    for r, poly in r_polys:
        fill_c, edge_c, tag = reg_style.get(r.kind, ((225, 225, 225), (100, 100, 100), r.kind))
        pxs = np.array([_to_px(x, y) for x, y in poly], dtype=np.int32)
        cv2.fillPoly(img, [pxs], fill_c)
        cv2.polylines(img, [pxs], True, edge_c, 2, cv2.LINE_AA)
        cx, cy = _to_px(r.x, r.y)
        cv2.putText(img, tag, (cx - 24, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, edge_c, 1, cv2.LINE_AA)

    for b, poly in b_polys:
        pxs = np.array([_to_px(x, y) for x, y in poly], dtype=np.int32)
        cv2.fillPoly(img, [pxs], (190, 198, 208))
        cv2.polylines(img, [pxs], True, (65, 75, 85), 2, cv2.LINE_AA)

    if len(ego_pts) >= 2:
        traj = np.array([_to_px(x, y) for x, y in ego_pts], dtype=np.int32)
        cv2.polylines(img, [traj], False, (15, 145, 125), 2, cv2.LINE_AA)
    if ego_pts:
        sx, sy = _to_px(*ego_pts[0])
        ex, ey = _to_px(*ego_pts[-1])
        cv2.circle(img, (sx, sy), 6, (20, 170, 50), -1)
        cv2.circle(img, (ex, ey), 6, (210, 70, 20), -1)

    for cl in clusters:
        px, py = _to_px(cl["x"], cl["y"])
        is_target = bool(cl.get("gt_violating", False))
        col = (30, 40, 220) if is_target else (50, 145, 55)
        cv2.circle(img, (px, py), 7, col, -1)
        cv2.circle(img, (px, py), 9, (25, 25, 25), 1)
        live_lbl = cl.get("live_id") or "None"
        gt_lbl = cl.get("gt_id") or "None"
        tag_lbl = "ILL" if is_target else "OK"
        txt = f"#{cl['rep_track_id']} {live_lbl}->{gt_lbl} [{tag_lbl}]"
        cv2.putText(img, txt, (px + 10, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1, cv2.LINE_AA)

    cv2.putText(
        img,
        f"BEV Overview | Task={task_kind} | Clusters={len(clusters)} | Targets={len(illegal_ids_or_map)}",
        (16, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (25, 35, 45),
        2,
        cv2.LINE_AA,
    )
    return _imencode_unicode(out_path, img)


def _render_contact_sheet(
    out_path: Path,
    clusters: list[dict[str, Any]],
    task_kind: str,
) -> Path:
    tile_w, tile_h = 380, 270
    hdr_h = 54
    img_h = tile_h - hdr_h
    cols = 3
    n = max(1, len(clusters))
    rows = max(1, (n + cols - 1) // cols)
    sheet = np.full((rows * tile_h, cols * tile_w, 3), (28, 30, 34), dtype=np.uint8)

    if not clusters:
        cv2.putText(
            sheet,
            f"NO STATIC VEHICLE CLUSTERS (Task {task_kind})",
            (30, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (220, 220, 220),
            2,
            cv2.LINE_AA,
        )
        return _imencode_unicode(out_path, sheet)

    for i, cl in enumerate(clusters):
        r = i // cols
        c = i % cols
        ox, oy = c * tile_w, r * tile_h
        tile = np.full((tile_h, tile_w, 3), (45, 48, 54), dtype=np.uint8)

        crop_bgr = cl.pop("_best_crop_bgr", None)
        roi_rel = cl.pop("_best_crop_roi", None)
        if isinstance(crop_bgr, np.ndarray) and crop_bgr.size > 0:
            ch, cw = crop_bgr.shape[:2]
            canvas_img = crop_bgr.copy()
            if roi_rel is not None:
                rx1, ry1, rx2, ry2 = roi_rel
                cv2.rectangle(canvas_img, (rx1, ry1), (rx2, ry2), (40, 235, 90), 2)
            resized = cv2.resize(canvas_img, (tile_w, img_h), interpolation=cv2.INTER_AREA)
            tile[hdr_h:, :] = resized
        else:
            cv2.putText(
                tile,
                "NO VALID CAMERA VIEW",
                (70, hdr_h + img_h // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (170, 175, 185),
                1,
                cv2.LINE_AA,
            )

        live_id = cl.get("live_id") or "None"
        gt_id = cl.get("gt_id") or "None"
        is_viol = bool(cl.get("gt_violating", False))
        # ASCII 语义标题栏（绿=一致，红/黄=漏识或待复核）
        if is_viol and (live_id != gt_id or str(gt_id).startswith("UNREAD")):
            hdr_bg = (35, 35, 145)
        elif live_id == gt_id:
            hdr_bg = (40, 110, 45)
        else:
            hdr_bg = (40, 95, 130)
        tile[:hdr_h, :] = hdr_bg

        line1 = f"#{cl['rep_track_id']:02d} ({cl['x']:.1f},{cl['y']:.1f}) d={cl['best_depth_m']:.1f}m sf={cl['seen_frames']} plq={cl['has_plaque_hits']}"
        if task_kind == "2.3":
            line2 = f"L={live_id} -> G={gt_id} {cl.get('gt_body_color','?')}/{cl.get('gt_vehicle_type','?')}"
        else:
            z_tag = "ILL" if is_viol else "LEGAL"
            line2 = f"L={live_id} -> G={gt_id} [{z_tag}]"

        cv2.putText(tile, line1[:46], (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (245, 245, 245), 1, cv2.LINE_AA)
        cv2.putText(tile, line2[:46], (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 245, 170), 1, cv2.LINE_AA)
        cv2.rectangle(tile, (0, 0), (tile_w - 1, tile_h - 1), (80, 85, 95), 1)
        sheet[oy : oy + tile_h, ox : ox + tile_w] = tile

    return _imencode_unicode(out_path, sheet)


def analyze_recorded_run(
    recording_dir: Path,
    *,
    snapshot_path: Path | None = None,
    log_path: Path | None = None,
    platform_score: float | None = None,
    platform_screenshot: str | None = None,
    allow_cpu: bool = False,
    ocr_engine: Any | None = None,
    vlm_engine: Any | None = None,
) -> dict[str, Any]:
    """对单次录制目录或抓拍目录执行高精度离线真值提取、可视化图生成与失分归因。"""
    recording_dir = Path(recording_dir)
    cfg = VLAConfig.from_env()
    if allow_cpu:
        cfg.require_gpu = False

    static_payload = json.loads((recording_dir / "static_data.json").read_text(encoding="utf-8"))
    cams = _load_cams(recording_dir)
    buildings, regions = _load_regions_and_buildings(recording_dir, cfg)
    records = _load_records(recording_dir)

    # 判定任务类型与子场景名称
    inferred_kind = str(static_payload.get("task_kind") or "")
    if not inferred_kind:
        if any(r.kind == "FUNCTION_ZONE" for r in regions):
            inferred_kind = "2.3"
        elif any(r.kind in ("RESTRICTED_PARKING", "NORMAL_PARKING") for r in regions):
            inferred_kind = "2.2"
        elif buildings:
            inferred_kind = "2.1"
        else:
            tg = str(static_payload.get("task_guess") or "")
            inferred_kind = tg[:3] if tg[:3] in ("2.1", "2.2", "2.3") else "2.2"

    # 获取 snapshot：实车跑完传入 snapshot_path 时直接复用（~2s），离线抓拍则回放生成
    if snapshot_path is not None and Path(snapshot_path).is_file():
        snapshot = load_json(snapshot_path)
    elif inferred_kind == "2.1":
        sub_name = str(static_payload.get("sub_scene_name") or "")
        snapshot = {
            "schema_version": 1,
            "task_kind": "2.1",
            "sub_scene_name": sub_name,
            "used_time": float((records[-1].get("used_time") if records else 0.0) or 0.0),
            "metrics": {},
            "tracks": [],
            "rules": [],
            "submission": {},
        }
    else:
        replay_snap_path = recording_dir / "replay_snapshot.json"
        res = evaluate_recording(
            recording_dir,
            out_snapshot_path=replay_snap_path,
            task_override=inferred_kind if inferred_kind in ("2.2", "2.3") else None,
            allow_cpu=allow_cpu,
        )
        snapshot = res["snapshot"]

    task_kind = str(snapshot.get("task_kind") or inferred_kind)
    sub_scene_name = str(snapshot.get("sub_scene_name") or static_payload.get("sub_scene_name") or "")

    # 2.1 场景无需车牌聚类与 OCR，只渲染 BEV 并输出耗时/红线核查
    if task_kind == "2.1":
        bev_path = _render_bev_overview(
            recording_dir / "bev_overview.png",
            task_kind="2.1",
            buildings=buildings,
            regions=regions,
            records=records,
            clusters=[],
            illegal_ids_or_map=[],
        )
        used_t = float(snapshot.get("used_time") or 0.0)
        auto_gt = {"task_kind": "2.1", "sub_scene_name": sub_scene_name}
        (recording_dir / "auto_gt.json").write_text(json.dumps(auto_gt, ensure_ascii=False, indent=2), encoding="utf-8")
        diag = {
            "task_kind": "2.1",
            "sub_scene_name": sub_scene_name,
            "recording_dir": str(recording_dir),
            "snapshot_path": str(snapshot_path) if snapshot_path else None,
            "log_path": str(log_path) if log_path else None,
            "score": {
                "used_time": used_t,
                "eligible_time_bonus": used_t < 40.0,
                "submission": snapshot.get("submission"),
            },
            "metrics": snapshot.get("metrics") or {},
            "visual_files": {"bev_overview": str(bev_path)},
            "platform_score": platform_score,
            "platform_screenshot": platform_screenshot,
        }
        (recording_dir / "auto_diag.json").write_text(json.dumps(diag, ensure_ascii=False, indent=2), encoding="utf-8")
        return diag

    # 2.2 / 2.3: 空间聚类 + Top-5 多视角离线 OCR/VLM 提取每辆物理车真值
    raw_tracks = list(snapshot.get("tracks") or [])
    clusters = _cluster_static_tracks(raw_tracks, regions, radius_m=2.4)
    dom_prefix = _infer_dominant_prefix(raw_tracks, task_kind)

    ocr = ocr_engine if ocr_engine is not None else OfflineOCREngine(require_gpu=cfg.require_gpu)
    vlm = vlm_engine
    if vlm is None and task_kind == "2.3":
        vlm = OfflineOpenVocabVLM(require_gpu=cfg.require_gpu)
    vlm_ready = bool(vlm is not None and getattr(vlm, "available", False))

    img_cache = _LRUImageCache(recording_dir, max_items=24)

    for cl in clusters:
        wx, wy = float(cl["x"]), float(cl["y"])
        cands: list[tuple[float, float, float, float, int, int, int, str, str, int, Any]] = []
        for idx_r, rec in enumerate(records):
            ec = rec.get("ego_calibrated") or {}
            if "x" not in ec or "y" not in ec or "yaw_deg" not in ec:
                continue
            ex = float(ec["x"])
            ey = float(ec["y"])
            eyaw = math.radians(float(ec["yaw_deg"]))
            for cid, rel in (rec.get("saved_images") or {}).items():
                cam = cams.get(str(cid))
                if cam is None:
                    continue
                proj = world_to_pixel(wx, wy, 0.95, ex, ey, eyaw, cam, yaw_sign=cfg.yaw_sign)
                if proj is None:
                    continue
                u, v, depth = proj
                if not (1.6 <= depth <= 12.0):
                    continue
                if not (24.0 <= u <= cam.width - 24.0 and 16.0 <= v <= cam.height - 16.0):
                    continue
                half_w_px = max(28, int(1.9 * cam.fx / depth))
                top_px = max(24, int(1.35 * cam.fy / depth))
                bot_px = max(20, int(1.05 * cam.fy / depth))
                # 前置相机屏蔽底部自车引擎盖 (y>=430)
                if cam.role == "front" and int(round(v + bot_px)) >= 430:
                    continue
                rank = depth + 2.2 * abs(u - cam.cx) / max(1.0, cam.cx)
                cands.append(
                    (rank, depth, u, v, half_w_px, top_px, bot_px, str(cid), str(rel), int(rec.get("frame_id", idx_r)), cam)
                )

        cands.sort(key=lambda item: item[0])
        top_views = cands[:5]

        off_votes: dict[str, float] = defaultdict(float)
        best_crop_bgr: np.ndarray | None = None
        best_crop_roi: tuple[int, int, int, int] | None = None
        best_tight_bgr: np.ndarray | None = None
        best_view_prio = -1.0

        for view in top_views:
            rank, depth, u, v, hw_px, top_px, bot_px, _cid, rel, _fid, _cam = view
            bgr = img_cache.get(rel)
            if bgr is None:
                continue
            ih, iw = bgr.shape[:2]
            x1 = max(0, int(round(u - hw_px)))
            x2 = min(iw, int(round(u + hw_px)))
            y1 = max(0, int(round(v - top_px)))
            y2 = min(ih, int(round(v + bot_px)))
            if x2 - x1 < 16 or y2 - y1 < 14:
                continue

            sid_off, conf_off, _src_off = ocr.read_vehicle_sticker(
                bgr,
                (x1, y1, x2, y2),
                expected_prefix=dom_prefix,
                far_recall=True,
            )
            if sid_off:
                off_votes[sid_off] += float(conf_off)

            view_prio = float(conf_off if sid_off else 0.0) + max(0.0, (12.0 - depth) * 0.04)
            if best_crop_bgr is None or view_prio > best_view_prio:
                best_view_prio = view_prio
                pad_x = max(12, int((x2 - x1) * 0.28))
                pad_y = max(12, int((y2 - y1) * 0.28))
                cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
                cx2, cy2 = min(iw, x2 + pad_x), min(ih, y2 + pad_y)
                best_crop_bgr = bgr[cy1:cy2, cx1:cx2].copy()
                best_crop_roi = (x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1)
                best_tight_bgr = bgr[y1:y2, x1:x2]

        off_id: str | None = None
        off_sc = 0.0
        if off_votes:
            off_id = max(off_votes, key=lambda k: off_votes[k])
            off_sc = off_votes[off_id]

        live_id = cl.get("live_id")
        live_sc = float(cl.get("live_score") or 0.0)

        if off_id and off_sc >= 0.45:
            gt_id = off_id
            gt_id_source = "offline_ocr"
        elif live_id and live_sc >= 0.55:
            gt_id = str(live_id)
            gt_id_source = "live_high_conf"
        elif off_id and off_sc >= live_sc:
            gt_id = off_id
            gt_id_source = "offline_ocr_low"
        elif live_id:
            gt_id = str(live_id)
            gt_id_source = "live_low_conf"
        else:
            gt_id = None
            gt_id_source = "unread"

        # 2.3 车身颜色与车型离线 VLM 补全
        gt_b_col = cl.get("body_color", "unknown")
        gt_s_col = cl.get("sticker_color", "unknown")
        gt_vt = cl.get("vehicle_type", "unknown")
        if task_kind == "2.3" and vlm_ready and best_tight_bgr is not None and best_tight_bgr.size > 0:
            if gt_b_col == "unknown" or gt_vt == "unknown":
                try:
                    emb = vlm.encode_image_bgr(best_tight_bgr)
                    if emb is not None:
                        if gt_vt == "unknown":
                            vt_v, vtc_v = vlm.classify_vehicle_type(best_tight_bgr, img_emb=emb)
                            if vt_v != "unknown" and vtc_v >= 0.42:
                                gt_vt = vt_v
                        if gt_b_col == "unknown" and callable(getattr(vlm, "classify_body_color", None)):
                            bc_v, bcc_v = vlm.classify_body_color(best_tight_bgr, img_emb=emb)
                            if bc_v != "unknown" and bcc_v >= 0.45:
                                gt_b_col = bc_v
                except Exception:
                    pass

        cl["offline_id"] = off_id
        cl["offline_score"] = round(off_sc, 4)
        cl["gt_id"] = gt_id
        cl["gt_id_source"] = gt_id_source
        cl["gt_body_color"] = gt_b_col
        cl["gt_sticker_color"] = gt_s_col
        cl["gt_vehicle_type"] = gt_vt
        cl["top_views_count"] = len(top_views)
        cl["_best_crop_bgr"] = best_crop_bgr
        cl["_best_crop_roi"] = best_crop_roi

    # 构建每轮 auto_gt.json
    if task_kind == "2.2":
        gt_violating: list[str] = []
        gt_vehicles: list[dict[str, Any]] = []
        for cl in clusters:
            is_illegal = bool((cl.get("zone") or {}).get("illegal_parking", False))
            if cl["gt_id"] is None and is_illegal and int(cl.get("seen_frames", 0)) >= 8:
                cl["gt_id"] = f"UNREAD_T{int(cl['rep_track_id']):02d}"
                cl["gt_id_source"] = "unread_placeholder"
            cl["gt_violating"] = is_illegal
            if cl["gt_id"] is not None:
                if is_illegal and cl["gt_id"] not in gt_violating:
                    gt_violating.append(cl["gt_id"])
                gt_vehicles.append(
                    {
                        "id": cl["gt_id"],
                        "x": cl["x"],
                        "y": cl["y"],
                        "illegal": is_illegal,
                        "live_id": cl.get("live_id"),
                        "offline_id": cl.get("offline_id"),
                        "gt_id_source": cl.get("gt_id_source"),
                        "seen_frames": cl.get("seen_frames"),
                    }
                )
        gt_violating.sort()
        auto_gt: dict[str, Any] = {
            "task_kind": "2.2",
            "sub_scene_name": sub_scene_name,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "notes": "Auto-extracted per-run GT from top-5 multi-camera offline OCR + visual contact sheet.",
            "violating_sticker_ids": gt_violating,
            "vehicles": gt_vehicles,
        }
        bev_target_ids: Any = gt_violating
    else:
        # 2.3 功能区合规审查
        rule_objs: list[ComplianceRule] = []
        for r_dict in snapshot.get("rules") or []:
            rule_objs.append(
                ComplianceRule(
                    rule_code=str(r_dict.get("rule_code", "")),
                    raw_text=str(r_dict.get("raw_text", "")),
                    mode=str(r_dict.get("mode", "FORBID")),
                    colors=tuple(r_dict.get("colors") or ()),
                    vehicle_types=tuple(r_dict.get("vehicle_types") or ()),
                    forbid_unmarked=bool(r_dict.get("forbid_unmarked", False)),
                    color_source=str(r_dict.get("color_source", "any")),
                    clip_prompts=tuple(r_dict.get("clip_prompts") or ()),
                )
            )

        rules_gt: dict[str, dict[str, Any]] = {
            r.rule_code: {"raw_text": r.raw_text, "violating_sticker_ids": []}
            for r in rule_objs
        }
        gt_vehicles = []
        viol_union: list[str] = []
        for cl in clusters:
            in_fz = bool((cl.get("zone") or {}).get("in_function_zone", False)) or (not regions)
            hit_rules: list[str] = []
            if in_fz:
                for rule in rule_objs:
                    col_val = cl["gt_sticker_color"] if rule.color_source == "sticker" else cl["gt_body_color"]
                    if rule.violates(color=col_val, vehicle_type=cl["gt_vehicle_type"]):
                        hit_rules.append(rule.rule_code)
            if cl["gt_id"] is None and in_fz and hit_rules and int(cl.get("seen_frames", 0)) >= 8:
                cl["gt_id"] = f"UNREAD_T{int(cl['rep_track_id']):02d}"
                cl["gt_id_source"] = "unread_placeholder"
            cl["gt_violating"] = bool(hit_rules)
            cl["gt_hit_rules"] = hit_rules
            if cl["gt_id"] is not None:
                for rc in hit_rules:
                    if cl["gt_id"] not in rules_gt[rc]["violating_sticker_ids"]:
                        rules_gt[rc]["violating_sticker_ids"].append(cl["gt_id"])
                if hit_rules and cl["gt_id"] not in viol_union:
                    viol_union.append(cl["gt_id"])
                gt_vehicles.append(
                    {
                        "id": cl["gt_id"],
                        "x": cl["x"],
                        "y": cl["y"],
                        "body_color": cl["gt_body_color"],
                        "sticker_color": cl["gt_sticker_color"],
                        "vehicle_type": cl["gt_vehicle_type"],
                        "in_function_zone": in_fz,
                        "rules": hit_rules,
                        "live_id": cl.get("live_id"),
                        "offline_id": cl.get("offline_id"),
                        "gt_id_source": cl.get("gt_id_source"),
                        "seen_frames": cl.get("seen_frames"),
                    }
                )
        for rc in rules_gt:
            rules_gt[rc]["violating_sticker_ids"].sort()
        auto_gt = {
            "task_kind": "2.3",
            "sub_scene_name": sub_scene_name,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "notes": "Auto-extracted per-run 2.3 GT from top-5 multi-camera offline OCR/VLM + visual contact sheet.",
            "rules": rules_gt,
            "vehicles": gt_vehicles,
        }
        bev_target_ids = viol_union

    gt_path = recording_dir / "auto_gt.json"
    gt_path.write_text(json.dumps(auto_gt, ensure_ascii=False, indent=2), encoding="utf-8")

    # 渲染接触表（会消费掉 _best_crop_bgr 等大 numpy 字段，不污染 JSON）与 BEV
    sheet_path = _render_contact_sheet(recording_dir / "vehicles_contact_sheet.jpg", clusters, task_kind)
    bev_path = _render_bev_overview(
        recording_dir / "bev_overview.png",
        task_kind=task_kind,
        buildings=buildings,
        regions=regions,
        records=records,
        clusters=clusters,
        illegal_ids_or_map=bev_target_ids,
    )

    diag = score_snapshot(snapshot, auto_gt)
    diag["recording_dir"] = str(recording_dir)
    diag["snapshot_path"] = str(snapshot_path) if snapshot_path else None
    diag["log_path"] = str(log_path) if log_path else None
    diag["cluster_count"] = len(clusters)
    diag["clusters"] = clusters
    diag["visual_files"] = {
        "bev_overview": str(bev_path),
        "vehicles_contact_sheet": str(sheet_path),
        "auto_gt": str(gt_path),
    }
    if platform_score is not None:
        diag["platform_score"] = float(platform_score)
    if platform_screenshot is not None:
        diag["platform_screenshot"] = platform_screenshot

    diag_path = recording_dir / "auto_diag.json"
    diag_path.write_text(json.dumps(diag, ensure_ascii=False, indent=2), encoding="utf-8")
    return diag


# ==============================================================================
# 3. 平台得分登记与总览看板生成
# ==============================================================================
def _load_platform_scores(path: Path = PLATFORM_SCORES_PATH) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def record_platform_score(
    key: str,
    score: float,
    *,
    screenshot: str | None = None,
    note: str | None = None,
    scores_path: Path = PLATFORM_SCORES_PATH,
) -> dict[str, Any]:
    scores = _load_platform_scores(scores_path)
    scores[str(key)] = {
        "key": str(key),
        "score": float(score),
        "screenshot": screenshot,
        "note": note,
        "recorded_at": datetime.now().isoformat(timespec="seconds"),
    }
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, ensure_ascii=False, indent=2), encoding="utf-8")
    return scores


def _collect_diag_files(search_roots: tuple[Path, ...] = (CAPTURES_DIR, RECORDINGS_DIR)) -> list[dict[str, Any]]:
    diags: list[dict[str, Any]] = []
    for root in search_roots:
        if not root.is_dir():
            continue
        for dp in sorted(root.glob("*/auto_diag.json")):
            try:
                d = json.loads(dp.read_text(encoding="utf-8"))
                d["_diag_path"] = str(dp)
                diags.append(d)
            except Exception:
                continue
    return diags


def update_suite_dashboard(
    *,
    logs_dir: Path = LOGS_DIR,
    search_roots: tuple[Path, ...] = (CAPTURES_DIR, RECORDINGS_DIR),
    scores_path: Path = PLATFORM_SCORES_PATH,
    out_md: Path = DASHBOARD_MD_PATH,
    out_json: Path = DASHBOARD_JSON_PATH,
) -> dict[str, Any]:
    hist = audit_historical_logs(logs_dir)
    diags = _collect_diag_files(search_roots)
    platform_scores = _load_platform_scores(scores_path)

    tag_counts: Counter[str] = Counter()
    unread_clusters = 0
    total_clusters = 0
    for d in diags:
        for item in d.get("diagnostics") or []:
            tag_counts[item.get("tag", "UNKNOWN")] += 1
        for _rc, items in (d.get("per_rule_diagnostics") or {}).items():
            for item in items:
                tag_counts[item.get("tag", "UNKNOWN")] += 1
        for _dup in d.get("duplicates") or []:
            tag_counts["DUPLICATE"] += 1
        clusters = d.get("clusters") or []
        total_clusters += len(clusters)
        unread_clusters += sum(1 for c in clusters if str(c.get("gt_id") or "").startswith("UNREAD") or c.get("gt_id") is None)

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "historical_audit": hist,
        "diag_runs_count": len(diags),
        "diag_runs": diags,
        "failure_tag_counts": dict(tag_counts),
        "total_clusters_analyzed": total_clusters,
        "unread_clusters_analyzed": unread_clusters,
        "platform_scores": platform_scores,
    }

    md_lines: list[str] = []
    md_lines.append("# VLA 自动化评测与失分诊断总览报告\n")
    md_lines.append(f"生成时间：`{summary['generated_at']}` | 解析历史日志：`{hist['total_logs_parsed']}` 份 | 离线/实车视觉诊断：`{len(diags)}` 轮\n")

    md_lines.append("## 1. 步骤一验证：同场景多次运行随机化结论\n")
    md_lines.append("| 场景组 | 历史日志数 | 完整运行 | 随机化判定 | 位置/车号/规则变化实证 |")
    md_lines.append("| --- | ---: | ---: | --- | --- |")
    for grp, g in sorted(hist["groups"].items()):
        rand_lbl = "**会随机变化**" if g["randomized"] else ("样本不足(<2)" if g["complete_runs"] < 2 else "未见变化")
        ev = "；".join(g["examples"]) if g["examples"] else "—"
        md_lines.append(f"| `{grp}` | {g['total_runs']} | {g['complete_runs']} | {rand_lbl} | {ev} |")
    md_lines.append("")
    md_lines.append("> **结论**：2.1（楼栋平移）、2.2（车号位置/违规分布）、2.3（车号位置 + 规则颜色）均存在跨轮随机化，因此真值必须**逐轮从录像实时提取**（`auto_gt.json`），不能跨轮复用单一静态 GT。\n")

    md_lines.append("## 2. 步骤二：平台实测得分与历史运行基线\n")
    if platform_scores:
        md_lines.append("### 2.1 已登记官方平台得分")
        md_lines.append("| 子场景 / 运行标识 | 平台得分 | 截图 | 备注 |")
        md_lines.append("| --- | ---: | --- | --- |")
        for k, v in sorted(platform_scores.items()):
            md_lines.append(f"| `{k}` | {v.get('score')} | {v.get('screenshot') or '—'} | {v.get('note') or '—'} |")
        md_lines.append("")
    else:
        md_lines.append("- 官方平台分尚待从网页端回收（已就绪 `--record-score` 登记接口）。以下是现有本地最新运行基线（含耗时与红线风险）：\n")

    md_lines.append("| 场景组 | 最新日志 | 耗时 (s) | 峰值速度 (km/h) | 峰值 \\|a\\| (raw/vec3d) | 关键输出 / 静态车读牌率 |")
    md_lines.append("| --- | --- | ---: | ---: | --- | --- |")
    for grp, g in sorted(hist["groups"].items()):
        latest = (g.get("latest_runs") or [None])[-1]
        if not latest:
            continue
        ds = latest.get("done_stats") or {}
        t_val = latest.get("arrived_21_t") if latest.get("arrived_21_t") is not None else latest.get("submit_t")
        t_str = f"{t_val:.2f}" if t_val is not None else "—"
        vmax = f"{ds.get('max_speed_kmh', 0.0):.2f}" if ds else "—"
        amax = f"{ds.get('max_abs_a', 0.0):.2f} ({ds.get('max_abs_a_raw', 0.0):.2f}/{ds.get('max_vec_a', 0.0):.2f})" if ds else "—"
        if grp.startswith("2.1"):
            out_desc = f"到达误差={latest.get('goal_err_21')}m (<40s 加分:{'是' if (t_val or 999) < 40 else '否'})"
        elif grp.startswith("2.2"):
            n_tot = latest["tracked_static_count"]
            n_un = latest["unread_static_tracks"]
            out_desc = f"上报={latest['submit_22_ids']} | 静态车={n_tot}, 未读={n_un}"
        else:
            n_tot = latest["tracked_static_count"]
            n_un = latest["unread_static_tracks"]
            r_str = ", ".join(f"{k}:{v['ids']}" for k, v in sorted(latest.get("rules_23_out", {}).items()))
            out_desc = f"{r_str} | 静态车={n_tot}, 未读={n_un}"
        md_lines.append(f"| `{grp}` | `{latest['log_name']}` | {t_str} | {vmax} | {amax} | {out_desc} |")
    md_lines.append("")

    md_lines.append("## 3. 步骤三：多视角离线 GT 提取与逐车失分归因\n")
    md_lines.append(f"- 累计失分标签统计：`{dict(tag_counts)}`（共分析物理车 `{total_clusters}` 辆，仍无法读清 `{unread_clusters}` 辆）\n")
    for d in diags:
        approx = "5Hz 抓拍回放近似" if not d.get("snapshot_path") else "实车全帧快照"
        md_lines.append(f"### `{Path(d['recording_dir']).name}` ({d.get('task_kind')} | `{approx}`)")
        sc = d.get("score") or {}
        if d.get("task_kind") == "2.2":
            c = sc.get("counts") or {}
            md_lines.append(
                f"- 估算分：**{sc.get('total_score')}** | F1={sc.get('f1', 0.0):.3f} "
                f"(GT={c.get('A_gt')}, Pred={c.get('B_pred')}, Hit={c.get('C_correct')}) | "
                f"Pred=`{sc.get('pred_ids')}` vs GT=`{sc.get('gt_ids')}`"
            )
            for item in d.get("diagnostics") or []:
                md_lines.append(f"  - `[{item['tag']}]` `{item['sticker_id']}`: {item.get('reason', '命中')}")
        elif d.get("task_kind") == "2.3":
            md_lines.append(f"- 估算分：**{sc.get('total_score')}** | mean_F1={sc.get('mean_f1', 0.0):.3f}")
            for rc, items in sorted((d.get("per_rule_diagnostics") or {}).items()):
                rs = (sc.get("per_rule") or {}).get(rc) or {}
                md_lines.append(f"  - 规则 `{rc}`: F1={rs.get('f1', 0.0):.3f} (GT={rs.get('A_gt')}, Pred={rs.get('B_pred')}, Hit={rs.get('C_correct')})")
                for item in items:
                    md_lines.append(f"    - `[{item['tag']}]` `{item['sticker_id']}`: {item.get('reason', '命中')}")
        for dup in d.get("duplicates") or []:
            md_lines.append(f"  - `[DUPLICATE]` `{dup['sticker_id']}` 间距 {dup['max_separation_m']}m (>2.5m)")
        vf = d.get("visual_files") or {}
        md_lines.append(
            f"- 可视化证据：BEV=`{vf.get('bev_overview', '—')}` | 车辆接触表=`{vf.get('vehicles_contact_sheet', '—')}` | GT=`{vf.get('auto_gt', '—')}`\n"
        )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md_lines), encoding="utf-8")
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


# ==============================================================================
# 4. 守护进程模式 (--daemon): 连续自动拉起 main --record 并即时分析
# ==============================================================================
def run_daemon(
    *,
    max_runs: int = 0,
    task_override: str | None = None,
    allow_cpu: bool = False,
) -> int:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)

    run_idx = 0
    consecutive_failures = 0
    bg_procs: list[subprocess.Popen[Any]] = []
    while max_runs <= 0 or run_idx < max_runs:
        bg_procs = [p for p in bg_procs if p.poll() is None]
        run_idx += 1
        before_logs = set(LOGS_DIR.glob("vla_*.log"))
        before_snaps = set(LOGS_DIR.glob("*_snapshot.json"))
        before_recs = set(p for p in RECORDINGS_DIR.iterdir() if p.is_dir()) if RECORDINGS_DIR.is_dir() else set()

        cmd = [sys.executable, "-m", "vla_scenarios.main", "--record"]
        if task_override:
            cmd.extend(["--task", task_override])
        if allow_cpu:
            cmd.append("--allow-cpu")

        print(f"\n[AUTO-DAEMON] === 第 {run_idx} 轮监听启动 ({' '.join(cmd)}) ===", flush=True)
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        out_lines: list[str] = []
        try:
            for line in proc.stdout:
                out_lines.append(line)
                print(line, end="", flush=True)
            rc = proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            proc.wait(timeout=5.0)
            print("\n[AUTO-DAEMON] 收到中断信号，已安全退出。", flush=True)
            return 0

        after_logs = sorted(set(LOGS_DIR.glob("vla_*.log")) - before_logs, key=lambda p: p.stat().st_mtime)
        after_snaps = sorted(set(LOGS_DIR.glob("*_snapshot.json")) - before_snaps, key=lambda p: p.stat().st_mtime)
        after_recs = sorted(
            (set(p for p in RECORDINGS_DIR.iterdir() if p.is_dir()) - before_recs),
            key=lambda p: p.stat().st_mtime,
        )

        if rc != 0 and not after_recs:
            consecutive_failures += 1
            joined_tail = "".join(out_lines[-10:])
            print(f"[AUTO-DAEMON] 子进程异常退出 (rc={rc}): {joined_tail}", flush=True)
            if (
                "10048" in joined_tail
                or "Address already in use" in joined_tail
                or "[VLA GUARD]" in joined_tail
                or consecutive_failures >= 3
            ):
                print("[AUTO-DAEMON] 端口/单实例冲突或连续失败 >= 3 次，中止守护循环。", flush=True)
                return 1
            continue

        consecutive_failures = 0
        new_rec = after_recs[-1] if after_recs else None
        new_snap = after_snaps[-1] if after_snaps else None
        new_log = after_logs[-1] if after_logs else None

        if new_rec is not None and (new_rec / "frames_log.jsonl").is_file() and (new_rec / "sensor_meta.json").is_file():
            analyze_cmd = [
                sys.executable,
                "-m",
                "vla_scenarios.tools.auto_eval_suite",
                "--analyze",
                str(new_rec),
            ]
            if new_snap is not None:
                analyze_cmd.extend(["--snapshot", str(new_snap)])
            if new_log is not None:
                analyze_cmd.extend(["--log", str(new_log)])
            analyze_cmd.append("--allow-cpu")
            try:
                ana_log = new_rec / "auto_analyze.log"
                with ana_log.open("w", encoding="utf-8") as afp:
                    aproc = subprocess.Popen(
                        analyze_cmd,
                        stdout=afp,
                        stderr=subprocess.STDOUT,
                    )
                bg_procs.append(aproc)
                print(
                    f"[AUTO-DAEMON] 已投递后台 CPU 离线分析 (pid={aproc.pid}, log={ana_log})，零等待立即重开下一轮监听！",
                    flush=True,
                )
            except Exception as exc:
                print(f"[AUTO-DAEMON] 启动后台分析异常（已跳过）: {exc}", flush=True)
        else:
            print("[AUTO-DAEMON] 本轮未生成完整录制目录（可能未触发录像或提前断开）。", flush=True)

    for p in bg_procs:
        if p.poll() is None:
            p.wait()
    return 0


def run_init_baseline(*, allow_cpu: bool = False) -> dict[str, Any]:
    """执行 Step 1 历史审计 + 已有抓拍目录 2.2/2.3 离线分析 + 刷新汇总报告。"""
    candidates = [
        CAPTURES_DIR / "scene22_img_20261213_231921",
        CAPTURES_DIR / "scene23_img_20261213_232205",
    ]
    for cdir in candidates:
        if (cdir / "static_data.json").is_file() and (cdir / "frames_log.jsonl").is_file():
            print(f"[BASELINE] 正在分析历史抓拍目录: {cdir}", flush=True)
            diag = analyze_recorded_run(cdir, allow_cpu=allow_cpu)
            print(format_report(diag, approx_note="5Hz 抓拍回放 + 多帧离线 AUTO-GT"), flush=True)

    summary = update_suite_dashboard()
    print(
        f"[BASELINE] 完成！共审计历史日志 {summary['historical_audit']['total_logs_parsed']} 份，"
        f"汇总报告: {DASHBOARD_MD_PATH}",
        flush=True,
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VLA 自动化评测套件（历史随机化审计 / 多视角离线 GT / 连续守护）")
    parser.add_argument("--init-baseline", action="store_true", help="运行历史日志审计 + 现有抓拍分析 + 生成总览报告")
    parser.add_argument("--analyze", type=Path, default=None, help="对指定录制/抓拍目录运行自动 GT 与归因诊断")
    parser.add_argument("--snapshot", type=Path, default=None, help="配合 --analyze 使用，直接复用实车导出的 snapshot JSON")
    parser.add_argument("--log", type=Path, default=None, help="配合 --analyze 使用，关联该轮运行日志文件")
    parser.add_argument("--score", type=float, default=None, help="配合 --analyze 使用，记录该轮平台实际得分")
    parser.add_argument("--record-score", nargs=2, metavar=("SCENE_OR_RUN", "SCORE"), help="登记官网平台分数并刷新总览报告")
    parser.add_argument("--screenshot", type=str, default=None, help="配合 --record-score / --analyze 记录截图路径")
    parser.add_argument("--note", type=str, default=None, help="配合 --record-score 添加备注")
    parser.add_argument("--daemon", action="store_true", help="连续自动监听运行 `vla_scenarios.main --record` 并即时分析")
    parser.add_argument("--max-runs", type=int, default=0, help="配合 --daemon 使用，最多连续运行轮数（0=不限）")
    parser.add_argument("--task", choices=["2.1", "2.2", "2.3"], default=None, help="配合 --daemon 使用，强制指定任务类型")
    parser.add_argument("--allow-cpu", action="store_true", help="显式允许无 GPU 时降级至 CPU")
    args = parser.parse_args(argv)

    if args.record_score:
        key, sc_raw = args.record_score
        record_platform_score(key, float(sc_raw), screenshot=args.screenshot, note=args.note)
        update_suite_dashboard()
        print(f"[SCORE RECORDED] {key} = {sc_raw} -> {DASHBOARD_MD_PATH}", flush=True)
        return 0

    if args.analyze is not None:
        diag = analyze_recorded_run(
            args.analyze,
            snapshot_path=args.snapshot,
            log_path=args.log,
            platform_score=args.score,
            platform_screenshot=args.screenshot,
            allow_cpu=args.allow_cpu,
        )
        update_suite_dashboard()
        print(format_report(diag, approx_note="AUTO-GT 离线提取"), flush=True)
        return 0

    if args.init_baseline:
        run_init_baseline(allow_cpu=args.allow_cpu)
        return 0

    if args.daemon:
        return run_daemon(max_runs=args.max_runs, task_override=args.task, allow_cpu=args.allow_cpu)

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
