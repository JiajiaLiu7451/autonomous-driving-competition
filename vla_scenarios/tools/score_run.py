"""运行快照离线评分与逐车失分归因诊断工具（Phase 0 离线评测工具链）。

用法：
  python -m vla_scenarios.tools.score_run <snapshot.json> --gt <gt.json>

诊断标签体系：
  - OK               : 命中且归属正确
  - MISSED_NEVER_READ: 漏报，对应轨迹（或附近车辆）从未进入有效 OCR 投票（id_votes / far_id_votes 为空）
  - MISSED_LOW_SCORE : 漏报，OCR 读到过该编号但置信分低于阈值（<0.55）或在投票中被其他字符串压过
  - MISSED_DROPPED   : 漏报，已有高分（>=0.55）但因误判区域/属性/NPC/融合策略在上报前被丢弃
  - FP_ZONE_OR_RULE  : 误报，编号本身识别正确，但区域（2.2）或规则（2.3）归属错误
  - FP_OCR_MISREAD   : 误报，OCR 读错编号（附带 Levenshtein 最近似 GT 编号与相似度）
  - DUPLICATE        : 同一编号出现在两条间距 >2.5m 的静态轨迹上（聚类裂分或跨车串票）
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from vla_scenarios.core.text_parser import levenshtein_similarity
from vla_scenarios.tools.eval_scorer import score_task_22, score_task_23


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _dist2d(x1: float, y1: float, x2: float, y2: float) -> float:
    return math.hypot(float(x1) - float(x2), float(y1) - float(y2))


def _extract_gt_vehicles(gt: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for item in gt.get("vehicles") or []:
        if not isinstance(item, dict):
            continue
        vid = str(item.get("id") or "").strip()
        if vid:
            out[vid] = item
    return out


def _extract_gt_by_rule_23(gt: dict[str, Any]) -> dict[str, list[str]]:
    if isinstance(gt.get("violations_by_rule"), dict):
        return {
            str(rc): [str(x) for x in (ids or [])]
            for rc, ids in gt["violations_by_rule"].items()
        }
    rules = gt.get("rules")
    if isinstance(rules, dict):
        out: dict[str, list[str]] = {}
        for rc, val in rules.items():
            if isinstance(val, list):
                out[str(rc)] = [str(x) for x in val]
            elif isinstance(val, dict):
                ids = val.get("violating_sticker_ids")
                if ids is None:
                    ids = val.get("sticker_ids")
                out[str(rc)] = [str(x) for x in (ids or [])]
        return out
    return {}


def _find_duplicates(tracks: list[dict[str, Any]], *, min_sep_m: float = 2.5) -> list[dict[str, Any]]:
    static_by_id: dict[str, list[dict[str, Any]]] = {}
    for trk in tracks:
        if trk.get("is_moving_npc"):
            continue
        sid = trk.get("best_id")
        sc = float(trk.get("best_id_score") or 0.0)
        if sid and sc >= 0.55:
            static_by_id.setdefault(str(sid), []).append(trk)

    dups: list[dict[str, Any]] = []
    for sid, grp in sorted(static_by_id.items()):
        if len(grp) < 2:
            continue
        max_d = 0.0
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                d = _dist2d(grp[i]["x"], grp[i]["y"], grp[j]["x"], grp[j]["y"])
                if d > max_d:
                    max_d = d
        if max_d > min_sep_m:
            dups.append(
                {
                    "tag": "DUPLICATE",
                    "sticker_id": sid,
                    "max_separation_m": round(max_d, 2),
                    "tracks": [
                        {
                            "track_id": t["track_id"],
                            "x": t["x"],
                            "y": t["y"],
                            "score": t["best_id_score"],
                            "seen_frames": t.get("seen_frames", 0),
                        }
                        for t in grp
                    ],
                }
            )
    return dups


def _nearest_gt_track_hint(
    gt_info: dict[str, Any] | None,
    tracks: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if not gt_info or gt_info.get("x") is None or gt_info.get("y") is None:
        return None
    gx, gy = float(gt_info["x"]), float(gt_info["y"])
    best_t: dict[str, Any] | None = None
    best_d = float("inf")
    for t in tracks:
        d = _dist2d(gx, gy, t.get("x", 0.0), t.get("y", 0.0))
        if d < best_d:
            best_d = d
            best_t = t
    if best_t is None or best_d > 4.0:
        return None
    return {
        "track_id": best_t["track_id"],
        "dist_m": round(best_d, 2),
        "is_moving_npc": bool(best_t.get("is_moving_npc")),
        "best_id": best_t.get("best_id"),
        "best_id_score": best_t.get("best_id_score"),
        "seen_frames": best_t.get("seen_frames"),
        "best_depth_m": best_t.get("best_depth_m"),
        "id_votes": best_t.get("id_votes", {}),
    }


def _diagnose_target_set(
    *,
    pred_ids: list[str],
    gt_target_ids: list[str],
    all_gt_ids: set[str],
    gt_vehicles: dict[str, dict[str, Any]],
    tracks: list[dict[str, Any]],
    has_complete_vehicle_list: bool,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    pred_set = set(pred_ids)
    gt_set = set(gt_target_ids)

    by_best_id: dict[str, list[dict[str, Any]]] = {}
    for t in tracks:
        bid = t.get("best_id")
        if bid:
            by_best_id.setdefault(str(bid), []).append(t)

    for gid in sorted(gt_set):
        if gid in pred_set:
            matching = by_best_id.get(gid, [])
            items.append(
                {
                    "tag": "OK",
                    "sticker_id": gid,
                    "track_ids": [t["track_id"] for t in matching],
                }
            )
            continue

        # 漏报归因：先找 best_id == gid 的轨迹，再找 id_votes / far_id_votes 中包含 gid 的轨迹，再按坐标匹配
        exact_tracks = sorted(
            by_best_id.get(gid, []),
            key=lambda t: float(t.get("best_id_score") or 0.0),
            reverse=True,
        )
        vote_tracks: list[tuple[float, dict[str, Any]]] = []
        for t in tracks:
            v_main = float((t.get("id_votes") or {}).get(gid, 0.0))
            v_far = float((t.get("far_id_votes") or {}).get(gid, 0.0))
            mv = max(v_main, v_far)
            if mv > 0.0:
                vote_tracks.append((mv, t))
        vote_tracks.sort(key=lambda kv: kv[0], reverse=True)

        gt_info = gt_vehicles.get(gid)
        near_hint = _nearest_gt_track_hint(gt_info, tracks)

        if exact_tracks:
            top = exact_tracks[0]
            sc = float(top.get("best_id_score") or 0.0)
            if top.get("is_moving_npc"):
                items.append(
                    {
                        "tag": "MISSED_DROPPED",
                        "sticker_id": gid,
                        "reason": "轨迹被误判为移动 NPC (is_moving_npc=True)",
                        "track_id": top["track_id"],
                        "score": sc,
                        "seen_frames": top.get("seen_frames"),
                        "best_depth_m": top.get("best_depth_m"),
                    }
                )
            elif sc < 0.55:
                items.append(
                    {
                        "tag": "MISSED_LOW_SCORE",
                        "sticker_id": gid,
                        "reason": f"best_id_score={sc:.2f} < 0.55",
                        "track_id": top["track_id"],
                        "score": sc,
                        "seen_frames": top.get("seen_frames"),
                        "best_depth_m": top.get("best_depth_m"),
                        "id_votes": top.get("id_votes", {}),
                    }
                )
            else:
                items.append(
                    {
                        "tag": "MISSED_DROPPED",
                        "sticker_id": gid,
                        "reason": "高分识别但在区域/规则/融合过滤后未上报",
                        "track_id": top["track_id"],
                        "score": sc,
                        "zone": top.get("zone", {}),
                        "body_color": top.get("body_color"),
                        "sticker_color": top.get("sticker_color"),
                        "vehicle_type": top.get("vehicle_type"),
                    }
                )
        elif vote_tracks:
            mv, top = vote_tracks[0]
            items.append(
                {
                    "tag": "MISSED_LOW_SCORE",
                    "sticker_id": gid,
                    "reason": (
                        f"投票中存在 {gid}(vote={mv:.2f})，但被 {top.get('best_id')}({top.get('best_id_score'):.2f}) "
                        f"覆盖或低于阈值"
                    ),
                    "track_id": top["track_id"],
                    "best_id": top.get("best_id"),
                    "best_id_score": top.get("best_id_score"),
                    "id_votes": top.get("id_votes", {}),
                    "far_id_votes": top.get("far_id_votes", {}),
                }
            )
        else:
            items.append(
                {
                    "tag": "MISSED_NEVER_READ",
                    "sticker_id": gid,
                    "reason": "全部轨迹均未检出该编号（从未成功 OCR 或未被追踪）",
                    "nearest_track": near_hint,
                }
            )

    # 误报归因
    sim_pool = sorted(all_gt_ids or gt_set)
    for pid in sorted(pred_set - gt_set):
        matching = by_best_id.get(pid, [])
        top = matching[0] if matching else None
        closest_gt = ""
        closest_sim = 0.0
        for g in sim_pool:
            s = levenshtein_similarity(pid, g)
            if s > closest_sim:
                closest_sim = s
                closest_gt = g

        if pid in all_gt_ids:
            items.append(
                {
                    "tag": "FP_ZONE_OR_RULE",
                    "sticker_id": pid,
                    "reason": "该编号是场内真实存在车辆，但区域/规则归属判定错误",
                    "track_id": top["track_id"] if top else None,
                    "zone": top.get("zone", {}) if top else {},
                    "body_color": top.get("body_color") if top else None,
                    "vehicle_type": top.get("vehicle_type") if top else None,
                }
            )
        elif has_complete_vehicle_list or closest_sim >= 0.5:
            note = "" if has_complete_vehicle_list else "（若为场内合规车漏标至 GT，请在 gt.vehicles 补充）"
            items.append(
                {
                    "tag": "FP_OCR_MISREAD",
                    "sticker_id": pid,
                    "closest_gt_id": closest_gt,
                    "similarity": round(closest_sim, 3),
                    "reason": f"疑似 OCR 错识，最近似 GT={closest_gt}(sim={closest_sim:.2f}){note}",
                    "track_id": top["track_id"] if top else None,
                    "score": top.get("best_id_score") if top else None,
                    "id_votes": top.get("id_votes", {}) if top else {},
                }
            )
        else:
            items.append(
                {
                    "tag": "FP_ZONE_OR_RULE",
                    "sticker_id": pid,
                    "closest_gt_id": closest_gt,
                    "similarity": round(closest_sim, 3),
                    "reason": "非目标违规车被误判纳入（区域/规则误归属或背景误识）",
                    "track_id": top["track_id"] if top else None,
                    "zone": top.get("zone", {}) if top else {},
                }
            )

    return items


def score_snapshot(snapshot: dict[str, Any], gt: dict[str, Any]) -> dict[str, Any]:
    """根据运行快照与真值 GT 计算官方分档与逐车失分归因诊断。"""
    metrics = snapshot.get("metrics") or {}
    elapsed_s = float(snapshot.get("used_time") or 0.0)
    overspeed = bool(metrics.get("overspeed", False))
    over_accel = bool(metrics.get("over_accel", False))
    collision = bool(metrics.get("collision", False))

    tracks = list(snapshot.get("tracks") or [])
    submission = snapshot.get("submission") or {}
    task_kind = str(gt.get("task_kind") or snapshot.get("task_kind") or "").strip()
    if not task_kind:
        task_kind = "2.3" if (gt.get("rules") or gt.get("violations_by_rule") or submission.get("violations_by_rule")) else "2.2"

    gt_vehicles = _extract_gt_vehicles(gt)
    has_complete_vehicles = len(gt_vehicles) > 0
    duplicates = _find_duplicates(tracks, min_sep_m=2.5)

    if task_kind == "2.2":
        pred_ids = [str(x) for x in (submission.get("violating_sticker_ids") or [])]
        gt_ids = [str(x) for x in (gt.get("violating_sticker_ids") or [])]
        score = score_task_22(
            pred_ids=pred_ids,
            gt_ids=gt_ids,
            elapsed_s=elapsed_s,
            overspeed=overspeed,
            over_accel=over_accel,
            collision=collision,
        )
        all_gt_ids = set(gt_vehicles.keys()) | set(gt_ids)
        diags = _diagnose_target_set(
            pred_ids=pred_ids,
            gt_target_ids=gt_ids,
            all_gt_ids=all_gt_ids,
            gt_vehicles=gt_vehicles,
            tracks=tracks,
            has_complete_vehicle_list=has_complete_vehicles,
        )
        return {
            "task_kind": "2.2",
            "sub_scene_name": snapshot.get("sub_scene_name") or gt.get("sub_scene_name") or "",
            "score": score,
            "diagnostics": diags,
            "duplicates": duplicates,
            "metrics": metrics,
        }

    if task_kind == "2.3":
        pred_by_rule = {
            str(k): [str(x) for x in (v or [])]
            for k, v in (submission.get("violations_by_rule") or {}).items()
        }
        gt_by_rule = _extract_gt_by_rule_23(gt)
        score = score_task_23(
            pred_by_rule=pred_by_rule,
            gt_by_rule=gt_by_rule,
            elapsed_s=elapsed_s,
            overspeed=overspeed,
            over_accel=over_accel,
            collision=collision,
        )
        all_gt_ids = set(gt_vehicles.keys())
        for ids in gt_by_rule.values():
            all_gt_ids.update(ids)

        per_rule_diag: dict[str, list[dict[str, Any]]] = {}
        for rc in sorted(set(gt_by_rule.keys()) | set(pred_by_rule.keys())):
            per_rule_diag[rc] = _diagnose_target_set(
                pred_ids=pred_by_rule.get(rc, []),
                gt_target_ids=gt_by_rule.get(rc, []),
                all_gt_ids=all_gt_ids,
                gt_vehicles=gt_vehicles,
                tracks=tracks,
                has_complete_vehicle_list=has_complete_vehicles,
            )

        snap_rules = {str(r.get("rule_code", "")): r for r in (snapshot.get("rules") or [])}
        rule_warnings: list[str] = []
        gt_rules_meta = gt.get("rules") if isinstance(gt.get("rules"), dict) else {}
        for rc in sorted(gt_by_rule.keys()):
            if rc not in snap_rules:
                rule_warnings.append(f"规则 {rc} 未在快照中锁定")
            else:
                meta = gt_rules_meta.get(rc)
                raw_gt = meta.get("raw_text", "") if isinstance(meta, dict) else ""
                raw_pred = snap_rules[rc].get("raw_text", "")
                if raw_gt and raw_pred and raw_gt.replace(" ", "") != raw_pred.replace(" ", ""):
                    rule_warnings.append(f"规则 {rc} OCR 原文偏差: pred='{raw_pred}' vs gt='{raw_gt}'")

        return {
            "task_kind": "2.3",
            "sub_scene_name": snapshot.get("sub_scene_name") or gt.get("sub_scene_name") or "",
            "score": score,
            "per_rule_diagnostics": per_rule_diag,
            "rule_warnings": rule_warnings,
            "duplicates": duplicates,
            "metrics": metrics,
        }

    return {
        "task_kind": task_kind,
        "sub_scene_name": snapshot.get("sub_scene_name") or "",
        "score": {"note": f"暂不支持对任务 {task_kind} 进行车辆级 F1 诊断"},
        "metrics": metrics,
    }


def _format_diag_line(item: dict[str, Any]) -> str:
    tag = item["tag"]
    sid = item["sticker_id"]
    if tag == "OK":
        return f"    [OK] {sid} (tracks={item.get('track_ids', [])})"
    if tag == "FP_OCR_MISREAD":
        return (
            f"    [{tag}] {sid} -> closest_gt={item.get('closest_gt_id')} "
            f"(sim={item.get('similarity')}) | {item.get('reason')}"
        )
    extra = ""
    if item.get("track_id") is not None:
        extra += f" track#{item['track_id']}"
    if item.get("score") is not None:
        extra += f" sc={item['score']:.2f}"
    if item.get("nearest_track"):
        nt = item["nearest_track"]
        extra += (
            f" near_track#{nt['track_id']}(d={nt['dist_m']}m,id={nt['best_id']},"
            f"sf={nt['seen_frames']},dep={nt['best_depth_m']}m)"
        )
    return f"    [{tag}] {sid} | {item.get('reason','')}{extra}"


def format_report(diag: dict[str, Any], *, approx_note: str | None = None) -> str:
    lines: list[str] = []
    sc = diag.get("score") or {}
    title = f"[SCORE EVAL] task={diag.get('task_kind')} sub='{diag.get('sub_scene_name', '')}'"
    if approx_note:
        title += f" | {approx_note}"
    lines.append("=" * 72)
    lines.append(title)

    if diag.get("task_kind") == "2.2":
        c = sc.get("counts") or {}
        lines.append(
            f"  估算得分={sc.get('total_score')} (base={sc.get('base_score')}, bonus={sc.get('time_bonus')}, "
            f"penalty={sc.get('penalty')}) | F1={sc.get('f1', 0.0):.3f} "
            f"[GT={c.get('A_gt')}, Pred={c.get('B_pred')}, Hit={c.get('C_correct')}] t={sc.get('elapsed_s', 0.0):.2f}s"
        )
        lines.append(f"  Pred={sc.get('pred_ids')} | GT={sc.get('gt_ids')}")
        for item in diag.get("diagnostics") or []:
            lines.append(_format_diag_line(item))
    elif diag.get("task_kind") == "2.3":
        lines.append(
            f"  估算得分={sc.get('total_score')} (base={sc.get('base_score')}, bonus={sc.get('time_bonus')}, "
            f"penalty={sc.get('penalty')}) | mean_F1={sc.get('mean_f1', 0.0):.3f} t={sc.get('elapsed_s', 0.0):.2f}s"
        )
        for w in diag.get("rule_warnings") or []:
            lines.append(f"  [RULE WARN] {w}")
        per_rule_sc = sc.get("per_rule") or {}
        for rc, items in (diag.get("per_rule_diagnostics") or {}).items():
            rs = per_rule_sc.get(rc) or {}
            lines.append(
                f"  规则 {rc}: F1={rs.get('f1', 0.0):.3f} "
                f"(GT={rs.get('A_gt')}, Pred={rs.get('B_pred')}, Hit={rs.get('C_correct')})"
            )
            for item in items:
                lines.append(_format_diag_line(item))

    for dup in diag.get("duplicates") or []:
        lines.append(
            f"  [DUPLICATE] {dup['sticker_id']} 跨 {len(dup['tracks'])} 条静态轨迹 "
            f"(最大间距={dup['max_separation_m']}m > 2.5m): {dup['tracks']}"
        )
    lines.append("=" * 72)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="运行快照离线评分与失分归因诊断")
    parser.add_argument("snapshot", type=Path, help="run_snapshot.py 导出的 JSON 快照路径")
    parser.add_argument("--gt", type=Path, required=True, help="对应场景的 GT JSON 路径")
    args = parser.parse_args(argv)

    snap = load_json(args.snapshot)
    gt = load_json(args.gt)
    diag = score_snapshot(snap, gt)
    print(format_report(diag))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
