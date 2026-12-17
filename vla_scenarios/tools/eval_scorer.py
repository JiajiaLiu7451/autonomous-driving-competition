"""VLA 三类场景官方评分规则自动核算与日志遥测诊断工具。

严格对齐《VLA 场景任务说明与评分规则.pdf》第三、四章及附录 A：
- 2.1 文本导航与规范停车：
  基础分 = 语义理解(<=400: OCR 160 + 时间 80 + 地点 80 + 行为 80) + 到达/泊车(600)
  时间附加分 = T < 40 ? min(100, floor(2.5 * (40 - T))) : 0
- 2.2 停车区违规检测：
  基础分 = SuccessRate * 1000，SuccessRate = 2C/(A+B)（去重；A=B=0 -> 1）
  时间附加分 = T < 200 ? floor(200 - T) : 0
- 2.3 功能区合规审查：
  基础分 = mean(RuleScore_r) * 1000，RuleScore_r = 2Cr/(Ar+Br)（A=B=0 -> 1）
  时间附加分 = T < 200 ? floor(200 - T) : 0
- 通用扣分（三类通用）：
  超速 (>30 km/h): -50；加速度异常 (|a| > 5 m/s²): -50；碰撞: -100；总分最低 0。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vla_scenarios.core.text_parser import levenshtein_similarity, tier_coefficient  # noqa: E402


def calc_time_bonus_21(elapsed_s: float) -> int:
    if elapsed_s >= 40.0 or elapsed_s < 0.0:
        return 0
    return min(100, int(math.floor(2.5 * (40.0 - elapsed_s))))


def calc_time_bonus_22_23(elapsed_s: float) -> int:
    if elapsed_s >= 200.0 or elapsed_s < 0.0:
        return 0
    return max(0, int(math.floor(200.0 - elapsed_s)))


def calc_f1_score(pred_ids: Sequence[str], gt_ids: Sequence[str]) -> tuple[float, int, int, int]:
    """去重计算 F1：返回 `(f1, A_gt, B_pred, C_correct)`。"""
    gt_set = {s.strip().upper() for s in gt_ids if str(s).strip()}
    pred_set = {s.strip().upper() for s in pred_ids if str(s).strip()}
    a, b = len(gt_set), len(pred_set)
    c = len(gt_set & pred_set)
    if a == 0 and b == 0:
        return 1.0, 0, 0, 0
    if a == 0 or b == 0:
        return 0.0, a, b, 0
    return (2.0 * c) / float(a + b), a, b, c


def score_task_21(
    *,
    pred_fields: Mapping[str, str],
    gt_fields: Mapping[str, str] | None,
    arrived_pass: bool,
    elapsed_s: float,
    overspeed: bool = False,
    over_accel: bool = False,
    collision: bool = False,
    use_tiered: bool = False,
) -> dict[str, Any]:
    weights = {"ocr_text": 160.0, "time_phrase": 80.0, "location_phrase": 80.0, "action_phrase": 80.0}
    semantic_detail: dict[str, Any] = {}
    semantic_sum = 0.0
    for k, w in weights.items():
        pv = str(pred_fields.get(k, "") or "")
        if gt_fields is None:
            sim = 1.0 if pv else 0.0
        else:
            sim = levenshtein_similarity(pv, str(gt_fields.get(k, "") or ""))
        coeff = tier_coefficient(sim) if use_tiered else sim
        pts = round(w * coeff, 2)
        semantic_sum += pts
        semantic_detail[k] = {"pred": pv, "sim": round(sim, 4), "pts": pts, "max": w}

    pass_pts = 600.0 if arrived_pass else 0.0
    base_score = round(semantic_sum + pass_pts, 2)
    bonus = calc_time_bonus_21(elapsed_s) if arrived_pass else 0
    penalty = (50 if overspeed else 0) + (50 if over_accel else 0) + (100 if collision else 0)
    total = max(0.0, round(base_score + bonus - penalty, 2))
    return {
        "task": "2.1",
        "base_score": base_score,
        "base_max": 1000.0,
        "time_bonus": bonus,
        "time_bonus_max": 100,
        "penalty": penalty,
        "penalties": {"overspeed": overspeed, "over_accel": over_accel, "collision": collision},
        "total_score": total,
        "elapsed_s": round(elapsed_s, 2),
        "arrived_pass": arrived_pass,
        "semantic_detail": semantic_detail,
    }


def score_task_22(
    *,
    pred_ids: Sequence[str],
    gt_ids: Sequence[str],
    elapsed_s: float,
    overspeed: bool = False,
    over_accel: bool = False,
    collision: bool = False,
) -> dict[str, Any]:
    f1, a, b, c = calc_f1_score(pred_ids, gt_ids)
    base_score = round(f1 * 1000.0, 2)
    bonus = calc_time_bonus_22_23(elapsed_s)
    penalty = (50 if overspeed else 0) + (50 if over_accel else 0) + (100 if collision else 0)
    total = max(0.0, round(base_score + bonus - penalty, 2))
    return {
        "task": "2.2",
        "base_score": base_score,
        "base_max": 1000.0,
        "time_bonus": bonus,
        "time_bonus_max": 200,
        "penalty": penalty,
        "penalties": {"overspeed": overspeed, "over_accel": over_accel, "collision": collision},
        "total_score": total,
        "elapsed_s": round(elapsed_s, 2),
        "f1": round(f1, 4),
        "counts": {"A_gt": a, "B_pred": b, "C_correct": c},
        "pred_ids": sorted({s.strip().upper() for s in pred_ids if s.strip()}),
        "gt_ids": sorted({s.strip().upper() for s in gt_ids if s.strip()}),
    }


def score_task_23(
    *,
    pred_by_rule: Mapping[str, Sequence[str]],
    gt_by_rule: Mapping[str, Sequence[str]],
    elapsed_s: float,
    overspeed: bool = False,
    over_accel: bool = False,
    collision: bool = False,
) -> dict[str, Any]:
    rules = sorted(set(gt_by_rule.keys()) | set(pred_by_rule.keys()))
    per_rule: dict[str, Any] = {}
    scores = []
    for r in rules:
        f1, a, b, c = calc_f1_score(pred_by_rule.get(r, ()), gt_by_rule.get(r, ()))
        scores.append(f1)
        per_rule[r] = {"f1": round(f1, 4), "A_gt": a, "B_pred": b, "C_correct": c}
    mean_f1 = (sum(scores) / len(scores)) if scores else 0.0
    base_score = round(mean_f1 * 1000.0, 2)
    bonus = calc_time_bonus_22_23(elapsed_s)
    penalty = (50 if overspeed else 0) + (50 if over_accel else 0) + (100 if collision else 0)
    total = max(0.0, round(base_score + bonus - penalty, 2))
    return {
        "task": "2.3",
        "base_score": base_score,
        "base_max": 1000.0,
        "time_bonus": bonus,
        "time_bonus_max": 200,
        "penalty": penalty,
        "penalties": {"overspeed": overspeed, "over_accel": over_accel, "collision": collision},
        "total_score": total,
        "elapsed_s": round(elapsed_s, 2),
        "mean_f1": round(mean_f1, 4),
        "per_rule": per_rule,
    }


@dataclass
class RunTelemetrySummary:
    csv_path: str
    log_path: str | None
    task_kind: str
    run_count: int
    max_v_kmh: float
    max_abs_a: float
    max_dt_ms: float
    overspeed: bool
    over_accel: bool
    first_hold_t: float | None
    end_t: float
    final_state: str
    final_pos: tuple[float, float]
    final_yaw_deg: float
    reported: bool
    notes: list[str] = field(default_factory=list)


def analyze_run_csv(csv_path: Path) -> RunTelemetrySummary:
    """解析单次运行产生的 `.csv` 与同名 `.log`，提取运动红线违例、到达耗时、重跑次数与关键事件。"""
    rows: list[dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fp:
        for row in csv.DictReader(fp):
            rows.append(row)

    task_match = re.search(r"vla_(2\.[123])_", csv_path.name)
    task_kind = task_match.group(1) if task_match else "unknown"
    log_path = csv_path.with_suffix(".log")
    log_txt = log_path.read_text(encoding="utf-8", errors="ignore") if log_path.is_file() else ""

    run_count = 1
    prev_t = -1.0
    max_v = 0.0
    max_a = 0.0
    max_dt = 0.0
    first_hold_t: float | None = None
    notes: list[str] = []

    for r in rows:
        t = float(r["used_t"])
        if prev_t >= 0.0 and t + 0.5 < prev_t:
            run_count += 1
        prev_t = t
        max_v = max(max_v, float(r["v_kmh"]))
        max_a = max(max_a, abs(float(r["acc_lon"])))
        max_dt = max(max_dt, float(r["dt_ms"]))
        if r["state"] == "HOLD_REPORT" and first_hold_t is None:
            first_hold_t = t

    # 同时从 .log 中提取真全帧峰值速度/加速度（CSV 每 5 帧写一次，.log 的 [VLA DONE] 记录逐帧精确峰值）
    m_done = re.search(r"峰值速度=([\d.]+)\s*km/h.*峰值\|a\|=([\d.]+)\s*m/s", log_txt)
    if m_done:
        max_v = max(max_v, float(m_done.group(1)))
        max_a = max(max_a, float(m_done.group(2)))

    if run_count > 1:
        notes.append(f"检测到平台自动重跑/切关共 {run_count} 轮")
    if max_v > 30.0:
        notes.append(f"触发超速红线: {max_v:.2f} km/h > 30.0 km/h (-50)")
    if max_a > 5.0:
        notes.append(f"触发加速度红线: {max_a:.2f} m/s² > 5.0 m/s² (-50)")
    if max_dt > 120.0:
        notes.append(f"存在控制循环卡顿: max_dt={max_dt:.1f}ms")

    last = rows[-1] if rows else {}
    return RunTelemetrySummary(
        csv_path=str(csv_path),
        log_path=str(log_path) if log_path.is_file() else None,
        task_kind=task_kind,
        run_count=run_count,
        max_v_kmh=round(max_v, 2),
        max_abs_a=round(max_a, 2),
        max_dt_ms=round(max_dt, 1),
        overspeed=max_v > 30.0,
        over_accel=max_a > 5.0,
        first_hold_t=round(first_hold_t, 2) if first_hold_t is not None else None,
        end_t=round(float(last.get("used_t", 0.0)), 2) if last else 0.0,
        final_state=str(last.get("state", "")),
        final_pos=(float(last.get("x", 0.0)), float(last.get("y", 0.0))) if last else (0.0, 0.0),
        final_yaw_deg=float(last.get("yaw_deg", 0.0)) if last else 0.0,
        reported=bool(int(last.get("reported", "0"))) if last else False,
        notes=notes,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="分析 VLA 运行日志并按官方评分规则输出遥测体检报告")
    parser.add_argument("csv_file", nargs="?", help="待分析的 CSV 路径（默认自动选最新一份）")
    args = parser.parse_args()

    if args.csv_file:
        p = Path(args.csv_file)
    else:
        logs = sorted((Path("vla_scenarios") / "logs").glob("vla_*.csv"), key=lambda x: x.stat().st_mtime)
        if not logs:
            print("未找到任何 vla_*.csv 日志")
            return 1
        p = logs[-1]

    summary = analyze_run_csv(p)
    print(json.dumps(asdict(summary), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
