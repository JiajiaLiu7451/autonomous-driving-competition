"""【上平台跑完必做的 30 秒体检】直接读 `logs/*.csv`，一眼看出「航向 / 方向盘 / 纵向加速度」标定对不对。

为什么需要它？本地离线自检（verify_all_levels.py）用的是理想仿真器，
而真实平台的 `ori_z` 正负、方向盘正负、GNSS 参考点、油门劲道都可能与离线不同。
这个脚本只用实车日志里的客观数据（位置差分出的真实运动方向）去反证标定，不靠猜。

用法（在项目根目录执行）：
    python scenarios_27_tiered/tests/diag_platform_log.py                  # 体检 logs/ 下全部日志
    python scenarios_27_tiered/tests/diag_platform_log.py logs/xxx.csv     # 只体检某一份
    python scenarios_27_tiered/tests/diag_platform_log.py --dir logs       # 指定日志目录

三行判据怎么读：
  1) 【航向 vs 真实运动方向】中位差 ≈ 0°      -> 航向标定正确
                              中位差 ≈ ±180° -> yaw_sign / yaw_offset_deg 反了，必须修
  2) d(yaw) 与 d(真实方向) 相关系数 r < 0    -> 是「镜像反号」(改 CALIBRATION["yaw_sign"] = -1.0)
                               r > 0        -> 是「固定偏置」(改 CALIBRATION["yaw_offset_deg"])
  3) acc_lon 与 Δv 符号矛盾比例 > 20%        -> 纵向加速度估计被航向错误污染，
                                                thr_scale 会误判「油门偏猛」把车速压死
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import sys

# 兼容 csv 模块
import csv


def wrap180(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def _corr(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 3:
        return float("nan")
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
        return float("nan")
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(sxx * syy)


def analyze(path: str, win: int = 4) -> None:
    with open(path, newline="", encoding="utf-8-sig") as fp:
        rows = list(csv.DictReader(fp))
    if len(rows) < 8:
        print(f"\n{os.path.basename(path)}: 数据太少（{len(rows)} 行），跳过")
        return

    t = [float(r["used_t"]) for r in rows]
    x = [float(r["x"]) for r in rows]
    y = [float(r["y"]) for r in rows]
    yaw = [float(r["yaw_deg"]) for r in rows]
    lat = [float(r["lat_err"]) for r in rows]
    v = [float(r.get("v_mps") if r.get("v_mps") not in (None, "") else r.get("speed_mps", 0.0)) for r in rows]
    acc = [float(r["acc_lon"]) for r in rows]
    steer = [float(r["steer"]) for r in rows]

    # ---------- 判据 1：航向 vs 真实运动方向 ----------
    gaps: list[float] = []
    for i in range(len(rows) - 1):
        dx, dy = x[i + 1] - x[i], y[i + 1] - y[i]
        if 0.30 <= math.hypot(dx, dy) <= 5.0:
            gaps.append(wrap180(yaw[i + 1] - math.degrees(math.atan2(dy, dx))))
    same = sum(1 for g in gaps if abs(g) <= 30.0)
    opp = sum(1 for g in gaps if abs(wrap180(g - 180.0)) <= 30.0)
    med_gap = sorted(gaps)[len(gaps) // 2] if gaps else float("nan")

    # ---------- 判据 2：变化率相关性（区分镜像 vs 偏置）----------
    d_dir: list[float] = []
    d_yaw: list[float] = []
    for i in range(len(rows) - win):
        j = i + win
        dx, dy = x[j] - x[i], y[j] - y[i]
        if 0.8 <= math.hypot(dx, dy) <= 12.0:
            d_dir.append(math.degrees(math.atan2(dy, dx)))
            d_yaw.append(yaw[j])
    gy = [wrap180(d_yaw[k + 1] - d_yaw[k]) for k in range(len(d_yaw) - 1)]
    gd = [wrap180(d_dir[k + 1] - d_dir[k]) for k in range(len(d_dir) - 1)]
    pairs = [(a, b) for a, b in zip(gy, gd) if abs(a) > 0.15 or abs(b) > 0.15]
    r = _corr([a for a, _ in pairs], [b for _, b in pairs])

    # ---------- 判据 3：纵向加速度估计是否自相矛盾 ----------
    bad = sum(1 for i in range(len(rows) - 1)
              if abs(v[i + 1] - v[i]) > 0.3 and (v[i + 1] - v[i]) * acc[i + 1] < 0.0)

    print(f"\n{'=' * 80}")
    print(f"{os.path.basename(path)}   frames={len(rows)}  时长={t[-1] - t[0]:.1f}s  "
          f"车速max={max(v):.2f} m/s  最大|lat_err|={max(abs(q) for q in lat):.2f} m")
    print("  lat_err 轨迹(每10%): " + ", ".join(f"{lat[int(i * (len(lat) - 1) / 9)]:+.2f}" for i in range(10)))

    if gaps:
        verdict1 = "OK" if abs(med_gap) <= 30.0 else ("反了(需 yaw_sign=-1 或 yaw_offset=180)" if opp > same else "偏了")
        print(f"  [1] 航向 vs 真实运动方向：中位差={med_gap:+.1f}°  "
              f"同向{100.0 * same / len(gaps):.0f}% / 反向{100.0 * opp / len(gaps):.0f}%  -> {verdict1}")
    if not math.isnan(r):
        verdict2 = "镜像反号 -> yaw_sign=-1" if r < -0.2 else ("固定偏置 -> 改 yaw_offset_deg" if r > 0.2 else "不显著(转向太少)")
        print(f"  [2] d(yaw) vs d(真实方向) 相关系数 r={r:+.3f}  -> {verdict2}")
    pct = 100.0 * bad / max(1, len(rows) - 1)
    print(f"  [3] acc_lon 与 Δv 符号矛盾：{bad}/{len(rows) - 1} 帧 ({pct:.0f}%)"
          f"  -> {'纵向估计被污染' if pct > 20.0 else 'OK'}")


def main() -> int:
    ap = argparse.ArgumentParser(description="实车日志标定体检（航向/方向盘/纵向加速度）")
    ap.add_argument("files", nargs="*", help="要体检的 CSV 路径，留空则体检 --dir 下全部")
    ap.add_argument("--dir", default="logs", help="日志目录（默认 logs）")
    args = ap.parse_args()

    files = args.files or sorted(glob.glob(os.path.join(args.dir, "*.csv")))
    if not files:
        print(f"没找到日志：{args.dir}/*.csv（请在项目根目录执行）", file=sys.stderr)
        return 1
    for f in files:
        analyze(f)
    print(f"\n{'=' * 80}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
