"""【课堂投屏神器】同屏对比 L1 基础版 vs L2 进阶版 vs L3 高阶版（可选与原版 scenarios_27 对比）。

教学演示建议：
  1. 先跑理想仿真器，看 L1 也能轻松过关，给学生建立信心：
     python3 scenarios_27_tiered/tests/compare_levels.py
  2. 再开启 --stress 压力测试（模拟决赛真实平台延迟 + 中心定位 + 标定误差），让学生亲眼看到为什么要升级到 L2/L3！
     python3 scenarios_27_tiered/tests/compare_levels.py --stress
  3. 只看弯道题（05~08）对比转向升级效果：
     python3 scenarios_27_tiered/tests/compare_levels.py --only 05,06,07,08 --stress
"""

from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scenarios_27_tiered.config import make_config  # noqa: E402
from scenarios_27_tiered.tests import verify_all_levels as V  # noqa: E402


def _fmt(v, fmt="{:.2f}"):
    return "—" if v is None else fmt.format(v)


def main() -> int:
    ap = argparse.ArgumentParser(description="L1 / L2 / L3 阶梯算法同屏 A/B/C 对比工具")
    ap.add_argument("--stress", action="store_true", help="开启真实平台压力测试（center + lag + mismatch）")
    ap.add_argument("--only", default="", help="逗号分隔题号，如 05,06,21,22")
    args = ap.parse_args()

    ref = "center" if args.stress else "rear"
    lag = args.stress
    mismatch = args.stress
    only = {s.strip().zfill(2) for s in args.only.split(",") if s.strip()}

    # 同 verify_all_levels：本地仿真器是标准右手约定，与实车平台镜像约定无关，这里钉死标准值。
    cfgs = []
    for _lv in (1, 2, 3):
        _c = make_config(level=_lv)
        _c.steer_sign = 1.0
        _c.yaw_sign = 1.0
        cfgs.append(_c)
    labels = ["L1 基础易懂", "L2 进阶稳健", "L3 决赛高阶"]

    print(f"\n【L1 vs L2 vs L3 同屏对比】被控对象：ref={ref}, lag={lag}, mismatch={mismatch}")
    hdr = f"{'题':<4}" + "".join(f"| {lb:<10} 得分     max|a| 停误差 latRMS  备注        " for lb in labels)
    print(hdr)
    print("-" * len(hdr))

    totals = [[0.0, 0, 0.0, 0.0, 0, 0.0, 0] for _ in cfgs]  # score, max, time, lat_sum, lat_cnt, err_sum, err_cnt
    for idx in range(27):
        sid = f"{idx + 1:02d}"
        if only and sid not in only:
            continue
        row = f"{sid:<4}"
        for k, cfg in enumerate(cfgs):
            case = V.build_all_27_cases()[idx]
            r = V.run_case(case, cfg, ref=ref, lag=lag, mismatch=mismatch)
            t = totals[k]
            t[0] += r["final"]
            t[1] += r["max"]
            t[2] += r["time"]
            if r["lat_rms"] is not None:
                t[3] += r["lat_rms"]
                t[4] += 1
            if r["stop_err"] is not None and r["notes"] != "TIMEOUT":
                t[5] += r["stop_err"]
                t[6] += 1
            row += (
                f"| {r['final']:>4.0f}/{r['max']:<4}  {r['max_a']:5.2f}  "
                f"{_fmt(r['stop_err'], '{:.3f}'):>6} {_fmt(r['lat_rms'], '{:.3f}'):>6}  {r['notes'][:12]:<12}"
            )
        print(row)

    print("-" * len(hdr))
    for k, lb in enumerate(labels):
        s, m, tm, ls, lc, es, ec = totals[k]
        print(
            f"{lb:<12} 总分={s:6.1f}/{m:<4} | 总用时={tm:6.1f}s | "
            f"平均弯道侧偏RMS={ls / max(1, lc):.3f}m | 平均停车误差={es / max(1, ec):.3f}m"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
