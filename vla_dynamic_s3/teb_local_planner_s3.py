"""轻量级 TEB（Timed Elastic Band，时间弹性带）局部规划器 —— 专攻 2.2(三) / 2.3(三) 移动障碍物。

与原「一次规划 + 承诺执行 3s」的开环贝塞尔闪避不同，本规划器保留了 TEB 的四个核心思想：
1. **带时间的轨迹**：每个位姿都带时间戳 t_k，与移动 NPC 在同一时刻 t_k 的预测位置做碰撞校验
   （而不是只看几何路径），因此「减速让它先过」与「横向让开」是同一个优化问题里的两个解；
2. **滚动时域高频重规划**：每个控制帧（~15Hz）都基于最新感知重新求解，不再承诺执行旧轨迹；
3. **多同伦类并行候选**（HC-TEB）：参考线左/右多个横向偏移 × 多档速度剖面（含停车、倒退）同时评估，
   选代价最低的可行解，并对最优解做一轮邻域细化（离散梯度下降，相当于弹性带收紧）；
4. **约束即惩罚**：速度/加速度/曲率/静态净距/动态净距/边界/NPC 车道风险统一进代价函数。

工程化取舍（相对 ROS teb_local_planner）：
- 不用 g2o 稀疏图优化，改为「Frenet 横向三次 Hermite 剖面 × 解析梯形速度剖面」参数化 + 向量化评估，
  单帧 < 10ms，纯 numpy 无额外依赖；
- 车身与 NPC 都用多圆近似（自车 4 圆、NPC 3 圆），静态障碍用带航向 OBB 有符号距离；
- NPC 预测 = 自身速度 + 已学车道流场混合外推（能预测 NPC 在环道拐角转弯），且随时间放大不确定性裕度。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from vla_scenarios.core.bezier_motion import sample_cubic_bezier
from vla_scenarios.core.control_bridge import (
    StaticBox2D,
    cumulative_arc_lengths,
    point_at_arc_length,
    project_onto_path,
    resample_polyline,
    wrap_pi,
)

Point2D = tuple[float, float]
MovingNPCSample = tuple[float, float, float, float, float, int]

# 自车 4.88m×2.04m：紧凑 4 圆包络（不再虚胖，允许在 5m 闸门与窄通道中精准让行与通行）
EGO_CIRCLE_OFFSETS = np.array([-1.42, -0.47, 0.47, 1.42])
EGO_REAR_CIRCLE_OFFSETS = np.array([-1.42, -0.47])
EGO_R = 1.02
# NPC 轿车/卡车：3 圆覆盖 ~5.16m×2.16m
NPC_CIRCLE_OFFSETS = np.array([-1.50, 0.0, 1.50])
NPC_R = 1.08


@dataclass
class TebParams:
    horizon_s: float = 4.0          # 进度评估时域
    hold_extend_s: float = 1.0      # 时域外额外校验（避免远期线性外推误判触发冗余倒车）
    dt: float = 0.2
    v_max: float = 2.55
    a_max: float = 0.85
    d_comf: float = 1.05
    d_max: float = 1.60
    a_lat: float = 0.62
    a_lat_evasive: float = 1.50     # 横向绕行/闪避时允许的横向加速度（仍远低于 5.0 红线）
    kappa_max: float = 0.33
    ref_len_m: float = 16.0
    lat_targets: tuple[float, ...] = (0.0, 1.5, -1.5, 2.8, -2.8, 4.0, -4.0)
    trans_lens: tuple[float, ...] = (5.5, 7.0, 9.0)
    speed_fracs: tuple[float, ...] = (1.0, 0.7, 0.45, 0.22)
    static_margin: float = 0.22
    dyn_margin: float = 0.38
    dyn_margin_growth: float = 0.08  # 预测越远越不确定：每秒额外放大裕度
    dyn_margin_max_extra: float = 0.24  # 远期动态不确定性裕度增量上限（防无上限膨胀）
    reverse_near_horizon_s: float = 2.8 # 仅当 <=2.8s 近时域内驻停确实会被撞才触发 reverse_dyn
    reverse_lens: tuple[float, ...] = (1.6, 2.4, 3.0)
    reverse_speed: float = 0.92
    reverse_kappa: float = 0.22


@dataclass
class TebResult:
    mode: str                 # "track" | "stop" | "reverse" | "emergency"
    path: list[Point2D]
    v_cmd: float
    stop_dist: float
    lat_target: float
    min_dyn_gap: float
    min_static_gap: float
    cost: float
    n_feasible: int
    blocked_forward_motion: bool = False   # 无任何「前进移动」候选可行（只能停/退）
    reverse_len: float = 0.0
    label: str = ""


@dataclass
class _Profile:
    qt: float
    ltr: float
    xs: np.ndarray
    ys: np.ndarray
    hs: np.ndarray
    ss: np.ndarray
    kmax: float
    risk: float
    s_out: float  # 沿该剖面首次越出允许区域的弧长（inf 表示全程合法）


@dataclass
class _Cand:
    prof: _Profile | None
    kind: str   # "move" | "stop" | "reverse"
    vt: float
    s_t: np.ndarray
    v_t: np.ndarray
    rev_len: float = 0.0
    extra: dict = field(default_factory=dict)


def _ramp_profile(v0: float, vt: float, times: np.ndarray, a_up: float, a_dn: float) -> tuple[np.ndarray, np.ndarray]:
    """解析梯形速度剖面：从 v0 以限幅加/减速度过渡到 vt，返回 (s(t), v(t))。"""
    a = a_up if vt >= v0 else a_dn
    a = max(1e-3, a)
    t_r = abs(vt - v0) / a
    sgn = 1.0 if vt >= v0 else -1.0
    v_ramp = v0 + sgn * a * times
    s_ramp = v0 * times + 0.5 * sgn * a * times * times
    s_r = v0 * t_r + 0.5 * sgn * a * t_r * t_r
    v_t = np.where(times < t_r, v_ramp, vt)
    s_t = np.where(times < t_r, s_ramp, s_r + vt * (times - t_r))
    return np.maximum(s_t, 0.0), np.maximum(v_t, 0.0)


class TimedElasticBandPlanner:
    """滚动时域 TEB 局部规划器（每帧调用 `plan`）。"""

    def __init__(self, params: TebParams | None = None) -> None:
        self.p = params or TebParams()
        self._prev_qt: float = 0.0
        self.times = np.arange(0.0, self.p.horizon_s + self.p.hold_extend_s + 1e-6, self.p.dt)
        self.k_h = int(round(self.p.horizon_s / self.p.dt))

    def reset(self) -> None:
        self._prev_qt = 0.0

    # ------------------------------------------------------------------ 预测与距离
    def predict_npcs(
        self,
        npcs: Sequence[MovingNPCSample],
        now_t: float,
        now_frame: int,
        flow_fn: Callable[[float, float], tuple[float, float] | None] | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """NPC 时空预测：自身速度 + 已学车道流场混合外推，返回 (N,K,2) 位置与 (N,K) 航向。"""
        K = len(self.times)
        out_p: list[np.ndarray] = []
        out_h: list[np.ndarray] = []
        for nx, ny, nvx, nvy, t_last, f_last in npcs:
            spd = math.hypot(nvx, nvy)
            if spd < 0.6 or spd > 13.0:
                continue
            if now_t > 0.0 and t_last >= 0.0:
                age = now_t - t_last
                if age < -0.5 or age > 1.6:
                    continue
            else:
                age = max(0, now_frame - f_last) * 0.067
                if age > 1.6:
                    continue
            age = max(0.0, min(0.6, age))
            x, y = nx + nvx * age, ny + nvy * age
            vx, vy = nvx, nvy
            pos = np.empty((K, 2))
            hdg = np.empty(K)
            for k in range(K):
                pos[k, 0], pos[k, 1] = x, y
                hdg[k] = math.atan2(vy, vx)
                if flow_fn is not None:
                    fl = flow_fn(x, y)
                    if fl is not None:
                        fm = math.hypot(fl[0], fl[1])
                        if fm >= 1.2:
                            bx = 0.7 * vx + 0.3 * fl[0] * (spd / fm)
                            by = 0.7 * vy + 0.3 * fl[1] * (spd / fm)
                            bm = max(1e-6, math.hypot(bx, by))
                            vx, vy = bx * spd / bm, by * spd / bm
                x += vx * self.p.dt
                y += vy * self.p.dt
            out_p.append(pos)
            out_h.append(hdg)
        if not out_p:
            return np.zeros((0, K, 2)), np.zeros((0, K))
        return np.stack(out_p), np.stack(out_h)

    @staticmethod
    def _ego_circles(
        P: np.ndarray,
        H: np.ndarray,
        offsets: np.ndarray = EGO_CIRCLE_OFFSETS,
    ) -> np.ndarray:
        d = np.stack([np.cos(H), np.sin(H)], axis=-1)
        return P[..., None, :] + offsets[:, None] * d[..., None, :]

    @staticmethod
    def static_gap(
        P: np.ndarray,
        H: np.ndarray,
        boxes: np.ndarray,
        *,
        offsets: np.ndarray = EGO_CIRCLE_OFFSETS,
    ) -> np.ndarray:
        """自车多圆 vs 静态 OBB 有符号净距（负值=已重叠），返回形状同 P[..., 0]。"""
        if boxes.shape[0] == 0:
            return np.full(P.shape[:-1], np.inf)
        E = TimedElasticBandPlanner._ego_circles(P, H, offsets)  # (...,M,2)
        cx, cy, c, s, hx, hy = (boxes[:, i] for i in range(6))
        dx = E[..., None, 0] - cx
        dy = E[..., None, 1] - cy
        lx = np.abs(dx * c + dy * s) - hx
        ly = np.abs(-dx * s + dy * c) - hy
        outside = np.sqrt(np.maximum(lx, 0.0) ** 2 + np.maximum(ly, 0.0) ** 2)
        inside = np.minimum(np.maximum(lx, ly), 0.0)
        sd = outside + inside - EGO_R
        return sd.min(axis=(-1, -2))

    @staticmethod
    def dyn_gap(P: np.ndarray, H: np.ndarray, npc_p: np.ndarray, npc_h: np.ndarray) -> np.ndarray:
        """自车多圆 vs 同时刻 NPC 多圆净距，P:(C,K,2) npc_p:(N,K,2) -> (C,K)。"""
        if npc_p.shape[0] == 0:
            return np.full(P.shape[:-1], np.inf)
        E = TimedElasticBandPlanner._ego_circles(P, H)  # (C,K,4,2)
        nd = np.stack([np.cos(npc_h), np.sin(npc_h)], axis=-1)  # (N,K,2)
        Nc = npc_p[:, :, None, :] + NPC_CIRCLE_OFFSETS[:, None] * nd[:, :, None, :]  # (N,K,3,2)
        Nc_k = np.transpose(Nc, (1, 0, 2, 3))  # (K,N,3,2)
        diff = E[:, :, :, None, None, :] - Nc_k[None, :, None, :, :, :]
        dist = np.sqrt((diff ** 2).sum(-1))
        return dist.min(axis=(2, 3, 4)) - EGO_R - NPC_R

    @staticmethod
    def boxes_array(static_obs: Sequence[StaticBox2D], cx: float, cy: float, radius: float = 24.0) -> np.ndarray:
        rows = []
        for b in static_obs:
            if math.hypot(b.x - cx, b.y - cy) > radius + 0.5 * max(b.length, b.width):
                continue
            hl = 0.5 * max(0.5, min(60.0, float(b.length)))
            hw = 0.5 * max(0.3, min(60.0, float(b.width)))
            rows.append((b.x, b.y, math.cos(b.yaw_rad), math.sin(b.yaw_rad), hl, hw))
        return np.array(rows, dtype=float).reshape(-1, 6)

    # ------------------------------------------------------------------ 参考线
    def _build_ref(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        ref_path: Sequence[Point2D],
        ref_s: Sequence[float],
        hint: int,
        loop: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float] | None:
        if len(ref_path) < 2 or ref_s[-1] < 1.0:
            return None
        n = len(ref_path)
        proj = project_onto_path(ref_path, ref_s, ego_x, ego_y, hint, n if loop else 15, n if loop else 60)
        total = float(ref_s[-1])
        s0 = float(proj.s)
        L = self.p.ref_len_m
        pts: list[Point2D] = []
        k = 0
        while k * 0.5 <= L:
            s = s0 + k * 0.5
            if loop:
                s %= total
            elif s > total:
                break
            x, y, _ = point_at_arc_length(ref_path, ref_s, s)
            pts.append((x, y))
            k += 1
        if len(pts) < 3:
            return None
        h0 = math.atan2(pts[1][1] - pts[0][1], pts[1][0] - pts[0][0])
        nx0, ny0 = -math.sin(h0), math.cos(h0)
        q0 = (ego_x - pts[0][0]) * nx0 + (ego_y - pts[0][1]) * ny0
        e0 = wrap_pi(ego_yaw - h0)
        if abs(q0) > 3.8 or abs(e0) > 1.15:
            # 自车离参考线过远：用三次贝塞尔从当前位姿 G¹ 汇入参考线 6m 处，再继续沿参考线
            j = min(len(pts) - 2, 12)
            jx, jy = pts[j]
            jh = math.atan2(pts[j + 1][1] - jy, pts[j + 1][0] - jx)
            chord = math.hypot(jx - ego_x, jy - ego_y)
            arm = max(1.0, 0.38 * chord)
            lead, _ = sample_cubic_bezier(
                (ego_x, ego_y),
                (ego_x + arm * math.cos(ego_yaw), ego_y + arm * math.sin(ego_yaw)),
                (jx - arm * math.cos(jh), jy - arm * math.sin(jh)),
                (jx, jy),
                n_samples=max(8, int(chord / 0.5)),
            )
            pts = resample_polyline([*lead[:-1], *pts[j:]], step=0.5)
            q0, e0 = 0.0, 0.0
        R = np.array(pts, dtype=float)
        seg = np.diff(R, axis=0)
        hs = np.arctan2(seg[:, 1], seg[:, 0])
        hs = np.append(hs, hs[-1])
        ss = np.concatenate([[0.0], np.cumsum(np.hypot(seg[:, 0], seg[:, 1]))])
        return R, hs, ss, q0, e0

    def _profiles(
        self,
        R: np.ndarray,
        hs: np.ndarray,
        ss: np.ndarray,
        q0: float,
        e0: float,
        inside_fn: Callable[[float, float], float] | None,
        risk_fn: Callable[[float, float], float] | None,
        specs: Sequence[tuple[float, float]],
    ) -> list[_Profile]:
        nrm = np.stack([-np.sin(hs), np.cos(hs)], axis=-1)
        m0 = math.tan(max(-0.9, min(0.9, e0)))
        ref_ex = None
        if inside_fn is not None:
            ref_ex = np.array([max(0.0, float(inside_fn(float(R[i, 0]), float(R[i, 1])))) for i in range(len(R))])
        out: list[_Profile] = []
        for qt, ltr in specs:
            if abs(qt) < 1e-6 and abs(q0) <= 0.90:
                # 零横向偏移且已在参考线附近：严格忠实原始参考折线，绝不用 h10*ltr*m0 拉直弯道
                q = np.zeros_like(ss)
            else:
                u = np.clip(ss / max(0.5, ltr), 0.0, 1.0)
                h00 = 2 * u**3 - 3 * u**2 + 1
                h10 = u**3 - 2 * u**2 + u
                h01 = -2 * u**3 + 3 * u**2
                q = h00 * q0 + h10 * ltr * m0 + h01 * qt
            xy = R + q[:, None] * nrm
            d = np.diff(xy, axis=0)
            seg_len = np.hypot(d[:, 0], d[:, 1])
            if np.any(seg_len < 1e-4):
                continue
            hh = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
            hh = np.append(hh, hh[-1])
            sp = np.concatenate([[0.0], np.cumsum(seg_len)])
            kap = np.abs(np.diff(hh[:-1])) / np.maximum(0.2, seg_len[1:])
            kmax = float(kap[: max(1, int(12.0 / 0.5))].max()) if kap.size else 0.0
            if kmax > self.p.kappa_max * 1.15 and abs(qt) > 1e-6:
                continue
            risk = 0.0
            if risk_fn is not None:
                idx = range(0, len(xy), 2)
                risk = float(np.mean([risk_fn(float(xy[i, 0]), float(xy[i, 1])) for i in idx]))
            s_out = math.inf
            if inside_fn is not None and ref_ex is not None:
                # 边界规则：候选点不得比同弧长的参考线点更越界（参考线本身在场外的接近段照常可行）
                for i in range(len(xy)):
                    if float(inside_fn(float(xy[i, 0]), float(xy[i, 1]))) > ref_ex[i] + 0.3:
                        s_out = float(sp[i])
                        break
            out.append(_Profile(qt, ltr, xy[:, 0], xy[:, 1], hh, sp, kmax, risk, s_out))
        return out

    # ------------------------------------------------------------------ 评估
    def _evaluate(
        self,
        cands: list[_Cand],
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        boxes: np.ndarray,
        npc_p: np.ndarray,
        npc_h: np.ndarray,
        v_des: float,
    ) -> dict[str, np.ndarray]:
        C, K = len(cands), len(self.times)
        P = np.empty((C, K, 2))
        H = np.empty((C, K))
        for i, c in enumerate(cands):
            if c.kind == "reverse":
                P[i, :, 0] = ego_x - c.s_t * math.cos(ego_yaw)
                P[i, :, 1] = ego_y - c.s_t * math.sin(ego_yaw)
                H[i, :] = ego_yaw
            else:
                pr = c.prof
                assert pr is not None
                s_c = np.minimum(c.s_t, pr.ss[-1])
                P[i, :, 0] = np.interp(s_c, pr.ss, pr.xs)
                P[i, :, 1] = np.interp(s_c, pr.ss, pr.ys)
                H[i, :] = np.interp(s_c, pr.ss, pr.hs)
        st_gap = self.static_gap(P, H, boxes)                 # (C,K)
        dy_gap = self.dyn_gap(P, H, npc_p, npc_h)            # (C,K)
        thr = self.p.dyn_margin + np.minimum(self.p.dyn_margin_max_extra, self.p.dyn_margin_growth * self.times)
        # 静态：若当前时刻已贴近，允许「不再变近」的脱困候选（防止全体不可行死锁）
        st0 = st_gap[:, :1]
        st_thr = np.minimum(self.p.static_margin, st0 - 0.03)
        st_ok = np.all(st_gap >= st_thr, axis=1)
        dy_slack = (dy_gap - thr[None, :]).min(axis=1)
        dy_ok = dy_slack >= 0.0
        k_near = min(K, max(2, int(math.ceil(self.p.reverse_near_horizon_s / self.p.dt)) + 1))
        near_dy_ok = np.all(dy_gap[:, :k_near] >= thr[None, :k_near], axis=1)
        inside_ok = np.array(
            [True if c.prof is None else (float(c.s_t[-1]) < c.prof.s_out - 0.5) for c in cands]
        )
        feasible = st_ok & dy_ok & inside_ok

        cost = np.zeros(C)
        for i, c in enumerate(cands):
            prog = float(c.s_t[min(self.k_h, K - 1)]) / max(0.5, v_des * self.p.horizon_s)
            cst = -4.0 * min(1.2, prog)
            if c.prof is not None:
                cst += 0.30 * abs(c.prof.qt) + 0.6 * c.prof.kmax + 1.4 * c.prof.risk
                cst += 0.5 * (c.vt * c.vt * c.prof.kmax) / self.p.a_lat_evasive  # 偏好更小的横向加速度
                if abs(c.prof.qt - self._prev_qt) < 1e-6:
                    cst -= 0.25  # 同伦类滞回，防左右摇摆
                elif c.prof.qt * self._prev_qt < 0.0:
                    cst += 0.35
            if c.kind == "stop":
                cst += 0.6
            if c.kind == "reverse":
                cst += 3.0
            md = float(dy_gap[i].min())
            ms = float(st_gap[i].min())
            cst += 1.6 * math.exp(-max(0.0, md - 0.4) / 1.0) if math.isfinite(md) else 0.0
            cst += 0.8 * math.exp(-max(0.0, ms - 0.3) / 0.7) if math.isfinite(ms) else 0.0
            cost[i] = cst
        return {
            "feasible": feasible,
            "cost": cost,
            "dy_slack": dy_slack,
            "min_dy": dy_gap.min(axis=1),
            "min_st": st_gap.min(axis=1),
            "st_ok": st_ok,
            "inside_ok": inside_ok,
            "near_dy_ok": near_dy_ok,
        }

    # ------------------------------------------------------------------ 主入口
    def plan(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        ego_v: float,
        ref_path: Sequence[Point2D],
        ref_s: Sequence[float],
        hint: int,
        v_des: float,
        *,
        loop: bool = False,
        static_obs: Sequence[StaticBox2D] = (),
        moving_npcs: Sequence[MovingNPCSample] = (),
        now_t: float = 0.0,
        now_frame: int = 0,
        inside_fn: Callable[[float, float], float] | None = None,
        flow_fn: Callable[[float, float], tuple[float, float] | None] | None = None,
        risk_fn: Callable[[float, float], float] | None = None,
        allow_reverse: bool = True,
        lat_targets_override: Sequence[float] | None = None,
    ) -> TebResult | None:
        """`inside_fn(x, y)` 返回越界量（<=0 在允许区内，>0 为超出米数）。"""
        ref = self._build_ref(ego_x, ego_y, ego_yaw, ref_path, ref_s, hint, loop)
        if ref is None:
            return None
        R, hs, ss, q0, e0 = ref
        v_des = max(0.0, min(self.p.v_max, v_des))
        v0 = max(0.0, ego_v)
        boxes = self.boxes_array(static_obs, ego_x, ego_y)
        npc_p, npc_h = self.predict_npcs(moving_npcs, now_t, now_frame, flow_fn)

        lat_list = tuple(lat_targets_override) if lat_targets_override is not None else self.p.lat_targets
        specs = [(qt, ltr) for qt in lat_list for ltr in self.p.trans_lens]
        profs = self._profiles(R, hs, ss, q0, e0, inside_fn, risk_fn, specs)
        if not profs:
            return None

        def _cands_for(profiles: list[_Profile], fracs: Sequence[float], with_stop: bool) -> list[_Cand]:
            cl: list[_Cand] = []
            for pr in profiles:
                a_lat_eff = self.p.a_lat if abs(pr.qt) < 1e-6 else self.p.a_lat_evasive
                v_curve = math.sqrt(a_lat_eff / pr.kmax) if pr.kmax > 0.02 else self.p.v_max
                for fr in fracs:
                    vt = min(v_des * fr, v_curve)
                    if vt < 0.25:
                        continue
                    s_t, v_t = _ramp_profile(v0, vt, self.times, self.p.a_max, self.p.d_comf)
                    cl.append(_Cand(pr, "move", vt, s_t, v_t))
                if with_stop:
                    for dd in (self.p.d_comf, self.p.d_max):
                        s_t, v_t = _ramp_profile(v0, 0.0, self.times, self.p.a_max, dd)
                        cl.append(_Cand(pr, "stop", 0.0, s_t, v_t))
            return cl

        stop_profs = [pr for pr in profs if abs(pr.ltr - self.p.trans_lens[0]) < 1e-6]
        cands = _cands_for(profs, self.p.speed_fracs, False) + _cands_for(stop_profs, (), True)
        ev = self._evaluate(cands, ego_x, ego_y, ego_yaw, boxes, npc_p, npc_h, v_des)

        best = self._pick(ev)
        # 弹性带邻域细化（离散梯度下降一步）：若锁定直通道 lat_targets_override==(0.0,) 则跳过 dq 扩展防撞门柱
        skip_lat_refine = lat_targets_override is not None and len(lat_list) == 1 and abs(lat_list[0]) < 1e-6
        if (not skip_lat_refine) and best is not None and cands[best].kind == "move" and cands[best].prof is not None:
            b = cands[best]
            assert b.prof is not None
            nb_specs = [
                (b.prof.qt + dq, max(3.5, b.prof.ltr + dl))
                for dq in (-0.6, 0.0, 0.6)
                for dl in (-1.5, 0.0, 1.5)
                if not (dq == 0.0 and dl == 0.0)
            ]
            nb_profs = self._profiles(R, hs, ss, q0, e0, inside_fn, risk_fn, nb_specs)
            fr_b = b.vt / max(1e-3, v_des) if v_des > 1e-3 else 1.0
            nb_c = _cands_for(nb_profs, (fr_b, min(1.0, fr_b + 0.12), max(0.15, fr_b - 0.12)), False)
            if nb_c:
                ev2 = self._evaluate(nb_c, ego_x, ego_y, ego_yaw, boxes, npc_p, npc_h, v_des)
                j = self._pick(ev2)
                if j is not None and ev2["cost"][j] < ev["cost"][best] - 0.05:
                    cands = cands + nb_c
                    for key in ev:
                        ev[key] = np.concatenate([ev[key], ev2[key]])
                    best = len(cands) - len(nb_c) + j

        n_feas = int(ev["feasible"].sum())
        move_feasible = any(ev["feasible"][i] and c.kind == "move" for i, c in enumerate(cands))

        if best is None:
            near_safe_stops = [
                i
                for i, c in enumerate(cands)
                if c.kind == "stop" and bool(ev["st_ok"][i] and ev["inside_ok"][i] and ev["near_dy_ok"][i])
            ]
            if near_safe_stops:
                best_stop = max(near_safe_stops, key=lambda idx: float(ev["dy_slack"][idx]))
                return self._result(cands[best_stop], ev, best_stop, n_feas, True)
            # 停车都不安全 => NPC 会撞上静止的自车：优先评估倒车避让，否则选「最不差」候选
            rev_c = self._reverse_cands() if allow_reverse else []
            if rev_c:
                ev_r = self._evaluate(rev_c, ego_x, ego_y, ego_yaw, boxes, npc_p, npc_h, v_des)
                j = self._pick(ev_r)
                if j is not None:
                    c = rev_c[j]
                    return TebResult(
                        "reverse", [], 0.0, 0.0, 0.0, float(ev_r["min_dy"][j]), float(ev_r["min_st"][j]),
                        float(ev_r["cost"][j]), 0, True, reverse_len=c.rev_len, label="reverse_dyn",
                    )
            st_ok = ev["min_st"] >= -0.05
            score = np.where(st_ok, ev["dy_slack"], -1e9)
            best = int(np.argmax(score))
            res = self._result(cands[best], ev, best, n_feas, True)
            res.mode = "emergency"
            return res

        res = self._result(cands[best], ev, best, n_feas, not move_feasible)
        if cands[best].prof is not None:
            self._prev_qt = cands[best].prof.qt
        return res

    def plan_reverse_escape(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        *,
        prefer_steer_side: float = 0.0,
        static_obs: Sequence[StaticBox2D] = (),
        moving_npcs: Sequence[MovingNPCSample] = (),
        now_t: float = 0.0,
        now_frame: int = 0,
        flow_fn: Callable[[float, float], tuple[float, float] | None] | None = None,
        inside_fn: Callable[[float, float], float] | None = None,
        risk_fn: Callable[[float, float], float] | None = None,
    ) -> tuple[float, float]:
        """评估带转向/直线倒车脱困轨迹：在满足后方静物、4D 动态 NPC 及边界护栏的前提下，优先选出能把车头摆向开阔区间的转向倒车弧 `(L, steer_side)`。"""
        boxes = self.boxes_array(static_obs, ego_x, ego_y)
        npc_p, npc_h = self.predict_npcs(moving_npcs, now_t, now_frame, flow_fn)
        K = len(self.times)
        s_ramp, _ = _ramp_profile(0.0, self.p.reverse_speed, self.times, 0.65, 0.95)

        if abs(prefer_steer_side) > 0.1:
            pref_sgn = 1.0 if prefer_steer_side > 0.0 else -1.0
            sides = (pref_sgn, 0.0, -pref_sgn)
        else:
            sides = (0.0, 1.0, -1.0)
        lens = tuple(sorted(self.p.reverse_lens, reverse=True))
        specs: list[tuple[float, float]] = [(L, side) for L in lens for side in sides]
        C = len(specs)
        P_rev = np.empty((C, K, 2))
        H_rev = np.empty((C, K))
        S_rev = np.empty((C, K))
        sin0, cos0 = math.sin(ego_yaw), math.cos(ego_yaw)
        kap_base = max(0.05, float(getattr(self.p, "reverse_kappa", 0.22)))
        for i, (L, side) in enumerate(specs):
            s_t = np.minimum(s_ramp, L)
            S_rev[i, :] = s_t
            kap = kap_base * side
            if abs(kap) < 1e-6:
                P_rev[i, :, 0] = ego_x - s_t * cos0
                P_rev[i, :, 1] = ego_y - s_t * sin0
                H_rev[i, :] = ego_yaw
            else:
                h_t = ego_yaw - kap * s_t
                H_rev[i, :] = h_t
                P_rev[i, :, 0] = ego_x + (np.sin(h_t) - sin0) / kap
                P_rev[i, :, 1] = ego_y - (np.cos(h_t) - cos0) / kap

        st_all = self.static_gap(P_rev, H_rev, boxes, offsets=EGO_CIRCLE_OFFSETS)
        dy_all = self.dyn_gap(P_rev, H_rev, npc_p, npc_h)
        base_ex = max(0.0, float(inside_fn(ego_x, ego_y))) if inside_fn is not None else 0.0

        best_score = -float("inf")
        best_res = (0.0, 0.0)
        for i, (L, side) in enumerate(specs):
            s_t = S_rev[i]
            k_move = np.where(s_t > 0.08)[0]
            if k_move.size == 0:
                k_move = np.arange(1, K)
            rear_st = self.static_gap(
                P_rev[i : i + 1, k_move, :], H_rev[i : i + 1, k_move], boxes, offsets=EGO_REAR_CIRCLE_OFFSETS
            )
            if float(rear_st.min()) < self.p.static_margin:
                continue
            front_st_min = float(st_all[i, k_move].min())
            front_st_allow = min(0.16, float(st_all[i, 0]) - 0.06)
            if front_st_min < front_st_allow:
                continue
            k_end = min(K, int(math.ceil((L / max(0.3, self.p.reverse_speed) + 1.0) / self.p.dt)) + 1)
            if float(dy_all[i, :k_end].min()) < self.p.dyn_margin:
                continue
            if inside_fn is not None:
                out_of_bounds = False
                for kk in k_move:
                    if float(inside_fn(float(P_rev[i, kk, 0]), float(P_rev[i, kk, 1]))) > base_ex + 0.35:
                        out_of_bounds = True
                        break
                if out_of_bounds:
                    continue

            risk_pen = 0.0
            if risk_fn is not None:
                kf = int(k_move[-1])
                risk_pen = 2.8 * float(risk_fn(float(P_rev[i, kf, 0]), float(P_rev[i, kf, 1])))
            side_bonus = 0.0
            if abs(prefer_steer_side) > 0.1:
                if side * prefer_steer_side > 0.1:
                    side_bonus = 2.2
                elif abs(side) > 0.1:
                    side_bonus = -0.4
            elif abs(side) > 0.1:
                side_bonus = 0.4
            score = 1.6 * L + side_bonus - risk_pen
            if score > best_score:
                best_score = score
                best_res = (float(L), float(side))
        return best_res

    def plan_reverse_only(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        *,
        static_obs: Sequence[StaticBox2D] = (),
        moving_npcs: Sequence[MovingNPCSample] = (),
        now_t: float = 0.0,
        now_frame: int = 0,
        flow_fn: Callable[[float, float], tuple[float, float] | None] | None = None,
    ) -> float:
        """评估直线倒车脱困可行性（解决 `k=0` 车头贴近障碍必败死锁：只要求倒车退离过程不恶化且后半车身绝对安全）。"""
        boxes = self.boxes_array(static_obs, ego_x, ego_y)
        npc_p, npc_h = self.predict_npcs(moving_npcs, now_t, now_frame, flow_fn)
        rc = self._reverse_cands()
        C, K = len(rc), len(self.times)
        P_rev = np.empty((C, K, 2))
        H_rev = np.empty((C, K))
        cy, sy = math.cos(ego_yaw), math.sin(ego_yaw)
        for i, c in enumerate(rc):
            P_rev[i, :, 0] = ego_x - c.s_t * cy
            P_rev[i, :, 1] = ego_y - c.s_t * sy
            H_rev[i, :] = ego_yaw

        st_all = self.static_gap(P_rev, H_rev, boxes, offsets=EGO_CIRCLE_OFFSETS)
        dy_all = self.dyn_gap(P_rev, H_rev, npc_p, npc_h)
        best_len = 0.0
        for i, c in enumerate(rc):
            # 仅统计开始实质后退的 k >= 1 步；若后半车身有空间且倒车过程净距只增不减，则允许脱困！
            k_move = np.where(c.s_t > 0.08)[0]
            if k_move.size == 0:
                k_move = np.arange(1, K)
            rear_st = self.static_gap(
                P_rev[i : i + 1, k_move, :], H_rev[i : i + 1, k_move], boxes, offsets=EGO_REAR_CIRCLE_OFFSETS
            )
            if float(rear_st.min()) < self.p.static_margin:
                continue
            front_st_min = float(st_all[i, k_move].min())
            front_st_allow = min(0.18, float(st_all[i, 0]) - 0.05)
            if front_st_min < front_st_allow:
                continue
            # 动态窗口校验：仅覆盖实际倒车耗时 + 1.0s
            k_end = min(K, int(math.ceil((c.rev_len / max(0.3, self.p.reverse_speed) + 1.0) / self.p.dt)) + 1)
            if float(dy_all[i, :k_end].min()) < self.p.dyn_margin:
                continue
            best_len = max(best_len, c.rev_len)
        return best_len

    def _reverse_cands(self) -> list[_Cand]:
        out: list[_Cand] = []
        for L in self.p.reverse_lens:
            s_t, v_t = _ramp_profile(0.0, self.p.reverse_speed, self.times, 0.65, 0.95)
            s_t = np.minimum(s_t, L)
            out.append(_Cand(None, "reverse", -self.p.reverse_speed, s_t, v_t, rev_len=L))
        return out

    @staticmethod
    def _pick(ev: dict[str, np.ndarray]) -> int | None:
        feas = np.where(ev["feasible"])[0]
        if feas.size == 0:
            return None
        return int(feas[np.argmin(ev["cost"][feas])])

    def _result(self, c: _Cand, ev: dict[str, np.ndarray], i: int, n_feas: int, blocked: bool) -> TebResult:
        pr = c.prof
        assert pr is not None
        if c.kind == "stop":
            s_stop = float(c.s_t[-1])
            cut = max(0.6, s_stop)
            keep = pr.ss <= cut + 1e-6
            path = list(zip(pr.xs[keep].tolist(), pr.ys[keep].tolist()))
            if len(path) < 2:
                path = [(float(pr.xs[0]), float(pr.ys[0])), (float(pr.xs[1]), float(pr.ys[1]))]
            v_cmd = float(np.interp(0.4, self.times, c.v_t))
            return TebResult(
                "stop", path, v_cmd, s_stop, pr.qt, float(ev["min_dy"][i]), float(ev["min_st"][i]),
                float(ev["cost"][i]), n_feas, blocked, label="blocked" if blocked else "yield",
            )
        path = list(zip(pr.xs.tolist(), pr.ys.tolist()))
        return TebResult(
            "track", path, c.vt, float("inf"), pr.qt, float(ev["min_dy"][i]), float(ev["min_st"][i]),
            float(ev["cost"][i]), n_feas, blocked, label=f"q={pr.qt:+.1f}",
        )


__all__ = ["TebParams", "TebResult", "TimedElasticBandPlanner", "EGO_R", "NPC_R"]
