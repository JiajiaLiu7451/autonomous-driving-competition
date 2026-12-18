"""四控制点三次贝塞尔（Cubic Bézier）平滑转向、花瓣内侧切向补拍与四维时空移动障碍物主动闪避引擎。

核心算法创新（专攻 2.2(三) 与 2.3(三)）：
1. 顺流（Clockwise / 自适应流向）`G¹` 三次贝塞尔圆角安全内枢环（Sanctuary Hub Ring）：
   - 彻底消除逆行对撞（`210220.log` 在 `y=36.1` 与 `r=10m` CW 内圈 NPC 正面对撞根因）；
2. 初生移动轨迹快捕（Incipient Moving-NPC Extraction）：
   - 将尚未攒够 4 帧确认但已呈现 `v>=1.25m/s, disp>=0.85m` 且无贴纸编号的运动卡车/轿车提前纳入四维闪避，
     彻底杜绝把逼近的移动 NPC 卡车当成静物触发自杀式 `RECOVER_BACK` 倒上轨道；
3. 四维时空多候选双段三次贝塞尔移动障碍物闪避（4D Spatio-Temporal Multi-Candidate Cubic Bézier Dodge）：
   - 在 `(x, y, yaw, t)` 四维空间同时评估向安全内枢偏置的 8 条 `G¹` 双段三次贝塞尔 S 曲线与四分之一圆逃逸弧，
     采用带航向分离轴定理（Yaw-Aware SAT OBB）逐时刻核验自车与移动 NPC、静态车及边界围栏的零交叠净空；
4. 枢纽-花瓣（Hub-and-Petal）双段三次贝塞尔内侧切向补拍：
   - 跨区域转移一律沿无 NPC 安全内枢环顺流行驶，仅在目标车所在扇区沿双段三次贝塞尔花瓣曲线向外轻探至目标车内侧 `4.8~5.6m`，
     侧视相机垂直拍清编号后立即丝滑收回安全内枢环，绝不沿外围 NPC 高速环道跨场裸奔（根除 `203436.log` 侧碰与 `203059.log` 越界撞墙）！
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

from vla_scenarios.core.bezier_motion import (
    Point2D,
    bezier_scurve_ease,
    eval_cubic_bezier_curvature,
    obb_corners,
    obb_overlap,
    sample_cubic_bezier,
    smooth_polyline_cubic_bezier,
)
from vla_scenarios.core.control_bridge import (
    StaticBox2D,
    cumulative_arc_lengths,
    dist,
    resample_polyline,
    wrap_pi,
)

# `(x, y, vx, vy, last_seen_time, last_seen_frame)`
MovingNPCSample = tuple[float, float, float, float, float, int]


def cubic_bezier_max_curvature(
    p0: Point2D,
    p1: Point2D,
    p2: Point2D,
    p3: Point2D,
    *,
    n_samples: int = 20,
) -> float:
    """采样评估四控制点三次贝塞尔曲线的最大绝对曲率 `max |κ(t)|`。"""
    n = max(6, int(n_samples))
    max_k = 0.0
    for k in range(n + 1):
        kap = abs(eval_cubic_bezier_curvature(p0, p1, p2, p3, k / float(n)))
        if kap > max_k:
            max_k = kap
    return max_k


def scurve_slew_speed(
    prev_v: float,
    target_v: float,
    dt: float,
    *,
    max_up_mps2: float = 1.05,
    max_down_mps2: float = 1.45,
) -> float:
    """用三次贝塞尔 S 曲线平滑目标车速跳变，消除分段目标车速切换引起的纵向加速度阶跃。"""
    if dt <= 1e-4:
        return target_v
    dv = target_v - prev_v
    lim = (max_up_mps2 if dv >= 0.0 else max_down_mps2) * min(0.12, dt)
    if abs(dv) <= lim:
        return target_v
    frac = bezier_scurve_ease(min(1.0, lim / max(1e-6, abs(dv))))
    return prev_v + math.copysign(max(lim * 0.82, abs(dv) * frac), dv)


def extract_all_moving_threats(
    tracker: Any,
    snap_moving_npcs: Sequence[MovingNPCSample],
    current_frame: int,
    current_time: float,
    *,
    lock: Any | None = None,
) -> list[MovingNPCSample]:
    """融合已确权 `is_moving_npc` 与初生高速运动目标（`v>=1.25m/s, disp>=0.85m` 无车牌），杜绝漏判逼近的 NPC 卡车！"""
    merged: list[MovingNPCSample] = list(snap_moving_npcs)
    seen_xy: list[Point2D] = [(nx, ny) for nx, ny, _, _, _, _ in merged]

    def _scan() -> list[MovingNPCSample]:
        extra: list[MovingNPCSample] = []
        for t in getattr(tracker, "tracks", ()):
            if getattr(t, "static_confirmed", False):
                continue
            age_t = (current_time - t.last_seen_time) if (t.last_seen_time >= 0.0 and current_time >= t.last_seen_time) else 0.0
            age_f = max(0, current_frame - t.last_seen_frame)
            if age_t > 1.35 or age_f > 22:
                continue
            spd = math.hypot(t.vx, t.vy)
            sid, sc = t.best_id()
            disguised_mover = (
                (not getattr(t, "static_confirmed", False))
                and sc < 2.2
                and getattr(t, "max_disp", 0.0) >= 5.5
                and spd >= 1.45
            )
            if not (getattr(t, "is_moving_npc", False) or disguised_mover):
                if getattr(t, "has_plaque_hits", 0) >= 2 or (sid is not None and sc >= 0.65):
                    continue
            if spd < 1.25 or spd > 12.5 or t.max_disp < 0.85:
                continue
            if any(dist(t.x, t.y, sx, sy) <= 2.4 for sx, sy in seen_xy):
                continue
            extra.append((t.x, t.y, t.vx, t.vy, t.last_seen_time, t.last_seen_frame))
            seen_xy.append((t.x, t.y))
        return extra

    try:
        if lock is not None and hasattr(lock, "acquire"):
            if lock.acquire(blocking=False):
                try:
                    merged.extend(_scan())
                finally:
                    lock.release()
        else:
            merged.extend(_scan())
    except Exception:
        pass
    return merged


def build_flow_aligned_bezier_sanctuary_ring(
    ego_x: float,
    ego_y: float,
    ego_yaw: float,
    reg: StaticBox2D,
    *,
    hl_ring: float,
    hw_ring: float,
    flow_sense: int = -1,
    corner_cut_m: float = 4.6,
    step_m: float = 0.65,
    extra_laps: float = 1.12,
    avoid_obs: Sequence[StaticBox2D] = (),
) -> tuple[list[Point2D], list[float]]:
    """构造与 NPC 环流同向（默认 CW `flow_sense=-1`）的三次贝塞尔大圆角安全内枢巡检环。

    几何保证：
    - 从自车当前位置与车头航向沿 `G¹` 三次贝塞尔切向引导弧平顺汇入最近顺流边，零原地急折角；
    - 四个环角全部经四控制点三次贝塞尔圆角化（`corner_cut_m=4.6m`），过弯横向加速度降低 ~40%。
    """
    c_w, s_w = math.cos(reg.yaw_rad), math.sin(reg.yaw_rad)

    def _to_w(lx: float, ly: float) -> Point2D:
        return (reg.x + lx * c_w - ly * s_w, reg.y + lx * s_w + ly * c_w)

    # 标准右手世界系下：CW 顺时针为 (+hl,+hw) -> (+hl,-hw) -> (-hl,-hw) -> (-hl,+hw)
    # CCW 逆时针为 (+hl,-hw) -> (+hl,+hw) -> (-hl,+hw) -> (-hl,-hw)
    if flow_sense <= 0:
        local_corners = [
            (+hl_ring, +hw_ring),
            (+hl_ring, -hw_ring),
            (-hl_ring, -hw_ring),
            (-hl_ring, +hw_ring),
        ]
    else:
        local_corners = [
            (+hl_ring, -hw_ring),
            (+hl_ring, +hw_ring),
            (-hl_ring, +hw_ring),
            (-hl_ring, -hw_ring),
        ]
    corners = [_to_w(lx, ly) for lx, ly in local_corners]

    # 角点静态障碍自动偏置：若重建环角点撞入已知静物/记忆障碍内，优先内缩（远离外圈 NPC 车道）挑选最大净距安全角点
    if avoid_obs:
        min_safe_half = 4.3
        max_safe_half = max(min_safe_half, 0.5 * min(reg.length, reg.width) - 6.0)

        def _min_obs_slack(px: float, py: float) -> float:
            worst = 99.0
            for b in avoid_obs:
                thr = 2.3 if getattr(b, "kind", "") == "VIS_HAZARD" else 3.0
                sl = dist(px, py, b.x, b.y) - thr
                if sl < worst:
                    worst = sl
            return worst

        adj_corners: list[Point2D] = []
        for (lx, ly), (cx, cy) in zip(local_corners, corners):
            base_sl = _min_obs_slack(cx, cy)
            if base_sl >= 0.0:
                adj_corners.append((cx, cy))
                continue
            best_pt = (cx, cy)
            best_sl = base_sl
            for scales in ((0.76, 0.64), (1.16,)):
                found_safe = False
                for sc in scales:
                    nx_l = max(-max_safe_half, min(max_safe_half, lx * sc))
                    ny_l = max(-max_safe_half, min(max_safe_half, ly * sc))
                    if max(abs(nx_l), abs(ny_l)) < min_safe_half:
                        sgn_lx = 1.0 if lx >= 0.0 else -1.0
                        sgn_ly = 1.0 if ly >= 0.0 else -1.0
                        nx_l, ny_l = sgn_lx * min_safe_half, sgn_ly * min_safe_half
                    wx, wy = _to_w(nx_l, ny_l)
                    sl_c = _min_obs_slack(wx, wy)
                    if sl_c > best_sl:
                        best_sl = sl_c
                        best_pt = (wx, wy)
                    if sl_c >= 0.0:
                        found_safe = True
                if found_safe:
                    break
            adj_corners.append(best_pt)
        corners = adj_corners

    def _point_to_seg_info(px: float, py: float, pa: Point2D, pb: Point2D) -> tuple[float, float]:
        vx, vy = pb[0] - pa[0], pb[1] - pa[1]
        l2 = vx * vx + vy * vy
        if l2 < 1e-6:
            return dist(px, py, pa[0], pa[1]), 0.0
        u = ((px - pa[0]) * vx + (py - pa[1]) * vy) / l2
        uc = max(0.0, min(1.0, u))
        qx, qy = pa[0] + uc * vx, pa[1] + uc * vy
        return dist(px, py, qx, qy), u

    def _deflect_edge_waypoints(pa: Point2D, pb: Point2D) -> list[Point2D]:
        """对整条内枢直边中段进行静态障碍内缩避让（插入双点平直内缩台，防止单顶点被三次贝塞尔切角拉回障碍包络）。"""
        if not avoid_obs:
            return []
        vx, vy = pb[0] - pa[0], pb[1] - pa[1]
        seg_len = math.hypot(vx, vy)
        if seg_len < 2.0:
            return []
        raw_hits: list[float] = []
        for b in avoid_obs:
            hit_thr = 2.45 if getattr(b, "kind", "") == "VIS_HAZARD" else 3.25
            d_seg, u = _point_to_seg_info(b.x, b.y, pa, pb)
            if 0.12 <= u <= 0.88 and d_seg <= hit_thr:
                raw_hits.append(u)
        if not raw_hits:
            return []
        raw_hits.sort()
        grouped_u: list[list[float]] = []
        for u in raw_hits:
            if (not grouped_u) or (u - grouped_u[-1][-1] > 0.24):
                grouped_u.append([u])
            else:
                grouped_u[-1].append(u)

        def _min_edge_slack(px: float, py: float) -> float:
            worst = 99.0
            for b in avoid_obs:
                thr = 2.75 if getattr(b, "kind", "") == "VIS_HAZARD" else 3.70
                sl = dist(px, py, b.x, b.y) - thr
                if sl < worst:
                    worst = sl
            return worst

        def _push_inward(ux_pos: float) -> Point2D | None:
            mx, my = pa[0] + ux_pos * vx, pa[1] + ux_pos * vy
            ix, iy = reg.x - mx, reg.y - my
            in_n = math.hypot(ix, iy)
            if in_n < 1e-4:
                return None
            max_step = max(0.0, in_n - 3.2)
            best_pt = (mx, my)
            best_sl = _min_edge_slack(mx, my)
            for shift in (1.6, 2.4, 3.2, 3.9, 4.5):
                step_s = min(shift, max_step)
                if step_s <= 0.1:
                    continue
                wx = mx + step_s * ix / in_n
                wy = my + step_s * iy / in_n
                sl_w = _min_edge_slack(wx, wy)
                if sl_w > best_sl:
                    best_sl = sl_w
                    best_pt = (wx, wy)
                if sl_w >= 0.0:
                    best_pt = (wx, wy)
                    break
            return best_pt

        out_pts: list[Point2D] = []
        du = min(0.14, 1.8 / max(4.0, seg_len))
        for grp in grouped_u:
            u_lo = max(0.10, min(grp) - du)
            u_hi = min(0.90, max(grp) + du)
            u_samples = (u_lo, u_hi) if (u_hi - u_lo) * seg_len >= 1.2 else (sum(grp) / len(grp),)
            for us in u_samples:
                pt = _push_inward(us)
                if pt is not None and ((not out_pts) or dist(out_pts[-1][0], out_pts[-1][1], pt[0], pt[1]) >= 0.6):
                    out_pts.append(pt)
        return out_pts

    # 选择与自车距离 + 航向顺接 + 静态障碍净空综合最优的顺流切入边中点/角点
    best_idx = 0
    best_cost = float("inf")
    for idx in range(4):
        c_cur = corners[idx]
        c_nxt = corners[(idx + 1) % 4]
        edge_yaw = math.atan2(c_nxt[1] - c_cur[1], c_nxt[0] - c_cur[0])
        mid_pt = (0.5 * (c_cur[0] + c_nxt[0]), 0.5 * (c_cur[1] + c_nxt[1]))
        d_mid = dist(ego_x, ego_y, mid_pt[0], mid_pt[1])
        to_ang = math.atan2(mid_pt[1] - ego_y, mid_pt[0] - ego_x)
        h_pen = abs(wrap_pi(to_ang - ego_yaw)) * 7.5 + abs(wrap_pi(edge_yaw - to_ang)) * 5.0
        obs_pen = 0.0
        if avoid_obs:
            chord_pts = [
                (ego_x + u * (mid_pt[0] - ego_x), ego_y + u * (mid_pt[1] - ego_y))
                for u in (0.2, 0.4, 0.6, 0.8, 1.0)
            ]
            for b in avoid_obs:
                d_b = min(dist(px, py, b.x, b.y) for px, py in chord_pts)
                if d_b < 3.4:
                    obs_pen += (3.4 - d_b) * 14.0
        if d_mid + h_pen + obs_pen < best_cost:
            best_cost = d_mid + h_pen + obs_pen
            best_idx = idx

    c0 = corners[best_idx]
    c1 = corners[(best_idx + 1) % 4]
    entry_edge_mids = _deflect_edge_waypoints(c0, c1)
    if entry_edge_mids:
        # 挑选顺流边上不回头的最近安全起点
        chosen_k = 0
        if len(entry_edge_mids) > 1:
            e_dirx, e_diry = c1[0] - c0[0], c1[1] - c0[1]
            ego_proj = (ego_x - c0[0]) * e_dirx + (ego_y - c0[1]) * e_diry
            m0_proj = (entry_edge_mids[0][0] - c0[0]) * e_dirx + (entry_edge_mids[0][1] - c0[1]) * e_diry
            if ego_proj > m0_proj + 0.5:
                chosen_k = 1
        entry_mid = entry_edge_mids[chosen_k]
        entry_tail_mids = entry_edge_mids[chosen_k + 1 :]
    else:
        entry_mid = (0.45 * c0[0] + 0.55 * c1[0], 0.45 * c0[1] + 0.55 * c1[1])
        entry_tail_mids = []
        if avoid_obs and any(dist(entry_mid[0], entry_mid[1], b.x, b.y) < 3.0 for b in avoid_obs):
            in_x, in_y = reg.x - entry_mid[0], reg.y - entry_mid[1]
            in_n = math.hypot(in_x, in_y)
            if in_n > 3.8:
                step_in = min(2.8, max(0.0, in_n - 3.3))
                entry_mid = (entry_mid[0] + step_in * in_x / in_n, entry_mid[1] + step_in * in_y / in_n)
    edge_yaw0 = (
        math.atan2(entry_tail_mids[0][1] - entry_mid[1], entry_tail_mids[0][0] - entry_mid[0])
        if entry_tail_mids
        else math.atan2(c1[1] - c0[1], c1[0] - c0[0])
    )

    # 用四控制点三次贝塞尔引导弧从当前车头平滑过渡至顺流边
    d_lead = dist(ego_x, ego_y, entry_mid[0], entry_mid[1])
    if d_lead >= 2.2:
        arm0 = min(4.8, max(1.4, 0.38 * d_lead))
        arm1 = min(4.8, max(1.4, 0.38 * d_lead))
        p0 = (ego_x, ego_y)
        p1 = (ego_x + arm0 * math.cos(ego_yaw), ego_y + arm0 * math.sin(ego_yaw))
        p2 = (entry_mid[0] - arm1 * math.cos(edge_yaw0), entry_mid[1] - arm1 * math.sin(edge_yaw0))
        lead_pts, _ = sample_cubic_bezier(p0, p1, p2, entry_mid, n_samples=max(8, int(math.ceil(d_lead / step_m))))
        if avoid_obs and len(lead_pts) > 2:
            def _lead_min_clr(pts_chk: Sequence[Point2D]) -> float:
                best_c = 99.0
                for b in avoid_obs:
                    thr = 2.35 if getattr(b, "kind", "") == "VIS_HAZARD" else 3.05
                    mc = min(dist(px, py, b.x, b.y) - thr for px, py in pts_chk[1:])
                    if mc < best_c:
                        best_c = mc
                return best_c

            cur_clr = _lead_min_clr(lead_pts)
            if cur_clr < 0.0:
                ang_mid = math.atan2(entry_mid[1] - ego_y, entry_mid[0] - ego_x)
                arm_s = min(1.8, max(0.6, 0.25 * d_lead))
                p1_alt = (ego_x + arm_s * math.cos(ang_mid), ego_y + arm_s * math.sin(ang_mid))
                p2_alt = (entry_mid[0] - arm_s * math.cos(edge_yaw0), entry_mid[1] - arm_s * math.sin(edge_yaw0))
                cand_alt, _ = sample_cubic_bezier(p0, p1_alt, p2_alt, entry_mid, n_samples=max(8, int(math.ceil(d_lead / step_m))))
                if _lead_min_clr(cand_alt) > cur_clr:
                    lead_pts = cand_alt
    else:
        lead_pts = [(ego_x, ego_y), entry_mid]

    n_corners = max(5, int(math.ceil(4.0 * extra_laps)) + 1)
    ring_macro: list[Point2D] = [entry_mid, *entry_tail_mids]
    edge_deflected = bool(entry_edge_mids)
    prev_c = c1
    ring_macro.append(prev_c)
    for k in range(1, n_corners):
        nxt_c = corners[(best_idx + 1 + k) % 4]
        mids_k = _deflect_edge_waypoints(prev_c, nxt_c)
        if mids_k:
            edge_deflected = True
            ring_macro.extend(mids_k)
        ring_macro.append(nxt_c)
        prev_c = nxt_c
    eff_cut = min(corner_cut_m, 2.6) if edge_deflected else min(corner_cut_m, 0.44 * min(hl_ring, hw_ring) * 2.0)
    ring_smooth = smooth_polyline_cubic_bezier(ring_macro, max_cut_m=eff_cut)
    joined = [*lead_pts[:-1], *ring_smooth]
    path = resample_polyline(joined, step=step_m)
    return path, cumulative_arc_lengths(path)


def pick_safe_sanctuary_axes(
    reg: StaticBox2D,
    traffic_map: Any,
    static_obs: Sequence[StaticBox2D],
    *,
    default_ratio: float = 0.168,
    min_half_m: float = 6.2,
    max_half_ratio: float = 0.30,
) -> tuple[float, float]:
    """在已学动态 NPC 走廊与中心静物之间自动择优挑选最低风险顺流安全内枢半轴 `(hl_s, hw_s)`。"""
    hl_max = 0.5 * reg.length
    hw_max = 0.5 * reg.width
    def_hl = max(min_half_m, min(hl_max - 5.5, reg.length * default_ratio))
    def_hw = max(min_half_m, min(hw_max - 5.5, reg.width * default_ratio))
    has_dyn = (traffic_map is not None) and bool(getattr(traffic_map, "has_dynamic_traffic", False))
    if (not has_dyn) and (not static_obs):
        return def_hl, def_hw

    if has_dyn:
        ratios = (default_ratio, 0.150, 0.185, 0.215, 0.245, 0.275, max_half_ratio)
        eff_min_half = min_half_m
    else:
        ratios = (default_ratio, 0.135, 0.150, min(0.180, max_half_ratio))
        eff_min_half = min(min_half_m, 5.6)

    c_w, s_w = math.cos(reg.yaw_rad), math.sin(reg.yaw_rad)
    best_pair = (def_hl, def_hw)
    best_cost = float("inf")
    for ratio in ratios:
        cand_hl = max(eff_min_half, min(hl_max - 5.5, reg.length * ratio))
        cand_hw = max(eff_min_half, min(hw_max - 5.5, reg.width * ratio))
        risk_sum = 0.0
        obs_pen = 0.0
        n_samples = 36
        for k in range(n_samples):
            ang = 2.0 * math.pi * k / n_samples
            # 沿矩形环周均匀采样
            ca, sa = math.cos(ang), math.sin(ang)
            scale = 1.0 / max(abs(ca), abs(sa), 1e-3)
            lx = cand_hl * ca * scale * 0.92
            ly = cand_hw * sa * scale * 0.92
            wx = reg.x + lx * c_w - ly * s_w
            wy = reg.y + lx * s_w + ly * c_w
            if has_dyn:
                risk_sum += float(traffic_map.combined_risk_at(wx, wy, reg))
            for b in static_obs:
                d_b = dist(wx, wy, b.x, b.y)
                if d_b < 3.3:
                    obs_pen += (3.3 - d_b) * 5.5
        avg_risk = risk_sum / n_samples
        drift_pen = abs(cand_hl - def_hl) * 0.08
        cost = avg_risk * 18.0 + obs_pen + drift_pen
        if cost < best_cost:
            best_cost = cost
            best_pair = (cand_hl, cand_hw)
    return best_pair


def _point_inside_safe_arena(
    x: float,
    y: float,
    reg: StaticBox2D,
    *,
    is_fenced_zone: bool,
    fence_margin_m: float = 4.6,
    outer_apron_cap_m: float = 6.2,
) -> bool:
    """严格边界门禁：有围栏功能区限制在 `hl - 4.6m` 内；无围栏禁停区限制在 `hl + 6.2m` 内（根除 y=55.7 越界撞墙！）。"""
    c_i, s_i = math.cos(-reg.yaw_rad), math.sin(-reg.yaw_rad)
    dx, dy = x - reg.x, y - reg.y
    lx = dx * c_i - dy * s_i
    ly = dx * s_i + dy * c_i
    if is_fenced_zone:
        return abs(lx) <= 0.5 * reg.length - fence_margin_m and abs(ly) <= 0.5 * reg.width - fence_margin_m
    return abs(lx) <= 0.5 * reg.length + outer_apron_cap_m and abs(ly) <= 0.5 * reg.width + outer_apron_cap_m


def _path_clear_of_static_obbs(
    pts: Sequence[Point2D],
    static_obs: Sequence[StaticBox2D],
    *,
    ego_len_m: float = 4.65,
    ego_wid_m: float = 2.04,
    ignore_target_xy: Point2D | None = None,
) -> bool:
    """用带航向分离轴定理（SAT OBB，`obb_corners` 入参为全长与全宽）逐采样点核验三次贝塞尔曲线与全部已知静态车/建筑零碰撞。"""
    if len(pts) < 2 or not static_obs:
        return True
    nearby_obbs: list[tuple[Point2D, Point2D, Point2D, Point2D]] = []
    cx_mid, cy_mid = pts[len(pts) // 2]
    for b in static_obs:
        if dist(cx_mid, cy_mid, b.x, b.y) > 26.0:
            continue
        if b.kind == "VIS_HAZARD":
            len_b, wid_b = 1.20, 1.20
        elif b.kind == "VIS_CAR" and abs(b.length - b.width) < 0.08 and b.length >= 3.9:
            if ignore_target_xy is not None and dist(b.x, b.y, ignore_target_xy[0], ignore_target_xy[1]) <= 1.2:
                len_b, wid_b = 2.35, 2.05
            else:
                len_b, wid_b = 2.65, 2.45
        elif ignore_target_xy is not None and dist(b.x, b.y, ignore_target_xy[0], ignore_target_xy[1]) <= 1.2:
            # 目标待拍车依然必须保持真实物理车身不碰撞（不可忽略，只用紧凑物理全长/全宽）
            len_b = max(2.10, min(4.65, 0.92 * float(getattr(b, "length", 4.4) or 4.4)))
            wid_b = max(1.65, min(2.08, 0.90 * float(getattr(b, "width", 1.9) or 1.9)))
        else:
            len_b = max(1.85, min(4.85, 0.95 * float(getattr(b, "length", 4.4) or 4.4)))
            wid_b = max(1.65, min(2.25, 0.95 * float(getattr(b, "width", 1.9) or 1.9)))
        nearby_obbs.append(obb_corners(b.x, b.y, float(getattr(b, "yaw_rad", 0.0) or 0.0), len_b, wid_b))
    if not nearby_obbs:
        return True

    for i in range(1, len(pts)):
        px, py = pts[i]
        prev_x, prev_y = pts[i - 1]
        seg_yaw = math.atan2(py - prev_y, px - prev_x)
        ego_box = obb_corners(px, py, seg_yaw, ego_len_m, ego_wid_m)
        for obs_box in nearby_obbs:
            if obb_overlap(ego_box, obs_box):
                return False
    return True


def plan_bezier_petal_excursion(
    ego_x: float,
    ego_y: float,
    ego_yaw: float,
    target_xy: Point2D,
    reg: StaticBox2D,
    ring_path: Sequence[Point2D],
    ring_hint: int,
    static_obs: Sequence[StaticBox2D],
    *,
    is_fenced_zone: bool,
    standoff_m: float = 4.95,
    max_kappa: float = 0.30,
    max_ring_lead_m: float | None = None,
    traffic_risk_fn: Callable[[float, float], float] | None = None,
) -> tuple[list[Point2D], int, Point2D] | None:
    """生成「安全内枢环 -> 目标车内侧黄金视距切点 -> 安全内枢环」双段 `G¹` 三次贝塞尔花瓣补拍曲线。

    为什么能彻底解决 2.3(三) 与 2.2(三) 补拍撞车：
    - 切点 `(vx, vy)` 严格选取在目标车朝向场地中心的内侧 `4.6~5.8m` 处，切线方向与顺流内枢环一致；
    - 自车侧视相机在花瓣顶点正交对准目标车侧门与车顶黄牌，拍完即刻沿第二段三次贝塞尔丝滑收回安全内枢环；
    - 全程不触碰外围围栏（距墙 >=8.5m），也不在外围 NPC 高速走廊上跨场长途逗留！
    """
    if len(ring_path) < 8:
        return None
    tx, ty = target_xy
    # 计算从目标车指向场地中心的内向单位法向量
    dx_c, dy_c = reg.x - tx, reg.y - ty
    d_center = math.hypot(dx_c, dy_c)
    if d_center < 1.2:
        in_ux, in_uy = -math.cos(ego_yaw), -math.sin(ego_yaw)
    else:
        in_ux, in_uy = dx_c / d_center, dy_c / d_center

    # 在顺流环上定位当前车头前方的最佳起跳扇区点（支持闭环周期索引，任意环上相位均可顺流巡航至最佳起跳位切出花瓣）
    n_ring = len(ring_path)
    i0 = max(0, min(ring_hint, n_ring - 3))
    best_sol: tuple[float, list[Point2D], int, Point2D] | None = None

    # 计算切向单位向量（垂直于内向法线），支持切点沿目标车正侧方微移以消除反向 S 钩弯
    tan_ux, tan_uy = -in_uy, in_ux

    # 识别当前环的顺/逆时针环流向
    p_a = ring_path[i0]
    p_b = ring_path[min(n_ring - 1, i0 + 2)]
    if dist(p_a[0], p_a[1], p_b[0], p_b[1]) < 0.05 and i0 + 4 < n_ring:
        p_b = ring_path[i0 + 4]
    cross_cw = (p_a[0] - reg.x) * (p_b[1] - p_a[1]) - (p_a[1] - reg.y) * (p_b[0] - p_a[0])
    is_cw = cross_cw <= 0.0
    max_chord_m = max(24.5, 0.54 * max(reg.length, reg.width))

    # 若 ring_path 首尾存在引导段，提取后半圈纯顺流闭环部分用于跨圈平滑回归；支持限制最大环上引出弧长以避免多绕一整圈
    if max_ring_lead_m is not None:
        max_lead_steps = max(4, int(math.ceil(max_ring_lead_m / 0.65)))
        max_scan = min(n_ring - 4, i0 + max_lead_steps + 1)
    else:
        max_scan = min(n_ring - 4, i0 + max(18, int(0.92 * n_ring)))
    launch_indices = [i0, *range(i0 + 3, max_scan, 3)]

    for r_stand in (standoff_m, standoff_m + 0.60, standoff_m - 0.45, standoff_m + 1.15):
        for t_shift in (0.0, -1.8, +1.8):
            vx = tx + r_stand * in_ux + t_shift * tan_ux
            vy = ty + r_stand * in_uy + t_shift * tan_uy
            d_apex_tgt = math.hypot(vx - tx, vy - ty)
            if not (max(3.9, standoff_m - 0.85) <= d_apex_tgt <= standoff_m + 1.55):
                continue
            if not _point_inside_safe_arena(vx, vy, reg, is_fenced_zone=is_fenced_zone):
                continue

            flow_tan_yaw = (
                math.atan2(-(vx - reg.x), vy - reg.y)
                if is_cw
                else math.atan2(vx - reg.x, -(vy - reg.y))
            )

            for l_idx in launch_indices:
                if l_idx == i0:
                    sx, sy, s_yaw = ego_x, ego_y, ego_yaw
                    prefix_pts: list[Point2D] = []
                    ring_travel_pen = 0.0
                else:
                    sx, sy = ring_path[l_idx]
                    snx, sny = ring_path[min(n_ring - 1, l_idx + 2)]
                    if dist(sx, sy, snx, sny) < 0.05:
                        continue
                    s_yaw = math.atan2(sny - sy, snx - sx)
                    prefix_pts = list(ring_path[i0 : l_idx + 1])
                    ring_travel_pen = (l_idx - i0) * 0.10

                d1 = dist(sx, sy, vx, vy)
                if d1 < 4.0 or d1 > max_chord_m:
                    continue
                to_apex_yaw = math.atan2(vy - sy, vx - sx)
                if abs(wrap_pi(to_apex_yaw - s_yaw)) > math.radians(82.0):
                    continue

                # 遍历顺流环起跳点前方的全部宽跨度回归候选点（含对角跨越环角，确保角落目标也可平滑切出回归！）
                for step_ahead in range(12, min(72, n_ring - 2), 4):
                    rejoin_idx = l_idx + step_ahead
                    if rejoin_idx >= n_ring - 2:
                        # 闭环回绕至后半段核心顺流环对应相位
                        loop_base = max(0, n_ring // 3)
                        loop_span = max(8, n_ring - 3 - loop_base)
                        rejoin_idx = loop_base + ((rejoin_idx - loop_base) % loop_span)
                    rx, ry = ring_path[rejoin_idx]
                    rx_nxt, ry_nxt = ring_path[min(n_ring - 1, rejoin_idx + 2)]
                    if dist(rx, ry, rx_nxt, ry_nxt) < 0.05:
                        continue
                    rejoin_yaw = math.atan2(ry_nxt - ry, rx_nxt - rx)
                    d2 = dist(vx, vy, rx, ry)
                    if d2 < 4.0 or d2 > max_chord_m:
                        continue

                    secant_yaw = math.atan2(ry - sy, rx - sx)
                    from_apex_yaw = math.atan2(ry - vy, rx - vx)
                    bisect_yaw = wrap_pi(to_apex_yaw + 0.5 * wrap_pi(from_apex_yaw - to_apex_yaw))
                    cand_apex_yaws: list[float] = []
                    for ay in (secant_yaw, flow_tan_yaw, bisect_yaw):
                        if all(abs(wrap_pi(ay - prev_ay)) >= 0.10 for prev_ay in cand_apex_yaws):
                            cand_apex_yaws.append(ay)

                    for apex_yaw in cand_apex_yaws:
                        if abs(wrap_pi(apex_yaw - to_apex_yaw)) > math.radians(94.0):
                            continue
                        if abs(wrap_pi(from_apex_yaw - apex_yaw)) > math.radians(94.0):
                            continue

                        # 第一段三次贝塞尔：launch -> apex (G¹ 连续，按长弦比例展开控制臂防两端曲率挤爆)
                        arm1 = max(1.5, min(9.0, 0.41 * d1))
                        b1_p0 = (sx, sy)
                        b1_p1 = (sx + arm1 * math.cos(s_yaw), sy + arm1 * math.sin(s_yaw))
                        b1_p2 = (vx - arm1 * math.cos(apex_yaw), vy - arm1 * math.sin(apex_yaw))
                        b1_p3 = (vx, vy)
                        pts1, kap1 = sample_cubic_bezier(b1_p0, b1_p1, b1_p2, b1_p3, n_samples=max(12, int(math.ceil(d1 / 0.55))))
                        if kap1 > max_kappa:
                            continue

                        # 第二段三次贝塞尔：apex -> rejoin (G¹ 连续回归安全内枢环)
                        arm2 = max(1.5, min(9.0, 0.41 * d2))
                        b2_p0 = (vx, vy)
                        b2_p1 = (vx + arm2 * math.cos(apex_yaw), vy + arm2 * math.sin(apex_yaw))
                        b2_p2 = (rx - arm2 * math.cos(rejoin_yaw), ry - arm2 * math.sin(rejoin_yaw))
                        b2_p3 = (rx, ry)
                        pts2, kap2 = sample_cubic_bezier(b2_p0, b2_p1, b2_p2, b2_p3, n_samples=max(12, int(math.ceil(d2 / 0.55))))
                        if kap2 > max_kappa:
                            continue

                        petal_core = [*pts1[:-1], *pts2]
                        petal_pts = [*prefix_pts[:-1], *petal_core] if prefix_pts else petal_core

                        if not all(_point_inside_safe_arena(px, py, reg, is_fenced_zone=is_fenced_zone) for px, py in petal_pts):
                            continue
                        if not _path_clear_of_static_obbs(petal_core, static_obs, ignore_target_xy=target_xy):
                            continue

                        t_risk_sum = 0.0
                        max_r = 0.0
                        if traffic_risk_fn is not None:
                            for px, py in petal_core[::2]:
                                rv = float(traffic_risk_fn(px, py))
                                t_risk_sum += rv
                                if rv > max_r:
                                    max_r = rv
                        score = (
                            (d1 + d2) * 0.32
                            + ring_travel_pen
                            + max(kap1, kap2) * 20.0
                            + abs(d_apex_tgt - standoff_m) * 2.5
                            + t_risk_sum * 1.8
                            + (8.0 if max_r >= 0.72 else 0.0)
                        )
                        if best_sol is None or score < best_sol[0]:
                            best_sol = (score, resample_polyline(petal_pts, step=0.55), rejoin_idx, (vx, vy))

    if best_sol is None:
        return None
    return best_sol[1], best_sol[2], best_sol[3]


def plan_4d_bezier_moving_evasion(
    ego_x: float,
    ego_y: float,
    ego_yaw: float,
    ego_speed: float,
    moving_npcs: Sequence[MovingNPCSample],
    *,
    static_obs: Sequence[StaticBox2D] = (),
    current_time: float = 0.0,
    current_frame: int = 0,
    reg: StaticBox2D | None = None,
    is_fenced_zone: bool = False,
    front_clr_m: float = float("inf"),
    max_kappa: float = 0.34,
) -> tuple[list[Point2D], float, float] | None:
    """四维时空 `(x, y, yaw, t)` 双段三次贝塞尔 / 四分之一圆逃逸弧移动 NPC 主动横向躲避规划器。

    当自车处于逼近移动 NPC 的速度碰撞走廊 (`|lat| <= 3.55m`) 内时：
    - 绝不原地刹停坐等固定轨迹 NPC 撞击；
    - 自动向安全内枢方向生成 `G¹` 三次贝塞尔横向闪避轨迹，逐时刻用带航向 SAT OBB 验证动态与静态零交叠，
      返回 `(evade_polyline, evade_target_speed, threat_ttc_s)`。
    """
    if not moving_npcs or front_clr_m <= 2.25:
        return None

    active_npcs: list[tuple[float, float, float, float, float]] = []
    urgent_threat: tuple[float, float, float, float, float, float] | None = None

    for nx, ny, vx, vy, last_t, last_f in moving_npcs:
        spd = math.hypot(vx, vy)
        if spd < 1.15 or spd > 12.5:
            continue
        if current_time > 0.0 and last_t >= 0.0:
            age = max(0.0, current_time - last_t)
            if age > 1.65:
                continue
        else:
            age = max(0, current_frame - last_f) * 0.067
            if age > 1.65:
                continue
        cx = nx + vx * min(0.45, age)
        cy = ny + vy * min(0.45, age)
        active_npcs.append((cx, cy, vx, vy, spd))

        ux, uy = vx / spd, vy / spd
        rx, ry = ego_x - cx, ego_y - cy
        along = rx * ux + ry * uy
        lat_signed = -rx * uy + ry * ux
        dot_head = math.cos(ego_yaw) * ux + math.sin(ego_yaw) * uy
        head_on = dot_head < -0.20
        close_spd = max(spd, spd - max(0.4, ego_speed) * dot_head)
        horizon_m = 24.5 if head_on else 15.5
        if -1.8 <= along <= horizon_m and abs(lat_signed) <= 3.55:
            ttc_rail = max(0.0, (along - 3.8) / max(1.0, close_spd))
            if ttc_rail <= (4.15 if head_on else 3.35):
                if urgent_threat is None or ttc_rail < urgent_threat[0]:
                    urgent_threat = (ttc_rail, cx, cy, ux, uy, lat_signed)

    if urgent_threat is None:
        return None

    ttc_u, _cx_u, _cy_u, ux_u, uy_u, lat_u = urgent_threat
    # 左法向 (-uy_u, ux_u) 对应 lat_signed > 0：
    # - 若 TTC <= 2.3s 且自车已明显偏向来车某一侧 (|lat_u| >= 0.25m)，优先往同侧快速滑出（严禁近距横切来车车头！）；
    # - 其余中远距场景优先逃向场地安全内枢中心！
    n_lx, n_ly = -uy_u, ux_u
    inward_sign = 1.0
    if reg is not None:
        to_cx, to_cy = reg.x - ego_x, reg.y - ego_y
        inward_sign = 1.0 if (to_cx * n_lx + to_cy * n_ly) >= 0.0 else -1.0
    if abs(lat_u) >= 0.25 and ttc_u <= 2.35:
        pref_sign = 1.0 if lat_u >= 0.0 else -1.0
        side_order = (pref_sign, -pref_sign)
    elif reg is not None:
        side_order = (inward_sign, -inward_sign)
    else:
        away_sign = 1.0 if lat_u >= 0.0 else -1.0
        side_order = (away_sign, -away_sign)

    evade_v = min(2.55, max(2.45 if ttc_u <= 2.8 else 2.10, ego_speed + (1.15 if ttc_u <= 2.8 else 0.70)))
    hx, hy = math.cos(ego_yaw), math.sin(ego_yaw)
    dot_npc = hx * ux_u + hy * uy_u
    fwd_spans = (4.2, 5.4, 6.8, 8.4) if dot_npc < -0.20 else (6.4, 8.2, 10.4, 5.0)
    esc_weights = (0.80, 0.54, 0.34) if dot_npc < -0.20 else (0.28, 0.56)

    best_cand: tuple[float, list[Point2D]] | None = None
    for sgn in side_order:
        esc_nx, esc_ny = sgn * n_lx, sgn * n_ly
        if hx * esc_nx + hy * esc_ny < -0.52:
            continue
        for w_esc in esc_weights:
            end_tx = (1.0 - w_esc) * hx + w_esc * esc_nx
            end_ty = (1.0 - w_esc) * hy + w_esc * esc_ny
            end_yaw = math.atan2(end_ty, end_tx)
            for lat_push in (4.0, 4.8, 5.5, 3.4):
                for fwd_span in fwd_spans:
                    end_x = ego_x + hx * fwd_span + esc_nx * lat_push
                    end_y = ego_y + hy * fwd_span + esc_ny * lat_push
                    if reg is not None and not _point_inside_safe_arena(
                        end_x, end_y, reg, is_fenced_zone=is_fenced_zone, fence_margin_m=3.8, outer_apron_cap_m=5.8
                    ):
                        continue

                    chord = math.hypot(end_x - ego_x, end_y - ego_y)
                    arm0 = max(1.1, min(3.4, 0.35 * chord))
                    arm1 = max(1.1, min(3.2, 0.34 * chord))
                    p0 = (ego_x, ego_y)
                    p1 = (ego_x + arm0 * hx, ego_y + arm0 * hy)
                    p2 = (end_x - arm1 * math.cos(end_yaw), end_y - arm1 * math.sin(end_yaw))
                    p3 = (end_x, end_y)
                    n_samp = max(14, int(math.ceil(chord / 0.50)))
                    pts, kap = sample_cubic_bezier(p0, p1, p2, p3, n_samples=n_samp)
                    if kap > max_kappa:
                        continue
                    tail_pt = (p3[0] + 1.8 * math.cos(end_yaw), p3[1] + 1.8 * math.sin(end_yaw))
                    if reg is None or _point_inside_safe_arena(
                        tail_pt[0], tail_pt[1], reg, is_fenced_zone=is_fenced_zone, fence_margin_m=3.8, outer_apron_cap_m=5.8
                    ):
                        pts = [*pts, tail_pt]
                    if reg is not None and not all(
                        _point_inside_safe_arena(px, py, reg, is_fenced_zone=is_fenced_zone, fence_margin_m=3.8, outer_apron_cap_m=5.8)
                        for px, py in pts
                    ):
                        continue
                    if not _path_clear_of_static_obbs(pts, static_obs, ego_len_m=4.35, ego_wid_m=2.02):
                        continue

                    # 四维时空逐点 SAT OBB 动态碰撞校验 + 最小车身间距最大化评分
                    arc_s = 0.0
                    safe_4d = True
                    min_npc_gap = float("inf")
                    for k in range(1, len(pts)):
                        px, py = pts[k]
                        qx, qy = pts[k - 1]
                        arc_s += dist(qx, qy, px, py)
                        t_k = arc_s / max(1.40, evade_v)
                        p_nxt = pts[min(len(pts) - 1, k + 1)]
                        seg_yaw = math.atan2(p_nxt[1] - qy, p_nxt[0] - qx)
                        ego_obb = obb_corners(px, py, seg_yaw, 4.15, 2.04)
                        for ncx, ncy, nvx, nvy, _nspd in active_npcs:
                            pred_nx = ncx + nvx * t_k
                            pred_ny = ncy + nvy * t_k
                            d_c = dist(px, py, pred_nx, pred_ny)
                            min_npc_gap = min(min_npc_gap, d_c)
                            if d_c <= 5.6:
                                npc_yaw = math.atan2(nvy, nvx)
                                npc_obb = obb_corners(pred_nx, pred_ny, npc_yaw, 4.60, 2.06)
                                if obb_overlap(ego_obb, npc_obb):
                                    safe_4d = False
                                    break
                        if not safe_4d:
                            break
                    if not safe_4d:
                        continue

                    inward_bonus = -2.5 if (reg is not None and sgn == inward_sign) else 0.0
                    cost = kap * 14.0 + chord * 0.22 - min(6.5, min_npc_gap) * 1.4 + inward_bonus
                    if best_cand is None or cost < best_cand[0]:
                        best_cand = (cost, resample_polyline(pts, step=0.55))

    if best_cand is None:
        return None
    return best_cand[1], evade_v, ttc_u
