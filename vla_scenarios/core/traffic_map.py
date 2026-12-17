"""在线动态移动车辆轨迹走廊学习与间隙同步避障模块（100% 在线自学习，零场景坐标硬编码）。

核心原理：
1. 阶段一（安全巡检/观察）实时记录全部移动 NPC 的世界系轨迹线段，栅格化为 2D 交通风险热力图
   与单元格主流行驶速度场 `(flow_vx, flow_vy)`；
2. 自动分析已学 NPC 轨迹分布，在目标区域内择优计算远离 NPC 车道的安全巡检环（无 NPC 静态场景
   自动保持默认外围黄金 OCR 环；动态场景自动偏移至无 NPC 通道）；
3. 阶段二将交通风险热力图接入 `CampusPlanner2D` A* 软代价层，长途转场全程避开 NPC 车道；
   仅在必须垂直穿越 NPC 车道补拍目标车前，先在无 NPC 侧等待安全时间间隙 (`TTC > 3.2s`) 再快穿读牌。
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

from .control_bridge import StaticBox2D, dist


@dataclass
class _TrafficCell:
    risk: float = 0.0
    hits: int = 0
    vx_sum: float = 0.0
    vy_sum: float = 0.0

    @property
    def flow(self) -> tuple[float, float]:
        if self.hits <= 0:
            return (0.0, 0.0)
        return (self.vx_sum / self.hits, self.vy_sum / self.hits)


class DynamicTrafficMap:
    """在线移动 NPC 轨迹地图：学习 NPC 运行走廊、自动偏移安全巡检环、评估穿越时间间隙。"""

    def __init__(
        self,
        *,
        cell_size_m: float = 1.0,
        corridor_core_m: float = 1.45,
        corridor_outer_m: float = 3.0,
    ) -> None:
        self.cell_size_m = max(0.5, float(cell_size_m))
        self.corridor_core_m = max(0.8, float(corridor_core_m))
        self.corridor_outer_m = max(self.corridor_core_m + 0.4, float(corridor_outer_m))
        self._track_hist: dict[int, list[tuple[float, float, float, float, float, float | None]]] = defaultdict(list)
        self._track_path_len: dict[int, float] = defaultdict(float)
        self._cells: dict[tuple[int, int], _TrafficCell] = {}
        # 已学习的定向移动轨迹段: (x0, y0, x1, y1, vx, vy, speed) 与对应的近景可靠性权重
        self.segments: list[tuple[float, float, float, float, float, float, float]] = []
        self._segment_weights: list[float] = []
        self.sample_points: list[tuple[float, float]] = []
        self.total_path_len_m: float = 0.0
        self._speed_sum: float = 0.0
        self._speed_cnt: int = 0

    @staticmethod
    def _depth_weight(obs_depth: float | None) -> float:
        """按单目观测深度赋予轨迹段可靠性权重（<=8.5m 近景精确权重 1.0，>10.5m 远距外偏大幅降权，>12.5m 拒收）。"""
        if obs_depth is None:
            return 1.0
        if obs_depth <= 8.5:
            return 1.0
        if obs_depth <= 10.5:
            return 0.45
        if obs_depth <= 12.5:
            return 0.12
        return 0.0

    @staticmethod
    def _weighted_quantile(items: Sequence[tuple[float, float]], q: float = 0.5) -> float:
        ordered = sorted(items, key=lambda kv: kv[0])
        n = len(ordered)
        if n == 1:
            return ordered[0][0]
        w0 = ordered[0][1]
        if all(abs(w - w0) <= 1e-6 for _, w in ordered):
            idx = int(min(n - 1, max(0, q * n)))
            return ordered[idx][0]
        tot_w = sum(max(1e-6, w) for _, w in ordered)
        target = max(0.0, min(1.0, q)) * tot_w
        acc = 0.0
        for val, w in ordered:
            acc += max(1e-6, w)
            if acc >= target:
                return val
        return ordered[-1][0]

    def _seg_weights_aligned(self) -> list[float]:
        if len(self._segment_weights) == len(self.segments):
            return self._segment_weights
        return [1.0] * len(self.segments)

    def _key(self, x: float, y: float) -> tuple[int, int]:
        return (int(math.floor(x / self.cell_size_m)), int(math.floor(y / self.cell_size_m)))

    @property
    def has_dynamic_traffic(self) -> bool:
        """是否已确权场内存在活跃动态 NPC 交通流（真实追踪要求单车连续里程 >=4.8m 且总里程 >=7.5m，彻底杜绝 3 辆外围静车各抖 2.8m 凑够 8.7m 误亮动态模式！）。"""
        if self._track_path_len:
            return (
                len(self.segments) >= 4
                and self.total_path_len_m >= 7.5
                and max(self._track_path_len.values()) >= 4.8
            )
        return len(self.segments) >= 3 and self.total_path_len_m >= 5.5

    @property
    def mean_npc_speed(self) -> float:
        if self._speed_cnt <= 0:
            return 0.0
        return self._speed_sum / self._speed_cnt

    def record_npc_sample(
        self,
        track_id: int,
        x: float,
        y: float,
        vx: float,
        vy: float,
        timestamp: float,
        *,
        obs_depth: float | None = None,
    ) -> None:
        """记录一条活跃移动 NPC 观测，自动连线并光栅化写入 2D 交通风险热力图（带深度加权抗单目远距外偏）。"""
        spd = math.hypot(vx, vy)
        if spd < 1.2:
            return
        if obs_depth is not None and obs_depth > 12.5:
            return
        hist = self._track_hist[track_id]
        if hist:
            px, py, _, _, pt, p_dep = hist[-1]
            dt = timestamp - pt
            step = dist(x, y, px, py)
            # 15Hz 高频下按 >=0.18s / >=0.45m 采样锚点连线，彻底过滤单帧单目抖动伪线段
            if dt < 0.18 or step < 0.45:
                return
            if 0.18 <= dt <= 2.0 and 0.45 <= step <= 9.0:
                seg_vx = (x - px) / dt
                seg_vy = (y - py) / dt
                seg_spd = math.hypot(seg_vx, seg_vy)
                if 1.4 <= seg_spd <= 12.0:
                    if obs_depth is not None and p_dep is not None:
                        seg_depth: float | None = max(obs_depth, p_dep)
                    elif obs_depth is not None:
                        seg_depth = obs_depth
                    else:
                        seg_depth = p_dep
                    w_seg = self._depth_weight(seg_depth)
                    if w_seg > 0.0:
                        self._track_path_len[track_id] += step
                        self._add_segment(px, py, x, y, seg_vx, seg_vy, seg_spd, weight=w_seg)
        hist.append((x, y, vx, vy, timestamp, obs_depth))
        if len(hist) > 80:
            del hist[:-80]

    def _add_segment(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        vx: float,
        vy: float,
        spd: float,
        *,
        weight: float = 1.0,
    ) -> None:
        seg_len = dist(x0, y0, x1, y1)
        w_eff = max(0.05, float(weight))
        self.segments.append((x0, y0, x1, y1, vx, vy, spd))
        self._segment_weights.append(w_eff)
        if len(self.segments) > 450:
            del self.segments[:-450]
            del self._segment_weights[:-450]
        self.total_path_len_m += seg_len
        self._speed_sum += spd
        self._speed_cnt += 1

        # 沿轨迹段以 0.7m 采样，光栅化膨胀写入 2D 风险图（远距低权段适度抑制热力图外溢，近景高权段满权写入）
        r_scale = 1.0 if w_eff >= 0.40 else (0.58 + 0.42 * min(1.0, w_eff))
        n_pts = max(2, int(math.ceil(seg_len / 0.7)) + 1)
        pad_cells = int(math.ceil(self.corridor_outer_m / self.cell_size_m))
        for k in range(n_pts):
            t = k / float(n_pts - 1)
            sx = x0 + (x1 - x0) * t
            sy = y0 + (y1 - y0) * t
            if k == 0 or k == n_pts - 1 or (k % 2 == 0):
                self.sample_points.append((sx, sy))
                if len(self.sample_points) > 1200:
                    del self.sample_points[:-1200]
            cix, ciy = self._key(sx, sy)
            for dx_i in range(-pad_cells, pad_cells + 1):
                for dy_i in range(-pad_cells, pad_cells + 1):
                    ix, iy = cix + dx_i, ciy + dy_i
                    cx = (ix + 0.5) * self.cell_size_m
                    cy = (iy + 0.5) * self.cell_size_m
                    d = dist(sx, sy, cx, cy)
                    if d > self.corridor_outer_m:
                        continue
                    if d <= self.corridor_core_m:
                        r_val = 1.0 * r_scale
                    else:
                        r_val = r_scale * max(
                            0.0,
                            1.0 - (d - self.corridor_core_m) / max(0.1, self.corridor_outer_m - self.corridor_core_m),
                        )
                    cell = self._cells.get((ix, iy))
                    if cell is None:
                        cell = _TrafficCell(risk=r_val, hits=1, vx_sum=vx, vy_sum=vy)
                        self._cells[(ix, iy)] = cell
                    else:
                        if r_val > cell.risk:
                            cell.risk = r_val
                        if d <= self.corridor_core_m + 0.4:
                            cell.hits += 1
                            cell.vx_sum += vx
                            cell.vy_sum += vy

    def traffic_risk_at(self, x: float, y: float) -> float:
        """O(1) 查询世界坐标 `(x, y)` 处已学 NPC 轨迹风险 `[0.0, 1.0]`。"""
        cell = self._cells.get(self._key(x, y))
        return cell.risk if cell is not None else 0.0

    def dominant_flow_at(self, x: float, y: float) -> tuple[float, float] | None:
        """查询 `(x, y)` 处 NPC 走廊主流行驶速度向量 `(vx, vy)`。"""
        cell = self._cells.get(self._key(x, y))
        if cell is None or cell.hits <= 0:
            return None
        return cell.flow

    def estimate_npc_flow_sense(self, reg: StaticBox2D) -> int:
        """估算区域周围 NPC 环流的绕行方向：`+1`=逆时针(CCW)，`-1`=顺时针(CW)，`0`=样本不足或非环流。"""
        if len(self.segments) < 4:
            return 0
        hl_max, hw_max = 0.5 * reg.length + 3.0, 0.5 * reg.width + 3.0
        cross_sum = 0.0
        w_sum = 0.0
        cnt = 0
        c, s = math.cos(-reg.yaw_rad), math.sin(-reg.yaw_rad)
        weights = self._seg_weights_aligned()
        for (x0, y0, x1, y1, vx, vy, spd), w_seg in zip(self.segments, weights):
            mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            dx, dy = mx - reg.x, my - reg.y
            lx = dx * c - dy * s
            ly = dx * s + dy * c
            if abs(lx) <= hl_max and abs(ly) <= hw_max and spd >= 1.2:
                cross_sum += w_seg * (dx * vy - dy * vx)
                w_sum += w_seg
                cnt += 1
        if cnt < 4 or w_sum <= 1e-6 or abs(cross_sum) < 12.0 * w_sum:
            return 0
        return +1 if cross_sum > 0.0 else -1

    def npc_bbox(self) -> tuple[float, float, float, float] | None:
        """返回已观测 NPC 轨迹样本点的世界坐标包围盒 `(xmin, xmax, ymin, ymax)`。"""
        if not self.sample_points:
            return None
        xs = [p[0] for p in self.sample_points]
        ys = [p[1] for p in self.sample_points]
        return (min(xs), max(xs), min(ys), max(ys))

    def has_ring_topology(self, reg: StaticBox2D | None) -> bool:
        """判定已学 NPC 轨迹是否符合围绕区域中心的环流拓扑（优先用近中景可靠段判别，兼容任意尺寸与旋转矩形）。"""
        if reg is None or len(self.segments) < 6:
            return False
        c, s = math.cos(-reg.yaw_rad), math.sin(-reg.yaw_rad)
        hl = max(5.0, 0.5 * reg.length)
        hw = max(5.0, 0.5 * reg.width)
        weights = self._seg_weights_aligned()
        all_entries: list[tuple[float, float, float, float]] = []
        rel_entries: list[tuple[float, float, float, float]] = []
        for (x0, y0, x1, y1, vx, vy, spd), w_seg in zip(self.segments, weights):
            if spd < 1.2:
                continue
            mx, my = 0.5 * (x0 + x1) - reg.x, 0.5 * (y0 + y1) - reg.y
            lx = mx * c - my * s
            ly = mx * s + my * c
            if abs(lx) > hl + 2.0 or abs(ly) > hw + 2.0:
                continue
            lvx = vx * c - vy * s
            lvy = vx * s + vy * c
            # 归一化至 [-1, 1] 矩形坐标，天然兼容非正方形 (如 60x30m / 80x80m) 与任意旋转角变体！
            nx, ny = lx / hl, ly / hw
            nvx, nvy = lvx / hl, lvy / hw
            r_n = math.hypot(nx, ny)
            v_n = math.hypot(nvx, nvy)
            if r_n < 0.15 or v_n < 1e-4:
                continue
            entry = (nx * nvy - ny * nvx, r_n * v_n, max(abs(nx), abs(ny)), w_seg)
            all_entries.append(entry)
            if w_seg >= 0.40:
                rel_entries.append(entry)
        use_entries = rel_entries if len(rel_entries) >= 5 else all_entries
        if len(use_entries) < 5:
            return False
        cross_sum = sum(w * cr for cr, _tn, _rn, w in use_entries)
        tang_norm_sum = sum(w * tn for _cr, tn, _rn, w in use_entries)
        if tang_norm_sum < 1e-4:
            return False
        # 1) 切向单向一致性 >=0.45（单通道往返穿梭 cross_sum≈0、穿心直行 cross≈0 均被精准识别为非环流！）
        if abs(cross_sum) / tang_norm_sum < 0.45:
            return False
        # 2) 归一化环半径离散度低（加权 IQR <= 0.22），确保 NPC 沿规则环道而非满场乱穿
        rw_pairs = [(rn, w) for _cr, _tn, rn, w in use_entries]
        q25 = self._weighted_quantile(rw_pairs, 0.25)
        q75 = self._weighted_quantile(rw_pairs, 0.75)
        return (q75 - q25) <= 0.22

    def estimate_npc_ring_axes(self, reg: StaticBox2D) -> tuple[float, float] | None:
        """估算矩形环的半长/半宽 `(rl, rw)`（优先采信 <=10.5m 近景可靠段加权中位数，根除远距单目外偏将 11m 拉至 15.4m！）。"""
        c, s = math.cos(-reg.yaw_rad), math.sin(-reg.yaw_rad)
        hl = max(5.0, 0.5 * reg.length)
        hw = max(5.0, 0.5 * reg.width)
        weights = self._seg_weights_aligned()
        all_ratios: list[tuple[float, float]] = []
        rel_ratios: list[tuple[float, float]] = []
        for (x0, y0, x1, y1, _vx, _vy, spd), w_seg in zip(self.segments, weights):
            if spd < 1.5:
                continue
            dx, dy = 0.5 * (x0 + x1) - reg.x, 0.5 * (y0 + y1) - reg.y
            lx = dx * c - dy * s
            ly = dx * s + dy * c
            if abs(lx) <= hl + 1.5 and abs(ly) <= hw + 1.5:
                item = (max(abs(lx) / hl, abs(ly) / hw), w_seg)
                all_ratios.append(item)
                if w_seg >= 0.40:
                    rel_ratios.append(item)
        if len(rel_ratios) >= 4:
            med = self._weighted_quantile(rel_ratios, 0.50)
            return (med * hl, med * hw)
        if len(all_ratios) >= 4:
            med = self._weighted_quantile(all_ratios, 0.40)
            return (med * hl, med * hw)
        if len(self.sample_points) < 4:
            return None
        pt_ratios: list[tuple[float, float]] = []
        for wx, wy in self.sample_points:
            dx, dy = wx - reg.x, wy - reg.y
            lx = dx * c - dy * s
            ly = dx * s + dy * c
            if abs(lx) <= hl + 1.5 and abs(ly) <= hw + 1.5:
                pt_ratios.append((max(abs(lx) / hl, abs(ly) / hw), 1.0))
        if len(pt_ratios) < 4:
            return None
        med = self._weighted_quantile(pt_ratios, 0.50)
        return (med * hl, med * hw)

    def combined_risk_at(self, x: float, y: float, reg: StaticBox2D | None = None) -> float:
        """综合已学 2D 单元格风险与平滑梯形环先验风险 `[0.0, 1.0]`（仅当确认为环流拓扑时启用对称环先验，兼容非正方形矩形）。"""
        r = self.traffic_risk_at(x, y)
        if reg is not None and self.has_ring_topology(reg):
            axes = self.estimate_npc_ring_axes(reg)
            if axes is not None and min(axes[0], axes[1]) >= 8.0:
                rl, rw = axes
                c, s = math.cos(-reg.yaw_rad), math.sin(-reg.yaw_rad)
                dx, dy = x - reg.x, y - reg.y
                lx = dx * c - dy * s
                ly = dx * s + dy * c
                # 到矩形环边界的有符号距离（内负外正，兼容任意长宽比！）
                if abs(lx) / rl >= abs(ly) / rw:
                    signed_d = abs(lx) - rl
                else:
                    signed_d = abs(ly) - rw
                if signed_d <= 0.0:
                    d_in = -signed_d
                    if d_in <= 2.8:
                        ring_r = 0.90 if d_in <= 1.1 else max(0.0, 0.90 * (2.8 - d_in) / 1.7)
                        r = max(r, ring_r)
                else:
                    d_out = signed_d
                    if d_out <= 2.4:
                        ring_r = 0.90 if d_out <= 1.0 else max(0.0, 0.90 * (2.4 - d_out) / 1.4)
                        r = max(r, ring_r)
        return r

    def body_risk_at(
        self,
        x: float,
        y: float,
        yaw: float,
        reg: StaticBox2D | None = None,
        half_len: float = 2.2,
    ) -> float:
        """考虑车长 ±2.2m 前后保险杠的整车交通风险，避免车心在外侧安全区而车尾探入 NPC 车道挨撞。"""
        if not self.has_dynamic_traffic:
            return 0.0
        c, s = math.cos(yaw), math.sin(yaw)
        return max(
            self.combined_risk_at(x, y, reg),
            self.combined_risk_at(x + c * half_len, y + s * half_len, reg),
            self.combined_risk_at(x - c * half_len, y - s * half_len, reg),
        )

    def estimate_npc_ring_radius(self, reg: StaticBox2D) -> float | None:
        """在区域局部坐标系下估算已观测 NPC 轨迹的特征环半径 `max(|lx|, |ly|)`（优先近景可靠段加权中位数，抗单目远距外偏）。"""
        c, s = math.cos(-reg.yaw_rad), math.sin(-reg.yaw_rad)
        hl_max, hw_max = 0.5 * reg.length + 1.0, 0.5 * reg.width + 1.0
        weights = self._seg_weights_aligned()
        all_radii: list[tuple[float, float]] = []
        rel_radii: list[tuple[float, float]] = []
        for (x0, y0, x1, y1, _vx, _vy, spd), w_seg in zip(self.segments, weights):
            if spd < 1.5:
                continue
            dx, dy = 0.5 * (x0 + x1) - reg.x, 0.5 * (y0 + y1) - reg.y
            lx = dx * c - dy * s
            ly = dx * s + dy * c
            if abs(lx) <= hl_max and abs(ly) <= hw_max:
                item = (max(abs(lx), abs(ly)), w_seg)
                all_radii.append(item)
                if w_seg >= 0.40:
                    rel_radii.append(item)
        if len(rel_radii) >= 4:
            return self._weighted_quantile(rel_radii, 0.50)
        if len(all_radii) >= 4:
            return self._weighted_quantile(all_radii, 0.40)
        if len(self.sample_points) < 4:
            return None
        pt_radii: list[tuple[float, float]] = []
        for wx, wy in self.sample_points:
            dx, dy = wx - reg.x, wy - reg.y
            lx = dx * c - dy * s
            ly = dx * s + dy * c
            if abs(lx) <= hl_max and abs(ly) <= hw_max:
                pt_radii.append((max(abs(lx), abs(ly)), 1.0))
        if len(pt_radii) < 4:
            return None
        return self._weighted_quantile(pt_radii, 0.50)

    def pick_safe_patrol_ring(
        self,
        reg: StaticBox2D,
        static_obs: Sequence[StaticBox2D] = (),
    ) -> tuple[float, float, float | None]:
        """根据已学 NPC 轨迹自动选择最安全的巡检内环半边长 `(hl_safe, hw_safe, r_npc_est)`（全尺度自适应：30m~100m+ 与任意矩形）。

        - 若无动态 NPC：返回距边界光学黄金内缩环（50×50m 即 `±12.0m`，80×80m 即 `±27.0m`）；
        - 若已学到 NPC 环路（无论 50×50m 的 `11m` 还是 80×80m 的 `26m`）：自动避开 `[r_npc-4.0, r_npc+4.0]` 危险带，
          紧贴安全侧边界择优巡检（NPC 在外则内移至 `r_npc-4.4m`，NPC 在内则自动外移至 `default_minor`）。
        """
        default_inset_l = min(13.0, max(4.6, 0.26 * reg.length))
        default_inset_w = min(13.0, max(4.6, 0.26 * reg.width))
        default_hl = max(3.5, 0.5 * reg.length - default_inset_l)
        default_hw = max(3.5, 0.5 * reg.width - default_inset_w)
        default_minor = min(default_hl, default_hw)
        if not self.has_dynamic_traffic:
            return default_hl, default_hw, None

        r_npc = self.estimate_npc_ring_radius(reg)
        is_ring_like = (len(self.segments) < 6) or self.has_ring_topology(reg)
        axes_npc = self.estimate_npc_ring_axes(reg) if is_ring_like else None
        r_npc_minor = min(axes_npc[0], axes_npc[1]) if axes_npc is not None else r_npc
        c, s = math.cos(reg.yaw_rad), math.sin(reg.yaw_rad)

        def _to_world(lx: float, ly: float) -> tuple[float, float]:
            return (reg.x + lx * c - ly * s, reg.y + lx * s + ly * c)

        min_side = min(reg.length, reg.width)
        # 靠墙停车带宽度为物理常量（~5~12.5m），80×80m+ 绝不按比例内缩至 18m 导致外围盲视！
        r_min = max(4.5, 0.11 * min_side)
        wall_inset_max = min(12.5, max(5.2, 0.22 * min_side))
        r_max = max(r_min + 1.0, 0.5 * min_side - wall_inset_max)
        scale_l = reg.length / max(1.0, min_side)
        scale_w = reg.width / max(1.0, min_side)
        step_r = max(0.6, (r_max - r_min) / 30.0)

        best_cost = float("inf")
        best_pair = (default_hl, default_hw)
        r_cand = r_min
        while r_cand <= r_max + 1e-6:
            hl = min(0.5 * reg.length - 4.8, r_cand * scale_l)
            hw = min(0.5 * reg.width - 4.8, r_cand * scale_w)
            # 沿候选环四边按尺度自适应采样 32~64 点评估实测 NPC 风险与静物冲突
            n_side = max(8, min(16, int(round(max(hl, hw) / 2.5))))
            pts: list[tuple[float, float]] = []
            for k in range(n_side):
                u = -1.0 + 2.0 * (k / float(n_side - 1))
                pts.append(_to_world(u * hl, -hw))
                pts.append(_to_world(u * hl, +hw))
                pts.append(_to_world(-hl, u * hw))
                pts.append(_to_world(+hl, u * hw))
            avg_risk = sum(self.traffic_risk_at(px, py) for px, py in pts) / float(len(pts))
            max_risk = max(self.traffic_risk_at(px, py) for px, py in pts)
            # 仅在确认为环流拓扑（或早期极少段先验）时启用对称环排斥，杜绝单通道往返/穿心直行变体被虚构四边环！
            sym_pen = 0.0
            if is_ring_like and r_npc_minor is not None:
                band_gap = abs(r_cand - r_npc_minor)
                if band_gap < 4.0:
                    sym_pen = 2.5 * (4.0 - band_gap)
            static_pen = 0.0
            for px, py in pts:
                if any(dist(px, py, b.x, b.y) < 3.0 for b in static_obs):
                    static_pen += 1.5
            # 全尺度自适应光学偏置：NPC 在中/外环时紧贴其安全内边界 (r_npc_minor - 4.4m)，NPC 在内环时自然偏向外侧 default_minor
            if is_ring_like and r_npc_minor is not None and r_npc_minor >= r_min + 4.0:
                r_inner_pref = max(r_min, min(r_max, r_npc_minor - 4.4))
                r_pref = r_inner_pref if (r_npc_minor >= 0.55 * default_minor) else default_minor
                ocr_pen = 0.06 * abs(r_cand - r_pref)
            else:
                ocr_pen = 0.04 * abs(r_cand - default_minor)
            cost = avg_risk * 18.0 + max_risk * 6.0 + sym_pen + static_pen + ocr_pen
            if cost < best_cost:
                best_cost = cost
                best_pair = (hl, hw)
            r_cand += step_r

        return best_pair[0], best_pair[1], r_npc

    def evaluate_crossing_gap(
        self,
        cross_xy: tuple[float, float],
        active_npcs: Sequence[tuple[float, float, float, float, float, int]],
        now_t: float | None,
        *,
        current_frame: int = 0,
        lookahead_s: float = 3.2,
        safe_radius_m: float = 4.4,
        reg: StaticBox2D | None = None,
    ) -> tuple[bool, float]:
        """判断当前是否可安全穿越/驶入 `cross_xy`：融合速度流场推演与跨弯角矩形环周长到达预测。"""
        cx, cy = cross_xy
        min_ttc = float("inf")
        n_steps = max(6, int(round(lookahead_s / 0.25)))

        use_ring = False
        rl_val = 0.0
        rw_val = 0.0
        flow_sense = 0
        s_cross = 0.0
        perim = 0.0
        c_i, s_i = 1.0, 0.0
        if reg is not None and self.has_ring_topology(reg):
            axes = self.estimate_npc_ring_axes(reg)
            fs = self.estimate_npc_flow_sense(reg)
            if axes is not None and min(axes[0], axes[1]) >= 7.5 and fs != 0:
                rl_val, rw_val = axes
                c_i, s_i = math.cos(-reg.yaw_rad), math.sin(-reg.yaw_rad)
                clx = (cx - reg.x) * c_i - (cy - reg.y) * s_i
                cly = (cx - reg.x) * s_i + (cy - reg.y) * c_i
                d_c_ring = abs(abs(clx) - rl_val) if (abs(clx) / rl_val >= abs(cly) / rw_val) else abs(abs(cly) - rw_val)
                if d_c_ring <= 3.6:
                    use_ring = True
                    flow_sense = fs
                    perim = 4.0 * (rl_val + rw_val)

        def _ring_s_cw(lx: float, ly: float, rl: float, rw: float) -> float:
            lx_c = max(-rl, min(rl, lx))
            ly_c = max(-rw, min(rw, ly))
            if abs(lx) / rl >= abs(ly) / rw:
                return (rw - ly_c) if lx >= 0.0 else (2.0 * rw + 2.0 * rl + (ly_c + rw))
            return (2.0 * rw + (rl - lx_c)) if ly <= 0.0 else (4.0 * rw + 2.0 * rl + (lx_c + rl))

        if use_ring and reg is not None:
            clx = (cx - reg.x) * c_i - (cy - reg.y) * s_i
            cly = (cx - reg.x) * s_i + (cy - reg.y) * c_i
            s_cross = _ring_s_cw(clx, cly, rl_val, rw_val)

        for nx, ny, nvx, nvy, t_last, f_last in active_npcs:
            if now_t is not None and t_last >= 0.0:
                age = now_t - t_last
                if age < -0.5 or age > 1.8:
                    continue
                age_ext = max(0.0, min(0.8, age))
            else:
                df = current_frame - f_last
                if df < -2 or df > 28:
                    continue
                age_ext = max(0.0, min(0.8, df * 0.05))
            spd_n = math.hypot(nvx, nvy)
            if spd_n < 1.0:
                continue
            px0 = nx + nvx * age_ext
            py0 = ny + nvy * age_ext
            if dist(px0, py0, cx, cy) <= safe_radius_m:
                return False, 0.0
            # 1) 速度 + 学习流场多步推演（放大至 34m 适配 80×80m 大场地高速直道来车）
            if dist(px0, py0, cx, cy) <= 34.0:
                px, py = px0, py0
                vx_c, vy_c = nvx, nvy
                for k in range(1, n_steps + 1):
                    tau = k * 0.25
                    flow = self.dominant_flow_at(px, py)
                    if flow is not None and math.hypot(flow[0], flow[1]) >= 1.2:
                        vx_step = 0.65 * vx_c + 0.35 * flow[0]
                        vy_step = 0.65 * vy_c + 0.35 * flow[1]
                    else:
                        vx_step, vy_step = vx_c, vy_c
                    px += vx_step * 0.25
                    py += vy_step * 0.25
                    vx_c, vy_c = vx_step, vy_step
                    if dist(px, py, cx, cy) <= safe_radius_m:
                        if tau < min_ttc:
                            min_ttc = tau
                        break
            # 2) 跨弯角矩形环周长到达时间预测（捕获即将转过弯角冲向穿越点的上游来车）
            if use_ring and reg is not None and spd_n >= 1.5:
                nlx = (px0 - reg.x) * c_i - (py0 - reg.y) * s_i
                nly = (px0 - reg.x) * s_i + (py0 - reg.y) * c_i
                d_n_ring = abs(abs(nlx) - rl_val) if (abs(nlx) / rl_val >= abs(nly) / rw_val) else abs(abs(nly) - rw_val)
                if d_n_ring <= 3.8:
                    s_npc = _ring_s_cw(nlx, nly, rl_val, rw_val)
                    ds_fwd = ((s_cross - s_npc) if flow_sense < 0 else (s_npc - s_cross)) % perim
                    ds_bwd = perim - ds_fwd
                    if ds_bwd <= 2.8:
                        min_ttc = min(min_ttc, 0.0)
                    else:
                        ttc_r = max(0.0, (ds_fwd - safe_radius_m * 0.7) / spd_n)
                        if ttc_r <= lookahead_s and ttc_r < min_ttc:
                            min_ttc = ttc_r
        if math.isfinite(min_ttc):
            return False, min_ttc
        return True, float("inf")

    def summary_str(self, reg: StaticBox2D | None = None) -> str:
        r_str = ""
        if reg is not None:
            r_est = self.estimate_npc_ring_radius(reg)
            if r_est is not None:
                r_str += f" r_npc≈{r_est:.1f}m"
            sense = self.estimate_npc_flow_sense(reg)
            if sense != 0:
                r_str += " sense=" + ("CCW" if sense > 0 else "CW")
        bb = self.npc_bbox()
        bb_str = f" box=[{bb[0]:.1f}..{bb[1]:.1f},{bb[2]:.1f}..{bb[3]:.1f}]" if bb is not None else ""
        return (
            f"segs={len(self.segments)} cells={len(self._cells)} "
            f"len={self.total_path_len_m:.1f}m v_avg={self.mean_npc_speed:.1f}m/s{r_str}{bb_str}"
        )
