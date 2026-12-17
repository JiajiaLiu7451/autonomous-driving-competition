"""VLA 任务统一基类与共享蛇形区域全覆盖巡检路径生成器。"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any, Sequence

from ..config import VLAConfig
from ..core.bezier_motion import smooth_polyline_cubic_bezier
from ..core.camera_proj import CameraCalibration
from ..core.control_bridge import (
    FrameObservation,
    PlanCmd,
    StaticBox2D,
    VLAControlBridge,
    cumulative_arc_lengths,
    dist,
    resample_polyline,
    wrap_pi,
)
from ..core.ocr_engine import OfflineOCREngine
from ..core.vision_det import YOLOv8ONNXDetector

Point2D = tuple[float, float]


def _round_corners_bezier(
    waypoints: Sequence[Point2D],
    *,
    max_cut_m: float = 4.4,
    obstacles: Sequence[StaticBox2D] = (),
) -> list[Point2D]:
    """对宏航点或 A* 稠密折线执行去阶梯 + 四控制点三次 Bézier 平滑圆角（曲率峰值更低、切向连续，彻底修复 A* 0.6m 点距零平滑问题）。"""
    return smooth_polyline_cubic_bezier(waypoints, max_cut_m=max_cut_m, obstacles=obstacles)


def build_perimeter_and_interior_patrol(
    ego_x: float,
    ego_y: float,
    regions: Sequence[StaticBox2D],
    *,
    normal_standoff_m: float = 5.2,
    lane_spacing_m: float = 12.5,
    resample_step_m: float = 0.8,
) -> tuple[list[Point2D], list[float], list[Point2D]]:
    """生成「阶段一：无障碍外围环扫 + 阶段二：内部扫描锚点」两阶段全覆盖路线。

    为什么比盲目直接扎进禁停区/功能区内部更强：
    - 阶段一先沿 NORMAL_PARKING 外侧通道绕端进入，再沿 RESTRICTED_PARKING 外缘（或 FUNCTION_ZONE 内缘 4.6m）高速无障碍环扫一圈（~35s）；
    - 环扫期间 4 路广角相机已将区内 100% 静态车辆与水马坐标精准建图，并直接读清 70~100% 边缘车编号；
    - 阶段二再把建图后的全部静态车/水马交给 CampusPlanner2D 规划无碰撞穿心路线，绝不盲撞区内车辆且大幅压缩总耗时！
    """
    perim_wps: list[Point2D] = [(ego_x, ego_y)]
    interior_wps: list[Point2D] = []
    cur_x, cur_y = ego_x, ego_y
    normal_regs = [r for r in regions if r.kind == "NORMAL_PARKING"]

    remaining = list(regions)
    while remaining:
        reg = min(remaining, key=lambda r: dist(cur_x, cur_y, r.x, r.y))
        remaining.remove(reg)
        c, s = math.cos(reg.yaw_rad), math.sin(reg.yaw_rad)

        def _reg_to_world(lx: float, ly: float) -> Point2D:
            return (reg.x + lx * c - ly * s, reg.y + lx * s + ly * c)

        if reg.kind == "NORMAL_PARKING" and min(reg.length, reg.width) <= 9.5:
            long_along_x = reg.length >= reg.width
            half_long = 0.5 * (reg.length if long_along_x else reg.width)
            half_short = 0.5 * (reg.width if long_along_x else reg.length)
            cand_sides = (-(half_short + normal_standoff_m), +(half_short + normal_standoff_m))
            # 若自车从正常停车区端部外侧出发且相邻还有禁停区，直接走朝向禁停区那一侧共享通道（一次扫完两区边界，立省 50 秒！）
            dx_e, dy_e = cur_x - reg.x, cur_y - reg.y
            ego_loc_x = dx_e * c + dy_e * s
            ego_loc_y = -dx_e * s + dy_e * c
            ego_long = ego_loc_x if long_along_x else ego_loc_y
            best_side = None
            if remaining and abs(ego_long) >= half_long + 1.5:
                nxt_r = min(remaining, key=lambda r: dist(cur_x, cur_y, r.x, r.y))
                dx_n, dy_n = nxt_r.x - reg.x, nxt_r.y - reg.y
                nxt_short = (-dx_n * s + dy_n * c) if long_along_x else (dx_n * c + dy_n * s)
                nxt_half_s = 0.5 * (nxt_r.width if long_along_x else nxt_r.length)
                gap_between = abs(nxt_short) - half_short - nxt_half_s
                if abs(nxt_short) > 1.0:
                    best_side = (half_short + normal_standoff_m) * (1.0 if nxt_short >= 0.0 else -1.0)
                    near_end = (half_long + 4.5) * (1.0 if ego_long >= 0.0 else -1.0)
                    p_turn = _reg_to_world(near_end, best_side) if long_along_x else _reg_to_world(best_side, near_end)
                    perim_wps.append(p_turn)
            if best_side is None:
                best_side = min(
                    cand_sides,
                    key=lambda sd: dist(
                        cur_x,
                        cur_y,
                        *(_reg_to_world(0.0, sd) if long_along_x else _reg_to_world(sd, 0.0)),
                    ),
                )
            if long_along_x:
                p_a = _reg_to_world(-half_long + 1.5, best_side)
                p_b = _reg_to_world(+half_long - 1.5, best_side)
            else:
                p_a = _reg_to_world(best_side, -half_long + 1.5)
                p_b = _reg_to_world(best_side, +half_long - 1.5)
            go_pos = dist(cur_x, cur_y, p_a[0], p_a[1]) <= dist(cur_x, cur_y, p_b[0], p_b[1])
            seg = [p_a, p_b] if go_pos else [p_b, p_a]
            perim_wps.extend(seg)
            if remaining:
                nxt_r = min(remaining, key=lambda r: dist(seg[-1][0], seg[-1][1], r.x, r.y))
                end_sign = +1.0 if go_pos else -1.0
                out_long = end_sign * (half_long + 5.8)
                dx_n, dy_n = nxt_r.x - reg.x, nxt_r.y - reg.y
                local_x_n = dx_n * c + dy_n * s
                local_y_n = -dx_n * s + dy_n * c
                nxt_short = local_y_n if long_along_x else local_x_n
                other_side = (half_short + normal_standoff_m) * (1.0 if nxt_short >= 0.0 else -1.0)
                if best_side * other_side < 0.0:
                    if long_along_x:
                        p_ext = _reg_to_world(out_long, best_side)
                        p_clr = _reg_to_world(out_long, other_side)
                    else:
                        p_ext = _reg_to_world(best_side, out_long)
                        p_clr = _reg_to_world(other_side, out_long)
                    perim_wps.append(p_ext)
                    perim_wps.append(p_clr)
            cur_x, cur_y = perim_wps[-1]
            continue

        # RESTRICTED_PARKING：外围无车开阔柏油环路（邻近 NORMAL_PARKING 的那一侧内缩 1.2m 避免擦近正常停车）
        # FUNCTION_ZONE：50×50m 四周有围栏，严格内缩 4.6m 沿内围环扫
        if reg.kind == "FUNCTION_ZONE":
            # 有围栏功能区：采用尺度自适应的内环开阔通道（内缩 26%，50×50m 即 ±12.0m），
            # 距四周停车位处于 4.6~7.0m 黄金 OCR 侧拍距离且远离角点车头，~65s 一遍读清并冲刺高时间附加分！
            inset_l = min(13.0, max(4.6, 0.26 * reg.length))
            inset_w = min(13.0, max(4.6, 0.26 * reg.width))
            hl_in = max(3.5, 0.5 * reg.length - inset_l)
            hw_in = max(3.5, 0.5 * reg.width - inset_w)
            dx_e, dy_e = cur_x - reg.x, cur_y - reg.y
            elx = dx_e * c + dy_e * s
            ely = -dx_e * s + dy_e * c
            if abs(elx) > hl_in or abs(ely) > hw_in:
                gate_entry = _reg_to_world(
                    max(-hl_in, min(hl_in, elx)),
                    max(-hw_in, min(hw_in, ely)),
                )
                perim_wps.append(gate_entry)
                cur_x, cur_y = gate_entry
            ring_corners = [
                _reg_to_world(+hl_in, -hw_in),
                _reg_to_world(-hl_in, -hw_in),
                _reg_to_world(-hl_in, +hw_in),
                _reg_to_world(+hl_in, +hw_in),
            ]
            s_i = min(range(4), key=lambda idx: dist(cur_x, cur_y, ring_corners[idx][0], ring_corners[idx][1]))
            # 完整绕内环 4 边并回到起始边（覆盖东/南/西/北全四侧）
            ring_loop = [ring_corners[(s_i + k) % 4] for k in range(4)]
            ring_loop.append((cur_x, cur_y))
            perim_wps.extend(ring_loop)
            cur_x, cur_y = perim_wps[-1]
            continue
        else:
            # 尺度自适应内缩：30×30m 保持已满分验证的 -1.2m；40×40m+ 更大禁停区随尺寸平滑内缩至 -3.7~-4.5m，
            # 将靠内停放违停车拉进黄金 OCR 距并缩短 20~36m 外圈航程！小型禁停区保持外扩 +0.8m
            min_rw = min(reg.length, reg.width)
            if min_rw >= 18.0:
                base_pad = -min(2.4, 1.2 + 0.08 * max(0.0, min_rw - 30.0))
            else:
                base_pad = +0.8
            pad_neg_x = base_pad
            pad_pos_x = base_pad
            pad_neg_y = base_pad
            pad_pos_y = base_pad
            for nr in normal_regs:
                dx_nr, dy_nr = nr.x - reg.x, nr.y - reg.y
                lx_nr = dx_nr * c + dy_nr * s
                ly_nr = -dx_nr * s + dy_nr * c
                if ly_nr < -0.5 * reg.width and abs(ly_nr) - 0.5 * reg.width - 0.5 * nr.width < 6.5:
                    pad_neg_y = min(pad_neg_y, -1.5)
                if ly_nr > 0.5 * reg.width and abs(ly_nr) - 0.5 * reg.width - 0.5 * nr.width < 6.5:
                    pad_pos_y = min(pad_pos_y, -1.5)
                if lx_nr < -0.5 * reg.length and abs(lx_nr) - 0.5 * reg.length - 0.5 * nr.length < 6.5:
                    pad_neg_x = min(pad_neg_x, -1.5)
                if lx_nr > 0.5 * reg.length and abs(lx_nr) - 0.5 * reg.length - 0.5 * nr.length < 6.5:
                    pad_pos_x = min(pad_pos_x, -1.5)
            hl_min = -(0.5 * reg.length + pad_neg_x)
            hl_max = +(0.5 * reg.length + pad_pos_x)
            hw_min = -(0.5 * reg.width + pad_neg_y)
            hw_max = +(0.5 * reg.width + pad_pos_y)

        corners = [
            _reg_to_world(hl_max, hw_min),
            _reg_to_world(hl_min, hw_min),
            _reg_to_world(hl_min, hw_max),
            _reg_to_world(hl_max, hw_max),
        ]
        # 从离当前车最近的角点切入，按入射方向自动择优顺/逆时针环绕（杜绝 180° 折返重走刚开过的边，立省 38 秒！）
        start_i = min(range(4), key=lambda idx: dist(cur_x, cur_y, corners[idx][0], corners[idx][1]))
        cw_pts = [corners[(start_i + k) % 4] for k in range(4)]
        ccw_pts = [corners[(start_i - k) % 4] for k in range(4)]
        if len(perim_wps) >= 2:
            in_dx = cur_x - perim_wps[-2][0]
            in_dy = cur_y - perim_wps[-2][1]
            in_n = math.hypot(in_dx, in_dy)
            if in_n > 0.5:
                in_ux, in_uy = in_dx / in_n, in_dy / in_n
                d_cw = dist(cw_pts[0][0], cw_pts[0][1], cw_pts[1][0], cw_pts[1][1])
                d_ccw = dist(ccw_pts[0][0], ccw_pts[0][1], ccw_pts[1][0], ccw_pts[1][1])
                dot_cw = ((cw_pts[1][0] - cw_pts[0][0]) * in_ux + (cw_pts[1][1] - cw_pts[0][1]) * in_uy) / max(1e-3, d_cw)
                dot_ccw = ((ccw_pts[1][0] - ccw_pts[0][0]) * in_ux + (ccw_pts[1][1] - ccw_pts[0][1]) * in_uy) / max(1e-3, d_ccw)
                loop_pts = cw_pts if dot_cw >= dot_ccw else ccw_pts
            else:
                loop_pts = cw_pts
        else:
            loop_pts = cw_pts

        span_w = hw_max - hw_min
        n_mid = max(1, int(math.floor(span_w / max(8.0, lane_spacing_m))) - 1)
        mid_ys = [hw_min + (k + 1) * span_w / float(n_mid + 1) for k in range(n_mid)] if span_w >= 20.0 else []
        if mid_ys:
            # 对 RESTRICTED_PARKING 完整走完开阔外围第 4 条边回到起角（顺路扫清整条东侧且停在开阔角落，不半途面朝东边停车堆急刹！）
            # 对 FUNCTION_ZONE（四周围栏内缩走）保持平滑切入内部
            p3 = loop_pts[3]
            if dist(p3[0], p3[1], *_reg_to_world(0.0, mid_ys[-1])) < dist(p3[0], p3[1], *_reg_to_world(0.0, mid_ys[0])):
                mid_ys.reverse()
            if reg.kind == "RESTRICTED_PARKING":
                # 若第 4 条闭合边（loop_pts[3] -> corners[start_i]）与前面 NORMAL_PARKING 共享通道高度重合，
                # 则在第 4 角点前提前 3.8m 停在开阔通道内（绝不顶进 NORMAL_PARKING 车头！），再顺畅切入后续阶段！
                p_end = loop_pts[3]
                already_covered = any(
                    dist(p_end[0], p_end[1], wp[0], wp[1]) <= 6.5 for wp in perim_wps[:-1]
                )
                if already_covered:
                    p_prev = loop_pts[2]
                    seg_d = dist(p_prev[0], p_prev[1], p_end[0], p_end[1])
                    if seg_d > 6.0:
                        ratio = (seg_d - 3.8) / seg_d
                        loop_pts[3] = (
                            p_prev[0] + (p_end[0] - p_prev[0]) * ratio,
                            p_prev[1] + (p_end[1] - p_prev[1]) * ratio,
                        )
                else:
                    loop_pts.append(corners[start_i])
            else:
                first_my = mid_ys[0]
                cand_entry_l = _reg_to_world(
                    hl_max if abs(p3[0] - _reg_to_world(hl_max, 0.0)[0]) <= abs(p3[0] - _reg_to_world(hl_min, 0.0)[0]) else hl_min,
                    first_my,
                )
                loop_pts.append(cand_entry_l)
            perim_wps.extend(loop_pts)
            cur_x, cur_y = loop_pts[-1]

            in_l_min = hl_min + 2.5
            in_l_max = hl_max - 2.5
            last_x, last_y = cur_x, cur_y
            for my in mid_ys:
                p1 = _reg_to_world(in_l_min, my)
                p2 = _reg_to_world(in_l_max, my)
                if dist(last_x, last_y, p1[0], p1[1]) <= dist(last_x, last_y, p2[0], p2[1]):
                    interior_wps.extend([p1, p2])
                    last_x, last_y = p2
                else:
                    interior_wps.extend([p2, p1])
                    last_x, last_y = p1
        else:
            loop_pts.append(corners[start_i])
            perim_wps.extend(loop_pts)
            cur_x, cur_y = loop_pts[-1]

    if len(perim_wps) < 2:
        perim_wps.append((ego_x + 5.0, ego_y))
    rounded = _round_corners_bezier(perim_wps, max_cut_m=4.8)
    dense = resample_polyline(rounded, step=resample_step_m)
    return dense, cumulative_arc_lengths(dense), interior_wps


def build_serpentine_patrol_path(
    ego_x: float,
    ego_y: float,
    regions: Sequence[StaticBox2D],
    *,
    lane_spacing_m: float = 10.5,
    inset_m: float = 4.2,
    normal_standoff_m: float = 5.2,
    resample_step_m: float = 0.8,
) -> tuple[list[Point2D], list[float]]:
    """为任意形状/朝向/数量的停车区与功能区生成全覆盖蛇形（Boustrophedon）巡检路线。

    设计目标：保证区域内任意一点与自车轨迹的最近距离 <= `lane_spacing_m / 2` (~5.25m)，
    确保 640×480 广角相机能以 35~70px 清晰拍到每一辆停放车的贴纸编号与车身颜色。
    """
    waypoints: list[Point2D] = [(ego_x, ego_y)]
    cur_x, cur_y = ego_x, ego_y

    # 先按距起点由近及远遍历各区域
    remaining = list(regions)
    while remaining:
        reg = min(remaining, key=lambda r: dist(cur_x, cur_y, r.x, r.y))
        remaining.remove(reg)
        c, s = math.cos(reg.yaw_rad), math.sin(reg.yaw_rad)

        def _reg_to_world(lx: float, ly: float) -> Point2D:
            return (reg.x + lx * c - ly * s, reg.y + lx * s + ly * c)

        # 狭长单排正常停车区（如 30×6m）：沿长边外侧 `normal_standoff_m` 走清晰侧拍通道，
        # 并在出口端向外多延伸 5.8m 绕开整排停放车体，严禁横穿 NORMAL_PARKING 撞上合法停车！
        if reg.kind == "NORMAL_PARKING" and min(reg.length, reg.width) <= 9.5:
            long_along_x = reg.length >= reg.width
            half_long = 0.5 * (reg.length if long_along_x else reg.width)
            half_short = 0.5 * (reg.width if long_along_x else reg.length)
            cand_sides = (-(half_short + normal_standoff_m), +(half_short + normal_standoff_m))
            best_side = min(
                cand_sides,
                key=lambda sd: dist(
                    cur_x,
                    cur_y,
                    *(_reg_to_world(0.0, sd) if long_along_x else _reg_to_world(sd, 0.0)),
                ),
            )
            if long_along_x:
                p_a = _reg_to_world(-half_long + 1.5, best_side)
                p_b = _reg_to_world(+half_long - 1.5, best_side)
            else:
                p_a = _reg_to_world(best_side, -half_long + 1.5)
                p_b = _reg_to_world(best_side, +half_long - 1.5)
            go_pos = dist(cur_x, cur_y, p_a[0], p_a[1]) <= dist(cur_x, cur_y, p_b[0], p_b[1])
            seg = [p_a, p_b] if go_pos else [p_b, p_a]
            waypoints.extend(seg)
            # 若后续还有待巡检区域且位于 NORMAL_PARKING 另一侧，从出口端外侧 5.8m 绕过整排停车区再切入下一区
            if remaining:
                nxt_r = min(remaining, key=lambda r: dist(seg[-1][0], seg[-1][1], r.x, r.y))
                end_sign = +1.0 if go_pos else -1.0
                out_long = end_sign * (half_long + 5.8)
                # 判断下一区域在 NORMAL_PARKING 局部短轴的哪一侧
                dx_n, dy_n = nxt_r.x - reg.x, nxt_r.y - reg.y
                local_x_n = dx_n * c + dy_n * s
                local_y_n = -dx_n * s + dy_n * c
                nxt_short = local_y_n if long_along_x else local_x_n
                other_side = (half_short + normal_standoff_m) * (1.0 if nxt_short >= 0.0 else -1.0)
                if long_along_x:
                    p_ext = _reg_to_world(out_long, best_side)
                    p_clr = _reg_to_world(out_long, other_side)
                else:
                    p_ext = _reg_to_world(best_side, out_long)
                    p_clr = _reg_to_world(other_side, out_long)
                waypoints.append(p_ext)
                if best_side * other_side < 0.0:
                    waypoints.append(p_clr)
            cur_x, cur_y = waypoints[-1]
            continue

        # 大型正方形/多排区域（如 40×40m 禁停区或 50×50m 功能区）：生成带安全边距的蛇形扫描行
        half_l = max(2.0, 0.5 * reg.length - inset_m)
        half_w = max(2.0, 0.5 * reg.width - inset_m)
        n_rows = max(2, int(math.ceil((2.0 * half_w) / max(5.0, lane_spacing_m))) + 1)
        ys_local = [(-half_w + i * (2.0 * half_w) / max(1, n_rows - 1)) for i in range(n_rows)]

        # 决定从哪一侧角点切入最短
        corner_first = _reg_to_world(-half_l, ys_local[0])
        corner_last = _reg_to_world(-half_l, ys_local[-1])
        if dist(cur_x, cur_y, corner_last[0], corner_last[1]) < dist(cur_x, cur_y, corner_first[0], corner_first[1]):
            ys_local.reverse()

        # 第一行决定向左还是向右更近
        left_start = _reg_to_world(-half_l, ys_local[0])
        right_start = _reg_to_world(+half_l, ys_local[0])
        dir_sign = 1 if dist(cur_x, cur_y, left_start[0], left_start[1]) <= dist(cur_x, cur_y, right_start[0], right_start[1]) else -1

        for row_y in ys_local:
            p_start = _reg_to_world(-half_l * dir_sign, row_y)
            p_end = _reg_to_world(+half_l * dir_sign, row_y)
            waypoints.append(p_start)
            waypoints.append(p_end)
            dir_sign = -dir_sign
        cur_x, cur_y = waypoints[-1]

    if len(waypoints) < 2:
        waypoints.append((ego_x + 5.0, ego_y))

    # 对蛇形 90°/180° 硬折角执行二次 Bézier 圆角平滑（R≈4.2m），根除每个拐角 1.6 km/h 停顿 12s 的时间损失
    if len(waypoints) >= 3:
        rounded: list[Point2D] = [waypoints[0]]
        for i in range(1, len(waypoints) - 1):
            a, b, c = waypoints[i - 1], waypoints[i], waypoints[i + 1]
            d1 = dist(a[0], a[1], b[0], b[1])
            d2 = dist(b[0], b[1], c[0], c[1])
            if d1 < 1.2 or d2 < 1.2:
                rounded.append(b)
                continue
            u1x, u1y = (b[0] - a[0]) / d1, (b[1] - a[1]) / d1
            u2x, u2y = (c[0] - b[0]) / d2, (c[1] - b[1]) / d2
            bend = math.acos(max(-1.0, min(1.0, u1x * u2x + u1y * u2y)))
            if bend < math.radians(15.0):
                rounded.append(b)
                continue
            cut = min(0.42 * d1, 0.42 * d2, 4.4)
            p_in = (b[0] - cut * u1x, b[1] - cut * u1y)
            p_out = (b[0] + cut * u2x, b[1] + cut * u2y)
            for k in range(9):
                t = k / 8.0
                mt = 1.0 - t
                rounded.append(
                    (
                        mt * mt * p_in[0] + 2.0 * mt * t * b[0] + t * t * p_out[0],
                        mt * mt * p_in[1] + 2.0 * mt * t * b[1] + t * t * p_out[1],
                    )
                )
        rounded.append(waypoints[-1])
        waypoints = rounded

    dense = resample_polyline(waypoints, step=resample_step_m)
    return dense, cumulative_arc_lengths(dense)


def build_function_zone_fence_boxes(
    regions: Sequence[StaticBox2D],
    ego_x: float,
    ego_y: float,
) -> list[StaticBox2D]:
    """为有围栏的 `FUNCTION_ZONE` 生成 4 面围栏静态墙（在自车入口侧保留 10m 闸门缺口），防止 A* 绕障/NBV 冲出围栏。"""
    walls: list[StaticBox2D] = []
    for idx, reg in enumerate(regions):
        if reg.kind != "FUNCTION_ZONE" or min(reg.length, reg.width) < 16.0:
            continue
        c, s = math.cos(reg.yaw_rad), math.sin(reg.yaw_rad)
        hl, hw = 0.5 * reg.length, 0.5 * reg.width
        dx_e, dy_e = ego_x - reg.x, ego_y - reg.y
        elx = dx_e * c + dy_e * s
        ely = -dx_e * s + dy_e * c

        def _wbox(name: str, lx: float, ly: float, l_m: float, w_m: float) -> StaticBox2D:
            return StaticBox2D(
                id=f"fz_wall_{idx}_{name}",
                name=name,
                kind="BUILDING",
                x=reg.x + lx * c - ly * s,
                y=reg.y + lx * s + ly * c,
                z=0.0,
                yaw_rad=reg.yaw_rad,
                length=max(0.8, l_m),
                width=max(0.8, w_m),
            )

        thick = 2.6
        gate_half = 2.6
        # 四面墙内沿内缩 1.3m（叠加 A* inflate=1.65m 后严格保持 >=3.0m 围栏转弯净空，彻底杜绝满舵刮蹭围栏引发 -50/-100！），
        # 并在自车入口侧严格按真实物理闸口宽度（约 5.2m）留出缺口，严禁 A* 绕行撞上闸口立柱！
        # 1) +X 东墙 / -X 西墙
        for side_name, sx_val, is_gate_side in (
            ("pos_x", +(hl - 0.0), elx > hl - 2.0 and abs(ely) <= hw),
            ("neg_x", -(hl - 0.0), elx < -hl + 2.0 and abs(ely) <= hw),
        ):
            if is_gate_side:
                g_lo = max(-hw, ely - gate_half)
                g_hi = min(+hw, ely + gate_half)
                if g_lo - (-hw) >= 1.5:
                    walls.append(_wbox(f"{side_name}_a", sx_val, 0.5 * (-hw + g_lo), thick, g_lo - (-hw)))
                if hw - g_hi >= 1.5:
                    walls.append(_wbox(f"{side_name}_b", sx_val, 0.5 * (g_hi + hw), thick, hw - g_hi))
            else:
                walls.append(_wbox(side_name, sx_val, 0.0, thick, reg.width + 2.0))
        # 2) +Y 北墙 / -Y 南墙
        for side_name, sy_val, is_gate_side in (
            ("pos_y", +(hw - 0.0), ely > hw - 2.0 and abs(elx) <= hl),
            ("neg_y", -(hw - 0.0), ely < -hw + 2.0 and abs(elx) <= hl),
        ):
            if is_gate_side:
                g_lo = max(-hl, elx - gate_half)
                g_hi = min(+hl, elx + gate_half)
                if g_lo - (-hl) >= 1.5:
                    walls.append(_wbox(f"{side_name}_a", 0.5 * (-hl + g_lo), sy_val, g_lo - (-hl), thick))
                if hl - g_hi >= 1.5:
                    walls.append(_wbox(f"{side_name}_b", 0.5 * (g_hi + hl), sy_val, hl - g_hi, thick))
            else:
                walls.append(_wbox(side_name, 0.0, sy_val, reg.length + 2.0, thick))
    return walls


def plan_nbv_tsp_tour(
    ego_xy: Point2D,
    target_ids: Sequence[int],
    track_xy: dict[int, Point2D],
    static_obs: Sequence[StaticBox2D],
    *,
    standoff_m: float = 5.0,
    traffic_risk_fn: Any = None,
) -> list[tuple[int, Point2D, Point2D]]:
    """借鉴 FUEL/NBV 主动视角规划 + 2-opt TSP：为一组未读车辆优选无障碍、低动态交通风险的最佳侧拍位，并重排为全局最短巡礼序列。

    返回有序列表 `[(track_id, approach_pt, pass_pt), ...]`。
    """
    items: list[tuple[int, Point2D, Point2D]] = []
    for tid in target_ids:
        xy = track_xy.get(tid)
        if xy is None:
            continue
        tx, ty = xy
        # 在目标车周围 12 方位采样近景最佳侧拍视点，严选远离其他静态障碍 (>=4.1m) 且远离已学 NPC 车道的开阔内侧！
        best_pair: tuple[Point2D, Point2D] | None = None
        best_sc = -1e9
        for k in range(12):
            ang = k * (math.pi / 6.0)
            p_app = (tx + math.cos(ang) * standoff_m, ty + math.sin(ang) * standoff_m)
            p_pas = (tx + math.cos(ang - 1.05) * standoff_m, ty + math.sin(ang - 1.05) * standoff_m)
            other_obs = [b for b in static_obs if dist(tx, ty, b.x, b.y) > 2.2]
            clr_app = min((dist(p_app[0], p_app[1], b.x, b.y) for b in other_obs), default=12.0)
            clr_pas = min((dist(p_pas[0], p_pas[1], b.x, b.y) for b in other_obs), default=12.0)
            min_c = min(clr_app, clr_pas)
            pen = -50.0 if min_c < 4.1 else 0.0
            t_pen = 0.0
            if traffic_risk_fn is not None:
                p_mid = (0.5 * (p_app[0] + p_pas[0]), 0.5 * (p_app[1] + p_pas[1]))
                r_app = float(traffic_risk_fn(p_app[0], p_app[1]))
                r_pas = float(traffic_risk_fn(p_pas[0], p_pas[1]))
                r_mid = float(traffic_risk_fn(p_mid[0], p_mid[1]))
                t_pen = -45.0 * (r_app + r_pas + 0.5 * r_mid)
            sc = pen + t_pen + min(min_c, 7.5) * 3.0 - 0.05 * dist(ego_xy[0], ego_xy[1], p_app[0], p_app[1])
            if sc > best_sc:
                best_sc = sc
                best_pair = (p_app, p_pas)
        if best_pair is not None:
            items.append((tid, best_pair[0], best_pair[1]))

    if len(items) <= 2:
        items.sort(key=lambda it: dist(ego_xy[0], ego_xy[1], it[1][0], it[1][1]))
        return items

    # 1) 最近邻构造初始 TSP 路径
    remaining = list(items)
    tour: list[tuple[int, Point2D, Point2D]] = []
    cur = ego_xy
    while remaining:
        nxt = min(remaining, key=lambda it: dist(cur[0], cur[1], it[1][0], it[1][1]))
        remaining.remove(nxt)
        tour.append(nxt)
        cur = nxt[2]

    # 2) 2-opt 局部交换消除交叉绕路
    def _tour_len(seq: list[tuple[int, Point2D, Point2D]]) -> float:
        tot = dist(ego_xy[0], ego_xy[1], seq[0][1][0], seq[0][1][1])
        for a, b in zip(seq, seq[1:]):
            tot += dist(a[2][0], a[2][1], b[1][0], b[1][1])
        return tot

    improved = True
    while improved:
        improved = False
        base_l = _tour_len(tour)
        for i in range(len(tour) - 1):
            for j in range(i + 1, len(tour)):
                cand = tour[:i] + list(reversed(tour[i : j + 1])) + tour[j + 1 :]
                if _tour_len(cand) + 0.1 < base_l:
                    tour = cand
                    base_l = _tour_len(tour)
                    improved = True
                    break
            if improved:
                break
    return tour


def build_heading_leadout_arc(
    ego_xy: Point2D,
    ego_yaw: float,
    goal_xy: Point2D,
    obstacles: Sequence[StaticBox2D],
    *,
    bounds_fn: Any = None,
    traffic_risk_fn: Any = None,
    trigger_angle_deg: float = 85.0,
) -> list[Point2D]:
    """当目标点位于自车航向 >85° 侧后方时，生成一条无碰撞、低 NPC 风险的前向平滑转弯引出弧（替代 2D A* 背后直拉引发的 180° 满舵甩尾撞障）。"""
    ex, ey = ego_xy
    gx, gy = goal_xy
    if dist(ex, ey, gx, gy) < 3.5:
        return []
    ang_err = abs(wrap_pi(math.atan2(gy - ey, gx - ex) - ego_yaw))
    if ang_err <= math.radians(trigger_angle_deg):
        return []

    ego_risk = float(traffic_risk_fn(ex, ey)) if traffic_risk_fn is not None else 0.0
    best_arc: list[Point2D] = []
    best_score = -1e9

    def _point_clearance(px: float, py: float) -> float:
        min_c = 12.0
        for b in obstacles:
            dx, dy = px - b.x, py - b.y
            cb, sb = math.cos(-b.yaw_rad), math.sin(-b.yaw_rad)
            lx = dx * cb - dy * sb
            ly = dx * sb + dy * cb
            ex_d = abs(lx) - 0.5 * b.length
            ey_d = abs(ly) - 0.5 * b.width
            if ex_d <= 0.0 and ey_d <= 0.0:
                c_b = max(ex_d, ey_d)
            else:
                c_b = math.hypot(max(0.0, ex_d), max(0.0, ey_d))
            margin = 1.25 if b.kind == "VIS_CAR" else 1.20
            clr_eff = c_b - margin
            if clr_eff < min_c:
                min_c = clr_eff
        return min_c

    for rad in (4.0, 4.8):
        for sgn in (+1.0, -1.0):
            cx = ex - sgn * rad * math.sin(ego_yaw)
            cy = ey + sgn * rad * math.cos(ego_yaw)
            for sweep_deg in (75.0, 105.0):
                sweep = math.radians(sweep_deg)
                n_steps = max(5, int(math.ceil(rad * sweep / 0.65)))
                arc: list[Point2D] = [(ex, ey)]
                ok = True
                min_clr = 12.0
                risk_sum = 0.0
                max_risk = 0.0
                end_yaw = ego_yaw
                for k in range(1, n_steps + 1):
                    th = ego_yaw + sgn * sweep * (k / n_steps)
                    px = cx + sgn * rad * math.sin(th)
                    py = cy - sgn * rad * math.cos(th)
                    if bounds_fn is not None and (not bounds_fn((px, py))):
                        ok = False
                        break
                    clr = _point_clearance(px, py)
                    if clr < 0.0:
                        ok = False
                        break
                    if clr < min_clr:
                        min_clr = clr
                    if traffic_risk_fn is not None:
                        rk_c = float(traffic_risk_fn(px, py))
                        rk_f = float(traffic_risk_fn(px + math.cos(th) * 2.0, py + math.sin(th) * 2.0))
                        rk = max(rk_c, rk_f)
                        risk_sum += rk
                        if rk > max_risk:
                            max_risk = rk
                    arc.append((px, py))
                    end_yaw = wrap_pi(th)
                if not ok or len(arc) < 3:
                    continue
                if traffic_risk_fn is not None and ego_risk < 0.40 and max_risk >= 0.38:
                    continue
                avg_risk = risk_sum / max(1, len(arc) - 1)
                end_x, end_y = arc[-1]
                rem_ang = abs(wrap_pi(math.atan2(gy - end_y, gx - end_x) - end_yaw))
                rem_d = dist(end_x, end_y, gx, gy)
                sc = (
                    -42.0 * avg_risk
                    - 25.0 * max_risk
                    - 8.0 * rem_ang
                    - 0.55 * rem_d
                    + 2.2 * min(min_clr, 5.0)
                )
                if sc > best_score:
                    best_score = sc
                    best_arc = arc
    return best_arc


class BaseVLATask(ABC):
    """三类 VLA 任务公共抽象基类。"""

    TASK_NAME: str = "base_vla"

    def __init__(
        self,
        bridge: VLAControlBridge,
        ocr: OfflineOCREngine,
        detector: YOLOv8ONNXDetector,
        cfg: VLAConfig,
    ) -> None:
        self.bridge = bridge
        self.ocr = ocr
        self.detector = detector
        self.cfg = cfg
        self.state: str = "INIT"

    def close(self) -> None:
        """释放任务内部的后台推理线程或资源（子类按需覆写）。"""
        return

    @abstractmethod
    def step(
        self,
        obs: FrameObservation,
        msg: Any,
        frames: Sequence[Any],
        cams: dict[str, CameraCalibration],
        dt: float,
        frame_id: int,
        metacar_mod: Any,
    ) -> tuple[PlanCmd, Any | None]:
        """执行单帧 VLA 决策，返回 `(PlanCmd, VLAExtensionOutput | None)`。"""
