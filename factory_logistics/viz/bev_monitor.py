"""OpenCV 2D 多车战术鸟瞰仪表盘（显示路网、封闭红区、6 m 互斥锁、30 m 观测圈、窄口轨迹与泊位收敛等级）。"""

from __future__ import annotations

from typing import Mapping

from ..perception.world_state import FleetWorldModel
from ..planning.road_graph import RoleIsolatedRoadGraph
from ..scheduler.task_scheduler import VehicleDirective


class MultiVehicleBEVMonitor:
    """实时多车协同态势可视化器（仅当 `--bev` 开启时加载 cv2/numpy，评测默认零额外开销）。"""

    def __init__(self, enabled: bool = False, width_px: int = 1280, height_px: int = 760) -> None:
        self.enabled = bool(enabled)
        self.w = width_px
        self.h = height_px
        self._cv2 = None
        self._np = None
        self._window_name = "Factory-Warehouse Multi-Vehicle Tactical BEV"
        if self.enabled:
            try:
                import cv2  # type: ignore[import-not-found]
                import numpy as np  # type: ignore[import-not-found]
                self._cv2 = cv2
                self._np = np
            except ImportError:
                print("[BEV] 当前 Python 环境未安装 opencv-python/numpy，已自动关闭 --bev 监控窗。")
                self.enabled = False

    def _world_to_px(self, x: float, y: float, bounds: tuple[float, float, float, float]) -> tuple[int, int]:
        min_x, max_x, min_y, max_y = bounds
        pad = 45
        span_x = max(10.0, max_x - min_x)
        span_y = max(10.0, max_y - min_y)
        scale = min((self.w - 2 * pad) / span_x, (self.h - 2 * pad - 70) / span_y)
        px = int(pad + (x - min_x) * scale)
        py = int(self.h - pad - (y - min_y) * scale)
        return (px, py)

    def render(
        self,
        world: FleetWorldModel,
        graph: RoleIsolatedRoadGraph,
        directives: Mapping[str, VehicleDirective],
        blocked_roads: set[str],
        strategy_name: str,
    ) -> bool:
        """渲染一帧战术画面；若用户按下 `q` 或 `ESC` 返回 False 请求平滑退出。"""
        if not self.enabled or self._cv2 is None or self._np is None:
            return True
        cv2 = self._cv2
        np = self._np

        canvas = np.full((self.h, self.w, 3), (24, 30, 42), dtype=np.uint8)
        bounds = world.static_data.map_bounds or (-170.0, 210.0, -110.0, 110.0)

        # 1) 15 km/h 限速区（暗橙框）
        for zone in world.static_data.speed_zones:
            if len(zone.polygon) >= 3:
                pts = np.array([self._world_to_px(p[0], p[1], bounds) for p in zone.polygon], dtype=np.int32)
                cv2.polylines(canvas, [pts], True, (40, 130, 210), 1)

        # 2) 道路中心线与封闭道路（封闭路段标亮红色）
        for ln in graph.lanes.values():
            is_closed = ln.road_id in blocked_roads
            col = (60, 60, 225) if is_closed else (82, 96, 118)
            pts = np.array([self._world_to_px(p[0], p[1], bounds) for p in ln.centerline], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, col, 3 if is_closed else 2)

        # 3) 中央互斥控制区
        if graph.mutex_center is not None:
            mc_px = self._world_to_px(graph.mutex_center[0], graph.mutex_center[1], bounds)
            edge_px = self._world_to_px(graph.mutex_center[0] + graph.mutex_radius_m, graph.mutex_center[1], bounds)
            rad_px = max(10, abs(edge_px[0] - mc_px[0]))
            owner = world.task_state.intersection_owner
            m_col = (50, 180, 255) if owner else (110, 200, 130)
            cv2.circle(canvas, mc_px, rad_px, m_col, 2)
            cv2.putText(canvas, f"MUTEX:{owner or 'FREE'}", (mc_px[0] - 42, mc_px[1] - rad_px - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, m_col, 1)

        # 4) 信号点 A/B/C、动态路障、必经点 O 与泊位 D/E
        for sig in world.signals:
            if sig.anchor is not None:
                p = self._world_to_px(sig.anchor[0], sig.anchor[1], bounds)
                c = (90, 220, 120) if sig.verified else (255, 210, 70)
                cv2.circle(canvas, p, 7, c, -1)
                cv2.putText(canvas, sig.object_id, (p[0] + 9, p[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, c, 1)

        if world.roadblock is not None and world.roadblock.anchor is not None:
            rp = self._world_to_px(world.roadblock.anchor[0], world.roadblock.anchor[1], bounds)
            rc = (120, 230, 140) if world.roadblock.scanned else (80, 90, 255)
            cv2.rectangle(canvas, (rp[0] - 7, rp[1] - 7), (rp[0] + 7, rp[1] + 7), rc, 2)
            cv2.putText(canvas, "SCAN_F", (rp[0] + 10, rp[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, rc, 1)

        if world.checkpoint_o is not None and world.checkpoint_o.anchor is not None:
            op = self._world_to_px(world.checkpoint_o.anchor[0], world.checkpoint_o.anchor[1], bounds)
            oc = (100, 240, 160) if world.checkpoint_o.completed else (235, 160, 255)
            cv2.circle(canvas, op, 9, oc, 2)
            cv2.putText(canvas, "O(300)", (op[0] + 11, op[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, oc, 1)

        for bid, berth in world.berths.items():
            if berth.anchor is not None:
                bp = self._world_to_px(berth.anchor[0], berth.anchor[1], bounds)
                bc = (80, 240, 120) if berth.is_delivered else ((80, 220, 255) if berth.is_exact else (160, 160, 160))
                cv2.rectangle(canvas, (bp[0] - 9, bp[1] - 6), (bp[0] + 9, bp[1] + 6), bc, 2)
                cv2.putText(canvas, f"{bid}[{berth.information_level}]", (bp[0] - 32, bp[1] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.40, bc, 1)

        # 5) 规划轨迹与各车 OBB + 30m 观测圈
        for vid, ego in world.egos.items():
            ep = self._world_to_px(ego.center_xy[0], ego.center_xy[1], bounds)
            v_col = (60, 195, 255) if ego.role == "truck" else (190, 245, 110)
            d_cmd = directives.get(vid)
            if d_cmd is not None and len(d_cmd.path) >= 2:
                p_arr = np.array([self._world_to_px(pt[0], pt[1], bounds) for pt in d_cmd.path[::2]], dtype=np.int32)
                cv2.polylines(canvas, [p_arr], False, v_col, 1)

            if len(ego.corners) >= 4:
                c_arr = np.array([self._world_to_px(pt[0], pt[1], bounds) for pt in ego.corners], dtype=np.int32)
                cv2.fillPoly(canvas, [c_arr], v_col)
            else:
                cv2.circle(canvas, ep, 6, v_col, -1)

            disp_tag = ego.profile.display_name or vid
            tag = f"{disp_tag}[{ego.role[0].upper()}]({ego.speed_mps * 3.6:.0f}km/h)"
            if d_cmd is not None:
                tag += f":{d_cmd.task_kind}"
            cv2.putText(canvas, tag, (ep[0] + 8, ep[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (235, 242, 250), 1)

        # 6) 顶部 HUD 状态栏
        ts = world.task_state
        hud = (
            f"Strategy: {strategy_name} | t={world.sim_time_s:.1f}s | "
            f"Signals: {ts.verified_signal_count}/{ts.total_signal_count} | "
            f"Scan: {'DONE' if (world.roadblock and world.roadblock.scanned) else 'WAIT'} | "
            f"Junction: {len(world.completed_junction_trucks)}/{len(world.truck_ids)} | "
            f"Delivered: {len(world.delivered_berth_by_truck)}/{len(world.berths)}"
        )
        cv2.rectangle(canvas, (0, 0), (self.w, 42), (14, 18, 26), -1)
        cv2.putText(canvas, hud, (16, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (230, 245, 238), 1)

        cv2.imshow(self._window_name, canvas)
        key = cv2.waitKey(1) & 0xFF
        return key not in (27, ord("q"))

    def close(self) -> None:
        if self.enabled and self._cv2 is not None:
            try:
                self._cv2.destroyWindow(self._window_name)
            except Exception:
                pass
