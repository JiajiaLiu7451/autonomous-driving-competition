"""可选本地鸟瞰（BEV）调试窗口：实时可视化道路、停止线、信号灯、参考线、预瞄点、障碍物、空闲车位与当前 L1/L2/L3 算法等级。"""

from __future__ import annotations

import math
from typing import Any, Sequence

from .geometry import obb_corners

_CN_TAG_MAP = (
    ("基础易懂版", "Basic"),
    ("进阶稳健版", "Adv"),
    ("决赛高阶版", "Pro"),
    ("混合:", "mix:"),
    ("转向", "steer:"),
    ("控速", "speed:"),
    ("弯速", "curve:"),
    ("变道", "lc:"),
    ("泊车", "park:"),
)


def _ascii_hud(text: str) -> str:
    s = text
    for cn, en in _CN_TAG_MAP:
        s = s.replace(cn, en)
    return "".join(ch if 32 <= ord(ch) <= 126 else "?" for ch in s)


class OptionalBEVViewer:
    WINDOW_NAME = "Scenarios_27_Tiered BEV"

    def __init__(self, enabled: bool = False, size: int = 640, meters_span: float = 68.0, wait_ms: int = 1) -> None:
        self.enabled = enabled
        self.size = size
        self.scale = size / meters_span
        self.wait_ms = max(1, int(wait_ms))
        self.quit_requested = False
        self.skip_requested = False
        self._paused = False
        self._cv2 = None
        self._np = None
        if self.enabled:
            try:
                import cv2
                import numpy as np

                self._cv2 = cv2
                self._np = np
            except ImportError:
                print(
                    "[BEV 提示] 当前 Python 环境未安装 opencv-python (cv2)，已自动跳过鸟瞰窗口。\n"
                    "          在 Anaconda 环境下请改用 `python`（或安装 `pip install opencv-python`）后再加 `--bev`。"
                )
                self.enabled = False

    def reset_flags(self) -> None:
        """切换下一题前重置跳过与暂停状态（保留 quit_requested）。"""
        self.skip_requested = False
        self._paused = False

    def _world_to_px(self, ego_x: float, ego_y: float, ego_yaw: float, wx: float, wy: float) -> tuple[int, int]:
        dx, dy = wx - ego_x, wy - ego_y
        cos_y, sin_y = math.cos(ego_yaw), math.sin(ego_yaw)
        fwd = dx * cos_y + dy * sin_y
        lat = -dx * sin_y + dy * cos_y
        return int(self.size * 0.5 - lat * self.scale), int(self.size * 0.72 - fwd * self.scale)

    def _draw_obb(
        self, canvas: Any, ego: Any, cx: float, cy: float, cyaw: float, length: float, width: float,
        color: tuple[int, int, int], filled: bool = True,
    ) -> None:
        cv2, np = self._cv2, self._np
        pts = np.array(
            [self._world_to_px(ego.x, ego.y, ego.yaw, x, y) for x, y in obb_corners(cx, cy, cyaw, length, width)],
            dtype=np.int32,
        )
        if filled:
            cv2.fillPoly(canvas, [pts], color)
        else:
            cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=2)

    def render(
        self,
        obs: Any,
        path: Sequence[tuple[float, float]],
        cmd: Any,
        tag: str = "",
        topology: Any = None,
    ) -> bool:
        """渲染一帧鸟瞰图；按 Space 暂停/继续，N 跳过本题，Q/ESC 退出全部。"""
        if not self.enabled or self._cv2 is None or self._np is None:
            return True
        cv2, np = self._cv2, self._np
        canvas = np.full((self.size, self.size, 3), 26, dtype=np.uint8)
        ego = obs.ego

        if topology is not None:
            for lane in getattr(topology, "lanes", {}).values():
                pts_src = lane.centerline[::2] if len(lane.centerline) > 2 else lane.centerline
                lpts = [self._world_to_px(ego.x, ego.y, ego.yaw, px, py) for px, py in pts_src]
                for p0, p1 in zip(lpts, lpts[1:]):
                    cv2.line(canvas, p0, p1, (70, 70, 70), 1)
            for sl in getattr(topology, "stop_lines", []):
                s0 = self._world_to_px(ego.x, ego.y, ego.yaw, sl.p1[0], sl.p1[1])
                s1 = self._world_to_px(ego.x, ego.y, ego.yaw, sl.p2[0], sl.p2[1])
                cv2.line(canvas, s0, s1, (220, 220, 255), 3)

        if len(path) >= 2:
            pts = [self._world_to_px(ego.x, ego.y, ego.yaw, px, py) for px, py in path]
            for p0, p1 in zip(pts, pts[1:]):
                cv2.line(canvas, p0, p1, (80, 215, 95), 2)

        for sl in obs.parking_slots:
            col = (95, 95, 95) if sl.is_occupied else (0, 235, 175)
            self._draw_obb(canvas, ego, sl.x, sl.y, sl.yaw, sl.length, sl.width, col, filled=False)

        for ob in obs.all_obstacles:
            if ob in obs.vulnerable_users:
                op = self._world_to_px(ego.x, ego.y, ego.yaw, ob.x, ob.y)
                cv2.circle(canvas, op, 8, (50, 50, 255), -1)
                cv2.circle(canvas, op, int(4.2 * self.scale), (50, 50, 160), 1)
            else:
                self._draw_obb(canvas, ego, ob.x, ob.y, ob.yaw, ob.length, ob.width, (240, 155, 45), filled=True)

        if obs.end_point is not None:
            gp = self._world_to_px(ego.x, ego.y, ego.yaw, obs.end_point[0], obs.end_point[1])
            cv2.circle(canvas, gp, 9, (255, 190, 0), 2)

        self._draw_obb(canvas, ego, ego.x, ego.y, ego.yaw, ego.length, ego.width, (240, 245, 245), filled=True)
        lp = self._world_to_px(ego.x, ego.y, ego.yaw, cmd.lookahead[0], cmd.lookahead[1])
        cv2.circle(canvas, lp, 6, (0, 240, 255), -1)

        hud_tag = _ascii_hud(tag)
        line1 = f"{hud_tag} | t={obs.used_time:4.1f}s | v={ego.speed * 3.6:4.1f}km/h (tgt {cmd.target_speed * 3.6:4.1f}) | a={ego.accel_lon:+4.2f}"
        line2 = f"mode={cmd.mode} | gear={ego.gear} | lat={cmd.lat_err:+.2f}m | {_ascii_hud(str(cmd.reason))}"
        cv2.rectangle(canvas, (0, 0), (self.size, 56), (18, 18, 18), -1)
        cv2.putText(canvas, line1[:82], (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(canvas, line2[:82], (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 230, 250), 1, cv2.LINE_AA)

        light = getattr(obs, "light", None)
        if light is not None and getattr(light, "valid", False):
            st = getattr(light, "straight", 2)
            scene_name = str(getattr(obs, "scene_name", "") or "")
            if "左转" in scene_name:
                st = getattr(light, "left", st)
            elif "右转" in scene_name:
                st = getattr(light, "right", st)
            st_color = {1: (40, 40, 245), 2: (60, 230, 60), 3: (0, 215, 255)}.get(st, (160, 160, 160))
            cv2.circle(canvas, (self.size - 26, 28), 11, st_color, -1)

        cv2.rectangle(canvas, (0, self.size - 24), (self.size, self.size), (18, 18, 18), -1)
        cv2.putText(
            canvas,
            "[Space] Pause/Resume   [N] Next Scene   [Q / ESC] Quit",
            (10, self.size - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (175, 175, 175),
            1,
            cv2.LINE_AA,
        )

        cv2.imshow(self.WINDOW_NAME, canvas)
        key = cv2.waitKey(self.wait_ms) & 0xFF
        if key == ord(" "):
            self._paused = True
        while self._paused:
            paused_canvas = canvas.copy()
            cv2.putText(
                paused_canvas,
                "PAUSED",
                (self.size - 110, self.size - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 215, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(self.WINDOW_NAME, paused_canvas)
            key = cv2.waitKey(30) & 0xFF
            if key == ord(" "):
                self._paused = False
            elif key in (ord("n"), ord("N"), 27, ord("q"), ord("Q")):
                self._paused = False
                break

        if key in (ord("n"), ord("N")):
            self.skip_requested = True
            return False
        if key in (27, ord("q"), ord("Q")):
            self.quit_requested = True
            return False
        return True

    def close(self) -> None:
        if self.enabled and self._cv2 is not None:
            try:
                self._cv2.destroyAllWindows()
            except Exception:
                pass
