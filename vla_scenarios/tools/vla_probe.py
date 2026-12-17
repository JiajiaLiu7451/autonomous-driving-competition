"""VLA 阶段一双模平台探针（自动安全低速巡边 + 随时 WASD 键盘接管/按键抓拍）。

用法（激活含 metacar 的 Miniconda 环境，在工作区根目录执行）：
  python -m vla_scenarios.tools.vla_probe --tag scene21
  python -m vla_scenarios.tools.vla_probe --tag scene22
  python -m vla_scenarios.tools.vla_probe --tag scene23
  # 离线自检（无需启动平台）：
  python -m vla_scenarios.tools.vla_probe --mock

快捷键（终端窗口或 OpenCV 预览窗口均响应）：
  W / S   : 手动前进 / 倒车（按下自动切为 MANUAL）
  A / D   : 手动左转 / 右转（已按平台 steer_sign 校准）
  X       : 紧急刹停
  Space   : 立即抓拍当前全路相机高清无损 PNG + 全量 SimCarMsg JSON
  M       : 切换 AUTO（自动安全巡边） / MANUAL（手动驾驶）
  P       : 切换 P 挡驻停
  Q / Esc : 安全刹停并退出，生成 summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# 兼容直接运行脚本 `python vla_scenarios/tools/vla_probe.py`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vla_scenarios.config import VLAConfig  # noqa: E402
from vla_scenarios.core.control_bridge import (  # noqa: E402
    PlanCmd,
    StaticBox2D,
    VLAControlBridge,
    cumulative_arc_lengths,
    dist,
    resample_polyline,
    sim_dt,
    wrap_pi,
)

try:
    import msvcrt  # Windows 终端非阻塞按键读取
except ImportError:
    msvcrt = None  # type: ignore[assignment]


def _safe_dump(obj: Any, *, by_alias: bool = False) -> Any:
    """将 Pydantic 模型、Enum、dataclass 或普通 Python 对象安全转为可 JSON 序列化结构。"""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json", by_alias=by_alias)
    if hasattr(obj, "value") and not isinstance(obj, (dict, list, tuple)):
        return obj.value
    if isinstance(obj, dict):
        return {str(k): _safe_dump(v, by_alias=by_alias) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe_dump(v, by_alias=by_alias) for v in obj]
    if hasattr(obj, "__dict__"):
        return {k: _safe_dump(v, by_alias=by_alias) for k, v in obj.__dict__.items() if not k.startswith("_")}
    return str(obj)


def _sanitize_name(text: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff_-]+", "_", (text or "").strip())
    return cleaned.strip("_") or "vla_scene"


def _guess_task_type(static_data: Any) -> str:
    ext = getattr(static_data, "vla_extension", None)
    if ext is None:
        return "non_vla"
    regions = getattr(ext, "regions", None) or []
    rtypes = {getattr(getattr(r, "type", None), "name", str(getattr(r, "type", ""))) for r in regions}
    if "FUNCTION_ZONE" in rtypes or "2" in rtypes:
        return "2.3_function_zone"
    if "RESTRICTED_PARKING" in rtypes or "1" in rtypes:
        return "2.2_illegal_parking"
    if getattr(ext, "buildings", None):
        return "2.1_nav_park"
    if regions:
        return "2.2_or_2.3_parking_zone"
    return "vla_unknown"


def _build_probe_crawl_path(
    start_x: float,
    start_y: float,
    start_yaw: float,
    buildings: list[StaticBox2D],
    regions: list[StaticBox2D],
    perimeter_pad: float = 4.0,
) -> tuple[list[tuple[float, float]], list[float], bool]:
    """根据场景几何自动生成安全的探针巡边路线（有 regions 绕外圈，无 regions 沿车头缓进 14m）。"""
    if regions:
        xs: list[float] = []
        ys: list[float] = []
        for r in regions:
            for cx, cy in r.corners():
                xs.append(cx)
                ys.append(cy)
        min_x, max_x = min(xs) - perimeter_pad, max(xs) + perimeter_pad
        min_y, max_y = min(ys) - perimeter_pad, max(ys) + perimeter_pad
        corners = [
            (min_x, min_y),
            (max_x, min_y),
            (max_x, max_y),
            (min_x, max_y),
        ]
        # 从离起步点最近的角点切入，并按起步车头朝向决定顺/逆时针
        nearest_i = min(range(4), key=lambda i: dist(start_x, start_y, corners[i][0], corners[i][1]))
        ccw = [corners[(nearest_i + k) % 4] for k in range(4)]
        cw = [corners[(nearest_i - k) % 4] for k in range(4)]

        def _dir_score(seq: list[tuple[float, float]]) -> float:
            p0, p1 = seq[0], seq[1]
            ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
            return abs(wrap_pi(ang - start_yaw))

        ordered = ccw if _dir_score(ccw) <= _dir_score(cw) else cw
        raw_pts = [(start_x, start_y), *ordered, ordered[0]]
        path = resample_polyline(raw_pts, step=0.8)
        return path, cumulative_arc_lengths(path), True

    # 2.1 场景（无 regions）：先沿初始朝向缓进 14m，足以完成读牌近景采图与 2m 航向自检
    raw_pts = [
        (start_x, start_y),
        (start_x + math.cos(start_yaw) * 14.0, start_y + math.sin(start_yaw) * 14.0),
    ]
    path = resample_polyline(raw_pts, step=0.8)
    return path, cumulative_arc_lengths(path), False


def _poll_terminal_keys() -> list[str]:
    """非阻塞读取 Windows 终端按键。"""
    keys: list[str] = []
    if msvcrt is None:
        return keys
    try:
        while msvcrt.kbhit():
            ch = msvcrt.getwch()
            if ch in ("\x00", "\xe0"):
                if msvcrt.kbhit():
                    _ = msvcrt.getwch()
                continue
            keys.append(ch)
    except Exception:
        pass
    return keys


def _render_preview_mosaic(
    frames: list[Any],
    hud_lines: list[str],
    max_width: int = 1280,
) -> np.ndarray | None:
    """将多路相机画面拼成网格并叠加状态栏，便于肉眼核对贴纸清晰度与视野。"""
    valid = [(getattr(f, "id", f"cam{i}"), getattr(f, "frame", None)) for i, f in enumerate(frames)]
    valid = [(cid, img) for cid, img in valid if isinstance(img, np.ndarray) and img.ndim == 3]
    if not valid:
        return None

    n = len(valid)
    cols = 1 if n == 1 else (2 if n <= 4 else 3)
    rows = int(math.ceil(n / cols))
    tile_w = max(240, max_width // cols)
    h0, w0 = valid[0][1].shape[:2]
    tile_h = max(160, int(round(tile_w * (h0 / max(1, w0)))))

    canvas = np.zeros((rows * tile_h + 68, cols * tile_w, 3), dtype=np.uint8)
    canvas[:] = (22, 28, 34)
    for idx, (cid, img) in enumerate(valid):
        r, c = divmod(idx, cols)
        resized = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        y0, x0 = 68 + r * tile_h, c * tile_w
        canvas[y0 : y0 + tile_h, x0 : x0 + tile_w] = resized
        label = f"{cid} ({img.shape[1]}x{img.shape[0]})"
        cv2.rectangle(canvas, (x0 + 6, y0 + 6), (x0 + 14 + len(label) * 9, y0 + 30), (0, 0, 0), -1)
        cv2.putText(canvas, label, (x0 + 10, y0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (110, 255, 190), 1, cv2.LINE_AA)

    for i, line in enumerate(hud_lines[:3]):
        cv2.putText(canvas, line, (12, 20 + i * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 245, 255), 1, cv2.LINE_AA)
    return canvas


def _build_mock_session():
    """本地无平台自检用伪造 VLA 会话（验证探针落盘、巡边规划、安全盾与离线查看器全链路）。"""
    from dataclasses import dataclass, field as dc_field

    @dataclass
    class _Vec3:
        x: float
        y: float
        z: float = 0.0

    @dataclass
    class _Euler:
        ori_x: float = 0.0
        ori_y: float = 0.0
        ori_z: float = 0.0

    @dataclass
    class _CamInfo:
        id: str
        fov: float = 90.0
        image_width: int = 640
        image_height: int = 360
        intrinsic_matrix: list[float] = dc_field(default_factory=lambda: [320.0, 0.0, 320.0, 0.0, 320.0, 180.0, 0.0, 0.0, 1.0])
        orientation: _Euler = dc_field(default_factory=_Euler)
        position: _Vec3 = dc_field(default_factory=lambda: _Vec3(1.5, 0.0, 1.4))

    @dataclass
    class _Sensor:
        ego_rgb_cams: list[_CamInfo]
        v2x_cams: list[_CamInfo] = dc_field(default_factory=list)

    @dataclass
    class _Building:
        id: str
        name: str
        pos_x: float
        pos_y: float
        pos_z: float = 0.0
        ori_x: float = 0.0
        ori_y: float = 0.0
        ori_z: float = 0.0
        length: float = 16.0
        width: float = 12.0
        height: float = 15.0

    @dataclass
    class _RegionType:
        name: str
        value: int

    @dataclass
    class _Region:
        id: str
        type: _RegionType
        pos_x: float
        pos_y: float
        pos_z: float = 0.0
        ori_x: float = 0.0
        ori_y: float = 0.0
        ori_z: float = 0.0
        length: float = 20.0
        width: float = 12.0

    @dataclass
    class _VLAExt:
        buildings: list[_Building]
        regions: list[_Region]

    @dataclass
    class _Static:
        roads: list[Any] = dc_field(default_factory=list)
        route: list[Any] = dc_field(default_factory=list)
        sub_scenes: list[Any] = dc_field(default_factory=list)
        vla_extension: _VLAExt | None = None

    @dataclass
    class _Pose:
        pos_x: float
        pos_y: float
        pos_z: float = 0.0
        vel_x: float = 0.0
        vel_y: float = 0.0
        vel_z: float = 0.0
        ori_x: float = 0.0
        ori_y: float = 0.0
        ori_z: float = 0.0

    @dataclass
    class _MainVeh:
        id: int = 0
        speed: float = 0.0
        gear: int = 1
        throttle: float = 0.0
        brake: float = 0.0
        steering: float = 0.0
        length: float = 4.6
        width: float = 1.92
        height: float = 1.5

    @dataclass
    class _Obs:
        id: int
        type: int
        pos_x: float
        pos_y: float
        pos_z: float = 0.0
        vel_x: float = 0.0
        vel_y: float = 0.0
        vel_z: float = 0.0
        ori_x: float = 0.0
        ori_y: float = 0.0
        ori_z: float = 0.0
        length: float = 4.6
        width: float = 1.9
        height: float = 1.5
        extra_info: str | None = None

    @dataclass
    class _Status:
        end_point: Any = None
        sub_scene_name: str = "mock_vla_parking_audit"
        time_limit: float = 200.0
        used_time: float = 0.0

    @dataclass
    class _Msg:
        main_vehicle: _MainVeh
        obstacles: list[_Obs]
        pose_gnss: _Pose
        scene_status: _Status
        sensor: _Sensor
        traffic_light_groups: list[Any] = dc_field(default_factory=list)
        trajectory: list[Any] = dc_field(default_factory=list)

    @dataclass
    class _CamFrame:
        id: str
        frame: np.ndarray

    class _MockGearMode:
        NEUTRAL = 0
        DRIVE = 1
        REVERSE = 2
        PARKING = 3

    @dataclass
    class _MockVC:
        throttle: float = 0.0
        brake: float = 0.0
        steering: float = 0.0
        gear: int = 1
        left_blinker_on: bool = False
        right_blinker_on: bool = False
        hazard_lights_on: bool = False
        headlights_on: bool = False

    class _MockMetacar:
        GearMode = _MockGearMode
        VehicleControl = _MockVC

    class _MockAPI:
        def __init__(self) -> None:
            self._static = _Static(
                vla_extension=_VLAExt(
                    buildings=[_Building(id="B1", name="锦汇华庭B栋", pos_x=32.0, pos_y=20.0)],
                    regions=[
                        _Region(id="R_NORM", type=_RegionType("NORMAL_PARKING", 0), pos_x=10.0, pos_y=8.0, length=18.0, width=8.0),
                        _Region(id="R_NO", type=_RegionType("RESTRICTED_PARKING", 1), pos_x=10.0, pos_y=18.0, length=12.0, width=6.0),
                    ],
                )
            )
            self._x, self._y, self._yaw, self._v = -4.0, 2.0, 0.0, 0.0
            self._last_vc = _MockVC()

        def connect(self) -> None:
            pass

        def get_scene_static_data(self):
            return self._static

        def set_vehicle_control(self, vc, vla_extension=None) -> None:
            self._last_vc = vc

        def main_loop(self):
            sensor = _Sensor(
                ego_rgb_cams=[
                    _CamInfo(id="front_cam", position=_Vec3(1.8, 0.0, 1.4), orientation=_Euler(0.0, 0.0, 0.0)),
                    _CamInfo(id="left_cam", position=_Vec3(0.0, 0.9, 1.4), orientation=_Euler(0.0, 0.0, 90.0)),
                ]
            )
            obstacles = [
                _Obs(id=101, type=30, pos_x=6.0, pos_y=8.0, length=5.2, width=2.5),
                _Obs(id=102, type=30, pos_x=12.0, pos_y=8.0, length=5.2, width=2.5),
                _Obs(id=201, type=6, pos_x=6.0, pos_y=8.0, length=4.5, width=1.85),   # 合规停放
                _Obs(id=202, type=6, pos_x=10.0, pos_y=18.0, length=4.5, width=1.85), # 占用禁停区
                _Obs(id=203, type=6, pos_x=13.8, pos_y=9.2, ori_z=22.0, length=4.5, width=1.85),  # 压线越界
            ]
            dt = 0.05
            for k in range(95):
                # 简单前向积分用于离线测试探针
                acc = 3.0 * self._last_vc.throttle - 4.5 * self._last_vc.brake
                self._v = max(0.0, min(8.0, self._v + acc * dt))
                delta = -self._last_vc.steering * 0.58  # 匹配 steer_sign=-1.0
                self._yaw = wrap_pi(self._yaw + (self._v / 2.8) * math.tan(delta) * dt)
                self._x += self._v * math.cos(self._yaw) * dt
                self._y += self._v * math.sin(self._yaw) * dt

                # 生成模拟画面（含测试文字）
                front_img = np.full((360, 640, 3), (42, 48, 55), dtype=np.uint8)
                cv2.rectangle(front_img, (120, 60), (520, 180), (240, 245, 250), -1)
                cv2.putText(front_img, "MOCK VLA FRONT", (165, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 40, 120), 2)
                left_img = np.full((360, 640, 3), (50, 56, 48), dtype=np.uint8)
                cv2.rectangle(left_img, (220, 110), (420, 260), (200, 180, 40), -1)
                cv2.putText(left_img, "ID: 27", (260, 195), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (10, 10, 10), 3)

                msg = _Msg(
                    main_vehicle=_MainVeh(speed=self._v, gear=int(self._last_vc.gear)),
                    obstacles=obstacles,
                    pose_gnss=_Pose(
                        pos_x=self._x,
                        pos_y=self._y,
                        vel_x=self._v * math.cos(self._yaw),
                        vel_y=self._v * math.sin(self._yaw),
                        ori_z=-math.degrees(self._yaw),  # 模拟平台 yaw_sign=-1.0
                    ),
                    scene_status=_Status(used_time=k * dt),
                    sensor=sensor,
                )
                yield msg, [_CamFrame("front_cam", front_img), _CamFrame("left_cam", left_img)]

    return _MockAPI(), _MockMetacar


def run_probe(args: argparse.Namespace) -> int:
    vla_cfg = VLAConfig.from_env()
    if args.speed is not None:
        vla_cfg.probe_speed_mps = max(0.8, min(5.0, float(args.speed)))

    if args.mock:
        api, metacar_mod = _build_mock_session()
        print("[PROBE] 离线 --mock 模式启动（不连接平台）", flush=True)
    else:
        try:
            import metacar as metacar_mod  # pyright: ignore[reportMissingImports]
        except ImportError as exc:
            raise RuntimeError("未找到 metacar 模块，请先激活安装了 metacar 的 Miniconda 环境。") from exc
        api = metacar_mod.SceneAPI()
        print("[PROBE] 等待 MetaCar 仿真平台连接（请在网页点击启动 VLA 场景）...", flush=True)
        api.connect()

    static_data = api.get_scene_static_data()
    task_guess = _guess_task_type(static_data)
    bridge = VLAControlBridge(static_data, vla_cfg=vla_cfg)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = _sanitize_name(args.tag) if args.tag else task_guess
    out_dir = vla_cfg.captures_dir / f"{tag}_{ts}"
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    # 1) 落盘全量静态数据（同时保存 Python 字段名和 JSON 原始别名，零信息损失）
    static_payload = {
        "captured_at": ts,
        "task_guess": task_guess,
        "has_vla_extension": getattr(static_data, "vla_extension", None) is not None,
        "python_fields": _safe_dump(static_data, by_alias=False),
        "wire_aliases": _safe_dump(static_data, by_alias=True),
    }
    (out_dir / "static_data.json").write_text(
        json.dumps(static_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=" * 78, flush=True)
    print(f"[PROBE] 已连接 | 推定题型={task_guess} | 抓包目录={out_dir}", flush=True)
    print(
        f"[STATIC] buildings={len(bridge.buildings)} | regions={len(bridge.regions)} "
        f"| roads={len(getattr(static_data, 'roads', None) or [])} "
        f"| route={len(getattr(static_data, 'route', None) or [])} "
        f"| sub_scenes={len(getattr(static_data, 'sub_scenes', None) or [])}",
        flush=True,
    )
    for b in bridge.buildings[:12]:
        print(
            f"  [Building] id={b.id} name='{b.name}' pos=({b.x:.2f},{b.y:.2f},{b.z:.2f}) "
            f"ori_z={b.raw_ori_z_deg:.1f}° size=({b.length:.1f}x{b.width:.1f}x{b.height:.1f})",
            flush=True,
        )
    for r in bridge.regions[:12]:
        print(
            f"  [Region]   id={r.id} type={r.kind} pos=({r.x:.2f},{r.y:.2f},{r.z:.2f}) "
            f"ori_z={r.raw_ori_z_deg:.1f}° size=({r.length:.1f}x{r.width:.1f})",
            flush=True,
        )
    print(
        "[KEYS] W/S=前后 A/D=左右 X=刹车 Space=立即抓拍 M=切自动/手动 P=驻车档 Q=退出",
        flush=True,
    )
    print("=" * 78, flush=True)

    mode = args.mode.upper()  # "AUTO" or "MANUAL"
    manual_throttle = 0.0
    manual_brake = 1.0
    manual_steer = 0.0
    manual_gear = 1
    manual_park = False
    last_manual_input_t = 0.0

    crawl_path: list[tuple[float, float]] = []
    crawl_s: list[float] = []
    crawl_loop = False
    crawl_hint = 0
    path_ready = False

    prev_wall = time.perf_counter()
    prev_used = -1.0
    frame_id = 0
    snaps_saved = 0
    last_snap_xy: tuple[float, float] | None = None
    last_snap_yaw: float | None = None
    last_snap_t = -999.0
    sensor_dumped = False
    seen_obs_summary: dict[int, dict[str, Any]] = {}
    cam_stats: list[dict[str, Any]] = []
    scene_name_seen = ""
    window_name = f"VLA Probe [{tag}]"
    preview_enabled = bool(args.preview) and (not args.mock)
    quit_requested = False

    frames_jsonl_path = out_dir / "frames_log.jsonl"
    with frames_jsonl_path.open("w", encoding="utf-8") as log_fp:
        try:
            for msg, frames in api.main_loop():
                now = time.perf_counter()
                dt = sim_dt(msg, now, prev_wall, prev_used)
                prev_wall = now
                cur_used = float(getattr(msg.scene_status, "used_time", prev_used if prev_used >= 0 else 0.0))
                prev_used = cur_used
                frame_id += 1

                obs = bridge.update_state(msg, dt)
                if obs.scene_name:
                    scene_name_seen = obs.scene_name

                # 记录所有出现过的障碍物概览
                for raw_ob in getattr(msg, "obstacles", None) or []:
                    oid = int(getattr(raw_ob, "id", 0))
                    otype = getattr(raw_ob, "type", 0)
                    seen_obs_summary[oid] = {
                        "id": oid,
                        "type": getattr(otype, "value", otype),
                        "type_name": getattr(otype, "name", str(otype)),
                        "pos_x": round(float(raw_ob.pos_x), 3),
                        "pos_y": round(float(raw_ob.pos_y), 3),
                        "pos_z": round(float(getattr(raw_ob, "pos_z", 0.0)), 3),
                        "ori_z": round(float(getattr(raw_ob, "ori_z", 0.0)), 2),
                        "length": round(float(getattr(raw_ob, "length", 0.0)), 3),
                        "width": round(float(getattr(raw_ob, "width", 0.0)), 3),
                        "height": round(float(getattr(raw_ob, "height", 0.0)), 3),
                        "extra_info": getattr(raw_ob, "extra_info", None),
                    }

                # 首帧保存相机元数据与像素统计
                if not sensor_dumped:
                    cam_stats = []
                    for idx, cf in enumerate(frames):
                        arr = getattr(cf, "frame", None)
                        cid = str(getattr(cf, "id", f"cam_{idx}"))
                        if isinstance(arr, np.ndarray):
                            means = [round(float(x), 1) for x in arr.reshape(-1, arr.shape[-1]).mean(axis=0)] if arr.ndim == 3 else []
                            cam_stats.append(
                                {
                                    "id": cid,
                                    "shape": list(arr.shape),
                                    "dtype": str(arr.dtype),
                                    "channel_means_bgr": means,
                                }
                            )
                        else:
                            cam_stats.append({"id": cid, "shape": None, "dtype": str(type(arr))})
                    sensor_payload = {
                        "sensor": _safe_dump(getattr(msg, "sensor", None), by_alias=False),
                        "sensor_wire": _safe_dump(getattr(msg, "sensor", None), by_alias=True),
                        "frame_stats": cam_stats,
                        "sdk_decode_note": "metacar.sockets.StreamingSocket uses cv2.imdecode(..., IMREAD_COLOR) => BGR uint8",
                    }
                    (out_dir / "sensor_meta.json").write_text(
                        json.dumps(sensor_payload, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                    type_counts = Counter(v["type_name"] for v in seen_obs_summary.values())
                    print(
                        f"[FRAME 1] sub_scene='{obs.scene_name}' | ego=({obs.ego.x:.2f},{obs.ego.y:.2f},yaw={math.degrees(obs.ego.yaw):.1f}°) "
                        f"| cams={[(c['id'], c['shape']) for c in cam_stats]} | obstacles={dict(type_counts)}",
                        flush=True,
                    )
                    sensor_dumped = True

                # 读取按键（同时兼容终端焦点与 OpenCV 窗口焦点）
                keys = _poll_terminal_keys()
                if preview_enabled:
                    try:
                        hud = [
                            f"MODE:{mode} | t={cur_used:.1f}s | pos=({obs.ego.x:.1f},{obs.ego.y:.1f}) yaw={math.degrees(obs.ego.yaw):.0f}deg | v={obs.ego.speed:.2f}m/s | snaps={snaps_saved}",
                            f"scene={obs.scene_name or tag} | obs={len(seen_obs_summary)} | yaw_chk={'OK' if bridge.yaw_self_check_ok else ('WARN' if bridge.yaw_self_check_done else 'pending')}",
                            "KEYS: [W/S/A/D] Drive  [X] Brake  [Space] Snap  [M] Auto/Manual  [P] Park  [Q] Quit",
                        ]
                        mosaic = _render_preview_mosaic(frames, hud)
                        if mosaic is not None:
                            cv2.imshow(window_name, mosaic)
                            wk = cv2.waitKey(1) & 0xFF
                            if wk != 255:
                                keys.append(chr(wk))
                    except Exception:
                        preview_enabled = False

                manual_snap_req = False
                for k in keys:
                    kl = k.lower()
                    if kl == "q" or ord(k) == 27:
                        quit_requested = True
                    elif k == " ":
                        manual_snap_req = True
                    elif kl == "m":
                        mode = "MANUAL" if mode == "AUTO" else "AUTO"
                        print(f"[PROBE] 切换模式 -> {mode}", flush=True)
                    elif kl == "p":
                        manual_park = not manual_park
                        mode = "MANUAL"
                        print(f"[PROBE] P挡驻车 -> {manual_park}", flush=True)
                    elif kl == "w":
                        mode = "MANUAL"
                        manual_park = False
                        manual_gear = 1
                        manual_throttle = 0.18
                        manual_brake = 0.0
                        manual_steer *= 0.5
                        last_manual_input_t = now
                    elif kl == "s":
                        mode = "MANUAL"
                        manual_park = False
                        if obs.ego.speed > 0.35 and manual_gear == 1:
                            manual_throttle = 0.0
                            manual_brake = 0.55
                        else:
                            manual_gear = 2
                            manual_throttle = 0.14
                            manual_brake = 0.0
                        last_manual_input_t = now
                    elif kl == "a":
                        mode = "MANUAL"
                        manual_steer = max(-0.75, manual_steer - 0.25)
                        last_manual_input_t = now
                    elif kl == "d":
                        mode = "MANUAL"
                        manual_steer = min(0.75, manual_steer + 0.25)
                        last_manual_input_t = now
                    elif kl == "x":
                        mode = "MANUAL"
                        manual_throttle = 0.0
                        manual_brake = 1.0
                        manual_steer = 0.0
                        last_manual_input_t = now

                if quit_requested:
                    api.set_vehicle_control(
                        metacar_mod.VehicleControl(throttle=0.0, brake=1.0, steering=0.0, gear=metacar_mod.GearMode.PARKING)
                    )
                    print("[PROBE] 收到退出指令，已下发 P 挡满刹。", flush=True)
                    break

                # 生成控制指令
                reason = "probe_init_hold"
                if mode == "AUTO":
                    if not path_ready and frame_id >= 2:
                        crawl_path, crawl_s, crawl_loop = _build_probe_crawl_path(
                            obs.ego.x,
                            obs.ego.y,
                            obs.ego.yaw,
                            bridge.buildings,
                            bridge.regions,
                            perimeter_pad=float(args.perimeter_pad),
                        )
                        path_ready = True
                    if cur_used < float(args.hold_sec):
                        cmd = PlanCmd(mode="HOLD", target_speed=0.0, gear=1, reason="probe_init_hold")
                    else:
                        cmd, crawl_hint, rem = bridge.track_polyline_cmd(
                            obs,
                            crawl_path,
                            crawl_s,
                            crawl_hint,
                            target_speed=vla_cfg.probe_speed_mps,
                            loop=crawl_loop,
                            stop_at_end=(not crawl_loop),
                            reason="probe_auto_crawl",
                        )
                        if (not crawl_loop) and rem <= 0.45:
                            cmd = PlanCmd(mode="HOLD", target_speed=0.0, gear=3, reason="probe_crawl_done")
                    reason = cmd.reason
                    vc = bridge.compute_control(obs, cmd, dt, metacar_mod=metacar_mod)
                else:
                    # 手动模式：松键 0.45s 自动缓回正并轻刹防失控，仍受最高 30km/h 红线保护
                    if now - last_manual_input_t > 0.45:
                        manual_throttle = 0.0
                        manual_steer *= 0.80
                        if obs.ego.speed > 0.2:
                            manual_brake = max(manual_brake, 0.25)
                    if obs.ego.speed >= vla_cfg.hard_speed_ceiling_mps - 0.5:
                        manual_throttle = 0.0
                        manual_brake = max(manual_brake, 0.35)
                    gear_enum = (
                        metacar_mod.GearMode.PARKING
                        if manual_park
                        else (metacar_mod.GearMode.REVERSE if manual_gear == 2 else metacar_mod.GearMode.DRIVE)
                    )
                    vc = metacar_mod.VehicleControl(
                        throttle=0.0 if manual_park else float(manual_throttle),
                        brake=1.0 if manual_park else float(manual_brake),
                        steering=float(manual_steer * vla_cfg.steer_sign),
                        gear=gear_enum,
                    )
                    reason = "manual_park" if manual_park else f"manual_g{manual_gear}"

                api.set_vehicle_control(vc)

                # 判断是否触发图像 + JSON 抓拍
                trigger: str | None = None
                if frame_id == 1:
                    trigger = "init"
                elif manual_snap_req:
                    trigger = "manual"
                elif snaps_saved < int(args.max_snaps):
                    moved = (
                        dist(obs.ego.x, obs.ego.y, last_snap_xy[0], last_snap_xy[1])
                        if last_snap_xy is not None
                        else 999.0
                    )
                    turned_deg = (
                        abs(math.degrees(wrap_pi(obs.ego.yaw - last_snap_yaw)))
                        if last_snap_yaw is not None
                        else 0.0
                    )
                    if moved >= float(args.snap_dist):
                        trigger = "dist"
                    elif obs.ego.speed > 0.25 and turned_deg >= 28.0 and (cur_used - last_snap_t) >= 0.8:
                        trigger = "turn"
                    elif (cur_used - last_snap_t) >= float(args.snap_interval):
                        trigger = "timer"

                if trigger is not None:
                    saved_images: dict[str, str] = {}
                    for idx, cf in enumerate(frames):
                        arr = getattr(cf, "frame", None)
                        cid = _sanitize_name(str(getattr(cf, "id", f"cam{idx}")))
                        if isinstance(arr, np.ndarray):
                            rel = f"images/f{frame_id:05d}_{trigger}_{cid}.png"
                            out_img_path = out_dir / rel
                            ok_enc, enc_buf = cv2.imencode(".png", arr)
                            if not ok_enc:
                                raise RuntimeError(f"PNG 编码失败：{out_img_path}")
                            enc_buf.tofile(str(out_img_path))
                            if frame_id == 1 and (not out_img_path.is_file() or out_img_path.stat().st_size == 0):
                                raise RuntimeError(f"PNG 落盘校验失败：{out_img_path}")
                            saved_images[str(getattr(cf, "id", cid))] = rel
                    record = {
                        "frame_id": frame_id,
                        "trigger": trigger,
                        "mode": mode,
                        "reason": reason,
                        "used_time": round(cur_used, 3),
                        "ego_calibrated": {
                            "x": round(obs.ego.x, 3),
                            "y": round(obs.ego.y, 3),
                            "z": round(obs.ego.z, 3),
                            "yaw_deg": round(math.degrees(obs.ego.yaw), 2),
                            "speed": round(obs.ego.speed, 3),
                            "accel_lon": round(obs.ego.accel_lon, 3),
                        },
                        "sim_car_msg": _safe_dump(msg, by_alias=False),
                        "saved_images": saved_images,
                    }
                    log_fp.write(json.dumps(record, ensure_ascii=False) + "\n")
                    log_fp.flush()
                    snaps_saved += 1
                    last_snap_xy = (obs.ego.x, obs.ego.y)
                    last_snap_yaw = obs.ego.yaw
                    last_snap_t = cur_used
                    if trigger in ("init", "manual") or snaps_saved % 5 == 0:
                        print(
                            f"[SNAP #{snaps_saved:02d}] f={frame_id} ({trigger}) t={cur_used:.1f}s "
                            f"pos=({obs.ego.x:.1f},{obs.ego.y:.1f}) yaw={math.degrees(obs.ego.yaw):.1f}° "
                            f"v={obs.ego.speed:.2f}m/s imgs={len(saved_images)}",
                            flush=True,
                        )

                if frame_id % 30 == 0:
                    print(
                        f"[STAT] f={frame_id:04d} t={cur_used:.1f}s mode={mode} "
                        f"pos=({obs.ego.x:.1f},{obs.ego.y:.1f}) yaw={math.degrees(obs.ego.yaw):.1f}° "
                        f"v={obs.ego.speed:.2f}m/s reason={reason} snaps={snaps_saved}",
                        flush=True,
                    )
        except KeyboardInterrupt:
            print("\n[PROBE] 收到 Ctrl+C，下发 P 挡满刹并保存抓包摘要...", flush=True)
            try:
                api.set_vehicle_control(
                    metacar_mod.VehicleControl(throttle=0.0, brake=1.0, steering=0.0, gear=metacar_mod.GearMode.PARKING)
                )
            except Exception:
                pass
        finally:
            if preview_enabled:
                try:
                    cv2.destroyAllWindows()
                except Exception:
                    pass

    summary = {
        "capture_dir": str(out_dir),
        "tag": tag,
        "task_guess": task_guess,
        "sub_scene_name": scene_name_seen,
        "total_frames": frame_id,
        "snaps_saved": snaps_saved,
        "cameras": cam_stats,
        "building_count": len(bridge.buildings),
        "building_names": [b.name for b in bridge.buildings],
        "region_count": len(bridge.regions),
        "region_types": dict(Counter(r.kind for r in bridge.regions)),
        "unique_obstacle_count": len(seen_obs_summary),
        "obstacle_type_counts": dict(Counter(v["type_name"] for v in seen_obs_summary.values())),
        "yaw_self_check": {
            "done": bridge.yaw_self_check_done,
            "ok": bridge.yaw_self_check_ok,
            "gap_deg": round(bridge.yaw_self_check_gap_deg, 2) if bridge.yaw_self_check_gap_deg is not None else None,
            "configured_yaw_sign": vla_cfg.yaw_sign,
            "configured_steer_sign": vla_cfg.steer_sign,
        },
        "obstacles_sample": list(seen_obs_summary.values()),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=" * 78, flush=True)
    print(f"[DONE] 抓包完成！总帧数={frame_id} | 抓拍={snaps_saved} 组 | 目录={out_dir}", flush=True)
    print(f"[NEXT] 离线核验地图与投影：python -m vla_scenarios.tools.inspect_capture \"{out_dir}\"", flush=True)
    print("=" * 78, flush=True)
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MetaCar V0.4.0 VLA 阶段一双模平台探针")
    p.add_argument("--tag", type=str, default="", help="抓包目录自定义标签（例如 scene21 / scene22 / scene23）")
    p.add_argument("--mode", choices=["auto", "manual"], default="auto", help="启动驾驶模式：auto(自动安全巡边) / manual(纯手动)")
    p.add_argument("--speed", type=float, default=None, help="自动巡边速度 m/s（默认 2.4）")
    p.add_argument("--hold-sec", type=float, default=2.0, help="自动模式下开局原地静止抓首帧秒数（默认 2.0s）")
    p.add_argument("--perimeter-pad", type=float, default=4.0, help="绕 regions 外缘巡检外扩距离 m（默认 4.0m）")
    p.add_argument("--snap-dist", type=float, default=3.0, help="自动每隔多少米抓拍一组多路相机图（默认 3.0m）")
    p.add_argument("--snap-interval", type=float, default=5.0, help="慢速/静止时最多隔多少秒抓拍一组（默认 5.0s）")
    p.add_argument("--max-snaps", type=int, default=60, help="自动抓拍上限（Space 手动抓拍不受限）")
    p.add_argument("--preview", action=argparse.BooleanOptionalAction, default=True, help="是否开启 OpenCV 多路相机实时拼图窗口")
    p.add_argument("--mock", action="store_true", help="离线无平台自检模式")
    return p


def main() -> int:
    return run_probe(build_arg_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
