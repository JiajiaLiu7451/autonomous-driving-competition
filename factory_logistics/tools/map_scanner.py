"""实景 522 道路无损地图扫描器、拓扑健康体检与 13.5 km/h 安全主动扫街采集工具。

用法：
  # 实测联调（第 0 帧秒存完整 522 道路静态地图，随后以 <=13.5 km/h 安全扫街发现 lv0 盲区目标与实车动力学）
  python -m factory_logistics.tools.map_scanner --bev

  # 仅秒存第 0 帧静态完整路网并立即退出（耗时 < 1 秒）
  python -m factory_logistics.tools.map_scanner --static-only

  # 本地沙盒自检
  python -m factory_logistics.tools.map_scanner --mock v1 --max-seconds 25
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from factory_logistics.config import LogisticsConfig  # noqa: E402
from factory_logistics.control.safety_shield import ZeroTrustSafetyShield  # noqa: E402
from factory_logistics.control.vehicle_controller import FleetControllerPool  # noqa: E402
from factory_logistics.perception.geometry import dist, project_onto_path, wrap_pi  # noqa: E402
from factory_logistics.perception.world_state import FleetWorldModel  # noqa: E402
from factory_logistics.planning.road_graph import FORBIDDEN_LINES, LINE_MIDDLE, RoleIsolatedRoadGraph  # noqa: E402
from factory_logistics.protocol.client import MultiAgentSession  # noqa: E402
from factory_logistics.protocol.models import NormalizedObservation  # noqa: E402
from factory_logistics.scheduler.task_scheduler import TaskScheduler  # noqa: E402
from factory_logistics.sim.mock_server import MockScenarioServer  # noqa: E402
from factory_logistics.viz.bev_monitor import MultiVehicleBEVMonitor  # noqa: E402


def sanitize_tag(raw: str) -> str:
    cleaned = "".join(c if (c.isalnum() or c in ("_", "-")) else "_" for c in (raw or "scene"))
    return cleaned.strip("_") or "scene"


def extract_raw_protocol_extras(raw_packets: Mapping[str, Any]) -> dict[str, Any]:
    """提取官方 ScenarioModel(extra='ignore') 可能裁剪的原始协议扩展字段（不重复拷贝巨型 roads 数组）。"""
    extras: dict[str, Any] = {}
    for cmd_name, pkt in raw_packets.items():
        if not isinstance(pkt, dict):
            continue
        if cmd_name == "get_scene_static_data":
            sp = pkt.get("scene_static_data")
            sp_extra: dict[str, Any] = {}
            if isinstance(sp, dict):
                known = {
                    "coordinate_system",
                    "roads",
                    "vehicles",
                    "static_objects",
                    "junction_arms",
                    "traffic_signal_approaches",
                }
                for k, v in sp.items():
                    if k not in known:
                        sp_extra[k] = v
            top_extra = {k: v for k, v in pkt.items() if k not in ("ok", "scene_static_data", "roads")}
            extras[cmd_name] = {
                "top_keys": sorted(pkt.keys()),
                "static_keys": sorted(sp.keys()) if isinstance(sp, dict) else [],
                "top_extra": top_extra,
                "static_extra": sp_extra,
            }
        elif cmd_name == "get_observation":
            obs = pkt.get("observation")
            obs_extra: dict[str, Any] = {}
            if isinstance(obs, dict):
                known_obs = {
                    "vehicle_id",
                    "role",
                    "phase",
                    "position",
                    "visible_objects",
                    "obstacles",
                    "shared_task_objects",
                    "verified_signal_count",
                    "total_signal_count",
                    "unlocked_destination_count",
                    "total_destination_count",
                    "roadblock_active",
                    "intersection_owner",
                    "traffic_signals",
                }
                for k, v in obs.items():
                    if k not in known_obs:
                        obs_extra[k] = v
                vis_raw = obs.get("visible_objects")
                if isinstance(vis_raw, list) and vis_raw:
                    obs_extra["sample_raw_visible_objects"] = vis_raw[:12]
            extras[cmd_name] = {
                "obs_keys": sorted(obs.keys()) if isinstance(obs, dict) else [],
                "obs_extra": obs_extra,
            }
        elif cmd_name in ("get_task", "announced_task", "get_task_state"):
            extras[cmd_name] = pkt
    return extras


def audit_road_graph_health(world: FleetWorldModel, graph: RoleIsolatedRoadGraph) -> dict[str, Any]:
    """对静态路网做拓扑连通性、死胡同陷阱、多车道分布、窄口净宽与 30m 覆盖率离线体检。"""
    total_roads = len(world.static_data.roads)
    total_lanes = len(graph.lanes)
    multi_lane_roads = sum(1 for lids in graph.road_to_lanes.values() if len(lids) >= 2)
    dead_end_lanes = sorted(lid for lid in graph.lanes if len(graph.adj.get(lid, ())) == 0)
    sink_trap_truck = sorted(getattr(graph, "sink_trap_lanes_truck", set()))
    sink_trap_signal = sorted(getattr(graph, "sink_trap_lanes_signal", set()))
    speed_limit_roads = sorted(
        r.road_id for r in world.static_data.roads if r.speed_limit_mps is not None or r.traffic_sign_type == 1
    )

    narrow_gates: list[dict[str, Any]] = []
    for sobj in world.static_data.static_objects:
        if sobj.is_non_collidable:
            continue
        ln = graph.find_nearest_lane(sobj.x, sobj.y, None, role="truck")
        if ln is None:
            continue
        pr = project_onto_path(ln.centerline, ln.s_table, sobj.x, sobj.y)
        d_euc = dist(sobj.x, sobj.y, pr.proj_x, pr.proj_y)
        if d_euc <= 0.5 * ln.width + 0.5 * max(sobj.width, sobj.length) + 0.5:
            half_w = 0.5 * ln.width
            ob_r = 0.5 * min(sobj.width, sobj.length)
            rem_left = (half_w) - (pr.lat_err + ob_r)
            rem_right = (pr.lat_err - ob_r) - (-half_w)
            narrow_gates.append({
                "object_id": sobj.object_id,
                "category": sobj.category,
                "xy": [round(sobj.x, 2), round(sobj.y, 2)],
                "size": [round(sobj.length, 2), round(sobj.width, 2)],
                "road_id": ln.road_id,
                "lane_id": ln.lane_id,
                "lane_width": round(ln.width, 2),
                "max_single_lane_gap_m": round(max(rem_left, rem_right), 2),
                "has_sibling_lane": bool(ln.left_lane_id or ln.right_lane_id),
                "extra_info": sobj.extra_info,
            })

    cov_tour_sig = graph.build_30m_coverage_tour("signal") if hasattr(graph, "build_30m_coverage_tour") else []
    non_mutex_lanes = [ln for ln in graph.lanes.values() if not ln.touches_central_mutex]
    covered_cnt = 0
    if cov_tour_sig and non_mutex_lanes:
        for ln in non_mutex_lanes:
            mid = ln.centerline[len(ln.centerline) // 2]
            if any(dist(mid[0], mid[1], wp[0], wp[1]) <= 29.5 for wp in cov_tour_sig):
                covered_cnt += 1
    cov_ratio = (covered_cnt / len(non_mutex_lanes)) if non_mutex_lanes else 1.0

    return {
        "total_roads": total_roads,
        "total_lanes": total_lanes,
        "multi_lane_roads": multi_lane_roads,
        "num_junction_arms": len(world.static_data.junction_arms),
        "num_traffic_signal_approaches": len(world.static_data.traffic_signal_approaches),
        "num_static_objects": len(world.static_data.static_objects),
        "num_static_speed_zones": len(world.static_data.speed_zones),
        "speed_limit_road_ids": speed_limit_roads,
        "dead_end_lane_count": len(dead_end_lanes),
        "dead_end_lanes_sample": dead_end_lanes[:25],
        "sink_trap_truck_count": len(sink_trap_truck),
        "sink_trap_truck_sample": sink_trap_truck[:25],
        "sink_trap_signal_count": len(sink_trap_signal),
        "sink_trap_signal_sample": sink_trap_signal[:25],
        "truck_giant_scc_lanes": len(getattr(graph, "giant_scc_truck", set())),
        "signal_giant_scc_lanes": len(getattr(graph, "giant_scc_signal", set())),
        "coverage_30m_tour_waypoints": len(cov_tour_sig),
        "coverage_30m_lane_ratio": round(cov_ratio, 4),
        "narrow_gates": narrow_gates,
    }


def collect_discovered_objects(
    obs_map: Mapping[str, NormalizedObservation],
    sim_time_s: float,
    registry: dict[str, dict[str, Any]],
) -> int:
    """增量汇集各车 30m 视野内新发现的所有任务对象、限速区、停放车辆与障碍物。"""
    added = 0
    for vid, obs in obs_map.items():
        for vobj in obs.visible_objects:
            oid = vobj.object_id
            prev = registry.get(oid)
            is_new = prev is None
            entry = prev or {
                "object_id": oid,
                "object_type": vobj.object_type,
                "display_name": vobj.display_name,
                "first_seen_s": round(sim_time_s, 2),
                "seen_by": [],
            }
            if vid not in entry["seen_by"]:
                entry["seen_by"].append(vid)
            if vobj.position is not None:
                entry["position"] = [round(vobj.position[0], 3), round(vobj.position[1], 3)]
            entry["yaw"] = round(vobj.yaw, 4)
            entry["length"] = round(vobj.length, 3)
            entry["width"] = round(vobj.width, 3)
            entry["numeric_id"] = vobj.numeric_id
            entry["latest_state"] = vobj.state
            if vobj.hint:
                if not entry.get("hint_detected"):
                    added += 1
                entry["hint_detected"] = True
                entry["raw_hint_sample"] = str(vobj.hint)[:120]
            if vobj.observation_token:
                entry["has_observation_token"] = True
            if vobj.uncertainty_region:
                entry["uncertainty_region"] = [[round(p[0], 3), round(p[1], 3)] for p in vobj.uncertainty_region]
            registry[oid] = entry
            if is_new:
                added += 1

        for rob in obs.obstacles:
            if rob.speed_limit_mps is not None or rob.category == "speed_sign":
                key = f"sign_{rob.object_id}"
                if key not in registry:
                    added += 1
                registry[key] = {
                    "object_id": rob.object_id,
                    "object_type": "speed_sign_obstacle",
                    "display_name": rob.extra_info,
                    "position": [round(rob.x, 3), round(rob.y, 3)],
                    "yaw": round(rob.yaw, 4),
                    "speed_limit_mps": round(rob.speed_limit_mps or (15.0 / 3.6), 3),
                    "first_seen_s": round(sim_time_s, 2),
                }
    return added


def build_scene_bundle_dict(
    world: FleetWorldModel,
    graph: RoleIsolatedRoadGraph | None = None,
    *,
    obs_map: Mapping[str, NormalizedObservation] | None = None,
    raw_packets: Mapping[str, Any] | None = None,
    discovered_objects: Mapping[str, dict[str, Any]] | None = None,
    dynamics_samples: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """序列化完整无损的实景场景数据包（供 AlignedSceneServer 1:1 离线加载回放）。"""
    all_sigs: list[dict[str, Any]] = []
    if obs_map:
        first_obs = next(iter(obs_map.values()), None)
        if first_obs is not None:
            all_sigs = [asdict(s) for s in first_obs.traffic_signals]
    elif world.traffic_signals_by_road:
        all_sigs = [asdict(s) for s in world.traffic_signals_by_road.values()]

    spawn_poses: dict[str, dict[str, Any]] = {}
    for vid, ego in world.egos.items():
        spawn_poses[vid] = {
            "x": ego.pose.x,
            "y": ego.pose.y,
            "yaw": ego.pose.yaw,
            "raw_ori_z_deg": ego.pose.raw_ori_z_deg,
        }

    bundle: dict[str, Any] = {
        "schema_version": "1.0",
        "captured_at": datetime.now().isoformat(timespec="seconds"),
        "scenario_id": world.task_def.scenario_id,
        "name": world.task_def.name,
        "instance_seed": world.task_def.instance_seed,
        "coordinate_system": world.static_data.coordinate_system or world.task_def.coordinate_system,
        "effective_yaw_sign": world.effective_yaw_sign,
        "effective_steer_sign": world.effective_steer_sign,
        "task_def": asdict(world.task_def),
        "static_data": asdict(world.static_data),
        "profiles": {vid: asdict(p) for vid, p in world.profiles.items()},
        "spawn_positions": {vid: list(pt) for vid, pt in world.spawn_positions.items()},
        "spawn_poses": spawn_poses,
        "frame1_task_state": asdict(world.task_state),
        "frame1_traffic_signals": all_sigs,
        "dynamic_speed_zones": {zid: asdict(z) for zid, z in world.dynamic_speed_zones.items()},
        "discovered_objects": dict(discovered_objects or {}),
        "raw_protocol_extras": extract_raw_protocol_extras(raw_packets or {}),
    }
    if graph is not None:
        bundle["topology_audit"] = audit_road_graph_health(world, graph)
    if dynamics_samples:
        bundle["dynamics_samples"] = dynamics_samples[:600]
    return bundle


def atomic_write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_p, path)


def _encode_rgb_png_stdlib(width: int, height: int, rgb_bytes: bytes) -> bytes:
    """零第三方依赖标准库 PNG 编码兜底（当环境未安装 OpenCV 时仍可导出高清路网鸟瞰 PNG）。"""
    import struct
    import zlib

    stride = width * 3
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        row_start = y * stride
        raw.extend(rgb_bytes[row_start : row_start + stride])

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack("!I", len(payload)) + tag + payload + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _draw_fallback_map_png(
    world: FleetWorldModel,
    graph: RoleIsolatedRoadGraph,
    out_png: Path,
    discovered_objects: Mapping[str, dict[str, Any]] | None = None,
) -> bool:
    bounds = world.static_data.map_bounds
    if bounds is None:
        return False
    min_x, max_x, min_y, max_y = bounds
    span_x = max(20.0, max_x - min_x)
    span_y = max(20.0, max_y - min_y)
    w, h = 1000, 1000
    pad = 45.0
    scale = min((w - 2 * pad) / span_x, (h - 2 * pad) / span_y)
    buf = bytearray([28, 34, 46] * (w * h))

    def _pset(px: int, py: int, r: int, g: int, b: int) -> None:
        if 0 <= px < w and 0 <= py < h:
            idx = (py * w + px) * 3
            buf[idx] = r
            buf[idx + 1] = g
            buf[idx + 2] = b

    def _w2p(wx: float, wy: float) -> tuple[int, int]:
        return (int(round(pad + (wx - min_x) * scale)), int(round(h - pad - (wy - min_y) * scale)))

    def _line(x0: int, y0: int, x1: int, y1: int, r: int, g: int, b: int) -> None:
        steps = max(1, abs(x1 - x0), abs(y1 - y0))
        for k in range(steps + 1):
            _pset(x0 + (x1 - x0) * k // steps, y0 + (y1 - y0) * k // steps, r, g, b)

    for ln in graph.lanes.values():
        pts = ln.centerline
        col = (115, 78, 65) if ln.touches_central_mutex else (112, 132, 156)
        for i in range(len(pts) - 1):
            p0, p1 = _w2p(*pts[i]), _w2p(*pts[i + 1])
            _line(p0[0], p0[1], p1[0], p1[1], *col)

    for sobj in world.static_data.static_objects:
        px, py = _w2p(sobj.x, sobj.y)
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                _pset(px + dx, py + dy, 250, 150, 45)

    for rec in (discovered_objects or {}).values():
        pos = rec.get("position")
        if isinstance(pos, list) and len(pos) >= 2:
            px, py = _w2p(float(pos[0]), float(pos[1]))
            for dx in range(-3, 4):
                for dy in range(-3, 4):
                    _pset(px + dx, py + dy, 245, 95, 245)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_png.write_bytes(_encode_rgb_png_stdlib(w, h, bytes(buf)))
    return True


def render_map_overview_png(
    world: FleetWorldModel,
    graph: RoleIsolatedRoadGraph,
    out_png: Path,
    discovered_objects: Mapping[str, dict[str, Any]] | None = None,
) -> bool:
    """将完整 522 道路、双黄实线、4 臂互斥环岛、静态窄口及 30m 主动覆盖巡检点渲染为高清 PNG 地图。"""
    try:
        import cv2  # type: ignore[import-not-found]
        import numpy as np
    except Exception:
        return _draw_fallback_map_png(world, graph, out_png, discovered_objects)

    bounds = world.static_data.map_bounds
    if bounds is None:
        return False
    min_x, max_x, min_y, max_y = bounds
    span_x = max(20.0, max_x - min_x)
    span_y = max(20.0, max_y - min_y)
    canvas_w, canvas_h = 1600, 1600
    pad = 70.0
    scale = min((canvas_w - 2 * pad) / span_x, (canvas_h - 2 * pad) / span_y)

    def _w2p(wx: float, wy: float) -> tuple[int, int]:
        px = int(round(pad + (wx - min_x) * scale))
        py = int(round(canvas_h - pad - (wy - min_y) * scale))
        return (px, py)

    img = np.full((canvas_h, canvas_w, 3), (24, 30, 42), dtype=np.uint8)

    # 1) 绘制车道中心线与禁止跨越实线边界
    for ln in graph.lanes.values():
        if len(ln.centerline) >= 2:
            arr = np.array([_w2p(x, y) for x, y in ln.centerline], dtype=np.int32)
            col = (60, 75, 115) if ln.touches_central_mutex else (78, 96, 118)
            cv2.polylines(img, [arr], False, col, 1, cv2.LINE_AA)
        if ln.left_line_type in FORBIDDEN_LINES and len(ln.left_border) >= 2:
            b_arr = np.array([_w2p(x, y) for x, y in ln.left_border], dtype=np.int32)
            b_col = (40, 190, 245) if ln.left_line_type == LINE_MIDDLE else (110, 120, 135)
            cv2.polylines(img, [b_arr], False, b_col, 1, cv2.LINE_AA)
        if ln.right_line_type in FORBIDDEN_LINES and len(ln.right_border) >= 2:
            b_arr = np.array([_w2p(x, y) for x, y in ln.right_border], dtype=np.int32)
            b_col = (40, 190, 245) if ln.right_line_type == LINE_MIDDLE else (110, 120, 135)
            cv2.polylines(img, [b_arr], False, b_col, 1, cv2.LINE_AA)

    # 2) 中央互斥环岛与 4 臂停止线
    if graph.mutex_center is not None:
        mc_p = _w2p(graph.mutex_center[0], graph.mutex_center[1])
        cv2.circle(img, mc_p, max(6, int(round(graph.mutex_radius_m * scale))), (60, 70, 230), 2, cv2.LINE_AA)
    for arm in world.static_data.junction_arms:
        if arm.stop_line is not None:
            p0 = _w2p(*arm.stop_line[0])
            p1 = _w2p(*arm.stop_line[1])
            cv2.line(img, p0, p1, (70, 90, 255), 3, cv2.LINE_AA)

    # 3) 30m 集合覆盖巡检点
    if hasattr(graph, "build_30m_coverage_tour"):
        tour = graph.build_30m_coverage_tour("signal")
        for idx, wp in enumerate(tour):
            p = _w2p(wp[0], wp[1])
            cv2.circle(img, p, max(3, int(round(28.0 * scale))), (70, 110, 70), 1, cv2.LINE_AA)
            cv2.circle(img, p, 4, (110, 230, 140), -1, cv2.LINE_AA)
            cv2.putText(img, f"P{idx}", (p[0] + 5, p[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (150, 240, 170), 1)

    # 4) 静态障碍/封闭锥桶与出生点/已发现任务点
    for sobj in world.static_data.static_objects:
        sp = _w2p(sobj.x, sobj.y)
        c = (40, 80, 255) if sobj.is_closure_anchor else (50, 165, 250)
        cv2.circle(img, sp, 5, c, -1, cv2.LINE_AA)

    for vid, sxy in world.spawn_positions.items():
        sp = _w2p(sxy[0], sxy[1])
        role = world.profiles[vid].role if vid in world.profiles else "truck"
        col = (255, 185, 65) if role == "truck" else (120, 245, 130)
        cv2.circle(img, sp, 8, col, -1, cv2.LINE_AA)
        cv2.putText(img, f"{role}:{vid[-4:]}", (sp[0] + 9, sp[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1)

    for oid, rec in (discovered_objects or {}).items():
        pos = rec.get("position")
        if isinstance(pos, list) and len(pos) >= 2:
            dp = _w2p(float(pos[0]), float(pos[1]))
            cv2.drawMarker(img, dp, (245, 110, 250), cv2.MARKER_STAR, 14, 2)
            label = f"{rec.get('object_type','obj')}:{oid[-5:]}"
            cv2.putText(img, label, (dp[0] + 8, dp[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (245, 160, 250), 1)

    title = (
        f"Scene={world.task_def.scenario_id} | Roads={len(world.static_data.roads)} "
        f"| Lanes={len(graph.lanes)} | Signals={len(world.static_data.traffic_signal_approaches)} "
        f"| Discovered={len(discovered_objects or {})}"
    )
    cv2.putText(img, title, (28, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (235, 240, 248), 2, cv2.LINE_AA)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if ok:
        out_png.write_bytes(buf.tobytes())
        return True
    return False


def run_map_scanner(
    session: MultiAgentSession,
    out_dir: Path,
    *,
    enable_bev: bool = False,
    static_only: bool = False,
    max_seconds: float = 180.0,
    realtime_sleep: bool = True,
    connect_wait_s: float = 240.0,
) -> Path:
    # 主动扫街模式下强制全局最高车速 <= 13.3 km/h (3.70 m/s < 15 km/h 限速区红线)，确保未知限速区与弯道 0 扣分
    cfg = LogisticsConfig(
        enable_bev=enable_bev,
        connect_wait_s=connect_wait_s,
        hard_speed_ceiling_mps=3.70,
        cruise_speed_truck_mps=3.50,
        cruise_speed_signal_mps=3.65,
        speed_zone_limit_mps=3.60,
    )
    task_def = session.connect_or_listen(wait_connect_s=cfg.connect_wait_s)
    static_data = session.get_scene_static_data()
    world = FleetWorldModel(task_def, static_data, cfg)
    graph = RoleIsolatedRoadGraph(static_data, cfg)

    role_map = {vid: p.role for vid, p in world.profiles.items()}
    ts0 = session.get_task_state()
    vs0 = session.get_vehicle_states(role_map=role_map)
    obs0 = {vs.vehicle_id: session.get_observation(vs.vehicle_id) for vs in vs0}
    ev0 = session.get_events(after_sequence=0)
    last_seq = max([0] + [e.sequence for e in ev0])
    world.update(ts0.elapsed_seconds, 0.05, vs0, ts0, obs0, ev0)

    discovered: dict[str, dict[str, Any]] = {}
    collect_discovered_objects(obs0, world.sim_time_s, discovered)
    dynamics_samples: list[dict[str, Any]] = []

    tag = sanitize_tag(task_def.scenario_id or "factory_logistics")
    bundle_path = out_dir / f"captured_{tag}.json"
    png_path = out_dir / f"captured_{tag}_overview.png"

    bundle0 = build_scene_bundle_dict(
        world,
        graph,
        obs_map=obs0,
        raw_packets=session.last_raw_packets,
        discovered_objects=discovered,
        dynamics_samples=dynamics_samples,
    )
    atomic_write_json(bundle_path, bundle0)
    png_ok = render_map_overview_png(world, graph, png_path, discovered)
    audit = bundle0.get("topology_audit", {})

    print(
        f"\n[MAP SCAN FRAME-0 OK] 已无损落盘实景静态地图包: {bundle_path}\n"
        f"  - 关卡={task_def.scenario_id} | 道路={audit.get('total_roads')} | 车道={audit.get('total_lanes')} "
        f"(多车道道路={audit.get('multi_lane_roads')}) | 灯控进口={audit.get('num_traffic_signal_approaches')}\n"
        f"  - 强连通主干(卡/轿)={audit.get('truck_giant_scc_lanes')}/{audit.get('signal_giant_scc_lanes')} "
        f"| 死胡同陷阱(卡/轿)={audit.get('sink_trap_truck_count')}/{audit.get('sink_trap_signal_count')} "
        f"| 30m覆盖锚点={audit.get('coverage_30m_tour_waypoints')} ({audit.get('coverage_30m_lane_ratio', 0)*100:.1f}%)\n"
        f"  - 原始协议扩展字段探测={list(bundle0.get('raw_protocol_extras', {}).keys())} "
        f"| 鸟瞰图导出={'成功: ' + str(png_path) if png_ok else '跳过'}",
        flush=True,
    )

    if static_only:
        session.stop_vehicles(list(world.profiles.keys()))
        return bundle_path

    print(
        f"[ACTIVE SWEEP] 启动 <=13.3 km/h 超低速安全全图 30m 主动扫街 (最长 {max_seconds:.0f}s，随时按 Ctrl+C 安全保存退出)...",
        flush=True,
    )
    scheduler = TaskScheduler(world, graph, cfg)
    controllers = FleetControllerPool(cfg, steer_sign=world.effective_steer_sign)
    shield = ZeroTrustSafetyShield(cfg, graph)
    bev = MultiVehicleBEVMonitor(enabled=enable_bev)

    prev_wall = time.monotonic()
    prev_sim = world.sim_time_s
    prev_yaw_by_vid = {vid: e.pose.yaw for vid, e in world.egos.items()}
    last_save_wall = prev_wall
    nominal_dt = 1.0 / max(5.0, cfg.control_hz)

    try:
        while world.sim_time_s < max_seconds:
            ts = session.get_task_state()
            v_states = session.get_vehicle_states(role_map=role_map)
            if not v_states:
                break
            obs_map = {vs.vehicle_id: session.get_observation(vs.vehicle_id) for vs in v_states}
            new_evs = session.get_events(after_sequence=last_seq)
            if new_evs:
                last_seq = max(last_seq, max(e.sequence for e in new_evs))

            now_wall = time.monotonic()
            if ts.elapsed_seconds > prev_sim + 1e-4:
                dt = ts.elapsed_seconds - prev_sim
                sim_now = ts.elapsed_seconds
            else:
                dt = nominal_dt if not realtime_sleep else max(0.01, min(0.20, now_wall - prev_wall))
                sim_now = prev_sim + dt
            prev_wall = now_wall
            prev_sim = sim_now

            world.update(sim_now, dt, v_states, ts, obs_map, new_evs)
            newly_found = collect_discovered_objects(obs_map, world.sim_time_s, discovered)
            if newly_found > 0:
                print(
                    f"  [DISCOVER t={world.sim_time_s:5.1f}s] 新捕获 {newly_found} 个 30m 观测对象 -> 累计={len(discovered)}: "
                    f"{list(discovered.keys())[-newly_found:]}",
                    flush=True,
                )

            if ts.finished or ts.zeroed:
                break

            directives = scheduler.step(session, obs_map)
            raw_ctrls = controllers.compute_all(
                world.egos,
                directives,
                graph,
                dt,
                effective_steer_sign=world.effective_steer_sign,
            )
            safe_ctrls = shield.filter_controls(
                world,
                raw_ctrls,
                directives,
                scheduler.matrices.effective_blocked_roads,
                scheduler.matrices.effective_blocked_lanes,
            )
            session.set_vehicle_controls(safe_ctrls)

            if world.frame_index % 6 == 0 and len(dynamics_samples) < 600:
                for vid, ego in world.egos.items():
                    c = safe_ctrls.get(vid)
                    if c is None:
                        continue
                    yr = wrap_pi(ego.pose.yaw - prev_yaw_by_vid.get(vid, ego.pose.yaw)) / max(0.02, dt)
                    dynamics_samples.append({
                        "t": round(world.sim_time_s, 2),
                        "vid": vid,
                        "role": ego.role,
                        "v_mps": round(ego.speed_mps, 3),
                        "a_mps2": round(ego.accel_mps2, 3),
                        "yaw_rate": round(yr, 4),
                        "thr": round(c.throttle, 3),
                        "brk": round(c.brake, 3),
                        "str": round(c.steering, 3),
                    })
            for vid, ego in world.egos.items():
                prev_yaw_by_vid[vid] = ego.pose.yaw

            if now_wall - last_save_wall >= 3.0 or newly_found > 0:
                last_save_wall = now_wall
                bundle_now = build_scene_bundle_dict(
                    world,
                    graph,
                    obs_map=obs_map,
                    raw_packets=session.last_raw_packets,
                    discovered_objects=discovered,
                    dynamics_samples=dynamics_samples,
                )
                atomic_write_json(bundle_path, bundle_now)

            if not bev.render(
                world,
                graph,
                directives,
                scheduler.matrices.effective_blocked_roads,
                scheduler.active_strategy,
            ):
                break
            if realtime_sleep:
                spent = time.monotonic() - now_wall
                if nominal_dt - spent > 0.002:
                    time.sleep(nominal_dt - spent)
    except KeyboardInterrupt:
        print("\n[MAP SCAN] 收到 Ctrl+C，正在保存最新扫描成果...", flush=True)
    except Exception as exc:
        msg = str(exc)
        if "mission has ended" in msg.lower() or "locked by the judge" in msg.lower():
            print(f"\n[MAP SCAN] 仿真端已结束本局 ({msg})，正在保存扫描数据包...", flush=True)
        else:
            raise
    finally:
        bev.close()
        final_bundle = build_scene_bundle_dict(
            world,
            graph,
            raw_packets=session.last_raw_packets,
            discovered_objects=discovered,
            dynamics_samples=dynamics_samples,
        )
        atomic_write_json(bundle_path, final_bundle)
        render_map_overview_png(world, graph, png_path, discovered)
        try:
            session.stop_vehicles(list(world.profiles.keys()))
        except Exception:
            pass
        print(
            f"[MAP SCAN COMPLETE] 数据包已更新: {bundle_path} "
            f"(发现对象={len(discovered)}, 动力学样本={len(dynamics_samples)})",
            flush=True,
        )
    return bundle_path


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    parser = argparse.ArgumentParser(description="厂仓实景 522 道路无损地图扫描与 30m 盲区/动力学采集工具")
    parser.add_argument("--host", default="127.0.0.1", help="Player 地址")
    parser.add_argument("--port", type=int, default=9100, help="Player 端口 (默认 9100)")
    parser.add_argument("--listen", action="store_true", help="显式以 listen=True 等待仿真连入")
    parser.add_argument("--bev", action="store_true", help="开启实时战术鸟瞰图监控窗")
    parser.add_argument("--static-only", action="store_true", help="仅秒存第 0 帧完整 522 道路静态地图后立即退出")
    parser.add_argument("--max-seconds", type=float, default=180.0, help="主动扫街最长时间 (秒)")
    parser.add_argument("--out-dir", default="factory_logistics/maps", help="地图包输出目录")
    parser.add_argument("--mock", choices=["v1", "v2", "v3"], default=None, help="在内置沙盒上验证扫描器")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    if args.mock is not None:
        sim = MockScenarioServer(version=args.mock, seed=2026, auto_step_on_control=True, step_dt=0.05)
        with MultiAgentSession(backend_api=sim) as session:
            run_map_scanner(
                session,
                out_dir,
                enable_bev=args.bev,
                static_only=args.static_only,
                max_seconds=args.max_seconds,
                realtime_sleep=False,
                connect_wait_s=0.0,
            )
        return 0

    print(f"[MAP SCANNER] 准备连接/监听 MetaCar ({args.host}:{args.port}) -> 输出目录: {out_dir}", flush=True)
    with MultiAgentSession(host=args.host, port=args.port, listen=args.listen) as session:
        run_map_scanner(
            session,
            out_dir,
            enable_bev=args.bev,
            static_only=args.static_only,
            max_seconds=args.max_seconds,
            realtime_sleep=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
