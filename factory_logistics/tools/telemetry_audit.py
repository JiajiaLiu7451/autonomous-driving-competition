"""多车轨迹 CSV、事件 JSONL 录制与赛后得分/扣分/安全裕度对账报告生成器。"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..control.safety_shield import ShieldTriggerEvent
from ..perception.geometry import point_in_polygon
from ..perception.world_state import FleetWorldModel
from ..protocol.models import NormalizedEvent, VehicleControlCmd
from ..scheduler.interaction_fsm import InteractionLogEntry
from ..scheduler.task_scheduler import VehicleDirective


@dataclass
class AuditSummary:
    scenario_id: str
    strategy: str
    sim_duration_s: float
    verified_signals: int
    total_signals: int
    roadblock_scanned: bool
    junction_completed_trucks: list[str] = field(default_factory=list)
    delivered_berths: dict[str, str] = field(default_factory=dict)
    checkpoint_o_completed: bool = False
    estimated_task_score: int = 0
    estimated_time_bonus: float = 0.0
    peak_speed_kmh: float = 0.0
    peak_zone_speed_kmh: float = 0.0
    peak_abs_accel_mps2: float = 0.0
    shield_trigger_count: int = 0
    zeroed: bool = False
    zero_reason: str = ""
    csv_path: str = ""
    events_jsonl_path: str = ""


class TelemetryAuditor:
    """将每帧多车位姿/车速/控制与官方 get_events()、interact() 结果落盘，并计算安全裕度与估分对账单。"""

    def __init__(
        self,
        log_dir: str | Path,
        scenario_tag: str,
        *,
        enable_disk_log: bool = True,
    ) -> None:
        self.enable_disk_log = enable_disk_log
        self.peak_speed_kmh: float = 0.0
        self.peak_zone_speed_kmh: float = 0.0
        self.peak_abs_accel_mps2: float = 0.0
        self._logged_interaction_idx: int = 0
        self._csv_fp = None
        self._csv_writer = None
        self._jsonl_fp = None
        self.csv_path = ""
        self.jsonl_path = ""
        self.snapshot_path = ""
        self.map_bundle_path = ""
        self._discovered_objects: dict[str, dict[str, Any]] = {}
        self._last_bundle_flush_s: float = -999.0

        if self.enable_disk_log:
            out_dir = Path(log_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_tag = "".join(c if (c.isalnum() or c in ("_", "-")) else "_" for c in scenario_tag)
            p_csv = out_dir / f"logistics_{safe_tag}_{ts}.csv"
            p_jsonl = out_dir / f"logistics_{safe_tag}_{ts}_events.jsonl"
            p_snap = out_dir / f"logistics_{safe_tag}_{ts}_snapshot.json"
            self.csv_path = str(p_csv)
            self.jsonl_path = str(p_jsonl)
            self.snapshot_path = str(p_snap)
            maps_dir = out_dir.parent / "maps"
            self.map_bundle_path = str(maps_dir / f"captured_{safe_tag}.json")

            self._csv_fp = p_csv.open("w", encoding="utf-8", newline="")
            self._csv_writer = csv.writer(self._csv_fp)
            self._csv_writer.writerow([
                "frame",
                "sim_time_s",
                "vehicle_id",
                "role",
                "x",
                "y",
                "yaw_rad",
                "speed_kmh",
                "accel_mps2",
                "task_kind",
                "mode",
                "throttle",
                "brake",
                "steering",
                "gear",
                "reason",
            ])
            self._jsonl_fp = p_jsonl.open("w", encoding="utf-8")

    def record_scene_snapshot(
        self,
        world: FleetWorldModel,
        obs_map: Mapping[str, Any],
        *,
        graph: Any | None = None,
        raw_packets: Mapping[str, Any] | None = None,
    ) -> None:
        if not self.enable_disk_log or not self.snapshot_path:
            return
        try:
            snap = {
                "scenario_id": world.task_def.scenario_id,
                "name": world.task_def.name,
                "coordinate_system": world.static_data.coordinate_system or world.task_def.coordinate_system,
                "effective_yaw_sign": world.effective_yaw_sign,
                "effective_steer_sign": world.effective_steer_sign,
                "map_bounds": world.static_data.map_bounds,
                "mutex_center": world.static_data.mutex_center,
                "mutex_radius_m": world.static_data.mutex_radius_m,
                "num_roads": len(world.static_data.roads),
                "num_static_objects": len(world.static_data.static_objects),
                "num_traffic_signal_approaches": len(world.static_data.traffic_signal_approaches),
                "profiles": {vid: asdict(p) for vid, p in world.profiles.items()},
                "spawn_positions": dict(world.spawn_positions),
                "objectives": [asdict(o) for o in world.task_def.objectives],
                "initial_shared_objects": [asdict(o) for o in world.task_def.shared_task_objects],
                "frame1_task_state_shared": [asdict(o) for o in world.task_state.shared_task_objects],
                "junction_arms": [asdict(a) for a in world.static_data.junction_arms],
                "sample_static_objects": [asdict(o) for o in world.static_data.static_objects[:30]],
                "frame1_traffic_signals": [
                    asdict(s)
                    for obs in list(obs_map.values())[:1]
                    for s in getattr(obs, "traffic_signals", [])[:20]
                ],
            }
            Path(self.snapshot_path).write_text(json.dumps(snap, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

        # 实景路网 (>=100 条道路) 自动无损落盘至 maps/captured_<tag>.json，供离线 1:1 复盘
        if self.map_bundle_path and len(world.static_data.roads) >= 100:
            try:
                from .map_scanner import atomic_write_json, build_scene_bundle_dict, collect_discovered_objects

                p_bundle = Path(self.map_bundle_path)
                if p_bundle.exists():
                    try:
                        prev_b = json.loads(p_bundle.read_text(encoding="utf-8"))
                        if isinstance(prev_b.get("discovered_objects"), dict):
                            self._discovered_objects.update(prev_b["discovered_objects"])
                    except Exception:
                        pass
                collect_discovered_objects(obs_map, world.sim_time_s, self._discovered_objects)
                bundle = build_scene_bundle_dict(
                    world,
                    graph,
                    obs_map=obs_map,
                    raw_packets=raw_packets,
                    discovered_objects=self._discovered_objects,
                )
                atomic_write_json(p_bundle, bundle)
            except Exception:
                pass

    @staticmethod
    def _serialize_speed_zones(world: FleetWorldModel) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for zid, z in world.dynamic_speed_zones.items():
            if is_dataclass(z):
                out[zid] = asdict(z)
            else:
                out[zid] = {
                    "zone_id": getattr(z, "zone_id", zid),
                    "polygon": list(getattr(z, "polygon", [])),
                    "limit_mps": float(getattr(z, "limit_mps", 15.0 / 3.6)),
                    "warning_m": float(getattr(z, "warning_m", 20.0)),
                }
        return out

    def _flush_discovered_to_bundle(self, world: FleetWorldModel) -> None:
        if not (self.enable_disk_log and self.map_bundle_path and len(world.static_data.roads) >= 100 and self._discovered_objects):
            return
        try:
            from .map_scanner import atomic_write_json

            p_bundle = Path(self.map_bundle_path)
            if p_bundle.exists():
                prev_b = json.loads(p_bundle.read_text(encoding="utf-8"))
                merged = dict(prev_b.get("discovered_objects") or {})
                merged.update(self._discovered_objects)
                prev_b["discovered_objects"] = merged
                prev_b["dynamic_speed_zones"] = self._serialize_speed_zones(world)
                atomic_write_json(p_bundle, prev_b)
                self._last_bundle_flush_s = world.sim_time_s
        except Exception:
            pass

    def record_frame(
        self,
        world: FleetWorldModel,
        directives: Mapping[str, VehicleDirective],
        controls: Mapping[str, VehicleControlCmd],
        new_events: Sequence[NormalizedEvent],
        interactions: Sequence[InteractionLogEntry],
        *,
        obs_map: Mapping[str, Any] | None = None,
    ) -> None:
        if obs_map and self.enable_disk_log and len(world.static_data.roads) >= 100:
            try:
                from .map_scanner import collect_discovered_objects

                newly_added = collect_discovered_objects(obs_map, world.sim_time_s, self._discovered_objects)
                if newly_added > 0 and (world.sim_time_s - self._last_bundle_flush_s) >= 2.5:
                    self._flush_discovered_to_bundle(world)
            except Exception:
                pass
        zones = list(world.static_data.speed_zones) + list(world.dynamic_speed_zones.values())
        for vid, ego in world.egos.items():
            v_kmh = abs(ego.speed_mps) * 3.6
            a_abs = abs(ego.accel_mps2)
            if v_kmh > self.peak_speed_kmh:
                self.peak_speed_kmh = v_kmh
            if a_abs > self.peak_abs_accel_mps2:
                self.peak_abs_accel_mps2 = a_abs
            for z in zones:
                if z.polygon and point_in_polygon(ego.center_xy[0], ego.center_xy[1], z.polygon):
                    if v_kmh > self.peak_zone_speed_kmh:
                        self.peak_zone_speed_kmh = v_kmh

            if self._csv_writer is not None:
                d_cmd = directives.get(vid)
                c_cmd = controls.get(vid)
                self._csv_writer.writerow([
                    world.frame_index,
                    f"{world.sim_time_s:.3f}",
                    vid,
                    ego.role,
                    f"{ego.center_xy[0]:.3f}",
                    f"{ego.center_xy[1]:.3f}",
                    f"{ego.pose.yaw:.4f}",
                    f"{v_kmh:.2f}",
                    f"{ego.accel_mps2:.2f}",
                    d_cmd.task_kind if d_cmd else "",
                    d_cmd.mode if d_cmd else "",
                    f"{c_cmd.throttle:.3f}" if c_cmd else "0",
                    f"{c_cmd.brake:.3f}" if c_cmd else "0",
                    f"{c_cmd.steering:.3f}" if c_cmd else "0",
                    c_cmd.gear_name if c_cmd else "DRIVE",
                    c_cmd.reason if c_cmd else "",
                ])

        if self._jsonl_fp is not None:
            wrote_ev = False
            for ev in new_events:
                self._jsonl_fp.write(json.dumps({"kind": "platform_event", **asdict(ev)}, ensure_ascii=False) + "\n")
                wrote_ev = True
            while self._logged_interaction_idx < len(interactions):
                it = interactions[self._logged_interaction_idx]
                self._logged_interaction_idx += 1
                self._jsonl_fp.write(json.dumps({"kind": "interact", **asdict(it)}, ensure_ascii=False) + "\n")
                wrote_ev = True
            if wrote_ev:
                self._jsonl_fp.flush()
        if self._csv_fp is not None and world.frame_index % 25 == 0:
            self._csv_fp.flush()

    def finalize(
        self,
        world: FleetWorldModel,
        strategy: str,
        shield_triggers: Sequence[ShieldTriggerEvent],
    ) -> AuditSummary:
        if self._jsonl_fp is not None:
            for st in shield_triggers:
                self._jsonl_fp.write(json.dumps({"kind": "shield_trigger", **asdict(st)}, ensure_ascii=False) + "\n")
            self._jsonl_fp.flush()
            self._jsonl_fp.close()
            self._jsonl_fp = None
        if self._csv_fp is not None:
            self._csv_fp.flush()
            self._csv_fp.close()
            self._csv_fp = None

        if self.enable_disk_log and self.map_bundle_path and len(world.static_data.roads) >= 100 and self._discovered_objects:
            self._flush_discovered_to_bundle(world)

        ts = world.task_state
        sig_pts = min(ts.verified_signal_count, 3) * 80
        scan_pts = 160 if ((world.roadblock and world.roadblock.scanned) or ts.roadblock_scanned) else 0
        junc_pts = len(world.completed_junction_trucks) * 100
        berth_pts = len(world.delivered_berth_by_truck) * 200
        cp_done = bool(world.checkpoint_o and world.checkpoint_o.completed)
        cp_pts = 300 if cp_done else 0
        task_pts = sig_pts + scan_pts + junc_pts + berth_pts + cp_pts

        all_berths_done = len(world.berths) > 0 and len(world.delivered_berth_by_truck) >= len(world.berths)
        all_junc_done = len(world.truck_ids) > 0 and len(world.completed_junction_trucks) >= len(world.truck_ids)
        cp_req_ok = (world.checkpoint_o is None) or cp_done
        full_done = (
            ts.verified_signal_count >= ts.total_signal_count
            and scan_pts > 0
            and all_junc_done
            and all_berths_done
            and cp_req_ok
            and not ts.zeroed
        )
        t_bonus = max(0.0, 2.0 * (300.0 - world.sim_time_s)) if full_done else 0.0

        return AuditSummary(
            scenario_id=world.task_def.scenario_id,
            strategy=strategy,
            sim_duration_s=round(world.sim_time_s, 2),
            verified_signals=ts.verified_signal_count,
            total_signals=ts.total_signal_count,
            roadblock_scanned=(scan_pts > 0),
            junction_completed_trucks=sorted(world.completed_junction_trucks),
            delivered_berths=dict(world.delivered_berth_by_truck),
            checkpoint_o_completed=cp_done,
            estimated_task_score=0 if ts.zeroed else task_pts,
            estimated_time_bonus=t_bonus,
            peak_speed_kmh=round(self.peak_speed_kmh, 2),
            peak_zone_speed_kmh=round(self.peak_zone_speed_kmh, 2),
            peak_abs_accel_mps2=round(self.peak_abs_accel_mps2, 2),
            shield_trigger_count=len(shield_triggers),
            zeroed=ts.zeroed,
            zero_reason=ts.zero_reason,
            csv_path=self.csv_path,
            events_jsonl_path=self.jsonl_path,
        )

    @staticmethod
    def format_report(summary: AuditSummary, official_score: Any | None = None) -> str:
        lines = [
            "=" * 72,
            f"[厂仓多车协同 · 对账诊断报告] 场景={summary.scenario_id} | 策略={summary.strategy}",
            "-" * 72,
            f"  用时 (Makespan)   : {summary.sim_duration_s:.2f} s",
            f"  现场信号确认      : {summary.verified_signals}/{summary.total_signals} ({summary.verified_signals * 80} 分)",
            f"  封闭道路扫描      : {'已完成 (+160)' if summary.roadblock_scanned else '未完成 (0)'}",
            f"  中央路口通行卡车  : {summary.junction_completed_trucks} (+{len(summary.junction_completed_trucks) * 100} 分)",
            f"  泊位精确交付      : {summary.delivered_berths} (+{len(summary.delivered_berths) * 200} 分)",
            f"  必经点 O (v2/v3)  : {'已完成 (+300)' if summary.checkpoint_o_completed else '无/未触发'}",
            f"  归零红线状态      : {'[触发归零] ' + summary.zero_reason if summary.zeroed else '安全 (0 次归零)'}",
            "-" * 72,
            f"  安全裕度峰值      : 全程最高速={summary.peak_speed_kmh:.1f} km/h (<60) | "
            f"限速区最高速={summary.peak_zone_speed_kmh:.1f} km/h (<15.5) | "
            f"峰值|a|={summary.peak_abs_accel_mps2:.2f} m/s^2 (<5.0)",
            f"  安全盾拦截次数    : {summary.shield_trigger_count}",
            f"  算法侧估算得分    : 任务分 {summary.estimated_task_score} + 时间附加分 {summary.estimated_time_bonus:.1f} "
            f"= {summary.estimated_task_score + summary.estimated_time_bonus:.1f}",
        ]
        if official_score is not None:
            lines.append(
                f"  模拟裁判正式成绩  : 任务分 {official_score.task_score}/{official_score.max_task_score} "
                f"- 安全扣分 {official_score.safety_deduction} + 时间分 {official_score.time_bonus:.1f} "
                f"= {official_score.final_score:.1f} (扣分项: {official_score.deduction_events or '无'})"
            )
        if summary.csv_path:
            lines.append(f"  轨迹/事件日志     : {summary.csv_path}")
        lines.append("=" * 72)
        return "\n".join(lines)
