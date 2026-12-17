"""厂仓物流多车协同运输主入口（同时支持 metacar-multiagent 0.1.4 线上/Player 连接与本地 v1/v2/v3 离线闭环自测）。

运行示例（在仓库根目录执行）：
  # 1. 连接官方多车任务 Player（默认 127.0.0.1:9100，自适应识别 v1 保底 / v2,v3 冲刺档）
  python -m factory_logistics.main

  # 2. 被动监听模式（等待 Player 主动连入握手）+ 开启多车战术鸟瞰监控窗
  python -m factory_logistics.main --listen --bev

  # 3. 本地无平台一键闭环模拟验收（v1 保底 700 分 / v2 标准 1300 分 / v3 进阶 1300 分）
  python -m factory_logistics.main --mock v1
  python -m factory_logistics.main --mock v2
  python -m factory_logistics.main --mock v3 --bev
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from factory_logistics.config import LogisticsConfig  # noqa: E402
from factory_logistics.control.safety_shield import ZeroTrustSafetyShield  # noqa: E402
from factory_logistics.control.vehicle_controller import FleetControllerPool  # noqa: E402
from factory_logistics.perception.world_state import FleetWorldModel  # noqa: E402
from factory_logistics.planning.road_graph import RoleIsolatedRoadGraph  # noqa: E402
from factory_logistics.protocol.client import (  # noqa: E402
    MultiAgentSession,
    ScenarioCommandError,
    ScenarioConnectionError,
)
from factory_logistics.protocol.models import VehicleControlCmd  # noqa: E402
from factory_logistics.scheduler.task_scheduler import TaskScheduler  # noqa: E402
from factory_logistics.sim.aligned_server import AlignedSceneServer  # noqa: E402
from factory_logistics.sim.mock_server import MockScenarioServer  # noqa: E402
from factory_logistics.tools.telemetry_audit import AuditSummary, TelemetryAuditor  # noqa: E402
from factory_logistics.viz.bev_monitor import MultiVehicleBEVMonitor  # noqa: E402


class LogisticsEpisodeRunner:
    """单局厂仓多车任务完整闭环执行器（供正式命令行入口与自动化回归测试共用）。"""

    def __init__(
        self,
        session: MultiAgentSession,
        cfg: LogisticsConfig,
        *,
        enable_disk_log: bool = True,
        mock_referee: MockScenarioServer | None = None,
    ) -> None:
        self.session = session
        self.cfg = cfg
        self.enable_disk_log = enable_disk_log
        self.mock_referee = mock_referee

    def run(self, max_sim_seconds: float = 600.0, realtime_sleep: bool = True) -> AuditSummary:
        task_def = self.session.connect_or_listen(wait_connect_s=self.cfg.connect_wait_s)
        static_data = self.session.get_scene_static_data()

        world = FleetWorldModel(task_def, static_data, self.cfg)
        graph = RoleIsolatedRoadGraph(static_data, self.cfg)
        scheduler = TaskScheduler(world, graph, self.cfg)
        controllers = FleetControllerPool(self.cfg, steer_sign=world.effective_steer_sign)
        shield = ZeroTrustSafetyShield(self.cfg, graph)
        bev = MultiVehicleBEVMonitor(enabled=self.cfg.enable_bev)
        auditor = TelemetryAuditor(
            self.cfg.log_dir,
            task_def.scenario_id or "factory_logistics",
            enable_disk_log=self.enable_disk_log,
        )
        roster_desc = ", ".join(
            f"{p.display_name or vid}[{p.role},{p.length:.1f}x{p.width:.1f}m]"
            for vid, p in world.profiles.items()
        )
        print(
            f"[CONNECTED] 场景={task_def.name or task_def.scenario_id} | seed={task_def.instance_seed} "
            f"| 车队={len(world.truck_ids)}卡+{len(world.signal_car_ids)}轿 ({roster_desc}) | 道路={len(static_data.roads)} "
            f"| 互斥半径={graph.mutex_radius_m:.1f}m | 泊位={list(world.berths.keys())} (预期={world.expected_berth_count})",
            flush=True,
        )

        role_map = {vid: prof.role for vid, prof in world.profiles.items()}
        nominal_dt = 1.0 / max(5.0, self.cfg.control_hz)
        prev_wall = time.monotonic()
        prev_sim = 0.0
        last_seq = 0
        snapshot_saved = False

        try:
            while True:
                ts = self.session.get_task_state()
                v_states = self.session.get_vehicle_states(role_map=role_map)
                if not v_states:
                    break

                obs_map = {vs.vehicle_id: self.session.get_observation(vs.vehicle_id) for vs in v_states}
                # 多车 (>=3车) 实时通信模式下隔帧增量拉取事件游标 (after_sequence 零漏报)，缩减每帧 TCP 往返延迟 ~15%
                should_poll_events = (not realtime_sleep) or len(v_states) <= 2 or (world.frame_index % 2 == 0)
                new_events = self.session.get_events(after_sequence=last_seq) if should_poll_events else []
                if new_events:
                    last_seq = max(last_seq, max(e.sequence for e in new_events))

                now_wall = time.monotonic()
                if ts.elapsed_seconds > prev_sim + 1e-4:
                    dt = ts.elapsed_seconds - prev_sim
                    sim_now = ts.elapsed_seconds
                else:
                    dt = nominal_dt if not realtime_sleep else max(0.01, min(0.20, now_wall - prev_wall))
                    sim_now = prev_sim + dt
                prev_wall = now_wall
                prev_sim = sim_now

                world.update(sim_now, dt, v_states, ts, obs_map, new_events)
                if not snapshot_saved:
                    auditor.record_scene_snapshot(
                        world,
                        obs_map,
                        graph=graph,
                        raw_packets=getattr(self.session, "last_raw_packets", None),
                    )
                    snapshot_saved = True

                # 检查整局完成、直接归零或超时退出条件
                if self._is_episode_finished(world, max_sim_seconds):
                    break

                directives = scheduler.step(self.session, obs_map)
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

                self.session.set_vehicle_controls(safe_ctrls)
                auditor.record_frame(world, directives, safe_ctrls, new_events, scheduler.fsm.history, obs_map=obs_map)

                if realtime_sleep and world.frame_index % 75 == 1:
                    veh_brief = " | ".join(
                        f"{(e.profile.display_name or vid)}[{e.role}]:({e.center_xy[0]:.1f},{e.center_xy[1]:.1f})"
                        f"v={e.speed_mps*3.6:.1f}km/h[{directives[vid].task_kind}]"
                        for vid, e in world.egos.items()
                    )
                    scan_flag = (world.roadblock is not None and world.roadblock.scanned) or world.task_state.roadblock_scanned
                    print(
                        f"[RUN t={world.sim_time_s:5.1f}s] 信号={world.task_state.verified_signal_count}/{world.task_state.total_signal_count} "
                        f"扫描={scan_flag} 环岛={len(world.completed_junction_trucks)}/{len(world.truck_ids)} "
                        f"交付={len(world.delivered_berth_by_truck)}/{max(len(world.berths), world.expected_berth_count)} || {veh_brief}",
                        flush=True,
                    )

                if not bev.render(
                    world,
                    graph,
                    directives,
                    scheduler.matrices.effective_blocked_roads,
                    scheduler.active_strategy,
                ):
                    break

                if realtime_sleep:
                    elapsed_step = time.monotonic() - now_wall
                    rem_sleep = nominal_dt - elapsed_step
                    if rem_sleep > 0.002:
                        time.sleep(rem_sleep)

        except ScenarioCommandError as exc:
            msg = str(exc)
            if "mission has ended" in msg.lower() or "locked by the judge" in msg.lower():
                print(f"[MISSION END] 裁判系统已结束本局并锁定车辆控制: {msg}", flush=True)
            else:
                print(f"[COMMAND ERROR] 平台命令异常终止: {msg}", flush=True)
                raise
        except ScenarioConnectionError as exc:
            # 官方平台结算完成主动断开连接时平稳收尾
            print(f"[SESSION] 平台连接已结束: {exc}", flush=True)
        except KeyboardInterrupt:
            self.session.stop_vehicles(list(world.egos.keys()))
        finally:
            bev.close()

        # 同步最后一帧裁判状态以便准确生成对账报告
        try:
            final_ts = self.session.get_task_state()
            final_evs = self.session.get_events(after_sequence=last_seq)
            world.task_state = final_ts
            for ev in final_evs:
                world._ingest_event(ev)
            world._sync_shared_objects(final_ts)
            if final_ts.elapsed_seconds > 0:
                world.sim_time_s = final_ts.elapsed_seconds
        except Exception:
            pass

        return auditor.finalize(world, scheduler.active_strategy, shield.triggers)

    @staticmethod
    def _is_episode_finished(world: FleetWorldModel, max_sim_seconds: float) -> bool:
        ts = world.task_state
        if ts.finished or ts.zeroed:
            return True
        if world.sim_time_s >= max_sim_seconds:
            return True
        all_sigs = ts.verified_signal_count >= ts.total_signal_count
        scan_ok = (
            (not world.has_roadblock_objective and world.roadblock is None and not ts.roadblock_active)
            or (world.roadblock is not None and world.roadblock.scanned)
            or ts.roadblock_scanned
        )
        junc_ok = len(world.truck_ids) > 0 and len(world.completed_junction_trucks) >= len(world.truck_ids)
        exp_berths = max(1, world.expected_berth_count, len(world.berths))
        berth_ok = len(world.berths) >= exp_berths and len(world.delivered_berth_by_truck) >= exp_berths
        cp_ok = (world.checkpoint_o is None) or world.checkpoint_o.completed
        return all_sigs and scan_ok and junc_ok and berth_ok and cp_ok


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="厂仓物流协同运输多车参赛程序 (v1 保底 700 分 · v2/v3 冲刺 1300 分)")
    p.add_argument("--host", default="127.0.0.1", help="Player 主机地址 (默认 127.0.0.1)")
    p.add_argument("--port", type=int, default=9100, help="Player 端口 (默认 9100)")
    p.add_argument("--listen", action="store_true", help="使用被动监听握手模式 (start_listening + announced_task)")
    p.add_argument(
        "--strategy",
        choices=("auto", "safe_v1", "sprint_v23"),
        default="auto",
        help="调度策略档位：auto 按车队规模自动切换（1卡->safe_v1，>=2卡->sprint_v23）",
    )
    p.add_argument("--bev", action="store_true", help="开启实时多车战术鸟瞰监控窗 (OpenCV)")
    p.add_argument("--mock", choices=("v1", "v2", "v3"), default=None, help="启动内置离线裁判模拟器自测指定难度")
    p.add_argument("--replay-bundle", default=None, help="加载 map_scanner 抓取的实景地图包 captured_v*.json 做 1:1 离线闭环回放")
    p.add_argument("--seed", type=int, default=2026, help="离线模拟随机种子 (默认 2026)")
    p.add_argument("--max-sim-seconds", type=float, default=600.0, help="单局最大仿真秒数上限 (默认 600s)")
    p.add_argument("--connect-wait-seconds", type=float, default=240.0, help="等待 Player 启动就绪的最大自动重试秒数 (默认 240s)")
    p.add_argument("--yaw-sign", type=float, default=0.0, help="航向极性覆盖: 0=自动识别, -1=MetaCar左手系, +1=右手系")
    p.add_argument("--steer-sign", type=float, default=0.0, help="转向极性覆盖: 0=自动识别, -1=左转负, +1=左转正")
    p.add_argument("--no-disk-log", action="store_true", help="关闭磁盘 CSV/JSONL 日志写入")
    return p


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    args = build_arg_parser().parse_args(argv)
    cfg = LogisticsConfig.from_env()
    cfg.host = args.host
    cfg.port = args.port
    cfg.listen = bool(args.listen)
    cfg.strategy = args.strategy
    cfg.enable_bev = bool(args.bev)
    cfg.connect_wait_s = float(args.connect_wait_seconds)
    cfg.yaw_sign = float(args.yaw_sign)
    cfg.steer_sign = float(args.steer_sign)

    if args.replay_bundle is not None:
        cfg.connect_wait_s = 0.0
        twin_srv = AlignedSceneServer.from_bundle_file(
            args.replay_bundle,
            seed=args.seed,
            auto_step_on_control=True,
            step_dt=0.05,
        )
        with MultiAgentSession(backend_api=twin_srv) as session:
            runner = LogisticsEpisodeRunner(session, cfg, enable_disk_log=not args.no_disk_log)
            summary = runner.run(max_sim_seconds=args.max_sim_seconds, realtime_sleep=bool(args.bev))
            print(TelemetryAuditor.format_report(summary, official_score=twin_srv.score), flush=True)
            if twin_srv.score.zeroed or twin_srv.score.safety_deduction > 0 or twin_srv.score.task_score < twin_srv.score.max_task_score:
                return 1
            return 0

    if args.mock is not None:
        cfg.connect_wait_s = 0.0
        mock_srv = MockScenarioServer(version=args.mock, seed=args.seed, auto_step_on_control=True, step_dt=0.05)
        with MultiAgentSession(backend_api=mock_srv) as session:
            runner = LogisticsEpisodeRunner(
                session,
                cfg,
                enable_disk_log=not args.no_disk_log,
                mock_referee=mock_srv,
            )
            summary = runner.run(max_sim_seconds=args.max_sim_seconds, realtime_sleep=bool(args.bev))
            print(TelemetryAuditor.format_report(summary, official_score=mock_srv.score), flush=True)
            if mock_srv.score.zeroed or mock_srv.score.task_score < mock_srv.score.max_task_score:
                return 1
            return 0

    mode_desc = f"被动监听 {cfg.host}:{cfg.port}" if cfg.listen else f"主动连接 {cfg.host}:{cfg.port}"
    print(f"[FACTORY LOGISTICS] 启动多车协同系统 ({mode_desc} | strategy={cfg.strategy})...", flush=True)
    with MultiAgentSession(
        host=cfg.host,
        port=cfg.port,
        timeout=cfg.timeout_s,
        listen=cfg.listen,
        listen_timeout=cfg.listen_timeout_s,
    ) as session:
        if session.using_native_sdk:
            sdk_ver = getattr(session._native_sdk_mod, "__version__", "0.1.4")
            print(f"[SDK OK] 已加载官方 metacar-multiagent v{sdk_ver}", flush=True)
        else:
            print(
                f"[SDK 警告] 当前 Python ({sys.executable}) 未安装官方 `metacar-multiagent`！\n"
                f"  请先执行: pip install metacar-multiagent",
                flush=True,
            )
        runner = LogisticsEpisodeRunner(session, cfg, enable_disk_log=not args.no_disk_log)
        summary = runner.run(max_sim_seconds=args.max_sim_seconds, realtime_sleep=True)
        print(TelemetryAuditor.format_report(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
