"""元动力 MetaCar V0.4.0 统一参赛入口（自动路由 3 类 VLA 场景与 27+5 非 VLA 场景）。

运行命令（在项目根目录执行，先启动脚本看到“等待连接”再去网页启动场景）：
  python -m vla_scenarios.main
  # 强制指定任务类型（可选：2.1 / 2.2 / 2.3）
  python -m vla_scenarios.main --task 2.1
  # 调整巡检速度或开启多路相机实时监控窗口
  python -m vla_scenarios.main --patrol-speed 4.2 --preview
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import socket
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import cv2


class _TeeStdout:
    """将终端关键诊断日志同时镜像写入磁盘 `.log` 文件，便于离线复盘。"""

    def __init__(self, orig, fp) -> None:
        self._orig = orig
        self._fp = fp

    def write(self, data: str) -> int:
        try:
            self._orig.write(data)
        except Exception:
            pass
        try:
            self._fp.write(data)
        except Exception:
            pass
        return len(data)

    def flush(self) -> None:
        try:
            self._orig.flush()
        except Exception:
            pass
        try:
            self._fp.flush()
        except Exception:
            pass

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vla_scenarios.config import VLAConfig  # noqa: E402
from vla_scenarios.core.control_bridge import ensure_tiered_importable, sim_dt  # noqa: E402
from vla_scenarios.core.dispatcher import VLADispatcher  # noqa: E402
from vla_scenarios.core.vision_det import verify_ort_gpu_ready  # noqa: E402
from vla_scenarios.tools.recorder import RunRecorder  # noqa: E402
from vla_scenarios.tools.run_snapshot import dump_run_snapshot  # noqa: E402
from vla_scenarios.tools.score_run import format_report, load_json, score_snapshot  # noqa: E402


def _run_non_vla_fallback(api, static_data, metacar_mod) -> int:
    """当 `static_data.vla_extension is None` 时，无缝转交给已验证的 `scenarios_27_tiered` L3 调度器。"""
    ensure_tiered_importable()
    from scenarios_27_tiered.config import make_config
    from scenarios_27_tiered.main import TieredDispatcher

    cfg = make_config(level=3, profile="max_score")
    dispatcher = TieredDispatcher(static_data, cfg=cfg)
    print(f"[MAIN] 检测到非 VLA 场景 -> 自动路由至 scenarios_27_tiered ({cfg.summary_tag()})", flush=True)
    prev_t = time.perf_counter()
    prev_used = -1.0
    try:
        for msg, _frames in api.main_loop():
            now = time.perf_counter()
            dt = sim_dt(msg, now, prev_t, prev_used)
            prev_t = now
            prev_used = float(getattr(msg.scene_status, "used_time", prev_used))
            _, _, vc = dispatcher.step_frame(msg, dt, metacar_mod=metacar_mod)
            api.set_vehicle_control(vc)
    except KeyboardInterrupt:
        api.set_vehicle_control(metacar_mod.VehicleControl(throttle=0.0, brake=1.0))
    return 0


def _acquire_single_instance_lock(port: int = 5069) -> socket.socket | None:
    """占用本机排他锁端口，防止双 `vla_scenarios.main` 并发抢占 GPU 与 5061 端口。"""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    try:
        sock.bind(("127.0.0.1", int(port)))
        return sock
    except OSError:
        try:
            sock.close()
        except Exception:
            pass
        return None


def _run_session(args: argparse.Namespace) -> int:

    try:
        import metacar  # pyright: ignore[reportMissingImports]
    except ImportError as exc:
        raise RuntimeError("未找到 MetaCar SDK（metacar 模块），请使用已安装 metacar 的 Python 环境运行。") from exc

    cfg = VLAConfig.from_env()
    if args.allow_cpu:
        cfg.require_gpu = False
    if cfg.require_gpu:
        gpu_ep = verify_ort_gpu_ready()
        print(f"[VLA GPU] 强制 GPU 模式已就绪 ({gpu_ep} | YOLO CUDA流={cfg.yolo_cuda_workers})", flush=True)
    # 实车 MetaCar 平台统一使用高增益非线性底盘（避免首帧抖动误锁 normal_chassis 或 launch_thr_est=0.0018）
    if not os.environ.get("VLA_CHASSIS_MODE"):
        cfg.chassis_mode = "high_gain"
    if args.cruise_speed is not None:
        cfg.cruise_speed_mps = min(cfg.hard_speed_ceiling_mps, max(2.0, float(args.cruise_speed)))
    if args.patrol_speed is not None:
        cfg.patrol_speed_mps = min(cfg.hard_speed_ceiling_mps, max(1.5, float(args.patrol_speed)))
    if getattr(args, "save_unread_crops", False):
        cfg.save_unread_crops = True

    print("[VLA MAIN] 正在等待 MetaCar 仿真平台连接（请前往网页启动场景）...", flush=True)
    api = metacar.SceneAPI()
    api.connect()
    static_data = api.get_scene_static_data()

    if getattr(static_data, "vla_extension", None) is None and args.task is None:
        return _run_non_vla_fallback(api, static_data, metacar)

    dispatcher = VLADispatcher(static_data, cfg=cfg, forced_task=args.task)
    log_dir = Path("vla_scenarios") / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = log_dir / f"vla_{dispatcher.task_kind}_{ts_tag}.csv"
    txt_log_path = log_dir / f"vla_{dispatcher.task_kind}_{ts_tag}.log"

    orig_stdout = sys.stdout
    txt_fp = txt_log_path.open("w", encoding="utf-8")
    sys.stdout = _TeeStdout(orig_stdout, txt_fp)

    snapshot_path = log_dir / f"vla_{dispatcher.task_kind}_{ts_tag}_snapshot.json"
    if cfg.save_unread_crops and hasattr(dispatcher.active_task, "_unread_crops_dir"):
        unread_dir = log_dir / f"vla_{dispatcher.task_kind}_{ts_tag}_unread_crops"
        dispatcher.active_task._unread_crops_dir = unread_dir
        print(f"[VLA DIAG] 未读车裁图诊断落盘已开启 -> {unread_dir}", flush=True)
    record_enabled = bool(args.record or os.environ.get("VLA_RECORD", "").strip().lower() in ("1", "true", "yes", "on"))
    recorder: RunRecorder | None = None
    if record_enabled:
        try:
            fps = max(1.0, min(30.0, float(args.record_fps)))
            rec_dir = Path("vla_scenarios") / "recordings" / f"vla_{dispatcher.task_kind}_{ts_tag}"
            recorder = RunRecorder(rec_dir, period_s=1.0 / fps, jpeg_quality=90, queue_max=16)
            recorder.write_static(static_data, task_kind=dispatcher.task_kind)
            print(f"[VLA REC] 后台 {fps:.1f}Hz 非阻塞录像已开启 -> {rec_dir}", flush=True)
        except Exception as exc:
            print(f"[VLA REC] 初始化录像失败（已忽略，不影响主流程）: {exc}", flush=True)
            recorder = None

    print(
        f"[VLA MAIN] 已连接 VLA 场景 | 任务={dispatcher.task_kind} ({dispatcher.active_task.TASK_NAME}) "
        f"| chassis={cfg.chassis_mode} | YOLO={getattr(dispatcher.detector, 'backend_tag', 'OK' if dispatcher.detector.available else 'OFF')} "
        f"| OCR={getattr(dispatcher.ocr, 'backend_tag', 'OK')} "
        f"| buildings={len(dispatcher.bridge.buildings)} | regions={len(dispatcher.bridge.regions)}",
        flush=True,
    )
    for b in dispatcher.bridge.buildings:
        print(
            f"  [STATIC BLD] id={b.id} name='{b.name}' pos=({b.x:.2f},{b.y:.2f}) "
            f"L={b.length:.2f} W={b.width:.2f} ori_z={b.raw_ori_z_deg:.1f}°",
            flush=True,
        )
    for r in dispatcher.bridge.regions:
        print(
            f"  [STATIC REG] id={r.id} kind={r.kind} pos=({r.x:.2f},{r.y:.2f}) "
            f"L={r.length:.2f} W={r.width:.2f} ori_z={r.raw_ori_z_deg:.1f}°",
            flush=True,
        )

    prev_t = time.perf_counter()
    prev_used = -1.0
    frame_id = 0
    max_v_seen = 0.0
    max_abs_a_seen = 0.0
    max_abs_a_raw_seen = 0.0
    max_vec_a_seen = 0.0
    prev_vel_xyz: tuple[float, float, float] | None = None
    accel_spike_logs = 0
    reported_once = False

    with csv_path.open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.writer(fp)
        writer.writerow(["frame", "used_t", "dt_ms", "state", "x", "y", "yaw_deg", "v_mps", "v_kmh", "acc_lon", "a_raw", "a_vec", "thr", "brk", "steer", "gear", "reported", "reason"])
        try:
            for msg, frames in api.main_loop():
                now = time.perf_counter()
                dt = sim_dt(msg, now, prev_t, prev_used)
                prev_t = now
                prev_used = float(getattr(msg.scene_status, "used_time", prev_used if prev_used >= 0 else 0.0))
                frame_id += 1
                try:
                    obs, cmd, vc, vla_out = dispatcher.step_frame(msg, frames, dt, frame_id, metacar)
                    api.set_vehicle_control(vc, vla_extension=vla_out)

                    pg = getattr(msg, "pose_gnss", None)
                    vec_a = 0.0
                    if pg is not None:
                        vx_g = float(getattr(pg, "vel_x", 0.0))
                        vy_g = float(getattr(pg, "vel_y", 0.0))
                        vz_g = float(getattr(pg, "vel_z", 0.0))
                        if prev_vel_xyz is not None and dt > 0.005:
                            vec_a = math.sqrt(
                                ((vx_g - prev_vel_xyz[0]) / dt) ** 2
                                + ((vy_g - prev_vel_xyz[1]) / dt) ** 2
                                + ((vz_g - prev_vel_xyz[2]) / dt) ** 2
                            )
                        prev_vel_xyz = (vx_g, vy_g, vz_g)
                    max_v_seen = max(max_v_seen, obs.ego.speed)
                    max_abs_a_seen = max(max_abs_a_seen, abs(obs.ego.accel_lon))
                    max_abs_a_raw_seen = max(max_abs_a_raw_seen, abs(obs.ego.accel_lon_raw))
                    max_vec_a_seen = max(max_vec_a_seen, vec_a)
                    if (abs(obs.ego.accel_lon_raw) > 3.5 or vec_a > 3.6) and accel_spike_logs < 25:
                        accel_spike_logs += 1
                        print(
                            f"[ACCEL SPIKE] f={frame_id} t={obs.used_time:.2f}s st={dispatcher.active_task.state} "
                            f"v={obs.ego.speed:.2f} a_raw={obs.ego.accel_lon_raw:+.2f} a_vec={vec_a:.2f} a_kal={obs.ego.accel_lon:+.2f} "
                            f"thr={vc.throttle:.4f} brk={vc.brake:.3f} str={vc.steering:+.2f} g={int(getattr(vc.gear, 'value', vc.gear))} {cmd.reason}",
                            flush=True,
                        )
                    if recorder is not None:
                        try:
                            recorder.maybe_record(
                                frame_id=frame_id,
                                msg=msg,
                                obs=obs,
                                frames=frames,
                                state=dispatcher.active_task.state,
                                reason=cmd.reason,
                            )
                        except Exception:
                            pass

                    if vla_out is not None and not reported_once:
                        print(f"[VLA SUBMIT] t={obs.used_time:.2f}s 首次携带 VLAExtensionOutput 上报！", flush=True)
                        reported_once = True
                        try:
                            sub_name = str(getattr(obs, "scene_name", "") or "")
                            dump_run_snapshot(
                                snapshot_path,
                                dispatcher.active_task,
                                vla_out,
                                task_kind=dispatcher.task_kind,
                                sub_scene_name=sub_name,
                                used_time=obs.used_time,
                                max_v_mps=max_v_seen,
                                max_abs_a=max_abs_a_seen,
                                max_abs_a_raw=max_abs_a_raw_seen,
                                max_vec_a=max_vec_a_seen,
                            )
                            print(f"[VLA SNAPSHOT] 已导出无损诊断快照 -> {snapshot_path}", flush=True)
                            gt_path = args.gt
                            if gt_path is None and sub_name:
                                cand_gt = Path("vla_scenarios") / "gt" / f"{sub_name}.json"
                                if cand_gt.is_file():
                                    gt_path = cand_gt
                            if gt_path is not None and gt_path.is_file():
                                diag = score_snapshot(load_json(snapshot_path), load_json(gt_path))
                                print(
                                    format_report(
                                        diag,
                                        approx_note=f"GT={gt_path.name}（提醒：若场景布局/车号随机生成，请核对 GT 是否匹配本轮）",
                                    ),
                                    flush=True,
                                )
                        except Exception as exc:
                            print(f"[VLA SNAPSHOT] 快照导出或自动评分异常（已忽略）: {exc}", flush=True)
                        # 上报后设置底层 socket 超时，防止平台弹窗结案不主动断 TCP 时主程序无限挂起
                        import socket as _sock_mod
                        for sock_attr in ("_model_socket", "_streaming_socket"):
                            sw = getattr(api, sock_attr, None)
                            objs = [sw, getattr(sw, "_raw_socket", None)]
                            for obj in objs:
                                if obj is None:
                                    continue
                                for val in getattr(obj, "__dict__", {}).values():
                                    if isinstance(val, _sock_mod.socket):
                                        try:
                                            val.settimeout(8.0)
                                        except Exception:
                                            pass

                    if frame_id % 2 == 0 or abs(obs.ego.accel_lon_raw) > 2.2 or vec_a > 2.4 or frame_id <= 30:
                        writer.writerow(
                            [
                                frame_id,
                                f"{obs.used_time:.2f}",
                                f"{dt * 1000.0:.1f}",
                                dispatcher.active_task.state,
                                f"{obs.ego.x:.2f}",
                                f"{obs.ego.y:.2f}",
                                f"{math.degrees(obs.ego.yaw):.1f}",
                                f"{obs.ego.speed:.2f}",
                                f"{obs.ego.speed * 3.6:.1f}",
                                f"{obs.ego.accel_lon:.2f}",
                                f"{obs.ego.accel_lon_raw:.2f}",
                                f"{vec_a:.2f}",
                                f"{vc.throttle:.4f}",
                                f"{vc.brake:.3f}",
                                f"{vc.steering:.2f}",
                                int(getattr(vc.gear, "value", vc.gear)),
                                int(vla_out is not None),
                                cmd.reason,
                            ]
                        )
                    if frame_id % 30 == 0:
                        fp.flush()
                    if frame_id % 45 == 0:
                        print(
                            f"[VLA STAT] f={frame_id:04d} t={obs.used_time:.1f}s state={dispatcher.active_task.state} "
                            f"pos=({obs.ego.x:.1f},{obs.ego.y:.1f}) v={obs.ego.speed*3.6:.1f}km/h a={obs.ego.accel_lon:+.2f} "
                            f"reason={cmd.reason}",
                            flush=True,
                        )
                    if args.preview and frames:
                        f0 = getattr(frames[0], "frame", None)
                        if f0 is not None:
                            cv2.imshow("VLA Front Monitor", f0)
                            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                                api.set_vehicle_control(metacar.VehicleControl(throttle=0.0, brake=1.0, gear=metacar.GearMode.PARKING))
                                break
                except Exception:
                    traceback.print_exc()
                    api.set_vehicle_control(metacar.VehicleControl(throttle=0.0, brake=1.0, gear=metacar.GearMode.PARKING))
        except (TimeoutError, OSError) as exc:
            if reported_once:
                print(f"[VLA MAIN] 上报后连接静默超时（{exc}），视为场景已结案正常退出。", flush=True)
            else:
                raise
        except KeyboardInterrupt:
            print("\n[VLA MAIN] 手动中断，已下发 P 挡满刹。", flush=True)
            try:
                api.set_vehicle_control(metacar.VehicleControl(throttle=0.0, brake=1.0, gear=metacar.GearMode.PARKING))
            except Exception:
                pass
        finally:
            if recorder is not None:
                try:
                    recorder.close(timeout_s=3.0)
                    print(
                        f"[VLA REC] 录像已关闭 | saved={recorder.saved_frames} dropped={recorder.dropped_frames} "
                        f"errors={recorder.errors} dir={recorder.out_dir}",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"[VLA REC] 关闭录像异常（已忽略）: {exc}", flush=True)
            dispatcher.close()
            if args.preview:
                try:
                    cv2.destroyAllWindows()
                except Exception:
                    pass
            print(
                f"[VLA DONE] 总帧数={frame_id} | 峰值速度={max_v_seen*3.6:.2f} km/h (红线 30) "
                f"| 峰值|a|={max_abs_a_seen:.2f} m/s² (raw={max_abs_a_raw_seen:.2f}, vec3d={max_vec_a_seen:.2f}, 红线 5.0) "
                f"| CSV={csv_path} | LOG={txt_log_path}",
                flush=True,
            )
            sys.stdout = orig_stdout
            txt_fp.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="MetaCar V0.4.0 VLA 三类场景满分主程序")
    parser.add_argument("--task", choices=["2.1", "2.2", "2.3"], default=None, help="强制指定 VLA 任务类型（默认自动识别）")
    parser.add_argument("--cruise-speed", type=float, default=None, help="2.1 直道巡航速度 m/s（默认 7.2，<=28.4km/h 红线）")
    parser.add_argument("--patrol-speed", type=float, default=None, help="2.2/2.3 巡检速度上限 m/s（默认 3.55 ≈ 12.8 km/h）")
    parser.add_argument("--save-unread-crops", action="store_true", help="终报前将仍未读清编号的目标车多视角裁图落盘便于排查（默认关闭，也可设 VLA_SAVE_UNREAD_CROPS=1）")
    parser.add_argument("--preview", action="store_true", help="开启多路相机实时监控窗口（调试用）")
    parser.add_argument("--allow-cpu", action="store_true", help="显式允许在无 GPU 机器上降级至 CPU（默认强制使用 GPU）")
    parser.add_argument("--record", action="store_true", help="开启后台非阻塞录像与位姿录制（也可设置 VLA_RECORD=1）")
    parser.add_argument("--record-fps", type=float, default=10.0, help="后台录像帧率 Hz（默认 10.0Hz，兼顾高召回与低开销）")
    parser.add_argument("--gt", type=Path, default=None, help="真值 GT JSON 路径（未指定时自动查找 vla_scenarios/gt/<sub_scene_name>.json）")
    args = parser.parse_args()

    instance_lock = _acquire_single_instance_lock()
    if instance_lock is None:
        print(
            "[VLA GUARD] 检测到已有另一个 vla_scenarios.main 实例正在运行（避免双进程抢占 GPU 与 5061 端口），本次重复启动已自动退出。",
            flush=True,
        )
        return 1
    try:
        return _run_session(args)
    finally:
        try:
            instance_lock.close()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
