"""元动力 MetaCar V0.4.0 —— 2.2(三) 与 2.3(三) 移动障碍物场景专用独立启动入口。

运行方式（在项目根目录执行，原有 `vla_scenarios` 代码保持完全不动）：
  # 单轮运行（跑完一题自动退出）：
  C:\\Users\\LoveZying\\.conda\\envs\\scenarios-27-tiered\\python.exe run_vla_stage3_bezier.py
  # 或模块方式：
  C:\\Users\\LoveZying\\.conda\\envs\\scenarios-27-tiered\\python.exe -m vla_dynamic_s3.main
  # 连续多轮后台值守模式（可在网页端连续启动 2.2(三) 与 2.3(三)）：
  C:\\Users\\LoveZying\\.conda\\envs\\scenarios-27-tiered\\python.exe run_vla_stage3_bezier.py --daemon
"""

from __future__ import annotations

import argparse
import csv
import gc
import math
import socket
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vla_scenarios.core.camera_proj import CameraCalibration, parse_camera_calibrations  # noqa: E402
from vla_scenarios.core.control_bridge import FrameObservation, PlanCmd, VLAControlBridge, sim_dt  # noqa: E402
from vla_scenarios.core.dispatcher import resolve_vla_task_kind  # noqa: E402
from vla_scenarios.core.ocr_engine import OfflineOCREngine  # noqa: E402
from vla_scenarios.core.vision_det import YOLOv8ONNXDetector, verify_ort_gpu_ready  # noqa: E402
from vla_scenarios.tasks.base_vla_task import BaseVLATask  # noqa: E402
from vla_scenarios.tasks.task_nav_park import TaskNavPark  # noqa: E402
from vla_scenarios.tools.run_snapshot import dump_run_snapshot  # noqa: E402

from vla_dynamic_s3.config_s3 import Stage3BezierParams, make_stage3_vla_config  # noqa: E402
from vla_dynamic_s3.task_22_stage3 import Task22Stage3Bezier  # noqa: E402
from vla_dynamic_s3.task_23_stage3 import Task23Stage3Bezier  # noqa: E402


def _gear_to_int(gear_obj: Any) -> int:
    """安全提取 `metacar.GearMode` 枚举（非 IntEnum）或整型挡位的数值。"""
    raw = getattr(gear_obj, "value", gear_obj)
    try:
        return int(raw)
    except Exception:
        name = str(getattr(gear_obj, "name", raw)).upper()
        if "REV" in name or name == "R":
            return 2
        if "PARK" in name or name == "P":
            return 3
        if "NEUT" in name or name == "N":
            return 0
        return 1


class _TeeStdout:
    """将终端实时诊断日志镜像写入 `vla_dynamic_s3/logs/*.log`（不污染原 `vla_scenarios/logs`）。"""

    def __init__(self, orig: Any, fp: Any) -> None:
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


def _acquire_single_instance_lock(port: int = 5069) -> socket.socket | None:
    """与 `vla_scenarios.main` 共用 5069 本机排他锁端口，防止两个脚本同时后台争抢 5061 端口与 GPU！"""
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


_SHARED_PERCEPTION_CACHE: dict[tuple[str, str, bool, int], tuple[OfflineOCREngine, YOLOv8ONNXDetector]] = {}


def _get_shared_perception(cfg: Any) -> tuple[OfflineOCREngine, YOLOv8ONNXDetector]:
    """跨 `--daemon` 轮次复用同一组 `GPU:CUDA` YOLO+OCR 会话，根除 ORT CUDA Arena 跨轮泄漏溢出 8 GB 显存。"""
    key = (
        str(getattr(cfg, "ocr_models_dir", "")),
        str(getattr(cfg, "det_model_path", "")),
        bool(getattr(cfg, "require_gpu", True)),
        int(getattr(cfg, "yolo_cuda_workers", 1)),
    )
    cached = _SHARED_PERCEPTION_CACHE.get(key)
    if cached is not None:
        return cached
    ocr = OfflineOCREngine(cfg.ocr_models_dir, require_gpu=cfg.require_gpu)
    detector = YOLOv8ONNXDetector(
        cfg.det_model_path,
        require_gpu=cfg.require_gpu,
        cuda_workers=cfg.yolo_cuda_workers,
    )
    _SHARED_PERCEPTION_CACHE[key] = (ocr, detector)
    return ocr, detector


def _close_shared_perception() -> None:
    """进程退出时统一释放缓存的 GPU 感知引擎会话。"""
    items = list(_SHARED_PERCEPTION_CACHE.values())
    _SHARED_PERCEPTION_CACHE.clear()
    for ocr, det in items:
        try:
            det.close()
        except Exception:
            pass
        if hasattr(ocr, "close"):
            try:
                ocr.close()
            except Exception:
                pass
        for attr in ("_session",):
            if hasattr(det, attr):
                setattr(det, attr, None)
    gc.collect()


class Stage3BezierDispatcher:
    """专用于 2.2(三) 与 2.3(三) 的三次贝塞尔平滑转向与四维动态避障分流器。"""

    def __init__(
        self,
        static_data: Any,
        *,
        allow_cpu: bool = False,
        patrol_speed: float | None = None,
        forced_task: str | None = None,
    ) -> None:
        self.cfg = make_stage3_vla_config(allow_cpu=allow_cpu, patrol_speed_override=patrol_speed)
        self.s3_params = Stage3BezierParams()
        self.static_data = static_data
        self.forced_task = forced_task
        self.bridge = VLAControlBridge(static_data, vla_cfg=self.cfg)
        self.ocr, self.detector = _get_shared_perception(self.cfg)

        sub_names = [str(getattr(s, "name", "") or "") for s in (getattr(static_data, "sub_scenes", None) or [])]
        init_name = sub_names[0] if sub_names else ""
        self.task_kind = forced_task or resolve_vla_task_kind(static_data, init_name)
        self.active_task: BaseVLATask = self._create_task(self.task_kind)
        self._cams: dict[str, CameraCalibration] = {}
        self._prev_scene_name = ""
        self._prev_used_time = -1.0

    def _create_task(self, kind: str) -> BaseVLATask:
        if kind == "2.3":
            return Task23Stage3Bezier(self.bridge, self.ocr, self.detector, self.cfg, params=self.s3_params)
        if kind == "2.2":
            return Task22Stage3Bezier(self.bridge, self.ocr, self.detector, self.cfg, params=self.s3_params)
        return TaskNavPark(self.bridge, self.ocr, self.detector, self.cfg)

    def close(self) -> None:
        if self.active_task is not None:
            try:
                self.active_task.close()
            except Exception:
                pass
            self.active_task = None  # type: ignore[assignment]
        gc.collect()

    def step_frame(
        self,
        msg: Any,
        frames: Sequence[Any],
        dt: float,
        frame_id: int,
        metacar_mod: Any,
    ) -> tuple[FrameObservation, PlanCmd, Any, Any | None]:
        cur_name = str(getattr(msg.scene_status, "sub_scene_name", "") or "")
        cur_used = float(getattr(msg.scene_status, "used_time", 0.0))

        restarted = (self._prev_used_time >= 0.0) and (cur_used + 0.5 < self._prev_used_time)
        switched = (self._prev_scene_name != "" and cur_name != self._prev_scene_name)
        if restarted or switched:
            if self.active_task is not None:
                self.active_task.close()
            gc.collect()
            self.bridge.soft_reset_for_restart()
            self.task_kind = self.forced_task or resolve_vla_task_kind(self.static_data, cur_name)
            self.active_task = self._create_task(self.task_kind)
            self._cams.clear()
            print(f"[S3 DISPATCH] 重置/切关 -> task={self.task_kind} ({self.active_task.TASK_NAME}) sub='{cur_name}'", flush=True)

        self._prev_scene_name = cur_name
        self._prev_used_time = cur_used

        if not self._cams:
            self._cams = parse_camera_calibrations(getattr(msg, "sensor", None))

        obs = self.bridge.update_state(msg, dt)
        cmd, vla_ext_out = self.active_task.step(obs, msg, frames, self._cams, dt, frame_id, metacar_mod)
        vc = self.bridge.compute_control(
            obs,
            cmd,
            dt,
            metacar_mod=metacar_mod,
            enable_collision_shield=(self.task_kind == "2.1"),
        )
        return obs, cmd, vc, vla_ext_out


def _run_one_session(args: argparse.Namespace) -> int:
    try:
        import metacar  # pyright: ignore[reportMissingImports]
    except ImportError as exc:
        raise RuntimeError("未找到 MetaCar SDK（metacar 模块），请使用 scenarios-27-tiered Python 环境运行。") from exc

    if not args.allow_cpu:
        gpu_ep = verify_ort_gpu_ready()
        print(f"[S3-BEZIER GPU] 强制 GPU 模式已就绪 ({gpu_ep} | 专攻 2.2(三) / 2.3(三) 移动障碍物场景)", flush=True)

    print("[S3-BEZIER MAIN] 正在等待 MetaCar 仿真平台连接（请前往网页启动 2.2(三) 或 2.3(三) 场景）...", flush=True)
    api = metacar.SceneAPI()
    api.connect()
    static_data = api.get_scene_static_data()

    dispatcher = Stage3BezierDispatcher(
        static_data,
        allow_cpu=args.allow_cpu,
        patrol_speed=args.patrol_speed,
        forced_task=args.task,
    )
    log_dir = Path("vla_dynamic_s3") / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = log_dir / f"vla_s3_{dispatcher.task_kind}_{ts_tag}.csv"
    txt_log_path = log_dir / f"vla_s3_{dispatcher.task_kind}_{ts_tag}.log"
    snapshot_path = log_dir / f"vla_s3_{dispatcher.task_kind}_{ts_tag}_snapshot.json"

    orig_stdout = sys.stdout
    txt_fp = txt_log_path.open("w", encoding="utf-8")
    sys.stdout = _TeeStdout(orig_stdout, txt_fp)

    vlm_tag_str = (
        f" | VLM={getattr(dispatcher.active_task.vlm, 'backend_tag', 'OK')}"
        if getattr(dispatcher.active_task, "vlm", None) is not None
        else ""
    )
    print(
        f"[S3-BEZIER MAIN] 已连接场景 | 任务={dispatcher.task_kind} ({dispatcher.active_task.TASK_NAME}) "
        f"| v_max={dispatcher.cfg.patrol_speed_mps:.2f}m/s a_max={dispatcher.cfg.patrol_max_accel_mps2:.2f}m/s² "
        f"a_lat={dispatcher.cfg.turn_a_lat_patrol_mps2:.2f}m/s² "
        f"| YOLO={getattr(dispatcher.detector, 'backend_tag', 'OK')} | OCR={getattr(dispatcher.ocr, 'backend_tag', 'OK')}{vlm_tag_str}",
        flush=True,
    )
    for r in dispatcher.bridge.regions:
        print(
            f"  [STATIC REG] id={r.id} kind={r.kind} pos=({r.x:.2f},{r.y:.2f}) L={r.length:.2f} W={r.width:.2f} ori_z={r.raw_ori_z_deg:.1f}°",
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
    reported_once = False
    spike_logs = 0

    try:
        with csv_path.open("w", newline="", encoding="utf-8-sig") as fp:
            writer = csv.writer(fp)
            writer.writerow(
                [
                    "frame", "used_t", "dt_ms", "state", "x", "y", "yaw_deg",
                    "v_mps", "v_kmh", "acc_lon", "a_raw", "a_vec", "thr", "brk", "steer", "gear", "reported", "reason",
                ]
            )
            try:
                for msg, frames in api.main_loop():
                    now = time.perf_counter()
                    dt = sim_dt(msg, now, prev_t, prev_used)
                    prev_t = now
                    prev_used = float(getattr(msg.scene_status, "used_time", prev_used if prev_used >= 0 else 0.0))
                    frame_id += 1

                    obs, cmd, vc, vla_out = dispatcher.step_frame(msg, frames, dt, frame_id, metacar)
                    api.set_vehicle_control(vc, vla_extension=vla_out)
                    gear_val = _gear_to_int(getattr(vc, "gear", 1))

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

                    if vla_out is not None and not reported_once:
                        reported_once = True
                        print(f"[S3-BEZIER SUBMIT] t={obs.used_time:.2f}s 首次携带 VLAExtensionOutput 上报！", flush=True)
                        try:
                            dump_run_snapshot(
                                snapshot_path,
                                dispatcher.active_task,
                                vla_out,
                                task_kind=dispatcher.task_kind,
                                sub_scene_name=str(getattr(obs, "scene_name", "") or ""),
                                used_time=obs.used_time,
                                max_v_mps=max_v_seen,
                                max_abs_a=max_abs_a_seen,
                                max_abs_a_raw=max_abs_a_raw_seen,
                                max_vec_a=max_vec_a_seen,
                            )
                        except Exception:
                            pass
                        # 上报后设置底层 socket 8s 超时，防止平台弹窗结案不主动断开 TCP 时脚本挂起
                        for sock_attr in ("_model_socket", "_streaming_socket"):
                            sw = getattr(api, sock_attr, None)
                            for obj in (sw, getattr(sw, "_raw_socket", None)):
                                if obj is None:
                                    continue
                                for val in getattr(obj, "__dict__", {}).values():
                                    if isinstance(val, socket.socket):
                                        try:
                                            val.settimeout(8.0)
                                        except Exception:
                                            pass

                    if (abs(obs.ego.accel_lon_raw) >= 3.5 or vec_a >= 3.5) and spike_logs < 35:
                        spike_logs += 1
                        print(
                            f"[ACCEL SPIKE] f={frame_id} t={obs.used_time:.2f}s st={dispatcher.active_task.state} "
                            f"v={obs.ego.speed:.2f} a_raw={obs.ego.accel_lon_raw:+.2f} a_vec={vec_a:.2f} "
                            f"a_kal={obs.ego.accel_lon:+.2f} thr={vc.throttle:.4f} brk={vc.brake:.3f} str={vc.steering:+.2f} g={gear_val} {cmd.reason}",
                            flush=True,
                        )

                    writer.writerow(
                        [
                            frame_id,
                            f"{obs.used_time:.3f}",
                            f"{dt * 1000.0:.1f}",
                            dispatcher.active_task.state,
                            f"{obs.ego.x:.3f}",
                            f"{obs.ego.y:.3f}",
                            f"{math.degrees(obs.ego.yaw):.2f}",
                            f"{obs.ego.speed:.3f}",
                            f"{obs.ego.speed * 3.6:.2f}",
                            f"{obs.ego.accel_lon:.3f}",
                            f"{obs.ego.accel_lon_raw:.3f}",
                            f"{vec_a:.3f}",
                            f"{vc.throttle:.4f}",
                            f"{vc.brake:.3f}",
                            f"{vc.steering:.4f}",
                            gear_val,
                            int(vla_out is not None),
                            cmd.reason,
                        ]
                    )
                    if frame_id % 45 == 0:
                        fp.flush()
                        print(
                            f"[S3 STAT] f={frame_id:04d} t={obs.used_time:4.1f}s state={dispatcher.active_task.state:<14s} "
                            f"pos=({obs.ego.x:5.1f},{obs.ego.y:5.1f}) v={obs.ego.speed * 3.6:4.1f}km/h "
                            f"a={obs.ego.accel_lon:+.2f} reason={cmd.reason}",
                            flush=True,
                        )
            except KeyboardInterrupt:
                print("\n[S3-BEZIER MAIN] 用户中断，已下发 P 挡满刹...", flush=True)
                try:
                    api.set_vehicle_control(metacar.VehicleControl(throttle=0.0, brake=1.0, gear=metacar.GearMode.PARKING))
                except Exception:
                    pass
            except Exception as exc:
                msg_e = str(exc).lower()
                if reported_once and ("timed out" in msg_e or "timeout" in msg_e or "connection" in msg_e or "closed" in msg_e):
                    print(f"[S3-BEZIER MAIN] 上报后连接正常结束（{exc}）。", flush=True)
                else:
                    print(f"[S3-BEZIER MAIN] 会话异常退出: {exc}", flush=True)
                    traceback.print_exc()

        print(
            f"[S3-BEZIER DONE] 总帧数={frame_id} | 峰值速度={max_v_seen * 3.6:.2f} km/h (红线 30) | "
            f"峰值|a|={max_abs_a_seen:.2f} m/s² (raw={max_abs_a_raw_seen:.2f}, vec3d={max_vec_a_seen:.2f}, 红线 5.0) | "
            f"CSV={csv_path} | LOG={txt_log_path}",
            flush=True,
        )
    finally:
        dispatcher.close()
        _close_shared_perception()
        gc.collect()
        sys.stdout = orig_stdout
        try:
            txt_fp.close()
        except Exception:
            pass
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MetaCar 2.2(三) 与 2.3(三) 移动障碍物场景专用三次贝塞尔平滑避障启动器")
    p.add_argument("--task", choices=["2.2", "2.3"], default=None, help="可选强制指定 2.2 或 2.3（默认自动识别）")
    p.add_argument("--patrol-speed", type=float, default=None, help="可选覆盖巡检车速上限 (m/s，默认 2.55)")
    p.add_argument("--daemon", action="store_true", help="连续多轮后台值守模式（一题结束后自动等待下一题连接）")
    p.add_argument("--allow-cpu", action="store_true", help="允许无 GPU 退回 CPU（正式评测默认强制 GPU）")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    lock_sock = _acquire_single_instance_lock(5069)
    if lock_sock is None:
        print(
            "[S3-BEZIER ERROR] 检测到本机已有另一个 VLA 进程正在运行（端口锁 127.0.0.1:5069 已占用）！\n"
            "请先关闭原终端进程后再启动本 2.2(三)/2.3(三) 专用脚本。",
            flush=True,
        )
        return 2
    try:
        if not args.daemon:
            return _run_one_session(args)
        round_no = 0
        while True:
            round_no += 1
            print(f"\n==================== [S3-BEZIER DAEMON 第 {round_no} 轮就绪] ====================", flush=True)
            try:
                _run_one_session(args)
            except KeyboardInterrupt:
                break
            except Exception as exc:
                print(f"[S3-BEZIER DAEMON] 第 {round_no} 轮异常恢复: {exc}", flush=True)
                time.sleep(1.5)
        return 0
    finally:
        _close_shared_perception()
        try:
            lock_sock.close()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
