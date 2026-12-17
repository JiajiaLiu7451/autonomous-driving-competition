"""metacar-multiagent 0.1.4 会话客户端（优先使用官方 SDK，内置换行分隔 JSON TCP 协议与内存通道回退）。"""

from __future__ import annotations

import json
import socket
import time
from typing import Any, Mapping

from .models import (
    NormalizedEvent,
    NormalizedInteractionResult,
    NormalizedObservation,
    NormalizedStaticData,
    NormalizedTaskDefinition,
    NormalizedTaskState,
    NormalizedVehicleState,
    VehicleControlCmd,
)

ALLOWED_ACTIONS: tuple[str, ...] = (
    "submit_key",
    "report_observation",
    "scan",
    "request_entry",
    "release",
    "deliver",
)


class ScenarioAPIError(RuntimeError):
    """metacar-multiagent 协议异常基类。"""


class ScenarioConnectionError(ScenarioAPIError):
    """会话建连或断线异常。"""


class ScenarioProtocolError(ScenarioAPIError):
    """JSON 帧或数据模型不合法异常。"""


class ScenarioCommandError(ScenarioAPIError):
    """Player 拒绝非法命令或未知动作异常。"""


class JsonLineTaskAPI:
    """内置的 metacar-multiagent 0.1.4 换行分隔 JSON 协议客户端（与官方 ScenarioTaskAPI 接口完全同构）。"""

    ALLOWED_ACTIONS = ALLOWED_ACTIONS

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 9100,
        timeout: float = 3.0,
        *,
        listen: bool = False,
        listen_timeout: float | None = 600.0,
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        self.timeout = float(timeout)
        self.listen = bool(listen)
        self.listen_timeout = listen_timeout
        self._sock: socket.socket | None = None
        self._server_sock: socket.socket | None = None
        self._rfile: Any = None
        self._peer_address: tuple[str, int] | None = None
        self._announced_task: dict[str, Any] | None = None
        self._req_id: int = 0

    @property
    def announced_task(self) -> dict[str, Any] | None:
        if self._announced_task is None and self._server_sock is not None and self._sock is None:
            self._accept_once()
        return self._announced_task

    @property
    def peer_address(self) -> tuple[str, int] | None:
        return self._peer_address

    def __enter__(self) -> "JsonLineTaskAPI":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def connect(self) -> "JsonLineTaskAPI":
        if self.listen:
            return self.start_listening()
        try:
            sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
            sock.settimeout(self.timeout)
            self._sock = sock
            self._peer_address = sock.getpeername()
            self._rfile = sock.makefile("r", encoding="utf-8", newline="\n")
        except OSError as exc:
            raise ScenarioConnectionError(f"无法连接多车任务 Player ({self.host}:{self.port}): {exc}") from exc
        return self

    def start_listening(self) -> "JsonLineTaskAPI":
        try:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind((self.host, self.port))
            srv.listen(4)
            if self.listen_timeout is not None:
                srv.settimeout(float(self.listen_timeout))
            self._server_sock = srv
            # 更新为实际绑定端口（支持 port=0 动态端口测试）
            self.port = int(srv.getsockname()[1])
        except OSError as exc:
            raise ScenarioConnectionError(f"无法绑定监听端点 ({self.host}:{self.port}): {exc}") from exc
        return self

    def _accept_once(self) -> None:
        if self._server_sock is None or self._sock is not None:
            return
        try:
            conn, addr = self._server_sock.accept()
            conn.settimeout(self.timeout)
            self._sock = conn
            self._peer_address = (str(addr[0]), int(addr[1]))
            self._rfile = conn.makefile("r", encoding="utf-8", newline="\n")
            # 读取 Player 主动连接握手帧（若对端发送了 hello/announce）
            conn.settimeout(min(0.25, self.timeout))
            try:
                first_line = self._rfile.readline()
                if first_line:
                    pkt = json.loads(first_line)
                    if isinstance(pkt, dict) and ("task" in pkt or pkt.get("type") == "announce"):
                        self._announced_task = pkt.get("task", pkt)
            except socket.timeout:
                pass
            finally:
                conn.settimeout(self.timeout)
        except OSError as exc:
            raise ScenarioConnectionError(f"等待 Player 握手超时或失败: {exc}") from exc

    def new_channel(self) -> "JsonLineTaskAPI":
        ch = JsonLineTaskAPI(
            host=self.host,
            port=self.port,
            timeout=self.timeout,
            listen=self.listen,
            listen_timeout=self.listen_timeout,
        )
        if self._server_sock is not None:
            ch._server_sock = self._server_sock
            ch._accept_once()
        else:
            ch.connect()
        return ch

    def _rpc(self, method: str, **params: Any) -> Any:
        if self._sock is None:
            if self._server_sock is not None:
                self._accept_once()
            else:
                raise ScenarioConnectionError("尚未建立会话连接，请先调用 connect() 或 start_listening()。")
        assert self._sock is not None and self._rfile is not None
        self._req_id += 1
        req = {"id": self._req_id, "method": method, "params": params}
        try:
            payload = (json.dumps(req, ensure_ascii=False) + "\n").encode("utf-8")
            self._sock.sendall(payload)
            line = self._rfile.readline()
        except OSError as exc:
            raise ScenarioConnectionError(f"RPC 通信中断 ({method}): {exc}") from exc
        if not line:
            raise ScenarioConnectionError(f"对端已关闭连接 ({method})。")
        try:
            resp = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ScenarioProtocolError(f"收到非法 JSON 响应: {line!r}") from exc
        if not isinstance(resp, dict):
            raise ScenarioProtocolError(f"响应顶层必须是 JSON 对象: {resp!r}")
        if "error" in resp and resp["error"]:
            err = resp["error"]
            msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            raise ScenarioCommandError(msg)
        return resp.get("result")

    def get_task(self) -> Any:
        return self._rpc("get_task")

    def get_scene_static_data(self) -> Any:
        return self._rpc("get_scene_static_data")

    def get_task_state(self) -> Any:
        return self._rpc("get_task_state")

    def get_vehicle_ids(self) -> list[str]:
        res = self._rpc("get_vehicle_ids")
        return [str(x) for x in (res or [])]

    def get_vehicle_state(self, vehicle_id: str) -> Any:
        return self._rpc("get_vehicle_state", vehicle_id=str(vehicle_id))

    def get_vehicle_states(self) -> list[Any]:
        return list(self._rpc("get_vehicle_states") or [])

    def get_observation(self, vehicle_id: str) -> Any:
        return self._rpc("get_observation", vehicle_id=str(vehicle_id))

    def interact(
        self,
        vehicle_id: str,
        object_id: str,
        action: str,
        payload: str | Mapping[str, Any] | None = None,
    ) -> Any:
        if action not in self.ALLOWED_ACTIONS:
            raise ScenarioCommandError(f"非法动作 {action!r}，允许动作: {self.ALLOWED_ACTIONS}")
        norm_payload = dict(payload) if isinstance(payload, Mapping) else payload
        return self._rpc(
            "interact",
            vehicle_id=str(vehicle_id),
            object_id=str(object_id),
            action=str(action),
            payload=norm_payload,
        )

    def set_vehicle_control(self, vehicle_id: str, control: Any) -> Any:
        ctrl_dict = control.to_dict() if hasattr(control, "to_dict") else control
        return self._rpc("set_vehicle_control", vehicle_id=str(vehicle_id), control=ctrl_dict)

    def get_events(self, after_sequence: int = 0) -> list[Any]:
        return list(self._rpc("get_events", after_sequence=int(after_sequence)) or [])

    def close(self) -> None:
        if self._rfile is not None:
            try:
                self._rfile.close()
            except Exception:
                pass
            self._rfile = None
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except Exception:
                pass
            self._server_sock = None


class MultiAgentSession:
    """统一的多车任务会话适配器（自动对接官方 metacar_multiagent.ScenarioTaskAPI、内置 JSON-Line 或本地内存沙盒）。"""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 9100,
        timeout: float = 5.0,
        *,
        listen: bool = False,
        listen_timeout: float | None = 600.0,
        backend_api: Any | None = None,
        prefer_builtin_json: bool = False,
    ) -> None:
        self.host = host
        self.port = port
        self.timeout = timeout
        self.listen = listen
        self.listen_timeout = listen_timeout
        self._native_sdk_mod: Any = None
        self.last_raw_packets: dict[str, dict[str, Any]] = {}
        self.raw_extra_keys_by_cmd: dict[str, list[str]] = {}

        if backend_api is not None:
            self._raw_api = backend_api
            self._is_inproc = True
        else:
            self._is_inproc = False
            sdk_cls = None
            if not prefer_builtin_json:
                try:
                    import metacar_multiagent  # type: ignore[import-not-found]
                    self._native_sdk_mod = metacar_multiagent
                    sdk_cls = getattr(metacar_multiagent, "ScenarioTaskAPI", None)
                except ImportError:
                    sdk_cls = None
            if sdk_cls is not None:
                self._raw_api = sdk_cls(
                    host=host,
                    port=port,
                    timeout=timeout,
                    listen=listen,
                    listen_timeout=listen_timeout,
                )
                self._install_wire_tap()
            else:
                self._raw_api = JsonLineTaskAPI(
                    host=host,
                    port=port,
                    timeout=timeout,
                    listen=listen,
                    listen_timeout=listen_timeout,
                )

    def _install_wire_tap(self) -> None:
        """在官方 ScenarioTaskAPI._request 上挂载只读无损报文旁路缓存，防止 extra='ignore' 吞掉扩展字段。"""
        req_fn = getattr(self._raw_api, "_request", None)
        if req_fn is None or getattr(self._raw_api, "_wire_tap_installed", False):
            return

        def _tapped_request(command: Mapping[str, Any]) -> Any:
            resp = req_fn(command)
            try:
                cmd_name = str(command.get("command", ""))
                if isinstance(resp, dict) and cmd_name in (
                    "get_task",
                    "get_scene_static_data",
                    "get_task_state",
                    "get_all_vehicle_states",
                    "get_observation",
                ):
                    if cmd_name == "get_observation":
                        vid = str(command.get("vehicle_id", ""))
                        obs_bucket = self.last_raw_packets.setdefault("get_observation_by_vid", {})
                        obs_bucket[vid] = resp
                    self.last_raw_packets[cmd_name] = resp
                    self.raw_extra_keys_by_cmd[cmd_name] = sorted(resp.keys())
            except Exception:
                pass
            return resp

        try:
            setattr(self._raw_api, "_request", _tapped_request)
            setattr(self._raw_api, "_wire_tap_installed", True)
        except Exception:
            pass

    @property
    def raw_api(self) -> Any:
        return self._raw_api

    @property
    def using_native_sdk(self) -> bool:
        return self._native_sdk_mod is not None

    def __enter__(self) -> "MultiAgentSession":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def connect_or_listen(self, wait_connect_s: float = 0.0) -> NormalizedTaskDefinition:
        if self._is_inproc:
            return self.get_task()

        if self.listen:
            return self._listen_and_accept()

        # 先尝试一次快速主动连接（兼容独立本地 Server 模式与单元测试）；若 127.0.0.1:9100 无监听且允许等待，立即自动切为官方 listen=True 模式等待 MetaCar 场景连入！
        orig_timeout = getattr(self._raw_api, "timeout", self.timeout)
        try:
            if wait_connect_s > 0.0 and hasattr(self._raw_api, "timeout"):
                self._raw_api.timeout = min(0.45, float(orig_timeout))
            self._raw_api.connect()
            if hasattr(self._raw_api, "timeout"):
                self._raw_api.timeout = orig_timeout
            return self.get_task()
        except Exception as exc:
            if hasattr(self._raw_api, "timeout"):
                self._raw_api.timeout = orig_timeout
            is_conn_err = isinstance(exc, (ScenarioConnectionError, OSError)) or (
                "ConnectionError" in type(exc).__name__
            )
            if (not is_conn_err) or wait_connect_s <= 0.0:
                if isinstance(exc, ScenarioConnectionError):
                    raise
                raise ScenarioConnectionError(str(exc)) from exc

        # 自动切换为 listen=True 被动监听握手模式（与 MetaCar Web/客户端“等待算法连接”主动连入 9100 端口完全对齐）
        self.close()
        self.listen = True
        eff_listen_timeout = max(float(wait_connect_s), float(self.listen_timeout or 600.0))
        if self._native_sdk_mod is not None:
            sdk_cls = getattr(self._native_sdk_mod, "ScenarioTaskAPI")
            self._raw_api = sdk_cls(
                host=self.host,
                port=self.port,
                timeout=self.timeout,
                listen=True,
                listen_timeout=eff_listen_timeout,
            )
            self._install_wire_tap()
        else:
            self._raw_api = JsonLineTaskAPI(
                host=self.host,
                port=self.port,
                timeout=self.timeout,
                listen=True,
                listen_timeout=eff_listen_timeout,
            )
        print(
            f"[等待握手] 已绑定 {self.host}:{self.port} 监听端口 (listen=True)，正在等待 MetaCar“厂仓物流协同运输”场景连入...\n"
            f"  提示：若仿真窗口早已打开仍未自动握手，请在网页/仿真端重新点击一次“启动场景”即可秒连！",
            flush=True,
        )
        return self._listen_and_accept()

    def _listen_and_accept(self) -> NormalizedTaskDefinition:
        if self._native_sdk_mod is not None:
            self._raw_api.start_listening()
            print(
                f"[监听就绪] 正在监听 {self.host}:{self.port} (metacar-multiagent/1 协议)，请确保仿真场景已启动...",
                flush=True,
            )
            self._raw_api.connect()
            ann_raw = getattr(self._raw_api, "_announced_task", None)
            if isinstance(ann_raw, dict):
                self.last_raw_packets["announced_task"] = ann_raw
            ann = getattr(self._raw_api, "announced_task", None)
            if ann is not None:
                return NormalizedTaskDefinition.from_raw(ann)
            return self.get_task()

        self._raw_api.start_listening()
        t0 = time.monotonic()
        limit = self.listen_timeout if self.listen_timeout is not None else 600.0
        while time.monotonic() - t0 < limit:
            ann = getattr(self._raw_api, "announced_task", None)
            if ann is not None:
                return NormalizedTaskDefinition.from_raw(ann)
            try:
                return self.get_task()
            except Exception:
                time.sleep(0.05)
        raise ScenarioConnectionError("监听模式下等待 Player 握手超时。")

    def get_task(self) -> NormalizedTaskDefinition:
        return NormalizedTaskDefinition.from_raw(self._raw_api.get_task())

    def get_scene_static_data(self) -> NormalizedStaticData:
        norm = NormalizedStaticData.from_raw(self._raw_api.get_scene_static_data())
        raw_pkt = self.last_raw_packets.get("get_scene_static_data")
        if isinstance(raw_pkt, dict):
            sp = raw_pkt.get("scene_static_data")
            if isinstance(sp, dict):
                raw_zones = sp.get("speed_zones") or sp.get("speed_limit_zones") or raw_pkt.get("speed_zones") or []
                if isinstance(raw_zones, list) and raw_zones and not norm.speed_zones:
                    from .models import NormalizedSpeedZone
                    norm.speed_zones = [NormalizedSpeedZone.from_raw(z, i) for i, z in enumerate(raw_zones)]
        return norm

    def get_task_state(self) -> NormalizedTaskState:
        return NormalizedTaskState.from_raw(self._raw_api.get_task_state())

    def get_vehicle_ids(self) -> list[str]:
        return [str(v) for v in (self._raw_api.get_vehicle_ids() or [])]

    def get_vehicle_states(self, role_map: Mapping[str, str] | None = None) -> list[NormalizedVehicleState]:
        raw_list = self._raw_api.get_vehicle_states() or []
        out: list[NormalizedVehicleState] = []
        for item in raw_list:
            vid = str(item.get("vehicle_id") if isinstance(item, dict) else getattr(item, "vehicle_id", ""))
            def_role = role_map.get(vid, "truck") if role_map else "truck"
            out.append(NormalizedVehicleState.from_raw(item, default_role=def_role))
        return out

    def get_observation(self, vehicle_id: str) -> NormalizedObservation:
        return NormalizedObservation.from_raw(
            self._raw_api.get_observation(str(vehicle_id)),
            default_vid=str(vehicle_id),
        )

    def interact(
        self,
        vehicle_id: str,
        object_id: str,
        action: str,
        payload: str | Mapping[str, Any] | None = None,
        *,
        allowed_actions: tuple[str, ...] | None = None,
    ) -> NormalizedInteractionResult:
        whitelist = allowed_actions or ALLOWED_ACTIONS
        if action not in whitelist:
            return NormalizedInteractionResult(
                granted=False,
                message=f"action_not_in_whitelist:{action}",
                object_id=object_id,
                vehicle_id=vehicle_id,
            )
        try:
            res = self._raw_api.interact(str(vehicle_id), str(object_id), str(action), payload)
            return NormalizedInteractionResult.from_raw(res, vehicle_id=vehicle_id, object_id=object_id)
        except Exception as exc:
            if self._native_sdk_mod is not None or isinstance(exc, ScenarioAPIError):
                return NormalizedInteractionResult(
                    granted=False,
                    message=f"{type(exc).__name__}: {exc}",
                    object_id=object_id,
                    vehicle_id=vehicle_id,
                )
            raise

    def _to_native_control(self, cmd: VehicleControlCmd) -> Any | None:
        if self._native_sdk_mod is None:
            return None
        ctrl_cls = getattr(self._native_sdk_mod, "ScenarioVehicleControl", None) or getattr(
            self._native_sdk_mod, "VehicleControl", None
        )
        if ctrl_cls is None:
            return None
        gear_enum = getattr(self._native_sdk_mod, "GearMode", None)
        gear_val: Any = cmd.gear_name
        if gear_enum is not None and hasattr(gear_enum, cmd.gear_name):
            gear_val = getattr(gear_enum, cmd.gear_name)
        return ctrl_cls(
            throttle=float(max(0.0, min(1.0, cmd.throttle))),
            brake=float(max(0.0, min(1.0, cmd.brake))),
            steering=float(max(-1.0, min(1.0, cmd.steering))),
            gear=gear_val,
            left_blinker_on=bool(cmd.left_blinker_on),
            right_blinker_on=bool(cmd.right_blinker_on),
            hazard_lights_on=bool(cmd.hazard_lights_on),
        )

    def set_vehicle_control(self, vehicle_id: str, cmd: VehicleControlCmd) -> None:
        native_ctrl = self._to_native_control(cmd)
        if native_ctrl is not None:
            try:
                self._raw_api.set_vehicle_control(str(vehicle_id), native_ctrl)
                return
            except Exception:
                pass
        self._raw_api.set_vehicle_control(str(vehicle_id), cmd.to_dict())

    def set_vehicle_controls(self, cmds: Mapping[str, VehicleControlCmd]) -> None:
        if not cmds:
            return
        if self._native_sdk_mod is not None and hasattr(self._raw_api, "set_vehicle_controls"):
            batch: dict[str, Any] = {}
            for vid, cmd in cmds.items():
                nc = self._to_native_control(cmd)
                if nc is not None:
                    batch[str(vid)] = nc
            if len(batch) == len(cmds):
                self._raw_api.set_vehicle_controls(batch)
                return
        for vid, cmd in cmds.items():
            self.set_vehicle_control(vid, cmd)

    def stop_vehicles(self, vehicle_ids: list[str]) -> None:
        if not vehicle_ids:
            return
        if self._native_sdk_mod is not None and hasattr(self._raw_api, "stop_vehicles"):
            try:
                self._raw_api.stop_vehicles([str(v) for v in vehicle_ids])
                return
            except Exception:
                pass
        for vid in vehicle_ids:
            try:
                self.set_vehicle_control(vid, VehicleControlCmd(throttle=0.0, brake=1.0, gear=3))
            except Exception:
                pass

    def get_events(self, after_sequence: int = 0) -> list[NormalizedEvent]:
        raw_evs = self._raw_api.get_events(after_sequence=int(after_sequence)) or []
        return [NormalizedEvent.from_raw(e) for e in raw_evs]

    def close(self) -> None:
        try:
            self._raw_api.close()
        except Exception:
            pass
