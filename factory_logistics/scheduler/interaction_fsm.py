"""六类任务动作交互状态机（封装前置权限核验、granted/message 审计、防抖冷却与闭环状态同步）。"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ..config import LogisticsConfig
from ..perception.geometry import dist, point_to_segment_dist, project_onto_path, signed_dist_to_stop_line, wrap_pi
from ..perception.world_state import EgoKinematicState, FleetWorldModel
from ..planning.berth_docking import AdaptiveBerthDocker
from ..planning.road_graph import RoleIsolatedRoadGraph
from ..protocol.client import MultiAgentSession
from ..protocol.models import NormalizedJunctionArm, NormalizedObservation
from .matrices import BerthInfoRecord, SixMatrixEngine


@dataclass
class InteractionLogEntry:
    sim_time_s: float
    vehicle_id: str
    object_id: str
    action: str
    granted: bool
    message: str
    submitted_key: str = ""
    raw_hint: str = ""


_HINT_STOPWORDS = frozenset({
    "SIGNAL",
    "KEY",
    "CODE",
    "PIN",
    "TOKEN",
    "PASSCODE",
    "SECRET",
    "HINT",
    "USE",
    "THE",
    "FOR",
    "AND",
    "WITH",
    "FROM",
    "THIS",
    "THAT",
    "IS",
    "ARE",
    "TO",
    "OF",
    "IN",
    "AT",
    "ON",
    "BY",
    "VERIFY",
    "SUBMIT",
    "BEACON",
    "POINT",
    "VISIBLE",
    "READY",
    "ACTIVE",
    "PLEASE",
    "ENTER",
})


def extract_key_candidates_from_hint(
    raw_hint: str,
    extra_raw_candidates: Sequence[str] = (),
) -> list[str]:
    """从现场信号 hint 铭牌文本中无损提取多候选验证码序列（兼容纯键值、中英文前缀说明、JSON 串及标点包裹）。"""
    out: list[str] = []
    seen: set[str] = set()

    def _push(val: Any) -> None:
        if val is None:
            return
        s_val = str(val).strip()
        if not s_val or s_val in seen:
            return
        seen.add(s_val)
        out.append(s_val)

    for ext in extra_raw_candidates:
        _push(ext)

    s = (raw_hint or "").strip()
    if not s:
        return out

    # 1) 若 hint 本身为 JSON 对象字符串（如 '{"key": "ABC"}'），优先提取内部键值
    if s.startswith("{") and s.endswith("}"):
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                for k_name in ("key", "signal_key", "verification_key", "code", "pin", "token", "value"):
                    if parsed.get(k_name):
                        _push(parsed[k_name])
        except Exception:
            pass

    # 2) 原文精确 strip（确保标准无包装键值第 1 次尝试即 100% 命中）
    _push(s)

    # 3) 剥离句尾中英文句号/分号/括号包裹（如 "ABC-123."）
    s_no_punct = s.strip(" \t\r\n.,;。，；!！?？'\"“”‘’")
    _push(s_no_punct)

    # 4) 关键词引导提取（如 "Key: ABC-123" / "Signal key is ABC-123." / "铭牌验证码：ABC_123" / "key=ABC123"）
    kw_patterns = (
        r"(?:signal\s*key|verification\s*key|passcode|key|code|pin|token|验证码|密钥|口令|铭牌)\s*(?:is|为|:|：|=)\s*['\"“”‘’\[【(]?\s*([A-Za-z0-9_.:/-]+?)\s*['\"“”‘’\]】)]?(?:[.,;。，；!！\s]|$)",
        r"(?:use|submit|enter|提交|输入)\s+(?:key|code|验证码)?\s*['\"“”‘’\[【(]?\s*([A-Za-z0-9_/-]{2,64})\s*['\"“”‘’\]】)]?",
    )
    for pat in kw_patterns:
        for m in re.finditer(pat, s, flags=re.IGNORECASE):
            cand = m.group(1).strip(".,;。，；!！'\"“”‘’[]【】()")
            _push(cand)

    # 5) 冒号 / 等号右侧尾段提取（兼容多段前缀如 "信号 A | 铭牌: K9-01"）
    for sep in ("：", ":", "="):
        if sep in s:
            rhs = s.split(sep)[-1].strip()
            rhs_clean = rhs.strip(" \t\r\n.,;。，；!！'\"“”‘’[]【】()")
            _push(rhs_clean)
            if rhs_clean:
                first_tok = rhs_clean.split()[0].strip(".,;。，；!！'\"“”‘’[]【】()")
                _push(first_tok)

    # 6) 引号或方括号显式高亮词提取
    for m in re.finditer(r"['\"“”‘’\[【]([A-Za-z0-9_.:/-]{2,64})['\"“”‘’\]】]", s):
        _push(m.group(1).strip(".,;"))

    # 7) 编码特征词提取（含数字、连字符/下划线或全大写编码，过滤自然语言停用词，从右向左优先取句末键值）
    tokens = re.findall(r"[A-Za-z0-9_/-]{2,64}", s)
    code_like: list[str] = []
    other_toks: list[str] = []
    for tok in reversed(tokens):
        t_clean = tok.strip("._-/")
        if len(t_clean) < 2:
            continue
        up = t_clean.upper()
        if up in _HINT_STOPWORDS:
            continue
        has_digit = any(ch.isdigit() for ch in t_clean)
        has_sep = ("-" in t_clean) or ("_" in t_clean)
        is_upper_code = t_clean.isupper() and len(t_clean) >= 3
        if has_digit or has_sep or is_upper_code:
            code_like.append(t_clean)
        elif len(t_clean) >= 3:
            other_toks.append(t_clean)

    for tok in code_like:
        _push(tok)
        if tok.upper() != tok:
            _push(tok.upper())
    for tok in other_toks:
        _push(tok)

    return out


class InteractionFSM:
    """负责 submit_key / report_observation / scan / request_entry / release / deliver 全生命周期调用。"""

    def __init__(
        self,
        cfg: LogisticsConfig,
        graph: RoleIsolatedRoadGraph,
        matrices: SixMatrixEngine,
        berth_docker: AdaptiveBerthDocker,
    ) -> None:
        self.cfg = cfg
        self.graph = graph
        self.matrices = matrices
        self.berth_docker = berth_docker
        self.history: list[InteractionLogEntry] = []
        # (vehicle_id, object_id, action) -> last_attempt_sim_time_s
        self._cooldowns: dict[tuple[str, str, str], float] = {}
        # (vehicle_id, berth_id, token) -> already_submitted
        self._submitted_tokens: set[tuple[str, str, str]] = set()
        # (signal_object_id, raw_hint) -> 下一待尝试候选索引
        self._signal_key_cursor: dict[tuple[str, str], int] = {}
        self._logged_hint_samples: set[tuple[str, str]] = set()

    def _ready_cooldown(self, vid: str, oid: str, action: str, now_s: float, custom_cd: float | None = None) -> bool:
        cd = custom_cd if custom_cd is not None else self.cfg.interact_retry_cooldown_s
        last_t = self._cooldowns.get((vid, oid, action), -999.0)
        return (now_s - last_t) >= cd

    def _record_call(
        self,
        now_s: float,
        vid: str,
        oid: str,
        action: str,
        granted: bool,
        message: str,
        *,
        submitted_key: str = "",
        raw_hint: str = "",
    ) -> None:
        self._cooldowns[(vid, oid, action)] = now_s
        self.history.append(
            InteractionLogEntry(
                sim_time_s=now_s,
                vehicle_id=vid,
                object_id=oid,
                action=action,
                granted=granted,
                message=message,
                submitted_key=submitted_key,
                raw_hint=raw_hint,
            )
        )

    @staticmethod
    def _extract_wire_tap_signal_keys(session: MultiAgentSession, vid: str, oid: str) -> list[str]:
        """从无损报文旁路缓存中提取可能被 SDK extra='ignore' 忽略的原始信号键值字段。"""
        extras: list[str] = []
        raw_by_vid = getattr(session, "last_raw_packets", {}).get("get_observation_by_vid", {})
        if not isinstance(raw_by_vid, Mapping):
            return extras
        pkt = raw_by_vid.get(vid)
        if not isinstance(pkt, Mapping):
            return extras
        obs = pkt.get("observation") if isinstance(pkt.get("observation"), Mapping) else pkt
        vis_list = obs.get("visible_objects") if isinstance(obs, Mapping) else None
        if not isinstance(vis_list, list):
            return extras
        for item in vis_list:
            if not isinstance(item, Mapping):
                continue
            item_id = str(item.get("object_id") or item.get("id") or "")
            if item_id != oid:
                continue
            for k_field in ("key", "signal_key", "verification_key", "expected_key", "passcode", "code", "hint"):
                v_val = item.get(k_field)
                if isinstance(v_val, (str, int, float)) and str(v_val).strip():
                    extras.append(str(v_val).strip())
        return extras

    def step_opportunistic_interactions(
        self,
        session: MultiAgentSession,
        world: FleetWorldModel,
        observations: Mapping[str, NormalizedObservation],
    ) -> None:
        """执行所有车辆均可无副作用顺带触发的信息类动作：submit_key、report_observation、scan。"""
        allowed = world.task_def.allowed_actions
        now_s = world.sim_time_s

        # 1) A -> B -> C 顺序现场信号确认（3m 内且 state == key_visible，支持多候选铭牌格式快速轮询解析）
        active_sig = world.active_signal
        if active_sig is not None and "submit_key" in allowed:
            for vid, hint in list(active_sig.key_hints_by_vehicle.items()):
                if not hint or vid not in world.egos:
                    continue
                wire_extras = self._extract_wire_tap_signal_keys(session, vid, active_sig.object_id)
                candidates = extract_key_candidates_from_hint(hint, extra_raw_candidates=wire_extras)
                if not candidates:
                    continue
                cursor_key = (active_sig.object_id, hint)
                attempt_idx = self._signal_key_cursor.get(cursor_key, 0)
                # 多候选探索阶段采用 0.20s 快速轮询，1 秒内即可遍历完所有候选铭牌格式；全轮过一遍后恢复常规冷却
                eff_cd = 0.20 if (0 < attempt_idx < len(candidates) + 2) else None
                if not self._ready_cooldown(vid, active_sig.object_id, "submit_key", now_s, custom_cd=eff_cd):
                    continue

                total_modes = len(candidates) + 2
                slot = attempt_idx % total_modes
                if slot < len(candidates):
                    chosen_key = candidates[slot]
                    payload_arg: Any = {"key": chosen_key}
                elif slot == len(candidates):
                    # 兼容候选首项直接作为纯字符串 payload 或双键冗余字典
                    chosen_key = candidates[0]
                    payload_arg = {"key": chosen_key, "signal_key": chosen_key}
                else:
                    chosen_key = candidates[min(1, len(candidates) - 1)]
                    payload_arg = chosen_key

                res = session.interact(
                    vid,
                    active_sig.object_id,
                    "submit_key",
                    payload_arg,
                    allowed_actions=allowed,
                )
                self._record_call(
                    now_s,
                    vid,
                    active_sig.object_id,
                    "submit_key",
                    res.granted,
                    res.message,
                    submitted_key=str(chosen_key),
                    raw_hint=str(hint),
                )
                if res.granted:
                    self._signal_key_cursor.pop(cursor_key, None)
                    world.mark_signal_verified(active_sig.object_id)
                    # 刷新最新 task_state，以便同帧解锁下一序信号或动态路障
                    ts_new = session.get_task_state()
                    world.task_state = ts_new
                    world._sync_shared_objects(ts_new)
                    break
                else:
                    self._signal_key_cursor[cursor_key] = attempt_idx + 1
                    sample_tag = (active_sig.object_id, str(hint)[:120])
                    if sample_tag not in self._logged_hint_samples:
                        self._logged_hint_samples.add(sample_tag)
                        print(
                            f"[SIGNAL HINT] {active_sig.object_id} 原始 hint={hint!r} -> 候选序列={candidates[:6]} (首轮返回: {res.message})",
                            flush=True,
                        )

        # 2) 多车泊位观测上报（两辆不同车在三信号齐备后的时间窗内各交一份有效 token -> 精确等级）
        if "report_observation" in allowed:
            all_sigs = world.task_state.all_signals_verified
            for bid, berth in world.berths.items():
                if berth.is_exact:
                    continue
                rec = self.matrices.berth_info.get(bid)
                if rec is None:
                    rec = BerthInfoRecord(berth_id=bid)
                    self.matrices.berth_info[bid] = rec
                for vid, (token, _t_obs) in list(berth.fresh_tokens.items()):
                    if not token or (vid, bid, token) in self._submitted_tokens:
                        continue
                    # 三信号齐备前同车至多交一次有界观测；三信号齐备后若本车在当前时间窗已交过则等另一辆车交
                    if all_sigs and rec is not None and vid in rec.contributors_post_signal:
                        if now_s - rec.contributors_post_signal[vid] < 8.0:
                            continue
                    if not self._ready_cooldown(vid, bid, "report_observation", now_s, custom_cd=0.8):
                        continue
                    res = session.interact(
                        vid,
                        bid,
                        "report_observation",
                        {"observation_token": token},
                        allowed_actions=allowed,
                    )
                    self._record_call(now_s, vid, bid, "report_observation", res.granted, res.message)
                    if res.granted:
                        self._submitted_tokens.add((vid, bid, token))
                        if rec is not None:
                            rec.record_submission(vid, now_s, all_sigs)
                        ts_new = session.get_task_state()
                        world.task_state = ts_new
                        world._sync_shared_objects(ts_new)

        # 3) 三信号齐备后 10m 动态路障扫描（任意车型均可，成功后同帧提取封闭道路 road_ids 触发重规划）
        rb = world.roadblock
        if (
            rb is not None
            and not rb.scanned
            and world.task_state.all_signals_verified
            and "scan" in allowed
        ):
            for vid, d_rb in sorted(rb.visible_by_vehicles.items(), key=lambda it: it[1]):
                if d_rb > 9.85 or vid not in world.egos:
                    continue
                if not self._ready_cooldown(vid, rb.object_id, "scan", now_s):
                    continue
                res = session.interact(vid, rb.object_id, "scan", None, allowed_actions=allowed)
                self._record_call(now_s, vid, rb.object_id, "scan", res.granted, res.message)
                if res.granted:
                    ts_new = session.get_task_state()
                    world.task_state = ts_new
                    world._sync_shared_objects(ts_new)
                    closed_r: list[str] = []
                    closed_l: list[str] = []
                    for sh in ts_new.shared_task_objects:
                        if sh.object_id == rb.object_id or sh.object_type == "roadblock":
                            closed_r.extend(sh.road_ids)
                            closed_l.extend(sh.lane_ids)
                    world.mark_roadblock_scanned(closed_r, closed_l)
                    self.matrices.refresh(world)
                    break

    def step_truck_junction_and_delivery(
        self,
        session: MultiAgentSession,
        world: FleetWorldModel,
        assigned_berth_by_truck: Mapping[str, str],
        docking_ready_by_truck: Mapping[str, bool],
    ) -> None:
        """执行仅限运输车（role == 'truck'）的中央互斥区 request_entry / release 与泊位 deliver。"""
        allowed = world.task_def.allowed_actions
        now_s = world.sim_time_s
        if (world.roadblock is not None and world.roadblock.scanned) or world.task_state.roadblock_scanned:
            scan_done = True
        elif world.has_roadblock_objective or world.roadblock is not None or world.task_state.roadblock_active:
            scan_done = False
        else:
            scan_done = True

        for vid in world.truck_ids:
            ego = world.egos.get(vid)
            if ego is None or ego.role != "truck":
                continue

            # A. 若本车正持有中央路口通行权：检查是否整车驶出 6m 互斥区且进入对侧出口车道 -> release
            if world.task_state.intersection_owner == vid and "release" in allowed:
                if self._has_fully_exited_mutex_to_opposite_lane(ego, vid):
                    if self._ready_cooldown(vid, world.intersection_id, "release", now_s, custom_cd=0.35):
                        res = session.interact(vid, world.intersection_id, "release", None, allowed_actions=allowed)
                        if (
                            not res.granted
                            and world.intersection_id != "Intersection_Center"
                            and any(k in res.message.lower() for k in ("not found", "unknown", "不存在", "无效"))
                        ):
                            res = session.interact(vid, "Intersection_Center", "release", None, allowed_actions=allowed)
                            if res.granted:
                                world.intersection_id = "Intersection_Center"
                        self._record_call(now_s, vid, world.intersection_id, "release", res.granted, res.message)
                        if res.granted:
                            world.mark_junction_released(vid)
                            self.matrices.locked_junction_arm_by_truck.pop(vid, None)
                            ts_new = session.get_task_state()
                            world.task_state = ts_new
                            self.matrices.refresh(world)

            # B. 若扫描已完成、本车尚未过中央路口且 owner 为空：在线前停稳 + 绿灯余量充足时申请 request_entry
            elif (
                scan_done
                and vid not in world.completed_junction_trucks
                and not world.task_state.intersection_owner
                and self.matrices.holds_central_ticket(vid)
                and "request_entry" in allowed
            ):
                arm = self._check_ready_at_inbound_stopline(ego, world)
                if arm is not None and self._ready_cooldown(vid, world.intersection_id, "request_entry", now_s, custom_cd=0.45):
                    res = session.interact(vid, world.intersection_id, "request_entry", None, allowed_actions=allowed)
                    if (
                        not res.granted
                        and world.intersection_id != "Intersection_Center"
                        and any(k in res.message.lower() for k in ("not found", "unknown", "不存在", "无效"))
                    ):
                        res = session.interact(vid, "Intersection_Center", "request_entry", None, allowed_actions=allowed)
                        if res.granted:
                            world.intersection_id = "Intersection_Center"
                    self._record_call(now_s, vid, world.intersection_id, "request_entry", res.granted, res.message)
                    if res.granted:
                        self.matrices.locked_junction_arm_by_truck[vid] = arm
                        ts_new = session.get_task_state()
                        world.task_state = ts_new
                        self.matrices.refresh(world)

            # C. 泊位精确交付 deliver（已完成路口通行、未交付过其它泊位、泊位已精确、3m 内停稳）
            berth_id = assigned_berth_by_truck.get(vid, "")
            if (
                berth_id
                and "deliver" in allowed
                and vid in world.completed_junction_trucks
                and vid not in world.delivered_berth_by_truck
            ):
                berth = world.berths.get(berth_id)
                if berth is not None and berth.is_exact and not berth.is_delivered and berth.position is not None:
                    d_b = dist(ego.center_xy[0], ego.center_xy[1], berth.position[0], berth.position[1])
                    if (
                        d_b <= self.cfg.berth_deliver_radius_m
                        and abs(ego.speed_mps) <= 0.06
                        and docking_ready_by_truck.get(vid, True)
                        and self._ready_cooldown(vid, berth_id, "deliver", now_s, custom_cd=0.90)
                    ):
                        res = session.interact(vid, berth_id, "deliver", None, allowed_actions=allowed)
                        self._record_call(now_s, vid, berth_id, "deliver", res.granted, res.message)
                        if res.granted:
                            world.mark_berth_delivered(vid, berth_id)
                            self.berth_docker.reset_vehicle(vid)
                            ts_new = session.get_task_state()
                            world.task_state = ts_new
                            world._sync_shared_objects(ts_new)
                        else:
                            self.berth_docker.notify_deliver_rejected(vid, berth_id, res.message)

    def _check_ready_at_inbound_stopline(
        self,
        ego: EgoKinematicState,
        world: FleetWorldModel,
    ) -> NormalizedJunctionArm | None:
        if abs(ego.speed_mps) > 0.10:
            return None

        for arm in world.static_data.junction_arms:
            ln = self.graph.lanes.get(arm.inbound_lane_id)
            if ln is None or arm.stop_line is None:
                continue
            proj = project_onto_path(ln.centerline, ln.s_table, ego.center_xy[0], ego.center_xy[1])
            if dist(ego.center_xy[0], ego.center_xy[1], proj.proj_x, proj.proj_y) > 0.5 * ln.width + 0.65:
                continue
            if abs(wrap_pi(ego.pose.yaw - proj.path_yaw)) > math.radians(32.0):
                continue
            (sx1, sy1), (sx2, sy2) = arm.stop_line
            if point_to_segment_dist(ego.front_xy[0], ego.front_xy[1], sx1, sy1, sx2, sy2) > 6.5:
                continue
            d_sl = signed_dist_to_stop_line(ego.front_xy[0], ego.front_xy[1], arm.stop_line, proj.path_yaw)
            if not (0.20 <= d_sl <= 3.60):
                continue

            # 信号灯校验：若该进口道关联实时红绿灯，必须处于绿灯且剩余秒数足够驶入，杜绝闯黄灯/红灯 (-50)
            sig = world.traffic_signal_for_road(arm.inbound_road_id)
            if sig is not None:
                if sig.color != "green" or sig.seconds_until_change < self.cfg.green_light_min_remain_s:
                    return None
            return arm
        return None

    def _has_fully_exited_mutex_to_opposite_lane(self, ego: EgoKinematicState, vid: str) -> bool:
        mc = self.graph.mutex_center
        if mc is not None:
            clear_r = self.graph.mutex_radius_m + 0.65
            # 整车四个角点均须完全驶出 6m 互斥区
            if any(dist(cx, cy, mc[0], mc[1]) <= clear_r for cx, cy in ego.corners):
                return False

        arm = self.matrices.locked_junction_arm_by_truck.get(vid)
        if arm is not None and arm.exit_lane_id in self.graph.lanes:
            exit_ln = self.graph.lanes[arm.exit_lane_id]
            proj = project_onto_path(exit_ln.centerline, exit_ln.s_table, ego.center_xy[0], ego.center_xy[1])
            on_exit_stub = (
                dist(ego.center_xy[0], ego.center_xy[1], proj.proj_x, proj.proj_y) <= 0.5 * exit_ln.width + 1.05
                and abs(wrap_pi(ego.pose.yaw - proj.path_yaw)) <= math.radians(42.0)
                and proj.s >= min(ego.profile.half_length + 0.4, 0.55 * exit_ln.length_m)
            )
            if on_exit_stub:
                return True
            # 兼容 6.4m 短出口过渡段：若整车已顺畅驶过短出口道进入其直连下游主干道（且四角均在互斥圆外），同样立即判定合法脱离并 release！
            for e_out in self.graph.adj.get(arm.exit_lane_id, ()):
                if e_out.is_lane_change or e_out.target_lane_id not in self.graph.lanes:
                    continue
                succ_ln = self.graph.lanes[e_out.target_lane_id]
                pr_s = project_onto_path(succ_ln.centerline, succ_ln.s_table, ego.center_xy[0], ego.center_xy[1])
                if (
                    dist(ego.center_xy[0], ego.center_xy[1], pr_s.proj_x, pr_s.proj_y) <= 0.5 * succ_ln.width + 1.05
                    and abs(wrap_pi(ego.pose.yaw - pr_s.path_yaw)) <= math.radians(42.0)
                ):
                    return True
            return False

        # 若静态数据未提供锁定的 arm，以任意匹配航向的对侧出口车道且车中心远离互斥中心 >= 6m + 半车长为准
        if mc is not None and dist(ego.center_xy[0], ego.center_xy[1], mc[0], mc[1]) >= self.graph.mutex_radius_m + ego.profile.half_length + 1.0:
            return True
        return False
