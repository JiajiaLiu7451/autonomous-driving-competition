"""TEB 滚动时域避障守护层（2.2(三) / 2.3(三) 共用 Mixin）。

职责：
1. 每帧取当前状态机的参考线（接近线 / 内枢环 / 花瓣 / 退场线），交给 TEB 求解带时间的局部轨迹；
2. 统一处理：等待让行、横向绕行、动态紧急倒车、静态死锁倒车、物理卡滞脱困；
3. 真·换挡互锁：任何 D<->R 切换都先在「当前物理挡位」刹到零速并稳停，再切挡（修复 RECOVER 直接挂 R 的 -15m/s² 冲击）；
4. 视觉近距硬防撞兜底（前向净距 <=1.55m 一律停车）。
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

from vla_scenarios.core.control_bridge import (
    FrameObservation,
    PlanCmd,
    StaticBox2D,
    cumulative_arc_lengths,
    dist,
)

from .bezier_planner_s3 import extract_all_moving_threats, scurve_slew_speed
from .teb_local_planner_s3 import TebParams, TebResult, TimedElasticBandPlanner


class TebGuardMixin:
    """要求宿主类提供：bridge / tracker / traffic_map / cfg / s3 / state 及 `_teb_zone()` 等钩子。"""

    _TEB_TAG = "s3"
    _TEB_FENCED = False

    # ------------------------------------------------------------------ 初始化
    def _teb_ensure(self) -> None:
        if not hasattr(self, "_petal_target_rev_cnt"):
            self._petal_target_rev_cnt: dict[int, int] = {}
        if not hasattr(self, "_petal_jam_zones"):
            self._petal_jam_zones: list[tuple[float, float, float]] = []
        if not hasattr(self, "_deadlock_total_s"):
            self._deadlock_total_s: float = 0.0
        if getattr(self, "teb", None) is not None:
            return
        cfg = getattr(self, "cfg", None)
        p = TebParams(
            v_max=min(2.55, float(getattr(cfg, "patrol_speed_mps", 2.55) or 2.55)),
            a_max=min(0.85, float(getattr(cfg, "patrol_max_accel_mps2", 0.85) or 0.85)),
            d_comf=min(1.10, float(getattr(cfg, "patrol_max_decel_mps2", 1.05) or 1.05)),
            a_lat=float(getattr(cfg, "turn_a_lat_patrol_mps2", 0.62) or 0.62),
        )
        self.teb = TimedElasticBandPlanner(p)
        self._active_gear = int(getattr(self, "_active_gear", 1) or 1)
        self._gear_settle_s = 0.0
        self._stuck_s = 0.0
        self._teb_blocked_s = 0.0
        self._deadlock_total_s = 0.0
        self._teb_log_t = -99.0
        self._teb_log_key = ""
        self._teb_last: TebResult | None = None
        self._teb_mem_obs: list[tuple[float, StaticBox2D]] = []
        self._last_rev_xy: tuple[float, float] | None = None
        self._same_spot_rev_cnt: int = 0
        self._petal_target_rev_cnt = {}
        self._petal_jam_zones = []
        if not hasattr(self, "_slew_v_ref"):
            self._slew_v_ref = 0.0

    # ------------------------------------------------------------------ 钩子（子类可覆盖）
    def _teb_zone(self) -> StaticBox2D | None:
        return None

    def _teb_corridor_locked(self, obs: FrameObservation) -> bool:
        return False

    def _teb_on_repeated_block(self, obs: FrameObservation, repeat_count: int) -> None:
        return None

    def _is_petal_in_jam(self, obs: FrameObservation, tx: float, ty: float) -> int:
        now_t = float(getattr(obs, "used_time", 0.0) or 0.0)
        zones = [
            (jx, jy, exp)
            for jx, jy, exp in getattr(self, "_petal_jam_zones", [])
            if exp > now_t
        ]
        if hasattr(self, "_petal_jam_zones"):
            self._petal_jam_zones = zones
        if not zones:
            return 0
        ex, ey = float(obs.ego.x), float(obs.ego.y)
        dx, dy = tx - ex, ty - ey
        l2 = dx * dx + dy * dy
        for jx, jy, _ in zones:
            if dist(tx, ty, jx, jy) <= 6.0:
                return 1
            if l2 > 1e-6:
                u = max(0.0, min(1.0, ((jx - ex) * dx + (jy - ey) * dy) / l2))
                if dist(jx, jy, ex + u * dx, ey + u * dy) <= 6.0:
                    return 1
        return 0

    def _petal_flow_da(self, obs: FrameObservation, reg: StaticBox2D, tx: float, ty: float) -> float:
        ego_ang = math.atan2(obs.ego.y - reg.y, obs.ego.x - reg.x)
        tgt_ang = math.atan2(ty - reg.y, tx - reg.x)
        flow_sense = int(getattr(self, "_flow_sense", -1) or -1)
        return ((ego_ang - tgt_ang) if flow_sense <= 0 else (tgt_ang - ego_ang)) % (2.0 * math.pi)

    def _select_next_petal_target(self, obs: FrameObservation, reg: StaticBox2D) -> int | None:
        rev_cnt = getattr(self, "_petal_target_rev_cnt", {})
        snap_xy = getattr(self, "_snap_track_xy", {})
        queue = list(getattr(self, "_closeup_queue", []))
        valid: list[int] = []
        for tid in queue:
            if self._is_target_covered(tid) or tid not in snap_xy or rev_cnt.get(int(tid), 0) >= 2:
                continue
            valid.append(tid)
        if not valid:
            self._closeup_queue = []
            return None

        def _rank(tid: int) -> tuple[int, int, float]:
            tx, ty = snap_xy[tid]
            da = self._petal_flow_da(obs, reg, tx, ty)
            in_jam = self._is_petal_in_jam(obs, tx, ty)
            out_of_sector = 0 if da <= math.radians(115.0) else 1
            return (in_jam, out_of_sector, da)

        best_tid = min(valid, key=_rank)
        valid.remove(best_tid)
        self._closeup_queue = valid
        return best_tid

    def _maybe_preempt_petal_target(self, obs: FrameObservation, reg: StaticBox2D, cur_da_flow: float) -> bool:
        cur_tid = getattr(self, "_active_closeup_id", None)
        if cur_tid is None or getattr(self, "_petal_active", False):
            return False
        if not (math.radians(120.0) < cur_da_flow < math.radians(335.0)):
            return False
        rev_cnt = getattr(self, "_petal_target_rev_cnt", {})
        snap_xy = getattr(self, "_snap_track_xy", {})
        queue = list(getattr(self, "_closeup_queue", []))
        cands: list[tuple[float, int]] = []
        cleaned: list[int] = []
        for tid in queue:
            if self._is_target_covered(tid) or tid not in snap_xy or rev_cnt.get(int(tid), 0) >= 2:
                continue
            cleaned.append(tid)
            tx_q, ty_q = snap_xy[tid]
            da_q = self._petal_flow_da(obs, reg, tx_q, ty_q)
            if da_q <= math.radians(105.0) and self._is_petal_in_jam(obs, tx_q, ty_q) == 0:
                cands.append((da_q, tid))
        self._closeup_queue = cleaned
        if not cands:
            return False
        cands.sort(key=lambda it: it[0])
        q_tid = cands[0][1]
        self._closeup_queue.remove(q_tid)
        self._closeup_queue.append(cur_tid)
        self._closeup_visited.discard(cur_tid)
        self._closeup_visited.add(q_tid)
        self._active_closeup_id = q_tid
        self._hub_cruise_s = 0.0
        self._sector_stall_s = 0.0
        return True

    def _teb_static_base(self) -> list[StaticBox2D]:
        return [*getattr(self, "_snap_static_obs", []), *getattr(self.bridge, "buildings", [])]

    @staticmethod
    def _compact_obs_for_teb(boxes: Sequence[StaticBox2D]) -> list[StaticBox2D]:
        """去重预膨胀：把给点模型 A* 用的 4.4×4.4 / 2.6×2.6 各向同性方框还原为真实物理核，避免与 TEB 自车半径双重叠加封死 5.5m 通道。"""
        out: list[StaticBox2D] = []
        for b in boxes:
            if b.kind == "VIS_CAR" and abs(b.length - b.width) < 0.08 and b.length >= 3.9:
                out.append(StaticBox2D(b.id, b.name, b.kind, b.x, b.y, b.z, b.yaw_rad, 2.65, 2.65))
            elif b.kind == "VIS_HAZARD" and abs(b.length - b.width) < 0.08 and b.length >= 2.0:
                out.append(StaticBox2D(b.id, b.name, b.kind, b.x, b.y, b.z, b.yaw_rad, 1.10, 1.10))
            else:
                out.append(b)
        return out

    def _is_near_active_petal_target(self, obs: FrameObservation) -> bool:
        """判断当前受阻是否处于已发起或近距起跳扇区内的花瓣目标，防止远端内枢环受阻连坐误杀跨区目标。"""
        if getattr(self, "_petal_active", False):
            return True
        active_tid = getattr(self, "_active_closeup_id", None)
        snap_xy = getattr(self, "_snap_track_xy", {})
        if active_tid is None or active_tid not in snap_xy:
            return True
        tx, ty = snap_xy[active_tid]
        d_t = dist(obs.ego.x, obs.ego.y, tx, ty)
        if d_t <= 16.5:
            return True
        reg = self._teb_zone()
        if reg is not None and self._petal_flow_da(obs, reg, tx, ty) <= math.radians(108.0) and d_t <= 22.0:
            return True
        return False

    def _teb_ref(self) -> tuple[Sequence[tuple[float, float]], Sequence[float], int, bool] | None:
        st = getattr(self, "state", "")
        g = lambda n, d=None: getattr(self, n, d)  # noqa: E731
        cand: tuple[Any, Any, Any, bool] | None = None
        if st == "SAFE_APPROACH":
            cand = (g("_entry_path"), g("_entry_s"), g("_entry_hint", 0), False)
        elif st == "PATROL_SWEEP":
            cand = (g("_patrol_path"), g("_patrol_s"), g("_patrol_hint", 0), False)
        elif st in ("DETOUR", "BEZIER_EVADE"):
            cand = (g("_detour_path"), g("_detour_s"), g("_detour_hint", 0), False)
        elif st == "PETAL_CLOSEUP":
            if g("_petal_active", False):
                cand = (g("_petal_path"), g("_petal_s"), g("_petal_hint", 0), False)
            else:
                cand = (g("_sanctuary_path"), g("_sanctuary_s"), g("_sanctuary_hint", 0), True)
        elif st == "EXIT_TO_SAFE_STOP":
            cand = (g("_safe_exit_path"), g("_safe_exit_s"), g("_safe_exit_hint", 0), False)
        if cand is None:
            return None
        path, s_tab, hint, loop = cand
        if not path or not s_tab or len(path) < 2 or len(path) != len(s_tab):
            return None
        return path, s_tab, int(hint or 0), loop

    def _teb_inside_fn(self, obs: FrameObservation) -> Callable[[float, float], float] | None:
        """越界量函数：围栏场地距墙 >=2.5m；开放场地外扩 5.8m。TEB 只禁止「比参考线更往外」，兼容场外出发/接近。"""
        reg = self._teb_zone()
        if reg is None:
            return None
        c, s = math.cos(-reg.yaw_rad), math.sin(-reg.yaw_rad)
        rx, ry = reg.x, reg.y
        pad = -2.5 if self._TEB_FENCED else 5.8
        cap_x = 0.5 * reg.length + pad
        cap_y = 0.5 * reg.width + pad

        def _excess(x: float, y: float) -> float:
            dx, dy = x - rx, y - ry
            return max(abs(dx * c - dy * s) - cap_x, abs(dx * s + dy * c) - cap_y)

        return _excess

    # ------------------------------------------------------------------ 换挡互锁 & 直轮 HOLD
    def _hold(self, obs: FrameObservation | int | None, gear: Any, reason: Any = "", stop_dist: float = 0.0) -> PlanCmd:
        """构造直轮/定姿 HOLD 指令（设置 direct_steer=0.0，彻底根除刹车或等待时 LQR 朝 (0,0) 满舵扭歪车头）。"""
        if isinstance(obs, int):
            # 兼容旧 3 参签名 `_hold(gear, reason, stop_dist)`
            stop_dist = float(reason) if isinstance(reason, (int, float)) else 0.0
            reason = str(gear)
            gear = obs
            obs = None
        if obs is not None and hasattr(obs, "ego"):
            yaw = float(obs.ego.yaw)
            return PlanCmd(
                mode="HOLD",
                target_speed=0.0,
                stop_dist=stop_dist,
                gear=int(gear),
                direct_steer=0.0,
                path_yaw=yaw,
                lookahead=(float(obs.ego.x) + 4.0 * math.cos(yaw), float(obs.ego.y) + 4.0 * math.sin(yaw)),
                reason=str(reason),
            )
        return PlanCmd(mode="HOLD", target_speed=0.0, stop_dist=stop_dist, gear=int(gear), direct_steer=0.0, reason=str(reason))

    def _gear_interlock(self, obs: FrameObservation, cmd: PlanCmd, dt: float) -> PlanCmd:
        """D<->R 切换：先用当前物理挡位刹停到 |v|<=0.06，再零速稳停 settle 秒后才真正切挡。"""
        self._teb_ensure()
        g = getattr(cmd, "gear", 1)
        if g not in (1, 2):
            return cmd
        if g == self._active_gear:
            self._gear_settle_s = 0.0
            return cmd
        tag = self._TEB_TAG
        if abs(float(obs.ego.speed)) > 0.06:
            self._gear_settle_s = 0.0
            return self._hold(obs, self._active_gear, f"{tag}_gear_brake")
        self._gear_settle_s += dt
        hold_s = float(getattr(getattr(self, "s3", None), "gear_settle_hold_s", 0.48) or 0.48)
        if self._gear_settle_s < hold_s:
            return self._hold(obs, self._active_gear, f"{tag}_gear_settle")
        self._active_gear = g
        self._gear_settle_s = 0.0
        return cmd

    # ------------------------------------------------------------------ 障碍物集合与记忆池
    @staticmethod
    def _blocker_box_dims(tag: str) -> tuple[float, float]:
        t = (tag or "").lower()
        if "person" in t:
            return 0.95, 0.95
        if any(k in t for k in ("cone", "barrier", "hazard")):
            return 1.15, 1.15
        if any(k in t for k in ("tri", "moto", "bicycle")):
            return 2.20, 1.45
        if any(k in t for k in ("truck", "bus")):
            return 3.80, 2.30
        return 3.10, 1.95

    def _build_front_blocker_box(self, obs: FrameObservation, blk: tuple[float, float], clr: float, tag: str) -> StaticBox2D:
        """构造贴合真实尺寸的前向障碍框，并将与车头纵向位置钳位在车头正前方外，杜绝 `t=0` 倒扣自车触发死锁。"""
        side_l, side_w = self._blocker_box_dims(tag)
        cy, sy = math.cos(obs.ego.yaw), math.sin(obs.ego.yaw)
        dx, dy = blk[0] - obs.ego.x, blk[1] - obs.ego.y
        lon = dx * cy + dy * sy
        lat = -dx * sy + dy * cy
        lon_target = lon + 0.35 * side_l
        if abs(lat) < 1.95:
            lon_safe = max(lon_target, 2.44 + max(0.28, clr) + 0.5 * side_l)
        else:
            lon_safe = lon_target
        cx = obs.ego.x + cy * lon_safe - sy * lat
        cyy = obs.ego.y + sy * lon_safe + cy * lat
        return StaticBox2D("teb_front", "teb_front", "VIS_CAR", cx, cyy, 0.0, obs.ego.yaw, side_l, side_w)

    def _teb_remember_front_blocker(self, obs: FrameObservation, threats: Sequence[tuple]) -> None:
        self._teb_ensure()
        blk = getattr(self, "_front_blocker_xy", None)
        if blk is None:
            return
        if any(dist(blk[0], blk[1], t[0], t[1]) <= 3.6 for t in threats):
            return
        clr = float(getattr(self, "_front_clr_m", 1.5))
        tag = str(getattr(self, "_front_clr_tag", "") or "")
        box = self._build_front_blocker_box(obs, blk, min(clr, 6.0), tag)
        exp_t = float(obs.used_time) + 28.0
        kept: list[tuple[float, StaticBox2D]] = []
        for ex_t, ex_b in self._teb_mem_obs:
            if ex_t > obs.used_time and dist(ex_b.x, ex_b.y, box.x, box.y) > 2.0:
                kept.append((ex_t, ex_b))
        kept.append((exp_t, box))
        self._teb_mem_obs = kept[-16:]

    def _active_mem_obs(self, obs: FrameObservation) -> list[StaticBox2D]:
        now_t = float(getattr(obs, "used_time", 0.0) or 0.0)
        return [b for exp_t, b in getattr(self, "_teb_mem_obs", []) if exp_t > now_t]

    def _has_rear_sector_npc_threat(self, obs: FrameObservation, threats: Sequence[tuple]) -> bool:
        """仅当移动 NPC 当前或未来 1.5s 处于自车后方/侧后方倒车包络时才阻断倒车，绝不因前向/对侧车道 NPC 误锁死原地！"""
        if not threats:
            return False
        c_y, s_y = math.cos(obs.ego.yaw), math.sin(obs.ego.yaw)
        for item in threats:
            tx, ty = float(item[0]), float(item[1])
            tvx = float(item[2]) if len(item) > 2 else 0.0
            tvy = float(item[3]) if len(item) > 3 else 0.0
            for horizon in (0.0, 1.5):
                dx = (tx + tvx * horizon) - obs.ego.x
                dy = (ty + tvy * horizon) - obs.ego.y
                lon = dx * c_y + dy * s_y
                lat = -dx * s_y + dy * c_y
                in_box = (-7.8 <= lon <= 1.8 and abs(lat) <= 4.0) if horizon == 0.0 else (-7.2 <= lon <= 1.5 and abs(lat) <= 3.6)
                if in_box:
                    return True
        return False

    def _preferred_reverse_steer_side(self, obs: FrameObservation) -> float:
        """选择在倒车时把车头摆向安全场地内侧（背离前向障碍车）的方向：`+1` 车头右摆，`-1` 车头左摆。"""
        zone = self._teb_zone()
        if zone is not None and dist(obs.ego.x, obs.ego.y, zone.x, zone.y) >= 3.2:
            lat_c = -(zone.x - obs.ego.x) * math.sin(obs.ego.yaw) + (zone.y - obs.ego.y) * math.cos(obs.ego.yaw)
            if abs(lat_c) >= 0.6:
                return 1.0 if lat_c < 0.0 else -1.0
        blk = getattr(self, "_front_blocker_xy", None)
        if blk is not None:
            lat_b = -(blk[0] - obs.ego.x) * math.sin(obs.ego.yaw) + (blk[1] - obs.ego.y) * math.cos(obs.ego.yaw)
            return 1.0 if lat_b >= 0.0 else -1.0
        return 0.0

    def _teb_static(self, obs: FrameObservation, threats: Sequence[tuple]) -> list[StaticBox2D]:
        out = self._compact_obs_for_teb(self._teb_static_base())
        # 1) 合并未过期且附近无移动 NPC 的短期静态记忆障碍（避免倒车丢帧后重撞同一静物）
        valid_mem: list[tuple[float, StaticBox2D]] = []
        for exp_t, box in getattr(self, "_teb_mem_obs", []):
            if exp_t <= obs.used_time:
                continue
            valid_mem.append((exp_t, box))
            if not any(dist(box.x, box.y, t[0], t[1]) <= 3.2 for t in threats):
                out.append(box)
        self._teb_mem_obs = valid_mem

        # 2) 实时前向视觉阻挡盒
        blk = getattr(self, "_front_blocker_xy", None)
        clr = float(getattr(self, "_front_clr_m", math.inf))
        if blk is not None and clr < 11.5 and not any(dist(blk[0], blk[1], t[0], t[1]) <= 3.4 for t in threats):
            tag = str(getattr(self, "_front_clr_tag", "") or "")
            out.append(self._build_front_blocker_box(obs, blk, clr, tag))
        return out

    # ------------------------------------------------------------------ 倒车脱困
    def _teb_try_reverse(
        self, obs: FrameObservation, threats: Sequence[tuple], frame_id: int, why: str, *, urgent: bool, max_len: float | None = None
    ) -> bool:
        self._teb_ensure()
        st_rev_obs = self._compact_obs_for_teb(self._teb_static_base())
        blk = getattr(self, "_front_blocker_xy", None)
        clr = float(getattr(self, "_front_clr_m", math.inf))
        if blk is not None and clr < 4.5 and not any(dist(blk[0], blk[1], t[0], t[1]) <= 3.4 for t in threats):
            st_rev_obs.append(self._build_front_blocker_box(obs, blk, clr, str(getattr(self, "_front_clr_tag", "") or "")))

        pref_side = self._preferred_reverse_steer_side(obs)
        L, steer_side = self.teb.plan_reverse_escape(
            obs.ego.x,
            obs.ego.y,
            obs.ego.yaw,
            prefer_steer_side=pref_side,
            static_obs=st_rev_obs,
            moving_npcs=threats,
            now_t=obs.used_time,
            now_frame=frame_id,
            flow_fn=self.traffic_map.dominant_flow_at,
            inside_fn=self._teb_inside_fn(obs),
            risk_fn=self.traffic_map.traffic_risk_at,
        )
        st = getattr(self, "state", "PATROL_SWEEP")
        eff_max = min(max_len, 3.0) if max_len is not None else 3.0
        L = min(L, eff_max)
        rear_clr = float(getattr(self, "_rear_clr_m", math.inf))
        if math.isfinite(rear_clr):
            L = min(L, max(0.0, rear_clr - 1.15))
        rear_npc_busy = self._has_rear_sector_npc_threat(obs, threats)
        if (not urgent) and (not rear_npc_busy) and L < 0.85 and rear_clr >= 2.2:
            # 兜底：后方无来车且后方净空充足，严禁因边界盒边缘卡死原地！
            L = min(2.2, max(0.0, rear_clr - 1.15))
            steer_side = 0.0

        far_from_all_npcs = all(dist(obs.ego.x, obs.ego.y, float(t[0]), float(t[1])) >= 8.2 for t in threats)
        bypass_heatmap = (
            urgent
            or getattr(self, "_deadlock_total_s", 0.0) >= 1.8
            or getattr(self, "_same_spot_rev_cnt", 0) >= 1
            or ((not rear_npc_busy) and far_from_all_npcs)
        )
        if (not bypass_heatmap) and getattr(self.traffic_map, "has_dynamic_traffic", False) and L >= 0.85:
            kap = float(getattr(self.teb.p, "reverse_kappa", 0.22)) * steer_side
            if abs(kap) < 1e-6:
                end_x = obs.ego.x - L * math.cos(obs.ego.yaw)
                end_y = obs.ego.y - L * math.sin(obs.ego.yaw)
            else:
                h_end = obs.ego.yaw - kap * L
                end_x = obs.ego.x + (math.sin(h_end) - math.sin(obs.ego.yaw)) / kap
                end_y = obs.ego.y - (math.cos(h_end) - math.cos(obs.ego.yaw)) / kap
            if self.traffic_map.traffic_risk_at(end_x, end_y) >= 0.82:
                return False
        if L < 0.85:
            return False

        self._teb_remember_front_blocker(obs, threats)
        if self._last_rev_xy is not None and dist(obs.ego.x, obs.ego.y, self._last_rev_xy[0], self._last_rev_xy[1]) <= 5.4:
            self._same_spot_rev_cnt += 1
        else:
            self._same_spot_rev_cnt = 1
            self._last_rev_xy = (obs.ego.x, obs.ego.y)
        eff_repeat = self._same_spot_rev_cnt
        if st == "PETAL_CLOSEUP":
            active_tid = getattr(self, "_active_closeup_id", None)
            if active_tid is not None and self._is_near_active_petal_target(obs):
                cnt_t = self._petal_target_rev_cnt.get(int(active_tid), 0) + 1
                self._petal_target_rev_cnt[int(active_tid)] = cnt_t
                eff_repeat = max(eff_repeat, cnt_t)
        if eff_repeat >= 2:
            self._petal_jam_zones = [
                (jx, jy, exp) for jx, jy, exp in self._petal_jam_zones if exp > obs.used_time
            ]
            self._petal_jam_zones.append((obs.ego.x, obs.ego.y, float(obs.used_time) + 24.0))
        self._teb_on_repeated_block(obs, eff_repeat)

        self._recover_return_state = st if st in ("PETAL_CLOSEUP", "SAFE_APPROACH", "EXIT_TO_SAFE_STOP") else "PATROL_SWEEP"
        self._recover_s = 0.0
        self._recover_start_xy = (obs.ego.x, obs.ego.y)
        self._recover_steer_side = float(steer_side)
        self._recover_target_back_m = L
        self._petal_active = False
        self._teb_blocked_s = 0.0
        self._deadlock_total_s = min(getattr(self, "_deadlock_total_s", 0.0), 1.5) if self._same_spot_rev_cnt >= 2 else 0.0
        self._stuck_s = 0.0
        self.state = "RECOVER_BACK"
        kind_s = "带转向脱困倒车" if abs(steer_side) > 0.1 else "直线倒车"
        print(f"[{self._TEB_TAG.upper()} TEB-REVERSE] {why} -> 时空校验安全的{kind_s} {L:.1f}m", flush=True)
        return True

    # ------------------------------------------------------------------ 主守护
    def _teb_guarded_cmd(self, obs: FrameObservation, cmd: PlanCmd, dt: float, frame_id: int) -> PlanCmd:
        self._teb_ensure()
        tag = self._TEB_TAG
        if getattr(self, "_post_recover_grace_s", 0.0) > 0.0:
            self._post_recover_grace_s = max(0.0, self._post_recover_grace_s - dt)
        if cmd.mode != "TRACK" or getattr(cmd, "gear", 1) == 2:
            self._stuck_s = 0.0
            self._slew_v_ref = 0.0
            return cmd

        threats = extract_all_moving_threats(
            self.tracker, getattr(self, "_snap_moving_npcs", []), frame_id, obs.used_time, lock=getattr(self, "_tracker_lock", None)
        )
        v_des = max(0.0, float(cmd.target_speed))
        ref = self._teb_ref()
        res: TebResult | None = None
        corridor_locked = bool(self._teb_corridor_locked(obs))
        if ref is not None and v_des >= 0.05:
            path, s_tab, hint, loop = ref
            try:
                res = self.teb.plan(
                    obs.ego.x,
                    obs.ego.y,
                    obs.ego.yaw,
                    obs.ego.speed if self._active_gear == 1 else 0.0,
                    path,
                    s_tab,
                    hint,
                    v_des,
                    loop=loop,
                    static_obs=self._teb_static(obs, threats),
                    moving_npcs=threats,
                    now_t=obs.used_time,
                    now_frame=frame_id,
                    inside_fn=self._teb_inside_fn(obs),
                    flow_fn=self.traffic_map.dominant_flow_at,
                    risk_fn=self.traffic_map.traffic_risk_at,
                    allow_reverse=(not corridor_locked),
                    lat_targets_override=((0.0,) if corridor_locked else None),
                )
            except Exception as exc:  # 规划异常绝不能让整车失控：退回原跟踪指令 + 视觉兜底
                if obs.used_time - self._teb_log_t > 3.0:
                    print(f"[{tag.upper()} TEB-ERR] {exc!r} -> 退回参考线跟踪+视觉兜底", flush=True)
                    self._teb_log_t = obs.used_time
                res = None

        out = cmd
        if res is not None:
            self._teb_last = res
            if res.mode == "reverse":
                if (not corridor_locked) and self._teb_try_reverse(
                    obs, threats, frame_id, "NPC 逼近且原地停车也会被撞", urgent=True, max_len=res.reverse_len
                ):
                    return self._hold(obs, self._active_gear, f"{tag}_teb_rev_req")
                out = self._hold(obs, 1, f"{tag}_teb_brace")
            elif res.mode == "stop" or (res.mode == "emergency" and math.isfinite(res.stop_dist)):
                if res.stop_dist <= 0.45 or (obs.ego.speed < 0.15 and res.stop_dist <= 1.0):
                    out = self._hold(obs, 1, f"{tag}_teb_wait(dy={res.min_dyn_gap:.1f})")
                else:
                    s_l = cumulative_arc_lengths(res.path)
                    out, _, _ = self.bridge.track_polyline_cmd(
                        obs, res.path, s_l, 0, target_speed=max(0.3, res.v_cmd), loop=False, stop_at_end=True, reason=f"{tag}_teb_yield"
                    )
            else:
                if abs(res.lat_target) < 0.12:
                    # 无需横向绕障：严格保留原生参考线预瞄几何与曲率，仅同步 TEB 时空安全车速上限
                    out = cmd
                    if res.v_cmd < out.target_speed:
                        out.target_speed = res.v_cmd
                        if res.v_cmd < 0.88 * v_des:
                            out.reason = f"{tag}_teb_slow(v={res.v_cmd:.1f})"
                else:
                    s_l = cumulative_arc_lengths(res.path)
                    rs = f"{tag}_teb({res.label},v={res.v_cmd:.1f})"
                    # 绕行时让底层跟踪器按 TEB 规划的闪避横向加速度限速，保证「规划时刻 = 执行时刻」
                    cfg_b = getattr(self.bridge, "vla_cfg", None)
                    old_alat = getattr(cfg_b, "turn_a_lat_patrol_mps2", None)
                    if cfg_b is not None and old_alat is not None:
                        cfg_b.turn_a_lat_patrol_mps2 = max(float(old_alat), self.teb.p.a_lat_evasive)
                    try:
                        out, _, _ = self.bridge.track_polyline_cmd(
                            obs, res.path, s_l, 0, target_speed=res.v_cmd, loop=False, stop_at_end=False, reason=rs
                        )
                    finally:
                        if cfg_b is not None and old_alat is not None:
                            cfg_b.turn_a_lat_patrol_mps2 = old_alat
            key = f"{res.mode}:{res.label}"
            if key != self._teb_log_key and (res.mode != "track" or abs(res.lat_target) >= 1.4) and obs.used_time - self._teb_log_t >= 1.0:
                print(
                    f"[{tag.upper()} TEB] t={obs.used_time:.1f}s mode={res.mode} {res.label} v={res.v_cmd:.2f} "
                    f"dyn_gap={res.min_dyn_gap:.1f} st_gap={res.min_static_gap:.1f} 可行={res.n_feasible} npc={len(threats)}",
                    flush=True,
                )
                self._teb_log_t = obs.used_time
            self._teb_log_key = key

        # 视觉近距硬兜底（TEB 正在执行的验证级横向大绕行允许低速滑过 >1.02m 侧前隙，避免刚拐头就被直尺门限硬刹死）
        clr = float(getattr(self, "_front_clr_m", math.inf))
        if out.mode == "TRACK":
            swerving = res is not None and abs(res.lat_target) >= 1.4
            safe_swerve_escape = (
                swerving
                and res is not None
                and res.min_static_gap >= 0.28
                and (getattr(self, "_post_recover_grace_s", 0.0) > 0.0 or clr > 1.15)
            )
            stop_clr_thr = 1.02 if safe_swerve_escape else 1.50
            if clr <= stop_clr_thr:
                out = self._hold(obs, 1, f"{tag}_vis_stop({clr:.1f}m)")
            elif safe_swerve_escape and clr <= 1.65:
                if 0.95 < out.target_speed:
                    out.target_speed = 0.95
                    out.reason = f"{tag}_vis_swerve({clr:.1f}m)"
            elif clr < 7.5 and not swerving:
                cap = math.sqrt(2.0 * 0.8 * max(0.0, clr - 1.45))
                if cap < out.target_speed:
                    out.target_speed = cap
                    out.reason = f"{tag}_vis_yield({clr:.1f}m)"

        rear_npc_busy = self._has_rear_sector_npc_threat(obs, threats)
        # 静态死锁：仅当真实有移动 NPC 处于自车后方倒车扇区时才延缓倒车，绝不再因前侧绕圈 NPC 把 _deadlock_total_s 清零导致 66s 冻死！
        blocked = (res is not None and res.blocked_forward_motion and res.mode in ("stop", "emergency")) or (
            out.mode == "HOLD" and clr <= 1.55
        )
        static_hold = blocked or (
            out.mode == "HOLD"
            and obs.ego.speed < 0.18
            and (res is None or res.blocked_forward_motion or (not math.isfinite(res.min_dyn_gap)) or res.min_dyn_gap >= 7.5)
        )
        self._teb_blocked_s = (self._teb_blocked_s + dt) if blocked else max(0.0, self._teb_blocked_s - 0.5 * dt)
        if static_hold and (not corridor_locked):
            self._deadlock_total_s = getattr(self, "_deadlock_total_s", 0.0) + dt
        elif out.mode == "TRACK" and obs.ego.speed >= 0.35:
            self._deadlock_total_s = 0.0
        else:
            self._deadlock_total_s = max(0.0, getattr(self, "_deadlock_total_s", 0.0) - 0.35 * dt)

        rev_wait_thr = 0.90 if clr <= 1.0 else 1.35
        if self._teb_blocked_s >= rev_wait_thr and (not rear_npc_busy) and (not corridor_locked):
            if self._teb_try_reverse(obs, threats, frame_id, "静态障碍死锁", urgent=False):
                return self._hold(obs, self._active_gear, f"{tag}_teb_rev_req")
            self._teb_blocked_s = max(0.0, rev_wait_thr - 0.55)

        if getattr(self, "_deadlock_total_s", 0.0) >= 4.0 and (not corridor_locked):
            self._deadlock_total_s = 0.0
            self._teb_blocked_s = 0.0
            self._teb_remember_front_blocker(obs, threats)
            self._petal_jam_zones = [
                (jx, jy, exp) for jx, jy, exp in getattr(self, "_petal_jam_zones", []) if exp > obs.used_time
            ]
            self._petal_jam_zones.append((obs.ego.x, obs.ego.y, float(obs.used_time) + 25.0))
            self._teb_on_repeated_block(obs, max(2, getattr(self, "_same_spot_rev_cnt", 0) + 1))
            if getattr(self, "state", "") in ("PATROL_SWEEP", "PETAL_CLOSEUP") and hasattr(self, "_rebuild_cw_sanctuary_ring"):
                self._rebuild_cw_sanctuary_ring(obs, extra_laps=1.10)
            self.teb.reset()
            if (not rear_npc_busy) and float(getattr(self, "_rear_clr_m", math.inf)) >= 1.95:
                if self._teb_try_reverse(obs, threats, frame_id, "死锁破冰强退", urgent=True, max_len=2.4):
                    print(f"[{tag.upper()} TEB-UNJAM] 静态死锁 >=4.0s -> 记入避障记忆并执行带转向强退脱困", flush=True)
                    return self._hold(obs, self._active_gear, f"{tag}_teb_unjam")
            print(
                f"[{tag.upper()} TEB-UNJAM] 静态死锁 >=4.0s 无法倒车 -> 记入避障记忆并重规划跳点脱困",
                flush=True,
            )
            return self._hold(obs, self._active_gear, f"{tag}_teb_unjam")

        # 物理卡滞：持续下发前进车速但车速≈0（被水马/车身卡住）3s -> 倒车脱困
        if out.mode == "TRACK" and out.target_speed >= 0.35 and obs.ego.speed < 0.05 and self._active_gear == 1:
            self._stuck_s += dt
        else:
            self._stuck_s = max(0.0, self._stuck_s - 2.0 * dt)
        if self._stuck_s >= 3.0:
            self._stuck_s = 0.0
            if self._teb_try_reverse(obs, threats, frame_id, "物理卡滞(持续给油车速为 0)", urgent=False):
                return self._hold(obs, self._active_gear, f"{tag}_teb_rev_req")

        # 三次 S 曲线目标车速斜率整形
        if out.mode == "TRACK":
            s3 = getattr(self, "s3", None)
            self._slew_v_ref = scurve_slew_speed(
                self._slew_v_ref,
                out.target_speed,
                dt,
                max_up_mps2=float(getattr(s3, "speed_slew_up_mps2", 1.05) or 1.05),
                max_down_mps2=float(getattr(s3, "speed_slew_down_mps2", 1.45) or 1.45),
            )
            # 只限制加速方向的阶跃；减速（让行/停车）立即生效，绝不拖延安全减速
            if out.target_speed > self._slew_v_ref:
                out.target_speed = self._slew_v_ref
            else:
                self._slew_v_ref = out.target_speed
        else:
            self._slew_v_ref = 0.0
        return out


__all__ = ["TebGuardMixin"]
