"""27 个场景元素统一自动路由入口（支持 L1基础 / L2进阶 / L3高阶 一键切换与单模块独立升级）。

常用运行命令：
  1. 默认按 `tuning_panel.py` 里的 ALGO_LEVEL 运行（自动识别场景名，兼容单题与 5 道连续场景）：
     python3 -m scenarios_27_tiered.main
  2. 命令行一键指定算法阶梯（1=基础易懂 / 2=进阶稳健 / 3=决赛高阶）：
     python3 -m scenarios_27_tiered.main --level 1
     python3 -m scenarios_27_tiered.main --level 2
     python3 -m scenarios_27_tiered.main --level 3
  3. 教学演示：全局 L1，但只把转向升级到 L2：
     python3 -m scenarios_27_tiered.main --level 1 --steer L2
  4. 强制指定某题 + 开启鸟瞰可视化窗口：
     python3 -m scenarios_27_tiered.main --scene 21 --level 3 --bev
  5. 查看全部 27 题满分清单：
     python3 -m scenarios_27_tiered.main --list
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace as dc_replace
import math
import os
import sys
import time
import traceback
from datetime import datetime

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scenarios_27_tiered.common.base_scenario import AutoDiagnoser, BaseScenario, sim_dt
from scenarios_27_tiered.common.bev_viewer import OptionalBEVViewer
from scenarios_27_tiered.common.controller import TieredController
from scenarios_27_tiered.common.geometry import clamp, wrap_pi
from scenarios_27_tiered.common.map_topology import MapTopology
from scenarios_27_tiered.common.perception import StructuredPerception
from scenarios_27_tiered.config import TieredConfig, make_config
from scenarios_27_tiered.s01_straight import Scenario01Straight
from scenarios_27_tiered.s02_stop import Scenario02Stop
from scenarios_27_tiered.s03_follow import Scenario03Follow
from scenarios_27_tiered.s04_emergency_stop import Scenario04EmergencyStop
from scenarios_27_tiered.s05_right_angle_turn import Scenario05RightAngleTurn
from scenarios_27_tiered.s06_u_turn import Scenario06UTurn
from scenarios_27_tiered.s07_s_curve import Scenario07SCurve
from scenarios_27_tiered.s08_loop_turn import Scenario08LoopTurn
from scenarios_27_tiered.s09_speed_limit import Scenario09SpeedLimit
from scenarios_27_tiered.s10_ramp import Scenario10Ramp
from scenarios_27_tiered.s11_lane_change import Scenario11LaneChange
from scenarios_27_tiered.s12_service_road import Scenario12ServiceRoad
from scenarios_27_tiered.s13_roundabout import Scenario13Roundabout
from scenarios_27_tiered.s14_left_overtake import Scenario14LeftOvertake
from scenarios_27_tiered.s15_complex_overtake import Scenario15ComplexOvertake
from scenarios_27_tiered.s16_slope_park import Scenario16SlopePark
from scenarios_27_tiered.s17_t_junction import Scenario17TJunction
from scenarios_27_tiered.s18_crossroad import Scenario18Crossroad
from scenarios_27_tiered.s19_unprotected_left import Scenario19UnprotectedLeft
from scenarios_27_tiered.s20_pedestrian_right import Scenario20PedestrianRight
from scenarios_27_tiered.s21_perpendicular_parking import Scenario21PerpendicularParking
from scenarios_27_tiered.s22_parallel_parking import Scenario22ParallelParking
from scenarios_27_tiered.s23_angled_parking import Scenario23AngledParking
from scenarios_27_tiered.s24_slope_parking import Scenario24SlopeParking
from scenarios_27_tiered.s25_green_gridlock import Scenario25GreenGridlock
from scenarios_27_tiered.s26_merge_in import Scenario26MergeIn
from scenarios_27_tiered.s27_cut_out import Scenario27CutOut

ALL_SCENARIO_CLASSES: list[type[BaseScenario]] = [
    Scenario01Straight, Scenario02Stop, Scenario03Follow, Scenario04EmergencyStop,
    Scenario05RightAngleTurn, Scenario06UTurn, Scenario07SCurve, Scenario08LoopTurn,
    Scenario09SpeedLimit, Scenario10Ramp, Scenario11LaneChange, Scenario12ServiceRoad,
    Scenario13Roundabout, Scenario14LeftOvertake, Scenario15ComplexOvertake, Scenario16SlopePark,
    Scenario17TJunction, Scenario18Crossroad, Scenario19UnprotectedLeft, Scenario20PedestrianRight,
    Scenario21PerpendicularParking, Scenario22ParallelParking, Scenario23AngledParking, Scenario24SlopeParking,
    Scenario25GreenGridlock, Scenario26MergeIn, Scenario27CutOut,
]

SCENARIO_BY_ID: dict[str, type[BaseScenario]] = {cls.SCENARIO_ID: cls for cls in ALL_SCENARIO_CLASSES}

_ORDERED_MATCH_RULES: list[tuple[tuple[str, ...], type[BaseScenario]]] = [
    (("紧急停止",), Scenario04EmergencyStop),
    (("上下坡", "坡道驻车"), Scenario16SlopePark),
    (("斜坡泊车",), Scenario24SlopeParking),
    (("垂直车道泊车", "垂直泊车"), Scenario21PerpendicularParking),
    (("平行车道泊车", "平行泊车"), Scenario22ParallelParking),
    (("异形车道泊车", "异形泊车"), Scenario23AngledParking),
    (("复杂路况超车", "复杂超车"), Scenario15ComplexOvertake),
    (("左侧车道超车", "左侧超车"), Scenario14LeftOvertake),
    (("无保护左转",), Scenario19UnprotectedLeft),
    (("有行人右转", "行人右转"), Scenario20PedestrianRight),
    (("绿灯禁行",), Scenario25GreenGridlock),
    (("丁字路口",), Scenario17TJunction),
    (("十字路口",), Scenario18Crossroad),
    (("辅路",), Scenario12ServiceRoad),
    (("环岛",), Scenario13Roundabout),
    (("匝道",), Scenario10Ramp),
    (("限速",), Scenario09SpeedLimit),
    (("环形转弯", "连续环形转弯", "环形弯"), Scenario08LoopTurn),
    (("连续转弯", "连续弯"), Scenario07SCurve),
    (("U型弯", "U 型弯", "掉头"), Scenario06UTurn),
    (("直角转弯", "直角弯"), Scenario05RightAngleTurn),
    (("汇入",), Scenario26MergeIn),
    (("切出",), Scenario27CutOut),
    (("变道",), Scenario11LaneChange),
    (("车辆停止", "停止"), Scenario02Stop),
    (("车辆跟随", "跟随"), Scenario03Follow),
    (("车辆直行", "直行"), Scenario01Straight),
]


def resolve_scenario_class(sub_scene_name: str, forced_id: str | None = None) -> type[BaseScenario]:
    if forced_id:
        norm_id = forced_id.strip().zfill(2)
        if norm_id in SCENARIO_BY_ID:
            return SCENARIO_BY_ID[norm_id]
    name = (sub_scene_name or "").strip()
    for keys, cls in _ORDERED_MATCH_RULES:
        if any(k in name for k in keys):
            return cls
    if len(name) >= 2 and name[:2].isdigit() and name[:2] in SCENARIO_BY_ID:
        return SCENARIO_BY_ID[name[:2]]
    return Scenario01Straight


class TieredDispatcher:
    """支持单题与 5 道连续场景无缝切关的阶梯算法总调度器。"""

    def __init__(self, static_data, cfg: TieredConfig | None = None, forced_id: str | None = None) -> None:
        base_cfg = cfg or make_config()
        self.forced_id = forced_id
        self.topology = MapTopology(static_data)
        self.is_continuous: bool = len(self.topology.route_pts) >= 700
        if self.is_continuous and base_cfg.profile != "sprint":
            # 连续场景总路线远超 560m（单题均 <450m），自动启用高效巡航与过弯提速包络以赢取正时间附加分，
            # 同时严守 |a|<=5 与不超速(<60km/h) 红线，且完全不影响 27 道单一场景验证表现。
            # L1 无 Stanley 与曲率前馈，过弯横向加速度需采用保守倍率，避免连续 S 弯高速外漂压线；L2/L3 保持高阶弯速。
            ov = {k: dict(v) for k, v in base_cfg.scene_overrides.items()}
            is_l1_steer = base_cfg.steer_level == "L1" or base_cfg.curve_level == "L1"
            cont_boost = (
                {#各场景的最大速度
                    "01": {"max_speed": 14.0},
                    "03": {"max_speed": 13.0},
                    "05": {"max_speed": 12.5, "a_lat_override": 1.45},
                    "06": {"max_speed": 13.2, "a_lat_override": 1.85},
                    "07": {"max_speed": 13.5, "a_lat_override": 1.85},
                    "08": {"max_speed": 13.0, "a_lat_override": 1.80},
                    "10": {"max_speed": 13.0, "a_lat_override": 1.85},
                    "11": {"max_speed": 12.5},
                    "12": {"max_speed": 12.2, "a_lat_override": 1.75},
                    "13": {"max_speed": 11.5, "a_lat_override": 1.65},
                    "14": {"max_speed": 13.2},
                    "15": {"max_speed": 13.2},
                    "17": {"max_speed": 12.5, "a_lat_override": 1.70},
                    "18": {"max_speed": 12.5, "a_lat_override": 1.70},
                    "25": {"max_speed": 12.8},
                    "26": {"max_speed": 13.0},
                    "27": {"max_speed": 13.0, "a_lat_override": 1.80},
                }
                if is_l1_steer
                else {
                    "01": {"max_speed": 15.5},
                    "03": {"max_speed": 14.8},
                    "05": {"max_speed": 14.0, "a_lat_override": 2.65},
                    "06": {"max_speed": 14.8, "a_lat_override": 3.10},
                    "07": {"max_speed": 15.2, "a_lat_override": 3.35},
                    "08": {"max_speed": 14.8, "a_lat_override": 3.20},
                    "10": {"max_speed": 14.8, "a_lat_override": 3.15},
                    "11": {"max_speed": 14.6},
                    "12": {"max_speed": 15.0, "a_lat_override": 3.25},
                    "13": {"max_speed": 14.2, "a_lat_override": 3.05},
                    "14": {"max_speed": 15.2},
                    "15": {"max_speed": 15.2},
                    "17": {"max_speed": 14.8, "a_lat_override": 3.00},
                    "18": {"max_speed": 15.2, "a_lat_override": 3.05},
                    "25": {"max_speed": 12.8},
                    "26": {"max_speed": 14.6},
                    "27": {"max_speed": 14.6, "a_lat_override": 2.95},
                }
            )
            for sid, patch in cont_boost.items():
                ov.setdefault(sid, {}).update(patch)
            base_cfg = dc_replace(
                base_cfg,
                cruise_speed=max(base_cfg.cruise_speed, 13.8 if is_l1_steer else 15.4),
                a_lat_max=max(base_cfg.a_lat_max, 1.85 if is_l1_steer else 3.25),
                max_accel=max(base_cfg.max_accel, 2.25 if is_l1_steer else 2.55),
                comfort_decel=max(base_cfg.comfort_decel, 2.75 if is_l1_steer else 2.80),
                total_acc_budget=4.30,
                scene_overrides=ov,
            )
            print(
                f"[连续场景提速档] 检测到长路线(n={len(self.topology.route_pts)})，自动启用巡航={base_cfg.cruise_speed:.1f}m/s 弯道a_lat={base_cfg.a_lat_max:.2f}",
                flush=True,
            )
        self.cfg = base_cfg
        self.perception = StructuredPerception(self.topology, self.cfg)
        self.controller = TieredController(self.cfg)
        self._instances: dict[str, BaseScenario] = {
            cls.SCENARIO_ID: cls(self.topology, self.cfg) for cls in ALL_SCENARIO_CLASSES
        }
        self.active_scenario: BaseScenario = self._instances["01"]
        self._prev_scene_name: str = ""
        self._prev_used_time: float = -1.0

    def step_frame(self, msg, dt: float, metacar_mod=None):
        cur_name = str(getattr(msg.scene_status, "sub_scene_name", "") or "")
        cur_used = float(getattr(msg.scene_status, "used_time", 0.0))

        target_cls = resolve_scenario_class(cur_name, self.forced_id)
        switched = (self._prev_scene_name != "" and cur_name != self._prev_scene_name) or (
            target_cls.SCENARIO_ID != self.active_scenario.SCENARIO_ID
        )
        # 连续场景切关时平台会把 used_time 清零，只有同一子场景内时间倒退才视为重开
        restarted = (not switched) and self._prev_used_time >= 0.0 and (cur_used + 0.5 < self._prev_used_time)

        if restarted:
            self.perception.soft_reset()
            self.controller.soft_reset()
            self.active_scenario = self._instances[target_cls.SCENARIO_ID]
            self.active_scenario.reset()
        elif switched:
            if self._prev_scene_name == "":
                self.perception.reset()
                self.controller.reset()
            else:
                print(
                    f"[连续切关] t={cur_used:.1f}s | {self._prev_scene_name} -> {cur_name} => 匹配=[{target_cls.SCENARIO_ID} {target_cls.SCENARIO_NAME}]",
                    flush=True,
                )
                self.perception.soft_reset()
                self.controller.soft_reset()
            self.active_scenario = self._instances[target_cls.SCENARIO_ID]
            self.active_scenario.reset()

        self._prev_scene_name = cur_name
        self._prev_used_time = cur_used

        obs = self.perception.update(msg, dt)
        # 接入 SceneStaticData.sub_scenes 连续场景跨关预减速：若下一关是急停/限速/泊车/急弯，在跨过当前检查点前平滑预降速
        self.active_scenario.next_sub_scene_cap = self._compute_next_sub_scene_cap(cur_name, obs)
        cmd = self.active_scenario.step(msg, obs)
        vc = self.controller.compute(obs, cmd, dt, metacar_mod=metacar_mod)
        return obs, cmd, vc

    def _compute_next_sub_scene_cap(self, cur_name: str, obs) -> tuple[tuple[float, float], float] | None:
        subs = self.topology.sub_scenes
        if not subs or self.cfg.algo_level < 3:
            return None
        entry_caps = {
            "02": 7.5, "04": 7.8, "05": 6.5, "09": 4.5, "13": 7.8,
            "16": 6.0, "19": 7.2, "20": 6.5, "21": 4.5, "22": 4.5, "23": 4.5, "24": 3.5,
        }
        for idx, rec in enumerate(subs[:-1]):
            if cur_name and rec.name == cur_name:
                nxt = subs[idx + 1]
                nxt_cls = resolve_scenario_class(nxt.name, None)
                cap_v = entry_caps.get(nxt_cls.SCENARIO_ID)
                anchor = nxt.start_point or rec.end_point or obs.end_point
                if cap_v is not None and anchor is not None:
                    return anchor, cap_v
                break
        return None


# 兼容别名（与旧版 benchmark 脚本接口一致）
Scenario27Dispatcher = TieredDispatcher


def print_registry_table() -> None:
    total_base = sum(c.MAX_BASE_SCORE for c in ALL_SCENARIO_CLASSES)
    total_max = total_base + 10 * len(ALL_SCENARIO_CLASSES)
    print("=" * 76)
    print(f"{'编号':<6}{'场景元素名称':<18}{'基础满分':<10}{'含平顺加分':<12}{'独立运行脚本'}")
    print("-" * 76)
    for cls in ALL_SCENARIO_CLASSES:
        mod_file = cls.__module__.split(".")[-1] + ".py"
        print(f"{cls.SCENARIO_ID:<8}{cls.SCENARIO_NAME:<16}{cls.MAX_BASE_SCORE:<12}{cls.MAX_BASE_SCORE + 10:<12}{mod_file}")
    print("-" * 76)
    print(f"合计：{len(ALL_SCENARIO_CLASSES)} 题 | 基础总分 = {total_base} 分 | 最高理论满分 = {total_max} 分")
    print("=" * 76)


def main() -> int:
    parser = argparse.ArgumentParser(description="27 场景阶梯教学与决赛易调参主程序")
    parser.add_argument("--level", type=int, choices=[1, 2, 3], default=None, help="算法等级：1=基础易懂 / 2=进阶稳健 / 3=决赛高阶")
    parser.add_argument("--steer", type=str, default="", help="单独指定转向模块等级：L1/L2/L3")
    parser.add_argument("--speed", type=str, default="", help="单独指定控速模块等级：L1/L2/L3")
    parser.add_argument("--curve", type=str, default="", help="单独指定弯速模块等级：L1/L2/L3")
    parser.add_argument("--lc", type=str, default="", help="单独指定换道模块等级：L1/L2/L3")
    parser.add_argument("--park", type=str, default="", help="单独指定泊车模块等级：L1/L2/L3")
    parser.add_argument("--scene", type=str, default=None, help="强制指定场景编号 01~27（不填则自动识别）")
    parser.add_argument("--profile", choices=["max_score", "sprint"], default=None, help="max_score(默认满分档) / sprint(竞速档)")
    parser.add_argument("--bev", action="store_true", help="开启本地鸟瞰调试窗口")
    parser.add_argument("--list", action="store_true", help="打印全部 27 题清单并退出")
    args = parser.parse_args()

    if args.list:
        print_registry_table()
        return 0

    try:
        import metacar  # pyright: ignore[reportMissingImports]
    except ImportError as exc:
        raise RuntimeError(
            "未找到 MetaCar 平台 SDK（metacar 模块）。若要本地无平台自检，请运行：\n"
            "  python3 scenarios_27_tiered/tests/verify_all_levels.py"
        ) from exc

    cfg = make_config(
        level=args.level,
        profile=args.profile,
        module_levels={"steer": args.steer, "speed": args.speed, "curve": args.curve, "lane_change": args.lc, "parking": args.park},
    )
    if args.bev:
        cfg.enable_bev = True

    os.makedirs(cfg.log_dir, exist_ok=True)
    csv_path = os.path.join(cfg.log_dir, f"tiered_L{cfg.algo_level}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    print(f"[MAIN] 等待训练/比赛平台连接 | 算法={cfg.summary_tag()} | 档位={cfg.profile} | 场景={args.scene or '自动识别'}")

    api = metacar.SceneAPI()
    api.connect()
    static = api.get_scene_static_data()

    dispatcher = TieredDispatcher(static, cfg=cfg, forced_id=args.scene)
    viewer = OptionalBEVViewer(enabled=cfg.enable_bev)
    diag = AutoDiagnoser(args.scene or "自动调度")

    prev_t = time.perf_counter()
    prev_used = -1.0
    calibrated = False
    vel_checked = False
    start_xy: tuple[float, float] | None = None
    frame_id = 0
    last_light_sig: tuple[str, int, int, int] | None = None
    light_log_count = 0
    stall_timer = 0.0
    stall_log_count = 0

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "frame", "used_t", "dt_ms", "sub_scene", "active_id", "x", "y", "yaw_deg",
                "ori_x", "ori_y", "pitch", "v_mps", "acc_lon", "acc_raw", "lat_err",
                "mode", "v_target", "thr", "brk", "steer", "gear", "thr_scale", "rear_off", "reason", "end_dist",
            ]
        )
        try:
            for msg, _frames in api.main_loop():
                now = time.perf_counter()
                dt = sim_dt(msg, now, prev_t, prev_used)
                prev_t = now
                prev_used = float(getattr(msg.scene_status, "used_time", prev_used))
                frame_id += 1
                try:
                    obs, cmd, vc = dispatcher.step_frame(msg, dt, metacar_mod=metacar)
                    api.set_vehicle_control(vc)
                    diag.record(obs, cmd, lon_state=dispatcher.controller.lon_state)

                    # 【平台航向自检】车移动 >=2.0m 后，用「真实世界位移方向 atan2(dy, dx)」反证 ori_z 标定是否正确
                    # （不用 vel_x/vel_y，因部分平台 vel_x 为车体前向速度而非世界坐标 X 分量）。
                    if start_xy is None:
                        start_xy = (obs.ego.x, obs.ego.y)
                    if not vel_checked and math.hypot(obs.ego.x - start_xy[0], obs.ego.y - start_xy[1]) >= 2.0:
                        vd_deg = math.degrees(math.atan2(obs.ego.y - start_xy[1], obs.ego.x - start_xy[0]))
                        hd_deg = math.degrees(obs.ego.yaw)
                        gap_deg = math.degrees(wrap_pi(obs.ego.yaw - math.radians(vd_deg)))
                        ok = abs(gap_deg) <= 45.0
                        print(
                            f"[平台航向自检] 位移方向={vd_deg:+.1f}° 修正后航向={hd_deg:+.1f}° 夹角={gap_deg:+.1f}° -> "
                            + ("一致(OK) 航向标定正确" if ok else "仍反号！请检查 CALIBRATION['yaw_sign']（本平台应为 -1.0）"),
                            flush=True,
                        )
                        vel_checked = True

                    sc = dispatcher.active_scenario
                    if not calibrated and len(sc.path) >= 2:
                        p0, p1 = sc.path[0], sc.path[min(5, len(sc.path) - 1)]
                        r_deg = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
                        e_deg = math.degrees(obs.ego.yaw)
                        diff = math.degrees(wrap_pi(math.radians(e_deg - r_deg)))
                        ep_str = f"({obs.end_point[0]:.2f},{obs.end_point[1]:.2f})" if obs.end_point else "None"
                        sl_str = f"({obs.stop_line_center[0]:.2f},{obs.stop_line_center[1]:.2f})" if obs.stop_line_center else "None"
                        obs_brief = [
                            f"id={o.id}/t={o.type}@({o.x:.1f},{o.y:.1f},v=({o.vx:.1f},{o.vy:.1f}),yaw={math.degrees(o.yaw):.0f}°,fwd={o.forward:.1f},lat={o.lateral:.1f},L={o.length:.1f},W={o.width:.1f})"
                            for o in obs.all_obstacles[:6]
                        ]
                        cur_ln = dispatcher.topology.find_nearest_lane(obs.ego.x, obs.ego.y, obs.ego.yaw)
                        cur_rid = cur_ln.road_id if cur_ln is not None else ""
                        all_lts = []
                        for _grp in getattr(msg, "traffic_light_groups", None) or []:
                            for _lt in getattr(_grp, "traffic_lights", None) or []:
                                _s = int(getattr(getattr(_lt, "straight_state", 0), "value", getattr(_lt, "straight_state", 0)))
                                _l = int(getattr(getattr(_lt, "left_state", 0), "value", getattr(_lt, "left_state", 0)))
                                _r = int(getattr(getattr(_lt, "right_state", 0), "value", getattr(_lt, "right_state", 0)))
                                all_lts.append(
                                    f"id={getattr(_lt, 'id', '')}/rid={getattr(_lt, 'road_id', '')}@({float(_lt.position.x):.1f},{float(_lt.position.y):.1f})[S={_s},L={_l},R={_r}]"
                                )
                        lt_sel = (
                            f"sel=id:{obs.light.id}/rid:{obs.light.road_id}@({obs.light.x:.1f},{obs.light.y:.1f})[S={obs.light.straight},L={obs.light.left},R={obs.light.right},fd={obs.light.front_to_stop_line}]"
                            if obs.light.valid
                            else "sel=None"
                        )
                        sl_brief = [
                            f"rid={s.road_id}@({s.center[0]:.1f},{s.center[1]:.1f},yaw={math.degrees(s.approach_yaw):.0f}°)"
                            if s.approach_yaw is not None
                            else f"rid={s.road_id}@({s.center[0]:.1f},{s.center[1]:.1f},yaw=None)"
                            for s in dispatcher.topology.stop_lines[:8]
                        ]
                        lt_line = (
                            f"\n[信号灯自检] cur_rid={cur_rid} {lt_sel} | 全部({len(all_lts)})={all_lts} | 停止线({len(dispatcher.topology.stop_lines)})={sl_brief}"
                            if all_lts
                            else ""
                        )
                        print(
                            f"[首帧标定自检] 匹配=[{sc.SCENARIO_ID} {sc.SCENARIO_NAME}] | 车头={e_deg:.1f}° 路线={r_deg:.1f}° 偏差={diff:+.1f}° "
                            f"| ori_x={obs.ego.raw_ori_x:.2f}° ori_y={obs.ego.raw_ori_y:.2f}° 有效坡度={obs.ego.pitch_deg:+.1f}°\n"
                            f"[场景数据自检] ego=({obs.ego.x:.2f},{obs.ego.y:.2f}) end_point={ep_str} stop_line={sl_str} "
                            f"path_end=({sc.path[-1][0]:.2f},{sc.path[-1][1]:.2f}) 障碍物({len(obs.all_obstacles)})={obs_brief}{lt_line}",
                            flush=True,
                        )
                        calibrated = True

                    if obs.light.valid and light_log_count < 10:
                        cur_lsig = (obs.light.id, obs.light.straight, obs.light.left, obs.light.right)
                        if cur_lsig != last_light_sig:
                            if last_light_sig is not None:
                                print(
                                    f"[灯态变化] t={obs.used_time:.1f}s id={obs.light.id}/rid={obs.light.road_id} "
                                    f"S={obs.light.straight}({obs.light.straight_remain:.0f}s) "
                                    f"L={obs.light.left}({obs.light.left_remain:.0f}s) "
                                    f"R={obs.light.right}({obs.light.right_remain:.0f}s) fd={obs.light.front_to_stop_line}",
                                    flush=True,
                                )
                                light_log_count += 1
                            last_light_sig = cur_lsig

                    if frame_id % max(1, cfg.log_every) == 0:
                        end_d = (
                            math.hypot(obs.end_point[0] - obs.ego.x, obs.end_point[1] - obs.ego.y)
                            if obs.end_point is not None
                            else -1.0
                        )
                        writer.writerow([
                            frame_id, f"{obs.used_time:.2f}", f"{dt * 1000.0:.1f}", obs.scene_name, sc.SCENARIO_ID,
                            f"{obs.ego.x:.2f}", f"{obs.ego.y:.2f}", f"{math.degrees(obs.ego.yaw):.1f}",
                            f"{obs.ego.raw_ori_x:.2f}", f"{obs.ego.raw_ori_y:.2f}", f"{obs.ego.pitch_deg:.1f}",
                            f"{obs.ego.speed:.2f}", f"{obs.ego.accel_lon:.2f}", f"{obs.ego.accel_lon_raw:.2f}", f"{cmd.lat_err:.2f}",
                            cmd.mode, f"{cmd.target_speed:.2f}", f"{vc.throttle:.3f}", f"{vc.brake:.3f}",
                            f"{vc.steering:.2f}", int(getattr(vc.gear, "value", vc.gear)),
                            f"{dispatcher.controller.lon_state.thr_scale:.2f}", f"{obs.ego.rear_offset:.2f}",
                            cmd.reason, f"{end_d:.2f}",
                        ])
                        if frame_id % 25 == 0:
                            fp.flush()
                    if obs.used_time > 5.0 and obs.ego.speed < 0.05:
                        stall_timer += dt
                        if stall_timer >= 15.0 and stall_log_count < 4:
                            stall_timer = 0.0
                            stall_log_count += 1
                            end_d_s = (
                                math.hypot(obs.end_point[0] - obs.ego.x, obs.end_point[1] - obs.ego.y)
                                if obs.end_point is not None
                                else -1.0
                            )
                            print(
                                f"[卡滞诊断] t={obs.used_time:.1f}s ego=({obs.ego.x:.2f},{obs.ego.y:.2f},yaw={math.degrees(obs.ego.yaw):.1f}°) "
                                f"mode={cmd.mode} reason={cmd.reason} end_d={end_d_s:.2f}m obs_n={len(obs.all_obstacles)}",
                                flush=True,
                            )
                    else:
                        stall_timer = 0.0
                    if not viewer.render(obs, sc.path, cmd, tag=cfg.summary_tag(), topology=dispatcher.topology):
                        print("[BEV] 用户请求退出鸟瞰窗口，已发送刹停保护指令。")
                        api.set_vehicle_control(metacar.VehicleControl(throttle=0.0, brake=1.0))
                        break
                except Exception:
                    traceback.print_exc()
                    api.set_vehicle_control(metacar.VehicleControl(throttle=0.0, brake=1.0))
        except KeyboardInterrupt:
            print("\n[MAIN] 用户手动停止，已发送刹停保护指令。")
            try:
                api.set_vehicle_control(metacar.VehicleControl(throttle=0.0, brake=1.0))
            except Exception:
                pass
        finally:
            viewer.close()
            diag.print_report(cfg)
            print(f"[MAIN] 运行结束，总帧数={frame_id}，日志：{csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
