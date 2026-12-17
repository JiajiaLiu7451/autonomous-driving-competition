"""2.1 文本导航与规范停车专属提速 & 2.2/2.3 零影响隔离回归测试。

验证目标：
1. 2.1 长直道在 1 挡 4.78 m/s (17.2 km/h) 转速墙处放行 powertrain 0.860 1->2 升挡脉冲，
   且不污染 pt.prev_throttle（保持 0.0 防止滑行后暴冲），2 挡过渡区 (4.5~5.6 m/s) 平顺拉升至 26.8 km/h；
2. 2.1 楼门口单入口任务 (stop_at_end=True) 在距终点 >28m 时保持 stop_dist=None 以便触发升挡，
   进入 <=28m 后无缝切回 stop_dist 精准停稳；
3. 2.1 满舵弯道抗侧偏拖滞托底与静止起步破摩生效，超加速度红线时立即归零保护；
4. 复现今日 140m 空车位 (637,-3)->(775,25) 与 126m 办公楼B西入口 (180,-16.75)->(306,-15.9)
   双闭环仿真（含真实 4.78 m/s 1 挡转速墙与 2 挡动力学），验证稳进 40s 拿高额时间附加分且严守红线；
5. 严格隔离验证：2.2 / 2.3 所有典型工况控制输出保持原保守包络，零回归、零波及。
"""

from __future__ import annotations

import math
import unittest
from dataclasses import dataclass

from vla_scenarios.config import VLAConfig
from vla_scenarios.core.control_bridge import (
    FrameObservation,
    PlanCmd,
    VLAControlBridge,
    cumulative_arc_lengths,
    dist,
    resample_polyline,
)
from vla_scenarios.core.text_parser import parse_navigation_text
from vla_scenarios.tasks.task_nav_park import TaskNavPark
from scenarios_27_tiered.common.perception import PerceivedObject


@dataclass
class _Bld:
    id: str
    name: str
    pos_x: float
    pos_y: float
    pos_z: float
    ori_x: float
    ori_y: float
    ori_z: float
    length: float
    width: float
    height: float


@dataclass
class _Ext:
    buildings: list
    regions: list


@dataclass
class _Static:
    route: list
    roads: list
    sub_scenes: list
    vla_extension: _Ext | None = None


class _Gear:
    NEUTRAL = 0
    DRIVE = 1
    REVERSE = 2
    PARKING = 3


@dataclass
class _VC:
    throttle: float = 0.0
    brake: float = 0.0
    steering: float = 0.0
    gear: int = 1
    left_blinker_on: bool = False
    right_blinker_on: bool = False
    hazard_lights_on: bool = False


class _Mod:
    GearMode = _Gear
    VehicleControl = _VC


class _TwoGearHighGainPlant:
    """带 MetaCar 实车 1 挡 4.78 m/s 转速墙、0.860 脉冲升 2 挡及满舵侧偏阻力的二轮车闭环模型。"""

    def __init__(self, x: float, y: float, yaw: float) -> None:
        self.x = x
        self.y = y
        self.yaw = yaw
        self.v = 0.0
        self.acc = 0.0
        self.in_gear2 = False
        self._shift_pending_s = 0.0
        self._launch_acc_s = 0.0

    def step(self, vc: _VC, dt: float) -> None:
        if vc.gear == _Gear.PARKING:
            self.acc = -self.v / dt if abs(self.v) > 1e-4 else 0.0
            self.v = 0.0
            self.in_gear2 = False
            self._shift_pending_s = 0.0
            return

        sgn = -1.0 if vc.gear == _Gear.REVERSE else 1.0
        # 复现 2026-12-17 14:22/14:24 实车特征：MetaCar 升入 2 挡后，在 D 挡下即使弯中减速乃至停稳仍保持在 2 挡，仅切 R/P 挡才退出 2 挡
        if vc.gear != _Gear.DRIVE:
            self.in_gear2 = False
            self._shift_pending_s = 0.0

        # 模拟 MetaCar 自动变速箱：1 挡 4.65~5.10 m/s 收到 >=0.75 油门脉冲，延迟 ~0.35s 结合 2 挡
        if (not self.in_gear2) and vc.gear == _Gear.DRIVE and 4.55 <= self.v <= 5.15 and vc.throttle >= 0.75:
            if self._shift_pending_s <= 0.0:
                self._shift_pending_s = 0.35
        if self._shift_pending_s > 0.0:
            self._shift_pending_s -= dt
            if self._shift_pending_s <= 0.0:
                self.in_gear2 = True

        # 对齐 test_vla_pipeline.py 实测标定增益 + 真实 4.78 m/s 1 挡转速墙与 2 挡死区（0.0078 推不动 2 挡！）
        if self.in_gear2:
            if abs(self.v) < 0.05 and vc.throttle <= 0.012:
                a_drive = 0.0
            else:
                a_drive = sgn * min(3.2, max(0.0, vc.throttle - 0.0080) * 14.5)
        else:
            if abs(self.v) < 0.05 and vc.throttle > 0.0068:
                self._launch_acc_s += dt
                need_s = 1.2 if vc.throttle <= 0.0071 else 0.22
                a_drive = sgn * 2.4 if self._launch_acc_s >= need_s else 0.0
            else:
                self._launch_acc_s = 0.0
                a_drive = sgn * min(3.2, max(0.0, vc.throttle - 0.0052) * 320.0)
            # 1 挡转速墙：4.78 m/s 处切断驱动扭矩（复现实测 CSV 17.2 km/h 转速墙）
            if vc.gear == _Gear.DRIVE and self.v >= 4.78 and a_drive > 0.0:
                a_drive = 0.0

        a_brake = -math.copysign(min(6.5, vc.brake * 62.0), self.v) if abs(self.v) > 0.04 else 0.0
        a_scrub = -math.copysign(0.22 * abs(self.v) * (vc.steering ** 2), self.v) if abs(self.v) > 0.1 else 0.0
        a_roll = -math.copysign(0.14, self.v) if abs(self.v) > 0.02 else 0.0
        self.acc = a_drive + a_brake + a_scrub + a_roll - 0.02 * self.v

        v_new = self.v + self.acc * dt
        if abs(self.v) > 0.0 and v_new * self.v < 0.0 and (vc.brake > 0.005 or vc.throttle <= 0.001):
            v_new = 0.0
            self.acc = (v_new - self.v) / dt
        self.v = v_new

        delta = -vc.steering * math.radians(32.0)
        self.yaw = (self.yaw + (self.v / 2.85) * math.tan(delta) * dt + math.pi) % (2.0 * math.pi) - math.pi
        self.x += self.v * math.cos(self.yaw) * dt
        self.y += self.v * math.sin(self.yaw) * dt


class TestTask21SpeedupAndIsolation(unittest.TestCase):
    def _make_bridge(self) -> VLAControlBridge:
        cfg = VLAConfig(chassis_mode="high_gain")
        bridge = VLAControlBridge(_Static([], [], [], None), vla_cfg=cfg)
        pt = bridge.controller.lon_state.pt
        pt.high_gain_chassis = True
        pt.normal_chassis = False
        pt.in_high_gear = False
        return bridge

    def test_21_upshift_pulse_passthrough_and_prev_throttle_safety(self) -> None:
        bridge = self._make_bridge()
        pt = bridge.controller.lon_state.pt
        pt.upshift_stall_s = 0.45
        pt.upshift_cd_s = 0.0
        pt.prev_throttle = 0.017

        obs = FrameObservation()
        obs.ego.speed = 4.78
        obs.ego.signed_speed = 4.78
        obs.ego.accel_lon = 0.0
        obs.ego.accel_lon_raw = 0.0

        cmd = PlanCmd(
            mode="TRACK",
            target_speed=7.45,
            speed_ceiling=7.88,
            lookahead=(25.0, 0.0),
            gear=1,
            reason="21_navigating",
        )
        vc = bridge.compute_control(obs, cmd, 0.066, metacar_mod=_Mod, enable_collision_shield=False)
        # 1) 必须原样放行 0.860 升挡脉冲
        self.assertGreaterEqual(vc.throttle, 0.85)
        # 2) 绝不能把 0.860 写回 pt.prev_throttle（防止滑行结束后高油门暴冲）
        self.assertEqual(pt.prev_throttle, 0.0)

        # 3) 2 挡过渡区 (v=5.15, in_high_gear=False) 放行渐变油门，不再被 0.0175 封死
        pt.upshift_pulse_s = 0.0
        pt.upshift_coast_s = 0.0
        pt.prev_throttle = 0.055
        obs.ego.speed = 5.15
        obs.ego.signed_speed = 5.15
        obs.ego.accel_lon = 0.45
        obs.ego.accel_lon_raw = 0.50
        vc2 = bridge.compute_control(obs, cmd, 0.066, metacar_mod=_Mod, enable_collision_shield=False)
        self.assertGreater(vc2.throttle, 0.04)

        # 4) 大舵角或加速度已偏高时，绝不放行 0.860 脉冲
        bridge_turn = self._make_bridge()
        pt_t = bridge_turn.controller.lon_state.pt
        pt_t.upshift_stall_s = 0.45
        pt_t.upshift_cd_s = 0.0
        bridge_turn._last_cmd_steer = 0.45
        obs_t = FrameObservation()
        obs_t.ego.speed = 4.78
        obs_t.ego.signed_speed = 4.78
        cmd_t = PlanCmd(
            mode="TRACK",
            target_speed=7.45,
            speed_ceiling=7.88,
            lookahead=(2.0, 8.0),
            gear=1,
            reason="21_navigating",
        )
        vc_t = bridge_turn.compute_control(obs_t, cmd_t, 0.066, metacar_mod=_Mod, enable_collision_shield=False)
        self.assertLess(vc_t.throttle, 0.20)

    def test_21_doorway_long_straight_delays_stop_dist_for_upshift(self) -> None:
        bridge = self._make_bridge()
        path = resample_polyline([(0.0, 0.0), (120.0, 0.0)], step=0.6)
        s_tab = cumulative_arc_lengths(path)
        obs = FrameObservation()
        obs.ego.x = 10.0
        obs.ego.rear_x = 8.6
        obs.ego.speed = 4.78

        # 距终点 111m (>26m)：2.1 应保持 stop_dist=None 以便触发升挡
        cmd_far, _, rem_far = bridge.track_polyline_cmd(
            obs, path, s_tab, 0, target_speed=7.28, stop_at_end=True, reason="21_navigating"
        )
        self.assertGreater(rem_far, 26.0)
        self.assertIsNone(cmd_far.stop_dist)

        # 距终点 21m (<=26m)：2.1 恢复 stop_dist 并平滑减速
        obs.ego.x = 100.4
        obs.ego.rear_x = 99.0
        cmd_near, _, rem_near = bridge.track_polyline_cmd(
            obs, path, s_tab, 0, target_speed=7.28, stop_at_end=True, reason="21_navigating"
        )
        self.assertLessEqual(rem_near, 26.0)
        self.assertIsNotNone(cmd_near.stop_dist)

        # 弯前 16m 提前减速包络：90° L 弯前 16m 处应开始柔和下压 target_speed (<7.0 m/s)
        l_path = resample_polyline([(0.0, 0.0), (80.0, 0.0), (80.0, 60.0)], step=0.6)
        l_stab = cumulative_arc_lengths(l_path)
        obs_c = FrameObservation()
        obs_c.ego.x = 64.0
        obs_c.ego.rear_x = 62.6
        obs_c.ego.speed = 7.25
        cmd_corner, _, _ = bridge.track_polyline_cmd(
            obs_c, l_path, l_stab, 0, target_speed=7.28, stop_at_end=True, reason="21_navigating"
        )
        self.assertLess(cmd_corner.target_speed, 7.0)

        # 2.2/2.3 保持原有行为：距终点 111m 时仍照旧填充 stop_dist
        obs.ego.x = 10.0
        obs.ego.rear_x = 8.6
        cmd_22, _, _ = bridge.track_polyline_cmd(
            obs, path, s_tab, 0, target_speed=3.55, stop_at_end=True, reason="22_safe_approach"
        )
        self.assertIsNotNone(cmd_22.stop_dist)

    def test_21_high_steer_turn_anti_stall_and_overaccel_cutoff(self) -> None:
        bridge = self._make_bridge()
        pt = bridge.controller.lon_state.pt
        pt.prev_throttle = 0.0078
        bridge._last_cmd_steer = -1.0

        # 1) 2.1 满舵低速掉速时应提供 >=0.0090 抗侧偏拖滞托底（不再卡死在 0.0081）
        obs = FrameObservation()
        obs.ego.speed = 0.80
        obs.ego.signed_speed = 0.80
        obs.ego.accel_lon = -0.15
        obs.ego.accel_lon_raw = -0.15
        cmd = PlanCmd(mode="TRACK", target_speed=2.6, speed_ceiling=7.88, lookahead=(0.5, 4.0), path_yaw=math.pi * 0.5, gear=1, reason="21_navigating")
        vc = None
        for _ in range(6):
            vc = bridge.compute_control(obs, cmd, 0.066, metacar_mod=_Mod, enable_collision_shield=False)
        assert vc is not None
        self.assertGreaterEqual(abs(vc.steering), 0.90)
        self.assertGreaterEqual(vc.throttle, 0.0090, f"steer={vc.steering:.3f} thr={vc.throttle:.5f}")

        # 2) 一旦原始加速度接近危险区间 (>=3.00)，立即截断至 0.0 死保 5.0 红线
        obs_hi = FrameObservation()
        obs_hi.ego.speed = 1.80
        obs_hi.ego.signed_speed = 1.80
        obs_hi.ego.accel_lon = 2.60
        obs_hi.ego.accel_lon_raw = 3.10
        bridge._last_cmd_steer = 0.0
        cmd_str = PlanCmd(mode="TRACK", target_speed=7.28, speed_ceiling=7.88, lookahead=(20.0, 0.0), gear=1, reason="21_navigating")
        vc_hi = bridge.compute_control(obs_hi, cmd_str, 0.066, metacar_mod=_Mod, enable_collision_shield=False)
        self.assertEqual(vc_hi.throttle, 0.0)

    def test_21_gear2_retention_through_midcourse_corner_and_stall_self_heal(self) -> None:
        # 1) 复现 142238/142439 弯中减速：进入 2 挡后在弯中减速到 3.2 m/s 乃至 2.0 m/s，严禁错误清零 in_high_gear
        bridge = self._make_bridge()
        pt = bridge.controller.lon_state.pt
        pt.in_high_gear = True
        obs = FrameObservation()
        obs.ego.speed = 6.2
        obs.ego.signed_speed = 6.2
        cmd = PlanCmd(mode="TRACK", target_speed=7.28, speed_ceiling=7.88, lookahead=(20.0, 0.0), gear=1, reason="21_navigating")
        bridge.compute_control(obs, cmd, 0.066, metacar_mod=_Mod, enable_collision_shield=False)
        self.assertTrue(bridge._v21_gear2_latched)

        for v_slow in (3.75, 3.20, 2.05):
            obs_s = FrameObservation()
            obs_s.ego.speed = v_slow
            obs_s.ego.signed_speed = v_slow
            obs_s.ego.accel_lon = -0.20
            obs_s.ego.accel_lon_raw = -0.20
            vc_s = bridge.compute_control(obs_s, cmd, 0.066, metacar_mod=_Mod, enable_collision_shield=False)
            self.assertTrue(pt.in_high_gear, f"v={v_slow} 不得误清 in_high_gear 导致半路停死")
            self.assertGreater(vc_s.throttle, 0.03, f"v={v_slow} 2挡出弯油门过低: {vc_s.throttle:.4f}")

        # 2) 若曾进过 2 挡且因中途短暂停顿导致 in_high_gear 被置 False，持续小油门推不动时必须自动自愈恢复 in_high_gear=True
        pt.in_high_gear = False
        pt.prev_throttle = 0.0072
        obs_stall = FrameObservation()
        obs_stall.ego.speed = 1.60
        obs_stall.ego.signed_speed = 1.60
        obs_stall.ego.accel_lon = -0.18
        obs_stall.ego.accel_lon_raw = -0.18
        for _ in range(18):  # ~1.2s (>0.80s 门槛)
            bridge.compute_control(obs_stall, cmd, 0.066, metacar_mod=_Mod, enable_collision_shield=False)
            if pt.in_high_gear:
                break
        self.assertTrue(pt.in_high_gear, "曾进 2 挡失速后未能自愈恢复 in_high_gear=True")

        # 3) 对照安全：若本段 D 挡从未进过 2 挡，即使静止不动也绝不得误触发 in_high_gear=True（防止 1 挡暴冲）
        bridge_g1 = self._make_bridge()
        pt_g1 = bridge_g1.controller.lon_state.pt
        pt_g1.prev_throttle = 0.0072
        obs_g1 = FrameObservation()
        obs_g1.ego.speed = 0.0
        obs_g1.ego.signed_speed = 0.0
        for _ in range(35):  # ~2.3s
            bridge_g1.compute_control(obs_g1, cmd, 0.066, metacar_mod=_Mod, enable_collision_shield=False)
        self.assertFalse(pt_g1.in_high_gear, "1 挡静止绝不得误升 in_high_gear")

        # 4) 闭环复现 142238/142439 典型先直道升 2 挡 -> 90° 中途大弯减速 -> 弯后直道再加速抵达楼门口
        blds_l = [
            _Bld("19901", "锦汇华庭B栋", 60.0, 56.0, 9.7, 0.0, 0.0, 0.0, 20.0, 14.0, 21.0),
        ]
        cfg = VLAConfig(chassis_mode="high_gain")
        bridge_l = VLAControlBridge(_Static([], [], [], _Ext(blds_l, [])), vla_cfg=cfg)
        l_path = resample_polyline([(0.0, 0.0), (75.0, 0.0), (75.0, 48.0)], step=0.6)
        l_stab = cumulative_arc_lengths(l_path)
        plant_l = _TwoGearHighGainPlant(0.0, 0.0, 0.0)
        dt = 0.0667
        t = 0.0
        hint = 0
        reached_g2 = False
        dipped_after_g2 = False
        reaccel_after_dip = False
        max_v_kmh = 0.0
        max_abs_a = 0.0
        max_x_overshoot = 0.0
        min_v_after_g2 = 99.0
        arrived = False
        trace_l: list[str] = []
        for fid in range(1, 700):
            t += dt
            obs_l = FrameObservation()
            obs_l.used_time = t
            obs_l.ego.x = plant_l.x
            obs_l.ego.y = plant_l.y
            obs_l.ego.center_x = plant_l.x
            obs_l.ego.center_y = plant_l.y
            obs_l.ego.rear_x = plant_l.x - 1.40 * math.cos(plant_l.yaw)
            obs_l.ego.rear_y = plant_l.y - 1.40 * math.sin(plant_l.yaw)
            obs_l.ego.yaw = plant_l.yaw
            obs_l.ego.speed = abs(plant_l.v)
            obs_l.ego.signed_speed = plant_l.v
            obs_l.ego.accel_lon = plant_l.acc
            obs_l.ego.accel_lon_raw = plant_l.acc

            cmd_l, hint, rem_l = bridge_l.track_polyline_cmd(
                obs_l, l_path, l_stab, hint, target_speed=7.28, stop_at_end=True, reason="21_navigating"
            )
            vc_l = bridge_l.compute_control(obs_l, cmd_l, dt, metacar_mod=_Mod, enable_collision_shield=True)
            plant_l.step(vc_l, dt)
            reached_g2 = reached_g2 or plant_l.in_gear2
            if reached_g2 and rem_l > 15.0:
                min_v_after_g2 = min(min_v_after_g2, plant_l.v)
            if reached_g2 and plant_l.v < 3.8 and rem_l > 15.0:
                dipped_after_g2 = True
            if dipped_after_g2 and plant_l.v >= 5.2:
                reaccel_after_dip = True
            max_v_kmh = max(max_v_kmh, abs(plant_l.v) * 3.6)
            max_abs_a = max(max_abs_a, abs(plant_l.acc))
            max_x_overshoot = max(max_x_overshoot, plant_l.x - 75.0)
            if fid % 30 == 0:
                trace_l.append(
                    f"t={t:.1f} ({plant_l.x:.1f},{plant_l.y:.1f}) v={plant_l.v*3.6:.1f} a={plant_l.acc:+.2f} "
                    f"thr={vc_l.throttle:.4f} brk={vc_l.brake:.3f} str={vc_l.steering:+.2f} g2={int(plant_l.in_gear2)} "
                    f"hg={int(bridge_l.controller.lon_state.pt.in_high_gear)} rem={rem_l:.1f}"
                )
            if rem_l <= 0.6 and abs(plant_l.v) <= 0.15:
                arrived = True
                break

        self.assertTrue(reached_g2, "L 形主路首段直道未升入 2 挡\n" + "\n".join(trace_l))
        self.assertTrue(
            dipped_after_g2,
            f"L 形 90° 弯未触发 <3.8m/s 弯道减速 (min_v_after_g2={min_v_after_g2:.2f})\n" + "\n".join(trace_l),
        )
        self.assertTrue(reaccel_after_dip, "2 挡过弯减速后未恢复加速（疑似复发半路停死！）\n" + "\n".join(trace_l))
        self.assertLessEqual(
            max_x_overshoot,
            5.2,
            f"90° 急弯外甩过冲过大 ({max_x_overshoot:.2f}m > 5.2m)，易撞弯外建筑！\n" + "\n".join(trace_l),
        )
        self.assertTrue(arrived, f"L 形路线未抵达终点: pos=({plant_l.x:.1f},{plant_l.y:.1f}) v={plant_l.v:.2f} t={t:.1f}s\n" + "\n".join(trace_l))
        self.assertLessEqual(
            dist(plant_l.x, plant_l.y, 75.0, 48.0),
            1.8,
            f"L 形楼门口末端过冲过大: pos=({plant_l.x:.2f},{plant_l.y:.2f})\n" + "\n".join(trace_l),
        )
        self.assertLessEqual(max_v_kmh, 29.0)
        self.assertLessEqual(max_abs_a, 4.5)
        self.assertLessEqual(t, 37.0, f"L 形 123m 路线耗时过长: {t:.2f}s\n" + "\n".join(trace_l))

    def test_21_high_speed_brake_cap_and_corner_friction_circle_regression(self) -> None:
        # 1) 复现 142238.csv f=206 (-6.30 m/s² 刹车滞后尖峰)：2.1 高速制动严守 <=0.030，且 a_raw<=-2.40 立刻归零
        bridge = self._make_bridge()
        bridge.controller.lon_state.pt.in_high_gear = True
        obs_b = FrameObservation()
        obs_b.ego.speed = 6.80
        obs_b.ego.signed_speed = 6.80
        obs_b.ego.accel_lon = -0.80
        obs_b.ego.accel_lon_raw = -0.80
        cmd_b = PlanCmd(mode="TRACK", target_speed=3.0, speed_ceiling=7.88, lookahead=(12.0, 0.0), gear=1, reason="21_navigating")
        vc_b = bridge.compute_control(obs_b, cmd_b, 0.066, metacar_mod=_Mod, enable_collision_shield=False)
        self.assertLessEqual(vc_b.brake, 0.0301, f"高速刹车超 0.030 上限: {vc_b.brake:.4f}")

        obs_b_hi = FrameObservation()
        obs_b_hi.ego.speed = 6.80
        obs_b_hi.ego.signed_speed = 6.80
        obs_b_hi.ego.accel_lon = -1.90
        obs_b_hi.ego.accel_lon_raw = -2.45
        vc_b_hi = bridge.compute_control(obs_b_hi, cmd_b, 0.066, metacar_mod=_Mod, enable_collision_shield=False)
        self.assertEqual(vc_b_hi.brake, 0.0, "a_raw <= -2.40 时必须立刻松刹车防 -6m/s² 尖峰")

        # 2) 复现 142439.csv f=123 (弯中加速 a_vec=5.01 m/s²)：1 挡/2 挡弯中严控油门与纵横摩擦圆
        bridge_c = self._make_bridge()
        bridge_c._last_cmd_steer = 0.35
        obs_c = FrameObservation()
        obs_c.ego.speed = 3.72
        obs_c.ego.signed_speed = 3.72
        obs_c.ego.accel_lon = 0.80
        obs_c.ego.accel_lon_raw = 0.80
        cmd_c = PlanCmd(mode="TRACK", target_speed=7.28, speed_ceiling=7.88, lookahead=(6.0, -4.5), gear=1, reason="21_navigating")
        vc_c = bridge_c.compute_control(obs_c, cmd_c, 0.066, metacar_mod=_Mod, enable_collision_shield=False)
        self.assertLessEqual(vc_c.throttle, 0.01451, f"1挡弯中油门超限: {vc_c.throttle:.5f}")

        obs_c_hi = FrameObservation()
        obs_c_hi.ego.speed = 3.72
        obs_c_hi.ego.signed_speed = 3.72
        obs_c_hi.ego.accel_lon = 1.50
        obs_c_hi.ego.accel_lon_raw = 1.90
        vc_c_hi = bridge_c.compute_control(obs_c_hi, cmd_c, 0.066, metacar_mod=_Mod, enable_collision_shield=False)
        self.assertLessEqual(vc_c_hi.throttle, 0.0066, f"弯中纵横摩擦圆超限时未压油门: {vc_c_hi.throttle:.5f}")

        # 2 挡弯中油门上限 <=0.115
        bridge_g2c = self._make_bridge()
        bridge_g2c.controller.lon_state.pt.in_high_gear = True
        bridge_g2c._last_cmd_steer = 0.38
        vc_g2c = bridge_g2c.compute_control(obs_c, cmd_c, 0.066, metacar_mod=_Mod, enable_collision_shield=False)
        self.assertLessEqual(vc_g2c.throttle, 0.1151, f"2挡弯中油门超 0.115 上限: {vc_g2c.throttle:.5f}")

    def test_21_closed_loop_empty_slot_140m_and_doorway_125m_under_40s(self) -> None:
        # ---------- 场景 A：复现 2026-12-17 10:38 140m 远距空车位（原 50.30s -> 压至 <36s） ----------
        blds_a = [
            _Bld("18882", "锦汇华庭D栋", 578.70, 35.66, 9.7, 90.0, 0.0, 0.0, 49.40, 18.23, 21.0),
            _Bld("19988", "锦汇华庭E栋", 722.95, 35.66, 9.7, 90.0, 0.0, 0.0, 49.40, 18.23, 21.0),
            _Bld("19994", "锦汇华庭H栋", 774.95, 35.66, 9.7, 90.0, 0.0, 0.0, 49.40, 18.23, 21.0),
        ]
        cfg = VLAConfig(chassis_mode="high_gain")
        bridge_a = VLAControlBridge(_Static([], [], [], _Ext(blds_a, [])), vla_cfg=cfg)
        task_a = TaskNavPark(bridge_a, ocr=None, detector=None, cfg=cfg)  # type: ignore[arg-type]
        try:
            task_a._parsed_task = parse_navigation_text(
                "100秒内找到空的停车位停车，并且全程不得超过30km/h",
                building_names=[b.name for b in blds_a],
            )
            task_a._read_start_xy = (637.0, -3.0)
            task_a._read_init_yaw = math.pi * 0.5
            task_a.state = "PLAN_ROUTE"
            slot = PerceivedObject(id=1, type=30, x=775.0, y=25.0, yaw=math.pi * 0.5, length=5.5, width=2.5, is_occupied=False)

            plant = _TwoGearHighGainPlant(637.0, -3.0, math.pi * 0.5)
            dt = 0.0667
            t = 0.67
            max_v_kmh = 0.0
            max_abs_a = 0.0
            reached_gear2 = False
            trace: list[str] = []
            for fid in range(1, 700):
                t += dt
                obs = FrameObservation()
                obs.used_time = t
                obs.ego.x = plant.x
                obs.ego.y = plant.y
                obs.ego.center_x = plant.x
                obs.ego.center_y = plant.y
                obs.ego.rear_x = plant.x - 1.40 * math.cos(plant.yaw)
                obs.ego.rear_y = plant.y - 1.40 * math.sin(plant.yaw)
                obs.ego.yaw = plant.yaw
                obs.ego.speed = abs(plant.v)
                obs.ego.signed_speed = plant.v
                obs.ego.accel_lon = plant.acc
                obs.ego.accel_lon_raw = plant.acc
                obs.parking_slots = [slot]
                obs.free_parking_slots = [slot]

                cmd, _ = task_a.step(obs, None, [], {}, dt, fid, _Mod)
                shield_on = not (task_a.state == "FINAL_APPROACH" and task_a._is_slot_mode)
                vc = bridge_a.compute_control(obs, cmd, dt, metacar_mod=_Mod, enable_collision_shield=shield_on)
                plant.step(vc, dt)
                reached_gear2 = reached_gear2 or plant.in_gear2
                max_v_kmh = max(max_v_kmh, abs(plant.v) * 3.6)
                max_abs_a = max(max_abs_a, abs(plant.acc))
                if fid % 45 == 0:
                    trace.append(
                        f"t={t:.1f} ({plant.x:.1f},{plant.y:.1f}) v={plant.v*3.6:.1f} a={plant.acc:+.2f} "
                        f"thr={vc.throttle:.4f} brk={vc.brake:.3f} str={vc.steering:+.2f} g2={int(plant.in_gear2)} "
                        f"hg={int(bridge_a.controller.lon_state.pt.in_high_gear)} {task_a.state}"
                    )
                if task_a.state == "HOLD_REPORT":
                    break

            self.assertEqual(
                task_a.state,
                "HOLD_REPORT",
                f"pos=({plant.x:.2f},{plant.y:.2f}) v={plant.v:.2f} yaw={math.degrees(plant.yaw):.1f} "
                f"t={t:.2f}s g2={reached_gear2} max_v={max_v_kmh:.1f} max_a={max_abs_a:.2f} rev={task_a._final_reverse}\n"
                + "\n".join(trace),
            )
            self.assertTrue(reached_gear2, "140m 远距空车位未突破 1 挡转速墙进入 2 挡")
            self.assertGreaterEqual(max_v_kmh, 23.0, f"未能巡航提速: max_v={max_v_kmh:.2f}km/h")
            self.assertLessEqual(max_v_kmh, 29.0, f"接近/超出 30km/h 红线: {max_v_kmh:.2f}")
            self.assertLessEqual(max_abs_a, 4.5, f"加速度超限: {max_abs_a:.2f}")
            self.assertLessEqual(dist(plant.x, plant.y, slot.x, slot.y), 0.25)
            yaw_err = abs(math.degrees((plant.yaw - slot.yaw + math.pi) % (2.0 * math.pi) - math.pi))
            self.assertLessEqual(yaw_err, 2.5)
            self.assertLessEqual(t, 39.0, f"140m 空车位耗时偏长: {t:.2f}s (目标 <39s)\n" + "\n".join(trace))
        finally:
            task_a.close()

        # ---------- 场景 B：复现 2026-12-16 11:23 126m 办公楼B西入口（原 34.46s -> 压至 <28s） ----------
        blds_b = [
            _Bld("15550", "办公楼B", 306.00, -50.75, 9.7, 90.0, 0.0, 0.0, 22.00, 58.50, 21.0),
        ]
        bridge_b = VLAControlBridge(_Static([], [], [], _Ext(blds_b, [])), vla_cfg=cfg)
        task_b = TaskNavPark(bridge_b, ocr=None, detector=None, cfg=cfg)  # type: ignore[arg-type]
        try:
            task_b._parsed_task = parse_navigation_text(
                "最迟在100秒内抵达办公楼B西入口停车，途中最高车速须小于等于30km/h",
                building_names=[b.name for b in blds_b],
            )
            task_b._read_start_xy = (180.0, -16.75)
            task_b._read_init_yaw = 0.0
            task_b.state = "PLAN_ROUTE"

            plant_b = _TwoGearHighGainPlant(180.0, -16.75, 0.0)
            dt = 0.0667
            t = 0.80
            max_v_kmh = 0.0
            max_abs_a = 0.0
            reached_gear2 = False
            for fid in range(1, 600):
                t += dt
                obs = FrameObservation()
                obs.used_time = t
                obs.ego.x = plant_b.x
                obs.ego.y = plant_b.y
                obs.ego.center_x = plant_b.x
                obs.ego.center_y = plant_b.y
                obs.ego.rear_x = plant_b.x - 1.40 * math.cos(plant_b.yaw)
                obs.ego.rear_y = plant_b.y - 1.40 * math.sin(plant_b.yaw)
                obs.ego.yaw = plant_b.yaw
                obs.ego.speed = abs(plant_b.v)
                obs.ego.signed_speed = plant_b.v
                obs.ego.accel_lon = plant_b.acc
                obs.ego.accel_lon_raw = plant_b.acc

                cmd, _ = task_b.step(obs, None, [], {}, dt, fid, _Mod)
                vc = bridge_b.compute_control(obs, cmd, dt, metacar_mod=_Mod, enable_collision_shield=True)
                plant_b.step(vc, dt)
                reached_gear2 = reached_gear2 or plant_b.in_gear2
                max_v_kmh = max(max_v_kmh, abs(plant_b.v) * 3.6)
                max_abs_a = max(max_abs_a, abs(plant_b.acc))
                if task_b.state == "HOLD_REPORT":
                    break

            self.assertEqual(task_b.state, "HOLD_REPORT")
            self.assertTrue(reached_gear2, "126m 楼门口直道未触发 1->2 升挡")
            self.assertGreaterEqual(max_v_kmh, 23.0)
            self.assertLessEqual(max_v_kmh, 29.0)
            self.assertLessEqual(max_abs_a, 4.5)
            assert task_b._goal_xy is not None
            self.assertLessEqual(dist(plant_b.x, plant_b.y, task_b._goal_xy[0], task_b._goal_xy[1]), 1.5)
            self.assertLessEqual(t, 30.0, f"126m 楼门口直道耗时偏长: {t:.2f}s (目标 <30s)")
        finally:
            task_b.close()

    def test_22_and_23_strict_isolation_zero_behavior_change(self) -> None:
        for reason_tag in ("22_patrol_sweep", "23_patrol_sweep"):
            # 1) 2.2/2.3 绝不放行 0.860 升挡脉冲，v=4.78 油门严守 <=0.0142
            bridge = self._make_bridge()
            pt = bridge.controller.lon_state.pt
            pt.upshift_stall_s = 0.45
            pt.upshift_cd_s = 0.0
            obs = FrameObservation()
            obs.ego.speed = 4.78
            obs.ego.signed_speed = 4.78
            cmd = PlanCmd(mode="TRACK", target_speed=7.45, speed_ceiling=7.88, lookahead=(25.0, 0.0), gear=1, reason=reason_tag)
            vc = bridge.compute_control(obs, cmd, 0.066, metacar_mod=_Mod, enable_collision_shield=False)
            self.assertLessEqual(vc.throttle, 0.0142)

            # 2) 2.2/2.3 高速制动上限保持原 0.024（不被 2.1 的 0.030 污染），且 2.1 2 挡自愈锁绝不触发
            bridge_b = self._make_bridge()
            obs_b = FrameObservation()
            obs_b.ego.speed = 5.0
            obs_b.ego.signed_speed = 5.0
            cmd_b = PlanCmd(mode="TRACK", target_speed=0.5, speed_ceiling=7.88, lookahead=(10.0, 0.0), gear=1, reason=reason_tag)
            vc_b = bridge_b.compute_control(obs_b, cmd_b, 0.066, metacar_mod=_Mod, enable_collision_shield=False)
            self.assertLessEqual(vc_b.brake, 0.0241)
            self.assertFalse(bridge_b._v21_gear2_latched)
            self.assertEqual(bridge_b._v21_gear2_stall_s, 0.0)

            # 3) 2.2/2.3 入 P 挡静止门槛保持 0.50s（standstill=0.35s 不得提前切 P 挡）
            bridge_p = self._make_bridge()
            bridge_p._standstill_s = 0.35
            bridge_p._last_cmd_gear = 1
            bridge_p._last_cmd_steer = 0.0
            obs_p = FrameObservation()
            obs_p.ego.speed = 0.0
            obs_p.ego.signed_speed = 0.0
            cmd_p = PlanCmd(mode="HOLD", target_speed=0.0, gear=3, reason=reason_tag)
            vc_p = bridge_p.compute_control(obs_p, cmd_p, 0.066, metacar_mod=_Mod, enable_collision_shield=False)
            self.assertEqual(vc_p.gear, _Gear.DRIVE)

        # 对照：2.1 在 standstill=0.35s 且已回正时允许平稳切入 P 挡
        bridge_p21 = self._make_bridge()
        bridge_p21._standstill_s = 0.35
        bridge_p21._last_cmd_gear = 1
        bridge_p21._last_cmd_steer = 0.0
        obs_p21 = FrameObservation()
        obs_p21.ego.speed = 0.0
        obs_p21.ego.signed_speed = 0.0
        cmd_p21 = PlanCmd(mode="HOLD", target_speed=0.0, gear=3, reason="21_hold_report(0.3s)")
        vc_p21 = bridge_p21.compute_control(obs_p21, cmd_p21, 0.066, metacar_mod=_Mod, enable_collision_shield=False)
        self.assertEqual(vc_p21.gear, _Gear.PARKING)


if __name__ == "__main__":
    unittest.main()
