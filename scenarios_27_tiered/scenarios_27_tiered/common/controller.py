"""统一阶梯控制器外壳：把规划层的 `PlanCmd` 交给 `algorithms/lateral.py` 和 `algorithms/longitudinal.py` 执行。"""

from __future__ import annotations

from dataclasses import dataclass

from ..algorithms.lateral import LateralState, compute_steering
from ..algorithms.longitudinal import LongitudinalState, compute_longitudinal


@dataclass
class PlanCmd:
    """规划层交给控制层的标准化驾驶指令（告诉车“去哪、开多快、挂什么挡、打什么灯”）。"""

    mode: str = "TRACK"                  # TRACK / FOLLOW / STOP / HOLD / PARK / EMERGENCY
    target_speed: float = 0.0            # 期望车速 >=0 (m/s)
    speed_ceiling: float = 15.6          # 当前绝对速度红线 (m/s)
    lookahead: tuple[float, float] = (0.0, 0.0)
    lat_err: float = 0.0                 # 偏离参考线多少米（L2/L3 Stanley 纠偏用）
    path_yaw: float = 0.0                # 参考线切向角 (rad)
    path_curvature: float = 0.0          # 有符号路径曲率 (1/m，L3 转向曲率前馈用)
    border_nudge: float = 0.0            # 防压实线微调角 (rad，L2/L3用)
    has_rev_ref: bool = False            # 是否提供倒车轨迹切向/侧偏（L3 倒车阻尼用）
    direct_steer: float | None = None    # 若非 None，直接打方向盘 [-1, 1]
    stop_dist: float | None = None       # 距目标停稳点的精确剩余距离 (m)
    gear: int = 1                        # 1=前进DRIVE, 2=倒车REVERSE, 3=驻车PARKING
    left_blinker: bool = False
    right_blinker: bool = False
    hazard: bool = False
    reason: str = ""


class TieredController:
    """按配置自动调用 L1 / L2 / L3 横纵向算法并输出 `metacar.VehicleControl`。"""

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.lat_state = LateralState()
        self.lon_state = LongitudinalState()

    def reset(self) -> None:
        self.lat_state.reset()
        self.lon_state.reset()

    def soft_reset(self) -> None:
        """连续场景切关时保留方向盘连续性与底盘在线标定，避免行驶中切关出现跳变尖峰。"""
        self.lon_state.soft_reset()

    def compute(self, obs, cmd: PlanCmd, dt: float, metacar_mod=None):
        if metacar_mod is None:
            import metacar as metacar_mod

        GearMode = metacar_mod.GearMode
        VehicleControl = metacar_mod.VehicleControl

        throttle, brake, gear_int = compute_longitudinal(obs.ego, cmd, dt, self.cfg, self.lon_state)

        # 换挡刹停过渡期保持当前方向盘，避免低速盲打轮
        if gear_int != cmd.gear and obs.ego.speed > 0.18:
            steering = self.lat_state.prev_steer
        else:
            steering = compute_steering(obs.ego, cmd, dt, self.cfg, self.lat_state)

        gear_map = {
            0: GearMode.NEUTRAL,
            1: GearMode.DRIVE,
            2: GearMode.REVERSE,
            3: GearMode.PARKING,
        }
        return VehicleControl(
            throttle=float(throttle),
            brake=float(brake),
            steering=float(steering),
            gear=gear_map.get(gear_int, GearMode.DRIVE),
            left_blinker_on=bool(cmd.left_blinker),
            right_blinker_on=bool(cmd.right_blinker),
            hazard_lights_on=bool(cmd.hazard),
        )
