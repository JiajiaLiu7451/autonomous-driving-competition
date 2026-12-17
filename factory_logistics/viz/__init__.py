"""可选 --bev 多车战术鸟瞰监控窗（默认关闭零开销；无 OpenCV 时自动静默降级）。"""

from .bev_monitor import MultiVehicleBEVMonitor

__all__ = ["MultiVehicleBEVMonitor"]
