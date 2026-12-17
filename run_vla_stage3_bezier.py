"""2.2(三) 与 2.3(三) 移动障碍物场景专用一键启动脚本（原有 `vla_scenarios` 代码保持完全不动）。

用法：
  # 单次运行 2.2(三) 或 2.3(三)：
  C:\\Users\\LoveZying\\.conda\\envs\\scenarios-27-tiered\\python.exe run_vla_stage3_bezier.py

  # 连续多轮后台值守：
  C:\\Users\\LoveZying\\.conda\\envs\\scenarios-27-tiered\\python.exe run_vla_stage3_bezier.py --daemon
"""

from __future__ import annotations

from vla_dynamic_s3.main import main

if __name__ == "__main__":
    raise SystemExit(main())
