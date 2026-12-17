"""竞赛规则附件六匿名封存打包脚本（自动剥离日志/抓包/测试 + 涉敏词全量扫描 + SHA-256 哈希清单）。

用法：
  python -m vla_scenarios.scripts.package_submit --team-id 2026-AIC-1234567 --forbid "姓名" --forbid "学校"
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
EXCLUDE_DIRS = {"__pycache__", "captures", "logs", "tests", "docs", ".git", ".pytest_cache", "_pip_tmp"}
EXCLUDE_EXTS = {".pyc", ".pyo", ".docx", ".pdf", ".html", ".csv", ".mkv", ".mp4"}
TEXT_SCAN_EXTS = {".py", ".md", ".txt", ".json", ".yaml", ".yml", ".toml"}


def _copy_clean_tree(src: Path, dst: Path) -> list[Path]:
    copied: list[Path] = []
    for p in src.rglob("*"):
        rel = p.relative_to(src)
        if any(part in EXCLUDE_DIRS for part in rel.parts):
            continue
        if p.is_dir():
            continue
        if p.suffix.lower() in EXCLUDE_EXTS:
            continue
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, out)
        copied.append(out)
    return copied


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="AIC 竞赛匿名封存提交包生成器")
    parser.add_argument("--team-id", required=True, help="参赛编号，如 2026-AIC-1234567")
    parser.add_argument("--forbid", action="append", default=[], help="匿名禁止词（可多次传入姓名/学校/教师）")
    parser.add_argument("--out-dir", type=str, default="dist_submit", help="输出根目录（默认 dist_submit）")
    args = parser.parse_args()

    out_root = WORKSPACE_ROOT / args.out_dir / args.team_id
    code_dir = out_root / "code"
    if out_root.exists():
        shutil.rmtree(out_root)
    code_dir.mkdir(parents=True, exist_ok=True)
    (out_root / "recordings").mkdir(parents=True, exist_ok=True)

    files: list[Path] = []
    # 1) 拷贝 vla_scenarios 核心代码与离线 models/ 权重
    files.extend(_copy_clean_tree(WORKSPACE_ROOT / "vla_scenarios", code_dir / "vla_scenarios"))
    # 2) 拷贝 scenarios_27_tiered 控制底座（仅运行时代码）
    tiered_src = WORKSPACE_ROOT / "scenarios_27_tiered" / "scenarios_27_tiered"
    if tiered_src.is_dir():
        files.extend(_copy_clean_tree(tiered_src, code_dir / "scenarios_27_tiered"))

    # 3) 生成顶层统一入口 code/main.py、code/requirements.txt、code/README.md
    (code_dir / "main.py").write_text(
        "\"\"\"统一匿名提交入口（自动路由 VLA 三类场景与 27+5 传统场景）。\"\"\"\n"
        "from vla_scenarios.main import main\n\n"
        "if __name__ == '__main__':\n"
        "    raise SystemExit(main())\n",
        encoding="utf-8",
    )
    shutil.copy2(WORKSPACE_ROOT / "vla_scenarios" / "requirements.txt", code_dir / "requirements.txt")
    (code_dir / "README.md").write_text(
        "# 智能驾驶感知与决策仿真（VLA + 27 场景统一离线算法包）\n\n"
        "## 1. 运行方式\n"
        "```bash\n"
        "pip install -r requirements.txt\n"
        "python main.py\n"
        "```\n\n"
        "## 2. 第三方开源模型与原创贡献说明\n"
        "- **离线 OCR 权重**（`vla_scenarios/models/ocr/`）：PP-OCRv6 / RapidOCR ONNX（Apache-2.0），随包离线加载，不访问外部网络。\n"
        "- **离线车辆检测权重**（`vla_scenarios/models/det/yolov8n.onnx`）：YOLOv8n COCO ONNX（AGPL-3.0），通过 ONNX Runtime 纯本地推理。\n"
        "- **团队原创模块**：全离线多相机针孔地平面反投影、车顶黄牌防镜像双翻 OCR 与多帧时空聚类投票、抗背景干扰漆面/贴纸颜色与 3D 尺寸车型分类、附录 A.4 语序无关语义拆分与复合/否定规则 AST、全覆盖蛇形巡检与动态绕障规划、L3 控制红线保护桥接。\n",
        encoding="utf-8",
    )

    # 4) 匿名违禁词扫描
    forbid_terms = [t.strip() for t in args.forbid if t and t.strip()]
    leaks: list[str] = []
    for f in code_dir.rglob("*"):
        if not f.is_file():
            continue
        rel_str = str(f.relative_to(code_dir))
        for term in forbid_terms:
            if term in rel_str:
                leaks.append(f"[文件名命中] {rel_str} 包含 '{term}'")
        if f.suffix.lower() in TEXT_SCAN_EXTS:
            txt = f.read_text(encoding="utf-8", errors="ignore")
            for term in forbid_terms:
                if term in txt:
                    leaks.append(f"[正文命中] {rel_str} 包含 '{term}'")
    if leaks:
        print("[ERROR] 匿名扫描发现违规字样，请清理后重新打包：")
        for lk in leaks[:20]:
            print("  -", lk)
        return 2

    # 5) 核验关键离线权重已随包封存并输出 SHA-256 清单
    required_weights = [
        code_dir / "vla_scenarios" / "models" / "ocr" / "PP-OCRv6_det_small.onnx",
        code_dir / "vla_scenarios" / "models" / "ocr" / "PP-OCRv6_rec_small.onnx",
        code_dir / "vla_scenarios" / "models" / "det" / "yolov8n.onnx",
    ]
    missing_w = [str(w.relative_to(code_dir)) for w in required_weights if not w.is_file()]
    if missing_w:
        print(f"[WARN] 以下离线模型权重缺失：{missing_w}")

    manifest_lines = []
    for f in sorted(p for p in code_dir.rglob("*") if p.is_file()):
        manifest_lines.append(f"{_sha256(f)}  {f.relative_to(code_dir).as_posix()}")
    (code_dir / "SHA256SUMS.txt").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    print(f"[PACKAGE OK] 已生成匿名封存包：{out_root}")
    print(f"  文件总数={len(manifest_lines)} | 禁用词检查={'通过' if not leaks else '失败'} | 离线权重={'完整' if not missing_w else '缺项'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
