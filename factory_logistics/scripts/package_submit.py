"""厂仓物流多车协同项目一键匿名打包与干净临时目录冒烟自检脚本。

用法：
  python -m factory_logistics.scripts.package_submit --team-id AIC-2026-TEAM01 --verify-clean-run
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

EXCLUDE_DIRS = {"__pycache__", ".pytest_cache", "logs", "maps", ".git", "dist_submit"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".log", ".csv", ".jsonl", ".png"}
# 默认扫描绝对路径泄露与常见个人敏感前缀
HARDCODED_PATH_PATTERN = re.compile(r"[A-Za-z]:\\\\Users\\\\|/Users/|/home/", re.IGNORECASE)


def audit_source_files(pkg_root: Path, forbid_words: list[str]) -> list[str]:
    issues: list[str] = []
    for path in pkg_root.rglob("*"):
        if any(part in EXCLUDE_DIRS for part in path.parts) or path.is_dir():
            continue
        if path.suffix in EXCLUDE_SUFFIXES:
            continue
        rel = path.relative_to(pkg_root)
        # 跳过本扫描脚本自身的正则字面量行
        is_self = path.name == "package_submit.py"
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        if not is_self and HARDCODED_PATH_PATTERN.search(content):
            issues.append(f"{rel}: 检测到本机绝对路径字面量泄露")
        for word in forbid_words:
            w = word.strip()
            if w and w.lower() in content.lower():
                issues.append(f"{rel}: 检测到禁止出现的身份敏感词 {w!r}")
    return issues


def build_anonymous_package(
    team_id: str,
    output_dir: Path,
    forbid_words: list[str],
    verify_clean_run: bool = True,
) -> Path:
    pkg_src = Path(__file__).resolve().parents[1]
    issues = audit_source_files(pkg_src, forbid_words)
    if issues:
        joined = "\n  - ".join(issues)
        raise RuntimeError(f"匿名合规检查未通过：\n  - {joined}")

    output_dir.mkdir(parents=True, exist_ok=True)
    bundle_root = output_dir / team_id
    if bundle_root.exists():
        shutil.rmtree(bundle_root)
    code_dst = bundle_root / "code" / "factory_logistics"
    code_dst.parent.mkdir(parents=True, exist_ok=True)

    for src_path in pkg_src.rglob("*"):
        rel = src_path.relative_to(pkg_src)
        if any(part in EXCLUDE_DIRS for part in rel.parts):
            continue
        if src_path.is_dir():
            continue
        if src_path.suffix in EXCLUDE_SUFFIXES:
            continue
        dst_path = code_dst / rel
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dst_path)

    # 复制顶层启动说明与依赖清单到 code/ 根目录，符合竞赛附件六结构
    shutil.copy2(pkg_src / "requirements.txt", bundle_root / "code" / "requirements.txt")
    shutil.copy2(pkg_src / "README.md", bundle_root / "code" / "README.md")

    if verify_clean_run:
        with tempfile.TemporaryDirectory(prefix="logistics_clean_verify_") as tmp_dir:
            tmp_code = Path(tmp_dir) / "code"
            shutil.copytree(bundle_root / "code", tmp_code)
            env = dict(os.environ)
            env["PYTHONPATH"] = str(tmp_code)
            cmd = [
                sys.executable,
                "-m",
                "factory_logistics.main",
                "--mock",
                "v1",
                "--no-disk-log",
                "--max-sim-seconds",
                "220",
            ]
            proc = subprocess.run(
                cmd,
                cwd=str(tmp_code),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"干净目录冒烟测试失败 (exit={proc.returncode}):\n{proc.stdout}\n{proc.stderr}")

    zip_path = output_dir / f"{team_id}.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_p in bundle_root.rglob("*"):
            if file_p.is_file():
                zf.write(file_p, arcname=str(file_p.relative_to(output_dir)))
    return zip_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成厂仓多车协同匿名提交包并执行干净目录自检")
    parser.add_argument("--team-id", default="AIC-2026-LOGISTICS-ANON", help="参赛队伍匿名编号")
    parser.add_argument("--out-dir", default="dist_submit", help="输出目录（默认 dist_submit/）")
    parser.add_argument("--forbid", action="append", default=[], help="禁止出现的敏感词（可重复传入姓名/校名）")
    parser.add_argument("--verify-clean-run", action="store_true", help="在临时干净目录内实跑一次 v1 闭环冒烟验证")
    args = parser.parse_args(argv)

    zip_path = build_anonymous_package(
        team_id=args.team_id,
        output_dir=Path(args.out_dir),
        forbid_words=list(args.forbid),
        verify_clean_run=bool(args.verify_clean_run),
    )
    print(f"[PACKAGE OK] 匿名提交包已生成并通过核验: {zip_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
