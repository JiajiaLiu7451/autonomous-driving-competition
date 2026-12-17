"""离线端侧小语言模型解析器（Qwen2.5-0.5B-Instruct Q4_K_M + llama.cpp 原生 JSON 约束）。

定位与设计原则：
1. **整局仅在启动阶段调用 1 次（~0.4–1.2s），后台执行零控制阻塞**；
2. 负责两项高泛化增强任务：
   - **任务 2.1 复杂/陌生导航句式**：当正则解析器未完整命中或遇到陌生语序/嵌套约束时，用 Qwen2.5-0.5B 抽取精确 `time_phrase / location_phrase / action_phrase / task_kind / speed_limit_kmh`；
   - **任务 2.3 陌生中文合规规则**：把任意自然语言规则（如“除蓝色电动三轮外不得停放”、“禁止叉车与工程洒水车入内”）解析为标准 `ComplianceRule` 并同步翻译出 `clip_prompts` 英文开放词汇视觉提示喂给 `MobileCLIP2-S0`；
3. 若模型权重或 `llama.cpp` 可执行程序不存在，自动静默退回内置正则引擎，保证 100% 离线健壮性。
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any, Sequence

from ..config import MODELS_DIR
from .text_parser import (
    COLOR_KEYWORDS,
    ComplianceRule,
    ParsedNavigationTask,
    match_building_name,
    normalize_ocr_navigation_text,
)

_NAV_SCHEMA = {
    "type": "object",
    "properties": {
        "time_phrase": {"type": "string"},
        "location_phrase": {"type": "string"},
        "action_phrase": {"type": "string"},
        "task_kind": {"type": "string", "enum": ["doorway", "named_slot", "empty_slot"]},
        "time_limit_s": {"type": "number"},
        "speed_limit_kmh": {"type": "number"},
        "slot_number": {"type": "string"},
        "unit_name": {"type": "string"},
    },
    "required": ["time_phrase", "location_phrase", "action_phrase", "task_kind"],
}

_RULES_SCHEMA = {
    "type": "object",
    "properties": {
        "rules": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "rule_code": {"type": "string"},
                    "raw_text": {"type": "string"},
                    "mode": {"type": "string", "enum": ["FORBID", "ALLOW_ONLY"]},
                    "colors": {"type": "array", "items": {"type": "string"}},
                    "vehicle_types": {"type": "array", "items": {"type": "string"}},
                    "forbid_unmarked": {"type": "boolean"},
                    "clip_prompts_en": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["rule_code", "mode", "colors", "vehicle_types", "clip_prompts_en"],
            },
        }
    },
    "required": ["rules"],
}

_VALID_COLORS = set(COLOR_KEYWORDS.values())
_VALID_TYPES = {"car", "tricycle", "truck", "bus", "motorcycle", "bicycle", "special"}


class OfflineLocalLLM:
    """调用 `vla_scenarios/models/llm/` 下的 Qwen2.5-0.5B GGUF + `llama.cpp` 原生二进制做结构化抽取。"""

    def __init__(self, llm_dir: Path | None = None) -> None:
        self.llm_dir = Path(llm_dir) if llm_dir is not None else (MODELS_DIR / "llm")
        self.model_path: Path | None = None
        self.cli_path: Path | None = None
        self.available: bool = False
        self._discover()

    def _discover(self) -> None:
        if not self.llm_dir.is_dir():
            return
        ggufs = sorted(self.llm_dir.glob("*.gguf"))
        if not ggufs:
            return
        self.model_path = ggufs[0]
        bin_dir = self.llm_dir / "bin"
        for cand in ("llama-completion.exe", "llama-cli.exe", "llama-completion", "llama-cli"):
            p = bin_dir / cand
            if p.is_file():
                self.cli_path = p
                break
        self.available = self.model_path is not None and self.cli_path is not None

    def _run_json_prompt(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any],
        *,
        max_tokens: int = 256,
        timeout_s: float = 12.0,
    ) -> dict[str, Any] | None:
        if not self.available or self.cli_path is None or self.model_path is None:
            return None
        full_prompt = (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        cmd = [
            str(self.cli_path),
            "-m",
            str(self.model_path),
            "-p",
            full_prompt,
            "-n",
            str(max_tokens),
            "--temp",
            "0.0",
            "--top-k",
            "1",
            "-t",
            "4",
            "-c",
            "1024",
            "--no-display-prompt",
            "--single-turn",
            "-j",
            json.dumps(schema, ensure_ascii=False),
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="ignore",
                timeout=timeout_s,
                cwd=str(self.cli_path.parent),
            )
            out = (proc.stdout or "").strip()
            if proc.returncode != 0 or not out:
                # 兼容旧版 llama-cli（无 --single-turn 或使用 --json-schema）
                cmd_fb = [
                    str(self.cli_path),
                    "-m",
                    str(self.model_path),
                    "-p",
                    full_prompt,
                    "-n",
                    str(max_tokens),
                    "--temp",
                    "0.0",
                    "-t",
                    "4",
                    "-c",
                    "1024",
                    "--no-display-prompt",
                    "--json-schema",
                    json.dumps(schema, ensure_ascii=False),
                ]
                proc = subprocess.run(
                    cmd_fb,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="ignore",
                    timeout=timeout_s,
                    cwd=str(self.cli_path.parent),
                )
                out = (proc.stdout or "").strip()
            if not out:
                return None
            # 提取最外层 JSON 对象
            m = re.search(r"\{.*\}", out, flags=re.S)
            if not m:
                return None
            return json.loads(m.group(0))
        except Exception:
            return None

    def parse_compliance_rules_llm(self, raw_text: str) -> list[ComplianceRule] | None:
        """使用 Qwen2.5-0.5B 解析复杂/陌生中文合规规则，并生成开放词汇英文视觉提示词。"""
        if not self.available or not raw_text.strip():
            return None
        sys_p = (
            "你是自动驾驶合规规则解析器。必须把输入中的【每一条】规则都解析为 rules 数组中的一个元素，不可遗漏任何一条。"
            "规则编号 rule_code 原样保留(如 R01、R02)。"
            "mode: 禁止/不允许/不得=FORBID；仅允许/只允许/除X外禁止=ALLOW_ONLY。"
            "colors 仅用英文小写(red/blue/yellow/green/white/black/gray/orange/brown/purple/pink/silver/cyan)，不限颜色为 []。"
            "vehicle_types 仅用(car/tricycle/truck/bus/motorcycle/bicycle/special)，不限车型为 []。"
            "clip_prompts_en 必须给出 1 条英文短语用于 CLIP 视觉匹配。\n"
            "示例输入：\nR01 不允许红色货车\nR02 禁止摩托车\n"
            '示例输出：{"rules":[{"rule_code":"R01","raw_text":"R01 不允许红色货车","mode":"FORBID","colors":["red"],"vehicle_types":["truck"],"forbid_unmarked":false,"clip_prompts_en":["a red truck"]},{"rule_code":"R02","raw_text":"R02 禁止摩托车","mode":"FORBID","colors":[],"vehicle_types":["motorcycle"],"forbid_unmarked":false,"clip_prompts_en":["a motorcycle"]}]}'
        )
        # 规范按行拆分每条规则，辅助 0.5B 小模型逐条对应不漏行
        norm_lines = [ln.strip() for ln in re.split(r"[\n。；;]+", raw_text.strip()) if ln.strip()]
        prompt_body = "\n".join(norm_lines)
        data = self._run_json_prompt(sys_p, f"请完整解析以下 {len(norm_lines)} 条规则：\n{prompt_body}", _RULES_SCHEMA, max_tokens=360)
        if not data or not isinstance(data.get("rules"), list):
            return None
        out: list[ComplianceRule] = []
        for idx, item in enumerate(data["rules"], 1):
            if not isinstance(item, dict):
                continue
            rc = str(item.get("rule_code") or f"R{idx:02d}").strip().upper()
            mode = str(item.get("mode") or "FORBID").strip().upper()
            if mode not in ("FORBID", "ALLOW_ONLY"):
                mode = "FORBID"
            cols = tuple(c.strip().lower() for c in (item.get("colors") or []) if str(c).strip().lower() in _VALID_COLORS)
            vts = tuple(t.strip().lower() for t in (item.get("vehicle_types") or []) if str(t).strip().lower() in _VALID_TYPES)
            prompts = tuple(str(p).strip() for p in (item.get("clip_prompts_en") or []) if str(p).strip())
            forbid_unmarked = bool(item.get("forbid_unmarked", False))
            if not (cols or vts or prompts or forbid_unmarked):
                continue
            out.append(
                ComplianceRule(
                    rule_code=rc,
                    raw_text=str(item.get("raw_text") or raw_text).strip(),
                    mode=mode,
                    colors=cols,
                    vehicle_types=vts,
                    forbid_unmarked=forbid_unmarked,
                    clip_prompts=prompts,
                )
            )
        return out or None

    def parse_navigation_text_llm(
        self,
        raw_text: str,
        building_names: Sequence[str] = (),
    ) -> ParsedNavigationTask | None:
        """使用 Qwen2.5-0.5B 解析复杂/陌生 2.1 中文导航任务牌，原样切片三要素。"""
        if not self.available or not raw_text.strip():
            return None
        cleaned = normalize_ocr_navigation_text(raw_text)
        sys_p = (
            "你是自动驾驶导航文本拆分器。把中文导航指令原样拆分为三个连续短语："
            "time_phrase(时间短语如'请在100秒内')、location_phrase(含前往动词与地点如'前往住院部A栋门口'或'前往3号车位')、"
            "action_phrase(行为与限速如'停车，时速不超过30km/h')。"
            "task_kind: 门口/单元/大楼为doorway，指定编号车位为named_slot，寻找空车位为empty_slot。"
        )
        data = self._run_json_prompt(sys_p, f"导航牌原文：{cleaned}", _NAV_SCHEMA, max_tokens=220)
        if not data:
            return None
        loc = str(data.get("location_phrase") or "").strip()
        act = str(data.get("action_phrase") or "").strip()
        t_ph = str(data.get("time_phrase") or "").strip()
        if not loc or not act:
            return None
        tk = str(data.get("task_kind") or "doorway").strip()
        if tk not in ("doorway", "named_slot", "empty_slot"):
            tk = "doorway"
        t_lim = float(data.get("time_limit_s") or 100.0)
        spd_lim = float(data.get("speed_limit_kmh") or 30.0)
        if not (5.0 <= t_lim <= 600.0):
            t_lim = 100.0
        if not (5.0 <= spd_lim <= 80.0):
            spd_lim = 30.0
        matched_b, matched_sc = match_building_name(loc, building_names)
        slot_num = str(data.get("slot_number") or "").strip() or None
        unit_name = str(data.get("unit_name") or "").strip() or None
        return ParsedNavigationTask(
            ocr_text=cleaned,
            time_phrase=t_ph,
            location_phrase=loc,
            action_phrase=act,
            time_limit_s=t_lim,
            speed_limit_kmh=spd_lim,
            task_kind=tk,
            slot_number=slot_num,
            unit_name=unit_name,
            matched_building_name=matched_b,
            matched_building_score=matched_sc,
        )
