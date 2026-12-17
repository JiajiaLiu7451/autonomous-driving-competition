"""VLA 全泛化文本语义拆分与规则解析器（对齐附录 A.4 编辑距离 1.000 + 语序无关泛化 + 2.3 复合/否定规则 AST）。

核心能力：
1. 2.1 导航任务（`parse_navigation_text`）：
   - 保持附录 A.4 四条官方案例 1.000 字符级还原；
   - 支持**任意语序**（时间/限速在前、在后或交叉出现）与多行 OCR 拼接清洗（含 `-30km/h` 等边框误识修正）；
   - 保守建筑名纠错（绝不篡改 A/B/C/D 或数字楼栋编号）。
2. 2.3 功能区规则（`parse_compliance_rules`）：
   - **原样保留规则编号**（如 `R01`、`R02`，不丢弃前导零！）；
   - 支持**颜色 + 车型联合条件**（如 `R01 不允许蓝色小轿车` 仅命中蓝色且为小轿车的目标）、纯颜色条件、纯车型条件；
   - 支持**否定/排除极性翻转**（`除蓝色外不得停放` / `非蓝标禁止停放` -> `ALLOW_ONLY(blue)`）、多目标并列与无贴纸判定。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence


# ==============================================================================
# 1. 附录 A.2 归一化 Levenshtein 编辑距离与分档评分
# ==============================================================================
def levenshtein_distance(s1: str, s2: str) -> int:
    if s1 == s2:
        return 0
    if not s1:
        return len(s2)
    if not s2:
        return len(s1)
    if len(s1) < len(s2):
        s1, s2 = s2, s1
    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1, 1):
        cur = [i]
        for j, c2 in enumerate(s2, 1):
            cost = 0 if c1 == c2 else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def levenshtein_similarity(s1: str, s2: str) -> float:
    a = (s1 or "").strip()
    b = (s2 or "").strip()
    if not a and not b:
        return 1.0
    max_len = max(len(a), len(b))
    return 1.0 if max_len == 0 else max(0.0, 1.0 - levenshtein_distance(a, b) / max_len)


def tier_coefficient(sim: float) -> float:
    if sim >= 0.9:
        return 1.00
    if sim >= 0.7:
        return 0.75
    if sim >= 0.3:
        return 0.50
    if sim >= 0.1:
        return 0.25
    return 0.0


# ==============================================================================
# 2. 任务 2.1：语序无关文本导航与规范停车语义拆分
# ==============================================================================
@dataclass
class ParsedNavigationTask:
    """2.1 完整解析结果：同时提供 VLATextOutput 四字段与可执行运动约束。"""

    ocr_text: str
    time_phrase: str
    location_phrase: str
    action_phrase: str

    time_limit_s: float = 100.0
    speed_limit_kmh: float = 30.0
    task_kind: str = "doorway"          # "doorway" | "named_slot" | "empty_slot"
    slot_number: str | None = None
    unit_name: str | None = None
    matched_building_name: str | None = None
    matched_building_score: float = 0.0

    @property
    def speed_limit_mps(self) -> float:
        return self.speed_limit_kmh / 3.6


_TIME_SPAN_RE = re.compile(
    r"(?:请在|请于|要求在|需在|须在|必须在|应在|在|限时|限|于)?"
    r"\s*\d+(?:\.\d+)?\s*(?:秒钟?|分钟|分|小时)"
    r"(?:\s*(?:的)?(?:规定|限定)?(?:时间(?:限制|范围)?|时限))?"
    r"(?:\s*(?:以?内|之内|之前|以前|前))?"
)
_TIME_VALUE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(秒钟?|分钟|分)")
_SPEED_LIMIT_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:km\s*/\s*h|KM\s*/\s*H|公里\s*/\s*小时|千米\s*/\s*小时|公里每小时|迈)"
)
_SPEED_CLAUSE_HINT_RE = re.compile(r"时速|限速|车速|速度|不得超过|不超过|小于等于|低于|km/h|公里/小时|千米/小时|公里每小时|迈")
_SINGLE_LEAD_VERB = (
    r"(?:去到|抵达|到达|找到|寻找|驶往|驶入|驶向|前往|开往|开到|开进|开入|去往|"
    r"停入|停进|停到|停至|停在|停放至|停放在|泊入|驶至|进入|去|到|找)"
)
_SECOND_LEAD_VERB = (
    r"(?:停入|停进|停到|停至|停在|停放至|停放在|泊入|驶入|进入|(?:停车|泊车)(?![场区位]))"
)
_LEAD_VERB_RE = re.compile(
    rf"^(?:请(?:驾车|开车|行驶)?)?({_SINGLE_LEAD_VERB}(?:(?:并|且|后|再)?{_SECOND_LEAD_VERB}|并)?)"
)
_TAIL_ACTION_RE = re.compile(r"(规范泊车|规范停车|安全停车|完成泊车|完成停车|停稳|停车|泊车)$")
_SLOT_NUM_RE = re.compile(r"(?:([A-Za-z]?\d+)\s*号?\s*停?车位|停?车位\s*([A-Za-z]?\d+))")
_UNIT_RE = re.compile(
    r"([一二三四五六七八九十\d]+(?:单元|号门|号口|楼)|[东西南北主副]?[出入]口|[东西南北正侧后]门|门诊部?|急诊部?|大厅)"
)


def join_ocr_lines(lines: Sequence[str]) -> str:
    """将多行标牌 OCR 文本智能拼接为标准一句，避免中文间插入多余空格。"""
    parts = [s.strip() for s in lines if s and s.strip()]
    if not parts:
        return ""
    out = parts[0]
    for nxt in parts[1:]:
        # 去除行首误识边框横杠（例如 PP-OCRv6 偶发的 "-30km/h" -> "30km/h"）
        nxt_clean = re.sub(r"^[-—_·•]+(?=\d+\s*[kK][mM])", "", nxt)
        # 英文/数字边界保留必要空格，中文间直接连接
        if re.search(r"[A-Za-z0-9]$", out) and re.match(r"^[A-Za-z]", nxt_clean):
            out = f"{out} {nxt_clean}"
        else:
            out = f"{out}{nxt_clean}"
    return out


def normalize_ocr_navigation_text(raw_text: str) -> str:
    """最小侵入式清洗 OCR 原文：修复常见标牌边框/单位误识但不破坏原始措辞。"""
    if "\n" in (raw_text or ""):
        s = join_ocr_lines((raw_text or "").splitlines())
    else:
        s = (raw_text or "").replace("\r", " ")
    s = re.sub(r"\s{2,}", " ", s).strip()
    # 修复 "-30km/h"、"—30km/h"、"30kn/h"、"30km／h" 以及高频形近字 "时遮"->"时速"
    s = re.sub(r"时[遮连]", "时速", s)
    s = re.sub(r"(?:(?<=超过)|(?<=等于)|(?<=低于)|(?<=限速)|(?<=^)|(?<=\s))[-—_]+(?=\d+\s*[kK][mMnN]\s*[/／\\]\s*[hH])", "", s)
    s = re.sub(r"(\d)\s*[kK][mMnN]\s*[/／\\]\s*[hH]", r"\1km/h", s)
    return s


def match_building_name(location_phrase: str, building_names: Sequence[str]) -> tuple[str | None, float]:
    """将地点短语与 `vla_extension.buildings` 真实名称对齐（子串优先，再按编辑距离兜底）。"""
    if not location_phrase or not building_names:
        return None, 0.0

    loc_compact = re.sub(r"\s+", "", location_phrase).upper()
    best_name: str | None = None
    best_score = 0.0

    for bname in building_names:
        b_compact = re.sub(r"\s+", "", bname).upper()
        if not b_compact:
            continue
        if b_compact in loc_compact:
            score = 0.90 + 0.10 * (len(b_compact) / max(len(loc_compact), len(b_compact)))
            if score > best_score:
                best_score = score
                best_name = bname
            continue
        win = len(b_compact)
        if len(loc_compact) >= win:
            for i in range(len(loc_compact) - win + 1):
                seg = loc_compact[i : i + win]
                # 保护楼栋字母/数字不串楼
                if re.findall(r"[0-9A-Za-z]+", seg) != re.findall(r"[0-9A-Za-z]+", b_compact):
                    continue
                sim = levenshtein_similarity(seg, b_compact)
                if sim > best_score:
                    best_score = sim
                    best_name = bname
        else:
            if re.findall(r"[0-9A-Za-z]+", loc_compact) == re.findall(r"[0-9A-Za-z]+", b_compact):
                sim = levenshtein_similarity(loc_compact, b_compact)
                if sim > best_score:
                    best_score = sim
                    best_name = bname

    if best_score < 0.50:
        return None, best_score
    return best_name, best_score


def correct_building_typo_in_text(text: str, building_names: Sequence[str]) -> str:
    """保守建筑名纠错：已命中不改、字母/数字编号绝不改、全局只做唯一最小编辑距离替换。"""
    if not text or not building_names:
        return text
    valid_names = [b.strip() for b in building_names if len(b.strip()) >= 3]
    if any(b in text for b in valid_names):
        return text

    best_match: tuple[int, int, int, str] | None = None
    for b_clean in valid_names:
        win = len(b_clean)
        max_edit = 2 if win >= 7 else (1 if win >= 4 else 0)
        if max_edit <= 0 or len(text) < win:
            continue
        b_alnum = re.findall(r"[0-9A-Za-z]+", b_clean.upper())
        for i in range(len(text) - win + 1):
            seg = text[i : i + win]
            if re.findall(r"[0-9A-Za-z]+", seg.upper()) != b_alnum:
                continue
            d = levenshtein_distance(seg, b_clean)
            if 0 < d <= max_edit:
                cand = (d, -win, i, b_clean)
                if best_match is None or cand < best_match:
                    best_match = cand

    if best_match is None:
        return text
    _, neg_win, idx, b_clean = best_match
    return text[:idx] + b_clean + text[idx - neg_win :]


def _split_clauses_with_sep(text: str) -> list[tuple[str, str]]:
    """按逗号/分号拆为 [(clause_text, trailing_sep), ...]；即使 OCR 漏读逗号也能在“并且全程/行驶全程”处自动切分。"""
    s = text.rstrip("。.")
    # 若 OCR 漏掉逗号（如“空的停车位并且全程不得超过30km/h”），在限速连接词前补虚拟分句切点
    if not re.search(r"[，,；;]", s):
        s = re.sub(r"(?=(?:并且|且)?(?:全程|行驶全程))", "，", s, count=1)
    parts = re.split(r"([，,；;])", s)
    out: list[tuple[str, str]] = []
    i = 0
    while i < len(parts):
        c = parts[i].strip()
        sep = parts[i + 1] if i + 1 < len(parts) else ""
        if c:
            out.append((c, sep))
        i += 2
    return out


def parse_navigation_text(
    raw_text: str,
    building_names: Sequence[str] = (),
) -> ParsedNavigationTask | None:
    """语序无关 2.1 任务语义拆分器：兼容任意句式并对齐附录 A.4 1.000 满分切分。"""
    cleaned = normalize_ocr_navigation_text(raw_text)
    if not cleaned:
        return None
    if building_names:
        cleaned = correct_building_typo_in_text(cleaned, building_names)

    # 1) 全句定位时间短语（无论出现在句首、句中还是第二分句）
    time_phrase = ""
    m_time = _TIME_SPAN_RE.search(cleaned)
    if m_time:
        time_phrase = m_time.group(0).strip()

    time_limit_s = 100.0
    m_tv = _TIME_VALUE_RE.search(time_phrase or cleaned)
    if m_tv:
        val = float(m_tv.group(1))
        time_limit_s = val * 60.0 if m_tv.group(2).startswith("分") else val

    # 2) 解析速度上限（默认 30 km/h）
    speed_limit_kmh = 30.0
    m_spd = _SPEED_LIMIT_RE.search(cleaned)
    if m_spd:
        speed_limit_kmh = float(m_spd.group(1))

    # 3) 分句并识别“目的地主分句”与“限速/附加约束分句”
    clauses = _split_clauses_with_sep(cleaned)
    if not clauses:
        return None

    nav_clause_idx = 0
    if len(clauses) > 1:
        def _is_pure_constraint(cl: str) -> bool:
            cl_wo_time = _TIME_SPAN_RE.sub("", cl).strip()
            has_spd = bool(_SPEED_CLAUSE_HINT_RE.search(cl_wo_time))
            has_loc = bool(
                re.search(r"门口|车位|栋|座|楼|医院|单元|广场|学院|园区|区域|入口|出口|号门|号口|大厅|馆|中心|站|库", cl_wo_time)
                or (building_names and match_building_name(cl_wo_time, building_names)[0] is not None)
            )
            return (not cl_wo_time) or (has_spd and not has_loc)

        for idx, (cl, _) in enumerate(clauses):
            if not _is_pure_constraint(cl):
                nav_clause_idx = idx
                break

    nav_raw, nav_sep = clauses[nav_clause_idx]
    other_clauses = [cl for idx, (cl, _) in enumerate(clauses) if idx != nav_clause_idx]

    # 从主分句中剥离内嵌时间短语，再抽取前导动词 / 地点 / 尾部动作
    nav_wo_time = _TIME_SPAN_RE.sub("", nav_raw, count=1).strip(" ，,") if time_phrase and time_phrase in nav_raw else nav_raw
    lead_verb = ""
    tail_action = ""
    loc_body = nav_wo_time

    m_lead = _LEAD_VERB_RE.match(loc_body)
    if m_lead:
        lead_verb = m_lead.group(1)
        loc_body = loc_body[m_lead.end() :].strip()
    m_tail = _TAIL_ACTION_RE.search(loc_body)
    if m_tail:
        tail_action = m_tail.group(1)
        loc_body = loc_body[: m_tail.start()].strip()

    location_phrase = loc_body.strip()

    # 其余分句若夹带时间短语（如“要求在80秒内到达且车速不超过25km/h”），剥离纯时间前缀保留动作与限速
    cleaned_others: list[str] = []
    for oc in other_clauses:
        oc_s = _TIME_SPAN_RE.sub("", oc, count=1).strip(" ，,") if (time_phrase and time_phrase in oc and time_phrase not in nav_raw) else oc
        if oc_s:
            cleaned_others.append(oc_s)

    if lead_verb and tail_action:
        action_head = f"{lead_verb}{tail_action}" if lead_verb.endswith("并") else f"{lead_verb}并{tail_action}"
    else:
        action_head = lead_verb or tail_action

    sep_char = nav_sep or "，"
    if action_head and cleaned_others:
        action_phrase = f"{action_head}{sep_char}{'，'.join(cleaned_others)}"
    elif action_head:
        action_phrase = action_head
    else:
        action_phrase = "，".join(cleaned_others)

    # 4) 子任务类型、车位号、单元号与楼栋匹配
    slot_num: str | None = None
    m_slot = _SLOT_NUM_RE.search(location_phrase)
    if m_slot:
        slot_num = m_slot.group(1) or m_slot.group(2)

    if re.search(r"空(?:的|闲)?停?车位", location_phrase) and slot_num is None:
        task_kind = "empty_slot"
    elif slot_num is not None or ("车位" in location_phrase and "门口" not in location_phrase):
        task_kind = "named_slot"
    else:
        task_kind = "doorway"

    m_unit = _UNIT_RE.search(location_phrase)
    unit_name = m_unit.group(1) if m_unit else None
    matched_b, matched_score = match_building_name(location_phrase, building_names)

    return ParsedNavigationTask(
        ocr_text=cleaned,
        time_phrase=time_phrase,
        location_phrase=location_phrase,
        action_phrase=action_phrase,
        time_limit_s=time_limit_s,
        speed_limit_kmh=speed_limit_kmh,
        task_kind=task_kind,
        slot_number=slot_num,
        unit_name=unit_name,
        matched_building_name=matched_b,
        matched_building_score=matched_score,
    )


# ==============================================================================
# 3. 任务 2.3：全泛化功能区合规规则 AST 解析器
# ==============================================================================
COLOR_KEYWORDS: dict[str, str] = {
    "红": "red",
    "蓝": "blue",
    "黄": "yellow",
    "绿": "green",
    "白": "white",
    "黑": "black",
    "橙": "orange",
    "紫": "purple",
    "灰": "gray",
    "粉": "pink",
    "青": "cyan",
    "银": "silver",
    "棕": "brown",
}

VEHICLE_TYPE_KEYWORDS: list[tuple[tuple[str, ...], str]] = [
    (("三轮车", "三轮", "三轮轿", "三轮摩托", "倒三轮", "电动三轮"), "tricycle"),
    (("货车", "卡车", "厢式车", "厢货", "大货", "皮卡", "拉货车"), "truck"),
    (("公交车", "公交", "大巴", "客车", "中巴", "校车", "班车"), "bus"),
    (("摩托车", "摩托", "机车"), "motorcycle"),
    (("自行车", "单车", "电动车", "电瓶车", "两轮车"), "bicycle"),
    (("特种车", "工程车", "救护车", "消防车", "警车", "环卫车", "叉车", "洒水车", "清扫车", "垃圾车", "吊车", "挖掘机", "作业车"), "special"),
    (("小轿车", "轿车", "小轿", "小桥车", "小桥", "桥车", "小箭车", "小带车", "小桶车", "小轿写", "小汽车", "私家车", "乘用车", "SUV", "suv", "越野车", "面包车", "微面", "商务车", "房车", "新能源车"), "car"),
]


@dataclass
class ComplianceRule:
    """单条功能区合规审查规则（支持单维度与“颜色+车型”联合条件、否定/排除极性翻转）。"""

    rule_code: str                                      # 原样保留规则编号（如 "R01" / "R02" / "R1"）
    raw_text: str                                       # 规则原文
    mode: str                                           # "ALLOW_ONLY" | "FORBID"
    colors: tuple[str, ...] = field(default_factory=tuple)         # 颜色约束集合（空表示不限颜色）
    vehicle_types: tuple[str, ...] = field(default_factory=tuple)  # 车型约束集合（空表示不限车型）
    forbid_unmarked: bool = False                       # 是否显式禁止无贴纸/未贴标车辆
    color_source: str = "any"                           # "sticker" | "body" | "any"
    clip_prompts: tuple[str, ...] = field(default_factory=tuple)  # 可选开放词汇英文视觉提示（供 MobileCLIP2-S0 零样本匹配）

    @property
    def feature_type(self) -> str:
        if self.colors and self.vehicle_types:
            return "COLOR_AND_TYPE"
        if self.colors:
            return "COLOR"
        if self.vehicle_types:
            return "VEHICLE_TYPE"
        return "UNMARKED"

    def violates(self, *, color: str | None = None, vehicle_type: str | None = None) -> bool:
        """判断车辆是否违反本条规则。

        - `FORBID` + (`colors`, `vehicle_types`) 同时非空（如 `R01 不允许蓝色小轿车`）：
          同时命中指定颜色 **且** 命中指定车型才算违规；
        - `ALLOW_ONLY` + (`colors`, `vehicle_types`) 同时非空（如 `仅允许蓝色小轿车停放`）：
          颜色不符 **或** 车型不符即算违规；
        - 单维度规则仅检查对应维度。
        """
        c_val = (color or "").strip().lower()
        t_val = (vehicle_type or "").strip().lower()
        # 颜色近义归一化（银色 <-> 灰色），提升跨车型反光变体鲁棒性
        def _color_match(val: str, allowed: tuple[str, ...]) -> bool:
            if val in allowed:
                return True
            if val in ("gray", "silver") and any(c in ("gray", "silver") for c in allowed):
                return True
            return False

        if self.forbid_unmarked:
            return c_val in ("", "none", "unmarked")

        if self.mode == "FORBID":
            color_hit = True
            if self.colors:
                if not c_val or c_val == "unknown":
                    return False
                color_hit = _color_match(c_val, self.colors)
            type_hit = True
            if self.vehicle_types:
                if not t_val or t_val == "unknown":
                    return False
                type_hit = t_val in self.vehicle_types
            return bool(self.colors or self.vehicle_types) and color_hit and type_hit

        # ALLOW_ONLY
        if self.colors:
            if not c_val or c_val == "unknown":
                return False
            if not _color_match(c_val, self.colors):
                return True
        if self.vehicle_types:
            if not t_val or t_val == "unknown":
                return False
            if t_val not in self.vehicle_types:
                return True
        return False


_RULE_CODE_RE = re.compile(r"^\s*([Rr]\d+|规则\s*\d+|\d+)[.、:：\s\-]*")


def _extract_colors(text: str) -> list[str]:
    found: list[str] = []
    # 兼容 "蓝色"、"蓝标"、"红车"、"白货车"、"绿三轮"、"红、黄标"、"蓝色小轿车"
    # 以及单字 OCR 误识如 "蓝售小轿车" / "红售小轿车"（颜色字 + 1 个非否定错字 + 明确车型/标识词）
    for zh, en in COLOR_KEYWORDS.items():
        if re.search(rf"{zh}(?:色|标|贴|识|车|轿|货|巴|卡|三|摩|单|皮|越|面|[、，,和与或/])", text) or re.search(
            rf"{zh}[^不非禁除无未有仅只\s，,。；;](?:小?轿车|小?桥车|小?箭车|小?带车|小?桶车|小?轿|小?桥|小?汽车|三轮|货车|卡车|大巴|客车|公交|摩托|自行|电动|特种|工程|车辆|标识|贴纸)",
            text,
        ):
            if en not in found:
                found.append(en)
    return found


def _extract_vehicle_types(text: str) -> list[str]:
    found: list[str] = []
    for kws, canonical in VEHICLE_TYPE_KEYWORDS:
        if any(kw in text for kw in kws):
            if canonical not in found:
                found.append(canonical)
    return found


def normalize_compliance_ocr_text(raw_text: str) -> str:
    """规范化规则牌 OCR 文本：修正 RO1->R01 / R0I->R01 形近字母误识，并自动拼接被换行拆开的孤立规则编号行（如 'R02\\n止三轮车'）。"""
    text = (raw_text or "").replace("\r", "\n").strip()
    if not text:
        return ""
    # 1) 修正规则编号里的形近字母与首字母 R->0/8 误识：RO1->R01, 001不允许->R01不允许, 801 不分许->R01 不分许, R001->R01
    text = re.sub(
        r"(?<![A-Za-z0-9])([Rr])\s*([OoQqDd])\s*(\d)",
        lambda m: f"R0{m.group(3)}",
        text,
    )
    text = re.sub(
        r"(?<![A-Za-z0-9])([Rr])\s*(\d)\s*([OoQqDdIl])(?![A-Za-z0-9])",
        lambda m: f"R{m.group(2)}{'0' if m.group(3).upper() in 'OQD' else '1'}",
        text,
    )
    text = re.sub(
        r"(?m)^\s*[08]\s*0\s*([1-9])(?=\s*(?:[.:：、\-]|\s)*(?:不允许|不充许|不分许|不知许|不命作|禁止|不得|严禁|不可|禁停|不准|仅允许|只允许|仅限|只能|只准|除|非|止|$))",
        r"R0\1",
        text,
    )
    text = re.sub(r"(?<![A-Za-z0-9])[Rr]\s*00([1-9])(?!\d)", r"R0\1", text)
    # 2) 将孤立规则编号行（如单独一行 'R02'）与紧随其后的规则正文行拼接
    raw_lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    merged_lines: list[str] = []
    i = 0
    while i < len(raw_lines):
        ln = raw_lines[i]
        if re.fullmatch(r"[Rr]\s*\d+", ln) and (i + 1) < len(raw_lines) and not re.match(r"^[Rr]\s*\d+", raw_lines[i + 1]):
            merged_lines.append(f"{ln.upper().replace(' ', '')} {raw_lines[i + 1]}")
            i += 2
        else:
            merged_lines.append(ln)
            i += 1
    return "\n".join(merged_lines)


def parse_compliance_rules(raw_text: str) -> list[ComplianceRule]:
    """将入口规则牌文本解析为一条或多条 `ComplianceRule`（原样保留 `R01`/`R02` 编号）。"""
    text = normalize_compliance_ocr_text(raw_text)
    if not text:
        return []

    raw_chunks: list[str] = []
    for part in re.split(r"[\n。；;]+", text):
        p = part.strip()
        if not p:
            continue
        subparts = [sp.strip() for sp in re.split(r"(?=(?<![A-Za-z0-9])[Rr]\d+(?!\d))", p) if sp.strip()]
        raw_chunks.extend(subparts)

    rules: list[ComplianceRule] = []
    auto_idx = 0
    for chunk in raw_chunks:
        colors = _extract_colors(chunk)
        vtypes = _extract_vehicle_types(chunk)
        unmarked = bool(re.search(r"无贴纸|未贴标|无标识|未贴纸", chunk))
        if not colors and not vtypes and not unmarked:
            continue

        is_allow_only = bool(re.search(r"仅允许|只允许|仅限|只能|只准|仅可|专供", chunk))
        is_forbid = bool(
            re.search(r"不得|禁止|不允许|不充许|严禁|不可|禁停|不准|[赎输禁第].?止|不分许|不知许|不命作", chunk)
            or re.search(
                r"(?:^|[Rr]\d+[\s.、:：\-]*)止(?=(?:小?轿车|小?汽车|三轮|货车|卡车|大巴|客车|公交|摩托|自行|电动|特种|工程|车辆|[红蓝黄绿白黑橙紫灰粉青银棕]))",
                chunk,
            )
        )
        has_exclusion = bool(re.search(r"除.{1,16}(?:以?外|之外)|非(?:[\u4e00-\u9fff]{1,8})", chunk))
        if not is_allow_only and not is_forbid:
            continue

        # 极性判定：
        # - "除蓝色外禁止停放" / "非蓝色不得停放" => 逻辑等价于 ALLOW_ONLY(blue)
        # - "仅允许..." => ALLOW_ONLY
        # - 其余含禁止/不允许/不得 => FORBID
        if is_forbid and has_exclusion and not unmarked:
            mode = "ALLOW_ONLY"
        elif is_allow_only and not is_forbid:
            mode = "ALLOW_ONLY"
        else:
            mode = "FORBID"

        auto_idx += 1
        m_code = _RULE_CODE_RE.match(chunk)
        if m_code:
            raw_code = m_code.group(1).replace(" ", "")
            if raw_code.upper().startswith("R"):
                digits = re.sub(r"\D+", "", raw_code)
                if len(digits) >= 3 and digits.startswith("00") and int(digits) <= 9:
                    rule_code = f"R{int(digits):02d}"
                else:
                    rule_code = raw_code.upper()  # 原样保留 R01 / R02 / R1！
            else:
                num = re.sub(r"\D+", "", raw_code) or str(auto_idx)
                m_r0x = re.fullmatch(r"[08]0([1-9])", num)
                if m_r0x:
                    rule_code = f"R0{m_r0x.group(1)}"
                elif num.startswith("0") and 1 <= int(num) <= 9:
                    rule_code = f"R{int(num):02d}"
                else:
                    rule_code = f"R{int(num)}" if num.isdigit() and int(num) > 0 else f"R{num}"
        else:
            rule_code = f"R{auto_idx:02d}"

        # 判断颜色来源是明确指“贴纸/标识”还是车身颜色（如“蓝色小轿车” vs “贴蓝色标识的车辆”）
        if re.search(r"贴纸|标识|标签|蓝标|红标|黄标|绿标|蓝贴|红贴|黄贴|绿贴", chunk):
            color_source = "sticker"
        elif colors and vtypes:
            color_source = "body"
        else:
            color_source = "any"

        rules.append(
            ComplianceRule(
                rule_code=rule_code,
                raw_text=chunk,
                mode=mode,
                colors=tuple(colors),
                vehicle_types=tuple(vtypes),
                forbid_unmarked=unmarked,
                color_source=color_source,
            )
        )
    return rules
