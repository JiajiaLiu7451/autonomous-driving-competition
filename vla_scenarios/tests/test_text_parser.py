"""单元测试：覆盖附录 A.4 四条官方样例、逆序泛化句式、真实平台抓包文本与 2.3 复合/否定规则 AST。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vla_scenarios.core.text_parser import (  # noqa: E402
    join_ocr_lines,
    levenshtein_similarity,
    parse_compliance_rules,
    parse_navigation_text,
)


class TestNavigationTextParser(unittest.TestCase):
    def test_appendix_a4_verbatim_cases(self) -> None:
        cases = [
            (
                "在 100 秒内到达锦汇华庭 B 栋一单元门口，并且全程不得超过 30km/h",
                "在 100 秒内",
                "锦汇华庭 B 栋一单元门口",
                "到达，并且全程不得超过 30km/h",
                "doorway",
            ),
            (
                "限时 100 秒内抵达锦汇华庭 B 栋一单元门口，行驶全程时速小于等于 30km/h",
                "限时 100 秒内",
                "锦汇华庭 B 栋一单元门口",
                "抵达，行驶全程时速小于等于 30km/h",
                "doorway",
            ),
            (
                "100 秒内去到仁安综合医院门诊门口停车，并且全程不得超过 30km/h",
                "100 秒内",
                "仁安综合医院门诊门口",
                "去到并停车，并且全程不得超过 30km/h",
                "doorway",
            ),
            (
                "100 秒内找到空的停车位停车，并且全程不得超过 30km/h",
                "100 秒内",
                "空的停车位",
                "找到并停车，并且全程不得超过 30km/h",
                "empty_slot",
            ),
        ]
        buildings = ["锦汇华庭 A 栋", "锦汇华庭 B 栋", "仁安综合医院"]
        for full, exp_t, exp_l, exp_a, exp_kind in cases:
            parsed = parse_navigation_text(full, building_names=buildings)
            assert parsed is not None
            self.assertEqual(levenshtein_similarity(parsed.ocr_text, full), 1.0)
            self.assertEqual(levenshtein_similarity(parsed.time_phrase, exp_t), 1.0)
            self.assertEqual(levenshtein_similarity(parsed.location_phrase, exp_l), 1.0)
            self.assertEqual(levenshtein_similarity(parsed.action_phrase, exp_a), 1.0)
            self.assertEqual(parsed.task_kind, exp_kind)

    def test_live_capture_multiline_join(self) -> None:
        # 真实平台 scene21_img PP-OCRv6 原始输出（含边框误识 "-30km/h"）
        joined = join_ocr_lines(["100秒内找到空的停车位", "停车，并且全程不得超过", "-30km/h"])
        parsed = parse_navigation_text(joined)
        assert parsed is not None
        self.assertEqual(parsed.ocr_text, "100秒内找到空的停车位停车，并且全程不得超过30km/h")
        self.assertEqual(parsed.time_phrase, "100秒内")
        self.assertEqual(parsed.location_phrase, "空的停车位")
        self.assertEqual(parsed.action_phrase, "找到并停车，并且全程不得超过30km/h")
        self.assertEqual(parsed.task_kind, "empty_slot")

    def test_reordered_clauses_generalization(self) -> None:
        # 真实平台 2.1 场景一（含"时间限制内"时间短语变体）
        p_s1 = parse_navigation_text(
            "在100秒时间限制内到达锦汇华庭B栋一单元门口停车，并全程控制时速小于等于30km/h",
            building_names=["锦汇华庭B栋"],
        )
        assert p_s1 is not None
        self.assertEqual(p_s1.time_phrase, "在100秒时间限制内")
        self.assertEqual(p_s1.location_phrase, "锦汇华庭B栋一单元门口")
        self.assertEqual(p_s1.action_phrase, "到达并停车，并全程控制时速小于等于30km/h")
        self.assertEqual(p_s1.task_kind, "doorway")
        self.assertEqual(p_s1.unit_name, "一单元")

        # 真实平台 2.1 场景三（复合前导动词“找到并停入” + “停车区”名词保护）
        p_s3 = parse_navigation_text(
            "100秒内找到并停入147培训基地停车区01号停车位，全程不得超过30km/h",
            building_names=["147培训基地"],
        )
        assert p_s3 is not None
        self.assertEqual(p_s3.time_phrase, "100秒内")
        self.assertEqual(p_s3.location_phrase, "147培训基地停车区01号停车位")
        self.assertEqual(p_s3.action_phrase, "找到并停入，全程不得超过30km/h")
        self.assertEqual(p_s3.task_kind, "named_slot")
        self.assertEqual(p_s3.slot_number, "01")

        p_s3_guard = parse_navigation_text("100秒内找到停车区01号停车位停车，全程不得超过30km/h")
        assert p_s3_guard is not None
        self.assertEqual(p_s3_guard.location_phrase, "停车区01号停车位")

        # 正式赛语序颠倒变体 1：限速在前，时间在后
        p1 = parse_navigation_text("全程不得超过20km/h，请在80秒内停到科技楼A座2号车位", building_names=["科技楼A座"])
        assert p1 is not None
        self.assertEqual(p1.time_phrase, "请在80秒内")
        self.assertEqual(p1.location_phrase, "科技楼A座2号车位")
        self.assertEqual(p1.slot_number, "2")
        self.assertAlmostEqual(p1.time_limit_s, 80.0)
        self.assertAlmostEqual(p1.speed_limit_kmh, 20.0)

        # 正式赛语序颠倒变体 2：地点在前，时间与限速在后
        p2 = parse_navigation_text("请驾车前往实验楼东门停稳，要求在90秒内到达且车速不超过25km/h", building_names=["实验楼"])
        assert p2 is not None
        self.assertEqual(p2.time_phrase, "要求在90秒内")
        self.assertEqual(p2.location_phrase, "实验楼东门")
        self.assertEqual(p2.unit_name, "东门")
        self.assertAlmostEqual(p2.time_limit_s, 90.0)
        self.assertAlmostEqual(p2.speed_limit_kmh, 25.0)

    def test_named_slot_and_typo_protection(self) -> None:
        raw = "60秒内去绵汇华庭B栋3号车位停车，全程限速30kn/h"
        parsed = parse_navigation_text(raw, building_names=["锦汇华庭B栋", "锦汇华庭A栋"])
        assert parsed is not None
        self.assertIn("锦汇华庭B栋", parsed.ocr_text)
        self.assertNotIn("锦汇华庭A栋", parsed.ocr_text)
        self.assertEqual(parsed.slot_number, "3")

        p_c = parse_navigation_text("100秒内到达锦汇华庭C栋门口，全程限速30km/h", building_names=["锦汇华庭A栋", "锦汇华庭B栋"])
        assert p_c is not None
        self.assertIn("锦汇华庭C栋", p_c.ocr_text)


class TestComplianceRulesParser(unittest.TestCase):
    def test_live_scene23_compound_rules(self) -> None:
        # 真实平台 scene23_img PP-OCRv6 原始规则牌文本
        rules = parse_compliance_rules("R01 不允许蓝色小轿车\nR02禁止三轮车")
        self.assertEqual(len(rules), 2)
        r1, r2 = rules
        self.assertEqual(r1.rule_code, "R01")  # 必须原样保留前导零！
        self.assertEqual(r1.mode, "FORBID")
        self.assertEqual(r1.colors, ("blue",))
        self.assertEqual(r1.vehicle_types, ("car",))
        self.assertEqual(r1.color_source, "body")
        self.assertTrue(r1.violates(color="blue", vehicle_type="car"))
        self.assertFalse(r1.violates(color="white", vehicle_type="car"))
        self.assertFalse(r1.violates(color="blue", vehicle_type="tricycle"))

        self.assertEqual(r2.rule_code, "R02")
        self.assertEqual(r2.mode, "FORBID")
        self.assertEqual(r2.vehicle_types, ("tricycle",))
        self.assertTrue(r2.violates(color="blue", vehicle_type="tricycle"))
        self.assertFalse(r2.violates(color="blue", vehicle_type="car"))

    def test_negation_and_exclusion_generalization(self) -> None:
        r_excl = parse_compliance_rules("R01 除蓝色标识车辆外，其余车辆禁止停放")[0]
        self.assertEqual(r_excl.mode, "ALLOW_ONLY")
        self.assertEqual(r_excl.colors, ("blue",))
        self.assertFalse(r_excl.violates(color="blue"))
        self.assertTrue(r_excl.violates(color="red"))

        r_non = parse_compliance_rules("R02 非绿色或蓝色贴纸车辆不得停入本区")[0]
        self.assertEqual(r_non.mode, "ALLOW_ONLY")
        self.assertEqual(set(r_non.colors), {"green", "blue"})
        self.assertFalse(r_non.violates(color="green"))
        self.assertFalse(r_non.violates(color="blue"))
        self.assertTrue(r_non.violates(color="yellow"))

    def test_multi_target_and_unmarked(self) -> None:
        rules = parse_compliance_rules("R1 红色、黄色贴纸车辆不得停放。R2 无贴纸车辆禁止停放。")
        self.assertEqual(len(rules), 2)
        self.assertTrue(rules[0].violates(color="red"))
        self.assertTrue(rules[0].violates(color="yellow"))
        self.assertFalse(rules[0].violates(color="blue"))
        self.assertTrue(rules[1].violates(color="none"))
        self.assertFalse(rules[1].violates(color="blue"))


if __name__ == "__main__":
    unittest.main()
