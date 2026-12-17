from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from vla_scenarios.tools.auto_eval_suite import (
    analyze_recorded_run,
    audit_historical_logs,
    record_platform_score,
    update_suite_dashboard,
)
from vla_scenarios.tools.recorder import RunRecorder


class _FakeEnum:
    def __init__(self, value: int) -> None:
        self.value = value


class _StubOCR:
    def __init__(self, mapping: dict[int, tuple[str | None, float]] | None = None) -> None:
        self.calls = 0
        self.mapping = mapping or {}

    def read_vehicle_sticker(
        self,
        bgr: np.ndarray,
        car_bbox: tuple[int, int, int, int],
        *,
        plaque_box=None,
        expected_prefix: str | None = None,
        far_recall: bool = False,
    ) -> tuple[str | None, float, str]:
        self.calls += 1
        # 根据画面均值编码简单区分或默认返回 B-01
        mean_b = int(round(float(bgr[:, :, 0].mean())))
        if mean_b in self.mapping:
            sid, sc = self.mapping[mean_b]
            return sid, sc, "roof"
        return None, 0.0, ""


class AutoEvalSuiteTests(unittest.TestCase):
    def test_audit_historical_logs_detects_randomization_and_kinematics(self) -> None:
        log22_a = "\n".join(
            [
                "[VLA MAIN] 已连接 VLA 场景 | 任务=2.2 (2.2_illegal_parking) | chassis=high_gain | YOLO=GPU:CUDAx2 | OCR=GPU:CUDA | buildings=0 | regions=2",
                "  [STATIC REG] id=16606 kind=NORMAL_PARKING pos=(26.20,0.00) L=30.00 W=6.00 ori_z=0.0°",
                "  [STATIC REG] id=16846 kind=RESTRICTED_PARKING pos=(26.20,21.90) L=30.00 W=30.00 ori_z=0.0°",
                "[2.2 FINAL REPORT] t=160.00s | 静态目标车=2",
                "  track#01 pos=(17.1,23.0) id=B-01(sc=3.80) no_park=True norm=False straddle=False => ILLEGAL",
                "  track#02 pos=(34.5,26.4) id=None(sc=0.00) no_park=True norm=False straddle=False => ILLEGAL",
                "[2.2 SUBMIT] violating_sticker_ids = ['B-01']",
                "[VLA SUBMIT] t=160.00s 首次携带 VLAExtensionOutput 上报！",
                "[VLA DONE] 总帧数=2400 | 峰值速度=15.10 km/h (红线 30) | 峰值|a|=2.60 m/s² (raw=3.90, vec3d=4.10, 红线 5.0) | CSV=a.csv | LOG=a.log",
            ]
        )
        log22_b = "\n".join(
            [
                "[VLA MAIN] 已连接 VLA 场景 | 任务=2.2 (2.2_illegal_parking) | chassis=high_gain | YOLO=GPU:CUDAx2 | OCR=GPU:CUDA | buildings=0 | regions=2",
                "  [STATIC REG] id=16606 kind=NORMAL_PARKING pos=(26.20,0.00) L=30.00 W=6.00 ori_z=0.0°",
                "  [STATIC REG] id=16846 kind=RESTRICTED_PARKING pos=(26.20,21.90) L=30.00 W=30.00 ori_z=0.0°",
                "[2.2 FINAL REPORT] t=162.00s | 静态目标车=2",
                "  track#03 pos=(25.8,33.3) id=B-01(sc=9.20) no_park=True norm=False straddle=False => ILLEGAL",
                "  track#04 pos=(37.7,22.4) id=B-04(sc=3.80) no_park=True norm=False straddle=False => ILLEGAL",
                "[2.2 SUBMIT] violating_sticker_ids = ['B-01', 'B-04']",
                "[VLA SUBMIT] t=162.00s 首次携带 VLAExtensionOutput 上报！",
                "[VLA DONE] 总帧数=2450 | 峰值速度=10.65 km/h (红线 30) | 峰值|a|=2.82 m/s² (raw=4.03, vec3d=4.42, 红线 5.0) | CSV=b.csv | LOG=b.log",
            ]
        )
        log23_a = "\n".join(
            [
                "[VLA MAIN] 已连接 VLA 场景 | 任务=2.3 (2.3_function_zone) | chassis=high_gain | YOLO=GPU:CUDAx2 | OCR=GPU:CUDA | buildings=0 | regions=1",
                "  [STATIC REG] id=17532 kind=FUNCTION_ZONE pos=(0.00,0.00) L=50.00 W=50.00 ori_z=0.0°",
                "[2.3 RULES LOCKED] t=9.00s | [('R01', 'FORBID', ('red',), ('car',)), ('R02', 'FORBID', (), ('tricycle',))]",
                "  track#02 pos=(16.4,0.1) id=C-06(sc=2.37) body=green type=tricycle vlm=1 in_fz=True",
                "  [RULE R01] 'R01 不允许红色小轿车' => []",
                "  [RULE R02] 'R02 禁止三轮车' => ['C-06']",
                "[VLA SUBMIT] t=93.52s 首次携带 VLAExtensionOutput 上报！",
                "[VLA DONE] 总帧数=1310 | 峰值速度=10.02 km/h (红线 30) | 峰值|a|=2.89 m/s² (raw=7.00, vec3d=7.37, 红线 5.0) | CSV=c.csv | LOG=c.log",
            ]
        )
        log23_b = "\n".join(
            [
                "[VLA MAIN] 已连接 VLA 场景 | 任务=2.3 (2.3_function_zone) | chassis=high_gain | YOLO=GPU:CUDAx2 | OCR=GPU:CUDA | buildings=0 | regions=1",
                "  [STATIC REG] id=17532 kind=FUNCTION_ZONE pos=(0.00,0.00) L=50.00 W=50.00 ori_z=0.0°",
                "[2.3 RULES LOCKED] t=6.05s | [('R01', 'FORBID', ('blue',), ('car',)), ('R02', 'FORBID', (), ('tricycle',))]",
                "  track#06 pos=(7.0,-17.6) id=C-04(sc=7.00) body=blue type=car vlm=4 in_fz=True",
                "  [RULE R01] 'R01不允许蓝色小轿车' => ['C-04']",
                "  [RULE R02] 'R02 禁止三轮车' => []",
                "[VLA SUBMIT] t=169.73s 首次携带 VLAExtensionOutput 上报！",
                "[VLA DONE] 总帧数=2576 | 峰值速度=11.45 km/h (红线 30) | 峰值|a|=2.48 m/s² (raw=3.52, vec3d=3.77, 红线 5.0) | CSV=d.csv | LOG=d.log",
            ]
        )

        with tempfile.TemporaryDirectory() as td:
            ldir = Path(td)
            (ldir / "vla_2.2_20261215_214026.log").write_text(log22_a, encoding="utf-8")
            (ldir / "vla_2.2_20261215_215517.log").write_text(log22_b, encoding="utf-8")
            (ldir / "vla_2.3_20261215_135216.log").write_text(log23_a, encoding="utf-8")
            (ldir / "vla_2.3_20261215_212413.log").write_text(log23_b, encoding="utf-8")

            audit = audit_historical_logs(ldir)
            self.assertEqual(audit["total_logs_parsed"], 4)
            g22 = audit["groups"]["2.2_REG_30x30"]
            self.assertTrue(g22["randomized"])
            self.assertTrue(g22["positions_changed"])
            self.assertTrue(g22["ids_changed"])
            self.assertEqual(g22["latest_runs"][0]["unread_static_tracks"], 1)

            g23 = audit["groups"]["2.3_FUNC_50x50"]
            self.assertTrue(g23["randomized"])
            self.assertTrue(g23["rules_changed"])

    def test_analyze_recorded_run_fast_path_visuals_and_unread_accounting(self) -> None:
        static_data = SimpleNamespace(
            vla_extension=SimpleNamespace(
                buildings=[],
                regions=[
                    SimpleNamespace(
                        id=16846,
                        name="no_park",
                        type=_FakeEnum(1),
                        pos_x=26.2,
                        pos_y=21.9,
                        length=30.0,
                        width=30.0,
                        ori_z=0.0,
                    )
                ],
            )
        )
        msg = SimpleNamespace(
            sensor=SimpleNamespace(
                ego_rgb_cams=[
                    SimpleNamespace(
                        id="0",
                        intrinsic_matrix=[160.0, 0.0, 160.0, 0.0, 160.0, 120.0, 0.0, 0.0, 1.0],
                        orientation=SimpleNamespace(ori_z=0.0),
                        image_width=320,
                        image_height=240,
                        position=SimpleNamespace(x=1.5, y=0.0, z=1.9),
                        fov=90.0,
                    )
                ]
            )
        )
        # 一帧前方可见两台车（间距 4.0m > 2.4m）：自车在 (16, 22), yaw=0° 朝 +x：
        # 车1 在 (26.0, 20.5)，车2 在 (26.0, 24.5)
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        img[:, :, 0] = 50
        frames = [SimpleNamespace(id="0", frame=img)]

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            rec_dir = td_p / "rec_22"
            rec = RunRecorder(rec_dir, period_s=0.0, jpeg_quality=90, queue_max=8)
            rec.write_static(static_data, task_kind="2.2", sub_scene_name="unit_22")
            obs = SimpleNamespace(
                used_time=10.0,
                scene_name="unit_22",
                ego=SimpleNamespace(x=16.0, y=22.0, z=0.0, yaw=0.0, speed=2.0, accel_lon=0.1),
            )
            rec.maybe_record(frame_id=10, msg=msg, obs=obs, frames=frames, state="PATROL", reason="test")
            rec.close(timeout_s=3.0)

            snap = {
                "schema_version": 1,
                "task_kind": "2.2",
                "sub_scene_name": "unit_22",
                "used_time": 120.0,
                "metrics": {"overspeed": False, "over_accel": False, "collision": False},
                "regions": [],
                "rules": [],
                "submission": {"violating_sticker_ids": ["B-01"], "violations": [], "violations_by_rule": {}},
                "tracks": [
                    {
                        "track_id": 1,
                        "x": 26.0,
                        "y": 20.5,
                        "is_moving_npc": False,
                        "seen_frames": 30,
                        "best_depth_m": 4.5,
                        "has_plaque_hits": 5,
                        "best_id": "B-01",
                        "best_id_score": 2.4,
                        "id_votes": {"B-01": 2.4},
                        "far_id_votes": {},
                        "zone": {"illegal_parking": True, "in_restricted": True},
                    },
                    {
                        "track_id": 2,
                        "x": 26.0,
                        "y": 24.5,
                        "is_moving_npc": False,
                        "seen_frames": 24,
                        "best_depth_m": 3.5,
                        "has_plaque_hits": 0,
                        "best_id": None,
                        "best_id_score": 0.0,
                        "id_votes": {},
                        "far_id_votes": {},
                        "zone": {"illegal_parking": True, "in_restricted": True},
                    },
                ],
            }
            snap_path = td_p / "snap.json"
            snap_path.write_text(json.dumps(snap), encoding="utf-8")

            # stub OCR 返回 None，使 track#1 走 live_high_conf -> B-01，track#2 走 UNREAD_T02 计入漏报
            diag = analyze_recorded_run(
                rec_dir,
                snapshot_path=snap_path,
                allow_cpu=True,
                ocr_engine=_StubOCR(),
            )
            self.assertTrue((rec_dir / "bev_overview.png").is_file())
            self.assertGreater((rec_dir / "bev_overview.png").stat().st_size, 1000)
            self.assertTrue((rec_dir / "vehicles_contact_sheet.jpg").is_file())
            self.assertGreater((rec_dir / "vehicles_contact_sheet.jpg").stat().st_size, 1000)
            self.assertTrue((rec_dir / "auto_gt.json").is_file())
            self.assertTrue((rec_dir / "auto_diag.json").is_file())

            gt_data = json.loads((rec_dir / "auto_gt.json").read_text(encoding="utf-8"))
            self.assertEqual(gt_data["violating_sticker_ids"], ["B-01", "UNREAD_T02"])
            # 1 hit / (2 GT, 1 Pred) -> F1 = 2/3 < 1.0，绝不虚高满分！
            self.assertAlmostEqual(diag["score"]["f1"], 2.0 / 3.0, places=3)
            tags = {d["sticker_id"]: d["tag"] for d in diag["diagnostics"]}
            self.assertEqual(tags["B-01"], "OK")
            self.assertEqual(tags["UNREAD_T02"], "MISSED_NEVER_READ")

            # 验证看板生成与平台分登记
            scores_file = td_p / "platform_scores.json"
            record_platform_score("2.2_scene_1", 750.0, screenshot="shot.png", note="test", scores_path=scores_file)
            out_md = td_p / "auto_eval_report.md"
            out_json = td_p / "auto_eval_report.json"
            dash = update_suite_dashboard(
                logs_dir=td_p,
                search_roots=(td_p,),
                scores_path=scores_file,
                out_md=out_md,
                out_json=out_json,
            )
            self.assertTrue(out_md.is_file())
            self.assertTrue(out_json.is_file())
            md_txt = out_md.read_text(encoding="utf-8")
            self.assertIn("750.0", md_txt)
            self.assertIn("MISSED_NEVER_READ", md_txt)
            self.assertEqual(dash["failure_tag_counts"]["MISSED_NEVER_READ"], 1)

    def test_single_instance_lock_prevents_duplicate_bind(self) -> None:
        from vla_scenarios.main import _acquire_single_instance_lock

        sock1 = _acquire_single_instance_lock(port=0)
        self.assertIsNotNone(sock1)
        assert sock1 is not None
        try:
            bound_port = sock1.getsockname()[1]
            sock2 = _acquire_single_instance_lock(port=bound_port)
            self.assertIsNone(sock2)
        finally:
            sock1.close()

        sock3 = _acquire_single_instance_lock(port=bound_port)
        self.assertIsNotNone(sock3)
        if sock3 is not None:
            sock3.close()


if __name__ == "__main__":
    unittest.main()
