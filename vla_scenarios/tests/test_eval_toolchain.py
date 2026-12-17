from __future__ import annotations

import contextlib
import io
import json
import math
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from vla_scenarios.config import VLAConfig
from vla_scenarios.tests.replay_captures import (
    _load_cams,
    _load_records,
    _load_regions_and_buildings,
    _read_frames,
)
from vla_scenarios.tools.recorder import RunRecorder
from vla_scenarios.tools.run_snapshot import dump_run_snapshot
from vla_scenarios.tools.score_run import format_report, main as score_run_main, score_snapshot


class _FakeEnum:
    def __init__(self, value: int) -> None:
        self.value = value


def _make_static_and_msg() -> tuple[Any, Any]:
    static_data = SimpleNamespace(
        vla_extension=SimpleNamespace(
            buildings=[],
            regions=[
                SimpleNamespace(
                    id=16846,
                    name="no_park",
                    type=_FakeEnum(1),  # RESTRICTED_PARKING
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
                    id="cam_front",
                    intrinsic_matrix=[160.0, 0.0, 80.0, 0.0, 160.0, 60.0, 0.0, 0.0, 1.0],
                    orientation=SimpleNamespace(ori_z=0.0),
                    image_width=160,
                    image_height=120,
                    position=SimpleNamespace(x=1.5, y=0.0, z=1.4),
                    fov=90.0,
                )
            ]
        )
    )
    return static_data, msg


def _make_fake_track(
    *,
    track_id: int,
    x: float,
    y: float,
    best_id: str | None,
    score: float,
    seen_frames: int = 20,
    best_depth_m: float = 5.0,
    has_plaque_hits: int = 2,
    is_moving_npc: bool = False,
    illegal_parking: bool = False,
    in_function_zone: bool = True,
    body_color: str = "blue",
    sticker_color: str = "blue",
    vehicle_type: str = "car",
    id_votes: dict[str, float] | None = None,
    far_id_votes: dict[str, float] | None = None,
) -> tuple[Any, dict[str, Any]]:
    votes = dict(id_votes or ({best_id: score} if best_id and score > 0 else {}))
    trk = SimpleNamespace(
        track_id=track_id,
        x=x,
        y=y,
        is_moving_npc=is_moving_npc,
        static_confirmed=not is_moving_npc,
        seen_frames=seen_frames,
        best_depth_m=best_depth_m,
        has_plaque_hits=has_plaque_hits,
        max_disp=0.1,
        vlm_scored_frames=1,
        id_votes=votes,
        far_id_votes=dict(far_id_votes or {}),
        best_id=lambda b=best_id, s=score: (b, s),
        best_body_color=lambda c=body_color: (c, 0.95),
        best_sticker_color=lambda c=sticker_color: (c, 0.95),
        best_vehicle_type=lambda vt=vehicle_type: (vt, 0.95),
    )
    zone = {
        "in_restricted": illegal_parking,
        "in_normal": not illegal_parking,
        "in_function_zone": in_function_zone,
        "is_straddling": False,
        "illegal_parking": illegal_parking,
    }
    return trk, zone


class EvalToolchainTests(unittest.TestCase):
    def test_recorder_roundtrip_with_replay_loaders(self) -> None:
        static_data, msg = _make_static_and_msg()
        img = np.zeros((120, 160, 3), dtype=np.uint8)
        img[:, :, 1] = 180
        frames = [SimpleNamespace(id="cam_front", frame=img)]

        with tempfile.TemporaryDirectory() as td:
            rec_dir = Path(td)
            rec = RunRecorder(rec_dir, period_s=0.2, jpeg_quality=90, queue_max=8)
            rec.write_static(static_data, task_kind="2.2", sub_scene_name="scene_22_unit")

            yaw = math.radians(35.5)
            accepted: list[bool] = []
            for fid, ut in enumerate((0.0, 0.05, 0.12, 0.20, 0.28, 0.40), start=1):
                obs = SimpleNamespace(
                    used_time=ut,
                    scene_name="scene_22_unit",
                    ego=SimpleNamespace(x=10.0 + ut, y=2.0, z=0.0, yaw=yaw, speed=3.5, accel_lon=0.2),
                )
                accepted.append(rec.maybe_record(frame_id=fid, msg=msg, obs=obs, frames=frames, state="PATROL", reason="ok"))
            rec.close(timeout_s=3.0)

            self.assertEqual(accepted, [True, False, False, True, False, True])
            self.assertEqual(rec.saved_frames, 3)
            self.assertEqual(rec.errors, 0)

            cfg = VLAConfig.from_env()
            cams = _load_cams(rec_dir)
            self.assertIn("cam_front", cams)
            self.assertEqual((cams["cam_front"].width, cams["cam_front"].height), (160, 120))

            _buildings, regions = _load_regions_and_buildings(rec_dir, cfg)
            self.assertEqual(len(regions), 1)
            self.assertEqual(regions[0].kind, "RESTRICTED_PARKING")

            records = _load_records(rec_dir)
            self.assertEqual(len(records), 3)
            self.assertAlmostEqual(records[1]["used_time"], 0.20, places=3)
            self.assertAlmostEqual(
                math.radians(float(records[0]["ego_calibrated"]["yaw_deg"])),
                yaw,
                places=3,
            )

            loaded_frames = _read_frames(rec_dir, records[0])
            self.assertEqual(len(loaded_frames), 1)
            self.assertEqual(loaded_frames[0].frame.shape, (120, 160, 3))

    def test_recorder_nonblocking_drop_on_full_queue(self) -> None:
        _, msg = _make_static_and_msg()
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        frames = [SimpleNamespace(id="cam_front", frame=img)]
        gate = threading.Event()
        entered = threading.Event()

        with tempfile.TemporaryDirectory() as td:
            rec = RunRecorder(Path(td), period_s=0.0, jpeg_quality=85, queue_max=1)
            orig_write = rec._write_item

            def _blocked_write(item, log_fp):
                entered.set()
                gate.wait(timeout=2.0)
                return orig_write(item, log_fp)

            rec._write_item = _blocked_write  # type: ignore[method-assign]
            try:
                max_dt_ms = 0.0
                for i in range(15):
                    obs = SimpleNamespace(
                        used_time=float(i) * 0.1,
                        scene_name="burst",
                        ego=SimpleNamespace(x=0.0, y=0.0, z=0.0, yaw=0.0, speed=1.0, accel_lon=0.0),
                    )
                    t0 = time.perf_counter()
                    rec.maybe_record(frame_id=i + 1, msg=msg, obs=obs, frames=frames)
                    max_dt_ms = max(max_dt_ms, (time.perf_counter() - t0) * 1000.0)
                    if i == 0:
                        entered.wait(timeout=0.5)
                self.assertLess(max_dt_ms, 5.0)
                self.assertGreaterEqual(rec.dropped_frames, 10)
            finally:
                gate.set()
                rec.close(timeout_s=3.0)

    def test_dump_run_snapshot_preserves_pre_merge_and_no_mutation(self) -> None:
        t1, z1 = _make_fake_track(track_id=1, x=20.0, y=15.0, best_id="B-04", score=2.2, illegal_parking=True)
        t2, z2 = _make_fake_track(track_id=2, x=28.0, y=15.0, best_id="B-04", score=1.9, illegal_parking=True)
        t3, z3 = _make_fake_track(track_id=3, x=35.0, y=26.0, best_id="B-08", score=2.1, illegal_parking=True)
        zone_map = {1: z1, 2: z2, 3: z3}

        def _fail_merge():
            raise AssertionError("dump_run_snapshot 不得调用 merge_duplicate_id_tracks")

        tracker = SimpleNamespace(
            tracks=[t1, t2, t3],
            regions=[],
            classify_zone_membership=lambda trk: zone_map[trk.track_id],
            merge_duplicate_id_tracks=_fail_merge,
        )
        task = SimpleNamespace(
            TASK_NAME="2.2_illegal_parking",
            tracker=tracker,
            _tracker_lock=threading.Lock(),
        )
        vla_out = SimpleNamespace(parking_result=SimpleNamespace(violating_sticker_ids=["B-04", "B-08"]))

        with tempfile.TemporaryDirectory() as td:
            out_path = dump_run_snapshot(
                Path(td) / "snap.json",
                task,
                vla_out,
                task_kind="2.2",
                sub_scene_name="sub_22_dup",
                used_time=85.5,
                max_v_mps=4.0,
                max_abs_a=2.3,
            )
            snap = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(snap["task_kind"], "2.2")
            self.assertEqual(snap["sub_scene_name"], "sub_22_dup")
            self.assertEqual(len(snap["tracks"]), 3)
            self.assertEqual(snap["submission"]["violating_sticker_ids"], ["B-04", "B-08"])

    def test_score_snapshot_22_diagnostics_all_tags(self) -> None:
        # 构造覆盖 OK / MISSED_NEVER_READ / MISSED_LOW_SCORE / MISSED_DROPPED / FP_ZONE_OR_RULE / FP_OCR_MISREAD / DUPLICATE 的 2.2 用例
        gt = {
            "task_kind": "2.2",
            "sub_scene_name": "2.2_case",
            "violating_sticker_ids": ["B-01", "B-03", "B-04", "B-08"],
            "vehicles": [
                {"id": "B-01", "x": 30.0, "y": 20.0, "illegal": True},
                {"id": "B-03", "x": 29.0, "y": 32.0, "illegal": True},
                {"id": "B-04", "x": 34.0, "y": 26.0, "illegal": True},
                {"id": "B-08", "x": 36.0, "y": 30.0, "illegal": True},
                {"id": "B-02", "x": 20.0, "y": 0.0, "illegal": False},
            ],
        }
        snapshot = {
            "task_kind": "2.2",
            "sub_scene_name": "2.2_case",
            "used_time": 120.0,
            "metrics": {"overspeed": False, "over_accel": False, "collision": False},
            "submission": {"violating_sticker_ids": ["B-01", "B-02", "E-08"]},
            "tracks": [
                # B-01 在两条相距 6m (>2.5m) 的轨迹上同时高分出现 -> DUPLICATE + OK
                {"track_id": 1, "x": 30.0, "y": 20.0, "is_moving_npc": False, "best_id": "B-01", "best_id_score": 2.4, "id_votes": {"B-01": 2.4}, "far_id_votes": {}},
                {"track_id": 2, "x": 36.0, "y": 20.0, "is_moving_npc": False, "best_id": "B-01", "best_id_score": 1.9, "id_votes": {"B-01": 1.9}, "far_id_votes": {}},
                # B-03 低分漏报 -> MISSED_LOW_SCORE
                {"track_id": 3, "x": 29.0, "y": 32.0, "is_moving_npc": False, "best_id": "B-03", "best_id_score": 0.42, "id_votes": {"B-03": 0.42}, "far_id_votes": {}},
                # B-04 高分却因 zone 错判被过滤 -> MISSED_DROPPED
                {"track_id": 4, "x": 34.0, "y": 26.0, "is_moving_npc": False, "best_id": "B-04", "best_id_score": 2.1, "id_votes": {"B-04": 2.1}, "far_id_votes": {}, "zone": {"illegal_parking": False}},
                # B-08 附近有轨迹但完全没读到编号 -> MISSED_NEVER_READ
                {"track_id": 5, "x": 36.2, "y": 30.1, "is_moving_npc": False, "best_id": None, "best_id_score": 0.0, "seen_frames": 25, "best_depth_m": 4.2, "id_votes": {}, "far_id_votes": {}},
                # B-02 合法车被误报 -> FP_ZONE_OR_RULE
                {"track_id": 6, "x": 20.0, "y": 0.0, "is_moving_npc": False, "best_id": "B-02", "best_id_score": 2.0, "id_votes": {"B-02": 2.0}, "far_id_votes": {}, "zone": {"illegal_parking": True}},
                # E-08 OCR 错识（最近似 B-08）-> FP_OCR_MISREAD
                {"track_id": 7, "x": 35.8, "y": 29.8, "is_moving_npc": False, "best_id": "E-08", "best_id_score": 1.5, "id_votes": {"E-08": 1.5}, "far_id_votes": {}},
            ],
        }
        diag = score_snapshot(snapshot, gt)
        self.assertAlmostEqual(diag["score"]["f1"], 2.0 * 1.0 / (4.0 + 3.0), places=4)
        by_id = {d["sticker_id"]: d for d in diag["diagnostics"]}
        self.assertEqual(by_id["B-01"]["tag"], "OK")
        self.assertEqual(by_id["B-03"]["tag"], "MISSED_LOW_SCORE")
        self.assertEqual(by_id["B-04"]["tag"], "MISSED_DROPPED")
        self.assertEqual(by_id["B-08"]["tag"], "MISSED_NEVER_READ")
        self.assertEqual(by_id["B-08"]["nearest_track"]["track_id"], 5)
        self.assertEqual(by_id["B-02"]["tag"], "FP_ZONE_OR_RULE")
        self.assertEqual(by_id["E-08"]["tag"], "FP_OCR_MISREAD")
        self.assertEqual(by_id["E-08"]["closest_gt_id"], "B-08")
        self.assertEqual(len(diag["duplicates"]), 1)
        self.assertEqual(diag["duplicates"][0]["sticker_id"], "B-01")
        self.assertGreater(diag["duplicates"][0]["max_separation_m"], 2.5)

    def test_score_snapshot_23_two_rules_mean_f1_and_cli(self) -> None:
        gt = {
            "task_kind": "2.3",
            "sub_scene_name": "2.3_case",
            "rules": {
                "R01": {"raw_text": "R01不允许蓝色小轿车", "violating_sticker_ids": ["C-02", "C-06"]},
                "R02": {"raw_text": "R02禁止三轮车", "violating_sticker_ids": ["C-04"]},
            },
            "vehicles": [
                {"id": "C-02", "x": -9.5, "y": -17.4},
                {"id": "C-06", "x": 15.9, "y": 10.0},
                {"id": "C-04", "x": 17.1, "y": 1.0},
            ],
        }
        snapshot = {
            "task_kind": "2.3",
            "sub_scene_name": "2.3_case",
            "used_time": 160.0,
            "metrics": {"overspeed": False, "over_accel": False, "collision": False},
            "rules": [
                {"rule_code": "R01", "raw_text": "R01不允许蓝售小轿车"},
                {"rule_code": "R02", "raw_text": "R02禁止三轮车"},
            ],
            "submission": {
                "violations_by_rule": {
                    "R01": ["C-02"],
                    "R02": ["C-04"],
                }
            },
            "tracks": [
                {"track_id": 11, "x": -9.5, "y": -17.4, "is_moving_npc": False, "best_id": "C-02", "best_id_score": 5.0, "id_votes": {"C-02": 5.0}, "far_id_votes": {}},
                {"track_id": 17, "x": 15.9, "y": 10.0, "is_moving_npc": False, "best_id": "C-06", "best_id_score": 1.5, "id_votes": {"C-06": 1.5}, "far_id_votes": {}, "body_color": "brown", "vehicle_type": "car"},
                {"track_id": 22, "x": 17.1, "y": 1.0, "is_moving_npc": False, "best_id": "C-04", "best_id_score": 5.1, "id_votes": {"C-04": 5.1}, "far_id_votes": {}},
            ],
        }
        diag = score_snapshot(snapshot, gt)
        expected_mean = ((2.0 / 3.0) + 1.0) / 2.0
        self.assertAlmostEqual(diag["score"]["mean_f1"], expected_mean, places=4)
        self.assertEqual(len(diag["rule_warnings"]), 1)
        self.assertIn("R01", diag["rule_warnings"][0])
        r01_by_id = {d["sticker_id"]: d for d in diag["per_rule_diagnostics"]["R01"]}
        self.assertEqual(r01_by_id["C-02"]["tag"], "OK")
        self.assertEqual(r01_by_id["C-06"]["tag"], "MISSED_DROPPED")

        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "snap.json"
            gp = Path(td) / "gt.json"
            sp.write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")
            gp.write_text(json.dumps(gt, ensure_ascii=False), encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = score_run_main([str(sp), "--gt", str(gp)])
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("mean_F1=0.833", out)
            self.assertIn("MISSED_DROPPED", out)


if __name__ == "__main__":
    unittest.main()
