"""Guard-behavior clip planning: stratified random, non-overlapping, reproducible.

Planning runs after tracking and only reads observations.sqlite, so these tests
never decode video: they pin the properties the review depends on (coverage of the
person-present timeline, no overlapping clips, a recorded seed and the cost gate).
"""
from __future__ import annotations

import json
import sqlite3

from ultra_rules.vlm.behavior import occupied_seconds, person_summaries, plan_windows, read_plan, run_behavior_phase
from ultra_rules.vlm.contracts import RunRequest
from ultra_rules.vlm.storage import read_json, write_json

GUARD_RULES = [
    {"id": "guard_sleeping", "description": "安保人员是否在睡觉", "category": "guard_behavior",
     "triggerKinds": ["behavior.sample"], "preSeconds": 0, "postSeconds": 5},
]


def _write_observations(run_dir, rows):
    with sqlite3.connect(run_dir / "observations.sqlite") as db:
        db.execute("CREATE TABLE observations (frame_index INTEGER PRIMARY KEY, time REAL NOT NULL, body TEXT NOT NULL)")
        for index, (time, persons) in enumerate(rows):
            body = {"frameIndex": index, "mediaTimeSec": time, "timeSource": "pts", "sourcePtsSec": time,
                    "persons": persons}
            db.execute("INSERT INTO observations VALUES (?, ?, ?)", (index, time, json.dumps(body)))
        db.commit()


def _request(**parameters):
    return RunRequest(videoId="v1", pois=[], events=GUARD_RULES,
                      guardReferences=[{"id": "g1", "imagePath": "/tmp/guard.jpg"}], **parameters)


def test_plan_windows_spreads_non_overlapping_clips_over_the_timeline():
    occupied = list(range(600))
    plan = plan_windows(occupied, 600.0, 0.1, 5.0, 0, 7)

    assert plan["requested"] == 12 and len(plan["windows"]) == 12
    assert plan["truncated"] is False and plan["skipped"] == 0
    windows = plan["windows"]
    assert all(0 <= w["startSec"] and w["endSec"] <= 600.0 for w in windows)
    assert all(abs(w["endSec"] - w["startSec"] - 5.0) < 0.01 for w in windows)
    assert all(a["endSec"] <= b["startSec"] for a, b in zip(windows, windows[1:], strict=False))
    # Every stratum contributes one clip, so the first and last quarters stay covered.
    assert windows[0]["startSec"] < 50 and windows[-1]["startSec"] > 500


def test_plan_windows_is_reproducible_per_seed_and_changes_with_it():
    occupied = list(range(600))
    first = plan_windows(occupied, 600.0, 0.1, 5.0, 0, 12345)
    again = plan_windows(occupied, 600.0, 0.1, 5.0, 0, 12345)
    other = plan_windows(occupied, 600.0, 0.1, 5.0, 0, 54321)

    assert first["windows"] == again["windows"]
    assert [w["startSec"] for w in first["windows"]] != [w["startSec"] for w in other["windows"]]


def test_plan_windows_respects_the_cost_gate_and_reports_truncation():
    occupied = list(range(600))
    plan = plan_windows(occupied, 600.0, 0.1, 5.0, 4, 7)

    assert plan["requested"] == 12 and len(plan["windows"]) == 4
    assert plan["truncated"] is True


def test_plan_windows_only_starts_inside_person_present_time():
    occupied = list(range(100, 200)) + list(range(400, 500))
    plan = plan_windows(occupied, 600.0, 0.2, 5.0, 0, 3)

    assert plan["occupiedSec"] == 200 and plan["requested"] == 8
    assert plan["windows"]
    for window in plan["windows"]:
        start = window["startSec"]
        assert 100 <= start <= 200 or 400 <= start <= 500, start


def test_plan_windows_needs_a_person_present_timeline_and_a_fitting_clip():
    assert plan_windows([], 600.0, 0.1, 5.0, 0, 1)["windows"] == []
    assert plan_windows(list(range(10)), 4.0, 0.1, 5.0, 0, 1)["windows"] == []


def test_occupied_seconds_reads_person_presence(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    person = {"trackId": 1, "bbox": [0, 0, 10, 10]}
    _write_observations(run_dir, [(0.5, [person]), (1.5, []), (2.5, [person]), (9.9, [])])

    assert occupied_seconds(run_dir, 10.0) == [0, 2]
    assert occupied_seconds(tmp_path / "missing", 10.0) == []


def test_behavior_phase_freezes_the_plan_and_skips_runs_without_guard_rules(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_observations(run_dir, [(float(second), [{"trackId": 1, "bbox": [0, 0, 10, 10]}]) for second in range(60)])
    request = _request(behaviorSeed=99, behaviorSampleRatio=0.2, behaviorClipSec=5)
    config = {"video": {"durationSec": 60.0}, "request": request.model_dump()}
    write_json(run_dir / "request.json", config)

    run_behavior_phase(run_dir)
    frozen = read_plan(run_dir)
    assert frozen["seed"] == 99 and frozen["windows"]
    # A later change of the seed must not move an already planned run.
    write_json(run_dir / "request.json", {**config, "request": _request(behaviorSeed=1).model_dump()})
    run_behavior_phase(run_dir)
    assert read_plan(run_dir) == frozen
    assert read_json(run_dir / "progress.json")["behaviorCacheHit"] is True

    plain = tmp_path / "plain"
    plain.mkdir()
    write_json(plain / "request.json", {"video": {"durationSec": 60.0},
                                        "request": RunRequest(videoId="v1", pois=[{"id": "gate", "kind": "line",
                                                                                 "points": [[.5, .1], [.5, .9]]}],
                                                              events=[{"id": "e", "description": "test"}]).model_dump()})
    run_behavior_phase(plain)
    assert not (plain / "behavior-samples.json").exists()


def test_person_summaries_report_pose_measurements():
    rows = []
    for index in range(4):
        keypoints = [{"x": 50, "y": 20, "conf": 0.9} for _ in range(17)]
        rows.append({"mediaTimeSec": index, "persons": [
            {"trackId": 1, "bbox": [40, 20, 60, 120], "keypoints": keypoints},
            {"trackId": 2, "bbox": [200, 40, 260, 120], "keypoints": []},
        ]})

    summaries = {summary["trackId"]: summary for summary in person_summaries(rows, 400, 200)}

    assert summaries[1]["frames"] == 4 and summaries[1]["visibleFraction"] == 1
    assert summaries[1]["headY"] == 0.1  # nose height as a fraction of the frame
    assert summaries[1]["wristHeadDistance"] == 0.0
    assert summaries[1]["medianBBox"] == [0.1, 0.1, 0.15, 0.6]
    # Without usable keypoints the pose measurements stay absent instead of guessing.
    assert summaries[2]["headY"] is None and summaries[2]["wristHeadDistance"] is None
