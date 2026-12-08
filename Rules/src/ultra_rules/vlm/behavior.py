"""Random clip sampling for guard-behavior review.

Runs after tracking: the person-present timeline comes from ``observations.sqlite``,
so choosing which clips to review needs no extra decode pass. Clips are drawn with
stratified randomness (even coverage plus a recorded seed) and never overlap, so
one sampled clip is never paid for twice.
"""
from __future__ import annotations

import json
import math
import random
import sqlite3
from pathlib import Path
from statistics import median

from .contracts import RunRequest
from .storage import progress, read_json, write_json

BEHAVIOR_VERSION = "behavior-samples-v1"
# One-second buckets keep the occupancy scan O(frames) with negligible memory.
BUCKET_SEC = 1.0
# COCO-17 indices used for the pose summary handed to the model as auxiliary data.
NOSE, LEFT_WRIST, RIGHT_WRIST = 0, 9, 10
KEYPOINT_CONF = 0.5


def behavior_rules(request: RunRequest):
    """Enabled guard-behavior rules; empty for every other run."""
    return [event for event in request.events if event.enabled and event.category == "guard_behavior"]


def _person_times(db) -> list[float]:
    """Observation times that contain at least one tracked person."""
    try:
        rows = db.execute("SELECT time FROM observations WHERE json_array_length(json_extract(body, '$.persons')) > 0 "
                          "ORDER BY time")
        return [row[0] for row in rows]
    except sqlite3.OperationalError:
        # SQLite built without JSON1: fall back to parsing each row in Python.
        return [time for time, body in db.execute("SELECT time, body FROM observations ORDER BY time")
                if json.loads(body).get("persons")]


def occupied_seconds(run_dir: Path, duration: float) -> list[int]:
    """Second indices of the timeline that contain at least one tracked person."""
    path = run_dir / "observations.sqlite"
    if not path.is_file() or duration <= 0:
        return []
    count = max(1, int(math.ceil(duration / BUCKET_SEC)))
    buckets = [False] * count
    with sqlite3.connect(path) as db:
        for time in _person_times(db):
            index = int(time // BUCKET_SEC)
            if 0 <= index < count:
                buckets[index] = True
    return [index for index, occupied in enumerate(buckets) if occupied]


def plan_windows(occupied: list[int], duration: float, ratio: float, clip_sec: float,
                 maximum: int, seed: int) -> dict:
    """Stratified random clips over the person-present timeline.

    The occupied timeline is cut into equal strata and one clip start is drawn per
    stratum, so coverage stays even while the exact moments stay random. Starts are
    clamped after the previous clip, which keeps clips non-overlapping; a stratum
    that can no longer fit a clip is counted as skipped instead of overlapping.
    """
    occupied_sec = len(occupied)
    requested = 0
    if occupied_sec and duration >= clip_sec:
        requested = max(1, int(round(occupied_sec * ratio / clip_sec)))
    truncated = bool(maximum) and requested > maximum
    target = min(requested, maximum) if maximum else requested
    windows: list[dict] = []
    skipped = 0
    if target:
        rng = random.Random(seed)
        span = occupied_sec / target
        previous_end = 0.0
        for index in range(target):
            low = int(math.floor(index * span))
            high = min(occupied_sec, max(low + 1, int(math.floor((index + 1) * span))))
            if low >= occupied_sec:
                skipped += 1
                continue
            start_low = max(float(occupied[low]), previous_end)
            start_high = min(float(occupied[high - 1]) + 1.0, duration - clip_sec)
            if start_high < start_low:
                skipped += 1
                continue
            start = round(rng.uniform(start_low, start_high), 3)
            end = round(min(duration, start + clip_sec), 3)
            windows.append({"index": len(windows), "startSec": start, "endSec": end})
            previous_end = end
    return {"version": BEHAVIOR_VERSION, "seed": seed, "ratio": ratio, "clipSec": clip_sec,
            "maxSamples": maximum, "occupiedSec": occupied_sec, "requested": requested,
            "truncated": truncated, "skipped": skipped, "windows": windows}


def plan_samples(run_dir: Path, config: dict, request: RunRequest) -> dict:
    """Draw this run's clip plan; ``behaviorSeed=0`` draws a fresh recorded seed."""
    duration = float(config["video"]["durationSec"])
    seed = request.behaviorSeed or random.SystemRandom().randrange(1, 2**31)
    occupied = occupied_seconds(run_dir, duration)
    return plan_windows(occupied, duration, request.behaviorSampleRatio, request.behaviorClipSec,
                        request.behaviorMaxSamples, seed)


def read_plan(run_dir: Path) -> dict:
    path = run_dir / "behavior-samples.json"
    return read_json(path) if path.exists() else {"windows": []}


def run_behavior_phase(run_dir: Path) -> None:
    """Idempotent runner phase: freeze the random clip plan for this run."""
    config = read_json(run_dir / "request.json")
    request = RunRequest.model_validate(config["request"])
    rules = behavior_rules(request)
    if not rules:
        progress(run_dir, stage="behavior", behaviorSamples=0, behaviorRules=0)
        return
    path = run_dir / "behavior-samples.json"
    if path.exists():
        plan = read_json(path)
        progress(run_dir, stage="behavior", behaviorSamples=len(plan.get("windows", [])),
                 behaviorRules=len(rules), behaviorCacheHit=True)
        return
    plan = plan_samples(run_dir, config, request)
    write_json(path, plan)
    progress(run_dir, stage="behavior", behaviorSamples=len(plan["windows"]), behaviorRules=len(rules),
             behaviorCacheHit=False, behaviorTruncated=plan["truncated"], behaviorSkipped=plan["skipped"])


def _keypoint(person: dict, index: int):
    keypoints = person.get("keypoints") or []
    if len(keypoints) <= index:
        return None
    point = keypoints[index]
    if (point.get("conf") or 0) < KEYPOINT_CONF:
        return None
    return float(point["x"]), float(point["y"])


def person_summaries(rows: list[dict], width: int, height: int) -> list[dict]:
    """Per-track pose summary over one clip, handed to the model as auxiliary data.

    Measurements only: they never prove identity, sleep or phone use, and the
    prompt says so explicitly.
    """
    tracks: dict[int, dict] = {}
    for row in rows:
        for person in row.get("persons") or []:
            track_id = person.get("trackId")
            if track_id is None:
                continue
            entry = tracks.setdefault(track_id, {"boxes": [], "centers": [], "heads": [], "wrists": []})
            x1, y1, x2, y2 = person["bbox"]
            entry["boxes"].append((x1, y1, x2, y2))
            entry["centers"].append(((x1 + x2) / 2, (y1 + y2) / 2))
            head = _keypoint(person, NOSE)
            if head is None:
                continue
            entry["heads"].append(head)
            for index in (LEFT_WRIST, RIGHT_WRIST):
                wrist = _keypoint(person, index)
                if wrist is not None:
                    entry["wrists"].append(math.dist(wrist, head))
    total_frames = max(1, len(rows))
    diagonal = math.hypot(width, height) or 1.0
    summaries = []
    for track_id, entry in sorted(tracks.items()):
        boxes = entry["boxes"]
        heights = [max(1.0, y2 - y1) for _x1, y1, _x2, y2 in boxes]
        widths = [max(1.0, x2 - x1) for x1, _y1, x2, _y2 in boxes]
        median_height = median(heights)
        centers = entry["centers"]
        displacement = max((math.dist(a, b) for a in centers for b in centers), default=0.0)
        summaries.append({
            "trackId": track_id,
            "frames": len(boxes),
            "visibleFraction": round(len(boxes) / total_frames, 3),
            "medianBBox": [round(median(values), 3) for values in zip(*boxes, strict=True)],
            "medianHeightPx": round(median_height, 1),
            "aspectRatio": round(median(w / h for w, h in zip(widths, heights, strict=True)), 3),
            "headY": round(median(y for _x, y in entry["heads"]) / height, 3) if entry["heads"] else None,
            # Wrist-to-nose distance in body heights: small while holding a phone.
            "wristHeadDistance": round(median(entry["wrists"]) / median_height, 3) if entry["wrists"] else None,
            "displacement": round(displacement / diagonal, 3),
        })
    for summary in summaries:
        box = summary["medianBBox"]
        summary["medianBBox"] = [round(box[0] / width, 3), round(box[1] / height, 3),
                                 round(box[2] / width, 3), round(box[3] / height, 3)]
    return summaries
