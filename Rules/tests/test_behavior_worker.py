"""Sampled guard-behavior clips inside the understanding phase.

The real sample builder decodes video and the real model loads weights, so both are
stubbed here: these tests pin the orchestration the review depends on — one
inference per clip, one record per enabled rule, per-rule condition splitting,
failure rows and an idempotent resume.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import ultra_rules.vlm.qwen_worker as worker
from PIL import Image
from ultra_rules.vlm.qwen_worker import understand
from ultra_rules.vlm.storage import append_json, iter_jsonl, read_json, write_json

RULES = [
    {"id": "guard_sleeping", "description": "安保人员是否在睡觉", "category": "guard_behavior",
     "triggerKinds": ["behavior.sample"], "preSeconds": 0, "postSeconds": 5,
     "criteria": ["安保人员处于睡姿", "片段内持续不动"]},
    {"id": "guard_phone", "description": "安保人员是否在玩手机", "category": "guard_behavior",
     "triggerKinds": ["behavior.sample"], "preSeconds": 0, "postSeconds": 5,
     "criteria": ["安保人员手持手机"]},
]
WINDOWS = [{"index": 0, "startSec": 10.0, "endSec": 15.0}, {"index": 1, "startSec": 30.0, "endSec": 35.0}]


def _config(tmp_path, **overrides):
    reference = tmp_path / "guard.jpg"
    Image.new("RGB", (4, 4), (10, 20, 30)).save(reference)
    request = {"videoId": "v1", "pois": [], "integrityZones": [],
               "guardReferences": [{"id": "g1", "label": "guard", "imagePath": str(reference)}],
               "events": RULES, "sampleFps": 2, "maxFrames": 8, "maxPixels": 65536, "maxNewTokens": 512}
    request.update(overrides)
    return {"modelPath": "/unused/model", "video": {"durationSec": 60.0, "sha256": "abc"}, "request": request}


def _run_dir(tmp_path, **overrides):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    write_json(run_dir / "request.json", _config(tmp_path, **overrides))
    write_json(run_dir / "behavior-samples.json", {"version": "behavior-samples-v1", "seed": 1, "windows": WINDOWS})
    return run_dir


def _fake_sample(run_dir, config, request, start, end, sample_id):
    manifest = {"kind": "behavior", "sampleId": sample_id, "window": {"startSec": start, "endSec": end},
                "quality": {"targetVisibleFraction": 1, "identityAmbiguous": False, "timeUnreliable": False,
                            "contextTruncated": False, "medianTargetHeightPx": 80, "uniqueFrameCount": 4,
                            "guardCandidateTracks": [3]},
                "observations": [{"timeSec": start + 1, "people": [{"trackId": 3, "bbox": [.1, .1, .2, .4],
                                                                   "guardCandidate": True}]}],
                "people": [{"trackId": 3, "frames": 4}],
                "sampleTimesSeconds": [start, start + 1, start + 2, start + 3],
                "sourceFrameIndices": [0, 1, 2, 3]}
    write_json(run_dir / "samples" / f"{sample_id}.json", manifest)
    return np.zeros((4, 8, 8, 3), np.uint8), {"fps": 1000.0}, manifest


def _answer(base: float):
    return {"videoDescription": "一名安保人员坐在椅子上低头看手机。",
            "conditions": [{"index": 0, "status": "yes", "evidenceTimeSec": base + 1},
                           {"index": 1, "status": "no", "evidenceTimeSec": base + 2},
                           {"index": 2, "status": "yes", "evidenceTimeSec": base + 3}],
            "decision": "uncertain", "confidence": 0.6, "reason": "睡姿不成立，但手持手机可见。",
            "guards": [{"trackId": 3, "description": "低头看手机"}]}


class FakeModel:
    runtime = {"fake": True}
    torch = SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None))

    def __init__(self, path):
        self.path = path
        self.calls: list[dict] = []

    def infer(self, frames, metadata, question, max_tokens, images=None):
        # Evidence seconds must stay inside the clip that is being judged.
        base = 10.0 + 20.0 * len(self.calls)
        self.calls.append({"images": len(images or []), "maxTokens": max_tokens})
        return json.dumps(_answer(base), ensure_ascii=False), {
            "inputTokens": 1, "outputTokens": 1, "inferenceSeconds": 0.1, "peakAllocatedGiB": 0.0,
            "peakReservedGiB": 0.0, "generationTruncated": False, "finishReason": "json_complete"}


def _install(monkeypatch, model_class=FakeModel):
    monkeypatch.setattr(worker, "build_behavior_sample", _fake_sample)
    monkeypatch.setattr(worker, "Qwen", model_class)
    monkeypatch.setattr(worker, "_guard_images", lambda request: ["guard-image"])


def test_each_clip_runs_once_and_splits_conditions_per_rule(tmp_path, monkeypatch):
    run_dir = _run_dir(tmp_path)
    models: list[FakeModel] = []

    def factory(path):
        models.append(FakeModel(path))
        return models[-1]

    _install(monkeypatch, factory)

    understand(run_dir)

    # Two clips, one inference each, with the guard exemplar attached.
    assert len(models) == 1 and [call["images"] for call in models[0].calls] == [1, 1]
    rows = list(iter_jsonl(run_dir / "results.jsonl"))
    assert len(rows) == 4
    by_id = {row["resultId"]: row for row in rows}
    assert set(by_id) == {"behavior-0000-guard_sleeping", "behavior-0000-guard_phone",
                          "behavior-0001-guard_sleeping", "behavior-0001-guard_phone"}
    # Rule 0 has yes+no -> no_match; rule 1 has a single yes -> match.
    assert by_id["behavior-0000-guard_sleeping"]["decision"] == "no_match"
    assert by_id["behavior-0000-guard_phone"]["decision"] == "match"
    assert [c["index"] for c in by_id["behavior-0000-guard_phone"]["conditions"]] == [0]
    row = by_id["behavior-0001-guard_phone"]
    assert row["triggerKind"] == "behavior.sample" and row["triggerSec"] == 30.0
    assert row["trackId"] is None and row["poiId"] is None and row["sampleIndex"] == 1
    assert row["guards"] == [{"trackId": 3, "description": "低头看手机"}]
    assert row["combinedModelDecision"] == "uncertain"
    assert row["previewPath"] == "previews/behavior-0001.jpg"
    assert row["sampleManifest"] == "samples/behavior-0001.json"
    assert row["inferenceStatus"] == "succeeded" and row["videoDescription"]
    summary = read_json(run_dir / "summary.json")
    assert summary["resultCount"] == 4 and summary["failedRequests"] == 0
    progress = read_json(run_dir / "progress.json")
    assert progress["behaviorSamples"] == 2 and progress["behaviorCompleted"] == 2
    assert progress["totalRequests"] == 4 and progress["completedRequests"] == 4


def test_understand_resumes_without_repeating_finished_clips(tmp_path, monkeypatch):
    run_dir = _run_dir(tmp_path)
    models: list[FakeModel] = []

    def factory(path):
        models.append(FakeModel(path))
        return models[-1]

    _install(monkeypatch, factory)
    understand(run_dir)
    # Simulate a crash after the first clip: its rows are already on disk.
    (run_dir / "results.jsonl").write_text("".join(
        json.dumps(row, ensure_ascii=False) + "\n"
        for row in iter_jsonl(run_dir / "results.jsonl") if row["sampleIndex"] == 0), encoding="utf-8")
    models.clear()

    understand(run_dir)

    rows = list(iter_jsonl(run_dir / "results.jsonl"))
    assert len(rows) == 4 and len({row["resultId"] for row in rows}) == 4
    assert len(models) == 1 and len(models[0].calls) == 1  # only the unfinished clip


def test_unusable_model_output_fails_every_rule_of_the_clip(tmp_path, monkeypatch):
    run_dir = _run_dir(tmp_path)

    class Broken(FakeModel):
        def infer(self, frames, metadata, question, max_tokens, images=None):
            self.calls.append({"images": len(images or [])})
            return "not json", {"generationTruncated": False, "finishReason": "eos"}

    _install(monkeypatch, Broken)

    understand(run_dir)

    rows = list(iter_jsonl(run_dir / "results.jsonl"))
    assert len(rows) == 4
    assert all(row["inferenceStatus"] == "failed" and row["decision"] == "uncertain" for row in rows)
    assert len(list(iter_jsonl(run_dir / "errors.jsonl"))) == 4
    assert read_json(run_dir / "summary.json")["failedRequests"] == 4


def test_dry_run_reports_clips_without_calling_the_model(tmp_path, monkeypatch):
    run_dir = _run_dir(tmp_path, dryRun=True)

    def forbidden(*args, **kwargs):
        raise AssertionError("dry run must not load the model")

    _install(monkeypatch, forbidden)

    understand(run_dir)

    rows = list(iter_jsonl(run_dir / "results.jsonl"))
    assert len(rows) == 4
    assert all(row["inferenceStatus"] == "dry_run" and row["decision"] == "uncertain" for row in rows)
    assert (run_dir / "samples" / "behavior-0000.json").is_file()


def test_partial_conditions_only_cost_the_rule_the_model_skipped(tmp_path, monkeypatch):
    """A rule the model answered keeps its verdict; only the skipped rule falls back."""
    run_dir = _run_dir(tmp_path)

    class Partial(FakeModel):
        def infer(self, frames, metadata, question, max_tokens, images=None):
            raw, stats = super().infer(frames, metadata, question, max_tokens, images=images)
            body = json.loads(raw)
            # Only the sleeping rule's two conditions come back; the phone rule is skipped.
            body["conditions"] = body["conditions"][:2]
            return json.dumps(body, ensure_ascii=False), stats

    _install(monkeypatch, Partial)

    understand(run_dir)

    by_id = {row["resultId"]: row for row in iter_jsonl(run_dir / "results.jsonl")}
    sleeping = by_id["behavior-0000-guard_sleeping"]
    phone = by_id["behavior-0000-guard_phone"]
    assert [c["value"] for c in sleeping["conditions"]] == ["yes", "no"]
    assert sleeping["decision"] == "no_match"
    # No usable conditions of its own: the record falls back to the stated clip verdict.
    assert phone["conditions"] == [] and "conditions_unavailable" in phone["qualityWarnings"]
    assert phone["decision"] == phone["modelDecision"] == "uncertain"


def test_clip_verdict_is_reported_per_rule_and_mismatch_is_real(tmp_path, monkeypatch):
    run_dir = _run_dir(tmp_path)
    _install(monkeypatch)

    understand(run_dir)

    row = {r["resultId"]: r for r in iter_jsonl(run_dir / "results.jsonl")}["behavior-0000-guard_phone"]
    # The model stated one verdict for the whole clip; this rule's conditions decided
    # otherwise, so the record reports both and flags the disagreement.
    assert row["modelDecision"] == row["combinedModelDecision"] == "uncertain"
    assert row["decision"] == "match" and "condition_decision_mismatch" in row["qualityWarnings"]


def test_guard_images_are_aligned_to_the_vision_patch_grid(tmp_path):
    """Inference disables the processor resize, so exemplars must already fit the grid.

    A crop whose side is not a multiple of patch_size * merge_size (32) reaches the
    vision patch embedding unresized and its reshape fails, which failed every rule of
    every sampled clip.
    """
    request = SimpleNamespace(guardReferences=[])
    sizes = [(240, 250), (64, 64), (17, 300)]
    for index, size in enumerate(sizes):
        path = tmp_path / f"guard{index}.jpg"
        Image.new("RGB", size, (10, 20, 30)).save(path)
        request.guardReferences.append(SimpleNamespace(imagePath=str(path)))
    request.guardReferences.append(SimpleNamespace(imagePath=str(tmp_path / "missing.jpg")))

    images = worker._guard_images(request)

    assert len(images) == 3  # the unreadable exemplar drops out
    assert [image.size for image in images] == [(256, 256), (64, 64), (32, 288)]
    assert all(width % 32 == 0 and height % 32 == 0 for width, height in (i.size for i in images))


def test_runs_without_guard_rules_keep_their_previous_behavior(tmp_path, monkeypatch):
    run_dir = tmp_path / "plain"
    run_dir.mkdir()
    write_json(run_dir / "request.json", {
        "modelPath": "/unused/model", "video": {"durationSec": 60.0, "sha256": "abc"},
        "request": {"videoId": "v1", "pois": [{"id": "gate", "kind": "line", "points": [[.5, .1], [.5, .9]]}],
                    "events": [{"id": "e1", "description": "test"}]}})
    append_json(run_dir / "candidates.jsonl", {"candidateId": "c0", "triggerSec": 5.0, "poiId": "gate",
                                               "triggerKind": "line.cross", "trackSegmentId": "1-1",
                                               "eventDefinitionIds": ["e1"]})
    processed: list[str] = []

    def stub(run_dir, config, request, candidate, events, state, grouped, timelines):
        processed.append(candidate["candidateId"])

    monkeypatch.setattr(worker, "_process_candidate", stub)
    monkeypatch.setattr(worker, "_process_behavior_sample",
                        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("no behavior clips")))

    understand(run_dir)

    assert processed == ["c0"]
