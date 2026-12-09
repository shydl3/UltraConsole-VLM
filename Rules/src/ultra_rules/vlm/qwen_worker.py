from __future__ import annotations

import json
import time
from pathlib import Path

from .behavior import behavior_rules, read_plan
from .contracts import ModelAnswer, RunRequest
from .decision import (
    RETREAT_SECONDS,
    build_target_index,
    candidate_groups,
    cue_state_in_window,
    evaluate,
    load_cue_timelines,
    merge_cue_episodes,
    retreat_candidate_ids,
    retreat_event,
    select_cue_target,
    tracked_through,
)
from .prompting import PROMPT_VERSION, guard_prompt, integrity_prompt, prompt
from .results import (aggregate_result, apply_answer, complete_json_answer, decision_from_conditions,
                       json_body, parse_answer)
from .sampling import build_behavior_sample, build_sample, windows
from .segmenting import read_manifest
from .storage import VERSION, append_json, digest, iter_jsonl, progress, read_json, write_json

GENERATION_OPTIONS = {"do_sample": False, "repetition_penalty": 1.0, "no_repeat_ngram_size": 0, "max_time": 120}


class JsonAnswerStop:
    """Stop the single-answer request once its JSON object is complete."""

    def __init__(self, tokenizer, prompt_length):
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length

    def __call__(self, input_ids, _scores, **_kwargs):
        text = self.tokenizer.decode(input_ids[0, self.prompt_length:], skip_special_tokens=True)
        return complete_json_answer(text)


class Qwen:
    def __init__(self, model_path: str):
        import torch
        import transformers
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.torch = torch
        torch.set_num_threads(8)
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Qwen requires the verified CUDA/BF16 environment (VLM_PYTHON)")
        started = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa", local_files_only=True).eval()
        self.model.generation_config.do_sample = False
        self.model.generation_config.temperature = 1.0
        self.model.generation_config.top_p = 1.0
        self.model.generation_config.top_k = 50
        self.runtime = {"torch": torch.__version__, "transformers": transformers.__version__,
                        "gpu": torch.cuda.get_device_name(), "dtype": str(next(self.model.parameters()).dtype),
                        "loadSeconds": time.perf_counter() - started, "promptVersion": PROMPT_VERSION,
                        "generationOptions": GENERATION_OPTIONS, "stopOnCompleteJson": True}

    def infer(self, frames, metadata, question, max_tokens, images=None):
        from transformers import StoppingCriteriaList

        torch = self.torch
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        # Guard-behavior clips carry the manually drawn guard exemplar as an extra
        # image so the un-finetuned model can tell guards from other people.
        content = [{"type": "video", "video": "sampled-video"}]
        content.extend({"type": "image", "image": "guard-reference"} for _ in images or [])
        content.append({"type": "text", "text": question})
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], videos=[frames], video_metadata=[metadata],
                                do_sample_frames=False, do_resize=False, return_tensors="pt",
                                **({"images": list(images)} if images else {})).to("cuda")
        stopping = StoppingCriteriaList([JsonAnswerStop(self.processor.tokenizer, inputs.input_ids.shape[1])])
        with torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=max_tokens,
                                            stopping_criteria=stopping, **GENERATION_OPTIONS)
        result = generated[:, inputs.input_ids.shape[1]:]
        raw = self.processor.batch_decode(result, skip_special_tokens=True)[0]
        eos = self.model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        json_complete = complete_json_answer(raw)
        finished = json_complete or (result.shape[1] > 0 and int(result[0, -1]) in eos)
        stats = {"inputTokens": inputs.input_ids.shape[1], "outputTokens": result.shape[1],
                 "inferenceSeconds": time.perf_counter() - started,
                 "peakAllocatedGiB": torch.cuda.max_memory_allocated() / 2**30,
                 "peakReservedGiB": torch.cuda.max_memory_reserved() / 2**30,
                 "generationTruncated": not finished,
                 "finishReason": "json_complete" if json_complete else "eos" if finished else "length_or_timeout"}
        del inputs, generated, result
        return raw, stats


def _is_entry(candidate, pois):
    poi = pois.get(candidate.get("poiId"))
    if poi is not None and poi.kind == "line" and poi.entryDirection and candidate.get("direction") != poi.entryDirection:
        return False
    return True


def _needs_deterministic_evidence(deterministic):
    """A closed signal gate is an audit-only no_match; no frames to review."""
    return not (deterministic["decision"] == "no_match"
                and deterministic["cueEvidence"].get("state") == "off")


def _cue_veto(part, deterministic):
    if not deterministic:
        return
    if deterministic["cueEvidence"].get("state") == "off" and part.get("decision") in ("match", "uncertain"):
        part.update(decision="no_match", modelDecision=part.get("modelDecision", part.get("decision")))
        part["qualityWarnings"] = list(dict.fromkeys(part.get("qualityWarnings", []) + ["cue_override_red_off"]))
        part["reason"] = "确定性检测显示门框红灯未亮起，覆盖模型判断。"


def _build_deterministic_evidence(run_dir, config, request, candidate, event, result_id, deterministic):
    segments = []
    for index, (start, end) in enumerate(windows(candidate["triggerSec"], event, config["video"]["durationSec"])):
        sample_id = f"{result_id}-{index}"
        frames, metadata, manifest = build_sample(run_dir, config, request, candidate, start, end, sample_id)
        quality = manifest["quality"]
        quality.update(preContextClipped=candidate["triggerSec"] - event.preSeconds < 0,
                       postContextClipped=candidate["triggerSec"] + event.postSeconds > config["video"]["durationSec"])
        write_json(run_dir / "samples" / f"{sample_id}.json", manifest)
        part = {"window": manifest["window"], "quality": quality,
                "sampleManifest": f"samples/{sample_id}.json", "previewPath": f"previews/{sample_id}.jpg",
                "decision": deterministic["decision"], "reason": deterministic["reason"], "modelDecisionConfidence": None}
        segments.append(part)
        del frames
    return segments


def _process_candidate(run_dir, config, request, candidate, events, state, grouped, timelines):
    """Run deterministic + VLM verdicts for one candidate across its events.

    Mutates state (model/done/failed/counts) and appends global-time results to
    run_dir/results.jsonl incrementally so the API can stream partial output.
    """
    for event_id in candidate["eventDefinitionIds"]:
        event = events[event_id]
        result_id = f"{candidate['candidateId']}-{event_id}"
        if result_id in state["completed"]:
            continue
        output = {"schemaVersion": "1", "runId": run_dir.name, "videoId": request.videoId, **candidate,
                  "eventDefinitionId": event_id, "description": event.description, "resultId": result_id,
                  "eventCriteria": event.criteria or [event.description],
                  "confidenceType": "model_self_reported_uncalibrated", "modelDecisionConfidence": None,
                  "inferenceStatus": "succeeded", "decision": "uncertain", "segments": []}
        try:
            deterministic = evaluate(candidate, event, request, run_dir, grouped=grouped, timelines=timelines)
            if deterministic is not None and not deterministic["reviewRequired"] and not request.dryRun:
                if _needs_deterministic_evidence(deterministic):
                    output["segments"] = _build_deterministic_evidence(run_dir, config, request, candidate, event, result_id, deterministic)
                output.update(deterministicDecision=deterministic["decision"],
                              cueEvidence=deterministic["cueEvidence"],
                              decision=deterministic["decision"], reason=deterministic["reason"],
                              modelDecision=deterministic["decision"], inferenceStatus="deterministic")
                if deterministic.get("trackingGap"):
                    output["qualityWarnings"] = ["tracking_gap"]
                if output["segments"]:
                    sel = output["segments"][0]
                    for key in ("window", "quality", "previewPath", "sampleManifest"):
                        output[key] = sel[key]
            else:
                cue_evidence = deterministic["cueEvidence"] if deterministic else None
                for index, (start, end) in enumerate(windows(candidate["triggerSec"], event, config["video"]["durationSec"])):
                    sample_id = f"{result_id}-{index}"
                    frames, metadata, manifest = build_sample(run_dir, config, request, candidate, start, end, sample_id,
                                                              render=True)
                    quality = manifest["quality"]
                    quality.update(preContextClipped=candidate["triggerSec"] - event.preSeconds < 0,
                                   postContextClipped=candidate["triggerSec"] + event.postSeconds > config["video"]["durationSec"])
                    write_json(run_dir / "samples" / f"{sample_id}.json", manifest)
                    part = {"window": manifest["window"], "quality": quality,
                            "sampleManifest": f"samples/{sample_id}.json", "previewPath": f"previews/{sample_id}.jpg"}
                    output["segments"].append(part)
                    # Per-window deterministic gate: a segment whose signal ROI never
                    # lit is no_match without asking the model, so occlusion-driven
                    # model uncertainty can never survive an all-off window.
                    if event.cueIds and cue_state_in_window(timelines, event.cueIds, start, end)[0] == "off":
                        part.update(decision="no_match", reason="该检测窗口内信号区未亮起，确定性门禁判不匹配",
                                    modelDecisionConfidence=None, qualityWarnings=[])
                        del frames
                        continue
                    if request.dryRun:
                        part.update(decision="uncertain", reason="仅抽帧预览，未调用模型", modelDecisionConfidence=None, downgradeReasons=[])
                    else:
                        if state["model"] is None:
                            state["model"] = Qwen(config["modelPath"])
                            write_json(run_dir / "runtime.json", state["model"].runtime)
                        model = state["model"]
                        question = prompt(candidate, event, manifest, cue_evidence=cue_evidence)
                        raw_dir = run_dir / "raw"
                        raw_dir.mkdir(exist_ok=True)
                        part["requestFingerprint"] = digest({"version": VERSION, "prompt": question, "manifest": manifest,
                                                             "model": config["modelPath"], "maxTokens": request.maxNewTokens,
                                                             "runtime": model.runtime, "video": config["video"]["sha256"]})
                        (raw_dir / f"{sample_id}.prompt.txt").write_text(question, encoding="utf-8")
                        last_error = None
                        attempts = []
                        for attempt in range(2):
                            (raw_dir / f"{sample_id}-{attempt}.prompt.txt").write_text(question, encoding="utf-8")
                            raw, stats = model.infer(frames, metadata, question, request.maxNewTokens)
                            raw_path = f"raw/{sample_id}-{attempt}.txt"
                            (run_dir / raw_path).write_text(raw, encoding="utf-8")
                            attempts.append({"rawOutputPath": raw_path, **stats})
                            try:
                                if stats["generationTruncated"] and not complete_json_answer(raw):
                                    raise ValueError("generation_truncated_or_timeout")
                                answer = parse_answer(raw, start, end, len(event.criteria or [event.description]),
                                                      trigger=candidate["triggerSec"], check_timestamps=False)
                                if not answer.videoDescription or not answer.videoDescription.strip():
                                    raise ValueError("missing_video_description")
                                apply_answer(part, answer, sample_times=manifest["sampleTimesSeconds"],
                                             source_indices=manifest["sourceFrameIndices"], trigger=candidate["triggerSec"])
                                _cue_veto(part, deterministic)
                                part["rawOutputPath"] = raw_path
                                last_error = None
                                break
                            except (ValueError, TypeError) as exc:
                                last_error = exc
                                attempts[-1]["parseError"] = str(exc)
                                question = prompt(candidate, event, manifest, retry=True, cue_evidence=cue_evidence)
                        part["attempts"] = attempts
                        if last_error:
                            write_json(run_dir / "samples" / f"{sample_id}-failure.json", {"attempts": attempts, "error": str(last_error)})
                            raise ValueError(f"invalid_output: {last_error}")
                    del frames
                if deterministic is not None:
                    output["deterministicDecision"] = deterministic["decision"]
                    output["cueEvidence"] = deterministic["cueEvidence"]
                aggregate_result(output)
                if request.dryRun:
                    output["inferenceStatus"] = "dry_run"
            state["counts"][output["decision"]] += 1
        except Exception as exc:
            state["failed"] += 1
            output.update(inferenceStatus="failed", decision="uncertain", error=f"{type(exc).__name__}: {exc}",
                          reason="推理或证据处理失败，不代表事件未发生。")
            append_json(run_dir / "errors.jsonl", {"resultId": result_id, "error": output["error"]})
            if state["model"]:
                state["model"].torch.cuda.empty_cache()
        append_json(run_dir / "results.jsonl", output)
        state["completed"].add(result_id)
        state["done"] += 1
        progress(run_dir, completedRequests=state["done"], failedRequests=state["failed"],
                 decisions=state["counts"], currentSegment=state.get("currentSegment", 0))


# Qwen3-VL patchifies with patch_size * merge_size = 32 per side. ``infer`` turns the
# processor's own resize off so sampled frames keep their pre-scaled size, and that
# flag also covers these images: an exemplar cropped at e.g. 240x250 would reach the
# vision patch embedding unresized and fail its reshape.
GUARD_IMAGE_MULTIPLE = 32


def _guard_images(request: RunRequest):
    """Manually drawn guard exemplars as RGB images; unreadable files drop out."""
    from PIL import Image

    images = []
    for reference in request.guardReferences:
        path = Path(reference.imagePath)
        if not path.is_file():
            continue
        image = Image.open(path).convert("RGB")
        width, height = image.size
        aligned = (max(GUARD_IMAGE_MULTIPLE, round(width / GUARD_IMAGE_MULTIPLE) * GUARD_IMAGE_MULTIPLE),
                   max(GUARD_IMAGE_MULTIPLE, round(height / GUARD_IMAGE_MULTIPLE) * GUARD_IMAGE_MULTIPLE))
        images.append(image if aligned == (width, height)
                      else image.resize(aligned, Image.Resampling.BICUBIC))
    return images


def _behavior_row(run_dir, request, rule, result_id, window):
    return {"schemaVersion": "1", "runId": run_dir.name, "videoId": request.videoId,
            "resultId": result_id, "triggerKind": "behavior.sample", "triggerSec": window["startSec"],
            "sampleIndex": window["index"], "trackId": None, "trackSegmentId": None, "poiId": None,
            "direction": None, "identityAmbiguous": False, "eventDefinitionId": rule.id,
            "description": rule.description, "eventCriteria": rule.criteria or [rule.description],
            "confidenceType": "model_self_reported_uncalibrated", "modelDecisionConfidence": None,
            "inferenceStatus": "succeeded", "decision": "uncertain", "segments": []}


def _rule_subsets(raw: str, rules, start: float, end: float):
    """Per-rule condition subsets re-indexed from 0; empty when that rule is unusable.

    ``parse_answer`` drops every condition when the answer does not cover all rules at
    once, which for a multi-rule clip would void the rules the model did answer. Each
    rule's slice is parsed on its own instead, so one incomplete rule only costs its own
    verdict and falls back to the model's stated decision.
    """
    try:
        data = json.loads(json_body(raw))
    except (ValueError, TypeError):
        return {rule.id: [] for rule in rules}
    conditions = data.get("conditions") if isinstance(data, dict) else None
    subsets, offset = {}, 0
    for rule in rules:
        count = len(rule.criteria or [rule.description])
        picked = []
        if isinstance(conditions, list):
            for item in conditions:
                if not isinstance(item, dict):
                    continue
                index = item.get("index", item.get(" index"))
                if isinstance(index, int) and not isinstance(index, bool) and offset <= index < offset + count:
                    picked.append({**item, "index": index - offset})
        subsets[rule.id] = []
        if picked:
            try:
                parsed = parse_answer(json.dumps({**data, "conditions": picked}, ensure_ascii=False),
                                      start, end, count, trigger=None, check_timestamps=False)
            except (ValueError, TypeError):
                parsed = None
            if parsed is not None:
                subsets[rule.id] = parsed.conditions
        offset += count
    return subsets


def _process_behavior_sample(run_dir, config, request, window, rules, state, images):
    """One sampled clip: a single inference describes guards and judges every rule."""
    sample_id = f"behavior-{window['index']:04d}"
    start, end = window["startSec"], window["endSec"]
    outputs = {}
    for rule in rules:
        result_id = f"{sample_id}-{rule.id}"
        if result_id not in state["completed"]:
            outputs[rule.id] = _behavior_row(run_dir, request, rule, result_id, window)
    if not outputs:
        return
    try:
        frames, metadata, manifest = build_behavior_sample(run_dir, config, request, start, end, sample_id)
        part = {"window": manifest["window"], "quality": dict(manifest["quality"]),
                "sampleManifest": f"samples/{sample_id}.json", "previewPath": f"previews/{sample_id}.jpg"}
        answer, answer_raw = None, ""
        if request.dryRun:
            part.update(decision="uncertain", reason="仅抽帧预览，未调用模型", modelDecisionConfidence=None,
                        downgradeReasons=[])
        else:
            if state["model"] is None:
                state["model"] = Qwen(config["modelPath"])
                write_json(run_dir / "runtime.json", state["model"].runtime)
            model = state["model"]
            criteria_total = sum(len(rule.criteria or [rule.description]) for rule in rules)
            question = guard_prompt(manifest, rules, reference_count=len(images))
            raw_dir = run_dir / "raw"
            raw_dir.mkdir(exist_ok=True)
            part["requestFingerprint"] = digest({"version": VERSION, "prompt": question, "manifest": manifest,
                                                 "model": config["modelPath"], "maxTokens": request.maxNewTokens,
                                                 "runtime": model.runtime, "video": config["video"]["sha256"]})
            (raw_dir / f"{sample_id}.prompt.txt").write_text(question, encoding="utf-8")
            last_error, attempts = None, []
            for attempt in range(2):
                (raw_dir / f"{sample_id}-{attempt}.prompt.txt").write_text(question, encoding="utf-8")
                raw, stats = model.infer(frames, metadata, question, request.maxNewTokens, images=images)
                raw_path = f"raw/{sample_id}-{attempt}.txt"
                (run_dir / raw_path).write_text(raw, encoding="utf-8")
                attempts.append({"rawOutputPath": raw_path, **stats})
                try:
                    if stats["generationTruncated"] and not complete_json_answer(raw):
                        raise ValueError("generation_truncated_or_timeout")
                    parsed = parse_answer(raw, start, end, criteria_total, trigger=None, check_timestamps=False)
                    if not parsed.videoDescription or not parsed.videoDescription.strip():
                        raise ValueError("missing_video_description")
                    answer = parsed
                    last_error = None
                    break
                except (ValueError, TypeError) as exc:
                    last_error = exc
                    attempts[-1]["parseError"] = str(exc)
                    question = guard_prompt(manifest, rules, reference_count=len(images), retry=True)
            part["attempts"] = attempts
            if last_error:
                write_json(run_dir / "samples" / f"{sample_id}-failure.json",
                           {"attempts": attempts, "error": str(last_error)})
                raise ValueError(f"invalid_output: {last_error}")
            part["rawOutputPath"] = attempts[-1]["rawOutputPath"]
            part["guards"] = [guard.model_dump() for guard in answer.guards]
            part["combinedModelDecision"] = answer.decision
            answer_raw = raw
        subsets = _rule_subsets(answer_raw, rules, start, end) if answer is not None else {}
        for rule in rules:
            output = outputs.get(rule.id)
            if output is None:
                continue
            rule_part = dict(part)
            if answer is not None:
                # The model states one verdict for the whole clip, so that is what the
                # per-rule record reports; the rule's own conditions decide the outcome
                # and a mismatch between the two stays visible.
                sub = ModelAnswer(decision=answer.decision,
                                  confidence=answer.confidence if len(rules) == 1 else None,
                                  reason=answer.reason, videoDescription=answer.videoDescription,
                                  conditions=subsets.get(rule.id, []))
                sub._parse_warnings = list(answer._parse_warnings)
                apply_answer(rule_part, sub, sample_times=manifest["sampleTimesSeconds"],
                             source_indices=manifest["sourceFrameIndices"], trigger=None)
            output["segments"] = [rule_part]
            aggregate_result(output)
            for key in ("guards", "combinedModelDecision", "rawOutputPath", "attempts", "requestFingerprint"):
                if key in rule_part:
                    output[key] = rule_part[key]
            if request.dryRun:
                output["inferenceStatus"] = "dry_run"
            state["counts"][output["decision"]] += 1
        del frames
    except Exception as exc:
        state["failed"] += len(outputs)
        for output in outputs.values():
            output.update(inferenceStatus="failed", decision="uncertain", error=f"{type(exc).__name__}: {exc}",
                          reason="推理或证据处理失败，不代表事件未发生。")
            append_json(run_dir / "errors.jsonl", {"resultId": output["resultId"], "error": output["error"]})
        if state["model"]:
            state["model"].torch.cuda.empty_cache()
    for output in outputs.values():
        append_json(run_dir / "results.jsonl", output)
        state["completed"].add(output["resultId"])
        state["done"] += 1
    progress(run_dir, completedRequests=state["done"], failedRequests=state["failed"],
             decisions=state["counts"], currentSegment=state.get("currentSegment", 0))


def _integrity_pairs(run_dir, request, events):
    """Zone-level integrity verdicts paired with their bound event definitions.

    Every zone yields either one pair per confirmed change interval (positive)
    or a single negative pair when the region stayed static for the whole video,
    so the preset rule is always visible in the records.
    """
    path = run_dir / "integrity.json"
    if not path.exists():
        return []
    zones = {z.id: z for z in request.integrityZones}
    pairs = []
    for zone_id, timeline in read_json(path).get("zones", {}).items():
        zone = zones.get(zone_id)
        if zone is None:
            continue
        intervals = timeline.get("intervals", [])
        for event in events.values():
            if "integrity.change" not in event.triggerKinds or (event.integrityIds and zone_id not in event.integrityIds):
                continue
            if intervals:
                for index, interval in enumerate(intervals):
                    pairs.append((zone, index, interval, event, timeline))
            else:
                pairs.append((zone, -1, None, event, timeline))
    return pairs


def _integrity_review_frames(run_dir, evidence, onset, confirmed, duration):
    """Before/after crops as a two-frame sample for the optional VLM review."""
    import math

    import numpy as np
    from PIL import Image

    frames = []
    for key in ("before", "after"):
        path = run_dir / evidence.get(key, "")
        if not path.is_file():
            return None, None
        frames.append(np.asarray(Image.open(path).convert("RGB").resize((256, 256), Image.Resampling.BICUBIC)))
    metadata = {"fps": 1000.0, "duration": duration, "total_num_frames": math.ceil(duration * 1000),
                "frames_indices": [round(onset * 1000), round(confirmed * 1000)]}
    return np.stack(frames), metadata


def _process_integrity(run_dir, config, request, zone, index, interval, event, state, timeline=None):
    """Emit one deterministic integrity.change verdict per zone interval.

    Positive intervals become match warnings; a zone without any confirmed
    interval becomes a single no_match record so negatives stay reviewable.
    Integrity verdicts come from measurable pixel evidence, not the model; the
    optional VLM review only re-checks structural vs lighting/occlusion changes.
    """
    timeline = timeline or {}
    negative = interval is None
    result_id = f"integrity-{zone.id}-{'none' if negative else index}-{event.id}"
    if result_id in state["completed"]:
        return
    duration = float(config["video"]["durationSec"])
    label = zone.label or zone.id
    if negative:
        onset = float(timeline.get("baselineSec") or 0.0)
        confirmed = onset
        offset, peak = None, 0.0
        evidence = {}
        reason = (f"完整性检测区「{label}」全程未检测到持续画面变化："
                  f"{timeline.get('sampleCount', 0)} 个抽样样本与基线比对（自 {onset:.1f}s 起监测）。")
        decision = "no_match"
    else:
        onset, confirmed = interval["onsetSec"], interval["confirmedSec"]
        offset, peak = interval.get("offsetSec"), interval["peakRatio"]
        evidence = interval.get("evidence") or {}
        reason = (f"完整性检测区「{label}」自 {onset:.1f}s 起出现持续画面变化："
                  f"峰值变化占比 {peak:.1%}，持续≥{zone.confirmSec:g}s 后确认")
        reason += f"，变化持续至 {offset:.1f}s。" if offset is not None else "，变化持续至视频结束。"
        decision = "match"
    start = max(0.0, onset - event.preSeconds)
    end = min(duration, (offset if offset is not None else confirmed) + event.postSeconds)
    if end <= start:
        end = min(duration, start + 1.0)
    quality = {"targetVisibleFraction": 1.0, "identityAmbiguous": False, "timeUnreliable": False,
               "contextTruncated": False, "medianTargetHeightPx": 256.0, "uniqueFrameCount": 4,
               "observationContextMissing": False, "evidenceTimeOutsideWindow": False}
    part = {"window": {"startSec": start, "endSec": end}, "quality": quality,
            "previewPath": evidence.get("context") or evidence.get("after"), "sampleManifest": None,
            "decision": decision, "reason": reason, "modelDecisionConfidence": None, "qualityWarnings": []}
    output = {"schemaVersion": "1", "runId": run_dir.name, "videoId": request.videoId,
              "resultId": result_id, "poiId": zone.id, "triggerKind": "integrity.change", "triggerSec": onset,
              "eventDefinitionId": event.id, "description": event.description,
              "eventCriteria": event.criteria or [event.description],
              "confidenceType": "deterministic_cv", "modelDecisionConfidence": None,
              "inferenceStatus": "deterministic", "decision": decision, "deterministicDecision": decision,
              "integrityEvidence": {"zoneId": zone.id, "label": label,
                                    "onsetSec": None if negative else onset,
                                    "offsetSec": offset, "confirmedSec": None if negative else confirmed,
                                    "peakRatio": peak, "sampleFps": zone.sampleFps,
                                    "confirmSec": zone.confirmSec, "changed": not negative,
                                    "sampleCount": timeline.get("sampleCount", 0),
                                    "baselineSec": timeline.get("baselineSec"), **evidence},
              "segments": [part], "window": part["window"], "quality": quality,
              "previewPath": part["previewPath"], "reason": reason,
              "qualityWarnings": [], "downgradeReasons": []}
    try:
        if not negative and zone.vlmReview and not request.dryRun:
            frames, metadata = _integrity_review_frames(run_dir, evidence, onset, confirmed, duration)
            if frames is None:
                part["qualityWarnings"].append("integrity_evidence_missing")
            else:
                if state["model"] is None:
                    state["model"] = Qwen(config["modelPath"])
                    write_json(run_dir / "runtime.json", state["model"].runtime)
                model = state["model"]
                question = integrity_prompt(zone, event, interval)
                raw_dir = run_dir / "raw"
                raw_dir.mkdir(exist_ok=True)
                criteria_count = len(event.criteria or [event.description])
                last_error = None
                for attempt in range(2):
                    (raw_dir / f"{result_id}-{attempt}.prompt.txt").write_text(question, encoding="utf-8")
                    raw, stats = model.infer(frames, metadata, question, request.maxNewTokens)
                    raw_path = f"raw/{result_id}-{attempt}.txt"
                    (run_dir / raw_path).write_text(raw, encoding="utf-8")
                    try:
                        if stats["generationTruncated"] and not complete_json_answer(raw):
                            raise ValueError("generation_truncated_or_timeout")
                        answer = parse_answer(raw, start, end, criteria_count, trigger=onset, check_timestamps=False)
                        conj, warnings = decision_from_conditions(answer.conditions, criteria_count)
                        part.update(decision=conj or answer.decision, modelDecision=answer.decision,
                                    modelDecisionConfidence=answer.confidence, reason=answer.reason,
                                    videoDescription=answer.videoDescription,
                                    conditions=[c.model_dump() for c in answer.conditions],
                                    qualityWarnings=list(dict.fromkeys(part["qualityWarnings"] + warnings)),
                                    rawOutputPath=raw_path)
                        last_error = None
                        break
                    except (ValueError, TypeError) as exc:
                        last_error = exc
                del frames
                if last_error:
                    # A failed review never cancels the measurable CV warning.
                    part["qualityWarnings"].append("integrity_vlm_review_failed")
                else:
                    output["inferenceStatus"] = "succeeded"
        output["decision"] = part["decision"]
        output["reason"] = part["reason"]
        output["modelDecision"] = part.get("modelDecision")
        output["modelDecisionConfidence"] = part.get("modelDecisionConfidence")
        output["videoDescription"] = part.get("videoDescription")
        output["conditions"] = part.get("conditions", [])
        output["qualityWarnings"] = part["qualityWarnings"]
        state["counts"][output["decision"]] += 1
    except Exception as exc:
        state["failed"] += 1
        output.update(inferenceStatus="failed", decision="uncertain", error=f"{type(exc).__name__}: {exc}",
                      reason="完整性证据处理失败，不代表区域未发生变化。")
        append_json(run_dir / "errors.jsonl", {"resultId": result_id, "error": output["error"]})
        if state["model"]:
            state["model"].torch.cuda.empty_cache()
    append_json(run_dir / "results.jsonl", output)
    state["completed"].add(result_id)
    state["done"] += 1
    progress(run_dir, completedRequests=state["done"], failedRequests=state["failed"],
             decisions=state["counts"], currentSegment=state.get("currentSegment", 0))


def _cue_pairs(request: RunRequest, events: dict, timelines: dict):
    """One entry per forced-passage channel and signal episode."""
    lines = {p.id: p for p in request.pois if p.kind == "line" and p.pairIndex is not None}
    zones = {p.id: p for p in request.pois if p.kind == "zone" and p.pairIndex is not None}
    cues = {c.id: c for c in request.cues if c.pairIndex is not None}
    pairs = []
    for event in events.values():
        if event.category != "forced_passage":
            continue
        line_by_index = {lines[i].pairIndex: lines[i] for i in event.poiIds if i in lines}
        zone_by_index = {zones[i].pairIndex: zones[i] for i in event.poiIds if i in zones}
        cue_by_index = {cues[i].pairIndex: cues[i] for i in event.cueIds if i in cues}
        for index, line in line_by_index.items():
            cue = cue_by_index.get(index)
            if cue is None:
                continue
            raw = timelines.get(cue.id, {}).get("intervals", [])
            for episode_index, episode in enumerate(merge_cue_episodes(raw, event.cueDedupeSec)):
                pairs.append((event, line, zone_by_index.get(index), cue, episode_index,
                              episode["interval"], episode["rawTriggerCount"]))
    return pairs


def _process_cue_candidate(run_dir, config, request, event, line, zone, cue, episode_index, interval,
                           raw_trigger_count, candidates, grouped, state, *, target_index=None):
    """One deterministic verdict per signal episode (no model call by default)."""
    result_id = f"cue-{cue.id}-{episode_index}-{event.id}"
    if result_id in state["completed"]:
        return
    duration = float(config["video"]["durationSec"])
    onset, offset = interval
    start = max(0.0, onset - event.preSeconds)
    end = min(duration, offset + event.postSeconds)
    if end <= start:
        end = min(duration, start + 1.0)
    target = select_cue_target(candidates, line, zone, start, end, onset, index=target_index)
    primary = line if target is None or target.get("triggerKind") == "line.cross" else (zone or line)
    candidate = {
        "candidateId": f"cue-{event.id}-{cue.id}-{episode_index}",
        "triggerKind": "cue.on", "cueId": cue.id, "cueLabel": cue.label or cue.id,
        "pairIndex": cue.pairIndex, "cueInterval": [onset, offset], "rawTriggerCount": raw_trigger_count,
        "poiId": primary.id, "poiLabel": primary.label or primary.id, "poiKind": primary.kind,
        "triggerSec": onset, "trackId": None, "trackSegmentId": None, "direction": None,
        "identityAmbiguous": False,
    }
    quality_warnings = []
    if target is None:
        decision = "no_match"
        entry_sec, retreat_sec, retreat_kind = None, None, None
        reason = (f"信号区「{cue.label or cue.id}」亮起，但配对"
                  f"{'计数区' if primary.kind == 'zone' else '计数线'}「{primary.label or primary.id}」窗口内无人通过")
        quality_warnings.append("no_subject")
    else:
        candidate.update(trackId=target.get("trackId"), trackSegmentId=target.get("trackSegmentId"),
                         direction=target.get("direction"), identityAmbiguous=target.get("identityAmbiguous", False))
        entry_sec = target["triggerSec"]
        retreat = retreat_event(target, grouped, entry_sec, entry_sec + RETREAT_SECONDS)
        if retreat is None:
            decision = "match"
            retreat_sec, retreat_kind = None, None
            reason = (f"信号区「{cue.label or cue.id}」亮起，配对{'计数区' if primary.kind == 'zone' else '计数线'}"
                      f"「{primary.label or primary.id}」内目标进入后 {RETREAT_SECONDS:g} 秒内未退回")
            try:
                if not tracked_through(run_dir, target, entry_sec, entry_sec + RETREAT_SECONDS, request.maxGapSeconds):
                    quality_warnings.append("tracking_gap")
            except Exception:
                quality_warnings.append("tracking_check_failed")
        else:
            decision = "no_match"
            retreat_sec, retreat_kind = retreat["triggerSec"], retreat["triggerKind"]
            reason = (f"信号区「{cue.label or cue.id}」亮起后，目标在 {retreat_sec:.1f}s "
                      f"（{'离开计数区' if retreat_kind == 'zone.leave' else '反向跨线'}）退回，不算强行通过")
    cue_evidence = {
        "cueIds": [cue.id], "triggerCueId": cue.id, "cueLabel": cue.label or cue.id,
        "pairIndex": cue.pairIndex, "poiId": primary.id, "poiLabel": primary.label or primary.id,
        "poiKind": primary.kind, "state": "on", "onsetSec": onset, "interval": [onset, offset],
        "rawTriggerCount": raw_trigger_count, "retreated": retreat_sec is not None,
        "retreatSec": retreat_sec, "retreatKind": retreat_kind, "entrySec": entry_sec,
    }
    segments = []
    # A signal-only episode with no subject is an audit row; decoding its
    # window would only produce a preview of an empty channel. Keep the
    # evidence budget for episodes that actually have someone to review.
    if target is not None:
        try:
            deterministic = {"decision": decision, "reason": reason}
            segments = _build_deterministic_evidence(run_dir, config, request, candidate, event, result_id, deterministic)
        except Exception:
            quality_warnings.append("cue_evidence_missing")
    output = {
        "schemaVersion": "1", "runId": run_dir.name, "videoId": request.videoId, **candidate,
        "eventDefinitionId": event.id, "description": event.description, "resultId": result_id,
        "eventCriteria": event.criteria or [event.description],
        "confidenceType": "deterministic_cue", "modelDecisionConfidence": None,
        "inferenceStatus": "deterministic", "decision": decision, "deterministicDecision": decision,
        "cueEvidence": cue_evidence, "retreatSec": retreat_sec, "retreatKind": retreat_kind,
        "reason": reason, "qualityWarnings": quality_warnings, "downgradeReasons": [],
        "segments": segments,
    }
    if segments:
        first = segments[0]
        for key in ("window", "quality", "previewPath", "sampleManifest"):
            output[key] = first[key]
    else:
        output["window"] = {"startSec": start, "endSec": end}
        output["quality"] = None
    append_json(run_dir / "results.jsonl", output)
    state["completed"].add(result_id)
    state["done"] += 1
    state["counts"][decision] += 1
    progress(run_dir, completedRequests=state["done"], failedRequests=state["failed"],
             decisions=state["counts"], currentSegment=state.get("currentSegment", 0))


def understand(run_dir: Path):
    config = read_json(run_dir / "request.json")
    request = RunRequest.model_validate(config["request"])
    candidates = list(iter_jsonl(run_dir / "candidates.jsonl"))
    events = {e.id: e for e in request.events if e.enabled}
    pois = {p.id: p for p in request.pois}
    retreat_ids = retreat_candidate_ids(candidates)
    entry_candidates = [c for c in candidates if c["candidateId"] not in retreat_ids and _is_entry(c, pois)
                        and c.get("eventDefinitionIds")]
    integrity_pairs = _integrity_pairs(run_dir, request, events)
    timelines = load_cue_timelines(run_dir) if any(event.cueIds for event in events.values()) else {}
    cue_pairs = _cue_pairs(request, events, timelines)
    guard_rules = behavior_rules(request)
    windows = read_plan(run_dir).get("windows", []) if guard_rules else []
    # Sampled clips produce one record per enabled rule, so progress counts rows.
    total = sum(len(c["eventDefinitionIds"]) for c in entry_candidates) + len(integrity_pairs) + len(cue_pairs) \
        + len(windows) * len(guard_rules)
    # Logical time-range segments give progress granularity and crash recovery;
    # analysis stays in global time so results.jsonl needs no offset merge.
    segments = read_manifest(run_dir).get("segments") or [{"index": 0, "startSec": 0.0, "endSec": float("inf")}]
    completed = {row["resultId"] for row in iter_jsonl(run_dir / "results.jsonl") if "resultId" in row}
    progress(run_dir, stage="understanding", totalRequests=total, completedRequests=len(completed),
             failedRequests=0, segmentCount=len(segments), behaviorSamples=len(windows),
             behaviorRules=len(guard_rules))
    if not total:
        write_json(run_dir / "summary.json", {"resultCount": 0, "failedRequests": 0, "reason": "no_candidates", "dryRun": request.dryRun})
        return
    state = {"model": None, "done": len(completed), "failed": 0,
             "counts": {"match": 0, "no_match": 0, "uncertain": 0}, "completed": completed, "currentSegment": 0}
    grouped = candidate_groups(candidates)
    target_index = build_target_index(candidates)
    # Deterministic integrity warnings stream first: they need no model warm-up
    # and remain available even when the run has no tracking candidates at all.
    for zone, index, interval, event, timeline in integrity_pairs:
        _process_integrity(run_dir, config, request, zone, index, interval, event, state, timeline)
    # Signal-triggered forced-passage rules: one verdict per deduplicated signal
    # episode, anchored on the paired counting line (or auxiliary zone).
    for event, line, zone, cue, episode_index, interval, raw_count in cue_pairs:
        _process_cue_candidate(run_dir, config, request, event, line, zone, cue, episode_index, interval,
                               raw_count, candidates, grouped, state, target_index=target_index)
    # Sampled guard-behavior clips: one inference per clip, one record per rule.
    if windows:
        images = _guard_images(request)
        for done, window in enumerate(windows, start=1):
            _process_behavior_sample(run_dir, config, request, window, guard_rules, state, images)
            progress(run_dir, behaviorSamples=len(windows), behaviorCompleted=done)
    for segment in segments:
        bucket = [c for c in entry_candidates if segment["startSec"] <= c["triggerSec"] < segment["endSec"]]
        if not bucket:
            continue
        state["currentSegment"] = segment["index"]
        progress(run_dir, currentSegment=segment["index"], segmentCount=len(segments))
        for candidate in bucket:
            _process_candidate(run_dir, config, request, candidate, events, state, grouped, timelines)
    write_json(run_dir / "summary.json", {"resultCount": state["done"], "failedRequests": state["failed"],
                                          "decisions": state["counts"], "dryRun": request.dryRun})
