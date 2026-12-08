from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import uuid
from pathlib import Path

from .contracts import RunRequest
from .models import validate_model_path
from .storage import VERSION, file_hash, read_json, write_json

ROOT = Path(__file__).resolve().parents[4]


def prepare(run_dir: Path, request: RunRequest, source: Path, video: dict, data_root: Path):
    # Validate before creating a run or starting expensive tracking.
    # Preview-only runs do not load a VLM and remain usable without weights.
    model_path = str(Path(request.modelPath).expanduser().resolve()) if request.dryRun else validate_model_path(request.modelPath)
    # Guard exemplars are drawn once and reused by every run of a batch, so the
    # paths are frozen here; a missing image must fail before tracking starts.
    references = [reference.model_copy(update={"imagePath": str(Path(reference.imagePath).expanduser().resolve())})
                  for reference in request.guardReferences]
    if not request.dryRun:
        missing = [reference.imagePath for reference in references if not Path(reference.imagePath).is_file()]
        if missing:
            raise ValueError(f"Guard reference image not found: {missing[0]}")
    request = request.model_copy(update={"modelPath": model_path, "guardReferences": references})
    run_dir.mkdir(parents=True, exist_ok=False)
    pose_python = os.environ.get("VLM_POSE_PYTHON", sys.executable)
    config = {"request": request.model_dump(), "sourcePath": str(source.resolve()), "video": video,
              "poseModelPath": str(ROOT / "backend/models/yolo11m-pose.pt"),
              "modelPath": model_path,
              "posePython": pose_python,
              "qwenPython": os.environ.get("VLM_PYTHON") or sys.executable,
              "cacheRoot": str(data_root / "cache")}
    write_json(run_dir / "request.json", config)
    write_json(run_dir / "manifest.json", {"version": VERSION, "sourceSha256": video["sha256"],
                                           "configuration": config, "createdBy": "ultra_rules.vlm"})
    queued_at = time.time()
    write_json(run_dir / "status.json", {"runId": run_dir.name, "videoId": request.videoId,
                                         "fileName": video["fileName"], "videoDurationSec": video.get("durationSec"),
                                         # startedAt stays the legacy enqueue clock; the executable
                                         # split is queuedAt (enqueue) + startedRunningAt (worker start).
                                         "state": "queued", "startedAt": queued_at, "queuedAt": queued_at,
                                         "startedRunningAt": None})
    # Library display name: <video name>_<timestamp to minute>, so each run is
    # identifiable without relying on the internal random run id.
    write_json(run_dir / "library.json", {"displayName": f"{video['fileName']}_{time.strftime('%Y%m%d_%H%M')}"})
    return config


def main():
    parser = argparse.ArgumentParser(description="POI-triggered Qwen3-VL offline analysis")
    sub = parser.add_subparsers(dest="command", required=True)
    for phase in ("segment", "tracking", "cues", "integrity", "detect", "behavior", "understanding", "reprocess"):
        sub.add_parser(phase).add_argument("--run-dir", type=Path, required=True)
    analyze = sub.add_parser("analyze")
    analyze.add_argument("--input", type=Path, required=True)
    analyze.add_argument("--config", type=Path, required=True, help="RunRequest JSON (POIs and event definitions)")
    analyze.add_argument("--output", type=Path, default=ROOT / "Rules/data/vlm")
    analyze.add_argument("--dry-run", action="store_true")
    calibrate = sub.add_parser("calibrate")
    calibrate.add_argument("--input", type=Path, required=True)
    calibrate.add_argument("--cue", type=Path, required=True, help="CueDefinition JSON (id + points polygon)")
    calibrate_integrity = sub.add_parser("calibrate-integrity")
    calibrate_integrity.add_argument("--input", type=Path, required=True)
    calibrate_integrity.add_argument("--zone", type=Path, required=True, help="IntegrityZone JSON (id + points polygon)")
    args = parser.parse_args()
    if args.command == "segment":
        from .segmenting import run_segment_phase
        run_segment_phase(args.run_dir)
    elif args.command == "tracking":
        from .observations import track
        track(args.run_dir)
    elif args.command == "cues":
        from .cues import detect_run
        detect_run(args.run_dir)
    elif args.command == "integrity":
        from .integrity import detect_run
        detect_run(args.run_dir)
    elif args.command == "detect":
        from .combined import analyze_run
        analyze_run(args.run_dir)
    elif args.command == "behavior":
        from .behavior import run_behavior_phase
        run_behavior_phase(args.run_dir)
    elif args.command == "understanding":
        from .qwen_worker import understand
        understand(args.run_dir)
    elif args.command == "reprocess":
        from .reprocess import reprocess_run
        print(reprocess_run(args.run_dir))
    elif args.command == "calibrate":
        from .contracts import CueDefinition
        from .cues import calibrate
        from .media import probe
        source = args.input.resolve()
        meta = probe(source)
        cue = CueDefinition.model_validate(read_json(args.cue))
        print(json.dumps(calibrate(source, meta, cue), ensure_ascii=False, indent=2))
    elif args.command == "calibrate-integrity":
        from .contracts import IntegrityZone
        from .integrity import calibrate
        from .media import probe
        source = args.input.resolve()
        meta = probe(source)
        zone = IntegrityZone.model_validate(read_json(args.zone))
        print(json.dumps(calibrate(source, meta, zone), ensure_ascii=False, indent=2))
    else:
        from .media import probe
        from .runner import run
        source = args.input.resolve()
        meta = {**probe(source), "sha256": file_hash(source), "fileName": source.name}
        raw = read_json(args.config)
        raw.setdefault("videoId", meta["sha256"][:24])
        if args.dry_run:
            raw["dryRun"] = True
        request = RunRequest.model_validate(raw)
        upload_dir = args.output.resolve() / "uploads" / request.videoId
        upload_dir.mkdir(parents=True, exist_ok=True)
        local_source = upload_dir / f"source{source.suffix.lower()}"
        if (upload_dir / "video.json").exists():
            existing = read_json(upload_dir / "video.json")
            if existing["sha256"] != meta["sha256"]:
                raise ValueError("videoId already refers to a different source")
        elif source != local_source:
            shutil.copy2(source, local_source)
        meta.update(videoId=request.videoId, sourceName=local_source.name)
        write_json(upload_dir / "video.json", meta)
        source = local_source
        run_dir = args.output.resolve() / "runs" / f"vlm-{uuid.uuid4().hex}"
        prepare(run_dir, request, source, meta, args.output.resolve())
        print(f"run_dir={run_dir}", flush=True)
        run(run_dir)
        status = read_json(run_dir / "status.json")
        print(status, flush=True)
        if status["state"] != "completed":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
