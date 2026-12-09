from __future__ import annotations

import hashlib
import math
import mimetypes
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import event_rules, vlm_jobs
from .vlm_jobs import TERMINAL, AnalysisParameters, RunRequest, iter_jsonl, prepare, read_json, write_json

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("VLM_DATA_ROOT", str(ROOT / "Rules/data/vlm"))).resolve()
# Surveillance deployments analyze 12-24h recordings in one run. Both limits are
# byte/hour thresholds for the upload only; set 0 to disable a check entirely.
MAX_BYTES = int(os.environ.get("VLM_MAX_UPLOAD_BYTES", str(128 * 1024**3)))
MAX_DURATION_SEC = float(os.environ.get("VLM_MAX_DURATION_SEC", "172800"))
CHUNK_SIZE = 16 * 1024 * 1024
# Surveillance exports commonly use transport streams (.ts/.mts) and program
# streams (.mpg/.mpeg); the browser cannot play them, but analysis and the
# preview remux both read them natively.
ALLOWED_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm",
                    ".ts", ".mts", ".m2ts", ".mpg", ".mpeg"}
# Explicit types: mimetypes maps .ts to a non-video type on common systems.
SOURCE_TYPES = {".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/quicktime",
                ".mkv": "video/x-matroska", ".avi": "video/x-msvideo", ".webm": "video/webm",
                ".ts": "video/mp2t", ".mts": "video/mp2t", ".m2ts": "video/mp2t",
                ".mpg": "video/mpeg", ".mpeg": "video/mpeg"}
# Server-side file picker roots for remote deployments: the browser must not open
# a local file dialog for videos that already live on this machine. Several roots
# may be configured as a path-separated list; without configuration the picker
# starts at the home directory and adds mounted external drives.
BROWSE_ROOT = os.environ.get("VLM_BROWSE_ROOT", str(Path.home()))
BROWSE_LIMIT = 500
# Removable/external drives are mounted under these directories by convention;
# any other location must be configured explicitly so system mounts stay hidden.
EXTERNAL_MOUNT_DIRS = ("/mnt", "/media", "/run/media")
MOUNTS_FILE = Path("/proc/mounts")
BROWSE_MOUNTS = os.environ.get("VLM_BROWSE_MOUNTS", "1") == "1"
PSEUDO_FILESYSTEMS = {"tmpfs", "devtmpfs", "overlay", "squashfs", "ramfs"}
# Folder imports walk the whole subtree, so one camera tree can hold far more
# recordings than a single listing. Cap the files examined in one call and
# report truncation instead of silently dropping recordings; 0 = unlimited.
FOLDER_IMPORT_LIMIT = int(os.environ.get("VLM_FOLDER_IMPORT_LIMIT", "2000"))
router = APIRouter(prefix="/api/vlm", tags=["vlm"])
# In-flight chunked uploads: uploadId -> {dest, suffix, filename, received, size}
_pending_uploads: dict[str, dict] = {}

# One GPU worker at a time: submitted runs stay "queued" until the scheduler
# launches them in submission order. State lives on disk, so the queue survives
# a backend restart and the browser can re-attach by polling /runs?active=true.
MAX_CONCURRENT = 1
# Lazy evidence previews are generated on first artifact access; serialize the
# rare render so two requests cannot write the same JPEG concurrently.
_preview_lock = threading.Lock()
_scheduler_lock = threading.RLock()
_scheduler_stop = threading.Event()
_scheduler_thread: threading.Thread | None = None


def _occupies_worker(run_dir: Path, state: str) -> bool:
    # A terminal status written milliseconds before the worker process exits still
    # holds the worker lock, so process liveness wins over the status file.
    return (state not in TERMINAL and state != "queued") or vlm_jobs.owner_alive(run_dir)


def _started_at(run_dir: Path) -> float:
    try:
        return float(read_json(run_dir / "status.json").get("startedAt") or 0)
    except (OSError, ValueError, KeyError, TypeError):
        return 0.0


def _pump():
    """Launch the oldest queued run while the worker slot is free."""
    root = DATA_ROOT / "runs"
    if not root.exists():
        return
    # Cheap scan first: the full status pass (which may rewrite stale records) only
    # runs while something is waiting and the worker slot looks free.
    queued, busy = [], 0
    for status_path in root.glob("*/status.json"):
        try:
            state = read_json(status_path).get("state", "unknown")
        except (OSError, ValueError, TypeError):
            continue
        if state == "queued":
            queued.append(status_path.parent)
        elif state not in TERMINAL:
            busy += 1
    if not queued or busy >= MAX_CONCURRENT:
        return
    with vlm_jobs.launch_lock, _scheduler_lock:
        pending = []
        for folder in queued:
            try:
                state = vlm_jobs.status(folder).get("state", "unknown")
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if _occupies_worker(folder, state):
                busy += 1
            elif state == "queued" and not (folder / "cancel.requested").exists():
                pending.append(folder)
        if busy >= MAX_CONCURRENT or not pending:
            return
        pending.sort(key=_started_at)
        for folder in pending:
            config, error = {}, None
            try:
                config = read_json(folder / "request.json")
            except Exception as exc:
                error = f"Cannot read run request: {exc}"
            if error is None:
                try:
                    vlm_jobs.launch(folder, config["posePython"])
                    return
                except Exception as exc:
                    error = f"Worker launch failed: {exc}"
            previous = read_json(folder / "status.json") if (folder / "status.json").exists() else {}
            write_json(folder / "status.json", {**previous, "runId": folder.name,
                                                "videoId": config.get("request", {}).get("videoId"),
                                                "fileName": config.get("video", {}).get("fileName"),
                                                "videoDurationSec": config.get("video", {}).get("durationSec"),
                                                "state": "failed", "error": error,
                                                "finishedAt": time.time(), "updatedAt": time.time()})


def _scheduler_loop():
    while not _scheduler_stop.is_set():
        try:
            _pump()
        except Exception:  # pragma: no cover - the queue must never kill the loop
            pass
        _scheduler_stop.wait(2.0)


def start_scheduler():
    global _scheduler_thread
    if _scheduler_thread is not None and _scheduler_thread.is_alive():
        return
    _scheduler_stop.clear()
    _scheduler_thread = threading.Thread(target=_scheduler_loop, name="vlm-queue", daemon=True)
    _scheduler_thread.start()


def stop_scheduler():
    _scheduler_stop.set()
    thread = _scheduler_thread
    if thread is not None and thread.is_alive() and thread is not threading.current_thread():
        thread.join(timeout=3)


def directory(kind: str, identifier: str):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", identifier):
        raise HTTPException(400, "Invalid identifier")
    path = DATA_ROOT / kind / identifier
    if not path.is_dir() or not path.resolve().is_relative_to((DATA_ROOT / kind).resolve()):
        raise HTTPException(404, "Not found")
    return path


@router.get("/defaults")
def defaults():
    return read_json(ROOT / "Rules/configs/vlm_events.json")


@router.get("/parameters")
def parameters():
    from ultra_rules.vlm.models import available_models

    return {"defaults": AnalysisParameters().model_dump(),
            "fields": AnalysisParameters.model_json_schema()["properties"], "models": available_models()}


@router.get("/event-rules")
def get_event_rules():
    return event_rules.load(DATA_ROOT)


@router.post("/event-rules/batch")
def save_event_rules(request: event_rules.Batch):
    return event_rules.save(DATA_ROOT, request)


def _too_large(size: int) -> bool:
    return MAX_BYTES > 0 and size > MAX_BYTES


def _finalize_upload(dest: Path, source: Path, video_id: str, filename: str, size: int, sha: str):
    """Probe, validate limits and persist video.json for a fully received file."""
    try:
        from ultra_rules.vlm.media import probe

        meta = probe(source)
    except Exception as exc:
        raise HTTPException(400, f"Cannot decode video: {exc}") from exc
    if MAX_DURATION_SEC > 0 and meta["durationSec"] > MAX_DURATION_SEC:
        hours = meta["durationSec"] / 3600
        raise HTTPException(400, f"Video is {hours:.1f}h long, over the {MAX_DURATION_SEC / 3600:.1f}h limit; "
                                 "raise VLM_MAX_DURATION_SEC (seconds, 0 = unlimited) to analyze it")
    if meta["width"] * meta["height"] > 33_177_600:
        raise HTTPException(400, "Video exceeds 8K analysis limit")
    meta.update(videoId=video_id, fileName=Path(filename or "video").name,
                sha256=sha, sizeBytes=size, sourceName=source.name)
    write_json(dest / "video.json", meta)
    return meta


class VideoImport(BaseModel):
    path: str = Field(min_length=1, max_length=2048)


class GuardReferenceCreate(BaseModel):
    videoId: str = Field(min_length=1, max_length=80)
    timeSec: float = Field(default=0, ge=0)
    points: list[tuple[float, float]] = Field(min_length=3, max_length=100)
    label: str = Field(default="", max_length=200)


def _guard_reference_dir() -> Path:
    return DATA_ROOT / "guard-refs"


def _guard_reference_id(reference_id: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", reference_id):
        raise HTTPException(400, "Invalid identifier")
    return reference_id


class FolderImport(BaseModel):
    path: str = Field(min_length=1, max_length=2048)


def _external_mounts() -> list[Path]:
    """Readable external drives mounted under the conventional mount directories."""
    try:
        lines = MOUNTS_FILE.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    bases = [Path(base) for base in EXTERNAL_MOUNT_DIRS]
    mounts: list[Path] = []
    for line in lines:
        parts = line.split()
        # Only real block devices; network shares and pseudo filesystems stay out.
        if len(parts) < 3 or not parts[0].startswith("/dev/") or parts[2] in PSEUDO_FILESYSTEMS:
            continue
        point = Path(parts[1].replace("\\040", " "))
        if not any(point == base or base in point.parents for base in bases):
            continue
        try:
            resolved = point.resolve(strict=True)
        except OSError:
            continue
        if resolved.is_dir() and os.access(resolved, os.R_OK | os.X_OK):
            mounts.append(resolved)
    return mounts


def _browse_roots() -> list[Path]:
    """Every directory the picker may open, configured roots first."""
    configured = [BROWSE_ROOT] if isinstance(BROWSE_ROOT, Path) else str(BROWSE_ROOT).split(os.pathsep)
    roots: list[Path] = []
    for value in configured:
        if not str(value).strip():
            continue
        try:
            roots.append(Path(value).expanduser().resolve(strict=True))
        except OSError:
            raise HTTPException(500, "Configured VLM_BROWSE_ROOT does not exist") from None
    if BROWSE_MOUNTS:
        roots.extend(_external_mounts())
    unique, seen = [], set()
    for root in roots:
        if root not in seen:
            seen.add(root)
            unique.append(root)
    return unique


def _under_root(target: Path) -> Path:
    try:
        resolved = target.expanduser().resolve(strict=True)
    except OSError:
        raise HTTPException(404, "Path not found") from None
    for root in _browse_roots():
        if resolved == root or root in resolved.parents:
            return resolved
    raise HTTPException(400, "Path is outside the configured browse roots (VLM_BROWSE_ROOT)")


@router.get("/browse")
def browse(path: str = Query(default="", max_length=2048)):
    """List one directory of server-local videos for the remote file picker.

    Only the requested directory is read: opening a folder never walks its
    subfolders, so huge camera trees cost nothing until they are imported.
    """
    roots = _browse_roots()
    if not path:
        if len(roots) > 1:
            # Several roots: start at a virtual list of roots instead of guessing one.
            return {"root": "", "path": "", "parent": None,
                    "dirs": [{"name": str(root), "path": str(root)} for root in roots],
                    "files": [], "truncated": False}
        folder = root = roots[0]
    else:
        folder = _under_root(Path(path))
        root = next(candidate for candidate in roots if folder == candidate or candidate in folder.parents)
    if not folder.is_dir():
        raise HTTPException(400, "Not a directory")
    try:
        candidates = sorted(folder.iterdir(), key=lambda item: item.name.lower())
    except OSError:
        raise HTTPException(403, "Directory is not readable") from None
    dirs, files = [], []
    for candidate in candidates:
        if len(dirs) + len(files) >= BROWSE_LIMIT:
            break
        if candidate.name.startswith("."):
            continue
        try:
            resolved = candidate.resolve(strict=True)
        except OSError:
            continue  # broken symlink
        # Never expose (or walk into) anything the root does not cover, even
        # through a symlink that resolves back inside or outside the tree.
        if resolved != root and root not in resolved.parents:
            continue
        if candidate.is_dir():
            dirs.append({"name": candidate.name, "path": str(candidate)})
        elif candidate.is_file() and candidate.suffix.lower() in ALLOWED_SUFFIXES:
            stat = candidate.stat()
            files.append({"name": candidate.name, "path": str(candidate),
                          "size": stat.st_size, "mtime": stat.st_mtime})
    if folder != root:
        parent = str(folder.parent)
    else:
        # An empty parent means "back to the root list"; null means "top level".
        parent = "" if len(roots) > 1 else None
    return {"root": str(root), "path": str(folder), "parent": parent,
            "dirs": dirs, "files": files, "truncated": len(dirs) + len(files) >= BROWSE_LIMIT}


def _upload_index() -> dict[str, Path]:
    """sha256 → existing upload folder, built once for a batch import."""
    index: dict[str, Path] = {}
    uploads = DATA_ROOT / "uploads"
    if uploads.is_dir():
        for existing in uploads.glob("*/video.json"):
            try:
                meta = read_json(existing)
            except (OSError, ValueError):
                continue
            sha = str(meta.get("sha256") or "")
            if len(sha) == 64 and (existing.parent / str(meta.get("sourceName", ""))).is_file():
                index.setdefault(sha, existing.parent)
    return index


def _import_source(source: Path, index: dict[str, Path]) -> dict:
    """Register one server-side file, reusing identical content when present."""
    if not source.is_file():
        raise HTTPException(404, "Video file not found")
    if source.suffix.lower() not in ALLOWED_SUFFIXES:
        raise HTTPException(400, "Unsupported video extension")
    size = source.stat().st_size
    if not size:
        raise HTTPException(400, "Empty video")
    if _too_large(size):
        raise HTTPException(413, f"Video exceeds the {MAX_BYTES / 1024**3:.0f}GiB upload limit (VLM_MAX_UPLOAD_BYTES)")
    h = hashlib.sha256()
    with source.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            h.update(chunk)
    sha = h.hexdigest()
    existing = index.get(sha)
    if existing is not None:
        try:
            meta = read_json(existing / "video.json")
        except (OSError, ValueError):
            meta = {}
        if (existing / str(meta.get("sourceName", ""))).is_file():
            return {**meta, "reused": True}
    video_id = uuid.uuid4().hex
    dest = DATA_ROOT / "uploads" / video_id
    dest.mkdir(parents=True)
    target = dest / f"source{source.suffix.lower()}"
    try:
        try:
            os.link(source, target)
        except OSError:
            shutil.copyfile(source, target)
        meta = _finalize_upload(dest, target, video_id, source.name, size, sha)
    except Exception:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    index[sha] = dest
    return {**meta, "reused": False}


@router.post("/videos/import")
def import_video(request: VideoImport):
    """Register a server-side file as an uploaded video without any transfer.

    Reuses an existing copy of the same content, hard-links when the file
    already shares the uploads filesystem, and only falls back to a local copy
    across devices; bytes never travel over the browser's connection.
    """
    return _import_source(_under_root(Path(request.path)), _upload_index())


def _walk_videos(folder: Path, limit: int):
    """Every allowed video under ``folder``, subfolders included.

    Directory links are followed only while they stay inside the selected folder
    and a visited set stops link cycles, so a tree can never walk out of the
    operator's choice or loop forever. Hidden entries are skipped like the
    browser listing and an unreadable subfolder never aborts the walk.

    Returns ``(videos, dir_count, truncated)``; videos are ``(relative path, path)``
    sorted by relative path so recordings sharing a file name stay distinguishable.
    """
    videos: list[tuple[str, Path]] = []
    pending, visited = [folder], {folder}
    truncated = False
    while pending and not truncated:
        current = pending.pop()
        try:
            entries = sorted(current.iterdir(), key=lambda item: item.name.lower())
        except OSError:
            continue  # unreadable subfolder: report nothing instead of failing the batch
        for entry in entries:
            if entry.name.startswith("."):
                continue
            try:
                resolved = entry.resolve(strict=True)
            except OSError:
                continue  # broken symlink
            if resolved != folder and folder not in resolved.parents:
                continue  # link that leaves the selected folder
            if resolved.is_dir():
                if resolved not in visited:
                    visited.add(resolved)
                    pending.append(resolved)
            elif resolved.is_file() and entry.suffix.lower() in ALLOWED_SUFFIXES:
                if limit > 0 and len(videos) >= limit:
                    truncated = True
                    break
                videos.append((entry.relative_to(folder).as_posix(), entry))
    videos.sort(key=lambda item: item[0].lower())
    return videos, len(visited) - 1, truncated


@router.post("/videos/import-folder")
def import_folder(request: FolderImport):
    """Import every allowed video under one server-side folder, subfolders included.

    Batch recordings from one camera tree share the same frame geometry, so the
    caller draws regions once. Names are relative to the chosen folder, so
    recordings that share a file name stay distinguishable; unreadable or invalid
    files are reported individually and never abort the rest of the batch.
    """
    folder = _under_root(Path(request.path))
    if not folder.is_dir():
        raise HTTPException(400, "Not a directory")
    candidates, _dirs, truncated = _walk_videos(folder, FOLDER_IMPORT_LIMIT)
    videos, errors = [], []
    index = _upload_index()
    for relative, candidate in candidates:
        try:
            source = _under_root(candidate)
            meta = _import_source(source, index)
            videos.append({"videoId": meta["videoId"],
                           "fileName": meta.get("fileName") or source.name,
                           "relativePath": relative,
                           "sizeBytes": meta.get("sizeBytes") or source.stat().st_size,
                           "reused": bool(meta.get("reused"))})
        except HTTPException as exc:
            errors.append({"name": relative, "error": str(exc.detail)})
        except Exception as exc:
            errors.append({"name": relative, "error": str(exc)})
    return {"folder": str(folder), "videos": videos, "errors": errors, "truncated": truncated}


@router.post("/videos")
def upload(file: UploadFile):
    """Single-request upload kept for small files; large files use the chunked API."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(400, "Unsupported video extension")
    video_id = uuid.uuid4().hex
    dest = DATA_ROOT / "uploads" / video_id
    dest.mkdir(parents=True)
    source = dest / f"source{suffix}"
    try:
        size, h = 0, hashlib.sha256()
        with source.open("wb") as output:
            while chunk := file.file.read(1024 * 1024):
                size += len(chunk)
                if _too_large(size):
                    raise HTTPException(413, f"Video exceeds the {MAX_BYTES / 1024**3:.0f}GiB upload limit (VLM_MAX_UPLOAD_BYTES)")
                h.update(chunk)
                output.write(chunk)
        return _finalize_upload(dest, source, video_id, file.filename or "video", size, h.hexdigest())
    except Exception:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    finally:
        file.file.close()


@router.post("/videos/init")
async def upload_init(request: Request):
    """Start a chunked upload; returns uploadId and the expected chunk size."""
    body = await request.json()
    filename = str(body.get("filename") or "video")
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(400, "Unsupported video extension")
    total = int(body.get("size") or 0)
    if total <= 0:
        raise HTTPException(400, "Size must be positive")
    if _too_large(total):
        raise HTTPException(413, f"Video exceeds the {MAX_BYTES / 1024**3:.0f}GiB upload limit (VLM_MAX_UPLOAD_BYTES)")
    upload_id = uuid.uuid4().hex
    dest = DATA_ROOT / "uploads" / upload_id
    (dest / "parts").mkdir(parents=True)
    _pending_uploads[upload_id] = {"dest": dest, "suffix": suffix, "filename": filename,
                                   "received": set(), "size": 0, "created": time.time()}
    return {"uploadId": upload_id, "chunkSize": CHUNK_SIZE}


@router.put("/videos/{upload_id}/parts/{index}")
async def upload_part(upload_id: str, index: int, request: Request):
    """Receive one byte-chunk; chunks may arrive in any order."""
    state = _pending_uploads.get(upload_id)
    if state is None:
        raise HTTPException(404, "Unknown or expired upload")
    if index < 0:
        raise HTTPException(400, "Invalid part index")
    part = state["dest"] / "parts" / f"{index:06d}.bin"
    data = await request.body()
    if not data:
        raise HTTPException(400, "Empty part")
    state["size"] += len(data) - (part.stat().st_size if part.exists() else 0)
    if _too_large(state["size"]):
        shutil.rmtree(state["dest"], ignore_errors=True)
        _pending_uploads.pop(upload_id, None)
        raise HTTPException(413, f"Video exceeds the {MAX_BYTES / 1024**3:.0f}GiB upload limit (VLM_MAX_UPLOAD_BYTES)")
    part.write_bytes(data)
    state["received"].add(index)
    return {"received": index, "totalBytes": state["size"]}


@router.post("/videos/{upload_id}/complete")
def upload_complete(upload_id: str):
    """Assemble parts, verify continuity, probe and register the video."""
    state = _pending_uploads.pop(upload_id, None)
    if state is None:
        raise HTTPException(404, "Unknown or expired upload")
    dest, parts_dir = state["dest"], state["dest"] / "parts"
    try:
        received = sorted(state["received"])
        if not received or received != list(range(len(received))):
            raise HTTPException(400, f"Missing parts; received {len(received)} non-contiguous")
        source = dest / f"source{state['suffix']}"
        size, h = 0, hashlib.sha256()
        with source.open("wb") as output:
            for index in received:
                chunk = (parts_dir / f"{index:06d}.bin").read_bytes()
                size += len(chunk)
                h.update(chunk)
                output.write(chunk)
        return _finalize_upload(dest, source, upload_id, state["filename"], size, h.hexdigest())
    except Exception:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(parts_dir, ignore_errors=True)


@router.delete("/videos/{upload_id}")
def upload_abort(upload_id: str):
    """Cancel an in-flight chunked upload and remove its parts."""
    state = _pending_uploads.pop(upload_id, None)
    if state is not None:
        shutil.rmtree(state["dest"], ignore_errors=True)
    return {"ok": True}


@router.get("/videos/{video_id}/source")
def source_video(video_id: str):
    folder = directory("uploads", video_id)
    meta = read_json(folder / "video.json")
    path = folder / meta["sourceName"]
    # Let the browser reuse already fetched ranges; uploads are immutable per videoId.
    media_type = SOURCE_TYPES.get(path.suffix.lower()) or mimetypes.guess_type(path.name)[0] \
        or "application/octet-stream"
    return FileResponse(path, media_type=media_type,
                        headers={"Cache-Control": "private, max-age=3600"})


@router.get("/videos/{video_id}/thumbnail")
def video_thumbnail(video_id: str):
    """First decodable frame as JPEG, so regions can be drawn before a preview exists."""
    folder = directory("uploads", video_id)
    meta = read_json(folder / "video.json")
    target = folder / "thumbnail.jpg"
    if not target.is_file():
        source = folder / str(meta.get("sourceName") or "")
        if not source.is_file():
            raise HTTPException(404, "Source video is missing")
        try:
            import av
            with av.open(str(source)) as container:
                if not container.streams.video:
                    raise ValueError("No video stream")
                frame = next(container.decode(container.streams.video[0]), None)
                if frame is None:
                    raise ValueError("No decodable frames")
                image = frame.to_image().convert("RGB")
                image.thumbnail((1920, 1920))
                with tempfile.NamedTemporaryFile(dir=folder, suffix=".jpg.tmp", delete=False) as output:
                    staged = Path(output.name)
                try:
                    image.save(staged, format="JPEG", quality=88)
                    os.replace(staged, target)
                finally:
                    staged.unlink(missing_ok=True)
        except Exception as exc:
            raise HTTPException(422, f"Cannot extract the first frame: {exc}") from exc
    return FileResponse(target, media_type="image/jpeg",
                        headers={"Cache-Control": "private, max-age=86400"})


@router.post("/guard-references")
def create_guard_reference(request: GuardReferenceCreate):
    """Crop a manually drawn guard exemplar out of one frame of an uploaded video.

    The model is not fine-tuned to recognize guards, so the operator outlines one
    guard and this crop becomes the exemplar every sampled clip is compared with.
    Cropping server-side keeps the original pixels and works for sources the
    browser cannot play.
    """
    folder = directory("uploads", request.videoId)
    meta = read_json(folder / "video.json")
    source = folder / meta["sourceName"]
    points = [(min(1.0, max(0.0, x)), min(1.0, max(0.0, y))) for x, y in request.points]
    width, height = int(meta["width"]), int(meta["height"])
    xs = [x for x, _y in points]
    ys = [y for _x, y in points]
    # Keep a little context around the outline so the uniform stays readable.
    margin = int(0.02 * max(width, height))
    x0 = max(0, int(min(xs) * width) - margin)
    y0 = max(0, int(min(ys) * height) - margin)
    x1 = min(width, int(math.ceil(max(xs) * width)) + margin)
    y1 = min(height, int(math.ceil(max(ys) * height)) + margin)
    if x1 - x0 < 8 or y1 - y0 < 8:
        raise HTTPException(422, "安保人员参考框太小 / Guard reference outline is too small")
    try:
        from ultra_rules.vlm.sampling import source_images

        rows = [{"frameIndex": 0, "mediaTimeSec": request.timeSec,
                 "sourcePtsSec": float(meta.get("timeOriginSec") or 0) + request.timeSec}]
        image = source_images(source, meta, rows)[0].convert("RGB")
    except Exception as exc:
        raise HTTPException(422, f"无法抽取安保参考帧 / Cannot extract the reference frame: {exc}") from exc
    crop = image.crop((x0, y0, x1, y1))
    identifier = uuid.uuid4().hex
    target = _guard_reference_dir()
    target.mkdir(parents=True, exist_ok=True)
    file_name = f"{identifier}.jpg"
    crop.save(target / file_name, format="JPEG", quality=90)
    record = {"id": identifier, "label": request.label, "videoId": request.videoId, "timeSec": request.timeSec,
              "points": [[round(x, 4), round(y, 4)] for x, y in points], "fileName": file_name,
              "width": crop.width, "height": crop.height, "createdAt": time.time()}
    write_json(target / f"{identifier}.json", record)
    return {**record, "imageUrl": f"/api/vlm/guard-references/{identifier}/image"}


@router.get("/guard-references")
def list_guard_references():
    """Drawn guard exemplars, newest first; unreadable records are skipped."""
    target = _guard_reference_dir()
    if not target.is_dir():
        return []
    records = []
    for path in sorted(target.glob("*.json"), key=lambda item: item.stat().st_mtime, reverse=True)[:50]:
        try:
            record = read_json(path)
        except (OSError, ValueError):
            continue
        if (target / str(record.get("fileName") or "")).is_file():
            records.append({**record, "imageUrl": f"/api/vlm/guard-references/{record['id']}/image"})
    return records


@router.get("/guard-references/{reference_id}/image")
def guard_reference_image(reference_id: str):
    path = _guard_reference_dir() / f"{_guard_reference_id(reference_id)}.jpg"
    if not path.is_file():
        raise HTTPException(404, "Guard reference not found")
    return FileResponse(path, media_type="image/jpeg",
                        headers={"Cache-Control": "private, max-age=86400"})


@router.delete("/guard-references/{reference_id}")
def delete_guard_reference(reference_id: str):
    identifier = _guard_reference_id(reference_id)
    removed = False
    for suffix in (".json", ".jpg"):
        path = _guard_reference_dir() / f"{identifier}{suffix}"
        if path.is_file():
            path.unlink()
            removed = True
    return {"ok": True, "removed": removed}


@router.get("/runs")
def list_runs(limit: int = Query(default=30, ge=1, le=200), active: bool = False,
              state: str | None = Query(default=None, max_length=32)):
    root = DATA_ROOT / "runs"
    if not root.exists():
        return []
    paths = sorted(root.glob("*/status.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if active or state:
        # Filters run before the limit so a record list is not starved by newer,
        # unfinished runs; the browser restores active tasks the same way.
        results = [vlm_jobs.status(p.parent) for p in paths[:200]]
        if active:
            results = [result for result in results if result["state"] not in TERMINAL]
        if state:
            results = [result for result in results if result["state"] == state]
        return results if active and state is None else results[:limit]
    return [vlm_jobs.status(p.parent) for p in paths[:limit]]


@router.post("/runs")
def start_run(request: RunRequest):
    return _start_run(request)


@router.post("/runs/from-rules")
def start_from_rules(request: event_rules.ManagedRun):
    run, snapshot = event_rules.resolve(DATA_ROOT, request)
    return _start_run(run, snapshot)


def _start_run(request: RunRequest, snapshot: dict | None = None):
    video_dir = directory("uploads", request.videoId)
    meta = read_json(video_dir / "video.json")
    with vlm_jobs.launch_lock:
        run_id = f"vlm-{uuid.uuid4().hex}"
        run_dir = DATA_ROOT / "runs" / run_id
        try:
            prepare(run_dir, request, video_dir / meta["sourceName"], meta, DATA_ROOT)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if snapshot is not None:
            write_json(run_dir / "rules-snapshot.json", snapshot)
        _pump()
        return {"runId": run_id, "videoId": request.videoId}


@router.get("/runs/{run_id}")
def get_run(run_id: str):
    folder = directory("runs", run_id)
    result = vlm_jobs.status(folder)
    if (folder / "request.json").exists():
        config = read_json(folder / "request.json")
        request = {**config.get("request", {})}
        # The outer configuration is the path actually passed to the worker,
        # including historical runs made before model selection existed.
        if config.get("modelPath"):
            request["modelPath"] = config["modelPath"]
        result["parameters"] = AnalysisParameters.model_validate(
            {key: request[key] for key in AnalysisParameters.model_fields if key in request}).model_dump()
        references = config.get("request", {}).get("guardReferences") or []
        if references:
            result["guardReferences"] = [{"id": reference["id"], "label": reference.get("label", ""),
                                          "imageUrl": f"/api/vlm/guard-references/{reference['id']}/image"}
                                         for reference in references]
    return result


@router.get("/runs/{run_id}/rules")
def run_rules(run_id: str):
    return event_rules.snapshot(directory("runs", run_id))


@router.post("/runs/{run_id}/cancel")
def cancel_run(run_id: str):
    result = vlm_jobs.cancel(directory("runs", run_id))
    _pump()
    return result


def _involved_rules(folder: Path) -> list[dict]:
    """Every rule this run judged, including the ones that produced no record.

    The review window must show a rule even when nothing triggered it, so the list
    comes from the run's own definitions instead of from the result rows.
    """
    try:
        snapshot = event_rules.snapshot(folder)
    except (OSError, ValueError, KeyError, TypeError):
        return []
    rules = []
    for row in snapshot.get("rules") or []:
        event = row.get("event") or {}
        if not event.get("enabled", True):
            continue
        rules.append({"id": row.get("id"), "name": row.get("name") or str(event.get("description") or "")[:160],
                      "category": event.get("category"), "triggerKinds": event.get("triggerKinds") or [],
                      "enabled": True})
    return rules


@router.get("/runs/{run_id}/results")
def results(run_id: str, offset: int = Query(default=0, ge=0), limit: int = Query(default=50, ge=1, le=200),
            trackId: int | None = None, eventId: str | None = None, decision: str | None = None,
            inferenceStatus: str | None = None, flagged: bool = False,
            q: str = "", sort: Literal["time", "track"] = "time",
            order: Literal["asc", "desc"] = "asc"):
    """One filtered page of judgments plus full-coverage facets and timeline markers.

    Facet counts skip their own dimension so a selected chip never zeroes the
    other chips; ``markers`` covers every matching row (not just this page) so
    the review window can draw a timeline and step through events across pages.
    """
    folder = directory("runs", run_id)
    if len(q) > 200:
        raise HTTPException(400, "Search query is too long")
    needle = q.casefold()

    def keeps(row: dict, skip: str | tuple[str, ...] = ()) -> bool:
        skips = (skip,) if isinstance(skip, str) else skip
        if "track" not in skips and trackId is not None and row.get("trackId") != trackId:
            return False
        if "event" not in skips and eventId and row.get("eventDefinitionId") != eventId:
            return False
        if "decision" not in skips and decision and row.get("decision") != decision:
            return False
        if "status" not in skips and inferenceStatus and row.get("inferenceStatus") != inferenceStatus:
            return False
        if "flag" not in skips and flagged and not (row.get("downgradeReasons") or row.get("qualityWarnings")):
            return False
        if needle:
            haystack = (f"{row.get('description', '')} {row.get('reason', '')} {row.get('trackId', '')} "
                        f"{row.get('cueLabel', '')}")
            if needle not in haystack.casefold():
                return False
        return True

    facets: dict = {"decision": {}, "inferenceStatus": {}, "eventDefinitionId": {}, "trackId": {}}
    counts = {"decision": facets["decision"], "status": facets["inferenceStatus"],
              "event": facets["eventDefinitionId"], "track": facets["trackId"]}
    fields = {"decision": "decision", "status": "inferenceStatus", "event": "eventDefinitionId", "track": "trackId"}
    # Unfiltered per-rule verdict totals so the review window can show every
    # rule's coverage (including negative integrity verdicts) at a glance.
    by_event: dict = {}
    rows = []
    flaggedTotal = 0
    allTotal = 0
    for row in iter_jsonl(folder / "results.jsonl"):
        row_event, row_decision = row.get("eventDefinitionId"), row.get("decision")
        if row_event and row_decision in ("match", "no_match", "uncertain"):
            slot = by_event.setdefault(row_event, {"match": 0, "no_match": 0, "uncertain": 0})
            slot[row_decision] += 1
        # "All" ignores the mutually exclusive verdict filters it is meant to clear.
        if keeps(row, ("decision", "status", "flag")):
            allTotal += 1
        if not keeps(row):
            continue
        rows.append(row)
        for dimension, field in fields.items():
            if keeps(row, dimension):
                value = row.get(field)
                if value is not None:
                    counts[dimension][value] = counts[dimension].get(value, 0) + 1
        if keeps(row, "flag") and (row.get("downgradeReasons") or row.get("qualityWarnings")):
            flaggedTotal += 1
    rows.sort(key=lambda row: (row.get("triggerSec") or 0, row.get("trackId") or 0) if sort == "time"
              else (row.get("trackId") or 0, row.get("triggerSec") or 0))
    if order == "desc":
        rows.reverse()
    markers = [{"resultId": row.get("resultId"), "triggerSec": row.get("triggerSec") or 0,
                "decision": row.get("decision"), "trackId": row.get("trackId"),
                "poiId": row.get("poiId"), "poiLabel": row.get("poiLabel"), "poiKind": row.get("poiKind"),
                "cueId": row.get("cueId"), "cueLabel": row.get("cueLabel"),
                "pairIndex": row.get("pairIndex"), "triggerKind": row.get("triggerKind"),
                "inferenceStatus": row.get("inferenceStatus")} for row in rows]
    facets["flagged"] = flaggedTotal
    facets["total"] = allTotal
    facets["byEvent"] = by_event
    facets["rules"] = _involved_rules(folder)
    return {"items": rows[offset:offset + limit], "total": len(rows), "offset": offset, "limit": limit,
            "facets": facets, "markers": markers}


@router.get("/runs/{run_id}/artifacts/{path:path}")
def artifact(run_id: str, path: str):
    folder = directory("runs", run_id).resolve()
    target = (folder / path).resolve()
    parts = Path(path).parts
    if not target.is_relative_to(folder) or parts[0] not in {"previews", "samples", "raw"}:
        raise HTTPException(400, "Invalid artifact path")
    if target.suffix not in {".jpg", ".json", ".txt"}:
        raise HTTPException(404, "Artifact not found")
    if not target.is_file() and parts[0] == "previews" and target.suffix == ".jpg":
        sample_id = target.stem
        manifest = folder / "samples" / f"{sample_id}.json"
        if manifest.is_file():
            with _preview_lock:
                if not target.is_file():
                    try:
                        from ultra_rules.vlm.sampling import render_preview
                        render_preview(folder, sample_id)
                    except Exception:
                        # Missing source/observations simply leaves the artifact
                        # unavailable; the result and source video still work.
                        pass
    if not target.is_file():
        raise HTTPException(404, "Artifact not found")
    return FileResponse(target)
