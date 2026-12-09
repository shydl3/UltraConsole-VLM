from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import app.main as main
import app.security as security
import app.vlm_api as api
import app.vlm_jobs as jobs
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from ultra_rules.vlm.runner import process_identity
from ultra_rules.vlm.storage import write_json


@pytest.fixture()
def client(tmp_path, monkeypatch, local_vlm_models):
    monkeypatch.setattr(api, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(security, "settings", replace(security.settings, api_token="secret"))
    return TestClient(main.app, headers={"authorization": "Bearer secret"})


def make_clip(path, value=0):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (96, 64))
    for _ in range(25):
        writer.write(np.full((64, 96, 3), value, np.uint8))
    writer.release()
    return path


def upload(client, tmp_path):
    path = make_clip(tmp_path / "clip.mp4")
    result = client.post("/api/vlm/videos", files={"file": ("clip.mp4", path.read_bytes(), "video/mp4")})
    assert result.status_code == 200, result.text
    return result.json()["videoId"]


def test_upload_start_results_auth_and_range(client, tmp_path, monkeypatch, local_vlm_models):
    vid = upload(client, tmp_path)
    def fake_launch(folder, python):
        assert jobs.read_json(folder / 'request.json')['modelPath'] == str(local_vlm_models[1])
        state = json.loads((folder / "status.json").read_text())
        now = time.time()
        write_json(folder / "status.json", {**state, "state": "completed",
                                            "startedRunningAt": state.get("startedAt") or now,
                                            "finishedAt": now})
        (folder / "results.jsonl").write_text(json.dumps({"trackId": 7, "decision": "uncertain", "eventDefinitionId": "e",
                                                        "videoDescription": "目标走向门框，随后被旁人遮挡。", "reason": "后续动作看不清。"}) + "\n")
    monkeypatch.setattr(jobs, "launch", fake_launch)
    payload = {"videoId": vid, "pois": [{"id": "gate", "kind": "line", "points": [[.2, .2], [.8, .8]]}],
               "events": [{"id": "e", "description": "test"}], "modelPath": str(local_vlm_models[1])}
    response = client.post("/api/vlm/runs", json=payload)
    assert response.status_code == 200, response.text
    run = response.json()["runId"]
    status = client.get(f"/api/vlm/runs/{run}").json()
    assert status["state"] == "completed"
    assert status["durationSec"] >= 0
    results = client.get(f"/api/vlm/runs/{run}/results?trackId=7").json()
    assert results["total"] == 1
    assert results["items"][0]["videoDescription"] == "目标走向门框，随后被旁人遮挡。"
    assert client.get(f"/api/vlm/runs/{run}/results?trackId=8").json()["total"] == 0
    assert client.get(f"/api/vlm/videos/{vid}/source", headers={"range": "bytes=0-99"}).status_code == 206
    assert TestClient(main.app).get("/api/vlm/runs").status_code == 401
    assert client.get(f"/api/vlm/runs/{run}/artifacts/..%2frequest.json").status_code in (400, 404)
    assert client.post(f"/api/vlm/runs/{run}/cancel").json()["state"] == "completed"


def test_results_facets_markers_and_filters(client):
    folder = api.DATA_ROOT / "runs/facets"
    folder.mkdir(parents=True)
    write_json(folder / "status.json", {"runId": "facets", "state": "completed"})
    rows = [
        {"resultId": "r1", "trackId": 3, "triggerSec": 12.0, "decision": "match", "inferenceStatus": "succeeded",
         "eventDefinitionId": "enter", "description": "行人进入安检区", "reason": "目标清晰"},
        {"resultId": "r2", "trackId": 3, "triggerSec": 4.0, "decision": "no_match", "inferenceStatus": "succeeded",
         "eventDefinitionId": "enter", "description": "书包跨线", "reason": "没有人物"},
        {"resultId": "r3", "trackId": 8, "triggerSec": 20.0, "decision": "uncertain", "inferenceStatus": "failed",
         "eventDefinitionId": "retreat", "description": "目标退回", "reason": "推理失败",
         "downgradeReasons": ["evidence_time_outside_window"]},
        # Older rows may omit decision fields entirely; they must not break facets.
        {"resultId": "r4", "trackId": 9, "triggerSec": 1.0, "inferenceStatus": "succeeded", "description": "历史结果"},
    ]
    (folder / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    page = client.get("/api/vlm/runs/facets/results?limit=2").json()
    assert page["total"] == 4
    assert [row["resultId"] for row in page["items"]] == ["r4", "r2"]  # chronological, paginated
    assert page["facets"]["decision"] == {"match": 1, "no_match": 1, "uncertain": 1}
    assert page["facets"]["inferenceStatus"] == {"succeeded": 3, "failed": 1}
    assert page["facets"]["eventDefinitionId"] == {"enter": 2, "retreat": 1}
    assert page["facets"]["trackId"] == {"3": 2, "8": 1, "9": 1}
    assert page["facets"]["flagged"] == 1
    assert page["facets"]["total"] == 4
    assert page["facets"]["byEvent"] == {"enter": {"match": 1, "no_match": 1, "uncertain": 0},
                                         "retreat": {"match": 0, "no_match": 0, "uncertain": 1}}
    assert len(page["markers"]) == 4  # markers cover every hit, not just the page
    assert page["markers"][0]["resultId"] == "r4"
    assert client.get("/api/vlm/runs/facets/results?decision=match").json()["total"] == 1
    # The "all" chip reports what it would show after clearing the verdict filter.
    assert client.get("/api/vlm/runs/facets/results?decision=match").json()["facets"]["total"] == 4
    assert client.get("/api/vlm/runs/facets/results?inferenceStatus=failed").json()["total"] == 1
    assert client.get("/api/vlm/runs/facets/results?flagged=true").json()["total"] == 1
    assert client.get("/api/vlm/runs/facets/results?q=书包").json()["total"] == 1
    assert client.get("/api/vlm/runs/facets/results?q=3").json()["total"] == 2  # matches trackId
    filtered = client.get("/api/vlm/runs/facets/results?decision=no_match").json()
    # A rule facet ignores its own dimension so other rules stay selectable.
    assert filtered["facets"]["eventDefinitionId"] == {"enter": 1}
    paged = client.get("/api/vlm/runs/facets/results?eventId=enter&offset=1&limit=1").json()
    assert paged["total"] == 2
    assert [row["resultId"] for row in paged["items"]] == ["r1"]
    tracked = client.get("/api/vlm/runs/facets/results?sort=track&order=desc&limit=2").json()
    assert [row["resultId"] for row in tracked["items"]] == ["r4", "r3"]


def test_description_output_budget_is_exposed_and_validated(client):
    contract = client.get('/api/vlm/parameters').json()
    assert contract['defaults']['maxNewTokens'] == 1024
    assert contract['fields']['maxNewTokens']['maximum'] == 2048
    assert jobs.AnalysisParameters(maxNewTokens=512).maxNewTokens == 512  # Existing preferences remain valid.
    assert jobs.AnalysisParameters(maxNewTokens=2048).maxNewTokens == 2048
    with pytest.raises(ValueError):
        jobs.AnalysisParameters(maxNewTokens=2049)


def test_invalid_model_is_rejected_before_worker_or_run_creation(client, tmp_path, monkeypatch, local_vlm_models):
    vid = upload(client, tmp_path)
    def no_launch(*args):
        pytest.fail('Bad model must not start tracking')
    monkeypatch.setattr(jobs, 'launch', no_launch)
    path = local_vlm_models[1]
    # A sharded download with one missing shard is not ready for submission.
    (path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'a': 'missing.safetensors'}}))
    option = next(model for model in client.get('/api/vlm/parameters').json()['models'] if model['path'] == str(path))
    assert not option['available']
    payload = {'videoId': vid, 'modelPath': str(path),
               'pois': [{'id': 'gate', 'kind': 'line', 'points': [[.2, .2], [.8, .8]]}],
               'events': [{'id': 'e', 'description': 'test'}]}
    response = client.post('/api/vlm/runs', json=payload)
    assert response.status_code == 422
    assert 'missing.safetensors' in response.json()['detail']
    assert not (api.DATA_ROOT / 'runs').exists()


def test_historical_model_uses_worker_configuration_even_after_default_changes(client, local_vlm_models, monkeypatch):
    folder = api.DATA_ROOT / 'runs/old-model'
    folder.mkdir(parents=True)
    write_json(folder / 'status.json', {'runId': 'old-model', 'state': 'completed'})
    write_json(folder / 'request.json', {'modelPath': '/historical/removed-model', 'request': {'sampleFps': 3}})
    monkeypatch.setenv('VLM_MODEL_PATH', str(local_vlm_models[1]))
    parameters = client.get('/api/vlm/runs/old-model').json()['parameters']
    assert parameters['modelPath'] == '/historical/removed-model'
    assert parameters['sampleFps'] == 3


def test_invalid_video_and_size_limit_cleanup(client, monkeypatch):
    assert client.post("/api/vlm/videos", files={"file": ("clip.mp4", b"broken")}).status_code == 400
    assert list((api.DATA_ROOT / "uploads").iterdir()) == []
    monkeypatch.setattr(api, "MAX_BYTES", 4)
    assert client.post("/api/vlm/videos", files={"file": ("clip.mp4", b"12345")}).status_code == 413
    assert list((api.DATA_ROOT / "uploads").iterdir()) == []


def clip_bytes(tmp_path):
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (96, 64))
    for _ in range(25):
        writer.write(np.zeros((64, 96, 3), np.uint8))
    writer.release()
    return path.read_bytes()


def chunked_upload(client, blob, chunk_size):
    """Drive the init/parts/complete protocol and return the final response."""
    init = client.post("/api/vlm/videos/init", json={"filename": "clip.mp4", "size": len(blob)})
    assert init.status_code == 200, init.text
    upload_id = init.json()["uploadId"]
    for index, offset in enumerate(range(0, len(blob), chunk_size)):
        part = client.put(f"/api/vlm/videos/{upload_id}/parts/{index}",
                          content=blob[offset:offset + chunk_size])
        assert part.status_code == 200, part.text
    return upload_id, client.post(f"/api/vlm/videos/{upload_id}/complete")


def test_chunked_upload_assembles_and_matches_single_upload_sha(client, tmp_path):
    blob = clip_bytes(tmp_path)
    upload_id, done = chunked_upload(client, blob, chunk_size=max(1, len(blob) // 3 + 1))
    assert done.status_code == 200, done.text
    meta = done.json()
    import hashlib
    assert meta["sha256"] == hashlib.sha256(blob).hexdigest()
    assert meta["videoId"] == upload_id
    assert meta["sizeBytes"] == len(blob)
    # Parts are consumed and removed after assembly.
    assert not (api.DATA_ROOT / "uploads" / upload_id / "parts").exists()
    assert (api.DATA_ROOT / "uploads" / upload_id / "video.json").is_file()
    # The assembled file streams back with Range support like a single upload.
    assert client.get(f"/api/vlm/videos/{upload_id}/source",
                      headers={"range": "bytes=0-99"}).status_code == 206


def test_chunked_upload_rejects_missing_parts_and_cleans_up(client, tmp_path):
    blob = clip_bytes(tmp_path)
    chunk_size = max(1, len(blob) // 3 + 1)
    init = client.post("/api/vlm/videos/init", json={"filename": "clip.mp4", "size": len(blob)})
    upload_id = init.json()["uploadId"]
    # Upload part 0 and part 2 but skip part 1 -> non-contiguous.
    client.put(f"/api/vlm/videos/{upload_id}/parts/0", content=blob[0:chunk_size])
    client.put(f"/api/vlm/videos/{upload_id}/parts/2", content=blob[chunk_size * 2:chunk_size * 3])
    done = client.post(f"/api/vlm/videos/{upload_id}/complete")
    assert done.status_code == 400, done.text
    assert not (api.DATA_ROOT / "uploads" / upload_id).exists()


def test_chunked_upload_init_validates_extension_and_size(client):
    assert client.post("/api/vlm/videos/init", json={"filename": "clip.txt", "size": 10}).status_code == 400
    assert client.post("/api/vlm/videos/init", json={"filename": "clip.mp4", "size": 0}).status_code == 400


def test_chunked_upload_abort_removes_pending(client, tmp_path):
    blob = clip_bytes(tmp_path)
    init = client.post("/api/vlm/videos/init", json={"filename": "clip.mp4", "size": len(blob)})
    upload_id = init.json()["uploadId"]
    client.put(f"/api/vlm/videos/{upload_id}/parts/0", content=blob[:64])
    assert client.delete(f"/api/vlm/videos/{upload_id}").json()["ok"] is True
    assert not (api.DATA_ROOT / "uploads" / upload_id).exists()
    # Completing an aborted upload is unknown.
    assert client.post(f"/api/vlm/videos/{upload_id}/complete").status_code == 404


def test_chunked_upload_rejects_overlong_video(client, tmp_path, monkeypatch):
    blob = clip_bytes(tmp_path)
    monkeypatch.setattr(api, "MAX_DURATION_SEC", 0.001)
    _, done = chunked_upload(client, blob, chunk_size=max(1, len(blob) // 2 + 1))
    assert done.status_code == 400, done.text


def test_video_duration_limit_is_configurable(client, tmp_path, monkeypatch):
    blob = clip_bytes(tmp_path)
    monkeypatch.setattr(api, "MAX_DURATION_SEC", 0.001)
    _, rejected = chunked_upload(client, blob, chunk_size=max(1, len(blob) // 2 + 1))
    assert rejected.status_code == 400
    assert "VLM_MAX_DURATION_SEC" in rejected.text
    # 0 disables the check, so multi-hour recordings are accepted as uploaded.
    monkeypatch.setattr(api, "MAX_DURATION_SEC", 0)
    _, accepted = chunked_upload(client, blob, chunk_size=max(1, len(blob) // 2 + 1))
    assert accepted.status_code == 200, accepted.text


def test_crashed_worker_is_interrupted(client):
    folder = api.DATA_ROOT / "runs" / "orphan"
    folder.mkdir(parents=True)
    write_json(folder / "status.json", {"runId": "orphan", "state": "tracking"})
    write_json(folder / "owner.json", {"pid": os.getpid(), "identity": "wrong-start-time"})
    assert client.get("/api/vlm/runs/orphan").json()["state"] == "interrupted"


def test_cancel_live_worker_marks_request(client):
    folder = api.DATA_ROOT / "runs" / "live"
    folder.mkdir(parents=True)
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    try:
        write_json(folder / "status.json", {"runId": "live", "state": "tracking"})
        write_json(folder / "owner.json", {"pid": child.pid, "identity": process_identity(child.pid)})
        assert client.post("/api/vlm/runs/live/cancel").status_code == 200
        child.wait(timeout=5)
        assert (folder / "cancel.requested").exists()
        assert client.get("/api/vlm/runs/live").json()["state"] == "cancelled"
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


def test_submitted_runs_queue_and_pump_starts_the_next(client, tmp_path, monkeypatch, local_vlm_models):
    vid = upload(client, tmp_path)
    launched = []

    def fake_launch(folder, python):
        launched.append(folder.name)
        if len(launched) == 1:
            state = jobs.read_json(folder / "status.json")
            jobs.write_json(folder / "status.json", {**state, "state": "tracking"})

    monkeypatch.setattr(jobs, "launch", fake_launch)
    payload = {"videoId": vid, "pois": [{"id": "gate", "kind": "line", "points": [[.2, .2], [.8, .8]]}],
               "events": [{"id": "e", "description": "test"}], "modelPath": str(local_vlm_models[1])}
    first = client.post("/api/vlm/runs", json=payload)
    second = client.post("/api/vlm/runs", json=payload)
    assert first.status_code == second.status_code == 200, second.text
    first_id, second_id = first.json()["runId"], second.json()["runId"]
    # The second submission is accepted and waits instead of failing with 409.
    assert launched == [first_id]
    assert jobs.read_json(api.DATA_ROOT / "runs" / second_id / "status.json")["state"] == "queued"
    state = jobs.read_json(api.DATA_ROOT / "runs" / first_id / "status.json")
    jobs.write_json(api.DATA_ROOT / "runs" / first_id / "status.json", {**state, "state": "completed"})
    api._pump()
    assert launched == [first_id, second_id]


def test_queued_run_waits_without_interrupt_and_lists_as_active(client):
    folder = api.DATA_ROOT / "runs/waiting"
    folder.mkdir(parents=True)
    write_json(folder / "status.json", {"runId": "waiting", "state": "queued", "startedAt": 1})
    old = time.time() - 600
    os.utime(folder / "status.json", (old, old))
    assert client.get("/api/vlm/runs/waiting").json()["state"] == "queued"
    assert [run["runId"] for run in client.get("/api/vlm/runs?active=true").json()] == ["waiting"]


def test_state_filter_returns_completed_records_before_limit(client):
    for index in range(3):
        folder = api.DATA_ROOT / f"runs/queued-{index}"
        folder.mkdir(parents=True)
        write_json(folder / "status.json", {"runId": f"queued-{index}", "state": "queued", "startedAt": index})
    done = api.DATA_ROOT / "runs/done"
    done.mkdir(parents=True)
    write_json(done / "status.json", {"runId": "done", "state": "completed", "startedAt": 10})
    old = time.time() - 60
    os.utime(done / "status.json", (old, old))
    # Newer unfinished runs must not push the completed record out of the limit.
    assert [run["runId"] for run in client.get("/api/vlm/runs?limit=1&state=completed").json()] == ["done"]
    assert client.get("/api/vlm/runs?state=completed").json()[0]["runId"] == "done"


def test_cancelled_queued_run_is_terminal_and_never_launched(client, monkeypatch):
    folder = api.DATA_ROOT / "runs/waiting-cancel"
    folder.mkdir(parents=True)
    write_json(folder / "status.json", {"runId": "waiting-cancel", "state": "queued", "startedAt": 1})
    launched = []
    monkeypatch.setattr(jobs, "launch", lambda *args: launched.append(args))
    assert client.post("/api/vlm/runs/waiting-cancel/cancel").json()["state"] == "cancelled"
    api._pump()
    assert launched == []
    assert client.get("/api/vlm/runs?active=true").json() == []


def test_backend_imports_without_rules_pythonpath():
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    completed = subprocess.run([sys.executable, "-c", "from app.main import app; print(app.title)"],
                               cwd=Path(__file__).resolve().parents[1], env=env, capture_output=True, text=True, timeout=30)
    assert completed.returncode == 0, completed.stderr


def test_browse_lists_only_videos_under_root(client, tmp_path, monkeypatch):
    media = tmp_path / "media"
    (media / "sub").mkdir(parents=True)
    make_clip(media / "a.mp4")
    (media / "notes.txt").write_text("x")
    (media / ".hidden.mp4").write_bytes(b"x")
    (media / "escape").symlink_to(tmp_path)
    (media / "broken.mp4").symlink_to(media / "missing.mp4")
    monkeypatch.setattr(api, "BROWSE_ROOT", media.resolve())
    listing = client.get("/api/vlm/browse").json()
    assert listing["path"] == str(media.resolve()) and listing["parent"] is None
    assert [item["name"] for item in listing["dirs"]] == ["sub"]
    files = listing["files"]
    assert [item["name"] for item in files] == ["a.mp4"]
    assert files[0]["size"] > 0 and files[0]["mtime"] > 0
    # Navigation cannot leave the root, not even via symlink or .. tricks.
    assert client.get("/api/vlm/browse", params={"path": str(tmp_path)}).status_code == 400
    assert client.get("/api/vlm/browse", params={"path": str(media / "a.mp4/../..")}).status_code == 400
    assert client.get("/api/vlm/browse", params={"path": str(media / "missing")}).status_code == 404


def test_transport_stream_videos_are_selectable(client, tmp_path, monkeypatch):
    media = tmp_path / "media"
    media.mkdir()
    # Content sniffing (not the suffix) decides whether a file is a video.
    make_clip(tmp_path / "clip.mp4").rename(media / "cam.ts")
    (media / "notes.ts").write_bytes(b"not a video")
    monkeypatch.setattr(api, "BROWSE_ROOT", media.resolve())
    names = {item["name"] for item in client.get("/api/vlm/browse").json()["files"]}
    assert names == {"cam.ts", "notes.ts"}
    body = client.post("/api/vlm/videos/import", json={"path": str(media / "cam.ts")}).json()
    assert body["fileName"] == "cam.ts"
    response = client.get(f"/api/vlm/videos/{body['videoId']}/source")
    assert response.status_code == 200
    assert response.headers["content-type"] == "video/mp2t"


def test_import_registers_server_video_without_transfer(client, tmp_path, monkeypatch):
    media = tmp_path / "media"
    media.mkdir()
    clip = make_clip(media / "a.mp4")
    (media / "notes.txt").write_text("x")
    (media / "broken.mp4").write_bytes(b"not a video")
    (media / "empty.mp4").write_bytes(b"")
    monkeypatch.setattr(api, "BROWSE_ROOT", media.resolve())
    (tmp_path / "outside.mp4").write_bytes(b"x")
    assert client.post("/api/vlm/videos/import", json={"path": str(tmp_path / "outside.mp4")}).status_code == 400
    assert client.post("/api/vlm/videos/import", json={"path": str(media / "missing.mp4")}).status_code == 404
    assert client.post("/api/vlm/videos/import", json={"path": str(media / "notes.txt")}).status_code == 400
    assert client.post("/api/vlm/videos/import", json={"path": str(media / "empty.mp4")}).status_code == 400
    assert client.post("/api/vlm/videos/import", json={"path": str(media / "broken.mp4")}).status_code == 400
    assert not (api.DATA_ROOT / "uploads").exists() or list((api.DATA_ROOT / "uploads").iterdir()) == []
    result = client.post("/api/vlm/videos/import", json={"path": str(clip)})
    assert result.status_code == 200, result.text
    body = result.json()
    assert body["reused"] is False and body["fileName"] == "a.mp4"
    video_id = body["videoId"]
    assert client.get(f"/api/vlm/videos/{video_id}/source").content == clip.read_bytes()
    # Same-filesystem imports hard-link instead of duplicating the recording.
    assert (api.DATA_ROOT / "uploads" / video_id / "source.mp4").stat().st_ino == clip.stat().st_ino
    again = client.post("/api/vlm/videos/import", json={"path": str(clip)}).json()
    assert again["reused"] is True and again["videoId"] == video_id


def test_imported_video_serves_library_and_run_flows(client, tmp_path, monkeypatch):
    media = tmp_path / "media"
    media.mkdir()
    clip = make_clip(media / "cam.mp4")
    monkeypatch.setattr(api, "BROWSE_ROOT", media.resolve())
    video_id = client.post("/api/vlm/videos/import", json={"path": str(clip)}).json()["videoId"]
    launched = []
    monkeypatch.setattr(jobs, "launch", lambda folder, python: launched.append(folder))
    payload = {"videoId": video_id, "pois": [{"id": "gate", "kind": "line", "points": [[.2, .2], [.8, .8]]}],
               "events": [{"id": "e", "description": "test"}]}
    assert client.post("/api/vlm/runs", json=payload).status_code == 200
    assert len(launched) == 1


def test_video_thumbnail_extracts_first_frame(client, tmp_path):
    vid = upload(client, tmp_path)
    response = client.get(f"/api/vlm/videos/{vid}/thumbnail")
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "image/jpeg"
    assert response.content[:2] == b"\xff\xd8"
    assert (api.DATA_ROOT / "uploads" / vid / "thumbnail.jpg").is_file()
    assert TestClient(main.app).get(f"/api/vlm/videos/{vid}/thumbnail").status_code == 401


def test_import_folder_batches_videos_and_reports_failures(client, tmp_path, monkeypatch):
    media = tmp_path / "media"
    media.mkdir()
    make_clip(media / "a.mp4")
    make_clip(media / "b.mp4", 80)
    (media / "notes.txt").write_text("x")
    (media / "broken.mp4").write_bytes(b"not a video")
    (media / "sub").mkdir()
    # Distinct content: identical bytes are registered once and reused by reference.
    make_clip(media / "sub" / "c.mp4", 120)
    monkeypatch.setattr(api, "BROWSE_ROOT", media.resolve())

    response = client.post("/api/vlm/videos/import-folder", json={"path": str(media)})
    assert response.status_code == 200, response.text
    body = response.json()
    # Subfolders are part of the batch; names are relative to the chosen folder.
    assert sorted(video["relativePath"] for video in body["videos"]) == ["a.mp4", "b.mp4", "sub/c.mp4"]
    assert [error["name"] for error in body["errors"]] == ["broken.mp4"]
    assert body["truncated"] is False
    assert TestClient(main.app).post("/api/vlm/videos/import-folder", json={"path": str(media)}).status_code == 401

    # Identical content is reused on a second pass, and files are hard-linked.
    again = client.post("/api/vlm/videos/import-folder", json={"path": str(media)}).json()
    assert sorted(video["videoId"] for video in again["videos"]) == sorted(video["videoId"] for video in body["videos"])
    assert all(video["reused"] for video in again["videos"])
    for video in body["videos"]:
        folder = api.DATA_ROOT / "uploads" / video["videoId"]
        stored = next(folder.glob("source.*"))
        assert stored.stat().st_ino == (media / video["relativePath"]).stat().st_ino

    # The folder endpoint is confined to the browse root and refuses non-folders.
    outside = tmp_path / "outside"
    outside.mkdir()
    make_clip(outside / "outside.mp4")
    assert client.post("/api/vlm/videos/import-folder", json={"path": str(outside)}).status_code == 400
    assert client.post("/api/vlm/videos/import-folder", json={"path": str(media / "a.mp4")}).status_code == 400


def test_import_folder_walks_nested_trees_without_leaving_them(client, tmp_path, monkeypatch):
    media = tmp_path / "media"
    (media / "day1" / "cam-a").mkdir(parents=True)
    (media / "day2" / "deep" / "deeper").mkdir(parents=True)
    make_clip(media / "day1" / "cam-a" / "a.mp4")
    make_clip(media / "day2" / "deep" / "deeper" / "a.mp4", 40)  # same name, other content
    (media / ".hidden").mkdir()
    make_clip(media / ".hidden" / "skip.mp4")
    (media / "day1" / "loop").symlink_to(media)  # cycle back to the selected folder
    (media / "day2" / "escape").symlink_to(tmp_path)  # leaves the selected folder
    make_clip(tmp_path / "outside.mp4")
    monkeypatch.setattr(api, "BROWSE_ROOT", media.resolve())

    # Opening a folder must not traverse its subtree; only importing does.
    assert client.get("/api/vlm/folder-scan", params={"path": str(media)}).status_code == 404
    listing = client.get("/api/vlm/browse", params={"path": str(media)}).json()
    assert [item["name"] for item in listing["dirs"]] == ["day1", "day2"]
    assert listing["files"] == []

    body = client.post("/api/vlm/videos/import-folder", json={"path": str(media)}).json()
    assert [video["relativePath"] for video in body["videos"]] == ["day1/cam-a/a.mp4", "day2/deep/deeper/a.mp4"]
    assert body["errors"] == [] and body["truncated"] is False
    # Two recordings that share a file name stay two separate tasks.
    assert len({video["videoId"] for video in body["videos"]}) == 2


def test_import_folder_reports_truncation_at_the_configured_limit(client, tmp_path, monkeypatch):
    media = tmp_path / "media"
    (media / "sub").mkdir(parents=True)
    make_clip(media / "a.mp4")
    make_clip(media / "b.mp4", 60)
    make_clip(media / "sub" / "c.mp4", 90)
    monkeypatch.setattr(api, "BROWSE_ROOT", media.resolve())
    monkeypatch.setattr(api, "FOLDER_IMPORT_LIMIT", 2)

    body = client.post("/api/vlm/videos/import-folder", json={"path": str(media)}).json()
    assert [video["relativePath"] for video in body["videos"]] == ["a.mp4", "b.mp4"]
    assert body["truncated"] is True


def test_browse_lists_several_roots_and_stays_inside_them(client, tmp_path, monkeypatch):
    first = tmp_path / "first"
    second = tmp_path / "second"
    (first / "sub").mkdir(parents=True)
    second.mkdir()
    make_clip(first / "a.mp4")
    make_clip(second / "b.mp4", 60)
    make_clip(tmp_path / "outside.mp4", 90)
    monkeypatch.setattr(api, "BROWSE_ROOT", f"{first}{os.pathsep}{second}")

    # Several roots start at a virtual list of roots instead of guessing one.
    roots = client.get("/api/vlm/browse").json()
    assert roots["path"] == "" and roots["parent"] is None and roots["files"] == []
    assert [item["path"] for item in roots["dirs"]] == [str(first.resolve()), str(second.resolve())]

    listing = client.get("/api/vlm/browse", params={"path": str(second)}).json()
    assert listing["root"] == str(second.resolve())
    # At a root the parent is the root list, so "up" still works.
    assert listing["parent"] == ""
    assert [item["name"] for item in listing["files"]] == ["b.mp4"]
    nested = client.get("/api/vlm/browse", params={"path": str(first / "sub")}).json()
    assert nested["parent"] == str(first.resolve())
    # Anything outside every configured root stays unreachable.
    assert client.get("/api/vlm/browse", params={"path": str(tmp_path)}).status_code == 400
    body = client.post("/api/vlm/videos/import", json={"path": str(second / "b.mp4")}).json()
    assert body["fileName"] == "b.mp4"


def test_external_mounts_are_offered_without_exposing_system_mounts(client, tmp_path, monkeypatch):
    home = tmp_path / "home"
    mount_base = tmp_path / "mnt"
    usb = mount_base / "usb"
    home.mkdir()
    usb.mkdir(parents=True)
    (mount_base / "tmp").mkdir()
    (mount_base / "nfs").mkdir()
    make_clip(usb / "cam.mp4")
    mounts = tmp_path / "mounts"
    mounts.write_text("\n".join([
        f"/dev/sdb1 {usb} ext4 rw,relatime 0 0",
        "/dev/sda1 / ext4 rw,relatime 0 0",
        f"tmpfs {mount_base / 'tmp'} tmpfs rw 0 0",
        f"server:/export {mount_base / 'nfs'} nfs4 rw 0 0",
    ]) + "\n")
    monkeypatch.setattr(api, "BROWSE_ROOT", home)
    monkeypatch.setattr(api, "MOUNTS_FILE", mounts)
    monkeypatch.setattr(api, "EXTERNAL_MOUNT_DIRS", (str(mount_base),))
    monkeypatch.setattr(api, "BROWSE_MOUNTS", True)

    # Only real block devices mounted under the conventional directories are added.
    roots = client.get("/api/vlm/browse").json()
    assert [item["path"] for item in roots["dirs"]] == [str(home.resolve()), str(usb.resolve())]
    listing = client.get("/api/vlm/browse", params={"path": str(usb)}).json()
    assert [item["name"] for item in listing["files"]] == ["cam.mp4"]
    body = client.post("/api/vlm/videos/import-folder", json={"path": str(usb)}).json()
    assert [video["relativePath"] for video in body["videos"]] == ["cam.mp4"]
    # Pseudo filesystems, network shares and the system disk are never offered.
    assert client.get("/api/vlm/browse", params={"path": str(mount_base / "tmp")}).status_code == 400
    assert client.get("/api/vlm/browse", params={"path": str(mount_base / "nfs")}).status_code == 400
    assert client.get("/api/vlm/browse", params={"path": "/"}).status_code == 400


def test_artifact_endpoint_renders_missing_preview_on_demand(client, tmp_path):
    import sqlite3

    from ultra_rules.vlm.contracts import RunRequest
    from ultra_rules.vlm.media import probe
    from ultra_rules.vlm.sampling import build_sample

    source = make_clip(tmp_path / "lazy-source.mp4")
    meta = {**probe(str(source)), "sha256": "x"}
    run = api.DATA_ROOT / "runs" / "lazy-run"
    run.mkdir(parents=True)
    request = RunRequest(videoId="v1", pois=[{"id": "line", "kind": "line", "points": [[.5, .1], [.5, .9]]}],
                         events=[{"id": "e", "description": "test"}], previewMode="lazy")
    write_json(run / "request.json", {"request": request.model_dump(), "sourcePath": str(source), "video": meta})
    person = {"trackId": 1, "trackSegmentId": "1-1", "bbox": [24, 16, 72, 48], "bboxConf": .9,
              "identityAmbiguous": False, "keypoints": [{"x": 48, "y": 32, "conf": .9} for _ in range(17)]}
    with sqlite3.connect(run / "observations.sqlite") as db:
        db.execute("CREATE TABLE observations (frame_index INTEGER PRIMARY KEY, time REAL NOT NULL, body TEXT NOT NULL)")
        for i in range(25):
            t = i / 25
            body = {"frameIndex": i, "mediaTimeSec": t, "timeSource": "pts", "sourcePtsSec": t,
                    "persons": [person]}
            db.execute("INSERT INTO observations VALUES (?, ?, ?)", (i, t, json.dumps(body)))
        db.commit()
    candidate = {"candidateId": "c", "trackId": 1, "trackSegmentId": "1-1", "poiId": "line",
                 "triggerKind": "line.cross", "direction": "negative_to_positive", "triggerSec": .5,
                 "confirmedSec": .6, "eventDefinitionIds": ["e"], "identityAmbiguous": False}
    build_sample(run, {"sourcePath": str(source), "video": meta}, request, candidate, 0.0, 1.0, "s0")
    assert not (run / "previews" / "s0.jpg").exists()

    response = client.get("/api/vlm/runs/lazy-run/artifacts/previews/s0.jpg")
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("image/jpeg")
    assert (run / "previews" / "s0.jpg").is_file()
    # Missing manifests stay 404 instead of triggering a render or crashing.
    assert client.get("/api/vlm/runs/lazy-run/artifacts/previews/missing.jpg").status_code == 404


def test_status_backfills_video_duration_from_request(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    write_json(run / "status.json", {"runId": "run", "state": "completed", "startedAt": 100, "finishedAt": 110})
    write_json(run / "request.json", {"video": {"durationSec": 123.4}})
    assert jobs.status(run)["videoDurationSec"] == 123.4


def test_status_duration_starts_at_actual_running_time(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    write_json(run / "status.json", {"runId": "run", "state": "completed", "startedAt": 100,
                                     "queuedAt": 100, "startedRunningAt": 130, "finishedAt": 160})
    result = jobs.status(run)
    assert result["durationSec"] == 30
    assert "queuedDurationSec" not in result
    assert "computeDurationSec" not in result


def test_status_queued_run_has_no_compute_duration(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    write_json(run / "status.json", {"runId": "run", "state": "queued", "startedAt": 100,
                                     "queuedAt": 100, "startedRunningAt": None})
    assert jobs.status(run)["durationSec"] is None


def test_status_keeps_legacy_duration_for_old_runs(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    write_json(run / "status.json", {"runId": "run", "state": "completed", "startedAt": 100, "finishedAt": 160})
    result = jobs.status(run)
    assert result["durationSec"] == 60
    assert "queuedDurationSec" not in result
    assert "computeDurationSec" not in result


def test_guard_reference_crop_list_image_and_delete(client, tmp_path):
    vid = upload(client, tmp_path)
    response = client.post("/api/vlm/guard-references", json={
        "videoId": vid, "timeSec": 0.2, "label": "门岗",
        "points": [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]]})
    assert response.status_code == 200, response.text
    record = response.json()
    assert record["label"] == "门岗" and record["width"] > 8 and record["height"] > 8
    stored = api.DATA_ROOT / "guard-refs" / record["fileName"]
    assert stored.read_bytes()[:2] == b"\xff\xd8"
    assert record["imageUrl"] == f"/api/vlm/guard-references/{record['id']}/image"

    assert [item["id"] for item in client.get("/api/vlm/guard-references").json()] == [record["id"]]
    image = client.get(record["imageUrl"])
    assert image.status_code == 200 and image.headers["content-type"] == "image/jpeg"
    # An unusable outline and an unknown video are rejected instead of stored.
    assert client.post("/api/vlm/guard-references", json={
        "videoId": vid, "points": [[0.1, 0.1], [0.11, 0.1], [0.11, 0.11]]}).status_code == 422
    assert client.post("/api/vlm/guard-references", json={
        "videoId": "missing", "points": [[0.2, 0.2], [0.6, 0.2], [0.6, 0.6]]}).status_code == 404
    assert client.get("/api/vlm/guard-references/..%2foutside/image").status_code in (400, 404)
    assert TestClient(main.app).post("/api/vlm/guard-references", json={
        "videoId": vid, "points": [[0.2, 0.2], [0.6, 0.2], [0.6, 0.6]]}).status_code == 401

    assert client.delete(f"/api/vlm/guard-references/{record['id']}").json() == {"ok": True, "removed": True}
    assert client.get("/api/vlm/guard-references").json() == []
    assert client.get(record["imageUrl"]).status_code == 404


def test_results_report_every_involved_rule_even_without_records(client):
    folder = api.DATA_ROOT / "runs/quiet"
    folder.mkdir(parents=True)
    write_json(folder / "status.json", {"runId": "quiet", "state": "completed"})
    write_json(folder / "request.json", {"request": {"events": [
        {"id": "guard_sleeping", "description": "安保人员是否在睡觉", "category": "guard_behavior",
         "triggerKinds": ["behavior.sample"], "enabled": True},
        {"id": "guard_phone", "description": "安保人员是否在玩手机", "category": "guard_behavior",
         "triggerKinds": ["behavior.sample"], "enabled": True},
        {"id": "switched_off", "description": "未启用规则", "enabled": False},
    ]}})
    (folder / "results.jsonl").write_text(json.dumps({
        "resultId": "r1", "triggerSec": 3.0, "decision": "no_match", "inferenceStatus": "succeeded",
        "eventDefinitionId": "guard_sleeping", "description": "安保人员是否在睡觉", "reason": "未睡觉"}) + "\n")

    page = client.get("/api/vlm/runs/quiet/results").json()
    rules = {row["id"]: row for row in page["facets"]["rules"]}
    # The rule that never triggered is still reported, so the review window can say so;
    # a disabled rule never took part in the analysis and stays out.
    assert set(rules) == {"guard_sleeping", "guard_phone"}
    assert rules["guard_phone"]["name"] == "安保人员是否在玩手机"
    assert rules["guard_phone"]["category"] == "guard_behavior"
    assert rules["guard_phone"]["triggerKinds"] == ["behavior.sample"]
    assert page["facets"]["byEvent"] == {"guard_sleeping": {"match": 0, "no_match": 1, "uncertain": 0}}
    # The definitions endpoint reports the same involved rules.
    assert {row["id"] for row in client.get("/api/vlm/runs/quiet/rules").json()["rules"]} == set(rules)
