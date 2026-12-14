"""CPU upload/queue/security contracts; inference is verified separately on CUDA."""
import json

import pytest
from fastapi.testclient import TestClient

from backend.services.world_generation.base import GenerationRequest
from backend.services.world_generation.lyra2 import Lyra2Adapter
from tests.test_api import HEADERS, image_bytes, make_app, make_settings, submit, wait_for


def views(count=3):
    return [("images", (f"../../view-{index}.png", image_bytes((96 + index, 64)), "image/png"))
            for index in range(count)]


def test_multiview_auth_validation_and_capability(tmp_path):
    settings = make_settings(tmp_path, world_generation_model="lyra2_dmd")
    with TestClient(make_app(settings)) as client:
        assert client.post("/api/generate/multiview", content=b"invalid").status_code == 401
        capability = client.get("/api/health").json()["capabilities"]["multiview"]
        assert capability == {"enabled": True, "min_images": 2, "max_images": 8,
                              "max_total_upload_bytes": settings.max_upload_bytes}
        assert client.get("/openapi.json").json()["paths"]["/api/generate/multiview"]["post"]["security"]
        for count in (1, 9):
            assert client.post("/api/generate/multiview", headers=HEADERS, files=views(count)).status_code == 422
        bad = views()
        bad[-1] = ("images", ("bad.png", b"invalid", "image/png"))
        assert client.post("/api/generate/multiview", headers=HEADERS, files=bad).status_code == 422
        bad[-1] = ("images", ("bad.gif", image_bytes(kind="GIF"), "image/png"))
        assert client.post("/api/generate/multiview", headers=HEADERS, files=bad).status_code == 415
        assert client.post("/api/generate/multiview", headers=HEADERS, files=views(),
                           data={"trajectory": "lookback"}).status_code == 422
        assert not list(settings.jobs_dir.iterdir())
        assert not list((settings.data_root / "cache/uploads").iterdir())
        settings.world_generation_model = "flashworld"
        assert not client.get("/api/health").json()["capabilities"]["multiview"]["enabled"]
        assert client.post("/api/generate/multiview", headers=HEADERS, files=views()).status_code == 422


def test_multiview_persist_order_bytes_mode_and_existing_downloads(tmp_path):
    settings = make_settings(tmp_path, world_generation_model="lyra2_dmd")
    with TestClient(make_app(settings)) as client:
        response = client.post("/api/generate/multiview", headers=HEADERS, files=views())
        assert response.status_code == 202
        job_id = response.json()["job_id"]
        done = wait_for(client, job_id)
        assert done["mode"] == "multiview" and done["model"] == "lyra2_dmd"
        payload = json.loads(client.app.state.manager.get(job_id)["request"])
        request = GenerationRequest(**{k: v for k, v in payload.items() if k != "_model"})
        assert request.mode == "multiview" and len(request.image_paths) == 3
        for index, path in enumerate(request.image_paths):
            assert path.parent == settings.jobs_dir / job_id
            name = "source-original" if index == 0 else f"source-original-{index:03d}"
            assert (path.parent / name).read_bytes() == views()[index][1][1]
        assert client.get(done["assets"]["spz"], headers={**HEADERS, "Range": "bytes=0-2"}).status_code == 206
        assert client.get(f"/api/assets/{job_id}/upload-001.png", headers=HEADERS).status_code == 404
        settings.world_generation_model = "flashworld"
        single = submit(client).json()["job_id"]
        assert wait_for(client, single)["mode"] == "single_image"
        legacy = json.loads(client.app.state.manager.get(single)["request"])
        legacy.pop("mode")
        client.app.state.manager.update(single, request=json.dumps(legacy))
        assert client.get(f"/api/jobs/{single}", headers=HEADERS).json()["mode"] == "single_image"
    with TestClient(make_app(settings)) as client:
        persisted = client.get(f"/api/jobs/{job_id}", headers=HEADERS).json()
        assert persisted["mode"] == "multiview" and persisted["model"] == "lyra2_dmd"


def test_multiview_combined_bytes_and_shared_queue(tmp_path):
    raw = image_bytes()
    settings = make_settings(tmp_path, world_generation_model="lyra2_dmd", max_upload_bytes=1024)
    # Valid images with trailing bytes: each fits, their sum exceeds the image budget
    # while remaining below the multipart middleware's extra 64 KiB allowance.
    files = [("images", (f"{index}.png", raw + b"x" * (600 - len(raw)), "image/png")) for index in range(2)]
    with TestClient(make_app(settings)) as client:
        assert client.post("/api/generate/multiview", headers=HEADERS, files=files).status_code == 413
        assert not list(settings.jobs_dir.iterdir())
    settings = make_settings(tmp_path, world_generation_model="lyra2_dmd", queue_capacity=1)
    with TestClient(make_app(settings)) as client:
        active = submit(client, "slow").json()["job_id"]
        wait_for(client, active, states=("running",))
        assert submit(client).status_code == 202
        assert client.post("/api/generate/multiview", headers=HEADERS, files=views()).status_code == 429
    settings = make_settings(tmp_path, world_generation_model="lyra2_dmd", min_free_bytes=10**30)
    with TestClient(make_app(settings)) as client:
        assert client.post("/api/generate/multiview", headers=HEADERS, files=views()).status_code == 507


def test_multiview_adapter_spec_is_bounded_and_reference_first(tmp_path, monkeypatch):
    settings = make_settings(tmp_path)
    job = settings.jobs_dir / ("d" * 32)
    job.mkdir(parents=True)
    images = (job / "upload.png", job / "upload-001.png")
    for path in images:
        path.write_bytes(image_bytes())
    (job / "lyra-result.json").write_text(json.dumps({"model": "lyra2_dmd"}))
    calls = []

    class Process:
        returncode = 0

        def __init__(self, command, **kwargs):
            calls.append(kwargs)

        def poll(self):
            return 0

    monkeypatch.setattr("backend.services.world_generation.lyra2.subprocess.Popen", Process)
    adapter = Lyra2Adapter(settings)
    adapter.available = True
    request = GenerationRequest(images[0], job / "output", mode="multiview", image_paths=images)
    adapter.generate(request, lambda stage: None)
    spec = json.loads((job / "lyra-request.json").read_text())
    assert spec["images"] == list(map(str, images))
    assert spec["mode"] == "multiview" and spec["gs_down_ratio"] == 2
    assert "frames" not in spec and "orbit_degrees" not in spec
    assert "start_new_session" not in calls[0]
    with pytest.raises(ValueError):
        GenerationRequest(images[0], job / "output", mode="multiview", image_paths=images[::-1])
    images[1].unlink()
    images[1].symlink_to(images[0])
    with pytest.raises(ValueError, match="Unexpected multiview"):
        adapter.generate(request, lambda stage: None)
