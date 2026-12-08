import io
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.app import create_app
from backend.core.config import Settings
from backend.services.job_manager import JobManager
from tests.helpers import protocol_worker

KEY = "cpu-test-key-with-at-least-32-characters"
HEADERS = {"X-API-Key": KEY}


def make_settings(tmp_path, **kwargs):
    return Settings(_env_file=None, api_key=KEY, data_root=tmp_path, **{"min_free_bytes": 0, **kwargs})


def make_app(settings):
    return create_app(settings, lambda config: JobManager(config, worker_target=protocol_worker))


def image_bytes(size=(96, 64), kind="PNG"):
    stream = io.BytesIO()
    Image.new("RGB", size, "green").save(stream, format=kind)
    return stream.getvalue()


def submit(client, prompt="", **kwargs):
    return client.post("/api/generate", headers=HEADERS,
                       files={"image": ("../../untrusted.png", image_bytes(), "image/png")},
                       data={"prompt": prompt, **kwargs})


def wait_for(client, job_id, states=("completed", "failed"), timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(f"/api/jobs/{job_id}", headers=HEADERS)
        assert response.status_code == 200
        result = response.json()
        if result["status"] in states:
            return result
        time.sleep(0.02)
    raise AssertionError("Job did not reach expected state")


@pytest.mark.parametrize("path", ["/api/preprocess", "/api/realistic"])
def test_image_services_require_auth_and_file(tmp_path, path):
    with TestClient(make_app(make_settings(tmp_path))) as client:
        files = {"image": ("painting.png", image_bytes(), "image/png")}
        assert client.post(path, files=files).status_code == 401
        assert client.post(path, headers=HEADERS).status_code == 422
        response = client.post(path, headers=HEADERS, files=files)
        if path == "/api/preprocess":
            assert response.status_code == 200
            assert response.content == image_bytes()
        else:
            assert response.status_code == 503
        assert client.get("/openapi.json").json()["paths"][path]["post"]["security"]


def test_http_auth_images_and_schema(tmp_path):
    with TestClient(make_app(make_settings(tmp_path))) as client:
        health = client.get("/api/health").json()
        assert health["status"] == "ok" and not health["model_ready"]
        assert "data_root" not in health and "gpu" not in health
        for headers in ({}, {"X-API-Key": "wrong"}):
            assert client.post("/api/generate", headers=headers, content=b"not even multipart").status_code == 401
            assert client.get("/api/jobs/" + "a" * 32, headers=headers).status_code == 401
            assert client.get("/api/assets/" + "a" * 32 + "/scene.spz", headers=headers).status_code == 401
        assert client.get("/docs").status_code == 200
        schema = client.get("/openapi.json").json()
        assert schema["paths"]["/api/generate"]["post"]["security"]
        for mime, data, status in [("image/png", b"invalid", 422), ("text/plain", b"invalid", 415),
                                   ("image/png", image_bytes((1, 1)), 422),
                                   ("image/png", image_bytes(kind="GIF"), 415)]:
            assert client.post("/api/generate", headers=HEADERS,
                               files={"image": ("x", data, mime)}).status_code == status
        assert submit(client, seed=-1).status_code == 422
        assert submit(client, trajectory="invented").status_code == 422
        assert client.get("/api/jobs/" + "a" * 32, headers=HEADERS).status_code == 404
        assert client.get("/api/jobs/invalid", headers=HEADERS).status_code == 404


def test_queue_health_download_and_restart(tmp_path):
    settings = make_settings(tmp_path, queue_capacity=1)
    app = make_app(settings)
    with TestClient(app) as client:
        first = submit(client, "slow")
        assert first.status_code == 202
        job_id = first.json()["job_id"]
        wait_for(client, job_id, states=("running",))
        start = time.monotonic()
        assert client.get("/api/health").status_code == 200
        assert time.monotonic() - start < 0.5
        second = submit(client)
        assert second.status_code == 202
        assert submit(client).status_code == 429
        done = wait_for(client, job_id)
        assert done["status"] == "completed" and done["error"] is None
        for path in done["assets"].values():
            assert not path.startswith(str(tmp_path))
            assert client.get(path, headers=HEADERS).status_code == 200
        asset = done["assets"]["spz"]
        assert client.get(asset, headers={**HEADERS, "Range": "bytes=0-2"}).status_code == 206
        assert client.get(asset, headers=HEADERS).content == b"CPU PROTOCOL TEST ASSET"
        assert client.get(f"/api/assets/{job_id}/upload.png", headers=HEADERS).status_code == 404
        assert client.get(f"/api/assets/{job_id}/%2e%2e%2f.env", headers=HEADERS).status_code == 404
        wait_for(client, second.json()["job_id"])
        (tmp_path / "jobs" / job_id / "output" / "scene.spz").unlink()
        (tmp_path / "jobs" / job_id / "output" / "scene.spz").symlink_to(tmp_path / "jobs.sqlite3")
        assert client.get(asset, headers=HEADERS).status_code == 404
        output = tmp_path / "jobs" / job_id / "output"
        elsewhere = tmp_path / "outside-job"
        output.rename(elsewhere)
        output.symlink_to(elsewhere, target_is_directory=True)
        assert client.get(done["assets"]["metadata"], headers=HEADERS).status_code == 404
        output.unlink()
        elsewhere.rename(output)
        with pytest.raises(RuntimeError, match="Only one API"):
            JobManager(settings).start()
    with TestClient(make_app(settings)) as client:
        persisted = client.get(f"/api/jobs/{job_id}", headers=HEADERS).json()
        assert persisted["status"] == "completed"
        assert client.get(persisted["assets"]["metadata"], headers=HEADERS).status_code == 200


@pytest.mark.parametrize("failure,code", [("oom", "out_of_memory"), ("timeout", "timeout"), ("crash", "worker_exited")])
def test_worker_failure_and_recovery(tmp_path, failure, code):
    with TestClient(make_app(make_settings(tmp_path, job_timeout_seconds=1.5))) as client:
        bad = submit(client, failure).json()["job_id"]
        result = wait_for(client, bad)
        assert result["status"] == "failed" and result["error"]["code"] == code
        assert str(tmp_path) not in str(result)
        good = submit(client).json()["job_id"]
        assert wait_for(client, good)["status"] == "completed"


def test_recover_running_resume_queued_and_retention(tmp_path):
    settings = make_settings(tmp_path, retention_days=1)
    manager = JobManager(settings, worker_target=protocol_worker)
    manager.start()
    manager.stop()
    now = time.time()
    payload = '{"image_path":"unused","output_dir":"' + str(tmp_path / "jobs" / ("b" * 32) / "output") + '","prompt":"","seed":42,"trajectory":"landscape"}'
    with manager.connect() as db:
        db.execute("INSERT INTO jobs(id,status,created,updated,request) VALUES(?,?,?,?,?)", ("a" * 32, "running", now, now, payload))
        db.execute("INSERT INTO jobs(id,status,created,updated,request) VALUES(?,?,?,?,?)", ("b" * 32, "queued", now, now, payload))
    with TestClient(make_app(settings)) as client:
        assert wait_for(client, "a" * 32)["error"]["code"] == "interrupted"
        assert wait_for(client, "b" * 32)["status"] == "completed"
        with client.app.state.manager.connect() as db:
            db.execute("UPDATE jobs SET updated=? WHERE id=?", (now - 86401, "b" * 32))
        client.app.state.manager.prune()
        assert client.get("/api/jobs/" + "b" * 32, headers=HEADERS).json()["expired"]
        assert client.get("/api/assets/" + "b" * 32 + "/scene.spz", headers=HEADERS).status_code == 410


def test_upload_limit_cors_and_storage(tmp_path):
    settings = make_settings(tmp_path, max_upload_bytes=1024, cors_origins=["https://example.org"])
    with TestClient(make_app(settings)) as client:
        assert client.post("/api/generate", headers=HEADERS, content=b"x" * 70000).status_code == 413
        response = client.options("/api/generate", headers={"Origin": "https://example.org", "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "X-API-Key"})
        assert response.headers["access-control-allow-origin"] == "https://example.org"
        assert "access-control-allow-origin" not in client.get("/api/health", headers={"Origin": "https://evil.org"}).headers
        # Chunked body has no Content-Length; enforce the receive byte budget.
        body = iter([b'--boundary\r\nContent-Disposition: form-data; name="image"; filename="x.png"\r\nContent-Type: image/png\r\n\r\n',
                     b"x" * 40000, b"y" * 40000, b"\r\n--boundary--\r\n"])
        response = client.post("/api/generate", headers={**HEADERS, "Content-Type": "multipart/form-data; boundary=boundary"}, content=body)
        assert response.status_code == 413
    with TestClient(make_app(make_settings(tmp_path, min_free_bytes=10**30))) as client:
        assert submit(client).status_code == 507
