"""CPU configuration, persistence and real process ownership; no model simulation claims."""
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import replace

import psutil
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.services.job_manager import JobManager
from backend.services.world_generation.base import GenerationRequest
from backend.services.world_generation.factory import create_generator
from backend.services.world_generation.lyra2 import Lyra2Adapter, resolve_resolution
from scripts.lyra2_paths import allowed_output
from tests.helpers import descendant_worker
from tests.test_api import HEADERS, image_bytes, make_app, make_settings, submit, wait_for


def alive(pid):
    try:
        return psutil.Process(pid).status() not in {psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD}
    except psutil.NoSuchProcess:
        return False


def wait_dead(pids):
    deadline = time.monotonic() + 5
    while any(alive(pid) for pid in pids) and time.monotonic() < deadline:
        time.sleep(.05)
    assert not any(alive(pid) for pid in pids)


def test_model_factory_and_configuration(tmp_path, monkeypatch):
    monkeypatch.delenv("WORLD_GENERATION_MODEL", raising=False)
    settings = make_settings(tmp_path)
    assert create_generator(settings).__class__.__name__ == "FlashWorldAdapter"
    settings.world_generation_model = "lyra2_dmd"
    assert isinstance(create_generator(settings), Lyra2Adapter)
    assert not create_generator(settings).is_loaded
    with pytest.raises(ValidationError):
        make_settings(tmp_path, world_generation_model="mock")
    with pytest.raises(ValidationError):
        make_settings(tmp_path, lyra_frames=80)
    monkeypatch.setenv("WORLD_GENERATION_MODEL", "lyra2_dmd")
    monkeypatch.setenv("LYRA2_FRAMES", "161")
    configured = make_settings(tmp_path)
    assert configured.world_generation_model == "lyra2_dmd" and configured.lyra_frames == 161
    monkeypatch.setenv("LYRA2_FRAMES", "81")
    assert make_settings(tmp_path).lyra_frames == 81


def test_wide_light_parameters_and_default_trajectory(tmp_path, monkeypatch):
    for key, value in {"LYRA2_FRAMES": "321", "LYRA2_ORBIT_DEGREES": "90",
                       "LYRA2_GS_DOWN_RATIO": "4", "LYRA2_DA3_MAX_FRAMES": "64",
                       "LYRA2_DEFAULT_TRAJECTORY": "orbit"}.items():
        monkeypatch.setenv(key, value)
    settings = make_settings(tmp_path, world_generation_model="lyra2_dmd")
    assert (settings.lyra_frames, settings.lyra_orbit_degrees,
            settings.lyra_gs_down_ratio, settings.lyra_da3_max_frames) == (321, 90, 4, 64)
    with TestClient(make_app(settings)) as client:
        job = submit(client).json()["job_id"]
        row = client.app.state.manager.get(job)
        assert json.loads(row["request"])["trajectory"] == "orbit"
        explicit = client.post("/api/generate", headers=HEADERS,
                               files={"image": ("photo.png", image_bytes(), "image/png")},
                               data={"trajectory": "lateral"}).json()["job_id"]
        assert json.loads(client.app.state.manager.get(explicit)["request"])["trajectory"] == "lateral"
    settings.world_generation_model = "flashworld"
    with TestClient(make_app(settings)) as client:
        job = submit(client).json()["job_id"]
        assert json.loads(client.app.state.manager.get(job)["request"])["trajectory"] == "landscape"
        invalid = submit(client, trajectory="lookback")
        assert invalid.status_code == 422
    settings.world_generation_model = "lyra2_dmd"
    settings.lyra_default_trajectory = "lookback"
    with TestClient(make_app(settings)) as client:
        job = submit(client, resume_from_job_id="f" * 32).json()["job_id"]
        payload = json.loads(client.app.state.manager.get(job)["request"])
        assert payload["trajectory"] == "lookback"
        assert "resume_from_job_id" not in payload  # HTTP cannot select maintenance recovery.
    for field, value in (("lyra_frames", 322), ("lyra_orbit_degrees", 360),
                         ("lyra_gs_down_ratio", 8), ("lyra_da3_max_frames", 1024)):
        with pytest.raises(ValidationError):
            make_settings(tmp_path, **{field: value})


def test_square_auto_resolution_removes_replicated_columns_and_keeps_landscape(tmp_path, monkeypatch):
    from scripts.prepare_lyra2_inputs import prepare_image

    square = tmp_path / "square.png"
    square.write_bytes(image_bytes((800, 800)))
    landscape = tmp_path / "landscape.png"
    landscape.write_bytes(image_bytes((1024, 688)))
    assert resolve_resolution("auto", square) == "512,512"
    assert resolve_resolution("auto", landscape) == "480,704"
    assert resolve_resolution("480,832", square) == "480,832"
    _, _, old, _ = prepare_image(square, width=704, height=480)
    _, _, fixed, _ = prepare_image(square, width=512, height=512)
    assert old["padding_ltrb"] == [0, 0, 0, 0]
    assert old["retained_area_fraction"] == 1
    assert fixed["padding_ltrb"] == [0, 0, 0, 0]
    assert fixed["crop_xyxy"] == [0, 0, 800, 800]
    monkeypatch.setenv("LYRA2_FRAMES", "481")
    monkeypatch.setenv("LYRA2_RESOLUTION", "auto")
    assert make_settings(tmp_path).lyra_frames == 481
    assert make_settings(tmp_path).lyra_resolution == "auto"


def test_model_snapshot_old_jobs_and_original_bytes(tmp_path):
    settings = make_settings(tmp_path, world_generation_model="lyra2_dmd")
    with TestClient(make_app(settings)) as client:
        raw = image_bytes(kind="JPEG")
        first = client.post("/api/generate", headers=HEADERS,
                            files={"image": ("photo.jpg", raw, "image/jpeg")}).json()["job_id"]
        assert wait_for(client, first)["model"] == "lyra2_dmd"
        assert (settings.jobs_dir / first / "source-original").read_bytes() == raw
        manager = client.app.state.manager
        first_pid = manager.process.pid
        settings.world_generation_model = "flashworld"
        second = submit(client).json()["job_id"]
        assert wait_for(client, second)["model"] == "flashworld"
        assert manager.process.pid != first_pid
        assert client.get(f"/api/jobs/{first}", headers=HEADERS).json()["model"] == "lyra2_dmd"
        row = manager.get(second)
        legacy = json.loads(row["request"])
        legacy.pop("_model")
        manager.update(second, request=json.dumps(legacy))
    settings.world_generation_model = "lyra2_dmd"
    with TestClient(make_app(settings)) as client:
        assert client.get(f"/api/jobs/{second}", headers=HEADERS).json()["model"] == "flashworld"


@pytest.mark.parametrize("mode", ["timeout", "shutdown"])
def test_supervisor_reaps_descendants_only(tmp_path, mode):
    settings = make_settings(tmp_path, job_timeout_seconds=.8 if mode == "timeout" else 60)
    manager = JobManager(settings, worker_target=descendant_worker)
    unrelated = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(60)"],
                                 start_new_session=True)
    pids = []
    try:
        manager.start()
        source = tmp_path / "input"
        source.write_bytes(b"CPU process protocol fixture")
        job = manager.submit(source, "", 42, "landscape")
        path = tmp_path / "owned-pids.json"
        deadline = time.monotonic() + 8
        while not path.exists() and time.monotonic() < deadline:
            time.sleep(.05)
        assert path.exists()
        pids = json.loads(path.read_text())
        if mode == "shutdown":
            manager.stop()
        else:
            deadline = time.monotonic() + 8
            while manager.get(job)["status"] != "failed" and time.monotonic() < deadline:
                time.sleep(.05)
            assert manager.get(job)["error"] == "timeout"
        wait_dead(pids)
        assert unrelated.poll() is None
    finally:
        manager.stop()
        unrelated.terminate()
        unrelated.wait(timeout=3)


def test_api_parent_death_cleans_worker_group(tmp_path):
    code = """
import sys,time
from pathlib import Path
from backend.core.config import Settings
from backend.services.job_manager import JobManager
from tests.helpers import descendant_worker
s=Settings(_env_file=None,api_key='test-key-that-is-at-least-32-characters',data_root=Path(sys.argv[1]),min_free_bytes=0)
m=JobManager(s,worker_target=descendant_worker);m.start()
p=s.data_root/'input';p.write_bytes(b'CPU ownership fixture');m.submit(p,'',42,'landscape')
time.sleep(60)
"""
    owner = subprocess.Popen([sys.executable, "-c", code, str(tmp_path)])
    pids = []
    try:
        path = tmp_path / "owned-pids.json"
        deadline = time.monotonic() + 8
        while not path.exists() and time.monotonic() < deadline:
            time.sleep(.05)
        assert path.exists()
        pids = json.loads(path.read_text())
        owner.kill()
        owner.wait(timeout=3)
        wait_dead(pids)
    finally:
        if owner.poll() is None:
            owner.kill()
            owner.wait(timeout=3)
        for pid in pids:
            if alive(pid):
                os.kill(pid, signal.SIGKILL)


def test_api_paths_and_isolated_interpreter_guard(tmp_path):
    job = tmp_path / "jobs" / ("a" * 32)
    job.mkdir(parents=True)
    assert allowed_output(job / "lyra", tmp_path, job, "lyra")
    assert not allowed_output(tmp_path / "escape", tmp_path, job, "lyra")
    settings = make_settings(tmp_path, lyra_environment=sys.prefix)
    with pytest.raises(RuntimeError, match="separate"):
        Lyra2Adapter(settings).load()


def test_adapter_transmits_only_trusted_cli_request(tmp_path, monkeypatch):
    settings = make_settings(tmp_path, lyra_frames=321, lyra_orbit_degrees=90,
                             lyra_gs_down_ratio=4, lyra_da3_max_frames=64)
    job = settings.jobs_dir / ("b" * 32)
    job.mkdir(parents=True)
    (job / "upload.png").write_bytes(image_bytes())
    (job / "lyra-result.json").write_text(json.dumps({"model": "lyra2_dmd", "assets": {}, "metrics": {}}))
    calls = []

    class Process:
        returncode = 0

        def __init__(self, command, **kwargs):
            calls.append((command, kwargs))

        def poll(self):
            return 0

    monkeypatch.setattr("backend.services.world_generation.lyra2.subprocess.Popen", Process)
    adapter = Lyra2Adapter(settings)
    adapter.available = True
    request = GenerationRequest(job / "upload.png", job / "output", seed=123, prompt="static landscape",
                                trajectory="orbit")
    adapter.generate(request, lambda value: None)
    command, options = calls[0]
    assert command[0] == "bash" and command[1].endswith("lyra2_api_job.sh")
    assert options["env"]["LYRA2_CPU_CORES"] == "1"
    assert "start_new_session" not in options
    spec = json.loads((job / "lyra-request.json").read_text())
    assert spec["seed"] == 123 and spec["trajectory"] == "orbit" and spec["frames"] == 321
    assert (spec["orbit_degrees"], spec["gs_down_ratio"], spec["da3_max_frames"]) == (90, 4, 64)
    assert (job / "lyra-request.json").stat().st_mode & 0o777 == 0o600
    adapter.generate(replace(request, trajectory="lookback"), lambda value: None)
    spec = json.loads((job / "lyra-request.json").read_text())
    assert (spec["frames"], spec["da3_max_frames"], spec["gs_down_ratio"], spec["profile"]) == (481, 128, 4, "lookback_481")
    spec["resume_from_job_id"] = "c" * 32
    (job / "lyra-request.json").write_text(json.dumps(spec))
    settings.lyra_frames = 81
    settings.lyra_resolution = "512,512"
    adapter.generate(replace(request, trajectory="lookback", resume_from_job_id="c" * 32), lambda value: None)
    retained = json.loads((job / "lyra-request.json").read_text())
    assert retained["frames"] == 481 and retained["resolution"] == spec["resolution"]


def test_auto_resolution_respects_exif_rotation(tmp_path):
    from PIL import Image

    path = tmp_path / "rotated.jpg"
    image = Image.new("RGB", (1200, 600))
    exif = Image.Exif()
    exif[274] = 6
    image.save(path, exif=exif)
    assert resolve_resolution("auto", path) == "512,512"
