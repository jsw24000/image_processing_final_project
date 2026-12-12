import fcntl
import json

import pytest

from backend.services.job_manager import JobManager
from scripts.recover_lyra2_reconstruction import RETAINED_FILES, queue_recoveries
from tests.test_api import make_settings


@pytest.fixture
def failed_video_job(tmp_path):
    settings = make_settings(tmp_path)
    manager = JobManager(settings)
    manager.start()
    manager.stop()
    job = "a" * 32
    source = settings.jobs_dir / job
    # Protocol fixtures only. Real recovery separately decodes and checks retained video.
    for name in RETAINED_FILES:
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"retained artifact")
    (source / "lyra/video_metrics.json").write_text(json.dumps({"completed": True, "dmd_method_calls": 6}))
    (source / "lyra/evaluation.json").write_text(json.dumps({"pipeline_completed": False}))
    spec = {"image": str(source / "upload.png"), "seed": 42, "prompt": "",
            "trajectory": "lookback", "frames": 481, "resolution": "480,704",
            "gs_down_ratio": 4, "da3_max_frames": 128}
    (source / "lyra-request.json").write_text(json.dumps(spec))
    payload = {"image_path": str(source / "upload.png"), "output_dir": str(source / "output"),
               "seed": 42, "prompt": "", "trajectory": "lookback", "_model": "lyra2_dmd"}
    with manager.connect() as db:
        db.execute("INSERT INTO jobs(id,status,created,updated,request,error) VALUES(?,?,?,?,?,?)",
                   (job, "failed", 1., 2., json.dumps(payload), "generation_failed"))
    return settings, manager, job, source


def test_recovery_queues_distinct_job_and_keeps_failure_and_video(failed_video_job):
    settings, manager, source_id, source = failed_video_job
    new_id = queue_recoveries(settings, [source_id])[source_id]
    assert manager.get(source_id)["status"] == "failed"
    assert manager.get(source_id)["updated"] == 2.
    child = manager.get(new_id)
    assert child["status"] == "queued" and child["error"] is None
    payload = json.loads(child["request"])
    assert payload["_model"] == "lyra2_dmd"  # Retain source model even when default is FlashWorld.
    assert payload["resume_from_job_id"] == source_id
    assert payload["image_path"] == str(settings.jobs_dir / new_id / "upload.png")
    retained = settings.jobs_dir / new_id / "lyra/generated/first_frame.mp4"
    assert retained.read_bytes() == (source / "lyra/generated/first_frame.mp4").read_bytes()
    retained.write_bytes(b"changed copy")
    assert (source / "lyra/generated/first_frame.mp4").read_bytes() == b"retained artifact"


@pytest.mark.parametrize("invalid", ["completed", "incomplete_video", "symlink"])
def test_recovery_rejects_invalid_source_without_queued_job(failed_video_job, invalid, tmp_path):
    settings, manager, source_id, source = failed_video_job
    if invalid == "completed":
        manager.update(source_id, status="completed")
    elif invalid == "incomplete_video":
        (source / "lyra/video_metrics.json").write_text('{"completed": false}')
    else:
        video = source / "lyra/generated/first_frame.mp4"
        video.unlink()
        other = tmp_path / "outside-video"
        other.write_bytes(b"untrusted")
        video.symlink_to(other)
    with pytest.raises(ValueError):
        queue_recoveries(settings, [source_id])
    with manager.connect() as db:
        assert db.execute("SELECT count(*) FROM jobs WHERE status='queued'").fetchone()[0] == 0
    assert list(settings.jobs_dir.iterdir()) == [source]


def test_recovery_refuses_live_api_lock(failed_video_job):
    settings, _, source_id, _ = failed_video_job
    with (settings.data_root / "api.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="Stop the owned idle API"):
            queue_recoveries(settings, [source_id])


def test_batch_recovery_rolls_back_if_later_source_is_missing(failed_video_job):
    settings, manager, source_id, source = failed_video_job
    with pytest.raises(ValueError):
        queue_recoveries(settings, [source_id, "b" * 32])
    with manager.connect() as db:
        assert db.execute("SELECT count(*) FROM jobs").fetchone()[0] == 1
    assert list(settings.jobs_dir.iterdir()) == [source]
