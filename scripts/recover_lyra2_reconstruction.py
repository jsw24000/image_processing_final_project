"""Queue reconstruction-only recovery while the owned API is stopped.

Original failures remain unchanged. New jobs reuse verified video-stage inputs
and run through the normal exclusive GPU worker after the API restarts.
"""
import argparse
import fcntl
import json
import re
import shutil
import sqlite3
import time
import uuid

from backend.core.config import Settings
from scripts.download_lyra2_models import check_storage
from scripts.lyra2_resources import limit_lyra2_cpu

RETAINED_FILES = (
    "upload.png", "source-original", "lyra-request.json",
    "lyra-inputs/source_image.png", "lyra-inputs/first_frame.png",
    "lyra-inputs/trajectory.npz", "lyra-inputs/preparation.json", "lyra-inputs/captions.json",
    "lyra/request.json", "lyra/evaluation.json", "lyra/video.resources.json",
    "lyra/video_metrics.json", "lyra/input.png", "lyra/generated/first_frame.mp4",
)


def queue_recoveries(settings: Settings, job_ids: list[str]) -> dict[str, str]:
    if not settings.database.is_file():
        raise ValueError("Recovery requires an existing project database")
    if not job_ids or len(set(job_ids)) != len(job_ids):
        raise ValueError("Provide distinct failed Lyra jobs")
    for job in job_ids:
        if not re.fullmatch(r"[0-9a-f]{32}", job):
            raise ValueError("Invalid source job ID")
    created = []
    result = {}
    with (settings.data_root / "api.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Stop the owned idle API before queuing recovery") from None
        try:
            with sqlite3.connect(settings.database) as db:
                db.row_factory = sqlite3.Row
                db.execute("BEGIN IMMEDIATE")
                if db.execute("SELECT count(*) FROM jobs WHERE status IN ('queued','running')").fetchone()[0]:
                    raise RuntimeError("Wait for the queue to become empty")
                if len(job_ids) > settings.queue_capacity:
                    raise ValueError("Recovery batch exceeds queue capacity")
                for job in job_ids:
                    row = db.execute("SELECT * FROM jobs WHERE id=?", (job,)).fetchone()
                    if row is None or row["status"] != "failed" or row["expired"]:
                        raise ValueError("Recovery requires a retained failed job")
                    payload = json.loads(row["request"])
                    if payload.get("_model") != "lyra2_dmd":
                        raise ValueError("Recovery requires a persisted Lyra job")
                    source = settings.jobs_dir / job
                    for name in RETAINED_FILES:
                        path = source / name
                        if (not path.is_file() or path.is_symlink() or path.stat().st_size == 0
                                or not path.resolve().is_relative_to(source.resolve())):
                            raise ValueError(f"Missing or unsafe retained artifact: {name}")
                    metrics = json.loads((source / "lyra/video_metrics.json").read_text())
                    evaluation = json.loads((source / "lyra/evaluation.json").read_text())
                    if (not metrics.get("completed") or not metrics.get("dmd_method_calls")
                            or evaluation.get("pipeline_completed")):
                        raise ValueError("Require completed DMD video and incomplete reconstruction")
                    recovery = uuid.uuid4().hex
                    target = settings.jobs_dir / recovery
                    target.mkdir(mode=0o700)
                    created.append(target)
                    for name in RETAINED_FILES:
                        destination = target / name
                        destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                        shutil.copyfile(source / name, destination)
                        destination.chmod(0o600)
                    spec = json.loads((target / "lyra-request.json").read_text())
                    spec.update(image=str(target / "upload.png"), resume_from_job_id=job)
                    (target / "lyra-request.json").write_text(json.dumps(spec) + "\n")
                    (target / "recovery-provenance.json").write_text(json.dumps({
                        "source_job_id": job, "source_status": row["status"],
                        "source_error": row["error"], "source_updated": row["updated"],
                        "operation": "reconstruction_only_from_retained_video",
                    }, indent=2) + "\n")
                    (target / "recovery-provenance.json").chmod(0o600)
                    payload.update(image_path=str(target / "upload.png"), output_dir=str(target / "output"),
                                   resume_from_job_id=job)
                    now = time.time()
                    db.execute("INSERT INTO jobs(id,status,created,updated,request) VALUES(?,?,?,?,?)",
                               (recovery, "queued", now, now, json.dumps(payload)))
                    result[job] = recovery
        except BaseException:
            for folder in created:
                shutil.rmtree(folder)
            raise
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-id", required=True, action="append")
    args = parser.parse_args()
    limit_lyra2_cpu()
    settings = Settings()
    check_storage(settings.data_root, 15 * 1024**3)
    print(json.dumps(queue_recoveries(settings, args.job_id), indent=2))


if __name__ == "__main__":
    main()
