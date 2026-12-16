import fcntl
import json
import logging
import multiprocessing as mp
import os
import shutil
import signal
import sqlite3
import threading
import time
import uuid
from pathlib import Path

from backend.services.asset_manager import ASSET_TYPES
from backend.services.gpu_worker import owned_worker_entry, run_worker

logger = logging.getLogger("backend.jobs")

ERROR_MESSAGES = {
    "out_of_memory": "GPU memory was insufficient. The worker has been reset; retry later.",
    "generation_failed": "Scene generation failed. See the server log using this job ID.",
    "timeout": "Generation exceeded the configured time limit. The worker has been reset.",
    "worker_exited": "The model worker stopped unexpectedly. Retry later.",
    "interrupted": "Generation was interrupted by a service restart.",
}


class QueueFullError(Exception):
    pass


class StorageFullError(Exception):
    pass


class WorkerUnavailableError(Exception):
    pass


class JobManager:
    def __init__(self, settings, worker_target=run_worker):
        self.settings = settings
        self.worker_target = worker_target
        self.lock = threading.RLock()
        self.wake = threading.Event()
        self.stop_event = threading.Event()
        self.thread = None
        self.process = None
        self.connection = None
        self.model_ready = False
        self.worker_status = "idle"
        self.instance_lock = None
        self.worker_group = None
        self.worker_model = None
        self.context = mp.get_context("spawn")

    def connect(self):
        connection = sqlite3.connect(self.settings.database, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def start(self):
        self.settings.prepare()
        self.instance_lock = (self.settings.data_root / "api.lock").open("a+")
        try:
            fcntl.flock(self.instance_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.instance_lock.close()
            self.instance_lock = None
            raise RuntimeError("Only one API instance/worker may use this data directory") from None
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, status TEXT NOT NULL, stage TEXT,
                created REAL NOT NULL, updated REAL NOT NULL, request TEXT NOT NULL,
                result TEXT, error TEXT, expired INTEGER NOT NULL DEFAULT 0)""")
            db.execute("UPDATE jobs SET status='failed', stage=NULL, error='interrupted', updated=? WHERE status='running'",
                       (time.time(),))
        self.prune()
        self.thread = threading.Thread(target=self.run, name="gpu-supervisor", daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.wake.set()
        if self.thread:
            self.thread.join(timeout=10)
        if self.instance_lock:
            self.instance_lock.close()
            self.instance_lock = None

    # Persist an input image and generation options; return its job ID or raise a capacity error.
    def submit(self, image_path: Path, prompt: str, seed: int, trajectory: str,
               original_image: Path | None = None):
        return self._submit([image_path], [original_image], prompt, seed, trajectory, "single_image")

    def submit_multiview(self, image_paths: list[Path], original_images: list[Path]):
        if self.settings.world_generation_model != "lyra2_dmd":
            raise ValueError("Multiview reconstruction requires Lyra")
        if not 2 <= len(image_paths) <= self.settings.lyra_multiview_max_images or len(image_paths) != len(original_images):
            raise ValueError("Invalid multiview input count")
        return self._submit(image_paths, original_images, "", 42, "multiview", "multiview")

    def submit_appearance(self, source_job_id: str, painting: Path, original: Path, gamma: float):
        """Snapshot a completed photo job under the pruning lock; never mutate its files."""
        if not .3 <= gamma <= .95:
            raise ValueError("Gamma must be between 0.3 and 0.95")
        with self.lock:
            if not self.thread or not self.thread.is_alive() or self.stop_event.is_set():
                raise WorkerUnavailableError
            row = self.get(source_job_id)
            if row is None:
                raise ValueError("Source job not found")
            request = json.loads(row["request"])
            if (row["status"] != "completed" or row["expired"]
                    or request.get("_model", "flashworld") != "lyra2_dmd"
                    or request.get("mode", "single_image") != "single_image"):
                raise ValueError("Use a retained completed single-image Lyra photo job")
            source = self.settings.jobs_dir / source_job_id
            names = ["output/scene.ply", "output/scene.spz", "output/metadata.json",
                     "lyra/generated/first_frame.mp4", "lyra/scene_cameras.npz"]
            for name in names:
                path = source / name
                if path.is_symlink() or not path.is_file() or path.resolve() != path:
                    raise ValueError("Source video, cameras or Gaussian assets are unavailable")
            try:
                metadata = json.loads((source / "output/metadata.json").read_text())
                resolution = tuple(metadata["parameters"]["resolution"][1:])
            except (ValueError, KeyError, TypeError):
                raise ValueError("Source scene metadata is invalid") from None
            if resolution not in {(480, 704), (512, 512)}:
                raise ValueError("Appearance fitting supports 704x480 or 512x512 scenes")
            required = sum((source / n).stat().st_size for n in names)
            if shutil.disk_usage(self.settings.data_root).free < self.settings.min_free_bytes + required + 3*1024**3:
                raise StorageFullError
            with self.connect() as db:
                if db.execute("SELECT count(*) FROM jobs WHERE status='queued'").fetchone()[0] >= self.settings.queue_capacity:
                    raise QueueFullError
                job_id = uuid.uuid4().hex
                folder = self.settings.jobs_dir / job_id
                folder.mkdir(mode=0o700)
                try:
                    for name in names + ["output/" + n for n in (
                            "preview.mp4", "input.png", "view_input.png", "view_start.png", "view_end.png")
                            if (source / "output" / n).is_file()]:
                        src, dst = source / name, folder / name
                        if src.is_symlink() or src.resolve() != src:
                            raise ValueError("Invalid source asset")
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(src, dst)
                    shutil.copyfile(painting, folder / "painting.png")
                    shutil.copyfile(original, folder / "painting-original")
                    payload = {"mode": "appearance", "_model": "lyra2_dmd", "gamma": gamma,
                               "source_job_id": source_job_id, "output_dir": str(folder / "output")}
                    now = time.time()
                    db.execute("INSERT INTO jobs(id,status,created,updated,request) VALUES(?,?,?,?,?)",
                               (job_id, "queued", now, now, json.dumps(payload)))
                except Exception:
                    shutil.rmtree(folder)
                    raise
            self.wake.set()
            return job_id

    def _submit(self, image_paths, original_images, prompt, seed, trajectory, mode):
        with self.lock:
            if not self.thread or not self.thread.is_alive() or self.stop_event.is_set():
                raise WorkerUnavailableError
            with self.connect() as db:
                queued = db.execute("SELECT count(*) FROM jobs WHERE status='queued'").fetchone()[0]
                if queued >= self.settings.queue_capacity:
                    raise QueueFullError
                if shutil.disk_usage(self.settings.data_root).free < self.settings.min_free_bytes:
                    raise StorageFullError
                job_id = uuid.uuid4().hex
                folder = self.settings.jobs_dir / job_id
                folder.mkdir(mode=0o700)
                try:
                    uploads = []
                    for index, (image_path, original_image) in enumerate(zip(image_paths, original_images, strict=True)):
                        name = "upload.png" if index == 0 else f"upload-{index:03d}.png"
                        shutil.move(str(image_path), folder / name)
                        uploads.append(str(folder / name))
                        if original_image is not None:
                            name = "source-original" if index == 0 else f"source-original-{index:03d}"
                            shutil.copyfile(original_image, folder / name)
                    payload = {"image_path": str(folder / "upload.png"), "output_dir": str(folder / "output"),
                               "prompt": prompt, "seed": seed, "trajectory": trajectory,
                               "_model": self.settings.world_generation_model, "mode": mode}
                    if mode == "multiview":
                        payload["image_paths"] = uploads
                    now = time.time()
                    db.execute("INSERT INTO jobs(id,status,created,updated,request) VALUES(?,?,?,?,?)",
                               (job_id, "queued", now, now, json.dumps(payload)))
                except Exception:
                    shutil.rmtree(folder)
                    raise
            self.wake.set()
            return job_id

    # Read a job by ID and return its database row as a dict, or None if absent.
    def get(self, job_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return dict(row) if row else None

    # Return a snapshot of model readiness, worker state and queue counts; takes no arguments.
    def health(self):
        with self.connect() as db:
            counts = dict(db.execute("SELECT status,count(*) FROM jobs GROUP BY status").fetchall())
        process = self.process
        try:
            ready = self.model_ready and process is not None and process.is_alive()
        except ValueError:  # process handle may be closing concurrently after a failure
            ready = False
        return {"status": "ok", "model_ready": ready, "model": self.settings.world_generation_model,
                "worker": self.worker_status, "supervisor_alive": bool(self.thread and self.thread.is_alive()),
                "queue": {"queued": counts.get("queued", 0), "running": counts.get("running", 0),
                          "capacity": self.settings.queue_capacity},
                "capabilities": {"multiview": {
                    "enabled": self.settings.world_generation_model == "lyra2_dmd",
                    "min_images": 2, "max_images": self.settings.lyra_multiview_max_images,
                    "max_total_upload_bytes": self.settings.max_upload_bytes}}}

    # Persist the supplied job fields and update timestamp for job_id; returns None.
    def update(self, job_id, **values):
        values["updated"] = time.time()
        with self.connect() as db:
            db.execute(f"UPDATE jobs SET {','.join(k + '=?' for k in values)} WHERE id=?",
                       [*values.values(), job_id])

    # Start the configured GPU subprocess and establish its pipe; takes no arguments, returns None.
    def spawn(self):
        self.connection, child = self.context.Pipe()
        self.process = self.context.Process(target=owned_worker_entry,
                                            args=(child, self.settings, self.worker_target), daemon=True)
        self.process.start()
        child.close()
        self.model_ready = False
        self.worker_group = None

    def discard_worker(self):
        if self.process:
            group = self.worker_group
            if group is None and self.process.is_alive():
                try:
                    if os.getpgid(self.process.pid) == self.process.pid:
                        group = self.process.pid
                except ProcessLookupError:
                    pass
            if self.process.is_alive():
                if group:
                    try:
                        os.killpg(group, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                else:
                    self.process.terminate()
            self.process.join(timeout=3)
            if group:
                try:
                    os.killpg(group, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            if self.process.is_alive():
                self.process.kill()
                self.process.join(timeout=3)
            self.process.close()
        if self.connection:
            self.connection.close()
        self.process = self.connection = None
        self.worker_group = None
        self.worker_model = None
        self.model_ready = False

    # Send a queued database row to the worker and persist its stages/result or failure; returns None.
    def execute(self, row):
        job_id = row["id"]
        try:
            requested_model = json.loads(row["request"]).get("_model", "flashworld")
            if self.worker_model is not None and self.worker_model != requested_model:
                self.discard_worker()
            if not self.process or not self.process.is_alive():
                self.discard_worker()
                self.spawn()
            self.worker_model = requested_model
            self.worker_status = "busy"
            self.connection.send({**json.loads(row["request"]), "_job_id": job_id})
            deadline = time.monotonic() + self.settings.job_timeout_seconds
            while not self.stop_event.is_set():
                if time.monotonic() >= deadline:
                    self.fail(job_id, "timeout")
                    return
                if self.connection.poll(0.1):
                    message = self.connection.recv()
                    if message.get("worker_group") == self.process.pid:
                        self.worker_group = self.process.pid
                    if "ready" in message:
                        self.model_ready = message["ready"]
                    if "stage" in message:
                        self.update(job_id, stage=message["stage"])
                    if "error" in message:
                        self.fail(job_id, message["error"])
                        return
                    if "result" in message:
                        result = message["result"]
                        for filename in result["assets"].values():
                            if filename not in ASSET_TYPES:
                                raise ValueError("Worker returned an unapproved asset")
                            path = self.settings.jobs_dir / job_id / "output" / filename
                            if not path.is_file() or path.stat().st_size == 0 or path.is_symlink():
                                raise ValueError("Worker returned a missing/invalid asset")
                        self.update(job_id, status="completed", stage=None, result=json.dumps(result))
                        logger.info("Completed job %s", job_id)
                        return
                if not self.process.is_alive():
                    self.fail(job_id, "worker_exited")
                    return
            self.fail(job_id, "interrupted")
        except Exception:
            logger.exception("Supervisor failed for job %s", job_id)
            self.fail(job_id, "worker_exited")
        finally:
            self.worker_status = "idle"

    # Mark job_id failed with an allowed error code and discard the worker; returns None.
    def fail(self, job_id, code):
        if code not in ERROR_MESSAGES:
            code = "generation_failed"
        logger.error("Failed job %s: %s", job_id, code)
        self.update(job_id, status="failed", stage=None, error=code)
        self.discard_worker()

    # Supervisor loop takes no arguments and dispatches queued jobs until stopped; returns None.
    def run(self):
        last_prune = time.monotonic()
        try:
            while not self.stop_event.is_set():
                with self.lock, self.connect() as db:
                    row = db.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY created LIMIT 1").fetchone()
                    if row:
                        db.execute("UPDATE jobs SET status='running', stage='starting', updated=? WHERE id=?",
                                   (time.time(), row["id"]))
                if row:
                    self.execute(row)
                else:
                    self.wake.wait(timeout=0.5)
                    self.wake.clear()
                if time.monotonic() - last_prune > 300:
                    self.prune()
                    last_prune = time.monotonic()
        except Exception:
            logger.exception("GPU supervisor stopped unexpectedly")
            self.worker_status = "failed"
        finally:
            self.discard_worker()

    def prune(self):
        """Delete only terminal job directories, oldest first; retain database history."""
        with self.lock, self.connect() as db:
            rows = db.execute("SELECT id,updated FROM jobs WHERE status IN ('completed','failed') AND expired=0 ORDER BY updated").fetchall()
            total = sum(p.stat().st_size for p in self.settings.jobs_dir.rglob("*") if p.is_file() and not p.is_symlink())
            cutoff = time.time() - self.settings.retention_days * 86400
            for row in rows:
                if row["updated"] >= cutoff and total <= self.settings.max_jobs_bytes:
                    continue
                folder = self.settings.jobs_dir / row["id"]
                size = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file() and not p.is_symlink())
                shutil.rmtree(folder, ignore_errors=True)
                db.execute("UPDATE jobs SET expired=1 WHERE id=?", (row["id"],))
                total -= size
