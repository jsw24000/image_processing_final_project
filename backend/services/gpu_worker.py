"""Only this subprocess imports CUDA/model packages."""
import ctypes
import logging
import os
import signal

from backend.core.logging import configure_logging
from backend.pipelines.image_to_3d import ImageTo3DPipeline
from backend.services.world_generation.base import GenerationRequest


def owned_worker_entry(connection, settings, target):
    """An exclusive group includes every CLI descendant, including on API death."""
    os.setsid()
    from scripts.lyra2_resources import limit_lyra2_cpu

    limit_lyra2_cpu()
    parent = os.getppid()

    def terminate_group(signum, frame):
        os.killpg(os.getpid(), signal.SIGKILL)

    signal.signal(signal.SIGTERM, terminate_group)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    ctypes.CDLL(None).prctl(1, signal.SIGTERM)
    if parent == 1 or os.getppid() != parent:
        terminate_group(signal.SIGTERM, None)
    connection.send({"worker_group": os.getpid()})
    target(connection, settings)


# Receive generation payloads over connection using settings, and send stages/results until shutdown; returns None.
def run_worker(connection, settings):
    # Linux: do not leave a GPU model alive if the API is killed abruptly.
    parent = os.getppid()
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # parent handles terminal Ctrl-C and reaps us
    ctypes.CDLL(None).prctl(1, signal.SIGTERM)
    if os.getppid() != parent or parent == 1:
        return
    configure_logging(settings.data_root, "worker")
    logger = logging.getLogger("backend.worker")
    from backend.services.world_generation.factory import create_generator

    adapter = None
    selected = None
    try:
        while True:
            payload = connection.recv()
            if payload is None:
                break
            job_id = payload.pop("_job_id", "unavailable")
            model = payload.pop("_model", "flashworld")
            try:
                if payload.get("mode") == "appearance":
                    if model != "lyra2_dmd":
                        raise ValueError("Appearance transfer requires Lyra geometry")
                    if adapter is not None:
                        adapter.unload()
                        adapter, selected = None, None
                    from backend.services.scene_stylization.appearance_job import run_appearance
                    connection.send({"ready": False})
                    result = run_appearance(payload, settings, lambda stage: connection.send({"stage": stage}))
                    connection.send({"result": result})
                    continue
                if payload.get("resume_from_job_id") is not None and model != "lyra2_dmd":
                    raise ValueError("Reconstruction recovery requires the persisted Lyra model")
                if payload.get("mode") == "multiview" and model != "lyra2_dmd":
                    raise ValueError("Multiview reconstruction requires the persisted Lyra model")
                if model != selected:
                    if adapter is not None:
                        adapter.unload()
                    adapter, selected = create_generator(settings, model), model
                pipeline = ImageTo3DPipeline(adapter)
                connection.send({"stage": "loading_model" if not adapter.is_loaded else "preprocessing"})
                adapter.load()
                connection.send({"ready": adapter.is_loaded})
                connection.send({"stage": "preprocessing"})

                def report(stage):
                    connection.send({"stage": stage})
                    if selected == "lyra2_dmd":
                        connection.send({"ready": stage in {
                            "video_generation", "pose_estimation", "gaussian_reconstruction"}})

                result = pipeline.run(GenerationRequest(**payload), report)
                if selected == "lyra2_dmd":
                    connection.send({"ready": False})
                connection.send({"result": result})
            except Exception as error:
                logger.exception("Model operation failed for job %s", job_id)
                oom = "out of memory" in str(error).lower() or type(error).__name__ == "OutOfMemoryError"
                connection.send({"error": "out_of_memory" if oom else "generation_failed"})
                # The supervisor discards this process before another job.
                break
    except (EOFError, BrokenPipeError):
        pass
    finally:
        if adapter is not None:
            adapter.unload()
        connection.close()
