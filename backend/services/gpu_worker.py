"""Only this subprocess imports CUDA/model packages."""
import ctypes
import logging
import os
import signal

from backend.core.logging import configure_logging
from backend.pipelines.image_to_3d import ImageTo3DPipeline
from backend.services.world_generation.base import GenerationRequest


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
    from backend.services.world_generation.flashworld import FlashWorldAdapter

    adapter = FlashWorldAdapter(settings)
    pipeline = ImageTo3DPipeline(adapter)
    try:
        while True:
            payload = connection.recv()
            if payload is None:
                break
            job_id = payload.pop("_job_id", "unavailable")
            try:
                connection.send({"stage": "loading_model" if adapter.system is None else "preprocessing"})
                adapter.load()
                connection.send({"ready": True})
                connection.send({"stage": "preprocessing"})
                result = pipeline.run(GenerationRequest(**payload),
                                      lambda stage: connection.send({"stage": stage}))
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
        connection.close()
