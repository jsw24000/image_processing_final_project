"""CPU protocol worker for HTTP/queue tests only. Never selectable in production."""
import time
from pathlib import Path


def descendant_worker(connection, settings):
    """CPU ownership test only: create a child that ignores graceful termination."""
    import json
    import os
    import subprocess
    import sys

    connection.recv()
    child = subprocess.Popen([sys.executable, "-c",
                              "import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(60)"])
    (settings.data_root / "owned-pids.json").write_text(json.dumps([os.getpid(), child.pid]))
    connection.send({"stage": "test_descendant_cleanup"})
    time.sleep(60)


def protocol_worker(connection, settings):
    while True:
        try:
            request = connection.recv()
        except EOFError:
            return
        connection.send({"ready": True, "stage": "test_inference"})
        prompt = request["prompt"]
        if prompt == "oom":
            connection.send({"error": "out_of_memory"})
            return
        if prompt == "crash":
            return
        if prompt in ("slow", "timeout"):
            time.sleep(1.0 if prompt == "slow" else 10)
        output = Path(request["output_dir"])
        output.mkdir(parents=True)
        (output / "scene.spz").write_bytes(b"CPU PROTOCOL TEST ASSET")
        (output / "metadata.json").write_text('{"test_only": true}')
        connection.send({"result": {"model": "test_only", "assets": {"spz": "scene.spz", "metadata": "metadata.json"}}})
