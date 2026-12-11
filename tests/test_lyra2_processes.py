"""Real CPU process-tree cleanup; this never simulates model inference."""
import json
import os
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import psutil
import pytest

from scripts.run_lyra2 import run_stage


def is_live(pid):
    try:
        return psutil.Process(pid).status() not in {psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD}
    except psutil.NoSuchProcess:
        return False


def test_timeout_kills_owned_group_and_preserves_unrelated_process(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pynvml", SimpleNamespace(
        nvmlInit=lambda: None, nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByIndex=lambda index: object(),
        nvmlDeviceGetComputeRunningProcesses=lambda handle: []))
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                                 start_new_session=True)
    pids = tmp_path / "owned.json"
    program = (
        "import json,os,signal,subprocess,sys,time; from pathlib import Path; "
        "signal.signal(signal.SIGTERM,signal.SIG_IGN); "
        "child=subprocess.Popen([sys.executable,'-c',"
        "'import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(30)']); "
        "Path(sys.argv[1]).write_text(json.dumps([os.getpid(),child.pid])); time.sleep(30)"
    )
    try:
        with pytest.raises(TimeoutError):
            run_stage([sys.executable, "-c", program, str(pids)], tmp_path,
                      tmp_path / "stage.log", timeout=0.75)
        assert unrelated.poll() is None
        owned = json.loads(pids.read_text())
        deadline = time.monotonic() + 1
        while True:
            live = [pid for pid in owned if is_live(pid)]
            if not live or time.monotonic() > deadline:
                break
            time.sleep(0.05)
        assert not live, f"Owned descendant processes survived timeout: {live}"
    finally:
        unrelated.terminate()
        unrelated.wait(timeout=3)


def test_sigterm_owner_reaps_owned_descendants_and_keeps_unrelated_alive(tmp_path):
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                                 start_new_session=True)
    pids = tmp_path / "owned-signal.json"
    leaf = (
        "import json,os,signal,subprocess,sys,time; from pathlib import Path; "
        "signal.signal(signal.SIGTERM,signal.SIG_IGN); "
        "child=subprocess.Popen([sys.executable,'-c',"
        "'import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(30)']); "
        "Path(sys.argv[1]).write_text(json.dumps([os.getpid(),child.pid])); time.sleep(30)"
    )
    owner = (
        "import sys; from pathlib import Path; from types import SimpleNamespace; "
        "sys.modules['pynvml']=SimpleNamespace(nvmlInit=lambda:None,nvmlShutdown=lambda:None,"
        "nvmlDeviceGetHandleByIndex=lambda i:None,nvmlDeviceGetComputeRunningProcesses=lambda d:[]); "
        "from scripts.run_lyra2 import run_stage,install_termination_handler; "
        "install_termination_handler(); "
        "run_stage([sys.executable,'-c',sys.argv[1],sys.argv[2]],"
        "Path(sys.argv[3]),Path(sys.argv[3])/'signal-stage.log',20)"
    )
    process = subprocess.Popen([sys.executable, "-c", owner, leaf, str(pids), str(tmp_path)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               start_new_session=True)
    owned = []
    try:
        deadline = time.monotonic() + 8
        while not pids.exists() and time.monotonic() < deadline:
            time.sleep(.05)
        assert pids.exists(), "Owned test stage did not start"
        owned = json.loads(pids.read_text())
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=8) != 0
        deadline = time.monotonic() + 2
        while any(is_live(pid) for pid in owned) and time.monotonic() < deadline:
            time.sleep(.05)
        assert not any(is_live(pid) for pid in owned)
        assert unrelated.poll() is None
        resources = json.loads((tmp_path / "signal-stage.resources.json").read_text())
        assert resources["samples"] > 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=3)
        if owned and is_live(owned[0]):
            os.killpg(owned[0], signal.SIGKILL)
        unrelated.terminate()
        unrelated.wait(timeout=3)
