import json
import os
import subprocess
import sys

import pytest

from scripts.lyra2_resources import limit_lyra2_cpu


def test_cpu_limit_is_process_local_and_inherited_by_children():
    previous = os.sched_getaffinity(0)
    source = """
import json,os,subprocess,sys
from scripts.lyra2_resources import limit_lyra2_cpu
report=limit_lyra2_cpu()
child=subprocess.check_output([sys.executable,'-c','import os,json;print(json.dumps(sorted(os.sched_getaffinity(0))))'],text=True)
report['child_affinity']=json.loads(child)
report['threads']=os.environ['OPENBLAS_NUM_THREADS']
print(json.dumps(report))
"""
    completed = subprocess.run([sys.executable, "-c", source], text=True, capture_output=True,
                               env={**os.environ, "LYRA2_CPU_CORES": "1"}, check=True)
    report = json.loads(completed.stdout)
    assert len(report["cpu_affinity"]) == 1
    assert report["child_affinity"] == report["cpu_affinity"]
    assert report["threads"] == "1" and report["nice"] >= 10
    assert os.sched_getaffinity(0) == previous


@pytest.mark.parametrize("cores", ["0", "3", "128"])
def test_cpu_limit_rejects_unbounded_configuration(monkeypatch, cores):
    previous = os.sched_getaffinity(0)
    monkeypatch.setenv("LYRA2_CPU_CORES", cores)
    with pytest.raises(ValueError):
        limit_lyra2_cpu()
    assert os.sched_getaffinity(0) == previous
