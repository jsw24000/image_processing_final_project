"""Process-local CPU limits for this host's isolated Lyra evaluations."""
import os
from contextlib import suppress
from pathlib import Path


def limit_lyra2_cpu() -> dict:
    cores = int(os.environ.get("LYRA2_CPU_CORES", "1"))
    if cores not in {1, 2}:
        raise ValueError("Use one or two CPU cores for local Lyra evaluation")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "RAYON_NUM_THREADS", "OPENCV_FOR_THREADS_NUM"):
        os.environ[name] = str(cores)
    allowed = sorted(os.sched_getaffinity(0))
    selected = set(allowed[-cores:])
    # Include any library threads created before the entry point was reached.
    # New threads/children inherit the calling thread's restricted affinity.
    os.sched_setaffinity(0, selected)
    for task in Path("/proc/self/task").iterdir():
        with suppress(ProcessLookupError):
            os.sched_setaffinity(int(task.name), selected)
    priority = os.getpriority(os.PRIO_PROCESS, 0)
    if priority < 10:
        os.nice(10 - priority)
    return {"cpu_affinity": sorted(selected), "library_threads": cores,
            "nice": os.getpriority(os.PRIO_PROCESS, 0),
            "scope": "this process, its existing threads and future children only"}
