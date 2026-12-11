"""Bound standalone evaluation and trusted API job artifacts to the data disk."""
import re
from pathlib import Path


def allowed_output(output: Path, storage: Path, job: Path | None, name: str) -> bool:
    if job is None:
        return output.is_relative_to(storage / "assets/lyra2_validation")
    job = job.resolve()
    return (job.is_relative_to(storage) and job.parent.name == "jobs"
            and re.fullmatch(r"[0-9a-f]{32}", job.name) is not None
            and job.is_dir() and not job.is_symlink() and output == job / name)
