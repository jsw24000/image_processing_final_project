"""Lyra DMD through an isolated interpreter; no CUDA imports in this adapter."""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from backend.services.world_generation.base import GenerationRequest, WorldGenerator

PROJECT_ROOT = Path(__file__).resolve().parents[3]
STAGES = {"preprocessing", "loading_model", "video_generation", "pose_estimation",
          "gaussian_reconstruction", "exporting", "validating"}


def resolve_resolution(configured: str, image_path: Path) -> str:
    """Choose a tested shape minimizing affine aspect distortion after EXIF rotation."""
    if configured != "auto":
        return configured
    from PIL import Image, ImageOps

    with Image.open(image_path) as image:
        width, height = ImageOps.exif_transpose(image).size
    # Bound inference to the validated landscape/square grids; choose the smaller
    # multiplicative aspect distortion, including for portrait sources.
    candidates = [(480, 704), (512, 512)]
    h, w = max(candidates, key=lambda hw: min(hw[1] / width, hw[0] / height) ** 2
               * width * height / (hw[0] * hw[1]))
    return f"{h},{w}"


class Lyra2Adapter(WorldGenerator):
    def __init__(self, settings):
        self.settings = settings
        self.storage = settings.lyra_data_root or settings.data_root
        self.environment = settings.lyra_environment or self.storage / "envs/lyra2"
        self.process = None
        self.available = False

    def load(self):
        if self.available:
            return
        original = Path(sys.prefix).resolve()
        target = self.environment.resolve()
        if (target == original or target.is_relative_to(original) or original.is_relative_to(target)
                or not (target / "bin/python").is_file()):
            raise RuntimeError("Use the separate installed Lyra environment")
        if not self.settings.data_root.is_relative_to(self.storage):
            raise ValueError("Lyra job data must be below its dedicated storage root")
        from scripts.run_lyra2 import verify_deployment

        verify_deployment(self.storage, self.settings.lyra_source)
        self.available = True

    def generate(self, request: GenerationRequest, stage):
        if not self.available:
            raise RuntimeError("Call load before generate")
        job = request.output_dir.parent.resolve()
        if job.parent != self.settings.jobs_dir or request.output_dir != job / "output":
            raise ValueError("Unexpected Lyra job directory")
        lookback = request.trajectory == "lookback"
        spec = job / "lyra-request.json"
        if request.mode == "multiview":
            expected = (job / "upload.png", *(job / f"upload-{i:03d}.png" for i in range(1, len(request.image_paths))))
            if request.image_paths != expected or any(path.is_symlink() or not path.is_file() for path in expected):
                raise ValueError("Unexpected multiview job inputs")
            parameters = {"mode": "multiview", "image": str(request.image_path),
                          "images": [str(path) for path in expected], "seed": 42,
                          "prompt": "", "trajectory": "multiview",
                          "resolution": resolve_resolution(self.settings.lyra_resolution, request.image_path),
                          "resolution_policy": self.settings.lyra_resolution,
                          "gs_down_ratio": self.settings.lyra_multiview_gs_down_ratio}
        elif request.resume_from_job_id is not None:
            if not re.fullmatch(r"[0-9a-f]{32}", request.resume_from_job_id):
                raise ValueError("Invalid reconstruction recovery source")
            parameters = json.loads(spec.read_text())
            if (parameters.get("resume_from_job_id") != request.resume_from_job_id
                    or parameters["image"] != str(request.image_path)
                    or parameters["seed"] != request.seed
                    or parameters["trajectory"] != request.trajectory
                    or parameters["prompt"] != request.prompt):
                raise ValueError("Recovery must retain the original video request")
        else:
            parameters = {"image": str(request.image_path), "seed": request.seed,
                                   "prompt": request.prompt, "trajectory": request.trajectory,
                                   "frames": 481 if lookback else self.settings.lyra_frames,
                                   "resolution": resolve_resolution(self.settings.lyra_resolution, request.image_path),
                                   "resolution_policy": self.settings.lyra_resolution,
                                   "orbit_degrees": self.settings.lyra_orbit_degrees,
                                   "gs_down_ratio": 4 if lookback else self.settings.lyra_gs_down_ratio,
                                   "da3_max_frames": 128 if lookback else self.settings.lyra_da3_max_frames,
                                   "profile": "lookback_481" if lookback else "service"}
        spec.write_text(json.dumps(parameters) + "\n")
        spec.chmod(0o600)
        progress = job / "lyra-progress.json"
        environment = {**os.environ, "LYRA2_STORAGE_ROOT": str(self.storage),
                       "LYRA2_RUNTIME_ENV": str(self.environment),
                       "LYRA2_RUNTIME_SOURCE": str(self.settings.lyra_source),
                       "LYRA2_PROGRESS_FILE": str(progress), "LYRA2_CPU_CORES": "1"}
        stage("preprocessing")
        last = "preprocessing"
        with (job / "lyra-service.log").open("w") as log:
            # Every descendant stays in the supervisor-owned worker group.
            self.process = subprocess.Popen(
                ["bash", str(PROJECT_ROOT / "scripts/lyra2_api_job.sh"), str(spec)],
                cwd=PROJECT_ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
            while self.process.poll() is None:
                if progress.exists():
                    current = json.loads(progress.read_text())["stage"]
                    if current in STAGES and current != last:
                        stage(current)
                        last = current
                time.sleep(.1)
            if self.process.returncode:
                for name in ("video_metrics.json", "reconstruction_metrics.json"):
                    metrics = job / "lyra" / name
                    if metrics.exists() and json.loads(metrics.read_text()).get("error_type") == "OutOfMemoryError":
                        raise RuntimeError("Lyra model out of memory")
                raise RuntimeError("Lyra CLI failed; inspect the private job log")
        result = json.loads((job / "lyra-result.json").read_text())
        if result["model"] != "lyra2_dmd":
            raise ValueError("Unexpected generation implementation")
        self.process = None
        return result

    def export(self, scene, output_dir: Path, **kwargs):
        from scripts.export_lyra2_scene import export_scene

        return export_scene(Path(scene), output_dir)

    def unload(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=3)
        self.process = None
        self.available = False
