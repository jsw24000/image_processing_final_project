"""Trusted API job orchestration in the isolated Lyra environment."""
import ctypes
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from scripts.lyra2_paths import allowed_output
from scripts.lyra2_resources import limit_lyra2_cpu
from scripts.run_lyra2 import PROJECT_ROOT, require_lyra2_environment


def main():
    require_lyra2_environment()
    resources = limit_lyra2_cpu()
    parent = os.getppid()
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)
    if parent == 1 or os.getppid() != parent:
        raise RuntimeError("GPU worker exited")
    spec_path = Path(sys.argv[1]).resolve()
    job = spec_path.parent
    storage = Path(os.environ["FLASHWORLD_DATA_ROOT"]).resolve()
    if spec_path.name != "lyra-request.json" or not allowed_output(job / "lyra", storage, job, "lyra"):
        raise ValueError("Unexpected trusted job specification")
    spec = json.loads(spec_path.read_text())
    effective_prompt = spec["prompt"] or "A static landscape with consistent terrain, vegetation and lighting."
    if Path(spec["image"]).resolve() != job / "upload.png":
        raise ValueError("Unexpected source image")
    started = time.monotonic()
    progress = Path(os.environ["LYRA2_PROGRESS_FILE"])

    def stage(value):
        temporary = progress.with_suffix(".tmp")
        temporary.write_text(json.dumps({"stage": value}) + "\n")
        temporary.replace(progress)

    def run(script, arguments):
        subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / script), *arguments],
                       cwd=PROJECT_ROOT, check=True)

    if spec.get("mode") == "multiview":
        from scripts.lyra2_multiview_api_job import run_job

        run_job(spec, job, resources, stage)
        return

    common = ["--api-job-root", str(job)]
    resumed = spec.get("resume_from_job_id") is not None
    if not resumed:
        stage("preprocessing")
        run("estimate_lyra2_depth.py", ["--image", spec["image"], "--device", "cuda",
                                   "--resolution", spec["resolution"],
                                   "--output", str(job / "lyra-depth"), *common])
        run("prepare_lyra2_inputs.py", ["--image", spec["image"], "--resolution", spec["resolution"],
                                  "--depth-report", str(job / "lyra-depth/depth.json"),
                                  "--output", str(job / "lyra-inputs"),
                                  "--trajectory", spec["trajectory"], "--frames", str(spec["frames"]),
                                  "--orbit-degrees", str(spec.get("orbit_degrees", 30)),
                                  "--prompt", effective_prompt, *common])
    stage("loading_model")
    run("run_lyra2.py", ["--inputs", str(job / "lyra-inputs"), "--frames", str(spec["frames"]),
                         "--seed", str(spec["seed"]), "--output", str(job / "lyra"),
                         "--gs-down-ratio", str(spec.get("gs_down_ratio", 2)),
                         "--da3-max-frames", str(spec.get("da3_max_frames", 128)),
                         *(["--stage", "reconstruction"] if resumed else []), *common])
    evaluation = json.loads((job / "lyra/evaluation.json").read_text())
    if not evaluation["pipeline_completed"]:
        raise RuntimeError("Real DMD-to-GS pipeline did not complete")
    if (job / "source-original").is_file():
        shutil.copyfile(job / "source-original", job / "lyra/source-original")
    stage("exporting")
    output = job / "output"
    output.mkdir(exist_ok=False)

    def retain(source, name):
        shutil.copyfile(source, output / name)

    for name in ("scene.ply", "scene.spz", "input.png"):
        retain(job / "lyra" / name, name)
    retain(job / "lyra/reconstruction/gs_trajectory.mp4", "preview.mp4")
    import cv2
    import numpy as np
    from PIL import Image

    capture = cv2.VideoCapture(str(output / "preview.mp4"))
    try:
        for label, index in (("input", 0), ("start", 0), ("end", spec["frames"] - 1)):
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, pixels = capture.read()
            if not ok:
                raise ValueError("Cannot decode actual GS preview frame")
            Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)).save(output / f"view_{label}.png")
    finally:
        capture.release()
    with np.load(job / "lyra/scene_cameras.npz", allow_pickle=False) as cameras:
        w2c = cameras["w2c_render"][0]
        if w2c.shape == (3, 4):
            w2c = np.vstack([w2c, [0, 0, 0, 1]])
        c2w = np.linalg.inv(w2c) @ np.diag([1, -1, -1, 1])
        k = cameras["intrinsics_vipe"][0]
    preparation = json.loads((job / "lyra-inputs/preparation.json").read_text())
    assets = {"ply": "scene.ply", "spz": "scene.spz", "metadata": "metadata.json",
              "preview": "preview.mp4", "input": "input.png",
              **{f"view_{name}": f"view_{name}.png" for name in ("input", "start", "end")}}
    video_metrics = json.loads((job / "lyra/video_metrics.json").read_text())
    timing = {"total_generation_seconds": time.monotonic() - started,
              "total_excludes_retained_video": resumed,
              "video_cli_seconds": evaluation["stages"]["video"]["wall_seconds"],
              "reconstruction_cli_seconds": evaluation["stages"]["reconstruction"]["wall_seconds"],
              "export_validation_seconds": evaluation["standard_ply_to_spz_seconds"]}
    metadata = {"model": "lyra2_dmd", "source_revision": evaluation["source_revision"],
                "seed": spec["seed"], "prompt": effective_prompt,
                "requested_prompt": spec["prompt"], "trajectory": spec["trajectory"],
                "source_upload_sha256": hashlib.sha256((job / "source-original").read_bytes()).hexdigest()
                if (job / "source-original").is_file() else None,
                "model_reused": False, "cpu_resources": resources,
                "recovery": {"source_job_id": spec["resume_from_job_id"], "video_reused": True,
                             "reconstruction_only": True} if resumed else None,
                "parameters": {"resolution": [spec["frames"], *evaluation["resolution_hw"]],
                               "profile": spec.get("profile", "service"),
                               "resolution_policy": spec.get("resolution_policy", spec["resolution"]),
                               "denoising_steps": 4, "dmd": True, "pose_scale": 1.,
                               "orbit_degrees": spec.get("orbit_degrees", 30) if spec["trajectory"] == "orbit" else None,
                               "lookback_degrees": 180 if spec["trajectory"] == "lookback" else None,
                               "lookback_forward_depth_fraction": 0.6 if spec["trajectory"] == "lookback" else None,
                               **evaluation["reconstruction_parameters"]},
                "timing": timing, "memory": evaluation["stages"], "scene": evaluation["scene"],
                "weights": json.loads((PROJECT_ROOT / "configs/lyra2-model-lock.json").read_text()),
                "software": video_metrics["runtime"]["software"],
                "dmd_executions": video_metrics["dmd_executions"],
                "preprocessing": preparation["preprocessing"], "assets": assets,
                "preview_source": "actual final PLY Gaussian rendering, not DMD observation video",
                "intermediate_results_retained": True,
                "camera": {"convention": "OpenGL C2W camera basis in the exported GS world",
                           "generation_input_c2w_exported": c2w.tolist(),
                           "generation_input_intrinsics_pixels": k.tolist(),
                           "reference_w2c": w2c.tolist(), "input_view_index": 0,
                           "intrinsics_provenance": "ViPE estimate; not input camera calibration",
                           "pose_provenance": "DA3-aligned reconstruction camera",
                           "export_up": c2w[:3, 1].tolist(),
                           "export_up_provenance": "reference camera up; not physical gravity",
                           "metric_scale": None, "physical_world_up": None,
                           "input_camera_calibration": None,
                           "generation_to_reconstruction_transform": None,
                           "reconstruction_to_export": evaluation["coordinate_system"]}}
    stage("validating")
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (job / "lyra-result.json").write_text(json.dumps(
        {"model": "lyra2_dmd", "assets": assets, "metrics": timing}, indent=2) + "\n")


if __name__ == "__main__":
    main()
