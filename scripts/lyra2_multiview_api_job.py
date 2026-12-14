"""Package direct DA3 reconstruction into the existing authenticated job assets."""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from backend.services.asset_manager import sha256_file
from scripts.run_lyra2 import PROJECT_ROOT


def run_job(spec: dict, job: Path, resources: dict, stage) -> None:
    images = [Path(path) for path in spec["images"]]
    expected = [job / "upload.png", *(job / f"upload-{i:03d}.png" for i in range(1, len(images)))]
    if (not 2 <= len(images) <= 16 or images != expected
            or any(path.is_symlink() or not path.is_file() for path in images)
            or spec.get("resume_from_job_id") is not None):
        raise ValueError("Unexpected trusted multiview inputs")
    started = time.monotonic()
    stage("loading_model")
    subprocess.run([
        sys.executable, str(PROJECT_ROOT / "scripts/run_lyra2_multiview.py"),
        "--images", *map(str, images), "--output", str(job / "lyra"),
        "--resolution", spec["resolution"], "--gs-down-ratio", str(spec["gs_down_ratio"]),
        "--api-job-root", str(job),
    ], cwd=PROJECT_ROOT, check=True)
    evaluation = json.loads((job / "lyra/evaluation.json").read_text())
    if not evaluation["reconstruction_completed"]:
        raise RuntimeError("Direct multi-image reconstruction did not complete")
    metrics = json.loads((job / "lyra/reconstruction_metrics.json").read_text())
    preparation = json.loads((job / "lyra/inputs/manifest.json").read_text())
    stage("exporting")
    output = job / "output"
    output.mkdir(exist_ok=False)
    for name in ("scene.ply", "scene.spz"):
        shutil.copyfile(job / "lyra" / name, output / name)
    shutil.copyfile(job / "lyra/inputs/view_000.png", output / "input.png")
    shutil.copyfile(job / "lyra/reconstruction/gs_trajectory.mp4", output / "preview.mp4")
    import cv2
    import numpy as np
    from PIL import Image

    frames = evaluation["input_mode"]["render_frames"]
    capture = cv2.VideoCapture(str(output / "preview.mp4"))
    try:
        for label, index in (("input", 0), ("start", 0), ("end", frames - 1)):
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, pixels = capture.read()
            if not ok:
                raise ValueError("Cannot decode actual multiview GS preview")
            Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)).save(output / f"view_{label}.png")
    finally:
        capture.release()
    with np.load(job / "lyra/scene_cameras.npz", allow_pickle=False) as cameras:
        w2c = cameras["w2c_render"][0]
        if w2c.shape == (3, 4):
            w2c = np.vstack([w2c, [0, 0, 0, 1]])
        c2w = np.linalg.inv(w2c) @ np.diag([1, -1, -1, 1])
        intrinsics = cameras["intrinsics_render"][0]
    assets = {"ply": "scene.ply", "spz": "scene.spz", "metadata": "metadata.json",
              "preview": "preview.mp4", "input": "input.png",
              **{f"view_{name}": f"view_{name}.png" for name in ("input", "start", "end")}}
    source_uploads = []
    for index, entry in enumerate(preparation["images"]):
        original = job / ("source-original" if index == 0 else f"source-original-{index:03d}")
        source_uploads.append({"index": index, "source_upload_sha256": sha256_file(original),
                               "source_upload_bytes": original.stat().st_size,
                               "normalized_sha256": entry["source_sha256"],
                               "preprocessing": entry["preprocessing"]})
    timing = {"total_generation_seconds": time.monotonic() - started,
              "video_cli_seconds": 0,
              "reconstruction_cli_seconds": evaluation["reconstruction_resources"]["wall_seconds"],
              "export_validation_seconds": evaluation["export"]["export_and_validation_seconds"]}
    metadata = {
        "model": "lyra2_dmd", "mode": "multiview", "source_revision": evaluation["source_revision"],
        "seed": 42, "prompt": "", "requested_prompt": "", "trajectory": None,
        "source_upload_sha256": source_uploads[0]["source_upload_sha256"],
        "source_uploads": source_uploads, "model_reused": False, "cpu_resources": resources,
        "parameters": {"profile": "multiview_da3", "input_views": len(images), "reference_view_index": 0,
                       "resolution": [frames, *evaluation["input_mode"]["processed_resolution_hw"]],
                       "resolution_policy": spec["resolution_policy"], "dmd": False,
                       "denoising_steps": 0, "vipe": False, "preview_render_frames": frames,
                       "gs_down_ratio": spec["gs_down_ratio"],
                       "da3_process_res": evaluation["parameters"]["da3_process_res"],
                       "da3_processed_resolution_hw": evaluation["parameters"]["da3_processed_resolution_hw"]},
        "timing": timing, "memory": {"reconstruction": evaluation["reconstruction_resources"]},
        "scene": evaluation["export"]["scene"],
        "weights": json.loads((PROJECT_ROOT / "configs/lyra2-model-lock.json").read_text()),
        "software": metrics["runtime"]["software"], "dmd_executions": [],
        "preprocessing": preparation["images"][0]["preprocessing"], "assets": assets,
        "preview_source": "actual final PLY rendering; camera interpolation adds no input observations",
        "intermediate_results_retained": True,
        "camera": {"convention": "OpenGL C2W camera basis in the exported GS world",
                   "generation_input_c2w_exported": c2w.tolist(),
                   "generation_input_intrinsics_pixels": intrinsics.tolist(),
                   "reference_w2c": w2c.tolist(), "input_view_index": 0,
                   "intrinsics_provenance": "DA3 estimate in processed preview grid; uncalibrated",
                   "pose_provenance": "DA3 prediction from the supplied images",
                   "export_up": c2w[:3, 1].tolist(),
                   "export_up_provenance": "reference camera up; not physical gravity",
                   "metric_scale": None, "physical_world_up": None, "input_camera_calibration": None,
                   "generation_to_reconstruction_transform": None,
                   "reconstruction_to_export": evaluation["export"]["coordinate_system"]},
    }
    stage("validating")
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (job / "lyra-result.json").write_text(json.dumps(
        {"model": "lyra2_dmd", "mode": "multiview", "assets": assets, "metrics": timing}, indent=2) + "\n")
