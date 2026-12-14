"""Bound local multi-image reconstruction tests, independently of video generation."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from scripts.download_lyra2_models import check_storage
from scripts.export_lyra2_scene import export_scene
from scripts.lyra2_paths import allowed_output
from scripts.lyra2_resources import limit_lyra2_cpu
from scripts.prepare_lyra2_inputs import prepare_image
from scripts.run_lyra2 import (
    PROJECT_ROOT,
    da3_process_resolution,
    install_termination_handler,
    require_lyra2_environment,
    run_stage,
    verify_deployment,
    verify_reconstruction_grid,
    video_info,
)


def prepare_images(images: list[Path], output: Path, resolution_hw: list[int]) -> dict:
    if not 2 <= len(images) <= 16 or len({p.resolve() for p in images}) != len(images):
        raise ValueError("Provide 2 to 16 distinct image paths")
    for path in images:
        if not path.is_file():
            raise ValueError("Input image does not exist")
    if resolution_hw not in ([480, 704], [480, 832], [512, 512]):
        raise ValueError("Use a bounded reconstruction resolution")
    output.mkdir(parents=True, exist_ok=False)
    entries = []
    for index, path in enumerate(images):
        pixels, _, transform, _ = prepare_image(path, height=resolution_hw[0], width=resolution_hw[1])
        name = f"view_{index:03d}.png"
        pixels.save(output / name)
        entries.append({"source_file": path.name, "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "prepared_file": name, "preprocessing": transform})
    manifest = {"images": entries, "input_views": len(images), "resolution_hw": resolution_hw,
                "camera_extrinsics": None, "camera_intrinsics": None,
                "intrinsics_policy": "DA3 estimates cameras; prepare_image assumed FOV is not supplied"}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resolution", choices=["480,704", "480,832", "512,512"], default="480,704")
    parser.add_argument("--gs-down-ratio", type=int, choices=[2, 4], default=4)
    parser.add_argument("--api-job-root", type=Path, help="Trusted exclusive worker job only")
    args = parser.parse_args()
    require_lyra2_environment()
    resources = limit_lyra2_cpu()
    install_termination_handler()
    root = Path(os.environ["FLASHWORLD_DATA_ROOT"]).resolve()
    source = Path(os.environ["LYRA2_SOURCE"]).resolve()
    output = args.output.resolve()
    if not allowed_output(output, root, args.api_job_root, "lyra"):
        parser.error("Write evaluations under data-root assets/lyra2_validation")
    check_storage(root, 15 * 1024**3)
    verify_deployment(root, source)
    if subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True).strip():
        raise RuntimeError("Coordinate existing GPU compute processes before reconstruction")
    output.mkdir(parents=True, exist_ok=False)
    shape = [int(n) for n in args.resolution.split(",")]
    manifest = prepare_images(args.images, output / "inputs", shape)
    process_res = da3_process_resolution(shape, args.gs_down_ratio)
    grid = verify_reconstruction_grid(source, output / "inputs/view_000.png", process_res, args.gs_down_ratio)
    work = output / "work"
    work.mkdir()
    (work / "lyra_2").symlink_to(source / "lyra_2", target_is_directory=True)
    (work / "checkpoints").symlink_to(root / "models/lyra2/nvidia-lyra2/checkpoints", target_is_directory=True)
    locks = output / "deployment-locks"
    locks.mkdir()
    for name in ("lyra2-model-lock.json", "lyra2-aux-model-lock.json", "lyra2-torchhub-lock.json", "lyra2-extensions-lock.json"):
        shutil.copyfile(PROJECT_ROOT / "configs" / name, locks / name)
    started = time.monotonic()
    record = {"scope": "released Lyra DA3 checkpoint; direct images, not DMD generation",
              "reconstruction_completed": False, "cpu_resources": resources, "inputs": manifest,
              "parameters": {"gs_down_ratio": args.gs_down_ratio, "da3_process_res": process_res,
                             "da3_processed_resolution_hw": grid, "seed": 42},
              "source_revision": json.loads((PROJECT_ROOT / "configs/lyra2-model-lock.json").read_text())["source"]["revision"]}
    try:
        command = [sys.executable, str(PROJECT_ROOT / "scripts/lyra2_stage.py"), "--stage", "multiview",
                   "--metrics", str(output / "reconstruction_metrics.json"),
                   "--manifest", str(output / "inputs/manifest.json"), "--output-dir", str(output / "reconstruction"),
                   "--checkpoint", str(work / "checkpoints/recon/model.pt"),
                   "--process-res", str(process_res), "--gs-down-ratio", str(args.gs_down_ratio)]
        record["reconstruction_resources"] = run_stage(command, work, output / "reconstruction.log", 1800,
                                                       isolated_group=args.api_job_root is None)
        mode = json.loads((output / "reconstruction/input-mode.json").read_text())
        record["input_mode"] = mode
        record["gs_preview"] = video_info(output / "reconstruction/gs_trajectory.mp4", mode["render_frames"])
        record["export"] = export_scene(output / "reconstruction", output)
        record["reconstruction_completed"] = True
    finally:
        record["total_wall_seconds"] = time.monotonic() - started
        (output / "evaluation.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
