"""Measure first-frame relative depth with the locked, local MoGe v1 weights."""
import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from scripts.download_lyra2_models import PROJECT_ROOT, check_storage, verify_file
from scripts.lyra2_paths import allowed_output
from scripts.lyra2_resources import limit_lyra2_cpu
from scripts.prepare_lyra2_inputs import prepare_image
from scripts.run_lyra2 import require_lyra2_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--resolution", choices=["480,832", "480,704", "512,512"], default="480,832")
    parser.add_argument("--api-job-root", type=Path)
    args = parser.parse_args()
    require_lyra2_environment()
    cpu_resources = limit_lyra2_cpu()
    root = Path(os.environ["FLASHWORLD_DATA_ROOT"]).resolve()
    output = args.output.resolve()
    if not allowed_output(output, root, args.api_job_root, "lyra-depth"):
        parser.error("Write depth evidence under data-root assets/lyra2_validation")
    check_storage(root, 100 * 1024**2)
    if args.device == "cuda":
        active = subprocess.check_output([
            "nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True).strip()
        if active:
            raise RuntimeError("Coordinate existing GPU compute processes before depth inference")
    lock = json.loads((PROJECT_ROOT / "configs/lyra2-aux-model-lock.json").read_text())
    item = next(x for x in lock["weights"] if x["repo_id"] == "Ruicheng/moge-vitl")
    snapshot = (root / "cache/lyra2/huggingface/hub/models--Ruicheng--moge-vitl"
                / "snapshots" / item["revision"])
    weights = (snapshot / "model.pt").resolve()
    if not weights.is_relative_to(root / "cache/lyra2/huggingface/hub"):
        raise ValueError("Unexpected MoGe cache target")
    verify_file(weights, next(x for x in item["files"] if x["path"] == "model.pt"))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", XFORMERS_DISABLED="1")
    import torch
    from moge.model.v1 import MoGeModel

    height, width = [int(value) for value in args.resolution.split(",")]
    image, _, preprocessing, _ = prepare_image(args.image, width=width, height=height)
    pixels = np.asarray(image)
    output.mkdir(parents=True, exist_ok=False)
    image.save(output / "input.png")
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def synchronize():
        if args.device == "cuda":
            torch.cuda.synchronize()

    start = time.monotonic()
    model = MoGeModel.from_pretrained(str(weights)).to(args.device).eval()
    synchronize()
    load_seconds = time.monotonic() - start
    begin = time.monotonic()
    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        prediction = model.infer(torch.as_tensor(pixels.copy(), device=args.device).float().permute(2, 0, 1) / 255)
    synchronize()
    inference_seconds = time.monotonic() - begin
    depth = prediction["depth"].float().cpu().numpy()
    mask = prediction["mask"].bool().cpu().numpy()
    k = prediction["intrinsics"].float().cpu().numpy().copy()
    k[0] *= image.width
    k[1] *= image.height
    left, top, _, _ = preprocessing["padding_ltrb"]
    width, height = preprocessing["resized_size"]
    content = np.zeros_like(mask)
    content[top:top + height, left:left + width] = True
    valid = mask & content & np.isfinite(depth) & (depth > 0)
    if valid.sum() < 100:
        raise ValueError("Insufficient valid depth inside the original image content")
    quantiles = np.percentile(depth[valid], [5, 25, 50, 75, 95])
    np.savez_compressed(output / "depth.npz", depth=depth, valid=valid, intrinsics=k)
    report = {"scope": "real first-frame MoGe depth inference; not DMD video or Gaussian reconstruction",
              "cpu_resources": cpu_resources,
              "source_sha256": hashlib.sha256(args.image.read_bytes()).hexdigest(),
              "model_input_pixels_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
              "preprocessing": preprocessing, "model_revision": item["revision"],
              "depth_provenance": "estimated_moge", "nominal_depth": float(quantiles[2]),
              "depth_percentiles_5_25_50_75_95": quantiles.tolist(),
              "valid_content_pixels": int(valid.sum()), "intrinsics": k.tolist(),
              "intrinsics_provenance": "MoGe v1 estimated on the exact preprocessed model input",
              "metric_scale": None, "physical_world_up": None,
              "device": args.device, "load_seconds": load_seconds, "inference_seconds": inference_seconds,
              "peak_allocated_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else None,
              "peak_reserved_bytes": torch.cuda.max_memory_reserved() if args.device == "cuda" else None}
    (output / "depth.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
