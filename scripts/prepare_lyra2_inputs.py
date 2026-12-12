"""Prepare transparent, depth-relative Lyra evaluation inputs on the data disk."""
import argparse
import hashlib
import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from backend.services.asset_manager import sha256_file
from scripts.download_lyra2_models import check_storage
from scripts.lyra2_paths import allowed_output


def build_trajectory(preset: str, frames: int, depth_scale: float, intrinsics: np.ndarray,
                     orbit_degrees: float = 15):
    if frames < 81 or (frames - 1) % 80:
        raise ValueError("Lyra frame count must have the form 1 + 80k, k >= 1")
    if not math.isfinite(depth_scale) or depth_scale <= 0:
        raise ValueError("A finite positive nominal scene depth is required")
    if preset not in {"landscape", "lateral", "forward", "orbit", "lookback"}:
        raise ValueError("Unknown bounded trajectory preset")
    if orbit_degrees not in {15, 30, 60, 90, 180}:
        raise ValueError("Use a bounded 15, 30, 60, 90 or 180 degree evaluation orbit")
    t = np.linspace(0, 1, frames, dtype=np.float64)
    progress = t * t * (3 - 2 * t)
    x, z, yaw = np.zeros(frames), np.zeros(frames), np.zeros(frames)
    if preset == "lateral":
        x = 0.25 * depth_scale * progress
    elif preset == "forward":
        z = 0.30 * depth_scale * progress
    elif preset == "landscape":
        x = 0.25 * depth_scale * np.sin(math.pi * progress / 2)
        z = 0.30 * depth_scale * progress
        yaw = -math.radians(12) * progress
    elif preset == "lookback":
        # Follow a bounded central corridor, rather than orbiting an assumed object.
        # This is a generative camera condition, not collision-checked navigation.
        z = 0.6 * depth_scale * progress
        yaw = -math.pi * progress
    else:
        angle = math.radians(orbit_degrees) * progress
        x, z, yaw = depth_scale * np.sin(angle), depth_scale * (1 - np.cos(angle)), -angle
    c2w = np.repeat(np.eye(4)[None], frames, axis=0)
    c2w[:, 0, 0], c2w[:, 0, 2] = np.cos(yaw), np.sin(yaw)
    c2w[:, 2, 0], c2w[:, 2, 2] = -np.sin(yaw), np.cos(yaw)
    c2w[:, 0, 3], c2w[:, 2, 3] = x, z
    return (np.linalg.inv(c2w).astype(np.float32),
            np.repeat(np.asarray(intrinsics, dtype=np.float32)[None], frames, axis=0))


def prepare_image(path: Path, width: int = 832, height: int = 480, source_hfov: float = 70):
    """Contain plus replicated edges: no center crop or hidden aspect distortion."""
    with Image.open(path) as original:
        if original.format not in {"PNG", "JPEG"}:
            raise ValueError("Use an actual PNG or JPEG input")
        encoding = original.format
        raw_size = list(original.size)
        image = ImageOps.exif_transpose(original).convert("RGB")
    source_w, source_h = image.size
    scale = min(width / source_w, height / source_h)
    resized_w = min(width, max(1, round(source_w * scale)))
    resized_h = min(height, max(1, round(source_h * scale)))
    resized = image.resize((resized_w, resized_h), Image.Resampling.LANCZOS)
    left, top = (width - resized_w) // 2, (height - resized_h) // 2
    right, bottom = width - resized_w - left, height - resized_h - top
    pixels = np.pad(np.asarray(resized), ((top, bottom), (left, right), (0, 0)), mode="edge")
    focal = source_w / (2 * math.tan(math.radians(source_hfov) / 2))
    source_k = np.array([[focal, 0, source_w / 2], [0, focal, source_h / 2], [0, 0, 1.]])
    resize_and_pad = np.array([[resized_w / source_w, 0, left],
                               [0, resized_h / source_h, top], [0, 0, 1.]])
    k = resize_and_pad @ source_k
    metadata = {"source_size_before_exif": raw_size, "source_size": [source_w, source_h],
                "output_size": [width, height], "resized_size": [resized_w, resized_h],
                "crop_xyxy": [0, 0, source_w, source_h],
                "padding_ltrb": [left, top, right, bottom], "padding_mode": "edge",
                "source_to_model_pixels": resize_and_pad.tolist(),
                "assumed_source_horizontal_fov_degrees": source_hfov,
                "intrinsics_provenance": "assumed source FOV transformed through resize/padding",
                "source_camera_calibration": None,
                "limitation": "replicated edge bands preserve composition but may affect generated geometry"}
    return Image.fromarray(pixels), k, metadata, encoding


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--trajectory", choices=["landscape", "lateral", "forward", "orbit", "lookback"],
                        default="landscape")
    parser.add_argument("--frames", type=int, default=81)
    parser.add_argument("--api-job-root", type=Path)
    parser.add_argument("--resolution", choices=["480,832", "480,704", "512,512"], default="480,832")
    parser.add_argument("--orbit-degrees", type=int, choices=[15, 30, 60, 90, 180], default=15)
    depth = parser.add_mutually_exclusive_group(required=True)
    depth.add_argument("--depth-scale", type=float,
                       help="Manually chosen nominal depth, not a metric measurement")
    depth.add_argument("--depth-report", type=Path, help="Actual estimate_lyra2_depth.py depth.json")
    parser.add_argument("--prompt", default="A static landscape with consistent terrain, vegetation and lighting.")
    args = parser.parse_args()
    root = Path(os.environ.get("FLASHWORLD_DATA_ROOT", "/data/3dsm/image_processing_final_project")).resolve()
    output = args.output.expanduser().resolve()
    if not allowed_output(output, root, args.api_job_root, "lyra-inputs"):
        parser.error("Evaluation inputs must be under the project's data-root assets/lyra2_validation")
    check_storage(root, 100 * 1024**2)
    height, width = [int(value) for value in args.resolution.split(",")]
    image, k, preprocessing, encoding = prepare_image(args.image, width=width, height=height)
    nominal_depth, depth_source = args.depth_scale, "manual"
    if args.depth_report:
        measured = json.loads(args.depth_report.read_text())
        if (measured["source_sha256"] != sha256_file(args.image)
                or measured["model_input_pixels_sha256"] != hashlib.sha256(np.asarray(image).tobytes()).hexdigest()
                or measured["preprocessing"] != preprocessing):
            raise ValueError("Depth evidence does not match this exact source and model input")
        nominal_depth, depth_source = measured["nominal_depth"], measured["depth_provenance"]
        k = np.asarray(measured["intrinsics"], dtype=np.float32)
        if k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
            raise ValueError("Invalid estimated camera intrinsics")
        preprocessing["intrinsics_provenance"] = measured["intrinsics_provenance"]
    w2c, ks = build_trajectory(args.trajectory, args.frames, nominal_depth, k, args.orbit_degrees)
    output.mkdir(parents=True, exist_ok=False)
    extension = "png" if encoding == "PNG" else "jpg"
    shutil.copyfile(args.image, output / f"source_image.{extension}")
    image.save(output / "first_frame.png")
    np.savez(output / "trajectory.npz", w2c=w2c, intrinsics=ks,
             image_height=height, image_width=width)
    captions = {str(index): args.prompt for index in [0, *range(81, args.frames, 80)]}
    (output / "captions.json").write_text(json.dumps(captions, indent=2) + "\n")
    metadata = {"scope": "prepared evaluation inputs; no inference has been executed",
                "source_sha256": sha256_file(args.image), "preprocessing": preprocessing,
                "trajectory": args.trajectory, "frames": args.frames,
                "orbit_degrees": args.orbit_degrees if args.trajectory == "orbit" else None,
                "lookback_degrees": 180 if args.trajectory == "lookback" else None,
                "lookback_forward_depth_fraction": 0.6 if args.trajectory == "lookback" else None,
                "convention": "OpenCV W2C; +X right, +Y down, +Z forward; first pose identity",
                "nominal_depth": nominal_depth, "depth_provenance": depth_source,
                "depth_report_sha256": sha256_file(args.depth_report) if args.depth_report else None,
                "pose_scale": 1.0, "metric_scale": None, "physical_world_up": None,
                "generation_to_reconstruction_transform": None,
                "reconstruction_cameras": None}
    (output / "preparation.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("Prepared evaluation inputs only:", output)


if __name__ == "__main__":
    main()
