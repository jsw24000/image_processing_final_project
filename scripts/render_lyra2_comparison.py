"""Render existing standard PLY/SPZ assets at matched depth-relative viewpoints."""
import argparse
import gc
import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np

from backend.services.asset_manager import sha256_file, validate_scene
from scripts.download_lyra2_models import check_storage
from scripts.lyra2_resources import limit_lyra2_cpu
from scripts.run_lyra2 import require_lyra2_environment


def load_cloud(path, device="cuda"):
    import spz
    import torch

    cloud = (spz.load_splat_from_ply(str(path), spz.UnpackOptions()) if path.suffix == ".ply"
             else spz.load_spz(str(path), spz.UnpackOptions()))
    count, degree = cloud.num_points, cloud.sh_degree
    if count <= 0 or degree not in range(4):
        raise ValueError("Invalid standard Gaussian cloud")

    def tensor(field, *shape):
        return torch.as_tensor(np.asarray(getattr(cloud, field), dtype=np.float32).reshape(shape), device=device)

    result = {"means": tensor("positions", count, 3),
              "scales": tensor("scales", count, 3).exp(),
              "quats": tensor("rotations", count, 4).roll(1, dims=-1),
              "opacities": tensor("alphas", count).sigmoid(),
              "colors": torch.cat([tensor("colors", count, 1, 3),
                                    tensor("sh", count, (degree + 1)**2 - 1, 3)], dim=1),
              "sh_degree": degree}
    if any(not torch.isfinite(value).all() for value in result.values() if torch.is_tensor(value)):
        raise ValueError("Nonfinite activated Gaussian parameters")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-dir", type=Path, required=True)
    camera = parser.add_mutually_exclusive_group(required=True)
    camera.add_argument("--flashworld-metadata", type=Path)
    camera.add_argument("--lyra-cameras", type=Path)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--horizontal-fov", type=float,
                        help="Optional common render FOV for cross-model comparisons; not camera calibration")
    parser.add_argument("--extended-views", action="store_true",
                        help="Also inspect 0.30D lateral, 0.50D forward and translated 25 degree side views")
    parser.add_argument("--coverage-views", action="store_true",
                        help="Also inspect a 90-degree side orbit, 180-degree rear orbit and forward lookback")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require_lyra2_environment()
    cpu_resources = limit_lyra2_cpu()
    if args.horizontal_fov is not None and not 10 <= args.horizontal_fov <= 140:
        parser.error("Use a finite horizontal render FOV between 10 and 140 degrees")
    root = Path(os.environ["FLASHWORLD_DATA_ROOT"]).resolve()
    output = args.output.resolve()
    if not output.is_relative_to(root / "assets/lyra2_validation"):
        parser.error("Write comparison evidence under data-root assets/lyra2_validation")
    check_storage(root, 1024**3)
    if subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                "--format=csv,noheader,nounits"], text=True).strip():
        raise RuntimeError("Coordinate existing GPU compute processes before standalone rendering")
    validation = validate_scene(args.scene_dir / "scene.ply", args.scene_dir / "scene.spz")
    if args.flashworld_metadata:
        metadata = json.loads(args.flashworld_metadata.read_text())
        camera = metadata["camera"]
        native_height, native_width = metadata["parameters"]["resolution"][1:]
        # Change only the camera basis, preserving exported GS world coordinates.
        c2w = np.asarray(camera["generation_input_c2w_exported"]) @ np.diag([1, -1, -1, 1])
        k = np.asarray(camera["generation_input_intrinsics_pixels"])
        camera_path = args.flashworld_metadata
        camera_source = "FlashWorld exported OpenGL C2W converted to OpenCV camera basis"
        reference_path = args.scene_dir / "view_input.png"
    else:
        import cv2

        reference_path = args.lyra_cameras.parent / "gs_trajectory.mp4"
        if not reference_path.exists():
            reference_path = args.lyra_cameras.parent / "reconstruction/gs_trajectory.mp4"
        video = cv2.VideoCapture(str(reference_path))
        native_width, native_height = int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        video.release()
        if min(native_width, native_height) <= 0:
            raise ValueError("The reconstruction's actual GS preview resolution is required")
        with np.load(args.lyra_cameras, allow_pickle=False) as cameras:
            pose = cameras["w2c_render"][0]
            if pose.shape == (3, 4):
                pose = np.vstack([pose, [0, 0, 0, 1]])
            c2w = np.linalg.inv(pose)
            k = cameras["intrinsics_vipe" if "intrinsics_vipe" in cameras else "intrinsics_render"][0]
            source_to_export_scale = float(cameras["source_to_export_scale"]) if "source_to_export_scale" in cameras else 1.
        coordinate_report = args.scene_dir / "coordinate_system.json"
        if coordinate_report.exists():
            exported_scale = json.loads(coordinate_report.read_text())["source_to_export_uniform_scale"]
            if not math.isclose(source_to_export_scale, exported_scale):
                raise ValueError("Use scene_cameras.npz from the same exported coordinate frame as scene.ply")
        camera_path = args.lyra_cameras
        camera_source = ("Actual reconstruction w2c_render[0], distinct from generation conditions; "
                         f"source-to-export uniform world scale {source_to_export_scale}")
    if args.horizontal_fov is None and (args.width, args.height) != (native_width, native_height):
        parser.error("Use the native camera resolution, or explicitly choose a common --horizontal-fov")
    source_intrinsics = k.copy()
    if args.horizontal_fov is not None:
        focal = args.width / (2 * math.tan(math.radians(args.horizontal_fov) / 2))
        k = np.array([[focal, 0, args.width / 2], [0, focal, args.height / 2], [0, 0, 1.]])
    import torch
    from gsplat import rasterization
    from PIL import Image

    output.mkdir(parents=True, exist_ok=False)
    poses, rendered_ply, measured = {}, {}, {}
    reference_consistency = None
    depth_scale = None
    for extension in ["ply", "spz"]:
        cloud = load_cloud(args.scene_dir / f"scene.{extension}")

        def render(pose):
            with torch.no_grad():
                image, alpha, _ = rasterization(
                    **cloud, viewmats=torch.as_tensor(np.linalg.inv(pose)[None], device="cuda", dtype=torch.float32),
                    Ks=torch.as_tensor(k[None], device="cuda", dtype=torch.float32),
                    width=args.width, height=args.height, render_mode="RGB+ED",
                    backgrounds=torch.ones(1, 3, device="cuda"), packed=False)
            if not torch.isfinite(image).all() or not torch.isfinite(alpha).all():
                raise ValueError("Nonfinite Gaussian render")
            return image[0].cpu().numpy(), alpha[0, ..., 0].cpu().numpy()

        initial, alpha = render(c2w)
        if extension == "ply" and args.horizontal_fov is None and reference_path.exists():
            if reference_path.suffix == ".mp4":
                capture = cv2.VideoCapture(str(reference_path))
                ok, pixels = capture.read()
                capture.release()
                if not ok:
                    raise ValueError("Cannot decode the independent reference GS render")
                reference = cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)
            else:
                with Image.open(reference_path) as pixels:
                    reference = np.asarray(pixels.convert("RGB"))
            if reference.shape != initial[..., :3].shape:
                raise ValueError("Native reference render dimensions disagree")
            Image.fromarray(reference).save(output / "reference-render.png")
            mask = alpha > .99
            if not mask.any():
                raise ValueError("No opaque pixels available for render consistency validation")
            error = initial[..., :3].clip(0, 1)[mask] - reference[mask] / 255.
            reference_consistency = {
                "scope": "same native camera; opaque pixels; renderer consistency, not geometric ground truth",
                "source": reference_path.name, "pixels": int(mask.sum()),
                "rgb_mae": float(np.abs(error).mean()),
                "rgb_psnr_db": -10 * math.log10(max(float(np.mean(error**2)), 1e-12))}
        if depth_scale is None:
            valid = (alpha > 0.5) & (initial[..., 3] > 0)
            if valid.sum() < 100:
                raise ValueError("Initial camera has insufficient visible Gaussian coverage")
            depth_scale = float(np.median(initial[..., 3][valid]))
            # All translations below are fractions of this scene's rendered median depth.
            offsets = {"input": (0, 0, 0), "left": (-.15, 0, 0), "right": (.15, 0, 0),
                       "forward": (0, .25, 0), "backward": (0, -.10, 0), "combined": (.15, .20, -10)}
            if args.extended_views:
                offsets.update(wide_left=(-.30, 0, 0), wide_right=(.30, 0, 0),
                               deep_forward=(0, .50, 0), side_left=(-.35, .10, 25),
                               side_right=(.35, .10, -25))
            if args.coverage_views:
                # These probes orbit a rendered-depth point, not a semantic object.
                # They may be outside observed/collision-free space; no ground truth is implied.
                offsets.update(orbit_side=(1., 1., -90), orbit_rear=(0, 2., 180),
                               lookback=(0, .6, 180))
            for name, (x, z, yaw_degrees) in offsets.items():
                yaw = math.radians(yaw_degrees)
                relative = np.array([[math.cos(yaw), 0, math.sin(yaw), x * depth_scale],
                                     [0, 1, 0, 0], [-math.sin(yaw), 0, math.cos(yaw), z * depth_scale],
                                     [0, 0, 0, 1]])
                poses[name] = c2w @ relative
        for name, pose in poses.items():
            image, alpha = (initial, alpha) if name == "input" else render(pose)
            rgb = image[..., :3].clip(0, 1)
            Image.fromarray((rgb * 255).round().astype(np.uint8)).save(output / f"{extension}-{name}.png")
            Image.fromarray((alpha.clip(0, 1) * 255).round().astype(np.uint8)).save(output / f"{extension}-{name}-alpha.png")
            measured[f"{extension}-{name}"] = {"alpha_below_half_fraction": float((alpha < .5).mean())}
            if extension == "ply":
                rendered_ply[name] = rgb
            else:
                error = rgb - rendered_ply[name]
                mse = float(np.mean(error**2))
                measured[f"{extension}-{name}"].update(
                    ply_spz_rgb_mae=float(np.abs(error).mean()),
                    ply_spz_rgb_psnr_db=-10 * math.log10(max(mse, 1e-12)))
        cloud.clear()
        gc.collect()
        torch.cuda.empty_cache()
    c2ws = np.stack(list(poses.values()))
    np.savez(output / "free_view_cameras.npz", c2w=c2ws, w2c=np.linalg.inv(c2ws), intrinsics=k,
             labels=np.asarray(list(poses)))
    report = {"scope": "actual existing PLY/SPZ free-view rendering; no new model generation",
              "cpu_resources": cpu_resources,
              "scene": validation, "camera_source": camera_source,
              "camera_file_sha256": sha256_file(camera_path),
              "convention": "OpenCV axes +X right, +Y down, +Z forward; NPZ stores explicit c2w and w2c",
              "source_intrinsics": source_intrinsics.tolist(), "render_intrinsics": k.tolist(),
              "source_resolution_wh": [native_width, native_height],
              "common_render_horizontal_fov_degrees": args.horizontal_fov,
              "extended_view_checks": args.extended_views,
              "coverage_view_checks": args.coverage_views,
              "resolution_wh": [args.width, args.height], "background": "white",
              "median_rendered_depth": depth_scale, "metric_scale": None,
              "native_reference_render_consistency": reference_consistency,
              "views": measured, "limitation": "coverage is not a geometric correctness metric; no ground truth"}
    (output / "rendering.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
