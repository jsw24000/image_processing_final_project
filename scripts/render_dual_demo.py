"""Render retained paired GS with identical estimated-camera trajectories."""

import argparse
import fcntl
import gc
import json
import re
import subprocess
from pathlib import Path

from backend.services.asset_manager import sha256_file
from scripts.lyra2_resources import limit_lyra2_cpu


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--jobs", nargs="+", required=True)
    p.add_argument("--trajectory", choices=["recorded", "forward"], default="recorded")
    args = p.parse_args()
    args.root = args.root.resolve()
    if not args.output.resolve().is_relative_to(args.root / "assets/lyra2_validation"):
        p.error("Use the dedicated data-disk validation directory")
    if any(not re.fullmatch(r"[0-9a-f]{32}", job) for job in args.jobs):
        p.error("Use canonical existing job identifiers")
    from scripts.download_lyra2_models import check_storage

    check_storage(args.root, 1024**3)
    lock = (args.root / "api.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    ).strip():
        raise RuntimeError("Coordinate existing GPU compute before rendering")
    resources = limit_lyra2_cpu()
    import numpy as np
    import torch
    from gsplat import rasterization
    from PIL import Image
    from scipy.spatial.transform import Rotation, Slerp

    from scripts.render_lyra2_comparison import load_cloud

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    results, fps, frames = [], 24, 241
    for job in args.jobs:
        folder = args.root / "jobs" / job
        source = folder / "output"
        manifest = json.loads((source / "dual-appearance.json").read_text())
        metadata = json.loads((source / "metadata.json").read_text())
        for name, record in manifest["files"].items():
            assert sha256_file(source / name) == record["sha256"]
        height, width = metadata["parameters"]["resolution"][1:]
        width, height = round(width * 1.5), round(height * 1.5)
        cameras = folder / "lyra/scene_cameras.npz"
        with np.load(cameras, allow_pickle=False) as z:
            poses, ks = z["w2c_render"].copy(), z["intrinsics_vipe"].copy()
        times = np.linspace(0, len(poses) - 1, frames)
        c2w = np.linalg.inv(poses)
        interp = np.repeat(np.eye(4)[None], frames, axis=0)
        interp[:, :3, :3] = Slerp(np.arange(len(poses)), Rotation.from_matrix(c2w[:, :3, :3]))(
            times
        ).as_matrix()
        for axis in range(3):
            interp[:, axis, 3] = np.interp(times, np.arange(len(poses)), c2w[:, axis, 3])
        interp = np.linalg.inv(interp).astype(np.float32)
        intrinsics = np.stack(
            [
                np.array(
                    [
                        [np.interp(t, np.arange(len(poses)), ks[:, i, j]) for j in range(3)]
                        for i in range(3)
                    ]
                )
                for t in times
            ]
        ).astype(np.float32)
        intrinsics[:, :2] *= 1.5
        cloud, other = load_cloud(source / "scene.spz"), load_cloud(source / "painting.spz")
        for key in ("means", "scales", "quats", "opacities"):
            assert torch.equal(cloud[key], other[key]), key
        photo_colors, painting_colors = cloud["colors"], other["colors"]
        del other
        forward_distance = None
        if args.trajectory == "forward":
            # Expected depth is measured in the exported GS coordinate frame.
            # A conservative fraction of near-central depth avoids an arbitrary
            # metric distance; this is not collision-checked navigation.
            with torch.inference_mode():
                initial, alpha, _ = rasterization(
                    **cloud,
                    viewmats=torch.tensor(poses[:1], dtype=torch.float32, device="cuda"),
                    Ks=torch.tensor(intrinsics[:1], device="cuda"),
                    width=width,
                    height=height,
                    render_mode="RGB+ED",
                    packed=False,
                )
            depth = initial[0, ..., 3].cpu().numpy()
            valid = (alpha[0, ..., 0].cpu().numpy() > 0.95) & np.isfinite(depth) & (depth > 0)
            central = np.zeros_like(valid)
            central[height // 4 : height * 3 // 4, width // 4 : width * 3 // 4] = True
            valid &= central
            if valid.sum() < 100:
                raise ValueError("Insufficient reliable center depth for a forward demo")
            forward_distance = 0.2 * float(np.percentile(depth[valid], 25))
            progress = np.linspace(0, 1, frames)
            progress = progress * progress * (3 - 2 * progress)
            forward_c2w = np.repeat(c2w[:1], frames, axis=0)
            direction = c2w[0, :3, 2] / np.linalg.norm(c2w[0, :3, 2])
            forward_c2w[:, :3, 3] += progress[:, None] * forward_distance * direction
            interp = np.linalg.inv(forward_c2w).astype(np.float32)
            intrinsics = np.repeat(
                (ks[:1] * np.array([[1.5] * 3, [1.5] * 3, [1.0] * 3])), frames, axis=0
            ).astype(np.float32)
            times = np.zeros(frames)
            del initial, alpha
        dest = args.output / job[:8]
        dest.mkdir()
        np.savez(
            dest / "demo-cameras.npz",
            w2c=interp,
            intrinsics=intrinsics,
            original_camera_times=times,
        )

        def encoder(name, w, h):
            return subprocess.Popen(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-nostdin",
                    "-n",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    f"{w}x{h}",
                    "-r",
                    str(fps),
                    "-i",
                    "pipe:0",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "18",
                    "-threads",
                    "1",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(dest / name),
                ],
                stdin=subprocess.PIPE,
            )

        photo, paint, side = (
            encoder("photo.mp4", width, height),
            encoder("painting.mp4", width, height),
            encoder("side-by-side.mp4", width * 2, height),
        )
        encoders = [photo, paint, side]
        try:
            for index in range(frames):
                images = []
                for colors, output in ((photo_colors, photo), (painting_colors, paint)):
                    with torch.inference_mode():
                        image, _, _ = rasterization(
                            **{**cloud, "colors": colors},
                            viewmats=torch.tensor(interp[index : index + 1], device="cuda"),
                            Ks=torch.tensor(intrinsics[index : index + 1], device="cuda"),
                            width=width,
                            height=height,
                            backgrounds=torch.ones(1, 3, device="cuda"),
                            packed=False,
                        )
                    pixels = image[0].clamp(0, 1).mul(255).round().byte().cpu().numpy()
                    output.stdin.write(pixels.tobytes())
                    images.append(Image.fromarray(pixels))
                canvas = Image.new("RGB", (width * 2, height))
                canvas.paste(images[0], (0, 0))
                canvas.paste(images[1], (width, 0))
                side.stdin.write(np.asarray(canvas).tobytes())
                if index in (0, frames // 2, frames - 1):
                    canvas.save(dest / f"check-{index:03d}.jpg")
                if index % 80 == 0:
                    print(json.dumps({"job": job, "frame": index, "frames": frames}), flush=True)
            for proc in encoders:
                proc.stdin.close()
                assert proc.wait(timeout=60) == 0
        finally:
            for proc in encoders:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-n",
                "-threads",
                "1",
                "-i",
                str(dest / "photo.mp4"),
                "-threads",
                "1",
                "-i",
                str(dest / "painting.mp4"),
                "-filter_complex_threads",
                "1",
                "-filter_complex",
                "[0:v]setpts=PTS-STARTPTS[a];[1:v]reverse,setpts=PTS-STARTPTS[b];[a][b]concat=n=2:v=1:a=0[v]",
                "-map",
                "[v]",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "18",
                "-threads",
                "1",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(dest / "roundtrip.mp4"),
            ],
            check=True,
        )
        videos = {}
        for name in ("photo.mp4", "painting.mp4", "side-by-side.mp4", "roundtrip.mp4"):
            path = dest / name
            probe = json.loads(
                subprocess.check_output(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-select_streams",
                        "v:0",
                        "-show_entries",
                        "stream=width,height,nb_frames,r_frame_rate,duration",
                        "-of",
                        "json",
                        str(path),
                    ],
                    text=True,
                )
            )["streams"][0]
            assert int(probe["nb_frames"]) == frames * (2 if name == "roundtrip.mp4" else 1)
            subprocess.run(
                ["ffmpeg", "-v", "error", "-threads", "1", "-i", str(path), "-f", "null", "-"],
                check=True,
            )
            videos[name] = {**probe, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
        record = {
            "job": job,
            "source_job": manifest["source_job_id"],
            "gamma": manifest["gamma"],
            "gaussian_count": manifest["gaussian_count"],
            "parameters": metadata["parameters"],
            "camera_source": (
                "initial reconstructed GS camera, fixed orientation, forward translation"
                if args.trajectory == "forward"
                else "interpolated reconstructed GS cameras"
            ),
            "demo_trajectory": args.trajectory,
            "forward_distance_export_units": forward_distance,
            "forward_distance_policy": "0.2 times initial reliable central expected-depth p25; not collision checked",
            "side_by_side": "photo left, painting right; no margins or text",
            "camera_sha256": sha256_file(cameras),
            "cpu_resources": resources,
            "render_resolution_wh": [width, height],
            "fps": fps,
            "roundtrip": "photo forward; hard style switch at same endpoint; painting reverse",
            "videos": videos,
        }
        (dest / "manifest.json").write_text(json.dumps(record, indent=2) + "\n")
        results.append(record)
        (args.output / "manifest.json").write_text(json.dumps(results, indent=2) + "\n")
        del cloud, photo_colors, painting_colors
        gc.collect()
        torch.cuda.empty_cache()
        print(json.dumps({"job": job, "completed": True}), flush=True)


if __name__ == "__main__":
    main()
