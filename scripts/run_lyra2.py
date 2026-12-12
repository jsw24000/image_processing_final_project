"""Local DMD-to-GS evaluation through isolated, sequential official CLI stages."""
import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from scripts.download_lyra2_models import check_storage
from scripts.lyra2_paths import allowed_output
from scripts.lyra2_resources import limit_lyra2_cpu

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def da3_process_resolution(resolution_hw: list[int], gs_down_ratio: int = 4) -> int:
    # The reconstruction CLI defaults to the video's longest side, not 518.
    # These bounded choices also fit DA3's 14-pixel patches and GS grids.
    choices = {(512, 512): 504, (480, 704): 704,
               (480, 832): 784 if gs_down_ratio == 4 else 832}
    if gs_down_ratio not in {2, 4} or tuple(resolution_hw) not in choices:
        raise ValueError("Unsupported bounded reconstruction grid")
    return choices[tuple(resolution_hw)]


def verify_reconstruction_grid(source: Path, image: Path, process_res: int, down_ratio: int) -> list[int]:
    """Check the pinned upstream's actual image processor before expensive video generation."""
    sys.path.insert(0, str(source / "lyra_2/_src/inference/depth_anything_3/src"))
    from depth_anything_3.utils.io.input_processor import InputProcessor

    pixels, _, _ = InputProcessor()([str(image)], process_res=process_res,
                                   num_workers=1, sequential=True)
    shape = list(pixels.shape[-2:])
    if any(size % down_ratio for size in shape):
        raise ValueError(f"DA3 processed grid {shape} is incompatible with GS down-ratio {down_ratio}")
    return shape


def require_lyra2_environment():
    root = Path(os.environ.get("FLASHWORLD_DATA_ROOT", "/data/3dsm/image_processing_final_project"))
    expected = Path(os.environ.get("LYRA2_ENV", root / "envs/lyra2")).resolve()
    original = Path(os.environ.get("FLASHWORLD_ENV", root / "envs/flashworld")).resolve()
    if Path(sys.prefix).resolve() != expected or expected == original:
        raise RuntimeError("Use the separate Lyra interpreter; source scripts/lyra2_env.sh")


def install_termination_handler():
    def interrupted(signum, frame):
        raise InterruptedError(f"Evaluation owner received signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)


def verify_deployment(root: Path, source: Path):
    lock = json.loads((PROJECT_ROOT / "configs/lyra2-model-lock.json").read_text())
    checkout = source.parent
    actual = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if actual != lock["source"]["revision"]:
        raise RuntimeError("Unexpected Lyra source revision")
    if subprocess.check_output(["git", "-C", str(checkout), "status", "--porcelain"], text=True).strip():
        raise RuntimeError("Keep the official Lyra checkout clean")
    for name in ("lyra2-model-lock", "lyra2-aux-model-lock", "lyra2-torchhub-lock"):
        lock_bytes = (PROJECT_ROOT / f"configs/{name}.json").read_bytes()
        manifest_name = "manifest.json" if name == "lyra2-model-lock" else f"{name}-manifest.json"
        manifest = json.loads((root / "models/lyra2" / manifest_name).read_text())
        if manifest["lock_sha256"] != hashlib.sha256(lock_bytes).hexdigest():
            raise RuntimeError(f"Re-verify the completed download manifest for {name}")


def run_stage(command: list[str], work: Path, log: Path, timeout: float,
              isolated_group: bool = True) -> dict:
    import psutil
    from pynvml import (
        nvmlDeviceGetComputeRunningProcesses,
        nvmlDeviceGetHandleByIndex,
        nvmlInit,
        nvmlShutdown,
    )

    nvmlInit()
    device = nvmlDeviceGetHandleByIndex(0)
    start = time.monotonic()
    peak_rss, peak_gpu, samples = 0, 0, 0
    last_heartbeat = start
    process = None
    try:
        with log.open("w") as output:
            process = subprocess.Popen(command, cwd=work, stdout=output,
                                       stderr=subprocess.STDOUT, start_new_session=isolated_group)
            log.with_suffix(".command.json").write_text(json.dumps(
                {"argv": command, "cwd": str(work), "pid": process.pid}, indent=2) + "\n")
            monitored = psutil.Process(process.pid)
            while process.poll() is None:
                if time.monotonic() - start > timeout:
                    raise TimeoutError("Official Lyra stage exceeded the evaluation time limit")
                try:
                    tree = [monitored, *monitored.children(recursive=True)]
                    pids = {item.pid for item in tree}
                    rss = sum(item.memory_info().rss for item in tree if item.is_running())
                    gpu = sum(item.usedGpuMemory for item in nvmlDeviceGetComputeRunningProcesses(device)
                              if item.pid in pids and item.usedGpuMemory < 1024**4)
                    peak_rss, peak_gpu = max(peak_rss, rss), max(peak_gpu, gpu)
                    samples += 1
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
                now = time.monotonic()
                if now - last_heartbeat >= 15:
                    print(json.dumps({"event": "stage_running", "stage": log.stem,
                                      "elapsed_seconds": round(now - start, 1),
                                      "sampled_peak_gpu_bytes_so_far": peak_gpu}), flush=True)
                    last_heartbeat = now
                time.sleep(0.25)
            if process.returncode:
                raise RuntimeError(f"Official stage exited with code {process.returncode}; inspect its private log")
    finally:
        if process is not None:
            # start_new_session gives this owned CLI an exclusive process group.
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    if isolated_group:
                        os.killpg(process.pid, sig)
                    elif process.poll() is None:
                        process.send_signal(sig)
                except ProcessLookupError:
                    break
                if sig == signal.SIGTERM:
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        pass
            process.wait(timeout=5)
        nvmlShutdown()
        resources = {"wall_seconds": time.monotonic() - start,
                     "sampled_peak_tree_rss_bytes": peak_rss,
                     "sampled_peak_process_gpu_bytes": peak_gpu,
                     "sampling_seconds": 0.25, "samples": samples,
                     "exit_code": process.returncode if process is not None else None}
        # Preserve measured peaks even when a CLI fails or exceeds its timeout.
        log.with_suffix(".resources.json").write_text(json.dumps(resources, indent=2) + "\n")
    return resources


def video_info(path: Path, expected_frames: int) -> dict:
    import cv2

    capture = cv2.VideoCapture(str(path))
    count, shape = 0, None
    fps = capture.get(cv2.CAP_PROP_FPS)
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            count += 1
            if shape is None:
                shape = frame.shape[:2]
            if shape != frame.shape[:2]:
                raise ValueError("Video frame dimensions changed")
    finally:
        capture.release()
    if count != expected_frames or shape is None:
        raise ValueError(f"Video decoded {count} frames, expected {expected_frames}")
    return {"frames": count, "resolution_hw": list(shape), "fps": fps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--official-example", type=int, choices=[0, 1])
    inputs.add_argument("--inputs", type=Path, help="Prepared first_frame.png, trajectory.npz and captions.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=["all", "video", "reconstruction"], default="all")
    parser.add_argument("--frames", type=int, default=81)
    parser.add_argument("--gs-down-ratio", type=int, choices=[2, 4], default=2)
    parser.add_argument("--da3-max-frames", type=int, choices=[32, 64, 128], default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--offload", action="store_true")
    parser.add_argument("--api-job-root", type=Path)
    args = parser.parse_args()
    require_lyra2_environment()
    cpu_resources = limit_lyra2_cpu()
    install_termination_handler()
    if args.frames < 81 or (args.frames - 1) % 80:
        parser.error("Use frame counts of the form 1+80k")
    root = Path(os.environ.get("FLASHWORLD_DATA_ROOT", "/data/3dsm/image_processing_final_project")).resolve()
    source = Path(os.environ.get("LYRA2_SOURCE", PROJECT_ROOT / "third_party/lyra/Lyra-2")).resolve()
    output = args.output.expanduser().resolve()
    if not allowed_output(output, root, args.api_job_root, "lyra"):
        parser.error("Output must be in this project's data-root assets/lyra2_validation")
    check_storage(root, 15 * 1024**3)
    verify_deployment(root, source)
    # Avoid overlapping with another large model, including the project's idle worker.
    active = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True).strip()
    if active:
        raise RuntimeError("GPU compute processes exist; coordinate owned services before evaluation")
    input_dir = (source / "assets/custom_trajectory_examples" / f"example_{args.official_example}"
                 if args.official_example is not None else args.inputs.resolve())
    for name in ("first_frame.png", "trajectory.npz", "captions.json"):
        if not (input_dir / name).is_file():
            raise FileNotFoundError(f"Missing evaluation input: {name}")
    if args.stage != "reconstruction":
        output.mkdir(parents=True, exist_ok=False)
    pose_scale = 1.1 if args.official_example is not None else 1.0
    preparation = input_dir / "preparation.json"
    resolution_hw = [480, 832]
    if args.inputs and preparation.is_file():
        resolution_hw = list(reversed(json.loads(preparation.read_text())["preprocessing"]["output_size"]))
        if resolution_hw not in ([480, 832], [480, 704], [512, 512]):
            raise ValueError("Unsupported evaluation resolution")
    sources = list(input_dir.glob("source_image.*")) if args.inputs else []
    process_res = da3_process_resolution(resolution_hw, args.gs_down_ratio)
    processed_hw = verify_reconstruction_grid(source, input_dir / "first_frame.png",
                                             process_res, args.gs_down_ratio)
    if len(sources) > 1:
        raise ValueError("Ambiguous original source image in prepared inputs")
    source_image = sources[0] if sources else input_dir / "first_frame.png"
    request = {"frames": args.frames, "seed": args.seed, "offload": args.offload,
               "resolution_hw": resolution_hw,
               "pose_scale": pose_scale,
               "original_source_sha256": hashlib.sha256(source_image.read_bytes()).hexdigest(),
               "preparation_sha256": hashlib.sha256(preparation.read_bytes()).hexdigest() if preparation.is_file() else None,
               "official_example": args.official_example,
               "inputs": {name: hashlib.sha256((input_dir / name).read_bytes()).hexdigest()
                          for name in ("first_frame.png", "trajectory.npz", "captions.json")}}
    request_path = output / "request.json"
    if args.stage == "reconstruction":
        recorded_request = json.loads(request_path.read_text())
        recorded_request.setdefault("resolution_hw", [480, 832])
        if recorded_request != request:
            raise ValueError("Reconstruction must use the original recorded input/seed/frame settings")
        previous = output / "evaluation.json"
        if previous.exists() and json.loads(previous.read_text()).get("pipeline_completed"):
            raise ValueError("This evaluation already completed; preserve its measured results")
    else:
        request_path.write_text(json.dumps(request, indent=2) + "\n")
        shutil.copyfile(source_image, output / f"source_image{source_image.suffix}")
        shutil.copyfile(input_dir / "first_frame.png", output / "prepared_input.png")
        shutil.copyfile(input_dir / "trajectory.npz", output / "requested_trajectory.npz")
        shutil.copyfile(input_dir / "captions.json", output / "captions.json")
        if preparation.is_file():
            shutil.copyfile(preparation, output / "preparation.json")
        locks_dir = output / "deployment-locks"
        locks_dir.mkdir()
        for name in ("lyra2-model-lock.json", "lyra2-aux-model-lock.json",
                     "lyra2-torchhub-lock.json", "lyra2-extensions-lock.json"):
            shutil.copyfile(PROJECT_ROOT / "configs" / name, locks_dir / name)
        import cv2

        original = cv2.imread(str(input_dir / "first_frame.png"))
        if original is None:
            raise ValueError("Input image could not be decoded")
        actual_input = cv2.resize(original, tuple(reversed(resolution_hw)), interpolation=cv2.INTER_LINEAR)
        if not cv2.imwrite(str(output / "input.png"), actual_input):
            raise RuntimeError("Could not preserve the actual model input")
    work = output / "work"
    work.mkdir(exist_ok=True)
    for label, target in (("lyra_2", source / "lyra_2"),
                          ("checkpoints", root / "models/lyra2/nvidia-lyra2/checkpoints")):
        link = work / label
        if link.is_symlink():
            if link.resolve() != target.resolve():
                raise ValueError("Conflicting evaluation work directory symlink")
        elif link.exists():
            raise ValueError("Unexpected evaluation work directory entry")
        else:
            link.symlink_to(target, target_is_directory=True)
    started = time.monotonic()
    metadata = {"model": "lyra2_dmd", "pipeline_completed": False,
                "cpu_resources": cpu_resources,
                "source_revision": json.loads((PROJECT_ROOT / "configs/lyra2-model-lock.json").read_text())["source"]["revision"],
                "frames": args.frames, "seed": args.seed, "offload": args.offload, "pose_scale": pose_scale,
                "resolution_hw": resolution_hw,
                "reconstruction_parameters": {"gs_down_ratio": args.gs_down_ratio,
                                              "da3_max_frames": args.da3_max_frames,
                                              "da3_process_res": process_res,
                                              "da3_processed_resolution_hw": processed_hw},
                "official_example": args.official_example, "stages": {}}
    if args.stage == "reconstruction":
        metadata["reconstruction_resumed"] = True
        recorded_video = output / "video.resources.json"
        if recorded_video.exists():
            metadata["stages"]["video"] = json.loads(recorded_video.read_text())
        metadata["invocation_wall_excludes_retained_video"] = True

    def persist():
        metadata["total_wall_seconds_this_invocation"] = time.monotonic() - started
        (output / "evaluation.json").write_text(json.dumps(metadata, indent=2) + "\n")

    video = output / "generated/first_frame.mp4"
    try:
        persist()
        if args.stage != "reconstruction":
            command = [sys.executable, str(PROJECT_ROOT / "scripts/lyra2_stage.py"),
                       "--stage", "video", "--metrics", str(output / "video_metrics.json"),
                       "--input_image_path", str(input_dir / "first_frame.png"),
                       "--trajectory_path", str(input_dir / "trajectory.npz"),
                       "--captions_path", str(input_dir / "captions.json"),
                       "--experiment", "lyra2", "--checkpoint_dir", str(work / "checkpoints/model"),
                       "--num_frames", str(args.frames), "--seed", str(args.seed),
                       "--resolution", ",".join(str(value) for value in resolution_hw),
                       "--pose_scale", str(pose_scale), "--output_path", str(output / "generated"), "--use_dmd"]
            if args.offload:
                command += ["--offload", "--offload_when_prompt", "--offload_da3_diffusion"]
            metadata["stages"]["video"] = run_stage(command, work, output / "video.log", args.timeout,
                                                    isolated_group=args.api_job_root is None)
            persist()
        video_metrics = json.loads((output / "video_metrics.json").read_text())
        if not video_metrics["completed"] or not video_metrics["dmd_method_calls"]:
            raise RuntimeError("No completed real DMD video stage is recorded")
        metadata["video"] = video_info(video, args.frames)
        if metadata["video"]["resolution_hw"] != resolution_hw:
            raise ValueError("Generated video resolution differs from the recorded model input")
        if args.stage != "video":
            reconstruction = output / "reconstruction"
            command = [sys.executable, str(PROJECT_ROOT / "scripts/lyra2_stage.py"),
                       "--stage", "reconstruction", "--metrics", str(output / "reconstruction_metrics.json"),
                       "--input_video_path", str(video), "--output_dir", str(reconstruction),
                       "--da3_model_path_custom", str(work / "checkpoints/recon/model.pt"),
                       "--gs_down_ratio", str(args.gs_down_ratio),
                       "--da3_max_frames", str(args.da3_max_frames),
                       "--da3_process_res", str(process_res)]
            metadata["stages"]["reconstruction"] = run_stage(
                command, work, output / "reconstruction.log", args.timeout,
                isolated_group=args.api_job_root is None)
            persist()
            metadata["gs_render"] = video_info(reconstruction / "gs_trajectory.mp4", args.frames)
            if metadata["gs_render"]["resolution_hw"] != resolution_hw:
                raise ValueError("Final GS render resolution differs from the recorded model input")
            from scripts.export_lyra2_scene import export_scene

            begin = time.monotonic()
            exported = export_scene(reconstruction, output)
            metadata["scene"] = exported["scene"]
            metadata["coordinate_system"] = exported["coordinate_system"]
            metadata["standard_ply_to_spz_seconds"] = time.monotonic() - begin
            metadata["pipeline_completed"] = True
            metadata["preview_source"] = "reconstruction/gs_trajectory.mp4, rendered from final PLY"
    except BaseException as error:
        metadata["error_type"] = type(error).__name__
        raise
    finally:
        persist()
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
