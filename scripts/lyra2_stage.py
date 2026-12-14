"""Offline official CLI execution with component timings; no upstream edits."""
import argparse
import ctypes
import functools
import importlib
import json
import os
import runpy
import signal
import socket
import sys
import time
from importlib.metadata import version
from pathlib import Path

from scripts.lyra2_resources import limit_lyra2_cpu
from scripts.run_lyra2 import require_lyra2_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["video", "reconstruction", "multiview"], required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    args, official_args = parser.parse_known_args()
    require_lyra2_environment()
    cpu_resources = limit_lyra2_cpu()
    parent = os.getppid()
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)
    if parent == 1 or os.getppid() != parent:
        raise RuntimeError("Stage owner exited before startup")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled")
    for name in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        os.environ.pop(name, None)
    os.environ.update(NO_PROXY="*", no_proxy="*")
    for name in ("FLASHWORLD_API_KEY", "IMAGE_API_KEY", "IMAGE_API_BASE_URL", "IMAGE_MODEL"):
        os.environ.pop(name, None)
    original_connect = socket.socket.connect

    def offline_connect(sock, address):
        if sock.family in {socket.AF_INET, socket.AF_INET6}:
            if address[0] not in {"127.0.0.1", "::1", "localhost", "0.0.0.0", "::"}:
                raise RuntimeError("Offline inference attempted an external network connection")
        return original_connect(sock, address)

    socket.socket.connect = offline_connect
    import torch

    torch.set_num_threads(cpu_resources["library_threads"])
    torch.set_num_interop_threads(1)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    metrics = {"stage": args.stage, "components": [], "loaded_loras": [],
               "dmd_method_calls": 0, "dmd_executions": [], "completed": False,
               "runtime": {"python": sys.version, "cuda": torch.version.cuda,
                           "cpu_resources": cpu_resources,
                           "gpu": torch.cuda.get_device_name(),
                           "capability": list(torch.cuda.get_device_capability()),
                           "software": {name: version(name) for name in (
                               "torch", "torchvision", "transformer-engine", "flash-attn",
                               "gsplat", "vipe", "depth-anything-3", "spz")}}}

    def timed(label, function):
        @functools.wraps(function)
        def operation(*call_args, **kwargs):
            torch.cuda.synchronize()
            begin = time.monotonic()
            record = {"name": label, "start_seconds": begin - start, "completed": False}
            metrics["components"].append(record)
            stages = {"checkpoint_model_loading": "loading_model", "da3_model_loading": "loading_model",
                      "dmd_sampling": "video_generation", "vipe_pose_estimation": "pose_estimation",
                      "da3_gaussian_reconstruction": "gaussian_reconstruction",
                      "gaussian_ply_export": "exporting", "final_ply_gaussian_rendering": "validating"}
            if label in stages and os.environ.get("LYRA2_PROGRESS_FILE"):
                path = Path(os.environ["LYRA2_PROGRESS_FILE"])
                temporary = path.with_suffix(".tmp")
                temporary.write_text(json.dumps({"stage": stages[label]}) + "\n")
                temporary.replace(path)
            try:
                result = function(*call_args, **kwargs)
                torch.cuda.synchronize()
                record["completed"] = True
                return result
            finally:
                record["seconds"] = time.monotonic() - begin
        return operation

    try:
        if args.stage == "video":
            loader = importlib.import_module("lyra_2._src.utils.model_loader")
            original_load = loader.load_model_from_checkpoint

            @functools.wraps(original_load)
            def load(*call_args, **kwargs):
                model, config = timed("checkpoint_model_loading", original_load)(*call_args, **kwargs)
                original_lora = model.load_lora_weights

                def lora(path, *lora_args, **lora_kwargs):
                    result = timed("lora_loading", original_lora)(path, *lora_args, **lora_kwargs)
                    metrics["loaded_loras"].append(Path(path).name)
                    return result

                model.load_lora_weights = lora
                original_dmd = model.inference_dmd

                def dmd(*dmd_args, **dmd_kwargs):
                    metrics["dmd_method_calls"] += 1
                    observed = []
                    original_denoise = model.denoise

                    def denoise(*denoise_args, **denoise_kwargs):
                        step = denoise_args[1] if len(denoise_args) > 1 else denoise_kwargs["timestep"]
                        # Keep tiny detached device tensors; avoid synchronizing
                        # each diffusion step merely to collect instrumentation.
                        observed.append(step.detach().clone())
                        return original_denoise(*denoise_args, **denoise_kwargs)

                    model.denoise = denoise
                    try:
                        result = timed("dmd_sampling", original_dmd)(*dmd_args, **dmd_kwargs)
                    finally:
                        model.denoise = original_denoise
                    record = {"denoiser_calls": len(observed),
                              "observed_timesteps": [step.float().cpu().flatten().tolist() for step in observed],
                              "scheduler_timesteps": model.denoising_step_list.float().cpu().tolist()}
                    metrics["dmd_executions"].append(record)
                    if record["denoiser_calls"] != 4:
                        raise RuntimeError("The required four-step DMD execution was not observed")
                    return result

                model.inference_dmd = dmd
                return model, config

            loader.load_model_from_checkpoint = load
            depth = importlib.import_module("lyra_2._src.inference.depth_utils")
            for name in ("load_da3_model", "load_moge_model"):
                setattr(depth, name, timed(name, getattr(depth, name)))
            ar = importlib.import_module("lyra_2._src.inference.lyra2_ar_inference")
            original_sample = ar.run_lyra2_sample

            def sample(model, batch, official_options, **kwargs):
                import numpy as np
                from PIL import Image

                # Capture the actual post-resize/pose-scale conditions rather
                # than treating an unmodified input NPZ as the executed camera.
                np.savez_compressed(
                    args.metrics.parent / "generation_conditions.npz",
                    w2c=batch["camera_w2c"][0].float().cpu().numpy(),
                    intrinsics=batch["intrinsics"][0].float().cpu().numpy(),
                    initial_depth=batch["depth"][0, 0].float().cpu().numpy())
                pixels = batch["video"][0, :, 0].float().add(1).div(2).clamp(0, 1)
                pixels = pixels.permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
                Image.fromarray(pixels).save(args.metrics.parent / "input.png")
                return timed("video_generation_with_depth_updates", original_sample)(
                    model, batch, official_options, **kwargs)

            ar.run_lyra2_sample = sample
            text = importlib.import_module("lyra_2._src.inference.get_t5_emb")
            for name in ("get_umt5_embedding", "get_umt5_embedding_offloaded"):
                setattr(text, name, timed(name, getattr(text, name)))
            module = "lyra_2._src.inference.lyra2_custom_traj_inference"
            sys.argv = [module, *official_args]
            runpy.run_module(module, run_name="__main__")
            if ("dmd_distillation.safetensors" not in metrics["loaded_loras"]
                    or metrics["dmd_method_calls"] < 1):
                raise RuntimeError("The required DMD LoRA and sampling path were not observed")
        else:
            reconstruction = importlib.import_module(
                "scripts.lyra2_multiview_stage" if args.stage == "multiview"
                else "lyra_2._src.inference.vipe_da3_gs_recon")
            original_da3_load = reconstruction.load_da3_model

            def load_da3(*call_args, **kwargs):
                model = timed("da3_model_loading", original_da3_load)(*call_args, **kwargs)
                model.inference = timed("da3_gaussian_reconstruction", model.inference)
                # The official loader clears/reimports DA3 modules. Attach
                # export/render observers afterwards so they survive that step.
                exporter = importlib.import_module("depth_anything_3.utils.gsply_helpers")
                exporter.save_gaussian_ply = timed("gaussian_ply_export", exporter.save_gaussian_ply)
                renderer = importlib.import_module("depth_anything_3.model.utils.gs_renderer")
                name = "run_renderer_in_chunk_w_trj_mode"
                setattr(renderer, name, timed("final_ply_gaussian_rendering", getattr(renderer, name)))
                return model

            reconstruction.load_da3_model = load_da3
            if args.stage == "reconstruction":
                original_vipe_import = reconstruction._import_vipe_class

                def vipe_class():
                    cls = original_vipe_import()
                    cls.__init__ = timed("vipe_model_loading", cls.__init__)
                    cls.infer_frames = timed("vipe_pose_estimation", cls.infer_frames)
                    return cls

                reconstruction._import_vipe_class = vipe_class
            sys.argv = [reconstruction.__name__, *official_args]
            reconstruction.main()
        metrics["completed"] = True
    except BaseException as error:
        metrics["error_type"] = type(error).__name__
        raise
    finally:
        metrics.update(total_seconds=time.monotonic() - start,
                       peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                       peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                       memory_scope="whole CLI stage after initial torch import")
        args.metrics.parent.mkdir(parents=True, exist_ok=True)
        args.metrics.write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
