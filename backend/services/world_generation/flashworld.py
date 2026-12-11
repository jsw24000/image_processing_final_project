import gc
import importlib.util
import json
import sys
import time
from pathlib import Path

from backend.services.asset_manager import validate_scene
from backend.services.world_generation.base import GenerationRequest, WorldGenerator
from backend.services.world_generation.cameras import camera_preset
from backend.services.world_generation.local_weights import use_local_weights

SOURCE_REVISION = "424db4487de308a39e5137afbe85e7568a96193f"


class FlashWorldAdapter(WorldGenerator):
    """Reuse the official GenerationSystem in one isolated long-lived process."""

    def __init__(self, settings):
        self.settings = settings
        self.system = None
        self.upstream = None
        self.load_seconds = None
        self.load_memory = None
        self.generation_count = 0

    @property
    def is_loaded(self) -> bool:
        return self.system is not None

    # Load pinned local model weights if needed; takes no arguments and returns None.
    def load(self):
        if self.system is not None:
            return
        import os
        import subprocess

        source = self.settings.source
        revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        if revision != SOURCE_REVISION:
            raise RuntimeError("Unexpected FlashWorld source revision")
        if subprocess.check_output(["git", "-C", str(source), "status", "--porcelain"], text=True).strip():
            raise RuntimeError("FlashWorld source must be clean; use a documented compatibility layer")
        manifest = json.loads((self.settings.data_root / "models/manifest.json").read_text())
        lock = json.loads((Path(__file__).resolve().parents[3] / "configs/model-lock.json").read_text())
        if manifest["lock"] != lock:
            raise RuntimeError("Model manifest does not match pinned weight revisions")
        os.environ["HF_HOME"] = str(self.settings.data_root / "cache/huggingface")
        os.environ["HF_HUB_CACHE"] = str(self.settings.data_root / "cache/huggingface/hub")
        os.environ["HUGGINGFACE_HUB_CACHE"] = os.environ["HF_HUB_CACHE"]
        for name in ("TRANSFORMERS_CACHE", "PYTORCH_PRETRAINED_BERT_CACHE", "PYTORCH_TRANSFORMERS_CACHE"):
            os.environ.pop(name, None)
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        # Fail before executing upstream's optional Spaces auto-installer.
        importlib.import_module("gsplat")
        if importlib.util.find_spec("spaces") is not None:
            raise RuntimeError("Use the dedicated local environment without the optional spaces package")
        # The upstream repo imports `models`, `utils` and `quant` as top-level
        # modules. Only the dedicated model subprocess imports this source.
        sys.path.insert(0, str(source))
        spec = importlib.util.spec_from_file_location("flashworld_upstream_app", source / "app.py")
        self.upstream = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.upstream)
        import torch

        torch.set_num_threads(8)
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        snapshot = Path(manifest["wan_snapshot"])
        if not snapshot.is_dir() or snapshot.name != lock["wan_weights"]["revision"]:
            raise RuntimeError("Pinned local Wan snapshot is unavailable")
        classes = [self.upstream.AutoencoderKLWan, self.upstream.T5TokenizerFast,
                   self.upstream.UMT5EncoderModel, self.upstream.WanTransformer3DModel,
                   self.upstream.MyFlowMatchEulerDiscreteScheduler]
        with use_local_weights(classes, lock["wan_weights"]["repo_id"], snapshot):
            self.system = self.upstream.GenerationSystem(
                ckpt_path=manifest["flashworld_checkpoint"], device="cuda:0",
                offload_t5=self.settings.offload_t5, offload_vae=self.settings.offload_vae,
                offload_transformer_during_vae=self.settings.offload_transformer_during_vae,
            )
        torch.cuda.synchronize()
        self.load_seconds = time.monotonic() - start
        self.generation_count = 0
        self.load_memory = {"peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                            "peak_reserved_bytes": torch.cuda.max_memory_reserved()}

    # Generate from request, report stages through callback and return assets/metrics; official_data is optional.
    def generate(self, request: GenerationRequest, stage, official_data=None):
        import numpy as np
        import torch
        from PIL import Image, ImageOps

        if self.system is None:
            raise RuntimeError("Call load before generate")
        request.output_dir.mkdir(parents=True, exist_ok=True)
        params = official_data if official_data is not None else camera_preset(request.trajectory)
        # Copy: official crop preprocessing mutates intrinsics.
        params = json.loads(json.dumps(params))
        params.pop("image_prompt", None)
        frames, height, width = params["resolution"]
        index = params.get("image_index", 0)
        prompt = request.prompt or params.get("text_prompt", "")
        torch.manual_seed(request.seed)
        np.random.seed(request.seed % 2**32)
        with Image.open(request.image_path) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
            source_width, source_height = image.size
            scale = max(height / source_height, width / source_width)
            crop_h, crop_w = int(height / scale), int(width / scale)
            left, top = (source_width - crop_w) // 2, (source_height - crop_h) // 2
            image = image.crop((left, top, left + crop_w, top + crop_h)).resize((width, height))
        image.save(request.output_dir / "input.png")
        # Preset intrinsics are already in output pixels. Official example JSON
        # intrinsics correspond to its original image, as in upstream CLI.
        if official_data is not None:
            for camera in params["cameras"]:
                camera["fx"] *= scale
                camera["fy"] *= scale
                camera["cx"] = (camera["cx"] - left) * scale
                camera["cy"] = (camera["cy"] - top) * scale
        cameras = torch.tensor([
            c["quaternion"] + c["position"] + [c["fx"] / width, c["fy"] / height,
                                                c["cx"] / width, c["cy"] / height]
            for c in params["cameras"]], dtype=torch.float32)
        image_tensor = torch.from_numpy(np.array(image)).float().permute(2, 0, 1) / 255 * 2 - 1
        stage("inference_and_preview")
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        video = request.output_dir / "preview.mp4" if self.settings.preview_video else None
        scene, reference, normalization = self.system.generate(
            cameras, frames, image_tensor, prompt, index, height, width,
            video_path=str(video) if video else None, video_fps=15,
        )
        torch.cuda.synchronize()
        inference_seconds = time.monotonic() - start
        peak_allocated = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()
        stage("exporting")
        assets = self.export(scene.detach().cpu(), request.output_dir, T_norm=normalization)
        stage("validating")
        validation = validate_scene(request.output_dir / "scene.ply", request.output_dir / "scene.spz")
        # These are the camera conventions actually used by upstream create_rays:
        # C2W quaternion wxyz; image x right, y up, viewing direction -Z.
        actual_cameras = cameras.to("cuda:0")
        if len(actual_cameras) != frames:
            actual_cameras = self.upstream.sample_from_dense_cameras(
                actual_cameras, torch.linspace(0, 1, frames, device="cuda:0"))
        normalized = self.upstream.normalize_cameras(actual_cameras.unsqueeze(0),
                                                      ref_w2c=reference, T_norm=normalization)
        initial = normalized[0, index]
        initial_c2w = torch.eye(4, device="cuda:0")
        initial_c2w[:3, :3] = self.upstream.quaternion_to_matrix(initial[:4])
        initial_c2w[:3, 3] = initial[4:7] * normalization.item()
        fx, fy, cx, cy = (initial[7:11] * initial.new_tensor([width, height, width, height])).tolist()
        with torch.no_grad():
            for label, view_index in [("start", 0), ("input", index), ("end", frames - 1)]:
                rgb, _ = self.system.recon_decoder.render(
                    [scene], normalized[:, view_index:view_index + 1], height, width, bg_mode="white")
                pixels = rgb[0, 0].clamp(-1, 1).add(1).div(2).permute(1, 2, 0).cpu().numpy()
                Image.fromarray((pixels * 255).astype(np.uint8)).save(request.output_dir / f"view_{label}.png")
                assets[f"view_{label}"] = f"view_{label}.png"
        from importlib.metadata import version
        metadata = {
            "model": "flashworld", "source_revision": SOURCE_REVISION,
            "weights": json.loads((self.settings.data_root / "models/manifest.json").read_text())["lock"],
            "seed": request.seed, "prompt": prompt, "model_reused": self.generation_count > 0,
            "software": {package: version(package) for package in ["torch", "torchvision", "diffusers", "gsplat", "transformers", "spz"]},
            "trajectory": "official_json" if official_data is not None else request.trajectory,
            "parameters": {**params, "text_prompt": prompt, "denoising_steps": self.system.denoising_steps,
                           "offload_t5": self.settings.offload_t5, "offload_vae": self.settings.offload_vae,
                           "offload_transformer_during_vae": self.settings.offload_transformer_during_vae},
            "timing": {"model_load_seconds": self.load_seconds if self.generation_count == 0 else 0,
                       "resident_model_initialization_seconds": self.load_seconds,
                       "inference_and_video_seconds": inference_seconds,
                       "total_generation_seconds": time.monotonic() - start},
            "memory": {"peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                       "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                       "scope": "generation including previews/export validation, excluding model load",
                       "inference_and_video": {"peak_allocated_bytes": peak_allocated,
                                               "peak_reserved_bytes": peak_reserved},
                       "model_load": self.load_memory},
            "scene": validation,
            "camera": {"convention": "OpenGL C2W, quaternion wxyz, +X right, +Y up, -Z forward",
                       "intrinsics_units": "parameters.cameras and generation_input_intrinsics_pixels: pixels; normalized_cameras: fractions of width/height",
                       "normalized_camera_layout": ["qw", "qx", "qy", "qz", "tx", "ty", "tz", "fx/W", "fy/H", "cx/W", "cy/H"],
                       "generation_input_c2w_exported": initial_c2w.cpu().tolist(),
                       "generation_input_intrinsics_pixels": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
                       "intrinsics_provenance": "official example JSON" if official_data is not None else "assumed generation preset",
                       "pose_provenance": "official example JSON" if official_data is not None else "chosen generation trajectory",
                       "input_camera_calibration": None, "source_image_camera_pose": None,
                       "reference_w2c": reference.detach().cpu().tolist(),
                       "normalization_scale": normalization.detach().cpu().tolist(),
                       "normalization_denominator": "T_norm + 0.01",
                       "normalized_cameras": normalized.detach().cpu().tolist(),
                       "export_transform": "Normalized positions/scales multiplied by T_norm; reference camera frame",
                       "export_up": [0, 1, 0], "physical_world_up": None, "metric_scale": None,
                       "recommended_trajectory": "official_json" if official_data is not None else request.trajectory,
                       "input_view_index": index},
            "preprocessing": {"source_size": [source_width, source_height],
                              "crop_xyxy": [left, top, left + crop_w, top + crop_h],
                              "output_size": [width, height]},
            "assets": assets,
        }
        if video:
            assets["preview"] = video.name
        assets["input"] = "input.png"
        assets["metadata"] = "metadata.json"
        (request.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
        del scene, normalized, image_tensor
        torch.cuda.empty_cache()
        self.generation_count += 1
        return {"assets": assets, "model": "flashworld", "metrics": metadata["timing"]}

    # Export scene using T_norm in kwargs to output_dir; return the PLY and SPZ filename mapping.
    def export(self, scene, output_dir: Path, **kwargs):
        from backend.services.world_generation.ply_export import export_scene

        export_scene(scene.float().numpy(), output_dir, kwargs["T_norm"].item())
        return {"ply": "scene.ply", "spz": "scene.spz"}

    def unload(self):
        self.system = None
        gc.collect()
        import torch
        torch.cuda.empty_cache()
