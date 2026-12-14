"""Direct image-list evaluation of the released Lyra DA3 reconstruction checkpoint.

Called by lyra2_stage.py for offline execution, resource limits and instrumentation.
Uses the official no-ViPE two-pass procedure without encoding images into a video.
"""
import argparse
import json
from pathlib import Path


def load_da3_model(*args, **kwargs):
    from lyra_2._src.inference.depth_utils import load_da3_model as official_load

    return official_load(*args, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--process-res", type=int, required=True)
    parser.add_argument("--gs-down-ratio", type=int, choices=[2, 4], default=4)
    args = parser.parse_args()
    import numpy as np
    import torch
    from lyra_2._src.inference.vipe_da3_gs_recon import (
        _interpolate_w2c,
        _load_gaussian_ply_to_gaussians,
        _pad_to_44,
        _save_video_mp4,
    )

    torch.manual_seed(42)
    np.random.seed(42)
    manifest = json.loads(args.manifest.read_text())
    images = [str(args.manifest.parent / entry["prepared_file"]) for entry in manifest["images"]]
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    model = load_da3_model(da3_model_name="depth-anything/DA3NESTED-GIANT-LARGE-1.1",
                           da3_model_path_custom=str(args.checkpoint), device="cuda").eval()
    common = {"image": images, "align_to_input_extrinsics": False, "align_to_input_ext_scale": False,
              "process_res": args.process_res, "process_res_method": "upper_bound_resize",
              "export_dir": None, "export_format": "mini_npz"}
    print(f"DA3 direct images: {len(images)} views, no DMD, no ViPE, no calibrated poses", flush=True)
    pose = model.inference(**common, extrinsics=None, intrinsics=None, infer_gs=False)
    if pose.extrinsics is None or pose.intrinsics is None:
        raise ValueError("DA3 did not return cameras for the input images")
    w2c = _pad_to_44(np.asarray(pose.extrinsics, dtype=np.float32))
    intrinsics = np.asarray(pose.intrinsics, dtype=np.float32)
    height, width = pose.depth.shape[-2:]
    if any(size % args.gs_down_ratio for size in (height, width)):
        raise ValueError("Actual DA3 grid is incompatible with Gaussian downsampling")
    for value in (w2c, intrinsics):
        if not np.isfinite(value).all():
            raise ValueError("Nonfinite predicted cameras")
    del pose
    torch.cuda.empty_cache()
    prediction = model.inference(**common, extrinsics=w2c, intrinsics=intrinsics, infer_gs=True,
                                 use_aligned_pred_cam=True, gs_down_ratio=args.gs_down_ratio,
                                 gs_scale_extra_multiplier=1., gs_ds_feature_mode=True)
    from depth_anything_3.utils.gsply_helpers import save_gaussian_ply

    save_gaussian_ply(prediction.gaussians, str(output / "reconstructed_scene.ply"),
                      ctx_depth=torch.from_numpy(np.asarray(prediction.depth)).float().unsqueeze(-1),
                      prune_border_gs=True)
    np.savez_compressed(output / "predicted_depth.npz", depth=prediction.depth)
    # Camera interpolation creates a diagnostic GS render, not additional observations.
    indices = np.arange(len(images)) * 30
    count = int(indices[-1]) + 1
    preview_w2c = _interpolate_w2c(w2c, indices.tolist(), count)
    preview_k = np.empty((count, 3, 3), dtype=np.float32)
    for row in range(3):
        for col in range(3):
            preview_k[:, row, col] = np.interp(np.arange(count), indices, intrinsics[:, row, col])
    np.savez(output / "cameras.npz", w2c_render=preview_w2c, intrinsics_render=preview_k,
             w2c_da3_pred=w2c, intrinsics_da3_pred=intrinsics,
             source_view_preview_indices=indices, indices_da3=np.arange(len(images)),
             fps=np.array([16.]), no_vipe=np.array([1]))
    (output / "input-mode.json").write_text(json.dumps({
        "mode": "direct_image_list", "observations": len(images), "dmd_executed": False,
        "vipe_executed": False, "camera_source": "DA3 predictions; not calibrated ground truth",
        "processed_resolution_hw": [int(height), int(width)], "render_frames": count,
        "render_source": "final PLY; camera interpolation adds no input observations",
        "metric_scale": None, "physical_world_up": None,
    }, indent=2) + "\n")
    del prediction
    torch.cuda.empty_cache()
    from depth_anything_3.model.utils.gs_renderer import run_renderer_in_chunk_w_trj_mode

    gaussians = _load_gaussian_ply_to_gaussians(str(output / "reconstructed_scene.ply"), torch.device("cuda"))
    colors, depths = run_renderer_in_chunk_w_trj_mode(
        gaussians=gaussians, extrinsics=torch.as_tensor(preview_w2c, device="cuda")[None],
        intrinsics=torch.as_tensor(preview_k, device="cuda")[None], image_shape=(height, width),
        chunk_size=1, trj_mode="original", use_sh=True, color_mode="RGB+ED", enable_tqdm=True)
    pixels = colors[0].clamp(0, 1).mul(255).byte().permute(0, 2, 3, 1).cpu().numpy()
    _save_video_mp4(str(output / "gs_trajectory.mp4"), pixels, fps=16.)
    del gaussians, colors, depths


if __name__ == "__main__":
    main()
