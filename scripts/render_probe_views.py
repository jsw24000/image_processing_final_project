"""Render a generated standard PLY from small lateral/forward/orbit offsets.

No generative model or additional weights are loaded. Run with this project's
GPU worker stopped; these images diagnose exploration limits, not ground truth.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import spz
import torch
from PIL import Image
from plyfile import PlyData


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-dir", required=True, type=Path)
    args = parser.parse_args()
    source = Path(os.environ["FLASHWORLD_SOURCE"])
    sys.path.insert(0, str(source))
    from models.render import gaussian_render
    from utils import quaternion_to_matrix

    metadata = json.loads((args.scene_dir / "metadata.json").read_text())
    ply = PlyData.read(args.scene_dir / "scene.ply", mmap="r")["vertex"]
    n = len(ply)
    sh_degree = metadata["scene"]["sh_degree"]
    coefficients = (sh_degree + 1)**2
    sh = np.empty((n, coefficients, 3), dtype=np.float32)
    for channel in range(3):
        sh[:, 0, channel] = ply[f"f_dc_{channel}"]
        for coefficient in range(coefficients - 1):
            sh[:, coefficient + 1, channel] = ply[f"f_rest_{channel * (coefficients - 1) + coefficient}"]
    columns = [np.stack([ply[k] for k in ("x", "y", "z")], axis=1),
               1 / (1 + np.exp(-ply["opacity"][:, None])),
               np.exp(np.stack([ply[f"scale_{i}"] for i in range(3)], axis=1)),
               np.stack([ply[f"rot_{i}"] for i in range(4)], axis=1), sh.reshape(n, -1)]
    scene = torch.from_numpy(np.concatenate(columns, axis=1)).to("cuda:0")
    normalized = torch.tensor(metadata["camera"]["normalized_cameras"], device="cuda:0")
    input_index = metadata["camera"]["input_view_index"]
    reference = normalized[0, input_index]
    scale = float(np.array(metadata["camera"]["normalization_scale"]).reshape(-1)[0])
    rotation = quaternion_to_matrix(reference[:4])
    position = reference[4:7] * scale
    first = torch.eye(4, device="cuda:0")
    first[:3, :3], first[:3, 3] = rotation, position
    lateral, forward, orbit = first.clone(), first.clone(), first.clone()
    lateral[:3, 3] += rotation @ torch.tensor([0.15 * scale, 0., 0.], device="cuda:0")
    forward[:3, 3] += rotation @ torch.tensor([0., 0., -0.15 * scale], device="cuda:0")
    angle = math.radians(5)
    yaw = torch.tensor([[math.cos(angle), 0., math.sin(angle)], [0., 1., 0.],
                        [-math.sin(angle), 0., math.cos(angle)]], device="cuda:0")
    center = position + rotation @ torch.tensor([0., 0., -2 * scale], device="cuda:0")
    world_yaw = rotation @ yaw @ rotation.T
    orbit[:3, 3] = center + world_yaw @ (position - center)
    orbit[:3, :3] = world_yaw @ rotation
    views = torch.stack([first, lateral, forward, orbit])[None]
    height, width = metadata["parameters"]["resolution"][1:]
    intrinsics = reference[7:11] * torch.tensor([width, height, width, height], device="cuda:0")
    with torch.no_grad():
        rgb, _ = gaussian_render([scene], views.clone(), intrinsics[None, None].repeat(1, 4, 1), width, height,
                                  sh_degree=sh_degree, bg_mode="white")
    output = args.scene_dir / "probes"
    output.mkdir(exist_ok=True)
    for i, name in enumerate(["reference", "lateral", "forward", "orbit"]):
        image = rgb[0, i].clamp(-1, 1).add(1).div(2).permute(1, 2, 0).cpu().numpy()
        Image.fromarray((image * 255).astype(np.uint8)).save(output / f"{name}.png")
    cloud = spz.load_spz(str(args.scene_dir / "scene.spz"), spz.UnpackOptions())
    cloud_rotation = np.asarray(cloud.rotations).reshape(n, 4)[:, [3, 0, 1, 2]]
    packed_scene = np.concatenate([
        np.asarray(cloud.positions).reshape(n, 3),
        1 / (1 + np.exp(-np.asarray(cloud.alphas).reshape(n, 1))),
        np.exp(np.asarray(cloud.scales).reshape(n, 3)), cloud_rotation,
        np.asarray(cloud.colors).reshape(n, 3), np.asarray(cloud.sh).reshape(n, -1),
    ], axis=1)
    with torch.no_grad():
        spz_rgb, _ = gaussian_render([torch.from_numpy(packed_scene).to("cuda:0")], views.clone(),
                                      intrinsics[None, None].repeat(1, 4, 1), width, height,
                                      sh_degree=sh_degree, bg_mode="white")
    for i, name in enumerate(["reference", "lateral", "forward", "orbit"]):
        image = spz_rgb[0, i].clamp(-1, 1).add(1).div(2).permute(1, 2, 0).cpu().numpy()
        Image.fromarray((image * 255).astype(np.uint8)).save(output / f"spz_{name}.png")
    difference = (spz_rgb - rgb).abs() / 2
    (output / "cameras.json").write_text(json.dumps({"exported_scene_c2w": views.cpu().tolist(),
                                                     "lateral_and_forward_offset": 0.15 * scale,
                                                     "orbit_degrees": 5, "orbit_radius": 2 * scale,
                                                     "spz_vs_ply_mean_absolute_rgb_error": difference.mean().item()}, indent=2))
    print("Rendered probe images:", output)


if __name__ == "__main__":
    main()
