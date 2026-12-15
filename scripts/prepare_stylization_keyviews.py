"""Render fixed reconstructed RGB/depth key views without new scene generation."""
import argparse
import fcntl
import json
import os
import shutil
import subprocess
from pathlib import Path

from backend.services.asset_manager import sha256_file
from scripts.download_lyra2_models import check_storage
from scripts.lyra2_resources import limit_lyra2_cpu
from scripts.run_lyra2 import require_lyra2_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene-dir', type=Path, required=True)
    parser.add_argument('--cameras', type=Path, required=True)
    parser.add_argument('--style', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require_lyra2_environment()
    resources = limit_lyra2_cpu()
    root = Path(os.environ['FLASHWORLD_DATA_ROOT']).resolve()
    output = args.output.resolve()
    if not output.is_relative_to(root / 'assets/lyra2_validation'):
        parser.error('Save key-view inputs under the data-disk evaluation root')
    check_storage(root, 1024**3)
    with (root / 'api.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True).strip():
            raise RuntimeError('Coordinate existing GPU compute before rendering')
        render_inputs(args, output, resources)


def render_inputs(args, output, resources):
    import numpy as np
    import torch
    from gsplat import rasterization
    from PIL import Image

    from backend.services.scene_stylization.keyviews import depth_controls
    from scripts.compose_lyra2_evidence import sheet
    from scripts.render_lyra2_comparison import load_cloud

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    metadata = json.loads((args.scene_dir / 'metadata.json').read_text())
    if sha256_file(args.scene_dir / 'scene.ply') != metadata['scene']['files']['scene.ply']['sha256']:
        raise ValueError('Source PLY differs from its metadata')
    height, width = metadata['parameters']['resolution'][1:]
    with np.load(args.cameras, allow_pickle=False) as archive:
        indices = np.linspace(0, len(archive['w2c_render']) - 1, 4).round().astype(int)
        poses = archive['w2c_render'][indices]
        intrinsics = archive['intrinsics_vipe'][indices]
        scale = float(archive['source_to_export_scale'])
    if (scale != metadata['camera']['reconstruction_to_export']['source_to_export_uniform_scale']
            or not np.allclose(poses[0], metadata['camera']['reference_w2c'], atol=1e-6)):
        raise ValueError('Source camera and exported scene coordinates disagree')
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    cloud = load_cloud(args.scene_dir / 'scene.ply')
    images, depths, alphas = [], [], []
    for index, pose, k in zip(indices, poses, intrinsics, strict=True):
        with torch.no_grad():
            rendered, alpha, _ = rasterization(
                **cloud, viewmats=torch.tensor(pose[None], device='cuda'),
                Ks=torch.tensor(k[None], device='cuda'), width=width, height=height,
                render_mode='RGB+ED', backgrounds=torch.ones(1, 3, device='cuda'), packed=False)
        pixels = rendered[0].cpu().numpy()
        image = Image.fromarray((pixels[..., :3].clip(0, 1) * 255).round().astype(np.uint8))
        image.save(output / f'view-{index:03d}.png')
        np.save(output / f'depth-{index:03d}.npy', pixels[..., 3])
        depths.append(pixels[..., 3])
        alphas.append(alpha[0, ..., 0].cpu().numpy())
        images.append(image)
    controls, control_metadata = depth_controls(depths, alphas)
    for index, control, alpha in zip(indices, controls, alphas, strict=True):
        Image.fromarray(control).convert('RGB').save(output / f'control-{index:03d}.png')
        Image.fromarray((alpha.clip(0, 1) * 255).round().astype(np.uint8)).save(output / f'alpha-{index:03d}.png')
    with Image.open(args.style) as original:
        reference = original.convert('RGB')
        border = max(2, round(min(reference.size) * .01))
        crop = [border, border, reference.width - border, reference.height - border]
        reference.crop(crop).save(output / 'style.png')
    shutil.copyfile(args.style, output / 'style-original.png')
    # Keep the exact source independent of the API job's terminal-asset retention.
    shutil.copyfile(args.scene_dir / 'scene.ply', output / 'source-scene.ply')
    shutil.copyfile(args.scene_dir / 'metadata.json', output / 'source-metadata.json')
    shutil.copyfile(args.cameras, output / 'source-cameras.npz')
    np.savez(output / 'cameras.npz', w2c=poses, intrinsics=intrinsics, source_indices=indices,
             native_resolution_hw=[height, width])
    manifest = {'source_scene': str(args.scene_dir), 'source_ply_sha256': sha256_file(args.scene_dir / 'scene.ply'),
                'source_camera_sha256': sha256_file(args.cameras), 'style_sha256': sha256_file(args.style),
                'style_crop_xyxy': crop, 'cpu_resources': resources, 'indices': indices.tolist(),
                'native_resolution_hw': [height, width], 'depth_control': control_metadata, 'metric_scale': None,
                'camera_convention': 'exported OpenCV W2C; no generation input cameras',
                'scope': 'actual existing Gaussian renders; no new Lyra generation',
                'files': {p.name: sha256_file(p) for p in output.iterdir() if p.is_file()}}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    sheet([('Source GS', images), ('GS inverse-depth', [Image.fromarray(c).convert('RGB') for c in controls])],
          [f'camera {i}' for i in indices], output / 'inputs.png')
    print(json.dumps({'prepared': indices.tolist(), 'depth_control': control_metadata}, indent=2))


if __name__ == '__main__':
    main()
