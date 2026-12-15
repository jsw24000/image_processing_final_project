"""Independent reload, frozen-field checks and PLY/SPZ render audit."""
import argparse
import fcntl
import json
import os
import subprocess
from pathlib import Path

from scripts.lyra2_resources import limit_lyra2_cpu
from scripts.run_lyra2 import require_lyra2_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', type=Path, required=True)
    args = parser.parse_args()
    require_lyra2_environment()
    resources = limit_lyra2_cpu()
    root = Path(os.environ['FLASHWORLD_DATA_ROOT']).resolve()
    with (root / 'api.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid',
                                     '--format=csv,noheader,nounits'], text=True).strip():
            raise RuntimeError('Coordinate GPU compute before the independent render check')
        verify_case(args.case, resources)


def verify_case(case: Path, resources: dict):
    import numpy as np
    import spz
    import torch
    from gsplat import rasterization
    from PIL import Image
    from plyfile import PlyData

    from backend.services.asset_manager import sha256_file, validate_scene
    from backend.services.scene_stylization.assets import COLOR_FIELDS, frozen_digest
    from scripts.compose_lyra2_evidence import sheet
    from scripts.render_lyra2_comparison import load_cloud

    torch.set_num_threads(1)
    case = case.resolve()
    root = Path(os.environ['FLASHWORLD_DATA_ROOT']).resolve()
    if not case.is_relative_to(root / 'assets/lyra2_validation'):
        raise ValueError('Use the data-disk evaluation root')
    report = json.loads((case / 'report.json').read_text())
    source = Path(report['source_scene'])
    assert report['completed']
    before = PlyData.read(source / 'scene.ply', mmap='r')['vertex'].data
    actual = PlyData.read(case / 'optimized/scene.ply', mmap='r')['vertex'].data
    assert len(before) == len(actual) and before.dtype == actual.dtype
    frozen_names = [name for name in before.dtype.names if name not in COLOR_FIELDS]
    for name in frozen_names:
        assert np.array_equal(before[name], actual[name]), name
    assert any(not np.array_equal(before[name], actual[name]) for name in COLOR_FIELDS)
    base_spz = spz.load_spz(str(source / 'scene.spz'), spz.UnpackOptions())
    paint_spz = spz.load_spz(str(case / 'optimized/scene.spz'), spz.UnpackOptions())
    for name in ('positions', 'scales', 'rotations', 'alphas'):
        assert np.array_equal(np.asarray(getattr(base_spz, name)), np.asarray(getattr(paint_spz, name))), name
    assert sha256_file(Path(report['parameters']['style'])) == report['style_source_sha256']
    camera_path = Path(report['parameters']['cameras'])
    assert sha256_file(camera_path) == report['camera_sha256']
    with np.load(camera_path, allow_pickle=False) as cameras:
        poses = torch.tensor(cameras['w2c_render'], device='cuda')
        ks = torch.tensor(cameras['intrinsics_vipe'], device='cuda')
    height, width = report['native_resolution_hw']
    indices = [0, len(poses) // 2, len(poses) - 1]
    rows, renders = [], {}
    invariance = {}
    for label, path in (('source PLY', source / 'scene.ply'), ('paint PLY', case / 'optimized/scene.ply'),
                        ('source SPZ', source / 'scene.spz'), ('paint SPZ', case / 'optimized/scene.spz')):
        cloud = load_cloud(path)
        frames, records = [], []
        for index in indices:
            with torch.no_grad():
                image, alpha, _ = rasterization(
                    **cloud, viewmats=poses[index:index+1], Ks=ks[index:index+1],
                    width=width, height=height, render_mode='RGB+ED',
                    backgrounds=torch.ones(1, 3, device='cuda'), packed=False)
            frames.append(Image.fromarray(image[0, ..., :3].clamp(0, 1).mul(255).round().byte().cpu().numpy()))
            records.append((image.detach(), alpha.detach()))
        renders[label] = records
        rows.append((label, frames))
        del cloud
    for extension in ('PLY', 'SPZ'):
        alpha_error, depth_error = 0., 0.
        for (a, aa), (b, ba) in zip(renders[f'source {extension}'], renders[f'paint {extension}'], strict=True):
            alpha_error = max(alpha_error, float((aa - ba).abs().max()))
            depth_error = max(depth_error, float((a[..., 3] - b[..., 3]).abs().max()))
        assert alpha_error == depth_error == 0
        invariance[extension] = {'max_alpha_difference': alpha_error, 'max_expected_depth_difference': depth_error}
    sheet(rows, [f'camera {i}' for i in indices], case / 'independent-ply-spz-check.png')
    result = {'passed': True, 'scope': 'independent reload of actual final files, not image targets',
              'cpu_resources': resources, 'gaussian_count': len(actual),
              'frozen_fields_checked': frozen_names, 'frozen_fields_sha256': frozen_digest(actual),
              'decoded_spz_geometry_identical': True, 'render_invariance': invariance,
              'camera_sha256': report['camera_sha256'],
              'final_scene': validate_scene(case / 'optimized/scene.ply', case / 'optimized/scene.spz')}
    (case / 'independent-verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
