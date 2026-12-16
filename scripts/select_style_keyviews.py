"""Audit original video and source GS clarity, then render selected existing cameras."""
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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-inputs', type=Path, required=True)
    p.add_argument('--video', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--densify-from', type=Path)
    p.add_argument('--clear-first-anchor', action='store_true', help='Retain a clear original conditioning view')
    args = p.parse_args()
    require_lyra2_environment()
    resources = limit_lyra2_cpu()
    root = Path(os.environ['FLASHWORLD_DATA_ROOT']).resolve()
    check_storage(root, 2 * 1024**3)
    if not args.output.resolve().is_relative_to(root / 'assets/lyra2_validation'):
        p.error('Use the data-disk evaluation root')
    with (root / 'api.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip():
            raise RuntimeError('Coordinate other GPU compute first')
        run(args, resources)


def run(args, resources):
    import cv2
    import numpy as np
    import torch
    from gsplat import rasterization
    from PIL import Image

    from backend.services.scene_stylization.selection import (
        accept_first_anchor,
        densify_keyviews,
        select_keyviews,
    )
    from scripts.compose_lyra2_evidence import sheet
    from scripts.render_lyra2_comparison import load_cloud

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    source = args.source_inputs
    original = json.loads((source / 'manifest.json').read_text())
    for name, digest in original['files'].items():
        if sha256_file(source / name) != digest:
            raise ValueError('Archived source changed: ' + name)
    camera_path = source / 'source-cameras.npz'
    with np.load(camera_path, allow_pickle=False) as z:
        poses, ks = z['w2c_render'].copy(), z['intrinsics_vipe'].copy()
        if not np.array_equal(z['indices_vipe'], np.arange(len(poses))):
            raise ValueError('Video frame/camera correspondence is not identity')
    cap = cv2.VideoCapture(str(args.video))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    height, width = original['native_resolution_hw']
    if count != len(poses) or (int(cap.get(3)), int(cap.get(4))) != (width, height):
        raise ValueError('Original video and reconstructed camera grid disagree')
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    cloud = load_cloud(source / 'source-scene.ply')

    def render(index, scale):
        k = ks[index].copy()
        k[:2] *= scale
        with torch.no_grad():
            image, alpha, _ = rasterization(**cloud, viewmats=torch.tensor(poses[index:index+1], device='cuda'),
                Ks=torch.tensor(k[None], device='cuda'), width=round(width*scale), height=round(height*scale),
                render_mode='RGB+ED', backgrounds=torch.ones(1, 3, device='cuda'), packed=False)
        return image[0].cpu().numpy(), alpha[0, ..., 0].cpu().numpy()

    def clarity(rgb, mask):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        lap = cv2.Laplacian(gray, cv2.CV_32F)
        return float(np.mean(lap[mask] ** 2))

    records, thumbnails = [], {}
    index = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if index % 4 == 0:
            rendered, alpha = render(index, .5)
            rgb = (rendered[..., :3].clip(0, 1)*255).round().astype(np.uint8)
            video = cv2.cvtColor(cv2.resize(bgr, (round(width*.5), round(height*.5)), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            valid = (alpha > .95) & np.isfinite(rendered[..., 3]) & (rendered[..., 3] > 0)
            my, mx = max(1, round(height*.05)), max(1, round(width*.05))
            valid[:my] = False
            valid[-my:] = False
            valid[:, :mx] = False
            valid[:, -mx:] = False
            if valid.any():
                foreground = valid & (rendered[..., 3] <= np.percentile(rendered[..., 3][valid], 65))
            else:
                foreground = valid
            if foreground.sum() < 64:
                scores = [0., 0.]
            else:
                scores = [clarity(video, foreground), clarity(rgb, foreground)]
            records.append({'index': index, 'video_sharpness': scores[0], 'scene_sharpness': scores[1],
                            'reliable_fraction': float(foreground.mean()),
                            'video_reblur_ratio': (scores[0] / max(clarity(cv2.GaussianBlur(video, (0, 0), 1.5), foreground), 1e-8)
                                                   if foreground.sum() >= 64 else 0.)})
            thumbnails[index] = [Image.fromarray(video), Image.fromarray(rgb)]
        index += 1
    cap.release()
    if index != count:
        raise ValueError('Original video did not fully decode')
    (args.output / 'quality-records.json').write_text(json.dumps(records, indent=2)+'\n')
    selection = select_keyviews(records, count)
    if getattr(args, 'dense', False):
        selection = densify_keyviews(selection)
    if args.densify_from:
        if (original.get('selection_sha256') != sha256_file(args.densify_from)
                or original.get('video_sha256') != sha256_file(args.video)):
            raise ValueError('Densification source must retain the exact baseline selection/video')
        baseline = json.loads(args.densify_from.read_text())
        if [r['index'] for r in baseline['records']] != [r['index'] for r in records]:
            raise ValueError('Densification must use the same original-video candidate grid')
        selection = densify_keyviews(baseline)
        selection['baseline_selection_sha256'] = sha256_file(args.densify_from)
    if args.clear_first_anchor:
        first = next(r for r in records if r['index'] == 0)
        accepted = accept_first_anchor(first, selection['video_sharpness_floor_p25'])
        selection['first_anchor'] = {'accepted': accepted, 'record': first,
                                     'policy': 'original conditioning view; video detail ratio >=5 and half video p25 floor'}
        if accepted and 0 not in selection['train_indices'] + selection['held_out_indices']:
            selection['train_indices'] = [0, *selection['train_indices']]
    chosen = sorted(selection['train_indices'] + selection['held_out_indices'])
    images = []
    cap = cv2.VideoCapture(str(args.video))
    for frame in range(count):
        ok, bgr = cap.read()
        if not ok:
            raise ValueError('Video extraction stopped early')
        if frame in chosen:
            Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(args.output / f'video-{frame:03d}.png')
    cap.release()
    for index in chosen:
        pixels, alpha = render(index, 1.)
        image = Image.fromarray((pixels[..., :3].clip(0, 1)*255).round().astype(np.uint8))
        image.save(args.output / f'view-{index:03d}.png')
        np.save(args.output / f'depth-{index:03d}.npy', pixels[..., 3])
        Image.fromarray((alpha.clip(0, 1)*255).round().astype(np.uint8)).save(args.output / f'alpha-{index:03d}.png')
        images.append(image)
    for name in ('source-scene.ply', 'source-metadata.json', 'source-cameras.npz', 'style.png', 'style-original.png'):
        shutil.copyfile(source / name, args.output / name)
    shutil.copyfile(args.video, args.output / 'source-video.mp4')
    np.savez(args.output / 'cameras.npz', w2c=poses[chosen], intrinsics=ks[chosen], source_indices=chosen)
    (args.output / 'selection.json').write_text(json.dumps(selection, indent=2)+'\n')
    manifest = {**{k: v for k, v in original.items() if k != 'files'}, 'indices': chosen,
                'cpu_resources': resources, 'frame_count': count, 'video_sha256': sha256_file(args.video),
                'selection_sha256': sha256_file(args.output / 'selection.json'),
                'files': {f.name: sha256_file(f) for f in args.output.iterdir() if f.is_file()}}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    sheet([('Video frame', [thumbnails[i][0] for i in chosen]), ('Source GS', images)],
          [f'{i} '+('train' if i in selection['train_indices'] else 'held') for i in chosen], args.output / 'selected.png')
    print(json.dumps({k: v for k, v in selection.items() if k != 'records'}, indent=2))


if __name__ == '__main__':
    main()
