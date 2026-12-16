"""Private stage runner; receives only an owned worker's persisted local specification."""
import argparse
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

from backend.services.asset_manager import sha256_file
from backend.services.scene_stylization.appearance_job import STAGES
from scripts.lyra2_resources import limit_lyra2_cpu
from scripts.stylize_keyviews import offline_network


def prepare(job, resources):
    from PIL import Image

    source = job / 'prepared-source'
    source.mkdir(mode=0o700)
    for src, name in [(job / 'output/scene.ply', 'source-scene.ply'),
                      (job / 'output/metadata.json', 'source-metadata.json'),
                      (job / 'lyra/scene_cameras.npz', 'source-cameras.npz')]:
        shutil.copyfile(src, source / name)
    shutil.copyfile(job / 'painting.png', source / 'style-original.png')
    with Image.open(job / 'painting.png') as image:
        image = image.convert('RGB')
        border = max(2, round(min(image.size)*.01))
        image.crop((border, border, image.width-border, image.height-border)).save(source / 'style.png')
    metadata = json.loads((job / 'output/metadata.json').read_text())
    h, w = metadata['parameters']['resolution'][1:]
    if (h, w) not in {(480, 704), (512, 512)}:
        raise ValueError('Appearance fitting currently supports 704x480 and 512x512 scenes')
    manifest = {'source_ply_sha256': sha256_file(source / 'source-scene.ply'),
                'source_camera_sha256': sha256_file(source / 'source-cameras.npz'),
                'style_sha256': sha256_file(job / 'painting.png'), 'native_resolution_hw': [h, w],
                'indices': [], 'cpu_resources': resources,
                'files': {p.name: sha256_file(p) for p in source.iterdir()}}
    (source / 'manifest.json').write_text(json.dumps(manifest))
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec', type=Path)
    parser.add_argument('stage', choices=STAGES)
    args = parser.parse_args()
    resources = limit_lyra2_cpu()
    root = Path(os.environ['FLASHWORLD_DATA_ROOT']).resolve()
    job = args.spec.resolve().parent
    if not job.is_relative_to(root) or args.spec.resolve() != job / 'appearance-request.json':
        raise ValueError('Use an owned data-disk appearance specification')
    request = json.loads(args.spec.read_text())
    if request['mode'] != 'appearance' or request['_model'] != 'lyra2_dmd' or not .3 <= request['gamma'] <= .95:
        raise ValueError('Invalid appearance specification')
    inputs, targets, fit = job / 'keyviews', job / 'targets', job / 'appearance-fit'
    offline_network()
    if args.stage == 'keyframe_selection':
        from scripts.select_style_keyviews import run
        run(SimpleNamespace(source_inputs=prepare(job, resources), video=job / 'lyra/generated/first_frame.mp4',
                            output=inputs, densify_from=None, clear_first_anchor=True, dense=True), resources)
    elif args.stage == 'keyframe_stylization':
        from scripts.stylize_styleid import run
        manifest = json.loads((inputs / 'manifest.json').read_text())
        run(SimpleNamespace(inputs=inputs, output=targets, indices=manifest['indices'], profiles=['balanced'],
                            width=manifest['native_resolution_hw'][1], steps=20, content_prefix='video',
                            gamma=request['gamma']), root, resources)
    elif args.stage == 'appearance_optimization':
        from scripts.optimize_gaussian_appearance import execute
        metadata = json.loads((job / 'output/metadata.json').read_text())
        fit.mkdir(mode=0o700)
        execute(SimpleNamespace(scene_dir=job / 'output', cameras=job / 'lyra/scene_cameras.npz',
            style=job / 'painting.png', feature_checkpoint=root / 'models/scene_stylization/vgg16-397923af.pth',
            output=fit, steps=1500, preview_frames=41, learning_rate=.005, content_weight=.05,
            statistics_weight=.1, style_weight=0., texture_weight=0., train_width=metadata['parameters']['resolution'][2],
            targets=targets, selection=inputs / 'selection.json', pixel_weight=1., target_feature_weight=.5,
            tv_weight=.0005, initial_palette=None, target_gamma=request['gamma']), fit, resources)
    else:
        from backend.services.scene_stylization.dual_assets import package_appearance
        result = package_appearance(job / 'output', fit, request['source_job_id'], request['gamma'])
        (job / 'appearance-result.json').write_text(json.dumps(result))


if __name__ == '__main__':
    main()
