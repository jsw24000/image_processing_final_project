"""Offline NNFM color-only baseline on an existing SH0 Gaussian scene."""
import argparse
import fcntl
import json
import os
import subprocess
import time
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
    parser.add_argument('--feature-checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=600)
    parser.add_argument('--preview-frames', type=int, choices=[9, 41, 81], default=81)
    parser.add_argument('--learning-rate', type=float, default=.005)
    parser.add_argument('--content-weight', type=float, default=.2)
    parser.add_argument('--statistics-weight', type=float, default=.5)
    parser.add_argument('--style-weight', type=float, default=1.)
    parser.add_argument('--texture-weight', type=float, default=0.)
    parser.add_argument('--train-width', type=int, choices=[352, 528], default=352)
    args = parser.parse_args()
    require_lyra2_environment()
    resources = limit_lyra2_cpu()
    root = Path(os.environ['FLASHWORLD_DATA_ROOT']).resolve()
    output = args.output.resolve()
    if not output.is_relative_to(root / 'assets/lyra2_validation') or not 1 <= args.steps <= 5000:
        parser.error('Use data-root assets/lyra2_validation and a bounded step budget')
    check_storage(root, 3 * 1024**3)
    with (root / 'api.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        active = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid',
                                          '--format=csv,noheader,nounits'], text=True).strip()
        if active:
            raise RuntimeError('Coordinate existing GPU compute jobs before offline optimization')
        output.mkdir(mode=0o700, parents=True, exist_ok=False)
        execute(args, output, resources)


def execute(args, output: Path, resources: dict):
    import numpy as np
    import spz
    import torch
    from gsplat import rasterization
    from PIL import Image

    from backend.services.asset_manager import validate_scene
    from backend.services.scene_stylization.assets import (
        palette_transform,
        read_rgb,
        retain_inputs,
        write_rgb,
    )
    from backend.services.scene_stylization.features import (
        FrozenVGG,
        content_loss,
        feature_vectors,
        image_statistics_loss,
        nnfm_loss,
        total_variation,
    )
    from scripts.render_lyra2_comparison import load_cloud
    from scripts.style_appearance_evidence import export_evidence

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_float32_matmul_precision('high')
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    feature_lock = json.loads((Path(__file__).resolve().parents[1] / 'configs/appearance-feature-lock.json').read_text())
    if sha256_file(args.feature_checkpoint) != feature_lock['sha256']:
        raise ValueError('Use the pinned official feature checkpoint; inference never downloads weights')
    source = args.scene_dir.resolve()
    metadata = json.loads((source / 'metadata.json').read_text())
    validation = validate_scene(source / 'scene.ply', source / 'scene.spz')
    if validation['sh_degree'] != 0:
        raise ValueError('This initial appearance baseline supports SH0 only')
    if metadata['scene']['files']['scene.ply']['sha256'] != sha256_file(source / 'scene.ply'):
        raise ValueError('Scene metadata and source PLY disagree')
    height, width = metadata['parameters']['resolution'][1:]
    train_w = args.train_width
    train_h = train_w * height // width
    with np.load(args.cameras, allow_pickle=False) as archive:
        poses = archive['w2c_render'].copy()
        intrinsics = archive['intrinsics_vipe'].copy()
        exported_scale = float(archive['source_to_export_scale'])
    if exported_scale != metadata['camera']['reconstruction_to_export']['source_to_export_uniform_scale']:
        raise ValueError('Use exported cameras in the same coordinate system as the source PLY')
    if (not np.allclose(poses[0], metadata['camera']['reference_w2c'], atol=1e-6)
            or not np.allclose(intrinsics[0], metadata['camera']['generation_input_intrinsics_pixels'], atol=1e-6)):
        raise ValueError('Reconstruction camera does not match the source scene metadata')
    train_indices = np.linspace(0, len(poses) - 1, 24).round().astype(int).tolist()
    midpoints = [(a + b) // 2 for a, b in zip(train_indices[:-1], train_indices[1:], strict=True)]
    val_indices = [midpoints[i] for i in np.linspace(0, len(midpoints) - 1, 8).round().astype(int)]
    assert not set(train_indices) & set(val_indices)
    train_k = intrinsics.copy()
    train_k[:, 0] *= train_w / width
    train_k[:, 1] *= train_h / height
    poses_t = torch.tensor(poses, dtype=torch.float32, device='cuda')
    train_k_t = torch.tensor(train_k, dtype=torch.float32, device='cuda')
    native_k_t = torch.tensor(intrinsics, dtype=torch.float32, device='cuda')
    cloud = load_cloud(source / 'scene.ply')
    geometry = {key: cloud[key].detach() for key in ('means', 'quats', 'scales', 'opacities')}
    if any(tensor.requires_grad for tensor in geometry.values()):
        raise RuntimeError('Geometry must remain frozen')
    original_rgb = torch.tensor(read_rgb(source / 'scene.ply'), device='cuda').clamp_min(0)

    def render(colors, index, native=False, depth=False):
        image, alpha, _ = rasterization(
            **geometry, colors=colors, sh_degree=None, viewmats=poses_t[index:index+1],
            Ks=(native_k_t if native else train_k_t)[index:index+1],
            width=width if native else train_w, height=height if native else train_h,
            render_mode='RGB+ED' if depth else 'RGB', backgrounds=torch.ones(1, 3, device='cuda'),
            packed=False)
        return image, alpha

    encoder = FrozenVGG(args.feature_checkpoint).cuda()
    assert not any(parameter.requires_grad for parameter in encoder.parameters())
    with Image.open(args.style) as image:
        # Exclude thin scan borders; this removes the known red top-edge mark.
        rgb = image.convert('RGB')
        border = max(2, round(min(rgb.size) * .01))
        crop_box = [border, border, rgb.width - border, rgb.height - border]
        rgb = rgb.crop(crop_box)
        rgb = rgb.resize((round(rgb.width * train_h / rgb.height), train_h), Image.Resampling.LANCZOS)
        rgb.save(output / 'style-reference-crop.png')
        reference_array = np.asarray(rgb).astype(np.float32) / 255
    reference = torch.tensor(reference_array, device='cuda').permute(2, 0, 1)[None]
    with torch.no_grad():
        style_features = encoder(reference)
        bank = feature_vectors(style_features[11])
        sampled = torch.linspace(0, len(bank) - 1, min(2048, len(bank)), device='cuda').long()
        bank = bank[sampled].detach()
        shallow = torch.nn.functional.avg_pool2d(style_features[8], 2)
        texture_bank = feature_vectors(shallow)
        sampled = torch.linspace(0, len(texture_bank) - 1, min(4096, len(texture_bank)), device='cuda').long()
        texture_bank = texture_bank[sampled].detach()
        cache = {}
        for index in sorted(set(train_indices + val_indices)):
            image, alpha = render(original_rgb, index)
            image = image.clamp(0, 1).permute(0, 3, 1, 2)
            cache[index] = {'rgb': image, 'content': encoder(image)[18].detach(), 'alpha': alpha}
        pixels = torch.cat([cache[i]['rgb'].permute(0, 2, 3, 1).reshape(-1, 3)
                            for i in train_indices]).cpu().numpy()
    palette = palette_transform(original_rgb.cpu().numpy(), pixels, reference_array)
    palette_t = torch.tensor(palette, device='cuda')
    colors = torch.nn.Parameter(palette_t.clone())
    optimizer = torch.optim.Adam([colors], lr=args.learning_rate)
    generator = np.random.default_rng(42)
    history = []

    def losses(image, index):
        features = encoder(image)
        style = nnfm_loss(features[11], bank)
        texture = (nnfm_loss(torch.nn.functional.avg_pool2d(features[8], 2), texture_bank)
                   if args.texture_weight else style.new_zeros(()))
        content = content_loss(features[18], cache[index]['content'])
        stats = image_statistics_loss(image, reference)
        tv = total_variation(image)
        total = (args.style_weight * style + args.texture_weight * texture + args.content_weight * content
                 + args.statistics_weight * stats + .002 * tv
                 + .0001 * (colors - palette_t).square().mean())
        return total, {'nnfm': style, 'texture_nnfm': texture, 'content': content, 'statistics': stats, 'tv': tv}

    def evaluate(rgb):
        values = []
        with torch.no_grad():
            for index in val_indices:
                image, _ = render(rgb, index)
                _, parts = losses(image.clamp(0, 1).permute(0, 3, 1, 2), index)
                values.append({name: float(value) for name, value in parts.items()})
        return {key: float(np.mean([value[key] for value in values])) for key in values[0]}

    before = {'photo': evaluate(original_rgb), 'palette': evaluate(palette_t)}
    training_start = time.monotonic()
    for step in range(args.steps):
        index = int(generator.choice(train_indices))
        optimizer.zero_grad(set_to_none=True)
        image, _ = render(colors, index)
        loss, parts = losses(image.clamp(0, 1).permute(0, 3, 1, 2), index)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite appearance loss')
        loss.backward()
        if colors.grad is None or not torch.isfinite(colors.grad).all():
            raise ValueError('Missing or nonfinite color gradients')
        optimizer.step()
        with torch.no_grad():
            colors.clamp_(0, 1)
        if step % 25 == 0 or step + 1 == args.steps:
            record = {'step': step + 1, 'view': index, 'loss': float(loss.detach()),
                      **{name: float(value.detach()) for name, value in parts.items()},
                      'elapsed_seconds': time.monotonic() - training_start}
            history.append(record)
            print(json.dumps(record), flush=True)
            (output / 'progress.json').write_text(json.dumps(record) + '\n')
    torch.cuda.synchronize()
    training_seconds = time.monotonic() - training_start
    optimized = colors.detach()
    after = evaluate(optimized)
    exports = {}
    for label, values in (('palette', palette), ('optimized', optimized.cpu().numpy())):
        folder = output / label
        folder.mkdir()
        exports[label] = write_rgb(source / 'scene.ply', folder / 'scene.ply', values)
        decoded = spz.load_splat_from_ply(str(folder / 'scene.ply'), spz.UnpackOptions())
        spz.save_spz(decoded, spz.PackOptions(), str(folder / 'scene.spz'))
        exports[label]['validation'] = validate_scene(folder / 'scene.ply', folder / 'scene.spz')
        baseline_spz = spz.load_spz(str(source / 'scene.spz'), spz.UnpackOptions())
        actual_spz = spz.load_spz(str(folder / 'scene.spz'), spz.UnpackOptions())
        for field in ('positions', 'scales', 'rotations', 'alphas'):
            if not np.array_equal(np.asarray(getattr(baseline_spz, field)), np.asarray(getattr(actual_spz, field))):
                raise ValueError(f'Decoded SPZ frozen field changed: {field}')
        exports[label]['decoded_spz_geometry_identical'] = True
    np.save(output / 'painting_rgb.npy', optimized.cpu().numpy())
    palette_render = torch.tensor(read_rgb(output / 'palette/scene.ply'), device='cuda').clamp_min(0)
    optimized_render = torch.tensor(read_rgb(output / 'optimized/scene.ply'), device='cuda').clamp_min(0)
    round_trip_error = float((optimized_render - optimized).abs().max())
    if round_trip_error > 1e-6:
        raise ValueError('Exported PLY appearance differs from optimized colors')
    assert all(parameter.grad is None for parameter in encoder.parameters())
    assert all(value.grad is None for value in geometry.values())
    report = {'completed': False, 'method': 'frozen VGG16 NNFM + content + RGB statistics; color-only GS',
              'source_scene': str(source), 'source_files': validation['files'],
              'style_source_sha256': sha256_file(args.style), 'style_crop_xyxy': crop_box,
              'feature_checkpoint_sha256': sha256_file(args.feature_checkpoint),
              'camera_sha256': sha256_file(args.cameras), 'seed': 42, 'cpu_resources': resources,
              'parameters': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
              'train_resolution_hw': [train_h, train_w], 'native_resolution_hw': [height, width],
              'train_indices': train_indices, 'held_out_indices': val_indices,
              'history': history, 'held_out_before': before, 'held_out_after': after,
              'training_seconds': training_seconds, 'exports': exports,
              'frozen': ['positions', 'scale', 'rotation', 'opacity', 'count', 'order', 'cameras'],
              'color_order': 'source PLY vertex order', 'feature_network_frozen': True,
              'feature_network_gradients_absent': True, 'geometry_gradients_absent': True,
              'exported_ply_rgb_round_trip_max_error': round_trip_error,
              'software': {'torch': torch.__version__}, 'quality_metrics_are_training_objectives_not_ground_truth': True}
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    report['retained_inputs'] = retain_inputs(source, args.style, args.cameras, output)
    report['render_validation'] = export_evidence(render, original_rgb, palette_render, optimized_render,
                                                   output, args.preview_frames, len(poses), val_indices)
    report.update(completed=True, total_seconds=time.monotonic() - start,
                  peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved())
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: report[key] for key in ('completed', 'training_seconds', 'held_out_after',
                                                  'peak_gpu_allocated_bytes')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
