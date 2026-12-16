"""Export indexed dual SH0 colors with immutable, decoded-SPZ geometry checks."""
import json
import shutil
from pathlib import Path

from backend.services.asset_manager import ASSET_TYPES, sha256_file, validate_scene


def package_appearance(output: Path, fit: Path, source_job_id: str, gamma: float) -> dict:
    import numpy as np
    import spz
    from plyfile import PlyData

    from backend.services.scene_stylization.assets import SH0, frozen_digest

    photo_ply, painting_ply = output / 'scene.ply', fit / 'optimized/scene.ply'
    if frozen_digest(PlyData.read(str(photo_ply))['vertex'].data) != frozen_digest(
            PlyData.read(str(painting_ply))['vertex'].data):
        raise ValueError('Painting geometry or opacity changed')
    for name, src in [('painting.ply', painting_ply), ('painting.spz', fit / 'optimized/scene.spz'),
                      ('painting-preview.mp4', fit / 'painting.mp4')]:
        shutil.copyfile(src, output / name)
    validation = validate_scene(output / 'painting.ply', output / 'painting.spz')
    photo = spz.load_spz(str(output / 'scene.spz'), spz.UnpackOptions())
    painting = spz.load_spz(str(output / 'painting.spz'), spz.UnpackOptions())
    if photo.sh_degree != 0 or painting.sh_degree != 0:
        raise ValueError('Shared appearance contract requires SH0')
    for field in ('positions', 'scales', 'rotations', 'alphas'):
        if not np.array_equal(np.asarray(getattr(photo, field)), np.asarray(getattr(painting, field))):
            raise ValueError('Decoded SPZ point order or geometry differs: ' + field)
    points = np.asarray(photo.positions).reshape(-1, 3)
    count = len(points)
    # Independent PLY/SPZ order sanity check; export quantization is at most one millimeter in nominal units.
    original = PlyData.read(str(photo_ply))['vertex']
    ply_points = np.column_stack([original[f] for f in ('x', 'y', 'z')])
    error = float(np.max(np.abs(points-ply_points)))
    if error > .001 or count != validation['gaussian_count']:
        raise ValueError('Base SPZ does not retain the audited PLY index order')
    for cloud, name in [(photo, 'photo-colors.bin'), (painting, 'painting-colors.bin')]:
        rgb = np.asarray(cloud.colors).reshape(count, 3)*SH0+.5
        if not np.isfinite(rgb).all():
            raise ValueError('Nonfinite appearance')
        rgba = np.full((count, 4), 255, dtype=np.uint8)
        rgba[:, :3] = (rgb.clip(0, 1)*255).round().astype(np.uint8)
        rgba.tofile(output / name)
    low, high = np.percentile(points, [1, 99], axis=0)
    diagonal = float(np.linalg.norm(high-low))
    files = {n: {'bytes': (output / n).stat().st_size, 'sha256': sha256_file(output / n)}
             for n in ('scene.spz', 'painting.spz', 'photo-colors.bin', 'painting-colors.bin')}
    manifest = {'schema': 'shared-gaussian-appearance-v1', 'source_job_id': source_job_id,
                'gamma': gamma, 'profile': 'balanced' if gamma == .75 else 'custom',
                'gaussian_count': count, 'sh_degree': 0, 'base_geometry': 'scene.spz',
                'painting_scene': 'painting.spz', 'files': files,
                'colors': {'photo': 'photo-colors.bin', 'painting': 'painting-colors.bin',
                           'format': 'RGBA8', 'stride_bytes': 4, 'point_order': 'decoded base SPZ index',
                           'rgb_conversion': 'clamp(0.5 + 0.28209479177387814 * decoded_DC, 0, 1)',
                           'extra_srgb_transform': False, 'alpha': 'table A=255 is unused; preserve base Gaussian opacity'},
                'geometry_verified_equal': ['positions', 'scales', 'rotations', 'alphas', 'count', 'order'],
                'ply_to_spz_position_max_error': error, 'metric_scale': None,
                'interaction': {'space': 'base SplatMesh local coordinates', 'mode': 'soft_sphere',
                    'robust_bounds_p01_p99': [low.tolist(), high.tolist()], 'robust_diagonal': diagonal,
                    'default_radius': diagonal*.05, 'radius_fraction_range': [.005, .2], 'feather_fraction': .2,
                    'max_regions': 16, 'lod': 'disable unless a verified shared index mapping is implemented'}}
    (output / 'dual-appearance.json').write_text(json.dumps(manifest, indent=2)+'\n')
    labels = {'scene.spz': 'spz', 'scene.ply': 'ply', 'metadata.json': 'metadata',
              'preview.mp4': 'preview', 'painting.spz': 'painting_spz', 'painting.ply': 'painting_ply',
              'painting-preview.mp4': 'painting_preview', 'dual-appearance.json': 'appearance_manifest',
              'photo-colors.bin': 'photo_colors', 'painting-colors.bin': 'painting_colors'}
    assets = {labels.get(n, n.removesuffix('.png')): n for n in ASSET_TYPES if (output / n).is_file()}
    return {'model': 'lyra2_dmd', 'mode': 'appearance', 'gamma': gamma,
            'source_job_id': source_job_id, 'assets': assets}
