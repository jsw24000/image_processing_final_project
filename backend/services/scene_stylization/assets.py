"""Preserve all conventional Gaussian fields except the three SH0 colors."""
import hashlib
import shutil
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

SH0 = 0.28209479177387814
COLOR_FIELDS = ("f_dc_0", "f_dc_1", "f_dc_2")


def frozen_digest(vertices: np.ndarray) -> str:
    digest = hashlib.sha256()
    for name in vertices.dtype.names:
        if name not in COLOR_FIELDS:
            digest.update(name.encode())
            digest.update(np.ascontiguousarray(vertices[name]).tobytes())
    return digest.hexdigest()


def read_rgb(path: Path) -> np.ndarray:
    data = PlyData.read(path, mmap="r")["vertex"].data
    if any(name.startswith("f_rest_") for name in data.dtype.names):
        raise ValueError("This baseline explicitly supports SH0 scenes only")
    return np.stack([data[name] for name in COLOR_FIELDS], axis=1) * SH0 + .5


def write_rgb(source: Path, destination: Path, rgb: np.ndarray) -> dict:
    if destination.exists():
        raise FileExistsError("Preserve previous appearance exports")
    ply = PlyData.read(source, mmap="r")
    original = ply["vertex"].data
    if rgb.shape != (len(original), 3) or not np.isfinite(rgb).all():
        raise ValueError("Colors must be finite RGB in unchanged Gaussian order")
    if rgb.min() < 0 or rgb.max() > 1:
        raise ValueError("Appearance RGB must be in [0, 1]")
    output = original.copy()
    for index, name in enumerate(COLOR_FIELDS):
        output[name] = (rgb[:, index] - .5) / SH0
    PlyData([PlyElement.describe(output, "vertex")], text=False, byte_order="<",
            comments=ply.comments).write(destination)
    actual = PlyData.read(destination, mmap="r")["vertex"].data
    before, after = frozen_digest(original), frozen_digest(actual)
    if before != after or len(actual) != len(original):
        raise ValueError("Frozen Gaussian fields changed during export")
    return {"gaussian_count": len(actual), "frozen_fields_sha256": before,
            "frozen_fields_identical": True, "mutable_fields": list(COLOR_FIELDS)}


def palette_transform(colors: np.ndarray, content_pixels: np.ndarray,
                      reference_pixels: np.ndarray, strength: float = .8) -> np.ndarray:
    """Global RGB mean/std matching: explicitly a simple image-statistics control."""
    content = content_pixels.reshape(-1, 3)
    reference = reference_pixels.reshape(-1, 3)
    gain = reference.std(0) / np.maximum(content.std(0), .03)
    gain = np.clip(gain, .25, 4.)
    transformed = (colors - content.mean(0)) * gain + reference.mean(0)
    return np.clip(colors * (1 - strength) + transformed * strength, 0, 1).astype(np.float32)


def retain_inputs(source: Path, style: Path, cameras: Path, output: Path) -> dict:
    """Make the result usable after the API prunes the original job directory."""
    from backend.services.asset_manager import sha256_file

    files = {'source_scene.spz': source / 'scene.spz', 'scene_cameras.npz': cameras,
             'source_metadata.json': source / 'metadata.json',
             f'reference_original{style.suffix.lower()}': style}
    photo = source.parent / 'upload.png'
    if photo.is_file():
        files['source_photo.png'] = photo
    retained = {}
    for name, path in files.items():
        destination = output / name
        if destination.exists():
            raise FileExistsError('Preserve previously retained inputs')
        shutil.copyfile(path, destination)
        digest = sha256_file(path)
        if sha256_file(destination) != digest:
            raise ValueError('Retained input checksum mismatch')
        retained[name] = {'sha256': digest, 'bytes': destination.stat().st_size}
    return retained
