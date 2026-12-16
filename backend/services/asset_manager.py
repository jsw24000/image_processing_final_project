"""Allowlisted assets and validation shared by inference and HTTP clients."""
import gzip
import hashlib
import struct
from pathlib import Path

ASSET_TYPES = {
    "painting.spz": "application/octet-stream",
    "painting.ply": "application/octet-stream",
    "painting-preview.mp4": "video/mp4",
    "dual-appearance.json": "application/json",
    "photo-colors.bin": "application/octet-stream",
    "painting-colors.bin": "application/octet-stream",
    "scene.spz": "application/octet-stream",
    "scene.ply": "application/octet-stream",
    "metadata.json": "application/json",
    "preview.mp4": "video/mp4",
    "input.png": "image/png",
    "view_input.png": "image/png",
    "view_start.png": "image/png",
    "view_end.png": "image/png",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_scene(ply_path: Path, spz_path: Path) -> dict:
    import numpy as np
    import spz
    from plyfile import PlyData

    ply = PlyData.read(str(ply_path), mmap="r")["vertex"]
    cloud = spz.load_spz(str(spz_path), spz.UnpackOptions())
    count = len(ply)
    if count == 0 or len(cloud.positions) != count * 3:
        raise ValueError("Empty or inconsistent Gaussian files")
    for field in ply.data.dtype.names:
        if not np.isfinite(ply[field]).all():
            raise ValueError(f"Nonfinite Gaussian field: {field}")
    if not np.isfinite(np.asarray(cloud.positions)).all():
        raise ValueError("Invalid SPZ positions")
    with gzip.open(spz_path, "rb") as stream:
        magic, spz_version, spz_count = struct.unpack("<III", stream.read(12))
    if magic != 0x5053474E or spz_count != count:
        raise ValueError("SPZ header disagrees with the parsed Gaussian scene")
    return {
        "gaussian_count": count,
        "sh_degree": cloud.sh_degree,
        "spz_version": spz_version,
        "ply_fields": list(ply.data.dtype.names),
        "files": {path.name: {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
                  for path in (ply_path, spz_path)},
    }
