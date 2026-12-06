"""Standard 3DGS PLY layout (DC + channel-major f_rest, log scales/logits)."""
import numpy as np
from plyfile import PlyData, PlyElement


def export_standard_ply(gaussians: np.ndarray, path, normalization_scale: float):
    # Upstream scene columns: xyz, activated opacity, activated scales, wxyz,
    # coefficient-major SH. Upstream's PLY exporter calls every SH column f_dc;
    # a conventional 3DGS loader instead needs 3 DCs and channel-major f_rest.
    sh = gaussians[:, 11:].reshape(len(gaussians), -1, 3)
    rest = sh[:, 1:, :].transpose(0, 2, 1).reshape(len(gaussians), -1)
    names = (["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)] +
             [f"f_rest_{i}" for i in range(rest.shape[1])] + ["opacity"] +
             [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])
    records = np.empty(len(gaussians), dtype=[(name, "f4") for name in names])
    for i, name in enumerate(("x", "y", "z")):
        records[name] = gaussians[:, i] * normalization_scale
    for name in ("nx", "ny", "nz"):
        records[name] = 0
    for i in range(3):
        records[f"f_dc_{i}"] = sh[:, 0, i]
    for i in range(rest.shape[1]):
        records[f"f_rest_{i}"] = rest[:, i]
    opacity = gaussians[:, 3]
    records["opacity"] = np.log(opacity / (1 - opacity))
    for i in range(3):
        records[f"scale_{i}"] = np.log(gaussians[:, 4 + i] * normalization_scale + 1e-8)
    for i in range(4):
        records[f"rot_{i}"] = gaussians[:, 7 + i]
    PlyData([PlyElement.describe(records, "vertex")], text=False, byte_order="<").write(str(path))


def export_scene(gaussians: np.ndarray, output_dir, normalization_scale: float):
    import spz

    ply = output_dir / "scene.ply"
    export_standard_ply(gaussians, ply, normalization_scale)
    # The pinned upstream Python SPZ exporter permutes wxyz incorrectly. Use
    # SPZ's own standard-PLY converter to map wxyz -> xyzw and SH channels.
    cloud = spz.load_splat_from_ply(str(ply), spz.UnpackOptions())
    if cloud.num_points != len(gaussians):
        raise ValueError("SPZ PLY reader returned an inconsistent point count")
    spz.save_spz(cloud, spz.PackOptions(), str(output_dir / "scene.spz"))
