"""Export real Lyra Gaussians and cameras within the pinned SPZ v3 coordinate range."""
import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np

from backend.services.asset_manager import validate_scene
from scripts.download_lyra2_models import check_storage
from scripts.lyra2_resources import limit_lyra2_cpu

# Pinned libspz stores signed 24-bit positions with 12 fractional bits.
# Keep a full unit of margin below the positive representable endpoint.
SPZ_POSITION_LIMIT = 2047.0


def export_scene(reconstruction: Path, output: Path) -> dict:
    import spz
    from plyfile import PlyData, PlyElement

    started = time.monotonic()
    destinations = [output / name for name in
                    ("scene.ply", "scene.spz", "scene_cameras.npz", "coordinate_system.json")]
    if any(path.exists() for path in destinations):
        raise FileExistsError("Preserve existing exported assets before converting again")
    source = PlyData.read(reconstruction / "reconstructed_scene.ply", mmap="r")
    vertices = source["vertex"].data.copy()
    if not len(vertices):
        raise ValueError("Empty Gaussian scene")
    for field in vertices.dtype.names:
        if not np.isfinite(vertices[field]).all():
            raise ValueError("Nonfinite source Gaussian field")
    maximum = max(float(np.abs(vertices[field]).max()) for field in "xyz")
    divisor = 2. ** max(0, math.ceil(math.log2(max(maximum / SPZ_POSITION_LIMIT, 1.))))
    world_scale = 1. / divisor
    for field in "xyz":
        vertices[field] *= world_scale
    for index in range(3):
        vertices[f"scale_{index}"] += math.log(world_scale)
    # Uniformly scale means, physical Gaussian sizes and every camera translation.
    # Opacity, quaternion, normals and SH coefficients retain their encoding.
    PlyData([PlyElement.describe(vertices, "vertex")], text=False, byte_order="<",
            comments=source.comments).write(destinations[0])
    with np.load(reconstruction / "cameras.npz", allow_pickle=False) as archive:
        cameras = {key: archive[key].copy() for key in archive.files}
    for key, value in cameras.items():
        if key.startswith(("w2c", "c2w")):
            if value.shape[-2:] not in {(3, 4), (4, 4)}:
                raise ValueError("Unexpected camera pose layout")
            value[..., :3, 3] *= world_scale
    cameras["source_to_export_scale"] = np.asarray(world_scale)
    np.savez_compressed(destinations[2], **cameras)
    cloud = spz.load_splat_from_ply(str(destinations[0]), spz.UnpackOptions())
    spz.save_spz(cloud, spz.PackOptions(), str(destinations[1]))
    decoded = spz.load_spz(str(destinations[1]), spz.UnpackOptions())
    expected = np.asarray(cloud.positions, dtype=np.float32)
    actual = np.asarray(decoded.positions, dtype=np.float32)
    if expected.shape != actual.shape:
        raise ValueError("SPZ point count changed")
    error = float(np.abs(expected - actual).max())
    if error > 1 / 4096 + 1e-7:
        raise ValueError("SPZ coordinate round trip exceeded one quantization unit")
    transform = np.diag([world_scale, world_scale, world_scale, 1.])
    coordinates = {
        "source": "official reconstructed_scene.ply and reconstruction/cameras.npz",
        "exported_cameras": "scene_cameras.npz",
        "source_to_export_matrix": transform.tolist(),
        "source_to_export_uniform_scale": world_scale,
        "original_max_abs_position": maximum,
        "exported_max_abs_position": float(np.abs(expected).max()),
        "spz_position_fractional_bits": 12,
        "spz_position_max_absolute_error": error,
        "spz_log_scale_clipped_field_count": sum(
            int(((vertices[f"scale_{i}"] < -10) | (vertices[f"scale_{i}"] > 5.9375)).sum())
            for i in range(3)),
        "convention": "OpenCV cameras: +X right, +Y down, +Z forward",
        "metric_scale": None, "physical_world_up": None,
        "generation_to_reconstruction_transform": None,
        "limitation": "standard SPZ lossy scale/opacity/color/rotation quantization remains"}
    destinations[3].write_text(json.dumps(coordinates, indent=2) + "\n")
    validation = validate_scene(destinations[0], destinations[1])
    if validation["spz_version"] != 3:
        raise ValueError("Expected the existing SPZ v3 viewer contract")
    return {"scene": validation, "coordinate_system": coordinates,
            "export_and_validation_seconds": time.monotonic() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--repair-existing", action="store_true")
    args = parser.parse_args()
    limit_lyra2_cpu()
    root = Path(os.environ.get("FLASHWORLD_DATA_ROOT", "/data/3dsm/image_processing_final_project")).resolve()
    case = args.case.resolve()
    if not case.is_relative_to(root / "assets/lyra2_validation"):
        parser.error("Use an existing evaluation case on the project's data disk")
    check_storage(root, 3 * 1024**3)
    evaluation = json.loads((case / "evaluation.json").read_text())
    if not evaluation["pipeline_completed"]:
        raise ValueError("Repair requires a completed real video and reconstruction evaluation")
    if args.repair_existing:
        archived = case / "exports-before-range-fix"
        archived.mkdir(exist_ok=False)
        for name in ("scene.ply", "scene.spz", "scene_cameras.npz", "coordinate_system.json", "evaluation.json"):
            if (case / name).exists():
                shutil.move(case / name, archived / name)
    result = export_scene(case / "reconstruction", case)
    evaluation.update(scene=result["scene"], coordinate_system=result["coordinate_system"],
                      export_range_repair_seconds=result["export_and_validation_seconds"])
    (case / "evaluation.json").write_text(json.dumps(evaluation, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
