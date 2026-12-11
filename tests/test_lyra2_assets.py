"""Real CPU PLY/SPZ serialization and camera consistency; no model inference."""
import numpy as np
import pytest
import spz
from plyfile import PlyData, PlyElement

from scripts.export_lyra2_scene import export_scene


def test_large_coordinates_survive_spz_with_consistent_gaussians_and_cameras(tmp_path):
    reconstruction, output = tmp_path / "reconstruction", tmp_path / "export"
    reconstruction.mkdir()
    output.mkdir()
    fields = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2",
              "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    vertices = np.zeros(3, dtype=[(field, "f4") for field in fields])
    vertices["x"], vertices["y"], vertices["z"] = [-50, 200, 500], [0, 10, -60], [30, 2050, 5944.7]
    vertices["rot_0"], vertices["opacity"] = 1, 1
    for index in range(3):
        vertices[f"scale_{index}"] = index - 1
    source = reconstruction / "reconstructed_scene.ply"
    PlyData([PlyElement.describe(vertices, "vertex")], text=False).write(source)
    w2c = np.eye(4, dtype=np.float32)[None]
    w2c[0, :3, 3] = [-2, 1, 3]
    intrinsics = np.array([[[500, 0, 416], [0, 500, 240], [0, 0, 1]]], dtype=np.float32)
    np.savez(reconstruction / "cameras.npz", w2c_render=w2c, intrinsics_vipe=intrinsics)

    # Reproduce the actual default-writer overflow before checking the repair.
    raw = spz.load_splat_from_ply(str(source), spz.UnpackOptions())
    spz.save_spz(raw, spz.PackOptions(), str(tmp_path / "overflow.spz"))
    overflow = spz.load_spz(str(tmp_path / "overflow.spz"), spz.UnpackOptions())
    assert np.abs(np.asarray(raw.positions) - np.asarray(overflow.positions)).max() >= 4095

    report = export_scene(reconstruction, output)
    assert report["scene"]["gaussian_count"] == 3
    assert report["scene"]["spz_version"] == 3
    assert report["coordinate_system"]["spz_position_max_absolute_error"] <= 1 / 4096 + 1e-7
    result = PlyData.read(output / "scene.ply")["vertex"].data
    scale = report["coordinate_system"]["source_to_export_uniform_scale"]
    with np.load(output / "scene_cameras.npz", allow_pickle=False) as cameras:
        old_xyz = np.column_stack([vertices[field] for field in "xyz"])
        new_xyz = np.column_stack([result[field] for field in "xyz"])

        def project(points, pose):
            camera = points @ pose[:3, :3].T + pose[:3, 3]
            pixels = camera @ intrinsics[0].T
            return pixels[:, :2] / pixels[:, 2:]

        np.testing.assert_allclose(project(old_xyz, w2c[0]),
                                   project(new_xyz, cameras["w2c_render"][0]), atol=1e-4)
        np.testing.assert_array_equal(intrinsics, cameras["intrinsics_vipe"])
    for index in range(3):
        np.testing.assert_allclose(np.exp(result[f"scale_{index}"]),
                                   np.exp(vertices[f"scale_{index}"]) * scale, rtol=1e-6)
    for field in ("opacity", "rot_0", "rot_1", "rot_2", "rot_3", "f_dc_0", "f_dc_1", "f_dc_2"):
        np.testing.assert_array_equal(vertices[field], result[field])
    np.testing.assert_array_equal(vertices, PlyData.read(source)["vertex"].data)


def test_export_refuses_to_replace_an_existing_asset(tmp_path):
    (tmp_path / "scene.spz").write_bytes(b"retained")
    with pytest.raises(FileExistsError):
        export_scene(tmp_path / "reconstruction", tmp_path)
    assert (tmp_path / "scene.spz").read_bytes() == b"retained"
