import numpy as np
import pytest
from plyfile import PlyData

from backend.services.asset_manager import validate_scene
from backend.services.world_generation.ply_export import export_scene, export_standard_ply


def test_standard_gaussian_layout_preserves_sh_channels(tmp_path):
    # Known coefficients expose coefficient-major vs channel-major ordering bugs.
    scene = np.zeros((2, 38), dtype=np.float32)
    scene[:, :3] = [1, 2, 3]
    scene[:, 3] = 0.5
    scene[:, 4:7] = 0.1
    scene[:, 7] = 1
    scene[:, 11:] = np.arange(27)
    path = tmp_path / "scene.ply"
    export_standard_ply(scene, path, normalization_scale=2)
    points = PlyData.read(path)["vertex"]
    assert len(points) == 2 and np.allclose(points["z"], 6)
    assert points["f_dc_2"][0] == 2
    assert points["f_rest_0"][0] == 3
    assert points["f_rest_8"][0] == 4
    assert points["f_rest_16"][0] == 5
    assert points["rot_0"][0] == 1
    assert np.allclose(points["scale_0"], np.log(0.2))


def test_spz_roundtrip_preserves_gaussian_orientation_and_sh(tmp_path):
    spz = pytest.importorskip("spz", reason="Full SPZ bindings are installed in the model environment")
    scene = np.zeros((2, 38), dtype=np.float32)
    scene[:, :3] = [[0.1, 0.2, -0.3], [0.2, -0.1, -0.5]]
    scene[:, 3] = 0.5
    scene[:, 4:7] = [0.1, 0.2, 0.3]
    scene[:, 7:11] = [0.7, 0.2, 0.3, 0.6]
    scene[:, 7:11] /= np.linalg.norm(scene[:, 7:11], axis=1)[:, None]
    scene[:, 11:] = np.arange(27) * 0.01
    export_scene(scene, tmp_path, normalization_scale=2)
    uncompressed = spz.load_splat_from_ply(str(tmp_path / "scene.ply"), spz.UnpackOptions())
    np.testing.assert_allclose(np.asarray(uncompressed.colors).reshape(2, 3), scene[:, 11:14])
    np.testing.assert_allclose(np.asarray(uncompressed.sh).reshape(2, 24), scene[:, 14:])
    cloud = spz.load_spz(str(tmp_path / "scene.spz"), spz.UnpackOptions())
    assert cloud.num_points == 2 and cloud.sh_degree == 2
    np.testing.assert_allclose(np.asarray(cloud.positions).reshape(2, 3), scene[:, :3] * 2, atol=1 / 2048)
    expected = scene[:, [8, 9, 10, 7]]  # standard wxyz -> SPZ xyzw
    actual = np.asarray(cloud.rotations).reshape(2, 4)
    assert np.all(np.abs((expected * actual).sum(axis=1)) > 0.9995)
    # SPZ packs DC as round((0.5 + 0.15 * coefficient) * 255).
    np.testing.assert_allclose(np.asarray(cloud.colors).reshape(2, 3), scene[:, 11:14],
                               atol=0.5 / (255 * 0.15) + 1e-6)
    np.testing.assert_allclose(np.asarray(cloud.sh).reshape(2, 24), scene[:, 14:], atol=0.07)
    checked = validate_scene(tmp_path / "scene.ply", tmp_path / "scene.spz")
    assert checked["gaussian_count"] == 2 and checked["spz_version"] == 3
