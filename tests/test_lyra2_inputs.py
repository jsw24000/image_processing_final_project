import numpy as np
import pytest
from PIL import Image

from scripts.prepare_lyra2_inputs import build_trajectory, prepare_image
from scripts.run_lyra2 import da3_process_resolution


def test_square_reconstruction_depth_and_feature_grids_match():
    square = da3_process_resolution([512, 512])
    assert square % 14 == 0
    assert len(range(0, square, 4)) == square // 4
    # The old default has one more strided depth sample than pooled features.
    assert len(range(0, 518, 4)) != 518 // 4
    assert da3_process_resolution([480, 704]) == 518


@pytest.mark.parametrize("degrees", [60, 90, 180])
def test_wide_orbit_keeps_first_pose_and_continuous_look_at_center(degrees):
    depth = 2.
    w2c, k = build_trajectory("orbit", 321, depth, np.eye(3), orbit_degrees=degrees)
    c2w = np.linalg.inv(w2c)
    np.testing.assert_allclose(w2c[0], np.eye(4), atol=1e-6)
    target = np.array([0., 0., depth])
    forward = c2w[:, :3, 2]
    expected = target - c2w[:, :3, 3]
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    np.testing.assert_allclose(forward, expected, atol=1e-6)
    assert np.max(np.linalg.norm(np.diff(c2w[:, :3, 3], axis=0), axis=1)) < .04
    assert w2c.shape == (321, 4, 4) and k.shape == (321, 3, 3)


def test_larger_bounded_orbit_has_real_translation_and_keeps_scene_center():
    w2c, _ = build_trajectory("orbit", 161, 4., np.eye(3), orbit_degrees=30)
    c2w = np.linalg.inv(w2c)
    center = np.array([0., 0., 4.])
    rays = center - c2w[:, :3, 3]
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    np.testing.assert_allclose(rays, c2w[:, :3, 2], atol=1e-6)
    assert c2w[-1, 0, 3] == pytest.approx(2.)
    with pytest.raises(ValueError):
        build_trajectory("orbit", 161, 4., np.eye(3), orbit_degrees=360)


def test_lookback_is_smooth_translation_with_a_rear_facing_end():
    w2c, _ = build_trajectory("lookback", 481, 2., np.eye(3))
    c2w = np.linalg.inv(w2c)
    np.testing.assert_allclose(w2c[0], np.eye(4), atol=1e-6)
    np.testing.assert_allclose(c2w[-1, :3, 3], [0, 0, 1.2], atol=1e-6)
    np.testing.assert_allclose(c2w[-1, :3, 2], [0, 0, -1], atol=1e-6)
    np.testing.assert_allclose(np.linalg.det(c2w[:, :3, :3]), 1, atol=1e-6)
    assert np.max(np.linalg.norm(np.diff(c2w[:, :3, 3], axis=0), axis=1)) < .005


@pytest.mark.parametrize("preset", ["landscape", "lateral", "forward", "orbit"])
def test_trajectory_has_real_translation_and_identity_start(preset):
    k = np.array([[500., 0., 416.], [0., 500., 240.], [0., 0., 1.]])
    w2c, intrinsics = build_trajectory(preset, 81, 10., k)
    c2w = np.linalg.inv(w2c)
    np.testing.assert_allclose(c2w[0], np.eye(4), atol=1e-6)
    np.testing.assert_allclose(np.linalg.det(c2w[:, :3, :3]), 1, atol=1e-6)
    np.testing.assert_allclose(intrinsics, np.broadcast_to(k, (81, 3, 3)))
    assert np.linalg.norm(c2w[-1, :3, 3] - c2w[0, :3, 3]) > 2
    if preset == "forward":
        point = np.array([0., 0., 10., 1.])
        assert (w2c[-1] @ point)[2] < (w2c[0] @ point)[2]
        assert c2w[-1, 2, 3] > 0
    elif preset == "lateral":
        np.testing.assert_allclose(c2w[:, :3, :3], np.broadcast_to(np.eye(3), (81, 3, 3)))
        assert c2w[-1, 0, 3] > 0


@pytest.mark.parametrize("frames", [0, 80, 82, 160])
def test_frame_count_must_match_autoregressive_chunks(frames):
    with pytest.raises(ValueError, match="1 \\+ 80k"):
        build_trajectory("forward", frames, 1., np.eye(3))


def test_padding_preserves_composition_and_transforms_intrinsics(tmp_path):
    source = tmp_path / "wide.png"
    pixels = np.zeros((100, 200, 3), dtype=np.uint8)
    pixels[:50] = [200, 30, 10]
    pixels[50:] = [10, 40, 180]
    Image.fromarray(pixels).save(source)
    result, k, metadata, encoding = prepare_image(source)
    assert result.size == (832, 480) and encoding == "PNG"
    assert metadata["crop_xyxy"] == [0, 0, 200, 100]
    assert metadata["padding_ltrb"] == [0, 32, 0, 32]
    np.testing.assert_allclose(k[:2, 2], [416, 240])
    actual = np.asarray(result)
    np.testing.assert_array_equal(actual[0], actual[32])
    np.testing.assert_array_equal(actual[-1], actual[-33])
    assert metadata["source_camera_calibration"] is None


def test_near_landscape_aspect_preserves_edges_with_minimal_padding(tmp_path):
    source = tmp_path / "landscape.png"
    Image.new("RGB", (1024, 688), "green").save(source)
    result, k, metadata, _ = prepare_image(source, width=704, height=480)
    assert result.size == (704, 480)
    assert metadata["crop_xyxy"] == [0, 0, 1024, 688]
    assert metadata["padding_ltrb"] == [0, 3, 0, 4]
    transform = np.asarray(metadata["source_to_model_pixels"])
    np.testing.assert_allclose(transform @ [0, 0, 1], [0, 3, 1])
    np.testing.assert_allclose(transform @ [1024, 688, 1], [704, 476, 1])
    assert k[0, 0] > 0 and k[1, 1] > 0
