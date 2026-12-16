import numpy as np
import pytest
from PIL import Image

from scripts.prepare_lyra2_inputs import build_trajectory, prepare_image
from scripts.run_lyra2 import da3_process_resolution


@pytest.mark.parametrize("shape,ratio,expected", [
    ([512, 512], 2, 504), ([512, 512], 4, 504),
    ([480, 704], 2, 704), ([480, 704], 4, 704),
    ([480, 832], 2, 832), ([480, 832], 4, 784),
])
def test_reconstruction_resolution_preserves_native_landscape_and_matches_gs_grid(shape, ratio, expected):
    assert da3_process_resolution(shape, ratio) == expected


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


@pytest.mark.parametrize("source_size,target", [((640, 1040), (512, 512)),
    ((3000, 400), (704, 480)), ((400, 3000), (512, 512)), ((800, 800), (512, 512)),
    ((1024, 688), (704, 480)), ((200, 100), (832, 480))])
def test_affine_retains_full_image_without_borders_and_transforms_intrinsics(tmp_path, source_size, target):
    w, h = source_size
    # Coordinate ramps expose replicated columns/rows and incorrect crop origins.
    pixels = np.zeros((h, w, 3), dtype=np.uint8)
    pixels[..., 0] = np.linspace(0, 255, w).astype(np.uint8)[None, :]
    pixels[..., 1] = np.linspace(0, 255, h).astype(np.uint8)[:, None]
    source = tmp_path / "input.png"
    Image.fromarray(pixels).save(source)
    result, k, metadata, encoding = prepare_image(source, width=target[0], height=target[1])
    assert result.size == target and encoding == "PNG"
    assert metadata["padding_ltrb"] == [0, 0, 0, 0] and metadata["padding_mode"] == "none"
    left, top, right, bottom = metadata["crop_xyxy"]
    assert [left, top, right, bottom] == [0, 0, w, h]
    transform = np.asarray(metadata["source_to_model_pixels"])
    np.testing.assert_allclose(transform @ [left, top, 1], [0, 0, 1], atol=1e-10)
    np.testing.assert_allclose(transform @ [right, bottom, 1], [*target, 1], atol=1e-10)
    np.testing.assert_allclose([transform[0, 0], transform[1, 1]], [target[0]/w, target[1]/h])
    np.testing.assert_allclose(k[:2, 2], np.asarray(target)/2)
    actual = np.asarray(result)
    assert actual[actual.shape[0]//2, 0, 0] < actual[actual.shape[0]//2, 10, 0]
    assert actual[0, actual.shape[1]//2, 1] < actual[10, actual.shape[1]//2, 1]
    assert metadata["retained_area_fraction"] == 1.0


def test_portrait_affine_preserves_all_content_without_side_bands(tmp_path):
    source = tmp_path / "tall.png"
    Image.new("RGB", (640, 1040), "green").save(source)
    _, _, metadata, _ = prepare_image(source, width=512, height=512)
    assert metadata["crop_xyxy"] == [0, 0, 640, 1040]
    assert metadata["retained_area_fraction"] == 1.0
    assert metadata["aspect_stretch_x_over_y"] == pytest.approx(1040/640)
