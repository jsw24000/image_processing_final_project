import numpy as np
import pytest
from plyfile import PlyData, PlyElement

from backend.services.scene_stylization.assets import (
    frozen_digest,
    palette_transform,
    read_rgb,
    write_rgb,
)


def test_color_export_freezes_geometry_opacity_and_order(tmp_path):
    fields = ['x', 'y', 'z', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity',
              'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3']
    data = np.zeros(7, dtype=[(name, '<f4') for name in fields])
    data['x'] = np.arange(7)
    data['opacity'] = np.arange(7) / 5
    source, output = tmp_path / 'source.ply', tmp_path / 'paint.ply'
    PlyData([PlyElement.describe(data, 'vertex')]).write(source)
    colors = np.random.default_rng(42).uniform(size=(7, 3)).astype(np.float32)
    result = write_rgb(source, output, colors)
    assert result['frozen_fields_identical']
    assert np.allclose(read_rgb(output), colors, atol=1e-7)
    changed = PlyData.read(output)['vertex'].data.copy()
    assert frozen_digest(changed) == frozen_digest(data)
    changed['x'][0] += 1
    assert frozen_digest(changed) != frozen_digest(data)
    with pytest.raises(FileExistsError):
        write_rgb(source, output, colors)


def test_palette_control_is_bounded_and_not_just_identity():
    rng = np.random.default_rng(4)
    content = rng.uniform(.1, .5, (64, 3)).astype(np.float32)
    style = rng.uniform(.6, .95, (64, 3)).astype(np.float32)
    result = palette_transform(content, content, style)
    assert np.isfinite(result).all() and result.min() >= 0 and result.max() <= 1
    assert result.mean() > content.mean()


def test_nnfm_chunking_preserves_loss_and_color_input_gradients():
    import torch
    from torch.nn import functional as F

    from backend.services.scene_stylization.features import nnfm_loss

    torch.manual_seed(8)
    image = torch.rand(1, 5, 4, 3, requires_grad=True)
    bank = torch.rand(9, 5)
    vectors = F.normalize(image.flatten(2).squeeze(0).T, dim=1)
    expected = (1 - (vectors @ F.normalize(bank, dim=1).T).max(dim=1).values).mean()
    actual = nnfm_loss(image, bank, chunk_size=3)
    assert torch.allclose(actual, expected)
    actual.backward()
    assert torch.isfinite(image.grad).all() and image.grad.abs().sum() > 0
