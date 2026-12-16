import numpy as np
import pytest
import torch

from backend.services.scene_stylization.selection import (
    accept_first_anchor,
    densify_keyviews,
    select_keyviews,
)
from backend.services.scene_stylization.supervision import masked_rgb_loss


def test_selection_excludes_blur_and_separates_original_video_indices():
    records = [{'index': i, 'video_sharpness': 200.+i, 'scene_sharpness': 100.+i,
                'reliable_fraction': .3} for i in range(0, 321, 4)]
    records[40].update(video_sharpness=0., scene_sharpness=0.)
    selected = select_keyviews(records, 321)
    train, held = selected['train_indices'], selected['held_out_indices']
    assert train and held and not set(train) & set(held)
    assert 160 not in train + held
    assert all(0 <= i < 321 for i in train + held)
    assert all(next(r['eligible'] for r in records if r['index'] == i) for i in train + held)
    dense = densify_keyviews(selected)
    assert dense['held_out_indices'] == held
    assert set(train).issubset(dense['train_indices']) and 160 not in dense['train_indices']
    assert not set(dense['train_indices']) & set(held)
    records[0]['index'] = 321
    with pytest.raises(ValueError):
        select_keyviews(records, 321)


def test_masked_rgb_loss_does_not_optimize_unreliable_pixels():
    actual = torch.full((1, 3, 4, 4), .5, requires_grad=True)
    mask = torch.zeros((1, 1, 4, 4))
    mask[:, :, :2] = 1
    loss = masked_rgb_loss(actual, torch.zeros_like(actual), mask)
    loss.backward()
    assert torch.isfinite(actual.grad).all()
    assert torch.count_nonzero(actual.grad[:, :, :2]) > 0
    assert torch.count_nonzero(actual.grad[:, :, 2:]) == 0
    with pytest.raises(ValueError):
        masked_rgb_loss(actual, torch.zeros_like(actual), torch.zeros_like(mask))
    assert np.isfinite(float(loss.detach()))


def test_first_anchor_requires_video_detail_even_when_gs_is_soft():
    record = {'video_sharpness': 2080., 'video_reblur_ratio': 88., 'scene_sharpness': 102.,
              'reliable_fraction': .4}
    assert accept_first_anchor(record, 2647.)
    assert not accept_first_anchor({**record, 'video_reblur_ratio': 2.}, 2647.)
    assert not accept_first_anchor({**record, 'video_sharpness': 100.}, 2647.)
    assert not accept_first_anchor({**record, 'reliable_fraction': 0.}, 2647.)
