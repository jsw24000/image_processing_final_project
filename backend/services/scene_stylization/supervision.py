"""Robust appearance losses restricted to reliable fixed-geometry pixels."""
from torch.nn import functional as F


def masked_rgb_loss(actual, target, mask):
    if actual.shape != target.shape or mask.shape != actual[:, :1].shape:
        raise ValueError('RGB and mask grids disagree')
    mass = mask.sum()
    if mass <= 0:
        raise ValueError('No reliable pixels for appearance supervision')
    return (((actual - target).square() + 1e-6).sqrt() * mask).sum() / (3 * mass)


def masked_feature_loss(actual, target, mask):
    weight = F.interpolate(mask, size=actual.shape[-2:], mode='area')
    distance = 1 - F.cosine_similarity(actual, target, dim=1, eps=1e-8)
    return (distance * weight[:, 0]).sum() / weight.sum().clamp_min(1)
