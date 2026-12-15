"""Frozen ImageNet features and bounded NNFM losses; no image generator."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class FrozenVGG(nn.Module):
    def __init__(self, checkpoint: Path):
        super().__init__()
        from torchvision.models.vgg import cfgs, make_layers

        self.features = make_layers(cfgs['D'])[:19]
        weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
        prefix = 'features.'
        weights = {key[len(prefix):]: value for key, value in weights.items()
                   if key.startswith(prefix) and int(key.split('.')[1]) < 19}
        self.features.load_state_dict(weights, strict=True)
        self.register_buffer('mean', torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer('std', torch.tensor([.229, .224, .225])[None, :, None, None])
        self.requires_grad_(False)
        self.eval()

    def forward(self, rgb):
        value = (rgb - self.mean) / self.std
        result = {}
        for index, layer in enumerate(self.features):
            value = layer(value)
            if index in (8, 11, 18):
                result[index] = value
        return result


def feature_vectors(feature):
    return feature.flatten(2).squeeze(0).transpose(0, 1)


def nnfm_loss(content, style_bank, chunk_size: int = 1024):
    """Cosine nearest-neighbor matching; never allocate a per-Gaussian feature matrix."""
    vectors = F.normalize(feature_vectors(content), dim=1, eps=1e-8)
    bank = F.normalize(style_bank, dim=1, eps=1e-8)
    values = [(1 - (chunk @ bank.T).max(dim=1).values).sum()
              for chunk in vectors.split(chunk_size)]
    return torch.stack(values).sum() / len(vectors)


def content_loss(actual, expected):
    return (1 - F.cosine_similarity(actual, expected, dim=1, eps=1e-8)).mean()


def image_statistics_loss(actual, reference):
    dims = (0, 2, 3)
    return ((actual.mean(dims) - reference.mean(dims)).square().mean()
            + (actual.std(dims, unbiased=False) - reference.std(dims, unbiased=False)).square().mean())


def total_variation(image):
    return ((image[:, :, 1:] - image[:, :, :-1]).abs().mean()
            + (image[:, :, :, 1:] - image[:, :, :, :-1]).abs().mean())
