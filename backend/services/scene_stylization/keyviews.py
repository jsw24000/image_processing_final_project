"""Structure controls for reference-guided 2D key-view experiments."""
import numpy as np


def depth_controls(depths: list[np.ndarray], alphas: list[np.ndarray]) -> tuple[list[np.ndarray], dict]:
    if not depths or len(depths) != len(alphas):
        raise ValueError('Matching depth and alpha views are required')
    if any(depth.ndim != 2 or depth.shape != alpha.shape
           for depth, alpha in zip(depths, alphas, strict=True)):
        raise ValueError('Depth and alpha dimensions differ')
    masks = [(np.isfinite(depth) & (depth > 0) & np.isfinite(alpha) & (alpha > .9))
             for depth, alpha in zip(depths, alphas, strict=True)]
    values = np.concatenate([1. / depth[mask] for depth, mask in zip(depths, masks, strict=True)])
    if values.size < 4:
        raise ValueError('Insufficient reliable rendered depth')
    low, high = np.percentile(values, [1, 99])
    if not np.isfinite(high - low) or high <= low:
        raise ValueError('Degenerate inverse-depth control range')
    controls = []
    for depth, mask in zip(depths, masks, strict=True):
        normalized = np.zeros_like(depth, dtype=np.float32)
        normalized[mask] = np.clip((1. / depth[mask] - low) / (high - low), 0, 1)
        controls.append((normalized * 255).round().astype(np.uint8))
    return controls, {'space': 'relative inverse exported-camera depth; white near, black far',
                      'global_inverse_depth_p1': float(low), 'global_inverse_depth_p99': float(high),
                      'shared_range_across_views': True, 'minimum_alpha': .9, 'metric_scale': None}
