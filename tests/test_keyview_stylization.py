import numpy as np
import pytest

from backend.services.scene_stylization.keyviews import depth_controls
from scripts.download_keyview_models import proxy_session


def test_download_proxy_never_uses_ambient_proxy(monkeypatch):
    monkeypatch.setenv('https_proxy', 'http://wrong-proxy.invalid:7897')
    with pytest.raises(ValueError):
        proxy_session('')
    session = proxy_session('http://research-proxy.invalid:9000')
    assert session.trust_env is False
    assert session.proxies == {'http': 'http://research-proxy.invalid:9000',
                               'https': 'http://research-proxy.invalid:9000'}
    session.close()


def test_depth_controls_share_inverse_depth_scale_and_mask_invalid_pixels():
    depth = np.array([[1., 2.], [4., np.nan]], dtype=np.float32)
    alpha = np.array([[1., 1.], [1., 0.]], dtype=np.float32)
    controls, metadata = depth_controls([depth, depth.copy()], [alpha, alpha.copy()])
    assert np.array_equal(controls[0], controls[1])
    assert controls[0][0, 0] > controls[0][0, 1] > controls[0][1, 0]
    assert controls[0][1, 1] == 0 and metadata['metric_scale'] is None
    with pytest.raises(ValueError):
        depth_controls([depth], [np.zeros_like(alpha)])
