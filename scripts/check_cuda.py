"""Execute CUDA matmul, native FP8 and gsplat rasterization on the real GPU."""
import json

import torch
from gsplat import rasterization


def main():
    assert torch.cuda.is_available()
    capability = torch.cuda.get_device_capability()
    assert "sm_120" in torch.cuda.get_arch_list(), "PyTorch wheel must include Blackwell kernels"
    device = "cuda:0"
    a = torch.randn(16, 32, device=device, dtype=torch.bfloat16)
    b = torch.randn(32, 16, device=device, dtype=torch.bfloat16)
    assert torch.isfinite(a @ b).all()
    fp8 = torch._scaled_mm(a.to(torch.float8_e4m3fn), b.T.contiguous().to(torch.float8_e4m3fn).T,
                           scale_a=torch.ones((), device=device), scale_b=torch.ones((), device=device),
                           out_dtype=torch.bfloat16)
    assert torch.isfinite(fp8).all()
    means = torch.tensor([[0., 0., 3.]], device=device)
    quat = torch.tensor([[1., 0., 0., 0.]], device=device)
    rgb, alpha, _ = rasterization(means, quat, torch.full((1, 3), .1, device=device),
                                  torch.ones(1, device=device), torch.tensor([[1., 0., 0.]], device=device),
                                  torch.eye(4, device=device)[None],
                                  torch.tensor([[[100., 0., 32.], [0., 100., 32.], [0., 0., 1.]]], device=device),
                                  64, 64)
    torch.cuda.synchronize()
    assert torch.isfinite(rgb).all() and alpha.max() > 0
    print(json.dumps({"torch": torch.__version__, "cuda": torch.version.cuda,
                      "capability": capability, "gpu": torch.cuda.get_device_name(),
                      "fp8": "passed", "gsplat_rasterization": "passed"}, indent=2))


if __name__ == "__main__":
    main()
