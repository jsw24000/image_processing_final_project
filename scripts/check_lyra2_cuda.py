"""Exercise real CUDA kernels in the isolated Lyra environment, without weights."""
import argparse
import json
import os
import time
from importlib.metadata import version
from pathlib import Path

from scripts.run_lyra2 import require_lyra2_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    require_lyra2_environment()
    # Require a working cuDNN path for TE, rather than silently testing a fallback.
    os.environ["NVTE_FLASH_ATTN"] = "0"
    os.environ["NVTE_FUSED_ATTN"] = "1"
    os.environ["NVTE_UNFUSED_ATTN"] = "0"
    import torch
    import torch.nn.functional as functional

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this interpreter")
    if torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("Re-audit the CUDA environment for this GPU before continuing")
    if torch.__version__ != "2.8.0+cu128":
        raise RuntimeError("Expected the locked PyTorch 2.8.0+cu128 runtime")
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    checks = {}

    def measured(name, operation):
        start = time.monotonic()
        details = operation()
        torch.cuda.synchronize()
        checks[name] = {"seconds": time.monotonic() - start, **(details or {})}
        print("CUDA check passed:", name, flush=True)

    def arithmetic():
        left = torch.randn(256, 256, device="cuda")
        right = torch.randn(256, 256, device="cuda")
        actual = left @ right
        reference = left.cpu() @ right.cpu()
        torch.testing.assert_close(actual.cpu(), reference, atol=1e-3, rtol=1e-3)

    def rotary():
        from flash_attn.layers.rotary import apply_rotary_emb

        source = torch.randn(1, 257, 40, 128, device="cuda")
        angles = torch.randn(257, 64, device="cuda")
        cos, sin = angles.cos(), angles.sin()
        actual = apply_rotary_emb(source, cos, sin, interleaved=True, inplace=False)
        even, odd = source[..., ::2], source[..., 1::2]
        expected = torch.stack((even * cos[None, :, None] - odd * sin[None, :, None],
                                even * sin[None, :, None] + odd * cos[None, :, None]),
                               dim=-1).flatten(-2)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)

    def attention():
        from transformer_engine.pytorch.attention import DotProductAttention

        q, k, v = [torch.randn(1, 257, 40, 128, device="cuda", dtype=torch.bfloat16)
                   for _ in range(3)]
        operation = DotProductAttention(40, 128, qkv_format="bshd", attention_dropout=0,
                                       attn_mask_type="no_mask").eval()
        with torch.no_grad():
            actual = operation(q, k, v).reshape_as(q)
            expected = functional.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
        torch.testing.assert_close(actual, expected, atol=8e-3, rtol=3e-2)
        return {"backend": "Transformer Engine fused/cuDNN required; FA/unfused disabled"}

    def lietorch():
        from vipe.ext.lietorch import SE3

        actual = SE3.exp(torch.zeros(2, 6, device="cuda")).matrix()
        torch.testing.assert_close(actual, torch.eye(4, device="cuda").expand(2, 4, 4))

    def splat():
        from gsplat import rasterization

        rendered, alpha, _ = rasterization(
            means=torch.tensor([[0., 0., 3.]], device="cuda"),
            quats=torch.tensor([[1., 0., 0., 0.]], device="cuda"),
            scales=torch.full((1, 3), 0.1, device="cuda"),
            opacities=torch.tensor([0.9], device="cuda"),
            colors=torch.ones(1, 3, device="cuda"),
            viewmats=torch.eye(4, device="cuda")[None],
            Ks=torch.tensor([[[50., 0., 32.], [0., 50., 32.], [0., 0., 1.]]], device="cuda"),
            width=64, height=64)
        if not torch.isfinite(rendered).all() or alpha.max().item() <= 0:
            raise RuntimeError("Gaussian rasterizer produced an invalid or empty image")
        return {"scope": "one synthetic Gaussian verifies the renderer kernel, not model inference"}

    measured("matrix_multiply", arithmetic)
    measured("flash_attention_rotary_fp32", rotary)
    measured("transformer_engine_bf16_attention", attention)
    measured("vipe_lie_cuda_extension", lietorch)
    measured("gsplat_rasterizer", splat)
    import depth_anything_3.api  # noqa: F401
    import moge.model.v1  # noqa: F401

    result = {"scope": "CUDA component checks only; no Lyra model inference",
              "gpu": torch.cuda.get_device_name(), "capability": [12, 0],
              "software": {name: version(name) for name in [
                  "torch", "torchvision", "flash-attn", "transformer-engine", "gsplat", "vipe"]},
              "checks": checks, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
