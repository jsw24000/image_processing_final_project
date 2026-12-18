"""Run the pinned x2plus model in a cancellable, CPU-only child process."""
import asyncio
import os
import sys
from contextlib import suppress
from hashlib import sha256
from pathlib import Path

import numpy as np

WEIGHTS_SHA256 = "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb"
WEIGHTS_BYTES = 67_061_725
MAX_SIDE = 512


class SuperResolutionError(Exception):
    """Safe diagnostics without paths, inputs or provider credentials."""


async def upscale(rgb: np.ndarray, weights: Path) -> np.ndarray:
    height, width, _ = rgb.shape
    if not weights.is_file():
        raise SuperResolutionError("missing x2plus weights")
    env = os.environ.copy()
    for name in ("FLASHWORLD_API_KEY", "IMAGE_API_KEY", "IMAGE_MODEL", "IMAGE_API_BASE_URL"):
        env.pop(name, None)
    env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1")
    try:
        child = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "backend.services.image_translation.super_resolution",
            str(weights), str(width), str(height), env=env,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        # Keep draining stdout on cancellation so a full pipe cannot stall shutdown.
        transfer = asyncio.create_task(child.communicate(rgb.tobytes()))
        try:
            pixels, _ = await asyncio.shield(transfer)
        except (asyncio.CancelledError, OSError):
            if child.returncode is None:
                with suppress(ProcessLookupError):
                    child.kill()
            with suppress(OSError):
                await transfer
            await child.wait()
            raise
    except OSError as error:
        raise SuperResolutionError("cannot run x2plus process") from error
    if child.returncode == 2:
        raise SuperResolutionError("x2plus weights failed SHA-256 check")
    if child.returncode == 3:
        raise SuperResolutionError("x2plus dependencies are unavailable")
    if child.returncode or len(pixels) != 2 * height * 2 * width * 3:
        raise SuperResolutionError(f"invalid x2plus output (exit={child.returncode})")
    return np.frombuffer(pixels, dtype=np.uint8).reshape(2 * height, 2 * width, 3)


def main() -> None:
    # Consume the bounded input before checking the file. An early exit while
    # the parent is writing can leave a broken pipe on Windows.
    width, height = map(int, sys.argv[2:])
    if not 1 <= min(width, height) <= max(width, height) <= MAX_SIDE:
        raise ValueError("Unexpected input dimensions")
    pixels = sys.stdin.buffer.read(width * height * 3 + 1)
    rgb = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, 3)
    with Path(sys.argv[1]).open("rb") as stream:
        weights = stream.read(WEIGHTS_BYTES + 1)
    if sha256(weights).hexdigest() != WEIGHTS_SHA256:
        raise SystemExit(2)
    try:
        from backend.services.image_translation.realesrgan import predict
    except ImportError:
        raise SystemExit(3) from None

    sys.stdout.buffer.write(predict(rgb, weights).tobytes())


if __name__ == "__main__":
    main()
