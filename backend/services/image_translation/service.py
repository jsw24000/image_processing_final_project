"""Validated image passthrough and bounded, asynchronous provider orchestration.

Adapted from the team's handoff_backend v1.1. The original reference-image
algorithm lives in processing.py; HTTP and GPU lifecycles stay outside it.
"""
import asyncio
import logging
import warnings
from dataclasses import dataclass
from io import BytesIO
from time import monotonic, perf_counter
from urllib.parse import urlparse

from PIL import Image, UnidentifiedImageError

from backend.core.config import Settings
from backend.services.image_translation.provider import ImageProvider, ProviderError

logger = logging.getLogger("backend.image_translation")


class ImageServiceError(Exception):
    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code


@dataclass(frozen=True)
class ImageResult:
    content: bytes
    media_type: str


def validate_image(data: bytes, settings: Settings) -> ImageResult:
    """Decode fully, then return the source bytes without modifying metadata or pixels."""
    if len(data) > settings.max_upload_bytes:
        raise ImageServiceError(413, "Image exceeds upload limit")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as image:
                if image.format not in ("JPEG", "PNG"):
                    raise ImageServiceError(415, "Only actual JPEG and PNG images are supported")
                if getattr(image, "n_frames", 1) != 1:
                    raise ImageServiceError(415, "Animated images are not supported")
                if min(image.size) < settings.min_image_side or image.width * image.height > settings.max_image_pixels:
                    raise ImageServiceError(422, "Image dimensions exceed the configured limits")
                media_type = "image/png" if image.format == "PNG" else "image/jpeg"
                image.verify()
            with Image.open(BytesIO(data)) as image:
                image.load()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError,
            Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise ImageServiceError(422, "Invalid or unsafe image content") from error
    return ImageResult(data, media_type)


async def prepare_references(data: bytes, settings: Settings):
    # Import CPU-only optional dependencies only for translation, never for Stage 2.
    from backend.services.image_translation.processing import Config, decode, process_rgb
    from backend.services.image_translation.super_resolution import (
        MAX_SIDE,
        SuperResolutionError,
        upscale,
    )

    start = perf_counter()
    config = Config()
    rgb, input_size = await asyncio.to_thread(decode, data, config.max_side)
    apply_sr = settings.image_sr_enabled and max(input_size) <= MAX_SIDE
    if apply_sr:
        weights = settings.image_sr_weights or settings.data_root / "models" / "RealESRGAN_x2plus.pth"
        try:
            rgb = await upscale(rgb, weights)
        except SuperResolutionError as error:
            logger.error("Super-resolution failed: %s", error)
            raise ImageServiceError(503, "Image super-resolution is unavailable") from error
        logger.info("RealESRGAN_x2plus input=%s seconds=%.3f", input_size, perf_counter() - start)
    return await asyncio.to_thread(
        process_rgb, rgb, config, input_size, len(data), start, sr_applied=apply_sr,
    )


class ImageTranslationService:
    def __init__(self, settings: Settings, provider: ImageProvider | None = None):
        self.settings = settings
        self.provider = provider or ImageProvider(settings)
        # One paid request at a time; do not build an unbounded paid-work queue.
        self.busy = asyncio.Lock()

    async def preprocess(self, data: bytes) -> ImageResult:
        return await asyncio.to_thread(validate_image, data, self.settings)

    def check_configuration(self):
        settings = self.settings
        base = urlparse(settings.image_api_base_url)
        if not settings.image_api_key.get_secret_value() or not settings.image_model.strip():
            raise ImageServiceError(503, "Configure IMAGE_API_BASE_URL, IMAGE_API_KEY and IMAGE_MODEL on the server")
        if base.scheme != "https" or not base.hostname or base.username or base.password or base.query or base.fragment:
            raise ImageServiceError(503, "IMAGE_API_BASE_URL must be an HTTPS endpoint without credentials or query")

    async def translate(self, data: bytes) -> ImageResult:
        # Validate before contacting a provider. Never retry a request that may be billed.
        await self.preprocess(data)
        self.check_configuration()
        if self.busy.locked():
            raise ImageServiceError(429, "An image translation is already running; try again later")
        async with self.busy:
            start = monotonic()
            try:
                result = await asyncio.wait_for(self._translate(data), timeout=self.settings.image_timeout_seconds)
            except (asyncio.TimeoutError, TimeoutError) as error:
                logger.warning("Image translation timed out; no automatic retry")
                raise ImageServiceError(504, "Image translation timed out; do not automatically retry") from error
            except ProviderError as error:
                logger.warning("Image translation provider failure: %s", error)
                raise ImageServiceError(502, "Image generation failed; check provider configuration and availability") from error
            except ImportError as error:
                logger.error("Image translation dependencies are missing")
                raise ImageServiceError(503, "Image translation dependencies are not installed") from error
            except ImageServiceError as error:
                if error.status_code == 422:
                    raise ImageServiceError(502, "Provider returned an invalid image") from error
                raise
            except Exception as error:
                logger.error("Image translation failed (%s)", type(error).__name__)
                raise ImageServiceError(502, "Image generation failed; no automatic retry") from error
            logger.info("Image translation finished model=%s seconds=%.3f output_bytes=%d",
                        self.settings.image_model, monotonic() - start, len(result.content))
            return result

    async def _translate(self, data: bytes) -> ImageResult:
        files, metadata = await prepare_references(data, self.settings)
        png = await self.provider.generate(files, metadata["reference_order"])
        result = await asyncio.to_thread(validate_image, png, self.settings)
        if result.media_type != "image/png":
            raise ImageServiceError(502, "Provider did not return a PNG")
        return result
