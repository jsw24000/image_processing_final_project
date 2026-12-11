"""OpenAI-compatible image edits adapter; no model credentials reach browsers."""
import asyncio
import base64
import binascii
import ipaddress
import json
import socket
from io import BytesIO
from urllib.parse import urlparse

import httpx
from PIL import Image

from backend.core.config import Settings


class ProviderError(Exception):
    """Safe internal provider failure without response bodies or signed URLs."""


def validate_download_url(url: str):
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ProviderError("Invalid image download URL")
    addresses = socket.getaddrinfo(parsed.hostname, parsed.port or 443, type=socket.SOCK_STREAM)
    if not addresses or any(not ipaddress.ip_address(item[4][0]).is_global for item in addresses):
        raise ProviderError("Non-public image download URL")


async def read_bounded(response: httpx.Response, limit: int) -> bytes:
    blocks, length = [], 0
    async for block in response.aiter_bytes():
        length += len(block)
        if length > limit:
            raise ProviderError("Provider response exceeds size limit")
        blocks.append(block)
    return b"".join(blocks)


def convert_png(raw: bytes, settings: Settings) -> bytes:
    with Image.open(BytesIO(raw)) as image:
        if image.width * image.height > settings.max_image_pixels or getattr(image, "n_frames", 1) != 1:
            raise ProviderError("Provider image exceeds configured dimensions")
        stream = BytesIO()
        image.convert("RGB").save(stream, "PNG")
    png = stream.getvalue()
    if len(png) > settings.max_upload_bytes:
        raise ProviderError("Generated PNG exceeds upload limit")
    return png


class ImageProvider:
    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None):
        self.settings = settings
        self.transport = transport

    async def generate(self, files: dict[str, bytes], order: list[str]) -> bytes:
        settings = self.settings
        references = [("image[]", (name + ".png", files[name + ".png"], "image/png")) for name in order]
        phase = "client_setup"
        try:
            # Existing host proxy settings apply only to this outgoing HTTP client.
            async with httpx.AsyncClient(timeout=settings.image_timeout_seconds, follow_redirects=False,
                                         transport=self.transport) as client:
                phase = "provider_request"
                async with client.stream(
                    "POST", settings.image_api_base_url.rstrip("/") + "/images/edits",
                    headers={"Authorization": "Bearer " + settings.image_api_key.get_secret_value()},
                    files=references,
                    data={"model": settings.image_model, "prompt": files["prompt.txt"].decode(),
                          "quality": settings.image_quality, "size": "auto", "n": "1"},
                ) as response:
                    if response.status_code != 200:
                        raise ProviderError(f"Image provider HTTP {response.status_code}")
                    payload = await read_bounded(response, 2 * settings.max_upload_bytes + 1024 * 1024)
                phase = "provider_response"
                body = json.loads(payload)
                item = body["data"][0]
                if item.get("b64_json"):
                    raw = base64.b64decode(item["b64_json"], validate=True)
                elif item.get("url"):
                    phase = "image_download_validation"
                    await asyncio.to_thread(validate_download_url, item["url"])
                    # Authorization is supplied per POST, never forwarded to storage.
                    phase = "image_download"
                    async with client.stream("GET", item["url"]) as response:
                        if response.status_code != 200:
                            raise ProviderError("Image download failed")
                        raw = await read_bounded(response, settings.max_upload_bytes)
                else:
                    raise ProviderError("Missing provider image")
            phase = "image_decode"
            return await asyncio.to_thread(convert_png, raw, settings)
        except httpx.TimeoutException as error:
            raise asyncio.TimeoutError from error
        except ProviderError as error:
            raise ProviderError(f"{error}; phase={phase}") from error
        except (httpx.HTTPError, OSError, ValueError, KeyError, IndexError, TypeError, binascii.Error) as error:
            # Exception messages may contain credentials, private URLs or response bodies.
            # These static phases and exception class names are safe for server diagnostics.
            raise ProviderError(f"Image provider failure phase={phase} cause={type(error).__name__}") from error
