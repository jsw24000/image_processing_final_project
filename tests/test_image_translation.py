"""CPU/provider-protocol tests; provider traffic is simulated, never billed."""
import asyncio
import base64
import io
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.services.image_translation.provider import (
    ImageProvider,
    ProviderError,
    validate_download_url,
)
from backend.services.image_translation.service import (
    ImageServiceError,
    ImageTranslationService,
    prepare_references,
)
from tests.test_api import HEADERS, image_bytes, make_app, make_settings, wait_for


@pytest.mark.parametrize("kind,mime", [("PNG", "image/png"), ("JPEG", "image/jpeg")])
def test_passthrough_exact_bytes_and_frontend_original_branch(tmp_path, kind, mime):
    stream = io.BytesIO()
    image = Image.new("RGB", (128, 96), "green")
    exif = Image.Exif()
    exif[274] = 6
    image.save(stream, kind, exif=exif)
    original = stream.getvalue()
    with TestClient(make_app(make_settings(tmp_path))) as client:
        processed = client.post("/api/preprocess", headers=HEADERS,
                                files={"image": ("../../image", original, mime)})
        assert processed.status_code == 200
        assert processed.content == original
        assert processed.headers["content-type"] == mime
        assert processed.headers["cache-control"] == "private, no-store"
        job = client.post("/api/generate", headers=HEADERS,
                          files={"image": ("processed.png", processed.content, mime)})
        assert job.status_code == 202
        result = wait_for(client, job.json()["job_id"])
        assert result["status"] == "completed"


def test_image_validation_and_limits_are_shared_with_settings(tmp_path):
    with TestClient(make_app(make_settings(tmp_path, max_upload_bytes=1024))) as client:
        for path in ("/api/preprocess", "/api/realistic"):
            for data, mime, status in [(b"bad", "image/png", 422),
                                       (b"bad", "text/plain", 415),
                                       (image_bytes((1, 1)), "image/png", 422),
                                       (image_bytes(kind="GIF"), "image/png", 415),
                                       (b"x" * 1025, "image/png", 413)]:
                response = client.post(path, headers=HEADERS, files={"image": ("image", data, mime)})
                assert response.status_code == status


def provider_settings(tmp_path, **options):
    options.setdefault("image_sr_enabled", False)  # Provider protocol tests need no model files.
    return make_settings(tmp_path, image_api_base_url="https://provider.example/v1",
                         image_api_key="test-provider-secret", image_model="gpt-image-2", **options)


def test_realistic_missing_sr_weights_only_blocks_small_paintings(tmp_path):
    calls = []
    png = image_bytes()

    def vendor(request):
        calls.append(request)
        return httpx.Response(200, json={"data": [{"b64_json": base64.b64encode(png).decode()}]})

    settings = provider_settings(tmp_path, image_sr_enabled=True, image_sr_weights=tmp_path / "missing.pth")
    with TestClient(make_app(settings)) as client:
        client.app.state.image_translation = ImageTranslationService(
            settings, ImageProvider(settings, httpx.MockTransport(vendor)))
        small = {"image": ("small.png", png, "image/png")}
        assert client.post("/api/preprocess", headers=HEADERS, files=small).content == png
        response = client.post("/api/realistic", headers=HEADERS, files=small)
        assert response.status_code == 503 and "missing.pth" not in response.text
        assert not calls
        large = {"image": ("large.png", image_bytes((513, 96)), "image/png")}
        assert client.post("/api/realistic", headers=HEADERS, files=large).status_code == 200
        assert len(calls) == 1


def test_realistic_frontend_chain_and_provider_multipart(tmp_path):
    calls = []
    png = image_bytes((128, 96))

    def vendor(request):
        calls.append(request)
        assert str(request.url) == "https://provider.example/v1/images/edits"
        assert request.headers["authorization"] == "Bearer test-provider-secret"
        assert request.content.count(b'name="image[]"') == 3
        assert b"original.png" in request.content and b"structure.png" in request.content
        assert b"edge_fused.png" in request.content and b"photorealistic" in request.content
        return httpx.Response(200, json={"data": [{"b64_json": base64.b64encode(png).decode()}]})

    settings = provider_settings(tmp_path)
    with TestClient(make_app(settings)) as client:
        client.app.state.image_translation = ImageTranslationService(
            settings, ImageProvider(settings, httpx.MockTransport(vendor)))
        translated = client.post("/api/realistic", headers=HEADERS,
                                 files={"image": ("painting.png", png, "image/png")})
        assert translated.status_code == 200
        assert translated.headers["content-type"] == "image/png"
        with Image.open(io.BytesIO(translated.content)) as result:
            assert result.mode == "RGB" and result.size == (128, 96)
        processed = client.post("/api/preprocess", headers=HEADERS,
                                files={"image": ("realistic.png", translated.content, "image/png")})
        assert processed.content == translated.content
        job = client.post("/api/generate", headers=HEADERS,
                          files={"image": ("processed.png", processed.content, "image/png")}).json()
        result = wait_for(client, job["job_id"])
        assert result["status"] == "completed"
        assert client.get(result["assets"]["spz"], headers=HEADERS).status_code == 200
    assert len(calls) == 1


@pytest.mark.parametrize("failure,status", [("http", 502), ("timeout", 504), ("bad_image", 502)])
def test_provider_errors_are_safe_not_retried_and_recoverable(tmp_path, failure, status):
    calls = []

    def vendor(request):
        calls.append(request)
        if failure == "timeout":
            raise httpx.ReadTimeout("sensitive-provider-message")
        if failure == "http":
            return httpx.Response(401, json={"error": "test-provider-secret"})
        return httpx.Response(200, json={"data": [{"b64_json": base64.b64encode(b"bad").decode()}]})

    settings = provider_settings(tmp_path)
    with TestClient(make_app(settings)) as client:
        client.app.state.image_translation = ImageTranslationService(
            settings, ImageProvider(settings, httpx.MockTransport(vendor)))
        response = client.post("/api/realistic", headers=HEADERS,
                               files={"image": ("painting.png", image_bytes(), "image/png")})
        assert response.status_code == status
        assert "test-provider-secret" not in response.text and "sensitive-provider-message" not in response.text
        assert len(calls) == 1
        assert not client.app.state.image_translation.busy.locked()
        assert client.get("/api/health").status_code == 200


def test_concurrent_paid_requests_are_rejected_and_lock_is_released(tmp_path):
    async def scenario():
        entered, release = asyncio.Event(), asyncio.Event()

        async def vendor(request):
            entered.set()
            await release.wait()
            return httpx.Response(200, json={"data": [{"b64_json": base64.b64encode(image_bytes()).decode()}]})

        settings = provider_settings(tmp_path)
        service = ImageTranslationService(settings, ImageProvider(settings, httpx.MockTransport(vendor)))
        task = asyncio.create_task(service.translate(image_bytes()))
        await asyncio.wait_for(entered.wait(), timeout=10)
        with pytest.raises(ImageServiceError) as error:
            await service.translate(image_bytes())
        assert error.value.status_code == 429
        release.set()
        await task
        assert not service.busy.locked()

    asyncio.run(scenario())


@pytest.mark.parametrize("failure,phase,cause", [
    ("connection", "provider_request", "ConnectError"),
    ("json", "provider_response", "JSONDecodeError"),
    ("base64", "provider_response", "Error"),
    ("image", "image_decode", "UnidentifiedImageError"),
])
def test_provider_failure_diagnostics_are_specific_private_and_not_retried(
        tmp_path, caplog, failure, phase, cause):
    calls = []

    def vendor(request):
        calls.append(request)
        if failure == "connection":
            raise httpx.ConnectError("sensitive-provider-message https://private.example/?key=test-provider-secret")
        if failure == "json":
            return httpx.Response(200, content=b"sensitive-provider-message test-provider-secret")
        if failure == "base64":
            return httpx.Response(200, json={"data": [{"b64_json": "***"}]})
        return httpx.Response(200, json={"data": [{"b64_json": base64.b64encode(b"bad image").decode()}]})

    settings = provider_settings(tmp_path)
    with TestClient(make_app(settings)) as client:
        client.app.state.image_translation = ImageTranslationService(
            settings, ImageProvider(settings, httpx.MockTransport(vendor)))
        response = client.post("/api/realistic", headers=HEADERS,
                               files={"image": ("painting.png", image_bytes(), "image/png")})
        assert response.status_code == 502
        assert response.json()["detail"] == "Image generation failed; check provider configuration and availability"
        assert not client.app.state.image_translation.busy.locked()
    assert len(calls) == 1
    assert f"phase={phase}" in caplog.text and f"cause={cause}" in caplog.text
    for private in ("sensitive-provider-message", "test-provider-secret", "private.example"):
        assert private not in caplog.text and private not in response.text


def test_provider_image_url_does_not_receive_credentials(tmp_path):
    requests = []

    def vendor(request):
        requests.append(request)
        if request.method == "POST":
            return httpx.Response(200, json={"data": [{"url": "https://storage.example/result.png"}]})
        assert request.url.host == "storage.example"
        assert "authorization" not in request.headers
        return httpx.Response(200, content=image_bytes())

    settings = provider_settings(tmp_path)
    provider = ImageProvider(settings, httpx.MockTransport(vendor))
    references, metadata = asyncio.run(prepare_references(image_bytes(), settings))
    with patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 443))]):
        result = asyncio.run(provider.generate(references, metadata["reference_order"]))
    assert len(requests) == 2
    with Image.open(io.BytesIO(result)) as image:
        assert image.format == "PNG"


def test_reference_algorithm_and_public_download_boundary(tmp_path):
    files, metadata = asyncio.run(prepare_references(image_bytes((128, 96)), provider_settings(tmp_path)))
    assert metadata["reference_order"] == ["original", "structure", "edge_fused"]
    for name in metadata["reference_order"]:
        with Image.open(io.BytesIO(files[name + ".png"])) as image:
            assert image.size == (128, 96)
    with pytest.raises(ProviderError):
        validate_download_url("http://127.0.0.1/private")
    with patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("127.0.0.1", 443))]):
        with pytest.raises(ProviderError):
            validate_download_url("https://internal.example/private")
