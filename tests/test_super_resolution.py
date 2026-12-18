"""Stage 1 routing and failure tests. No checkpoint, GPU or external provider required."""
import asyncio
import io
import json
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from PIL import Image

from backend.core.config import Settings
from backend.services.image_translation import processing, super_resolution
from backend.services.image_translation.service import (
    ImageServiceError,
    ImageTranslationService,
    prepare_references,
)


@pytest.fixture
def settings(tmp_path, monkeypatch):
    for name in ("FLASHWORLD_IMAGE_SR_ENABLED", "FLASHWORLD_IMAGE_SR_WEIGHTS"):
        monkeypatch.delenv(name, raising=False)
    return Settings(
        _env_file=None, data_root=tmp_path, api_key="x" * 32,
        image_api_base_url="https://provider.example/v1", image_api_key="test",
        image_model="test",
    )


def painting(size=(129, 65), *, rotate=False):
    image = Image.new("RGBA", size, (0, 0, 0, 0))
    image.putpixel((0, 0), (20, 70, 180, 255))
    exif = Image.Exif()
    if rotate:
        exif[274] = 6
    stream = io.BytesIO()
    image.save(stream, "PNG", exif=exif)
    return stream.getvalue()


def test_direct_x2_before_all_three_references(settings, monkeypatch):
    data = painting((512, 65), rotate=True)
    enhanced = np.zeros((1024, 130, 3), dtype=np.uint8)
    enhanced[30:70, 40:90] = (60, 160, 200)
    runner = AsyncMock(return_value=enhanced)
    monkeypatch.setattr(super_resolution, "upscale", runner)
    provider = Mock(generate=AsyncMock(return_value=data))
    service = ImageTranslationService(settings, provider)
    assert asyncio.run(service.preprocess(data)).content == data
    runner.assert_not_called()
    assert asyncio.run(service.translate(data)).content == data
    runner.assert_awaited_once()
    rgb, weights = runner.await_args.args
    assert weights == settings.data_root / "models" / "RealESRGAN_x2plus.pth"
    assert rgb.shape == (512, 65, 3)
    assert tuple(rgb[0, -1]) == (20, 70, 180)
    assert tuple(rgb[-1, -1]) == (255, 255, 255)
    provider.generate.assert_awaited_once()
    files, order = provider.generate.await_args.args
    assert order == ["original", "structure", "edge_fused"]
    metadata = json.loads(files["metadata.json"])
    assert metadata["super_resolution"] == "RealESRGAN_x2plus"
    assert metadata["input_size"] == [65, 512]
    assert metadata["output_size"] == [130, 1024]
    assert metadata["input_bytes"] == len(data)
    expected, _ = processing.process(processing.png(enhanced))
    for name in order:
        assert files[name + ".png"] == expected[name + ".png"]


@pytest.mark.parametrize("size,enabled,output", [
    ((513, 127), True, (513, 127)),
    ((128, 1024), True, (128, 1024)),
    ((1536, 900), True, (1024, 600)),
    ((129, 65), False, (129, 65)),
])
def test_skip_does_not_require_weights(settings, size, enabled, output):
    settings.image_sr_enabled = enabled
    data = painting(size)
    files, metadata = asyncio.run(prepare_references(data, settings))
    assert metadata["super_resolution"] is None
    assert metadata["input_size"] == size
    assert metadata["output_size"] == output
    assert metadata["input_bytes"] == len(data)
    for name in metadata["reference_order"]:
        with Image.open(io.BytesIO(files[name + ".png"])) as image:
            assert image.size == output


@pytest.mark.parametrize("corrupt", [False, True])
def test_unavailable_weights_fail_before_billing(settings, corrupt, caplog):
    settings.image_sr_weights = settings.data_root / "private-location.pth"
    if corrupt:
        settings.image_sr_weights.write_bytes(b"invalid checkpoint")
    provider = Mock(generate=AsyncMock())
    service = ImageTranslationService(settings, provider)
    with pytest.raises(ImageServiceError) as error:
        # The uncompressed pixels exceed a pipe buffer even when the PNG is tiny.
        asyncio.run(service.translate(painting((512, 512))))
    assert error.value.status_code == 503
    assert "private-location" not in str(error.value)
    assert ("SHA-256" if corrupt else "missing") in caplog.text
    provider.generate.assert_not_called()
    assert not service.busy.locked()


def test_invalid_child_output_is_never_sent(settings, monkeypatch):
    settings.image_sr_weights = settings.data_root / "weights.pth"
    settings.image_sr_weights.touch()
    child = Mock(returncode=0, communicate=AsyncMock(return_value=(b"short", None)))
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=child))
    provider = Mock(generate=AsyncMock())
    with pytest.raises(ImageServiceError) as error:
        asyncio.run(ImageTranslationService(settings, provider).translate(painting()))
    assert error.value.status_code == 503
    provider.generate.assert_not_called()


@pytest.mark.parametrize("timeout", [False, True])
def test_cancel_terminates_child_and_releases_slot(settings, monkeypatch, timeout):
    async def scenario():
        settings.image_sr_weights = settings.data_root / "weights.pth"
        settings.image_sr_weights.touch()
        if timeout:
            settings.image_timeout_seconds = 0.5
        entered, killed = asyncio.Event(), asyncio.Event()

        async def block(_):
            entered.set()
            await killed.wait()
            return b"", None

        child = Mock(returncode=None, communicate=block, wait=AsyncMock(), kill=Mock(side_effect=killed.set))
        spawn = AsyncMock(return_value=child)
        monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
        monkeypatch.setenv("IMAGE_API_KEY", "test")
        provider = Mock(generate=AsyncMock())
        service = ImageTranslationService(settings, provider)
        task = asyncio.create_task(service.translate(painting()))
        await asyncio.wait_for(entered.wait(), timeout=5)
        with pytest.raises(ImageServiceError) as busy:
            await service.translate(painting())
        assert busy.value.status_code == 429
        if timeout:
            with pytest.raises(ImageServiceError) as error:
                await task
            assert error.value.status_code == 504
        else:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        child.kill.assert_called_once()
        child.wait.assert_awaited_once()
        assert spawn.await_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert "IMAGE_API_KEY" not in spawn.await_args.kwargs["env"]
        assert not service.busy.locked()
        provider.generate.assert_not_called()

    asyncio.run(scenario())
