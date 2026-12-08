"""CPU tests must never inherit provider credentials or make real HTTP calls."""
import httpx
import pytest


@pytest.fixture(autouse=True)
def isolate_provider_and_network(monkeypatch):
    for name in ("IMAGE_API_BASE_URL", "IMAGE_API_KEY", "IMAGE_MODEL"):
        monkeypatch.delenv(name, raising=False)

    def denied(*args, **kwargs):
        raise AssertionError("Real network calls are forbidden in the CPU test suite")

    async def denied_async(*args, **kwargs):
        raise AssertionError("Real network calls are forbidden in the CPU test suite")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", denied)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", denied_async)
