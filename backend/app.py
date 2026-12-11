from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from backend.api.middleware import BodyTooLarge, RequestGuard
from backend.api.routes import router
from backend.core.config import Settings
from backend.core.logging import configure_logging
from backend.services.image_translation.service import ImageTranslationService
from backend.services.job_manager import JobManager


def create_app(settings=None, manager_factory=JobManager):
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app):
        settings.prepare()
        configure_logging(settings.data_root)
        app.state.settings = settings
        app.state.image_translation = ImageTranslationService(settings)
        app.state.manager = manager_factory(settings)
        await run_in_threadpool(app.state.manager.start)
        try:
            yield
        finally:
            await run_in_threadpool(app.state.manager.stop)

    app = FastAPI(title="Painting World Image-to-3D API", version="0.1.0", lifespan=lifespan,
                  description="Validate images, optionally translate paintings, and queue authenticated Gaussian scene generation.")
    app.add_middleware(RequestGuard, api_key=settings.api_key.get_secret_value(),
                       max_body_bytes=settings.max_upload_bytes + 64 * 1024)
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins,
                       allow_methods=["GET", "POST"], allow_headers=["X-API-Key", "Content-Type", "Range"],
                       expose_headers=["Content-Length", "Content-Range", "Accept-Ranges"], allow_credentials=False)

    @app.exception_handler(BodyTooLarge)
    async def body_too_large(request: Request, error):
        return JSONResponse({"detail": "Upload exceeds body limit"}, status_code=413)

    app.include_router(router)
    return app
