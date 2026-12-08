import json
import tempfile
import uuid
import warnings
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, File, Form, HTTPException, Request, Security, UploadFile
from fastapi.responses import FileResponse
from fastapi.security import APIKeyHeader
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from backend.api.schemas import JobAccepted, JobStatus
from backend.services.asset_manager import ASSET_TYPES
from backend.services.job_manager import (
    ERROR_MESSAGES,
    QueueFullError,
    StorageFullError,
    WorkerUnavailableError,
)

router = APIRouter(prefix="/api")
key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
Protected = [Security(key_header)]


# Validate a job ID string and return its canonical value; invalid IDs raise HTTP 404.
def valid_job_id(value):
    try:
        if uuid.UUID(hex=value).hex != value:
            raise ValueError
    except (ValueError, AttributeError):
        raise HTTPException(404, "Job not found") from None
    return value


# Validate source image using settings and write normalized RGB PNG to output; returns None.
def normalize_image(source: Path, output: Path, settings):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(source) as image:
                if image.format not in ("JPEG", "PNG"):
                    raise HTTPException(415, "Only actual JPEG and PNG images are supported")
                width, height = image.size
                if width * height > settings.max_image_pixels or min(width, height) < settings.min_image_side:
                    raise HTTPException(422, "Image dimensions exceed the configured limits")
                if getattr(image, "n_frames", 1) != 1:
                    raise HTTPException(422, "Animated images are not supported")
                image.verify()
            with Image.open(source) as image:
                ImageOps.exif_transpose(image).convert("RGB").save(output, format="PNG")
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError,
            Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise HTTPException(422, "Invalid or unsafe image content") from None


# Read manager health from request and return HTTP, worker, model and queue status.
@router.get("/health", summary="HTTP and GPU worker readiness (no authentication required)")
async def health(request: Request):
    return await run_in_threadpool(request.app.state.manager.health)


# Input: a multipart UploadFile named image from either the original or realistic
# branch. Future output: JPEG/PNG bytes with a matching image Content-Type, ready
# for /api/generate. Validate and preprocess in the service implementation.
# Current output: HTTP 501 JSON; no image processing or GPU task is performed.
@router.post("/preprocess", dependencies=Protected,
             summary="Preprocess an image (not implemented)",
             responses={200: {"content": {"image/png": {}, "image/jpeg": {}}},
                        501: {"description": "Image preprocessing is not implemented"}})
async def preprocess(image: Annotated[UploadFile, File(description="Painting or realistic image")]):
    """Accept an image; future implementations return image bytes with an image MIME type."""
    await image.close()
    raise HTTPException(501, "Image preprocessing is not implemented")


# Input: the original painting as a multipart UploadFile named image. Future
# output: generated JPEG/PNG bytes with a matching image Content-Type. Keep the
# model credentials on the server and adapt any asynchronous provider protocol.
# Current output: HTTP 501 JSON; no external image-model request is made.
@router.post("/realistic", dependencies=Protected,
             summary="Generate a realistic image (not implemented)",
             responses={200: {"content": {"image/png": {}, "image/jpeg": {}}},
                        501: {"description": "Image translation is not implemented"}})
async def realistic(image: Annotated[UploadFile, File(description="Original painting")]):
    """Accept a painting; future implementations return realistic image bytes and an image MIME type."""
    await image.close()
    raise HTTPException(501, "Image translation is not implemented")


# Accept request, image and optional model parameters; validate and enqueue, then return JobAccepted.
@router.post("/generate", status_code=202, response_model=JobAccepted, dependencies=Protected,
             summary="Queue a real-image to Gaussian scene generation")
async def generate(
    request: Request,
    image: Annotated[UploadFile, File(description="Single photorealistic JPEG/PNG landscape")],
    prompt: Annotated[str, Form(max_length=2000, description="Optional scene description")] = "",
    seed: Annotated[int, Form(ge=0, le=2**32 - 1, description="Seed for upstream PyTorch/NumPy RNG")] = 42,
    trajectory: Annotated[Literal["landscape", "lateral", "forward", "orbit"],
                          Form(description="Bounded upstream camera trajectory preset")] = "landscape",
):
    settings = request.app.state.settings
    if image.content_type not in ("image/jpeg", "image/png"):
        raise HTTPException(415, "Use image/jpeg or image/png")
    temporary_dir = settings.data_root / "cache/uploads"
    temporary_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=temporary_dir) as temp:
        source, normalized = Path(temp) / "source", Path(temp) / "normalized.png"
        size = 0
        with source.open("wb") as destination:
            while block := await image.read(1024 * 1024):
                size += len(block)
                if size > settings.max_upload_bytes:
                    raise HTTPException(413, "Image exceeds upload limit")
                await run_in_threadpool(destination.write, block)
        await image.close()
        await run_in_threadpool(normalize_image, source, normalized, settings)
        try:
            job_id = await run_in_threadpool(request.app.state.manager.submit, normalized, prompt, seed, trajectory)
        except QueueFullError:
            raise HTTPException(429, "Generation queue is full; retry later", headers={"Retry-After": "30"}) from None
        except StorageFullError:
            raise HTTPException(507, "Insufficient storage for another generation") from None
        except WorkerUnavailableError:
            raise HTTPException(503, "Generation worker is unavailable; contact the operator") from None
    return JobAccepted(job_id=job_id)


# Look up job_id using request's manager and return JobStatus with relative asset paths.
@router.get("/jobs/{job_id}", response_model=JobStatus, dependencies=Protected,
            summary="Poll persistent generation state and download paths")
async def job_status(job_id: str, request: Request):
    row = await run_in_threadpool(request.app.state.manager.get, valid_job_id(job_id))
    if row is None:
        raise HTTPException(404, "Job not found")
    assets = {}
    if row["status"] == "completed" and not row["expired"]:
        result = json.loads(row["result"])
        assets = {label: f"/api/assets/{job_id}/{filename}" for label, filename in result["assets"].items()}
    code = row["error"]
    return JobStatus(job_id=job_id, status=row["status"], stage=row["stage"],
                     created_at=row["created"], updated_at=row["updated"], assets=assets,
                     error={"code": code, "message": ERROR_MESSAGES.get(code, ERROR_MESSAGES["generation_failed"])} if code else None,
                     expired=bool(row["expired"]))


# Validate the job_id and filename from request and return the completed asset as FileResponse.
@router.get("/assets/{job_id}/{filename}", dependencies=Protected,
            summary="Stream an allowlisted completed-job asset (HTTP Range supported)")
async def asset(job_id: str, filename: str, request: Request):
    row = await run_in_threadpool(request.app.state.manager.get, valid_job_id(job_id))
    if row is None or row["status"] != "completed":
        raise HTTPException(404, "Asset not found")
    if row["expired"]:
        raise HTTPException(410, "Job assets expired under the retention policy")
    allowed = json.loads(row["result"])["assets"].values()
    if filename not in ASSET_TYPES or filename not in allowed:
        raise HTTPException(404, "Asset not found")
    root = request.app.state.settings.jobs_dir.resolve() / job_id / "output"
    path = root / filename
    if root.resolve() != root or path.is_symlink() or path.resolve().parent != root or not path.is_file():
        raise HTTPException(404, "Asset not found")
    return FileResponse(path, media_type=ASSET_TYPES[filename], filename=filename,
                        headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"})
