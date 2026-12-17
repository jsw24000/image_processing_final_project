import json
import tempfile
import uuid
import warnings
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, File, Form, HTTPException, Request, Security, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.security import APIKeyHeader
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from backend.api.image_handlers import handle_image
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


async def save_upload(image: UploadFile, source: Path, normalized: Path, settings, remaining: int) -> int:
    if image.content_type not in ("image/jpeg", "image/png"):
        raise HTTPException(415, "Use image/jpeg or image/png")
    size = 0
    try:
        with source.open("wb") as destination:
            while block := await image.read(1024 * 1024):
                size += len(block)
                if size > remaining:
                    raise HTTPException(413, "Images exceed the combined upload limit")
                await run_in_threadpool(destination.write, block)
    finally:
        await image.close()
    await run_in_threadpool(normalize_image, source, normalized, settings)
    return size


async def enqueue(function, *arguments):
    try:
        return await run_in_threadpool(function, *arguments)
    except QueueFullError:
        raise HTTPException(429, "Generation queue is full; retry later", headers={"Retry-After": "30"}) from None
    except StorageFullError:
        raise HTTPException(507, "Insufficient storage for another generation") from None
    except WorkerUnavailableError:
        raise HTTPException(503, "Generation worker is unavailable; contact the operator") from None


# Read manager health from request and return HTTP, worker, model and queue status.
@router.get("/health", summary="HTTP and GPU worker readiness (no authentication required)")
async def health(request: Request):
    return await run_in_threadpool(request.app.state.manager.health)


@router.post("/preprocess", dependencies=Protected,
             summary="Validate and return the original image without altering its bytes",
             response_class=Response,
             responses={200: {"content": {"image/png": {}, "image/jpeg": {}}}})
async def preprocess(request: Request, image: Annotated[UploadFile, File(description="Painting or realistic image")]):
    return await handle_image(image, request.app.state.image_translation, translate=False)


@router.post("/realistic", dependencies=Protected,
             summary="Translate a painting into a realistic landscape PNG",
             response_class=Response,
             responses={200: {"content": {"image/png": {}}},
                        502: {"description": "Provider or generated-image failure"},
                        503: {"description": "Provider or required image processing is unavailable"},
                        504: {"description": "Image translation timed out; do not automatically retry"}})
async def realistic(request: Request, image: Annotated[UploadFile, File(description="Original painting")]):
    return await handle_image(image, request.app.state.image_translation, translate=True)


# Accept request, image and optional model parameters; validate and enqueue, then return JobAccepted.
@router.post("/generate", status_code=202, response_model=JobAccepted, dependencies=Protected,
             summary="Queue a real-image to Gaussian scene generation")
async def generate(
    request: Request,
    image: Annotated[UploadFile, File(description="Single photorealistic JPEG/PNG landscape")],
    prompt: Annotated[str, Form(max_length=2000, description="Optional scene description")] = "",
    seed: Annotated[int, Form(ge=0, le=2**32 - 1, description="Seed for upstream PyTorch/NumPy RNG")] = 42,
    trajectory: Annotated[Literal["landscape", "lateral", "forward", "orbit", "lookback"] | None,
                          Form(description="Bounded camera preset; lookback is the experimental larger-view preset; omitted uses the server default")] = None,
):
    settings = request.app.state.settings
    if trajectory is None:
        trajectory = settings.lyra_default_trajectory if settings.world_generation_model == "lyra2_dmd" else "landscape"
    if trajectory == "lookback" and settings.world_generation_model != "lyra2_dmd":
        raise HTTPException(422, "The lookback preset requires the Lyra research backend")
    temporary_dir = settings.data_root / "cache/uploads"
    temporary_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=temporary_dir) as temp:
        source, normalized = Path(temp) / "source", Path(temp) / "normalized.png"
        await save_upload(image, source, normalized, settings, settings.max_upload_bytes)
        job_id = await enqueue(request.app.state.manager.submit, normalized, prompt, seed, trajectory, source)
    return JobAccepted(job_id=job_id)


@router.post("/generate/multiview", status_code=202, response_model=JobAccepted, dependencies=Protected,
             summary="Queue direct Lyra DA3 reconstruction from multiple images (no video generation)")
async def generate_multiview(
    request: Request,
    images: Annotated[list[UploadFile], File(min_length=2, max_length=16,
                                           description="Ordered JPEG/PNG views of one scene; first is the reference")],
):
    settings = request.app.state.settings
    try:
        if settings.world_generation_model != "lyra2_dmd":
            raise HTTPException(422, "Multiview reconstruction requires the Lyra research backend")
        if len(images) > settings.lyra_multiview_max_images:
            raise HTTPException(422, f"Provide 2 to {settings.lyra_multiview_max_images} images")
        if set(await request.form()) != {"images"}:
            raise HTTPException(422, "Multiview reconstruction accepts only repeated images fields")
        temporary_dir = settings.data_root / "cache/uploads"
        temporary_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_dir) as temp:
            sources, normalized_images = [], []
            remaining = settings.max_upload_bytes
            for index, image in enumerate(images):
                source, normalized = Path(temp) / f"source-{index}", Path(temp) / f"normalized-{index}.png"
                remaining -= await save_upload(image, source, normalized, settings, remaining)
                sources.append(source)
                normalized_images.append(normalized)
            job_id = await enqueue(request.app.state.manager.submit_multiview, normalized_images, sources)
        return JobAccepted(job_id=job_id)
    finally:
        for image in images:
            await image.close()


@router.get("/style/options", dependencies=Protected, summary="Bounded StyleID appearance controls")
async def style_options(request: Request):
    return {"enabled": request.app.state.settings.world_generation_model == "lyra2_dmd",
            "gamma": {"min": .3, "max": .95, "default": .75,
                      "presets": {"faithful": .9, "balanced": .75, "painterly": .5, "strong": .3}},
            "requires": "completed retained single_image Lyra photo job with video and cameras",
            "stages": ["keyframe_selection", "keyframe_stylization", "appearance_optimization", "appearance_export"],
            "gamma_requires_new_job": True, "local_crossing_requires_new_job": False}


@router.post("/jobs/{job_id}/stylize", status_code=202, response_model=JobAccepted, dependencies=Protected,
             summary="Queue a shared-geometry painting appearance from a completed realistic Lyra scene")
async def stylize(job_id: str, request: Request,
                  painting: Annotated[UploadFile, File(description="Original painting style reference")],
                  gamma: Annotated[float, Form(ge=.3, le=.95)] = .75):
    valid_job_id(job_id)
    if set(await request.form()) - {"painting", "gamma"}:
        await painting.close()
        raise HTTPException(422, "Only painting and gamma fields are accepted")
    settings = request.app.state.settings
    temporary = settings.data_root / "cache/uploads"
    temporary.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=temporary) as temp:
        original, normalized = Path(temp) / "source", Path(temp) / "normalized.png"
        await save_upload(painting, original, normalized, settings, settings.max_upload_bytes)
        try:
            derived = await enqueue(request.app.state.manager.submit_appearance, job_id, normalized, original, gamma)
        except ValueError as error:
            raise HTTPException(409, str(error)) from None
    return JobAccepted(job_id=derived)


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
                     model=json.loads(row["request"]).get("_model", "flashworld"),
                     mode=json.loads(row["request"]).get("mode", "single_image"),
                     source_job_id=json.loads(row["request"]).get("source_job_id"),
                     gamma=json.loads(row["request"]).get("gamma"),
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
