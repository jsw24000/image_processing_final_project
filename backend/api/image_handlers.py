"""Multipart/HTTP boundary for the team's image services."""
from fastapi import HTTPException, UploadFile
from fastapi.responses import Response

from backend.services.image_translation.service import ImageServiceError, ImageTranslationService


async def handle_image(image: UploadFile, service: ImageTranslationService, *, translate: bool) -> Response:
    try:
        if image.content_type not in ("image/png", "image/jpeg"):
            raise ImageServiceError(415, "Use image/jpeg or image/png")
        content = await image.read(service.settings.max_upload_bytes + 1)
        if len(content) > service.settings.max_upload_bytes:
            raise ImageServiceError(413, "Image exceeds upload limit")
        result = await service.translate(content) if translate else await service.preprocess(content)
    except ImageServiceError as error:
        headers = {"Retry-After": "30"} if error.status_code == 429 else None
        raise HTTPException(error.status_code, str(error), headers=headers) from error
    finally:
        await image.close()
    return Response(result.content, media_type=result.media_type,
                    headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"})
