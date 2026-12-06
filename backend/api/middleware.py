import secrets

from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse


class BodyTooLarge(HTTPException):
    def __init__(self):
        super().__init__(413, "Upload exceeds body limit")


class RequestGuard:
    """Authenticate before multipart parsing and enforce actual streamed body size."""

    def __init__(self, app, api_key: str, max_body_bytes: int):
        self.app = app
        self.api_key = api_key
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        path = scope.get("path", "")
        # CORS middleware is outermost; it handles browser preflight requests.
        if path.startswith("/api/") and path != "/api/health":
            key = headers.get(b"x-api-key", b"")
            if not secrets.compare_digest(key, self.api_key.encode()):
                return await JSONResponse({"detail": "Invalid or missing API key"}, status_code=401)(scope, receive, send)
        if scope["method"] == "POST":
            try:
                length = int(headers.get(b"content-length", b"0"))
                if length < 0:
                    raise ValueError
            except ValueError:
                return await JSONResponse({"detail": "Invalid Content-Length"}, status_code=400)(scope, receive, send)
            if length > self.max_body_bytes:
                return await JSONResponse({"detail": "Upload exceeds body limit"}, status_code=413)(scope, receive, send)
        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > self.max_body_bytes:
                raise BodyTooLarge
            return message

        await self.app(scope, limited_receive, send)
