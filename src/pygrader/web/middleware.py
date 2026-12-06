"""ASGI middleware that caps request body size before FastAPI parses it."""

from __future__ import annotations

import json

from starlette.types import ASGIApp, Message, Receive, Scope, Send

MAX_HTTP_BODY_BYTES = 3 * 1024 * 1024


class MaxBodySizeMiddleware:
    """Pure ASGI middleware rejecting requests larger than ``max_bytes`` before parsing."""

    def __init__(self, app: ASGIApp, max_bytes: int = MAX_HTTP_BODY_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    @staticmethod
    async def _send_json_error(send: Send, status_code: int, detail: str) -> None:
        body = json.dumps({"detail": detail}).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": status_code,
                "headers": [
                    (b"content-type", b"application/json; charset=utf-8"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body, "more_body": False})

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = {name.lower(): val for name, val in (scope.get("headers") or ())}
        raw_cl = headers.get(b"content-length")
        if raw_cl is not None:
            try:
                decoded_cl = raw_cl.decode("ascii").strip()
                if not decoded_cl.isdigit():
                    raise ValueError("non-digit content-length")
                content_length = int(decoded_cl)
            except (UnicodeDecodeError, ValueError):
                await self._send_json_error(send, 400, "Invalid Content-Length header")
                return
            if content_length > self.max_bytes:
                await self._send_json_error(
                    send,
                    413,
                    f"Request body exceeds {self.max_bytes} bytes limit",
                )
                return

        method = str(scope.get("method", "GET")).upper()
        has_body_hint = (
            method in {"POST", "PUT", "PATCH"}
            or b"transfer-encoding" in headers
            or (raw_cl is not None and raw_cl != b"0")
        )
        if not has_body_hint:
            await self.app(scope, receive, send)
            return

        # Pre-read streamed request chunks up to max_bytes before Starlette parses multipart/JSON.
        chunks: list[bytes] = []
        total_bytes = 0
        while True:
            message = await receive()
            msg_type = message["type"]
            if msg_type == "http.disconnect":
                return
            if msg_type == "http.request":
                chunk = message.get("body", b"")
                total_bytes += len(chunk)
                if total_bytes > self.max_bytes:
                    await self._send_json_error(
                        send,
                        413,
                        f"Request body exceeds {self.max_bytes} bytes limit",
                    )
                    return
                if chunk:
                    chunks.append(chunk)
                if not message.get("more_body", False):
                    break

        buffered = b"".join(chunks)
        body_delivered = False

        async def replay_receive() -> Message:
            nonlocal body_delivered
            if not body_delivered:
                body_delivered = True
                return {"type": "http.request", "body": buffered, "more_body": False}
            return await receive()

        await self.app(scope, replay_receive, send)
