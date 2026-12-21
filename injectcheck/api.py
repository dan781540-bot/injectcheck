"""Optional FastAPI service with a streaming request-body size limit."""

from __future__ import annotations

import json
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .core import MAX_INPUT_CHARS, Report, check_prompt

MAX_REQUEST_BYTES = 512 * 1024


class CheckBody(BaseModel):
    text: str = Field(max_length=MAX_INPUT_CHARS)
    use_llm: bool = True


class RequestBodyLimitMiddleware:
    """Reject oversized /check request bodies before FastAPI parses JSON."""

    def __init__(self, app: Any, max_bytes: int = MAX_REQUEST_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or scope.get("path") != "/check" or scope.get("method") != "POST":
            await self.app(scope, receive, send)
            return

        headers = {key.lower(): value for key, value in scope.get("headers", [])}
        content_length = headers.get(b"content-length")
        if content_length:
            try:
                if int(content_length) > self.max_bytes:
                    await self._too_large(send)
                    return
            except ValueError:
                await self._too_large(send)
                return

        chunks = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if message["type"] != "http.request":
                continue
            part = message.get("body", b"")
            if len(chunks) + len(part) > self.max_bytes:
                await self._too_large(send)
                return
            chunks.extend(part)
            if not message.get("more_body", False):
                break

        sent = False

        async def replay_body() -> dict[str, Any]:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": bytes(chunks), "more_body": False}
            return {"type": "http.disconnect"}

        await self.app(scope, replay_body, send)

    @staticmethod
    async def _too_large(send: Any) -> None:
        body = json.dumps({"detail": "Request body too large"}).encode("utf-8")
        await send({
            "type": "http.response.start",
            "status": 413,
            "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode("ascii"))],
        })
        await send({"type": "http.response.body", "body": body})


def create_app(client: Any = None, model: str = "llama3.2:3b", use_llm: bool = False) -> FastAPI:
    """Build the API for local execution or tests; no server is started here."""
    web = FastAPI(title="InjectCheck", description="Advisory prompt risk scoring; not a security boundary.")
    web.add_middleware(RequestBodyLimitMiddleware, max_bytes=MAX_REQUEST_BYTES)

    @web.post("/check")
    def check_endpoint(body: CheckBody) -> dict[str, Any]:
        report: Report = check_prompt(body.text, client=client, model=model, use_llm=body.use_llm and use_llm)
        return {
            "verdict": report.verdict,
            "score": report.score,
            "heuristic_score": report.heuristic_score,
            "llm_score": report.llm_score,
            "llm_complete": report.llm_complete,
            "llm_chunks_scanned": report.llm_chunks_scanned,
            "findings": [
                {"category": finding.category, "snippet": finding.snippet, "weight": finding.weight}
                for finding in report.findings
            ],
            "explanation": report.explanation,
            "llm_error": report.llm_error,
            "limitations": "Advisory only; false positives and false negatives are possible.",
        }

    return web
