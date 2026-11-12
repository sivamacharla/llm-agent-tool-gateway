"""Agent API: chat (JSON or SSE stream of execution-trace events), login proxy, catalog, metrics.

The agent never verifies or inspects the user's token. It forwards it to the gateway, which is the
only service holding the JWT signing key. The LLM never sees any token.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Literal

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .config import AgentSettings, get_agent_settings
from .gateway_client import GatewayError
from .graph import AgentRuntime
from .telemetry import setup_telemetry

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("agent")


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=20)


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


def _bearer(authorization: str | None) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "Sign in first: missing bearer token", headers={"WWW-Authenticate": "Bearer"})
    return authorization[7:].strip()


def create_app(settings: AgentSettings | None = None, runtime: AgentRuntime | None = None) -> FastAPI:
    settings = settings or get_agent_settings()
    setup_telemetry("llm-agent", settings.otel_exporter, settings.otel_endpoint)
    runtime = runtime or AgentRuntime.from_settings(settings)

    app = FastAPI(title="LLM Agent", version="1.0.0")
    app.state.runtime = runtime
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health():
        return {"status": "ok", "llm": runtime.llm.name, "mode": "offline" if settings.offline else "openai"}

    @app.post("/api/login")
    def login(body: LoginRequest):
        try:
            return runtime.gateway.login(body.username, body.password)
        except GatewayError as exc:
            raise HTTPException(exc.status, str(exc)) from exc

    @app.get("/api/tools")
    def tools():
        try:
            catalog = runtime.catalog()
        except GatewayError as exc:
            raise HTTPException(502, f"Gateway error: {exc}") from exc
        return {
            "tools": [
                {k: t[k] for k in ("name", "description", "side_effect", "requires_approval", "scope")} for t in catalog
            ]
        }

    @app.get("/api/metrics")
    def metrics():
        return runtime.stats.snapshot()

    @app.post("/api/chat")
    def chat(body: ChatRequest, authorization: str | None = Header(default=None)):
        token = _bearer(authorization)
        events = list(runtime.run(body.message, [m.model_dump() for m in body.history], token))
        return {"final": events[-1], "trace": events[1:-1], "correlation_id": events[0]["correlation_id"]}

    @app.post("/api/chat/stream")
    async def chat_stream(body: ChatRequest, authorization: str | None = Header(default=None)):
        token = _bearer(authorization)
        history = [m.model_dump() for m in body.history]
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()

        def worker():
            # The whole turn runs on one worker thread, so the OpenTelemetry span context stays intact.
            try:
                for event in runtime.run(body.message, history, token):
                    loop.call_soon_threadsafe(queue.put_nowait, event)
            except Exception as exc:
                log.exception("agent turn failed")
                loop.call_soon_threadsafe(queue.put_nowait, {"type": "error", "message": type(exc).__name__})
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        loop.run_in_executor(None, worker)

        async def events():
            while (event := await queue.get()) is not None:
                yield f"event: {event['type']}\ndata: {json.dumps(event, default=str)}\n\n"

        return StreamingResponse(
            events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        )

    return app
