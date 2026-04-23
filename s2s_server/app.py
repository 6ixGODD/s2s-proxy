"""FastAPI application factory for s2s_server.

Usage
-----
Programmatic (single-worker)::

    from s2s_server.app import create_app
    from s2s_server.config import build_settings
    import uvicorn

    settings = build_settings()
    app = create_app(settings)
    uvicorn.run(app, host=settings.host, port=settings.port)

Multi-worker / ``uvicorn`` CLI via factory::

    uvicorn s2s_server.app:get_application --factory --workers 4

In the multi-worker case every worker process reads configuration from
environment variables (``S2S_*``) independently.

Routes
------
``GET  /health``
    Liveness probe — always returns ``{"status": "ok"}``.

``WS   /ws``
    Speech-to-speech WebSocket endpoint.  Binary frames carry serialised
    :class:`~s2s_server.proto.s2s_pb2.ClientMessage` protobuf messages
    in and :class:`~s2s_server.proto.s2s_pb2.ServerMessage` out.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi import WebSocket
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from s2s_server import __version__
from s2s_server.config import ServerSettings
from s2s_server.container import Container
from s2s_server.handler import ConnectionHandler


def create_app(settings: ServerSettings) -> FastAPI:
    """Create and configure the FastAPI application.

    Args:
        settings: Validated server configuration.

    Returns:
        A ready-to-serve :class:`~fastapi.FastAPI` instance with the
        container stored on ``app.state.container``.
    """
    container = Container(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.container = container
        app.state.settings = settings
        logger.info(
            "s2s-server {} starting on {}:{}",
            __version__,
            settings.host,
            settings.port,
        )
        yield
        logger.info("s2s-server shutting down")

    app = FastAPI(
        title="s2s-server",
        version=__version__,
        description="Real-time speech-to-speech WebSocket server",
        lifespan=lifespan,
    )

    # Permissive CORS for WebSocket origins — restrict in production via env/config.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------------
    # Routes
    # ------------------------------------------------------------------

    @app.get("/health", tags=["ops"])
    async def health() -> dict[str, str]:
        """Liveness probe."""
        return {"status": "ok", "version": __version__}

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        """Speech-to-speech WebSocket endpoint.

        Binary protocol: every frame is a serialised protobuf message.
        See ``s2s_server/proto/s2s.proto`` for the full schema.
        """
        await ws.accept()
        orc = app.state.container.new_orchestrator()
        handler = ConnectionHandler(ws, orc)
        await handler.run()

    return app


def get_application() -> FastAPI:
    """Application factory for ``uvicorn --factory`` (multi-worker mode).

    Each worker process calls this function independently, reading
    configuration from environment variables (``S2S_*``).

    Usage::

        uvicorn s2s_server.app:get_application --factory --host 0.0.0.0 --port 8000 --workers 4
    """
    from s2s_server.config import ServerSettings  # local import — keep workers independent

    settings = ServerSettings()  # reads from env
    return create_app(settings)
