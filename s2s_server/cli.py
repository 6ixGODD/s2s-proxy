"""CLI for s2s_server — launch the WebSocket server from the command line.

Usage::

    # Using the installed entry point:
    s2s-server serve

    # Override host/port:
    s2s-server serve --host 127.0.0.1 --port 9000

    # Load a YAML config file (env vars and CLI flags still override it):
    s2s-server serve --config config.yaml

    # Multi-worker mode (each worker reads config from env):
    s2s-server serve --workers 4

    # Equivalent uvicorn factory invocation (useful with external process managers):
    uvicorn s2s_server.app:get_application --factory --workers 4

Configuration priority (highest → lowest):
    CLI flags > environment variables (S2S_*) > .env file > config file > defaults
"""

from __future__ import annotations

import pathlib
import typing as t

import typer
import uvicorn

app = typer.Typer(
    name="s2s-server",
    help="s2s-server — production WebSocket server for the speech-to-speech pipeline",
    no_args_is_help=True,
    add_completion=False,
)


@app.command()
def serve(
    config: t.Annotated[
        pathlib.Path | None,
        typer.Option("--config", "-c", help="YAML or JSON config file (lower priority than env vars)."),
    ] = None,
    host: t.Annotated[
        str | None,
        typer.Option("--host", help="Bind host (overrides S2S_HOST)."),
    ] = None,
    port: t.Annotated[
        int | None,
        typer.Option("--port", "-p", help="Bind port (overrides S2S_PORT)."),
    ] = None,
    workers: t.Annotated[
        int | None,
        typer.Option("--workers", "-w", min=1, help="Number of uvicorn worker processes."),
    ] = None,
    log_level: t.Annotated[
        str | None,
        typer.Option("--log-level", "-l", help="Log level: debug|info|warning|error|critical."),
    ] = None,
) -> None:
    """Start the s2s WebSocket server."""
    from s2s_server.config import build_settings

    try:
        settings = build_settings(
            config_path=config,
            host=host,
            port=port,
            workers=workers,
            log_level=log_level,
        )
    except FileNotFoundError as exc:
        typer.echo(f"❌  {exc}", err=True)
        raise typer.Exit(1) from exc
    except ValueError as exc:
        typer.echo(f"❌  Config error: {exc}", err=True)
        raise typer.Exit(1) from exc
    except Exception as exc:
        typer.echo(f"❌  Invalid configuration: {exc}", err=True)
        raise typer.Exit(1) from exc

    typer.echo(f"🚀  s2s-server  {settings.host}:{settings.port}  (workers={settings.workers})")

    if settings.workers > 1:
        # Multi-worker mode: uvicorn forks; each worker reads config from env.
        # Ensure the current env (including any .env values already loaded by
        # pydantic-settings) is inherited by worker processes.  Users should
        # set S2S_* env vars when using multi-worker mode.
        uvicorn.run(
            "s2s_server.app:get_application",
            factory=True,
            host=settings.host,
            port=settings.port,
            workers=settings.workers,
            log_level=settings.log_level.lower(),
        )
    else:
        from s2s_server.app import create_app

        uvicorn_app = create_app(settings)
        uvicorn.run(
            uvicorn_app,
            host=settings.host,
            port=settings.port,
            log_level=settings.log_level.lower(),
        )
