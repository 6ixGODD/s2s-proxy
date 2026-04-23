"""WebSocket connection handler for s2s_server.

Each accepted WebSocket connection is managed by one :class:`ConnectionHandler`
instance.  The handler runs two concurrent tasks:

* **recv_loop** — reads binary frames from the WebSocket, deserialises them as
  :class:`~s2s_server.proto.s2s_pb2.ClientMessage` protobuf messages, and
  forwards audio chunks to the :class:`~s2s.orchestrator.Orchestrator`.

* **send_loop** — consumes pipeline events from ``orc.recv()``, serialises
  each as a :class:`~s2s_server.proto.s2s_pb2.ServerMessage` protobuf, and
  sends the binary frame to the client.

Shutdown sequencing
-------------------

* **Client disconnects** → ``recv_loop`` exits (WebSocket raises on next read)
  → orchestrator teardown runs (``__aexit__`` puts ``_STOP`` in the event
  queue) → ``send_loop`` drains remaining events and exits.
* **Fatal pipeline error** → ``send_loop`` catches the exception, sends an
  ``ErrorEvent`` frame to the client, and exits → ``recv_loop`` is cancelled.
* **FinishAudio** → ``recv_loop`` breaks cleanly after the frame → same path
  as client disconnect above.

In all cases both tasks are joined before the handler returns.
"""

from __future__ import annotations

import asyncio
import contextlib
import time

from fastapi import WebSocket
from fastapi.websockets import WebSocketState
from loguru import logger

from s2s import asr
from s2s import dialogue
from s2s import tts
from s2s.exceptions import ASRUnavailableError
from s2s.exceptions import DialogueUnavailableError
from s2s.orchestrator import Orchestrator
from s2s_server.proto import s2s_pb2


def _ts() -> int:
    """Current UTC time as Unix epoch milliseconds."""
    return int(time.time() * 1000)


def _to_server_message(event: object) -> s2s_pb2.ServerMessage:
    """Convert a pipeline event to a :class:`~s2s_pb2.ServerMessage`."""
    ts = _ts()

    if isinstance(event, asr.Start):
        return s2s_pb2.ServerMessage(asr_start=s2s_pb2.ASRStartEvent(timestamp_ms=ts))
    if isinstance(event, asr.Result):
        return s2s_pb2.ServerMessage(
            asr_result=s2s_pb2.ASRResultEvent(
                timestamp_ms=ts,
                text=event.text,
                is_interim=event.is_interim,
            )
        )
    if isinstance(event, asr.Done):
        return s2s_pb2.ServerMessage(asr_done=s2s_pb2.ASRDoneEvent(timestamp_ms=ts))

    if isinstance(event, dialogue.Delta):
        return s2s_pb2.ServerMessage(
            llm_delta=s2s_pb2.LLMDeltaEvent(
                timestamp_ms=ts,
                chunk=event.chunk,
                index=event.index,
            )
        )
    if isinstance(event, dialogue.Done):
        extras = event.usage.extras or {}
        return s2s_pb2.ServerMessage(
            llm_done=s2s_pb2.LLMDoneEvent(
                timestamp_ms=ts,
                prompt_tokens=extras.get("prompt_tokens", 0),
                completion_tokens=extras.get("completion_tokens", 0),
            )
        )

    if isinstance(event, tts.Delta):
        return s2s_pb2.ServerMessage(
            tts_delta=s2s_pb2.TTSDeltaEvent(
                timestamp_ms=ts,
                chunk=event.chunk,
                index=event.index,
            )
        )
    if isinstance(event, tts.Done):
        return s2s_pb2.ServerMessage(
            tts_done=s2s_pb2.TTSDoneEvent(
                timestamp_ms=ts,
                chars_synthesised=event.usage.chars,
            )
        )

    # Unknown event type — emit an informational error frame (non-fatal).
    return s2s_pb2.ServerMessage(
        error=s2s_pb2.ErrorEvent(
            code="UnknownEvent",
            message=f"Unhandled pipeline event: {type(event).__name__}",
            fatal=False,
        )
    )


def _error_frame(code: str, message: str, *, fatal: bool = True) -> bytes:
    """Serialise a fatal :class:`~s2s_pb2.ErrorEvent` frame."""
    msg = s2s_pb2.ServerMessage(
        error=s2s_pb2.ErrorEvent(
            code=code,
            message=message,
            fatal=fatal,
        )
    )
    return msg.SerializeToString()


class ConnectionHandler:
    """Manages one WebSocket ↔ Orchestrator session.

    Args:
        ws: The accepted FastAPI :class:`~fastapi.WebSocket`.
        orchestrator: A fresh :class:`~s2s.orchestrator.Orchestrator` for
            this connection (created by :meth:`~s2s_server.container.Container.new_orchestrator`).
    """

    def __init__(self, ws: WebSocket, orchestrator: Orchestrator) -> None:
        self._ws = ws
        self._orc = orchestrator

    async def run(self) -> None:
        """Drive the full lifecycle of one WebSocket connection.

        Returns when the client disconnects or a fatal pipeline error occurs.
        """
        send_t: asyncio.Task[None] | None = None
        recv_t: asyncio.Task[None] | None = None
        try:
            async with self._orc as orc:
                send_t = asyncio.create_task(self._send_loop(orc), name="ws-send")
                recv_t = asyncio.create_task(self._recv_loop(orc), name="ws-recv")

                # Wait for whichever task finishes first.
                done, pending = await asyncio.wait(
                    {recv_t, send_t},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for t in pending:
                    t.cancel()

            # Orchestrator __aexit__ has run; drain any tasks still winding down.
            await asyncio.gather(recv_t, send_t, return_exceptions=True)

            # Re-raise any fatal pipeline exception from send_loop.
            for task in done:
                if not task.cancelled() and task.exception() is not None:
                    raise task.exception()  # type: ignore[misc]

        except (ASRUnavailableError, DialogueUnavailableError) as exc:
            logger.error("Fatal pipeline error: {}", exc)
            await self._try_send_error(type(exc).__name__, str(exc), fatal=True)
        except Exception as exc:
            logger.exception("Unexpected error in WebSocket handler")
            await self._try_send_error("InternalError", str(exc), fatal=True)
        finally:
            for task in [recv_t, send_t]:
                if task is not None and not task.done():
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await task

    # ------------------------------------------------------------------
    # recv_loop: WebSocket binary frames → Orchestrator.send()
    # ------------------------------------------------------------------

    async def _recv_loop(self, orc: Orchestrator) -> None:
        try:
            async for data in self._ws.iter_bytes():
                msg = s2s_pb2.ClientMessage.FromString(data)
                kind = msg.WhichOneof("payload")
                if kind == "audio_chunk":
                    await orc.send(msg.audio_chunk.data)
                elif kind == "finish_audio":
                    break  # Client finished; let orchestrator drain naturally.
                # Unknown payload kinds are silently ignored.
        except Exception:
            # Any WebSocket error (disconnect, protocol error, etc.) exits gracefully.
            pass

    # ------------------------------------------------------------------
    # send_loop: Orchestrator pipeline events → WebSocket binary frames
    # ------------------------------------------------------------------

    async def _send_loop(self, orc: Orchestrator) -> None:
        try:
            async for event in orc.recv():
                frame = _to_server_message(event).SerializeToString()
                await self._ws.send_bytes(frame)
        except (ASRUnavailableError, DialogueUnavailableError) as exc:
            await self._try_send_error(type(exc).__name__, str(exc), fatal=True)
            raise  # Let run() know it was a fatal error.
        except Exception:
            pass  # WebSocket closed or other transient error.

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    async def _try_send_error(self, code: str, message: str, *, fatal: bool = True) -> None:
        """Best-effort: send an ErrorEvent frame if the WebSocket is still
        open."""
        if self._ws.client_state != WebSocketState.CONNECTED:
            return
        with contextlib.suppress(Exception):
            await self._ws.send_bytes(_error_frame(code, message, fatal=fatal))
