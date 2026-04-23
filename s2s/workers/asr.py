from __future__ import annotations

import asyncio
import contextlib
import time

from s2s.asr import ASR
from s2s.asr import ASRSession
from s2s.exceptions import ASRUnavailableError
from s2s.mixins import LoggingMixin
from s2s.utils import backoff


class ASRWorker(LoggingMixin):
    """Persistent ASR worker for the lifetime of one conversation session.

    Owns a single live :class:`~s2s.lib.asr.ASRSession` and transparently
    restarts it on transient failures.

    Lifecycle::

        worker = ASRWorker(factory, out_queue)
        task = worker.start()  # spawn background loop
        await worker.send(audio_chunk)  # called per WebSocket frame
        await worker.stop()  # graceful shutdown

    Failure policy:
        Transient failures → exponential backoff, restart session.
        After *max_retries* consecutive failures → place
        :class:`~s2s.exceptions.ASRUnavailableError` in *out* and exit.
        This is **fatal**: the orchestrator must end the session.

    Debounce:
        After TTS finishes playing back audio the orchestrator calls
        :meth:`debounce_for` to suppress ASR events for a short window,
        preventing microphone echo from immediately triggering a new turn.
    """

    __logtag__ = "workers.asr.ASRWorker"

    def __init__(
        self,
        factory: ASR,
        out: asyncio.Queue,
        *,
        max_retries: int = 3,
        debounce_default: float = 2.0,
    ) -> None:
        super().__init__()
        self._factory = factory
        self._out = out
        self._max_retries = max_retries
        self._debounce_default = debounce_default

        self._session: ASRSession | None = None
        self._debounce_until: float = 0.0
        self._task: asyncio.Task | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self) -> asyncio.Task:
        """Spawn the background receive loop; return the :class:`asyncio.Task`."""
        self._task = asyncio.create_task(self._run(), name="asr-worker")
        return self._task

    async def send(self, data: bytes) -> None:
        """Forward an audio chunk to the active ASR session.

        Silently drops the chunk when the session is restarting or the
        post-TTS debounce window is active.
        """
        if time.monotonic() < self._debounce_until:
            return
        if self._session is None:
            return
        try:
            await self._session.send(data)
        except Exception:
            self.logger.warning("ASR send failed; dropping audio chunk")

    def debounce_for(self, seconds: float | None = None) -> None:
        """Suppress ASR events for *seconds* after this call.

        Args:
            seconds: Duration of the silence window. Defaults to the
                value of *debounce_default* passed at construction.
        """
        self._debounce_until = time.monotonic() + (seconds if seconds is not None else self._debounce_default)

    async def stop(self) -> None:
        """Cancel the background task and wait for it to finish."""
        if self._task is not None and not self._task.done():
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _run(self) -> None:
        consecutive_failures = 0
        while True:
            try:
                session = await self._factory.session()
                async with session:
                    await session.start()
                    self._session = session
                    consecutive_failures = 0
                    self.logger.info("ASR session started")

                    async for event in session.recv():
                        if time.monotonic() < self._debounce_until:
                            continue
                        await self._out.put(event)

            except asyncio.CancelledError:
                return  # graceful shutdown — do not retry

            except Exception:
                consecutive_failures += 1
                self.logger.exception(f"ASR session error (consecutive={consecutive_failures}/{self._max_retries + 1})")
                if consecutive_failures > self._max_retries:
                    err = ASRUnavailableError(f"ASR unavailable after {self._max_retries} consecutive failures")
                    await self._out.put(err)
                    return  # fatal — stop the worker

                delay = backoff(consecutive_failures - 1)
                self.logger.warning(f"Retrying ASR in {delay:.1f}s")
                await asyncio.sleep(delay)

            finally:
                self._session = None
