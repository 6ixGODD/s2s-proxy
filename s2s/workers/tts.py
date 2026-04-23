from __future__ import annotations

import asyncio

from s2s.mixins import LoggingMixin
from s2s.tts import TTS
from s2s.tts import TTSSession
from s2s.utils import backoff


class TTSTurn(LoggingMixin):
    """Synthesises audio for one dialogue turn.

    Created per assistant response by the orchestrator.  Designed to run
    alongside :class:`~s2s.workers.dialogue.DialogueTurn` inside an
    :class:`asyncio.TaskGroup`.

    Text arrives via *text_queue* as a stream of :class:`str` chunks
    terminated by ``None`` ("no more text").  Audio events
    (:class:`~s2s.lib.tts.Delta`, :class:`~s2s.lib.tts.Done`) are placed
    in *out_queue*.

    The send-loop and receive-loop run concurrently within an inner
    :class:`asyncio.TaskGroup` so that TTS synthesis is fully pipelined
    with text delivery — audio begins arriving before the LLM has finished
    generating the full response.

    Failure policy:

    * **Failure**: retry up to *max_retries* times with exponential backoff.
      On exhaustion: log the error and **return without raising** — TTS
      failure is non-fatal; the session continues without audio for this
      turn.
    * **Interrupt** (:class:`asyncio.CancelledError`): re-raise immediately
      so the enclosing :class:`asyncio.TaskGroup` can propagate cancellation.
      The *text_queue* is unbounded so :class:`DialogueTurn` is never
      blocked even if TTSTurn exits early.
    """

    __logtag__ = "workers.tts.TTSTurn"

    def __init__(self, factory: TTS, *, max_retries: int = 2) -> None:
        super().__init__()
        self._factory = factory
        self._max_retries = max_retries

    async def run(self, text_queue: asyncio.Queue[str | None], out_queue: asyncio.Queue) -> None:
        """Execute the TTS turn.

        Args:
            text_queue: Source of text chunks from DialogueTurn; ``None``
                signals end-of-turn and triggers :meth:`~s2s.lib.tts.TTSSession.finish`.
            out_queue: Destination for TTS audio events.
        """
        for attempt in range(self._max_retries + 1):
            try:
                session = await self._factory.session()
                async with session, asyncio.TaskGroup() as tg:
                    tg.create_task(self._send_loop(session, text_queue))
                    tg.create_task(self._recv_loop(session, out_queue))
                return  # success

            except asyncio.CancelledError:
                raise  # non-retryable; propagate immediately

            except Exception:
                self.logger.exception(f"TTS failure (attempt {attempt + 1}/{self._max_retries + 1})")
                if attempt >= self._max_retries:
                    self.logger.error("TTS unavailable after retries; skipping audio for this turn")
                    return  # non-fatal — caller continues without audio

                delay = backoff(attempt)
                self.logger.warning(f"Retrying TTS in {delay:.1f}s")
                await asyncio.sleep(delay)

    @staticmethod
    async def _send_loop(session: TTSSession, text_queue: asyncio.Queue[str | None]) -> None:
        while True:
            text = await text_queue.get()
            if text is None:
                await session.finish()
                return
            await session.send(text)

    @staticmethod
    async def _recv_loop(session: TTSSession, out_queue: asyncio.Queue) -> None:
        async for event in session.recv():
            await out_queue.put(event)
