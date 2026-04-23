"""Orchestrator — coordinates ASR, Dialogue, and TTS for one session.

The :class:`Orchestrator` is the central coordinator of the speech-to-speech
pipeline.  It owns the lifecycle of all three worker components and exposes a
simple two-method interface to callers (e.g. a WebSocket handler):

* :meth:`~Orchestrator.send` — deliver raw audio bytes from the client.
* :meth:`~Orchestrator.recv` — async-iterate over pipeline events.

Pipeline events include ASR transcription results, Dialogue text deltas, and
TTS audio chunks.  All three streams are multiplexed into a single ordered
queue so callers can handle them uniformly.

Turn lifecycle (interrupt mode)::

    user speaks → ASR.Start  → cancel any in-flight turn
               → ASR.Result(is_interim=True)*  (forwarded, no new turn)
               → ASR.Result(is_interim=False)  → cancel + start new turn
                   ├─ DialogueTurn streams text deltas to TTS and out_queue
                   └─ TTSTurn synthesises audio and puts it in out_queue
               → turn done → debounce ASR to suppress mic echo

Turn lifecycle (non-interrupt mode)::

    user speaks → ASR.Start  (forwarded, AI keeps speaking)
               → ASR.Result(is_interim=False)
                   ├─ if no turn running: start turn immediately
                   └─ if turn is running: buffer transcript (latest wins)
               → buffered turn starts once current turn completes

Component failure policy:

* **ASR** — fatal on retry exhaustion: session must end.
* **Dialogue** — fatal on retry exhaustion: session must end.
* **TTS** — non-fatal: log + skip audio, session continues.

Dialogue session:
    One :class:`~s2s.lib.dialogue.DialogueSession` is created when the
    Orchestrator is entered and lives for the entire conversation.  This lets
    the underlying model accumulate conversation context across turns without
    re-establishing connections.
"""

from __future__ import annotations

import asyncio
import contextlib
import types
import typing as t

from s2s import asr
from s2s import dialogue
from s2s import tts
from s2s.exceptions import ASRUnavailableError
from s2s.exceptions import DialogueUnavailableError
from s2s.mixins import LoggingMixin
from s2s.workers.asr import ASRWorker
from s2s.workers.dialogue import DialogueTurn
from s2s.workers.tts import TTSTurn

# Sentinel placed in _out_queue to signal end of the event stream.
_STOP = object()

#: Union of all event types the orchestrator can emit.
type PipelineEvent = asr.Start | asr.Result | asr.Done | dialogue.Delta | dialogue.Done | tts.Delta | tts.Done


class Orchestrator(LoggingMixin):
    """Orchestrates ASR, Dialogue, and TTS for one conversation session.

    Use as an async context manager::

        async with Orchestrator(asr_factory, dialogue_factory, tts_factory) as orc:
            # In your WebSocket receive loop:
            await orc.send(audio_bytes)

            # In your WebSocket send loop:
            async for event in orc.recv():
                ...

    Args:
        asr_factory: Factory that creates :class:`~s2s.lib.asr.ASRSession`
            instances.
        dialogue_factory: Factory that creates the long-lived
            :class:`~s2s.lib.dialogue.DialogueSession`.  One session is opened
            in ``__aenter__`` and closed in ``__aexit__``.
        tts_factory: Factory that creates :class:`~s2s.lib.tts.TTSSession`
            instances.
        interrupt: If ``True`` (default), any in-flight Dialogue+TTS turn is
            cancelled when the user begins speaking again (:class:`~s2s.lib.asr.Start`
            or a new final :class:`~s2s.lib.asr.Result`).  If ``False``, the
            current turn finishes before the buffered transcript is processed;
            only the most recent pending transcript is kept.
        asr_max_retries: Maximum consecutive ASR session failures before the
            worker gives up and raises :class:`~s2s.exceptions.ASRUnavailableError`.
        dialogue_max_retries: Maximum pre-stream Dialogue failures per turn
            before the turn raises
            :class:`~s2s.exceptions.DialogueUnavailableError`.
        tts_max_retries: Maximum TTS failures per turn before the turn skips
            audio silently (non-fatal).
        debounce_after_tts: Seconds to suppress ASR events after TTS finishes
            to avoid microphone echo triggering a new turn.  Only applied in
            interrupt mode.
        max_history: Maximum number of conversation *turns* to keep in the
            display history.  The Dialogue session manages its own LLM context
            window independently.
    """

    __logtag__ = "orchestrator.Orchestrator"

    def __init__(
        self,
        asr_factory: asr.ASR,
        dialogue_factory: dialogue.Dialogue,
        tts_factory: tts.TTS,
        *,
        interrupt: bool = True,
        asr_max_retries: int = 3,
        dialogue_max_retries: int = 2,
        tts_max_retries: int = 2,
        debounce_after_tts: float = 2.0,
        max_history: int = 20,
    ) -> None:
        super().__init__()
        self._dialogue_factory = dialogue_factory
        self._tts_factory = tts_factory
        self._interrupt = interrupt
        self._debounce_after_tts = debounce_after_tts
        self._max_history = max_history
        self._dialogue_max_retries = dialogue_max_retries
        self._tts_max_retries = tts_max_retries

        # Internal queue: ASRWorker → _dispatch
        self._asr_queue: asyncio.Queue = asyncio.Queue()
        # Caller-facing queue: all pipeline events → recv()
        self._out_queue: asyncio.Queue = asyncio.Queue()

        self._asr_worker = ASRWorker(
            asr_factory,
            self._asr_queue,
            max_retries=asr_max_retries,
            debounce_default=debounce_after_tts,
        )

        self._history: list[dialogue.Message] = []
        self._current_turn: asyncio.Task | None = None
        self._dispatch_task: asyncio.Task | None = None
        self._dialogue_session: dialogue.DialogueSession | None = None
        # Buffered transcript in non-interrupt mode (latest wins).
        self._pending_transcript: str | None = None

    # ------------------------------------------------------------------
    # Async context manager
    # ------------------------------------------------------------------

    async def __aenter__(self) -> Orchestrator:
        self._dialogue_session = self._dialogue_factory.session()
        await self._dialogue_session.__aenter__()
        self._asr_worker.start()
        self._dispatch_task = asyncio.create_task(self._dispatch(), name="orc-dispatch")
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        tb: types.TracebackType | None,
    ) -> t.Literal[False]:
        # Shutdown order: turn → dispatch → ASR worker → dialogue session → signal recv()
        await self._cancel_current_turn()
        if self._dispatch_task and not self._dispatch_task.done():
            self._dispatch_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._dispatch_task
        await self._asr_worker.stop()
        if self._dialogue_session is not None:
            await self._dialogue_session.__aexit__(None, None, None)
        await self._out_queue.put(_STOP)
        return False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def send(self, audio: bytes) -> None:
        """Forward a raw audio chunk from the client to the ASR worker.

        Args:
            audio: PCM or encoded audio bytes from the WebSocket stream.
        """
        await self._asr_worker.send(audio)

    async def recv(self) -> t.AsyncGenerator[PipelineEvent, None]:
        """Yield pipeline events until the session ends.

        Yields:
            Events from ASR, Dialogue, and TTS in arrival order.

        Raises:
            ASRUnavailableError: When ASR exhausts its retries.
            DialogueUnavailableError: When Dialogue exhausts its retries.
        """
        while True:
            item = await self._out_queue.get()
            if item is _STOP:
                return
            if isinstance(item, BaseException):
                raise item
            yield item  # type: ignore[misc]

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _dispatch(self) -> None:
        """Read from the ASR queue and drive turn lifecycle."""
        while True:
            try:
                event = await self._asr_queue.get()
            except asyncio.CancelledError:
                return

            if isinstance(event, ASRUnavailableError):
                self.logger.error("ASR unavailable; terminating session")
                await self._out_queue.put(event)
                await self._out_queue.put(_STOP)
                return

            # Forward every ASR event to the caller.
            await self._out_queue.put(event)

            if isinstance(event, asr.Start):
                if self._interrupt:
                    self.logger.debug("ASR Start: interrupting current turn")
                    await self._cancel_current_turn()
                # Non-interrupt: user started speaking, AI keeps talking.

            elif isinstance(event, asr.Result) and not event.is_interim:
                if self._interrupt:
                    await self._cancel_current_turn()
                    self.logger.info(f"New turn: {event.text!r}")
                    self._current_turn = asyncio.create_task(self._run_turn(event.text), name="orc-turn")
                    self._current_turn.add_done_callback(self._on_turn_done)
                else:
                    if self._current_turn is None or self._current_turn.done():
                        self.logger.info(f"New turn: {event.text!r}")
                        self._current_turn = asyncio.create_task(self._run_turn(event.text), name="orc-turn")
                        self._current_turn.add_done_callback(self._on_turn_done)
                    else:
                        self.logger.info(f"Buffering turn (non-interrupt): {event.text!r}")
                        self._pending_transcript = event.text

    def _on_turn_done(self, task: asyncio.Task) -> None:
        """Handle normal turn completion or fatal Dialogue failure."""
        if task.cancelled():
            return  # interrupted turn — no action needed

        exc = task.exception()
        if exc is None:
            # Turn completed normally.
            if self._interrupt:
                # Debounce ASR to suppress mic echo of TTS playback.
                self._asr_worker.debounce_for(self._debounce_after_tts)
            # Start any pending turn (relevant in non-interrupt mode).
            self._start_pending_turn()
        elif isinstance(exc, DialogueUnavailableError):
            # Fatal: signal recv() to raise and stop.
            self.logger.error("Dialogue unavailable; terminating session")
            self._out_queue.put_nowait(exc)
            self._out_queue.put_nowait(_STOP)
        else:
            # Unexpected error — surface it to the caller.
            self.logger.error("Unexpected turn error", exc_info=exc)
            self._out_queue.put_nowait(exc)
            self._out_queue.put_nowait(_STOP)

    def _start_pending_turn(self) -> None:
        """If a transcript was buffered in non-interrupt mode, start it now."""
        if self._pending_transcript is None:
            return
        transcript = self._pending_transcript
        self._pending_transcript = None
        self.logger.info(f"Starting pending turn: {transcript!r}")
        self._current_turn = asyncio.create_task(self._run_turn(transcript), name="orc-turn")
        self._current_turn.add_done_callback(self._on_turn_done)

    async def _run_turn(self, transcript: str) -> None:
        """Run one Dialogue+TTS turn for the given *transcript*.

        Both components share an :class:`asyncio.TaskGroup` so that either
        one being cancelled propagates to the other, keeping them in sync.

        Raises:
            DialogueUnavailableError: Re-raised from the TaskGroup's
                ExceptionGroup if Dialogue exhausts its retries.
        """
        assert self._dialogue_session is not None, "Orchestrator not entered"

        message = dialogue.Message("user", transcript)
        # Unbounded queue — Dialogue is never blocked by a slow TTS consumer.
        text_queue: asyncio.Queue[str | None] = asyncio.Queue()

        dialogue_turn = DialogueTurn(max_retries=self._dialogue_max_retries)
        tts_turn = TTSTurn(self._tts_factory, max_retries=self._tts_max_retries)

        try:
            async with asyncio.TaskGroup() as tg:
                tg.create_task(
                    dialogue_turn.run(self._dialogue_session, message, self._history, text_queue, self._out_queue)
                )
                tg.create_task(tts_turn.run(text_queue, self._out_queue))
        except* DialogueUnavailableError as eg:
            # Unwrap from ExceptionGroup so _on_turn_done sees the plain error.
            raise eg.exceptions[0] from eg

        # Trim display history to avoid unbounded growth.
        max_msgs = self._max_history * 2  # each turn = user msg + assistant msg
        if len(self._history) > max_msgs:
            self._history = self._history[-max_msgs:]

    async def _cancel_current_turn(self) -> None:
        """Cancel the running turn task and wait for it to exit cleanly."""
        if self._current_turn is None or self._current_turn.done():
            return
        self._current_turn.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await self._current_turn
        self._current_turn = None
