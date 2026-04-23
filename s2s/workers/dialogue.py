from __future__ import annotations

import asyncio

from s2s.dialogue import Delta
from s2s.dialogue import DialogueSession
from s2s.dialogue import Done
from s2s.dialogue import Message
from s2s.exceptions import DialogueUnavailableError
from s2s.mixins import LoggingMixin
from s2s.utils import backoff


class DialogueTurn(LoggingMixin):
    """Executes one dialogue turn with retry and history management.

    Created per user utterance by the orchestrator.  Designed to run inside
    an :class:`asyncio.TaskGroup` alongside :class:`~s2s.workers.tts.TTSTurn`.

    The session is shared and long-lived — it is created once by the
    orchestrator and passed into each :meth:`run` call.  This lets the
    underlying model maintain conversation context across turns without
    re-establishing connections.

    Failure policy:

    * **Pre-stream failure** (no deltas yet): retry up to *max_retries* with
      exponential backoff.  On exhaustion raises
      :class:`~s2s.exceptions.DialogueUnavailableError` — **fatal**.
    * **Mid-stream failure** (some deltas received): accept the partial
      response, mark it ``"[truncated]"`` in history, signal TTS to stop,
      and return normally.
    * **Interrupt** (:class:`asyncio.CancelledError`): save the partial
      response as ``"[interrupted]"`` in history, signal TTS to stop, and
      re-raise so the :class:`asyncio.TaskGroup` propagates cancellation.

    In all cases a ``None`` sentinel is placed in *text_queue* before
    returning or raising, ensuring TTSTurn is never left blocked on a read.

    Note:
        The session's internal LLM history is only updated on successful
        completion.  Interrupted or truncated turns are NOT reflected in the
        session's history, keeping the LLM context clean.
    """

    __logtag__ = "workers.dialogue.DialogueTurn"

    def __init__(self, *, max_retries: int = 2) -> None:
        super().__init__()
        self._max_retries = max_retries

    async def run(
        self,
        session: DialogueSession,
        message: Message,
        history: list[Message],
        text_queue: asyncio.Queue[str | None],
        out_queue: asyncio.Queue,
    ) -> None:
        """Execute the turn.

        Args:
            session: The long-lived :class:`~s2s.lib.dialogue.DialogueSession`
                shared across all turns in this conversation.
            message: The user message for this turn.
            history: Mutable display-history list updated in-place on
                completion or interrupt (separate from the session's LLM
                context).
            text_queue: Receives plain-text chunks for the TTS worker,
                terminated by ``None``.
            out_queue: Receives :class:`~s2s.lib.dialogue.Delta` and
                :class:`~s2s.lib.dialogue.Done` events for the caller.

        Raises:
            DialogueUnavailableError: If the dialogue backend fails before
                emitting any output and retries are exhausted.
        """
        for attempt in range(self._max_retries + 1):
            accumulated = ""
            try:
                async for event in session.send(message):
                    if isinstance(event, Delta):
                        accumulated += event.chunk
                        await text_queue.put(event.chunk)
                        await out_queue.put(event)
                    elif isinstance(event, Done):
                        await text_queue.put(None)
                        history.append(message)
                        history.append(Message("assistant", accumulated))
                        await out_queue.put(event)
                        return  # success

            except asyncio.CancelledError:
                if accumulated:
                    history.append(message)
                    history.append(Message("assistant", accumulated + " [interrupted]"))
                await text_queue.put(None)
                raise  # propagate to TaskGroup

            except Exception as e:
                if accumulated:
                    # Failed mid-stream: don't retry — accept what arrived.
                    self.logger.error(
                        "Dialogue failed mid-stream; accepting partial response",
                        exc_info=True,
                    )
                    history.append(message)
                    history.append(Message("assistant", accumulated + " [truncated]"))
                    await text_queue.put(None)
                    return

                # Failed before any output — retry.
                self.logger.exception(f"Dialogue pre-stream failure (attempt {attempt + 1}/{self._max_retries + 1})")
                if attempt >= self._max_retries:
                    await text_queue.put(None)
                    raise DialogueUnavailableError(f"Dialogue unavailable after {self._max_retries} retries") from e

                delay = backoff(attempt)
                self.logger.warning(f"Retrying Dialogue in {delay:.1f}s")
                await asyncio.sleep(delay)
