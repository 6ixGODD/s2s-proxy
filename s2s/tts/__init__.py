"""TTS (Text-to-Speech) abstraction layer for the speech-to-speech pipeline.

This module defines the base protocol and session contract for TTS components.
A TTS component receives text produced by the Dialogue layer and synthesises
it into a stream of audio byte chunks ready for playback.

Session lifecycle::

    async with tts.session() as session:
        await session.send(text_chunk)
        async for event in session.recv():
            if isinstance(event, Delta):
                ...  # play or buffer the audio bytes
            elif isinstance(event, Done):
                ...  # synthesis complete, usage stats available

Design notes:
    * **Text in, audio out** — TTS is the mirror image of ASR: it consumes
      the text stream emitted by the Dialogue component and produces raw
      audio bytes suitable for playback.

    * **Streaming** — audio arrives as an ordered sequence of :class:`Delta`
      chunks so that playback can begin before the complete response has been
      synthesised, keeping end-to-end latency low.

    * **No ``Start`` event** — TTS synthesis is always *system-initiated*.
      There is no user action at this stage that constitutes a speech-start
      boundary; the scheduler controls when synthesis begins.  Completion is
      signalled by :class:`Done`.

Scheduler integration:
    A top-level scheduler feeds the TTS session with text chunks as they
    arrive from the Dialogue :class:`~s2s.lib.dialogue.Delta` stream,
    enabling pipelined, low-latency synthesis.  The scheduler is also
    responsible for interrupting or discarding in-flight synthesis when the
    ASR layer emits a :class:`~s2s.lib.asr.Start` event, indicating that the
    user has begun speaking again.
"""

from __future__ import annotations

import abc
import contextlib
import datetime
import typing as t


class Usage(t.NamedTuple):
    """Usage statistics for a completed TTS operation."""

    chars: int
    """The number of characters in the input text submitted for synthesis."""

    timestamp: datetime.datetime
    """The timestamp when the TTS operation was performed."""

    provider: str | None = None
    """The TTS service provider, e.g., ``"azure"``, ``"google"``,
    ``"elevenlabs"``."""

    extras: dict[str, t.Any] = {}
    """Provider-specific usage details, such as voice IDs, audio format
    information, or cost estimates."""


class Delta(t.NamedTuple):
    """A single streamed chunk of synthesised audio."""

    timestamp: datetime.datetime
    """The timestamp when this chunk was generated."""

    chunk: bytes
    """Raw audio bytes for this chunk.  The encoding and sample rate are
    determined by the concrete TTS provider implementation."""

    index: int
    """The zero-based position of this chunk in the audio stream.  Chunks
    must be played back in index order to produce correct audio."""


class Done(t.NamedTuple):
    """Signals the end of a TTS synthesis session."""

    usage: Usage
    """Usage statistics for the completed TTS operation."""


class TTS(t.Protocol):
    """Protocol for TTS provider factories.

    Implementations should return a context-managed :class:`TTSSession` that
    accepts text input and streams synthesised audio out.
    """

    async def session(self) -> TTSSession:
        """Create and return a new TTS session.

        Returns:
            A new :class:`TTSSession` instance ready to accept text input.
        """


class TTSSession(contextlib.AbstractAsyncContextManager):
    """Abstract base class for a single TTS synthesis session.

    A session corresponds to one continuous synthesis task, typically one
    assistant turn.  Use it as an async context manager::

        async with tts_session as session:
            await session.send(text)
            async for event in session.recv():
                ...
    """

    @abc.abstractmethod
    async def send(self, text: str) -> None:
        """Push a text chunk into the TTS session for synthesis.

        Text may be sent incrementally as it arrives from the Dialogue
        :class:`~s2s.lib.dialogue.Delta` stream, enabling pipelined synthesis
        without waiting for the full response.

        Args:
            text: A plain-text string to synthesise.  Callers should avoid
                splitting mid-word where possible to preserve natural prosody.
        """

    @abc.abstractmethod
    async def finish(self) -> None:
        """Signal that no more text will be sent; flush and finalise synthesis.

        After this call the session will synthesise any remaining buffered
        text and emit the final :class:`Done` event through :meth:`recv`.
        Call this after the last :meth:`send` and before consuming the tail
        of :meth:`recv`.
        """

    @abc.abstractmethod
    def recv(self) -> t.AsyncIterator[Delta | Done]:
        """Return an async iterable of synthesised audio events.

        Yields:
            :class:`Delta` for each audio chunk in order, followed by a
            single :class:`Done` event when synthesis is complete.
        """
