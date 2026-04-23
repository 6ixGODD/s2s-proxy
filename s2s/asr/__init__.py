from __future__ import annotations

import abc
import contextlib
import datetime
import types
import typing as t


class Usage(t.NamedTuple):
    """Usage statistics for a completed ASR session."""

    duration: datetime.timedelta
    """The duration of the ASR session — the time elapsed between the first
    audio chunk sent and the session finish time."""

    timestamp: datetime.datetime
    """The timestamp when the ASR session was created."""

    provider: str | None = None
    """The ASR provider used for the session, e.g., ``"whisper"``,
    ``"google"``, ``"azure"``."""

    extras: dict[str, t.Any] = {}
    """Provider-specific usage details, such as billable audio seconds or
    model version information."""


class Start(t.NamedTuple):
    """Signals the detected beginning of user speech.

    This event is *user-initiated*: it reflects the moment the human speaker
    begins talking, as detected by the ASR provider (e.g., via voice-activity
    detection).  It serves as an **input boundary marker** for the rest of the
    pipeline — for example, the scheduler may use it to interrupt any
    in-flight TTS playback and prepare the Dialogue component for a new turn.

    Only the ASR layer emits this kind of event.  Dialogue and TTS are
    system-driven and have no corresponding speech-start signal.
    """

    timestamp: datetime.datetime
    """The timestamp when the onset of speech was detected."""


class Result(t.NamedTuple):
    """A transcription result emitted during an ASR session."""

    timestamp: datetime.datetime
    """The timestamp when this result was produced."""

    text: str
    """The transcribed text.  May be an unstable partial hypothesis when
    ``is_interim`` is ``True``, or the final committed transcript when
    ``is_interim`` is ``False``."""

    is_interim: bool = False
    """``True`` if this is a partial, unstable hypothesis; ``False`` if it
    is the final, committed transcript for the current utterance segment."""


class Done(t.NamedTuple):
    """Signals the end of an ASR session."""

    timestamp: datetime.datetime
    """The timestamp when the session completed."""

    usage: Usage
    """Usage statistics for the completed ASR session."""


class ASR(t.Protocol):
    """Protocol for ASR provider factories.

    Implementations should return a context-managed :class:`ASRSession` that
    streams audio in and transcription events out.
    """

    async def session(self) -> ASRSession:
        """Create and return a new ASR session.

        Returns:
            A new :class:`ASRSession` instance ready to accept audio data.
        """


class ASRSession(contextlib.AbstractAsyncContextManager):
    """Abstract base class for a single ASR transcription session.

    A session encapsulates one continuous audio stream, typically
    corresponding to one conversational turn.  Use it as an async context
    manager to ensure resources are released correctly::

        async with asr_session as session:
            await session.send(chunk)
            async for event in session.recv():
                ...
    """

    @abc.abstractmethod
    async def start(self) -> None:
        """Start the ASR session.

        This method may perform any necessary initialisation, such as
        establishing connections to external services or allocating resources.
        It should be called before sending any audio data.
        """

    @abc.abstractmethod
    async def send(self, data: bytes) -> None:
        """Push raw audio bytes into the ASR session.

        Args:
            data: A chunk of PCM or encoded audio bytes to transcribe.
                The expected encoding and sample rate are determined by the
                concrete provider implementation.
        """

    @abc.abstractmethod
    def recv(self) -> t.AsyncIterable[Start | Result | Done]:
        """Return an async iterable of transcription events.

        Yields:
            :class:`Start` when speech onset is detected,
            :class:`Result` for each interim or final transcript chunk, and
            :class:`Done` once the session has finished transcribing.
        """

    @abc.abstractmethod
    async def finish(self) -> None:
        """Signal that no more audio will be sent.

        Instructs the provider to flush any buffered audio and emit a final
        :class:`Result` followed by :class:`Done`.  Call this after the last
        :meth:`send` and before consuming the tail of :meth:`recv`.
        """

    @abc.abstractmethod
    async def close(self) -> None:
        """Release all resources held by this session.

        Called automatically when exiting the async context manager. After
        this call the session must not be used again.
        """

    async def __aenter__(self) -> ASRSession:
        """Enter the async context manager.

        Returns:
            The ASRSession instance itself.
        """
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        traceback: types.TracebackType | None,
    ) -> t.Literal[False]:
        """Exit the async context manager, ensuring resources are released.

        Args:
            exc_type: The exception type if an exception occurred, else None.
            exc_val: The exception value if an exception occurred, else None.
            traceback: The traceback if an exception occurred, else None.

        Returns:
            False to propagate any exception that occurred, True to suppress it.
        """
        await self.close()
        return False
