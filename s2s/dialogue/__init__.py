from __future__ import annotations

import abc
import contextlib
import datetime
import typing as t


class Message(t.NamedTuple):
    """A single turn in the conversation history.

    Attributes:
        role: The speaker of this turn — either the human user or the
            assistant.
        content: The plain-text body of the message.
    """

    role: t.Literal["user", "assistant"]
    """The role of the message sender."""

    content: str
    """The plain-text content of the message."""


class Delta(t.NamedTuple):
    """A single streamed chunk of the assistant's response.

    Deltas arrive in order and must be concatenated to reconstruct the full
    response text.  Streaming is mandatory in this interface so that the TTS
    component can begin synthesis before the complete response is available.
    """

    timestamp: datetime.datetime
    """The timestamp when this chunk was produced."""

    chunk: str
    """The incremental text content of this chunk."""

    index: int
    """The zero-based position of this chunk within the current response
    stream.  Can be used to detect gaps or reorder out-of-order delivery."""


class Usage(t.NamedTuple):
    """Usage statistics for a completed Dialogue turn."""

    timestamp: datetime.datetime
    """The timestamp when the usage record was created."""

    provider: str | None = None
    """The underlying model or service provider, e.g., ``"openai"``,
    ``"anthropic"``.  Concrete implementations may surface richer metadata
    via :attr:`extras`."""

    extras: dict[str, t.Any] = {}
    """Provider-specific usage details, such as token counts, latency
    breakdowns, or cost estimates."""


class Done(t.NamedTuple):
    """Signals the end of a streamed Dialogue response."""

    timestamp: datetime.datetime
    """The timestamp when the response stream was closed."""

    usage: Usage
    """Usage statistics for this Dialogue turn."""


class Dialogue(t.Protocol):
    """Protocol for Dialogue provider factories.

    Implementations create :class:`DialogueSession` objects that accept a
    :class:`Message` and return a streaming response.
    """

    def session(self) -> DialogueSession:
        """Create and return a new Dialogue session.

        Returns:
            A new :class:`DialogueSession` instance ready to accept messages.
        """
        ...


class DialogueSession(contextlib.AbstractAsyncContextManager):
    """Abstract base class for a single Dialogue turn session.

    A session represents one request-response exchange.  Use it as an async
    context manager::

        async with dialogue.session() as session:
            async for event in session.send(message):
                if isinstance(event, Delta):
                    ...  # pipe chunk to TTS
                elif isinstance(event, Done):
                    ...  # usage stats available
    """

    @abc.abstractmethod
    async def send(self, message: Message) -> t.AsyncIterator[Delta | Done]:
        """Send a user message and iterate over the streamed response.

        This is the sole interaction point with the underlying model.  All
        LLM-level complexity — tool calls, agent loops, thinking tokens, etc.
        — is resolved internally; only the final text deltas are surfaced.

        Args:
            message: The user :class:`Message` to process.

        Yields:
            :class:`Delta` for each streamed text chunk, followed by a single
            :class:`Done` when the response is complete.
        """
