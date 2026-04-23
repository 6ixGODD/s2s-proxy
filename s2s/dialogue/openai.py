"""OpenAI Chat Completion backend for the Dialogue layer.

Provides :class:`OpenAIChatCompletion`, a :class:`~s2s.lib.dialogue.Dialogue`
factory whose :meth:`~OpenAIChatCompletion.session` method returns a long-lived
:class:`OpenAIChatCompletionSession`.

The session maintains an internal OpenAI-format message list that grows as the
conversation progresses.  History is trimmed when it exceeds *max_history*
turns.  Critically, history is only updated **on successful completion** of a
turn — cancelled or error turns are rolled back automatically, keeping the LLM
context consistent.
"""

from __future__ import annotations

import typing as t

import httpx
import openai
from openai.types.chat import ChatCompletionAssistantMessageParam
from openai.types.chat import ChatCompletionStreamOptionsParam
from openai.types.chat import ChatCompletionSystemMessageParam
from openai.types.chat import ChatCompletionUserMessageParam

from s2s.dialogue import Delta
from s2s.dialogue import DialogueSession
from s2s.dialogue import Done
from s2s.dialogue import Message
from s2s.dialogue import Usage
from s2s.utils import utcnow

type _MessageParam = (
    ChatCompletionSystemMessageParam | ChatCompletionUserMessageParam | ChatCompletionAssistantMessageParam
)


class OpenAIChatCompletion:
    """OpenAI Chat Completion dialogue factory.

    All session-level parameters are fixed at construction time so that
    :meth:`session` can be called without arguments.

    Args:
        api_key: OpenAI API key.  Defaults to the ``OPENAI_API_KEY``
            environment variable if not provided.
        base_url: API base URL.  Override to use compatible endpoints
            (e.g. Azure OpenAI, local proxies).
        model: Model identifier, e.g. ``"gpt-4o"``.
        system_prompt: System-role message prepended to every request.
            If empty, no system message is added.
        max_history: Maximum number of *turns* (user+assistant message pairs)
            retained in the session's LLM context window.
        temperature: Sampling temperature.  ``None`` uses the model default.
        max_completion_tokens: Hard cap on generated tokens per turn.
        top_p: Nucleus sampling probability.
        frequency_penalty: Penalises repeated tokens.
        presence_penalty: Penalises tokens already present in the context.
        timeout: Request timeout.  Accepts a float (seconds) or
            :class:`httpx.Timeout`.
        http_client: Custom :class:`httpx.AsyncClient` for transport-level
            configuration (proxies, SSL, etc.).
        default_headers: Extra HTTP headers added to every request.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str = "gpt-4o",
        system_prompt: str = "",
        max_history: int = 20,
        temperature: float | None = None,
        max_completion_tokens: int | None = None,
        top_p: float | None = None,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        timeout: float | httpx.Timeout | None = None,
        http_client: httpx.AsyncClient | None = None,
        default_headers: t.Mapping[str, str] | None = None,
    ) -> None:
        self._client = openai.AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout if timeout is not None else openai.NOT_GIVEN,
            http_client=http_client,
            default_headers=dict(default_headers) if default_headers else {},
        )
        self._model = model
        self._system_prompt = system_prompt
        self._max_history = max_history
        self._temperature = temperature
        self._max_completion_tokens = max_completion_tokens
        self._top_p = top_p
        self._frequency_penalty = frequency_penalty
        self._presence_penalty = presence_penalty

    def session(self) -> OpenAIChatCompletionSession:
        """Create and return a new :class:`OpenAIChatCompletionSession`.

        Returns:
            A session sharing the pre-configured OpenAI client and settings.
        """
        return OpenAIChatCompletionSession(
            client=self._client,
            model=self._model,
            system_prompt=self._system_prompt,
            max_history=self._max_history,
            temperature=self._temperature,
            max_completion_tokens=self._max_completion_tokens,
            top_p=self._top_p,
            frequency_penalty=self._frequency_penalty,
            presence_penalty=self._presence_penalty,
        )


class OpenAIChatCompletionSession(DialogueSession):
    """Long-lived OpenAI Chat Completion session with rolling history.

    Maintains an internal ``_messages`` list in OpenAI wire format.  The list
    is updated **only on successful turn completion** — interrupted or
    mid-stream-failed turns are NOT added to the history, keeping the LLM
    context consistent.

    All LLM-level complexity (tool calls, function calling, reasoning tokens)
    is resolved inside the OpenAI client; only the final text deltas are
    yielded through :meth:`send`.
    """

    def __init__(
        self,
        *,
        client: openai.AsyncOpenAI,
        model: str,
        system_prompt: str,
        max_history: int,
        temperature: float | None,
        max_completion_tokens: int | None,
        top_p: float | None,
        frequency_penalty: float | None,
        presence_penalty: float | None,
    ) -> None:
        _ng = openai.NOT_GIVEN
        self._client = client
        self._model = model
        self._max_history = max_history
        self._system_msg: _MessageParam | None = {"role": "system", "content": system_prompt} if system_prompt else None
        self._messages: list[_MessageParam] = []
        self._temperature = temperature if temperature is not None else _ng
        self._max_completion_tokens = max_completion_tokens if max_completion_tokens is not None else _ng
        self._top_p = top_p if top_p is not None else _ng
        self._frequency_penalty = frequency_penalty if frequency_penalty is not None else _ng
        self._presence_penalty = presence_penalty if presence_penalty is not None else _ng

    async def send(self, message: Message) -> t.AsyncGenerator[Delta | Done, None]:
        """Send a user message and stream the assistant response.

        History is updated only when the response completes normally (i.e.
        ``finish_reason`` is received).  Cancelled or mid-stream failures leave
        ``_messages`` unchanged.

        Args:
            message: The user :class:`~s2s.lib.dialogue.Message` to send.

        Yields:
            :class:`~s2s.lib.dialogue.Delta` for each text chunk, then a
            single :class:`~s2s.lib.dialogue.Done` on completion.
        """
        msgs: list[_MessageParam] = []
        if self._system_msg:
            msgs.append(self._system_msg)
        msgs.extend(self._messages)
        msgs.append({"role": message.role, "content": message.content})  # type: ignore[list-item]

        stream = await self._client.chat.completions.create(
            messages=msgs,
            model=self._model,
            stream=True,
            stream_options=ChatCompletionStreamOptionsParam(include_usage=True),
            temperature=self._temperature,
            max_completion_tokens=self._max_completion_tokens,
            top_p=self._top_p,
            frequency_penalty=self._frequency_penalty,
            presence_penalty=self._presence_penalty,
        )

        index = 0
        accumulated = ""
        raw_usage = None

        async for chunk in stream:
            if chunk.usage:
                raw_usage = chunk.usage
            if not chunk.choices:
                continue

            choice = chunk.choices[0]
            if choice.finish_reason:
                # Commit to history only on a clean stop.
                self._messages.append({"role": message.role, "content": message.content})  # type: ignore[list-item]
                self._messages.append({"role": "assistant", "content": accumulated})  # type: ignore[list-item]
                self._trim_history()

                extras: dict[str, t.Any] = {}
                if raw_usage:
                    extras = {
                        "input_tokens": raw_usage.prompt_tokens,
                        "output_tokens": raw_usage.completion_tokens,
                        "total_tokens": raw_usage.total_tokens,
                    }
                yield Done(
                    timestamp=utcnow(),
                    usage=Usage(timestamp=utcnow(), provider="openai", extras=extras),
                )
                return

            delta = choice.delta
            if delta.content:
                accumulated += delta.content
                yield Delta(timestamp=utcnow(), chunk=delta.content, index=index)
                index += 1

    def _trim_history(self) -> None:
        max_msgs = self._max_history * 2
        if len(self._messages) > max_msgs:
            self._messages = self._messages[-max_msgs:]

    async def __aexit__(self, exc_type, exc_val, tb) -> bool:
        return False  # OpenAI uses stateless HTTP; no per-session cleanup needed.
