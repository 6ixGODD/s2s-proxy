"""Dashscope Paraformer ASR backend.

Implements :class:`~s2s.lib.ASR` / :class:`~s2s.lib.ASRSession` using
the Dashscope WebSocket streaming API (``paraformer-realtime-*`` family).

Protocol overview:
    1. Connect to the WebSocket endpoint with Bearer auth.
    2. Send a ``run-task`` JSON frame to start the recognition task.
    3. Stream raw PCM audio as binary WebSocket frames.
    4. Receive ``result-generated`` events for interim and final transcripts.
    5. Send ``finish-task`` to signal end of audio.
    6. Receive ``task-finished`` and close the connection.

Each ``result-generated`` event carries a sentence payload.  When
``end_time`` is absent, the sentence is an interim hypothesis; when present
it is the final committed transcript for that utterance segment.  A single
ASR session may contain multiple utterance segments (the user speaks, pauses,
speaks again), each emitting its own :class:`~s2s.lib.Start` /
:class:`~s2s.lib.Result` sequence.
"""

from __future__ import annotations

import datetime
import json
import typing as t
import uuid

from pydantic import BaseModel
from pydantic import ConfigDict
import websockets.asyncio.client

from s2s.asr import ASRSession
from s2s.asr import Done
from s2s.asr import Result
from s2s.asr import Start
from s2s.asr import Usage

_DEFAULT_URL = "wss://dashscope.aliyuncs.com/api-ws/v1/inference"


def _now() -> datetime.datetime:
    return datetime.datetime.now(tz=datetime.UTC)


# ---------------------------------------------------------------------------
# Outgoing message models
# ---------------------------------------------------------------------------


class _Msg(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    def to_json(self) -> str:
        return self.model_dump_json(exclude_none=True)


class _RunTaskHeader(_Msg):
    action: str = "run-task"
    task_id: str
    streaming: str = "duplex"


class _RunTaskParameters(_Msg):
    sample_rate: int
    format: str
    vocabulary_id: str | None = None
    disfluency_removal_enabled: bool | None = None
    language_hints: list[str] | None = None
    semantic_punctuation: bool | None = None
    max_sentence_silence: int | None = None
    punctuation_pred_mode: str | None = None
    heartbeat: bool | None = None
    itn: bool | None = None


class _RunTaskPayload(_Msg):
    task_group: str = "audio"
    task: str = "asr"
    function: str = "recognition"
    model: str
    parameters: _RunTaskParameters
    input: dict = {}


class _RunTask(_Msg):
    header: _RunTaskHeader
    payload: _RunTaskPayload


class _FinishTaskHeader(_Msg):
    action: str = "finish-task"
    task_id: str


class _FinishTask(_Msg):
    header: _FinishTaskHeader


# ---------------------------------------------------------------------------
# Incoming message parsing
# ---------------------------------------------------------------------------


def _parse_event(raw: str) -> dict:
    return json.loads(raw)


def _event_name(msg: dict) -> str:
    return msg.get("header", {}).get("event", "")


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


class DashscopeParaformer:
    """Dashscope Paraformer ASR factory.

    All session parameters are configured at construction time.
    :meth:`session` creates a ready-to-use :class:`DashscopeParaformerSession`
    without any additional arguments.

    Args:
        api_key: Dashscope API key (Bearer token).
        model: Paraformer model name, e.g. ``"paraformer-realtime-v2"`` or
            ``"paraformer-realtime-8k-v1"``.
        url: WebSocket endpoint.  Defaults to the Dashscope inference URL.
        fmt: Audio encoding format.  ``"pcm"`` is the most common.
        sample_rate: Audio sample rate in Hz.  Must match the model's
            requirements (e.g. 8000 for 8k models, 16000 for standard).
        vocabulary_id: Custom vocabulary ID for domain-specific terms.
        disfluency_removal_enabled: Remove filler words (``"um"``, ``"uh"``).
        language_hints: List of BCP-47 language codes to guide recognition.
        semantic_punctuation: Use semantic-level punctuation (v2 models only).
        max_sentence_silence: Silence duration (ms) that triggers sentence end.
        punctuation_pred_mode: Punctuation prediction mode string.
        heartbeat: Request periodic heartbeat frames from the server.
        itn: Enable inverse text normalisation (numbers, dates, etc.).
        workspace: Optional Dashscope workspace identifier.
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "paraformer-realtime-v2",
        url: str = _DEFAULT_URL,
        fmt: str = "pcm",
        sample_rate: int = 16000,
        vocabulary_id: str | None = None,
        disfluency_removal_enabled: bool | None = None,
        language_hints: list[str] | None = None,
        semantic_punctuation: bool | None = None,
        max_sentence_silence: int | None = None,
        punctuation_pred_mode: str | None = None,
        heartbeat: bool | None = None,
        itn: bool | None = None,
        workspace: str | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._url = url
        self._fmt = fmt
        self._sample_rate = sample_rate
        self._vocabulary_id = vocabulary_id
        self._disfluency_removal_enabled = disfluency_removal_enabled
        self._language_hints = language_hints
        self._semantic_punctuation = semantic_punctuation
        self._max_sentence_silence = max_sentence_silence
        self._punctuation_pred_mode = punctuation_pred_mode
        self._heartbeat = heartbeat
        self._itn = itn
        self._workspace = workspace

    async def session(self) -> DashscopeParaformerSession:
        """Create and return a new :class:`DashscopeParaformerSession`.

        Returns:
            A session configured with the factory's parameters.
        """
        return DashscopeParaformerSession(
            api_key=self._api_key,
            model=self._model,
            url=self._url,
            fmt=self._fmt,
            sample_rate=self._sample_rate,
            vocabulary_id=self._vocabulary_id,
            disfluency_removal_enabled=self._disfluency_removal_enabled,
            language_hints=self._language_hints,
            semantic_punctuation=self._semantic_punctuation,
            max_sentence_silence=self._max_sentence_silence,
            punctuation_pred_mode=self._punctuation_pred_mode,
            heartbeat=self._heartbeat,
            itn=self._itn,
            workspace=self._workspace,
        )


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------


class DashscopeParaformerSession(ASRSession):
    """Single Dashscope Paraformer ASR session.

    Lifecycle::

        session = await factory.session()
        async with session:
            await session.start()
            async for event in session.recv():
                # concurrently: await session.send(audio_chunk)
                # concurrently: await session.finish()
                ...
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        url: str,
        fmt: str,
        sample_rate: int,
        vocabulary_id: str | None,
        disfluency_removal_enabled: bool | None,
        language_hints: list[str] | None,
        semantic_punctuation: bool | None,
        max_sentence_silence: int | None,
        punctuation_pred_mode: str | None,
        heartbeat: bool | None,
        itn: bool | None,
        workspace: str | None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._url = url
        self._fmt = fmt
        self._sample_rate = sample_rate
        self._vocabulary_id = vocabulary_id
        self._disfluency_removal_enabled = disfluency_removal_enabled
        self._language_hints = language_hints
        self._semantic_punctuation = semantic_punctuation
        self._max_sentence_silence = max_sentence_silence
        self._punctuation_pred_mode = punctuation_pred_mode
        self._heartbeat = heartbeat
        self._itn = itn
        self._workspace = workspace

        self._ws: t.Any = None
        self._task_id: str = ""
        self._session_start: datetime.datetime = _now()

    async def start(self) -> None:
        """Connect to Dashscope and send the ``run-task`` frame.

        Waits for the ``task-started`` acknowledgement before returning.

        Raises:
            RuntimeError: If the server responds with a ``task-failed`` event.
        """
        headers: dict[str, str] = {"Authorization": f"Bearer {self._api_key}"}
        if self._workspace:
            headers["X-DashScope-WorkSpace"] = self._workspace

        self._ws = await websockets.asyncio.client.connect(self._url, additional_headers=headers)
        self._task_id = uuid.uuid4().hex
        self._session_start = _now()

        run_task = _RunTask(
            header=_RunTaskHeader(task_id=self._task_id),
            payload=_RunTaskPayload(
                model=self._model,
                parameters=_RunTaskParameters(
                    sample_rate=self._sample_rate,
                    format=self._fmt,
                    vocabulary_id=self._vocabulary_id,
                    disfluency_removal_enabled=self._disfluency_removal_enabled,
                    language_hints=self._language_hints,
                    semantic_punctuation=self._semantic_punctuation,
                    max_sentence_silence=self._max_sentence_silence,
                    punctuation_pred_mode=self._punctuation_pred_mode,
                    heartbeat=self._heartbeat,
                    itn=self._itn,
                ),
            ),
        )
        await self._ws.send(run_task.to_json())

        raw = await self._ws.recv()
        msg = _parse_event(raw)
        if _event_name(msg) == "task-failed":
            hdr = msg.get("header", {})
            raise RuntimeError(f"ASR task-failed during start: {hdr.get('error_code')} — {hdr.get('error_message')}")

    async def send(self, data: bytes) -> None:
        """Push a raw audio chunk to the server.

        Args:
            data: PCM (or encoded) audio bytes to transcribe.
        """
        await self._ws.send(data)

    def recv(self) -> t.AsyncIterable[Start | Result | Done]:
        """Async-iterate over transcription events.

        Yields:
            :class:`~s2s.lib.Start` at the beginning of each utterance,
            :class:`~s2s.lib.Result` for interim and final transcripts, and
            :class:`~s2s.lib.Done` once the session is fully finished.
        """
        return self._do_recv()

    async def _do_recv(self) -> t.AsyncGenerator[Start | Result | Done, None]:
        utterance_started = False

        while True:
            raw = await self._ws.recv()
            if isinstance(raw, bytes):
                continue  # ASR sessions don't normally send binary; skip.

            msg = _parse_event(raw)
            event = _event_name(msg)

            if event == "result-generated":
                sentence = msg.get("payload", {}).get("output", {}).get("sentence", {})
                text: str = sentence.get("text", "")
                end_time = sentence.get("end_time")
                is_interim = end_time is None

                if not utterance_started:
                    utterance_started = True
                    yield Start(timestamp=_now())

                yield Result(timestamp=_now(), text=text, is_interim=is_interim)

                if not is_interim:
                    utterance_started = False  # reset for the next utterance

            elif event == "task-finished":
                end_time_dt = _now()
                duration = end_time_dt - self._session_start
                yield Done(
                    timestamp=end_time_dt,
                    usage=Usage(
                        duration=duration,
                        timestamp=self._session_start,
                        provider="dashscope",
                    ),
                )
                break

            elif event == "task-failed":
                hdr = msg.get("header", {})
                raise RuntimeError(f"ASR task-failed: {hdr.get('error_code')} — {hdr.get('error_message')}")
            # else: heartbeat or unknown event — ignore

    async def finish(self) -> None:
        """Signal end of audio; the server will flush and close the task."""
        finish_task = _FinishTask(header=_FinishTaskHeader(task_id=self._task_id))
        await self._ws.send(finish_task.to_json())

    async def close(self) -> None:
        """Close the WebSocket connection."""
        if self._ws is not None:
            await self._ws.close()
            self._ws = None
