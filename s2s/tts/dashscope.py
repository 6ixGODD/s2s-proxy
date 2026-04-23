"""Dashscope Cosyvoice TTS backend.

Implements :class:`~s2s.lib.tts.TTS` / :class:`~s2s.lib.tts.TTSSession` using
the Dashscope WebSocket streaming API (``cosyvoice-*`` family).

Protocol overview:
    1. Connect to the WebSocket endpoint with Bearer auth.
    2. Send a ``run-task`` JSON frame with voice/format parameters.
    3. Stream text chunks as ``continue-task`` JSON frames.
    4. Send ``finish-task`` to signal end of text.
    5. Receive binary audio frames and ``result-generated`` / ``task-finished``
       JSON frames.
    6. Close the connection after ``task-finished``.

Audio arrives as raw binary WebSocket frames interspersed with informational
JSON frames.  Only binary frames and ``task-finished`` require action; all
other JSON frames (``result-generated``) are ignored.
"""

from __future__ import annotations

import json
import typing as t
import uuid

from pydantic import BaseModel
from pydantic import ConfigDict
import websockets.asyncio.client

from s2s import tts
from s2s.utils import utcnow

_DEFAULT_URL: t.Final[str] = "wss://dashscope.aliyuncs.com/api-ws/v1/inference"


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
    text_type: str = "PlainText"
    voice: str
    format: str
    sample_rate: int
    volume: int | None = None
    rate: float | None = None
    pitch: float | None = None


class _RunTaskPayload(_Msg):
    task_group: str = "audio"
    task: str = "tts"
    function: str = "SpeechSynthesizer"
    model: str
    parameters: _RunTaskParameters
    input: dict = {}


class _RunTask(_Msg):
    header: _RunTaskHeader
    payload: _RunTaskPayload


class _ContinueTaskHeader(_Msg):
    action: str = "continue-task"
    task_id: str


class _ContinueTaskInput(_Msg):
    text: str


class _ContinueTaskPayload(_Msg):
    input: _ContinueTaskInput


class _ContinueTask(_Msg):
    header: _ContinueTaskHeader
    payload: _ContinueTaskPayload


class _FinishTaskHeader(_Msg):
    action: str = "finish-task"
    task_id: str


class _FinishTaskPayload(_Msg):
    input: dict = {}


class _FinishTask(_Msg):
    header: _FinishTaskHeader
    payload: _FinishTaskPayload = _FinishTaskPayload()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _event_name(raw: str) -> str:
    try:
        return json.loads(raw).get("header", {}).get("event", "")
    except Exception:
        return ""


def _parse_json(raw: str) -> dict:
    return json.loads(raw)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


class DashscopeCosyvoice:
    """Dashscope Cosyvoice TTS factory.

    All session parameters are fixed at construction time so that
    :meth:`session` can be called without arguments.

    Args:
        api_key: Dashscope API key (Bearer token).
        model: Cosyvoice model name, e.g. ``"cosyvoice-v1"``.
        url: WebSocket endpoint.  Defaults to the Dashscope inference URL.
        voice: Speaker voice ID, e.g. ``"longxiaochun"``.
        fmt: Audio encoding format, e.g. ``"mp3"``, ``"pcm"``, ``"wav"``.
        sample_rate: Output audio sample rate in Hz.
        volume: Output volume, 0-100.
        rate: Speech rate multiplier.  1.0 is normal speed.
        pitch: Pitch multiplier.  1.0 is normal pitch.
        workspace: Optional Dashscope workspace identifier.
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "cosyvoice-v1",
        url: str = _DEFAULT_URL,
        voice: str = "longxiaochun",
        fmt: str = "mp3",
        sample_rate: int = 22050,
        volume: int | None = None,
        rate: float | None = None,
        pitch: float | None = None,
        workspace: str | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._url = url
        self._voice = voice
        self._fmt = fmt
        self._sample_rate = sample_rate
        self._volume = volume
        self._rate = rate
        self._pitch = pitch
        self._workspace = workspace

    async def session(self) -> DashscopeCosyvoiceSession:
        """Create and return a new :class:`DashscopeCosyvoiceSession`.

        Returns:
            A session configured with the factory's parameters.
        """
        return DashscopeCosyvoiceSession(
            api_key=self._api_key,
            model=self._model,
            url=self._url,
            voice=self._voice,
            fmt=self._fmt,
            sample_rate=self._sample_rate,
            volume=self._volume,
            rate=self._rate,
            pitch=self._pitch,
            workspace=self._workspace,
        )


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------


class DashscopeCosyvoiceSession(tts.TTSSession):
    """Single Dashscope Cosyvoice TTS session.

    Lifecycle::

        session = await factory.session()
        async with session:
            await session.start()
            await session.send("Hello, world!")
            await session.finish()
            async for event in session.recv():
                if isinstance(event, tts.Delta):
                    play(event.chunk)
                elif isinstance(event, tts.Done):
                    break
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        url: str,
        voice: str,
        fmt: str,
        sample_rate: int,
        volume: int | None,
        rate: float | None,
        pitch: float | None,
        workspace: str | None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._url = url
        self._voice = voice
        self._fmt = fmt
        self._sample_rate = sample_rate
        self._volume = volume
        self._rate = rate
        self._pitch = pitch
        self._workspace = workspace

        self._ws: t.Any = None
        self._task_id: str = ""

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

        run_task = _RunTask(
            header=_RunTaskHeader(task_id=self._task_id),
            payload=_RunTaskPayload(
                model=self._model,
                parameters=_RunTaskParameters(
                    voice=self._voice,
                    format=self._fmt,
                    sample_rate=self._sample_rate,
                    volume=self._volume,
                    rate=self._rate,
                    pitch=self._pitch,
                ),
            ),
        )
        await self._ws.send(run_task.to_json())

        raw = await self._ws.recv()
        msg = _parse_json(raw)
        if _event_name(raw) == "task-failed":
            hdr = msg.get("header", {})
            raise RuntimeError(f"TTS task-failed during start: {hdr.get('error_code')} — {hdr.get('error_message')}")

    async def send(self, text: str) -> None:
        """Send a text chunk for synthesis.

        Args:
            text: Plain-text string to synthesise.  May be sent incrementally
                as it arrives from the Dialogue stream.
        """
        req = _ContinueTask(
            header=_ContinueTaskHeader(task_id=self._task_id),
            payload=_ContinueTaskPayload(input=_ContinueTaskInput(text=text)),
        )
        await self._ws.send(req.to_json())

    async def finish(self) -> None:
        """Signal that no more text will be sent."""
        req = _FinishTask(header=_FinishTaskHeader(task_id=self._task_id))
        await self._ws.send(req.to_json())

    def recv(self) -> t.AsyncIterable[tts.Delta | tts.Done]:
        """Async-iterate over synthesised audio events.

        Yields:
            :class:`~s2s.lib.tts.Delta` for each audio chunk (binary frame),
            then :class:`~s2s.lib.tts.Done` when synthesis is complete.
        """
        return self._do_recv()

    async def _do_recv(self) -> t.AsyncGenerator[tts.Delta | tts.Done, None]:
        index = 0
        while True:
            raw = await self._ws.recv()

            if isinstance(raw, bytes):
                yield tts.Delta(timestamp=utcnow(), chunk=raw, index=index)
                index += 1
                continue

            # Text frame — parse the event type.
            event = _event_name(raw)

            if event == "task-finished":
                msg = _parse_json(raw)
                chars = msg.get("payload", {}).get("usage", {}).get("characters", 0)
                yield tts.Done(usage=tts.Usage(chars=chars, timestamp=utcnow(), provider="dashscope"))
                break

            elif event == "task-failed":
                msg = _parse_json(raw)
                hdr = msg.get("header", {})
                raise RuntimeError(f"TTS task-failed: {hdr.get('error_code')} — {hdr.get('error_message')}")
            # else: result-generated or unknown — ignore

    async def __aenter__(self) -> DashscopeCosyvoiceSession:
        """Connect to Dashscope and start the synthesis task."""
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc_val, tb) -> t.Literal[False]:
        """Close the WebSocket connection."""
        if self._ws is not None:
            await self._ws.close()
            self._ws = None
        return False
