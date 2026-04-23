"""Voice Chat Demo — interactive speech-to-speech conversation.

Reads audio from the microphone, streams it through ASR → LLM → TTS, and
plays synthesised audio back through the speakers in real time.

Usage::

    python examples/voice_chat.py
    python examples/voice_chat.py --config my_config.yaml
    python examples/voice_chat.py --config config.json --no-interrupt

Requirements (not in project deps — install separately)::

    pip install pyaudio pyyaml
    # macOS: brew install portaudio && pip install pyaudio
    # Windows: pip install pipwin && pipwin install pyaudio

Config file format: YAML (default) or JSON.
See ``voice_chat.yaml`` next to this script for a full example.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import queue
import sys
import threading

from loguru import logger
from pydantic import BaseModel
from pydantic import Field

try:
    import pyaudio
    import yaml
except ImportError as e:
    pyaudio = None
    yaml = None
    print(f"Missing dependency: {e}")
    print("Install with: pip install pyaudio pyyaml")
    sys.exit(1)

from s2s import asr
from s2s import dialogue
from s2s import tts
from s2s.asr.dashscope import DashscopeParaformer
from s2s.dialogue.openai import OpenAIChatCompletion
from s2s.orchestrator import Orchestrator
from s2s.tts.dashscope import DashscopeCosyvoice

# ---------------------------------------------------------------------------
# Config models
# ---------------------------------------------------------------------------


class ASRConfig(BaseModel):
    """Configuration for the ASR (speech recognition) component."""

    api_key: str
    model: str = "paraformer-realtime-v2"
    fmt: str = "pcm"
    sample_rate: int = 16000
    language_hints: list[str] | None = None
    disfluency_removal_enabled: bool | None = None
    semantic_punctuation: bool | None = None
    max_sentence_silence: int | None = None
    itn: bool | None = None
    workspace: str | None = None


class LLMConfig(BaseModel):
    """Configuration for the LLM (dialogue) component."""

    api_key: str
    model: str = "gpt-4o"
    base_url: str | None = None
    system_prompt: str = ""
    max_history: int = 20
    temperature: float | None = None
    max_completion_tokens: int | None = None
    top_p: float | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None


class TTSConfig(BaseModel):
    """Configuration for the TTS (speech synthesis) component."""

    api_key: str
    model: str = "cosyvoice-v1"
    voice: str = "longxiaochun"
    fmt: str = "pcm"
    sample_rate: int = 16000
    volume: int | None = None
    rate: float | None = None
    pitch: float | None = None
    workspace: str | None = None


class OrchestratorConfig(BaseModel):
    """Configuration for the turn orchestration behaviour."""

    interrupt: bool = True
    """If True, the AI stops speaking when the user starts talking.
    If False, the AI finishes its turn first; the latest user utterance
    is queued and processed after."""
    asr_max_retries: int = 3
    dialogue_max_retries: int = 2
    tts_max_retries: int = 2
    debounce_after_tts: float = 1.5
    """Seconds to mute ASR after TTS finishes to avoid mic echo. Only
    applies in interrupt mode."""
    max_history: int = 20


class AudioConfig(BaseModel):
    """Local audio device configuration."""

    chunk_size: int = Field(default=1024, ge=128)
    channels: int = Field(default=1, ge=1, le=2)


class Config(BaseModel):
    """Root configuration for the voice_chat demo."""

    asr: ASRConfig
    llm: LLMConfig
    tts: TTSConfig
    orchestrator: OrchestratorConfig = OrchestratorConfig()
    audio: AudioConfig = AudioConfig()


# ---------------------------------------------------------------------------
# Audio player (runs in a background thread)
# ---------------------------------------------------------------------------


class AudioPlayer:
    """Thread-safe audio playback queue backed by PyAudio."""

    def __init__(self, *, fmt: int, channels: int, rate: int, chunk: int) -> None:
        self._pa = pyaudio.PyAudio()
        self._q: queue.Queue[bytes] = queue.Queue()
        self._running = False
        self._thread: threading.Thread | None = None
        self._fmt = fmt
        self._channels = channels
        self._rate = rate
        self._chunk = chunk

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._worker, daemon=True, name="audio-player")
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)
        self._pa.terminate()

    def enqueue(self, data: bytes) -> None:
        """Add an audio chunk for playback."""
        self._q.put(data)

    def clear(self) -> None:
        """Discard all buffered audio (e.g. on user interrupt)."""
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break

    def _worker(self) -> None:
        stream = self._pa.open(
            format=self._fmt,
            channels=self._channels,
            rate=self._rate,
            output=True,
            frames_per_buffer=self._chunk,
        )
        try:
            while self._running:
                try:
                    data = self._q.get(timeout=0.05)
                    stream.write(data)
                except queue.Empty:
                    continue
        finally:
            stream.stop_stream()
            stream.close()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _pa_format(fmt: str) -> int:
    """Map format string to a PyAudio format constant."""
    mapping = {
        "pcm": pyaudio.paInt16,
        "s16le": pyaudio.paInt16,
        "s16": pyaudio.paInt16,
    }
    return mapping.get(fmt.lower(), pyaudio.paInt16)


def _load_config(path: Path) -> Config:
    text = path.read_text(encoding="utf-8")
    if path.suffix in (".yaml", ".yml"):
        data = yaml.safe_load(text)
    elif path.suffix == ".json":
        data = json.loads(text)
    else:
        raise ValueError(f"Unsupported config format: {path.suffix} (use .yaml or .json)")
    return Config.model_validate(data)


def _build_orchestrator(cfg: Config) -> Orchestrator:
    asr_factory = DashscopeParaformer(
        api_key=cfg.asr.api_key,
        model=cfg.asr.model,
        fmt=cfg.asr.fmt,
        sample_rate=cfg.asr.sample_rate,
        language_hints=cfg.asr.language_hints,
        disfluency_removal_enabled=cfg.asr.disfluency_removal_enabled,
        semantic_punctuation=cfg.asr.semantic_punctuation,
        max_sentence_silence=cfg.asr.max_sentence_silence,
        itn=cfg.asr.itn,
        workspace=cfg.asr.workspace,
    )
    llm_factory = OpenAIChatCompletion(
        api_key=cfg.llm.api_key,
        base_url=cfg.llm.base_url,
        model=cfg.llm.model,
        system_prompt=cfg.llm.system_prompt,
        max_history=cfg.llm.max_history,
        temperature=cfg.llm.temperature,
        max_completion_tokens=cfg.llm.max_completion_tokens,
        top_p=cfg.llm.top_p,
        frequency_penalty=cfg.llm.frequency_penalty,
        presence_penalty=cfg.llm.presence_penalty,
    )
    tts_factory = DashscopeCosyvoice(
        api_key=cfg.tts.api_key,
        model=cfg.tts.model,
        voice=cfg.tts.voice,
        fmt=cfg.tts.fmt,
        sample_rate=cfg.tts.sample_rate,
        volume=cfg.tts.volume,
        rate=cfg.tts.rate,
        pitch=cfg.tts.pitch,
        workspace=cfg.tts.workspace,
    )
    orc_cfg = cfg.orchestrator
    return Orchestrator(
        asr_factory,
        llm_factory,
        tts_factory,
        interrupt=orc_cfg.interrupt,
        asr_max_retries=orc_cfg.asr_max_retries,
        dialogue_max_retries=orc_cfg.dialogue_max_retries,
        tts_max_retries=orc_cfg.tts_max_retries,
        debounce_after_tts=orc_cfg.debounce_after_tts,
        max_history=orc_cfg.max_history,
    )


# ---------------------------------------------------------------------------
# Main coroutine
# ---------------------------------------------------------------------------


async def run(cfg: Config) -> None:
    pa = pyaudio.PyAudio()
    player = AudioPlayer(
        fmt=_pa_format(cfg.tts.fmt),
        channels=cfg.audio.channels,
        rate=cfg.tts.sample_rate,
        chunk=cfg.audio.chunk_size,
    )
    player.start()

    mic = pa.open(
        format=_pa_format(cfg.asr.fmt),
        channels=cfg.audio.channels,
        rate=cfg.asr.sample_rate,
        input=True,
        frames_per_buffer=cfg.audio.chunk_size,
    )

    orc = _build_orchestrator(cfg)

    print()
    print("🤖  S2S Voice Chat Demo")
    print("=" * 52)
    print(f"  ASR : {cfg.asr.model}  ({cfg.asr.sample_rate} Hz {cfg.asr.fmt})")
    print(f"  LLM : {cfg.llm.model}")
    print(f"  TTS : {cfg.tts.model} / {cfg.tts.voice}  ({cfg.tts.sample_rate} Hz {cfg.tts.fmt})")
    mode = "interrupt" if cfg.orchestrator.interrupt else "non-interrupt"
    print(f"  Mode: {mode}")
    print("=" * 52)
    print("Press Ctrl+C to quit")
    print()

    loop = asyncio.get_running_loop()

    async def _record() -> None:
        """Read microphone audio and forward it to the orchestrator."""
        try:
            while True:
                # Read in executor so we don't block the event loop.
                data: bytes = await loop.run_in_executor(
                    None,
                    lambda: mic.read(cfg.audio.chunk_size, exception_on_overflow=False),
                )  # type: ignore[no-untyped-call]
                await orc.send(data)
        except asyncio.CancelledError:
            pass

    async def _handle() -> None:
        """Consume pipeline events and drive the UI + audio player."""
        llm_buf = ""
        interim_shown = False

        async for event in orc.recv():
            if isinstance(event, asr.Start):
                if interim_shown:
                    print()
                    interim_shown = False
                print("🎙️  Listening…", flush=True)
                player.clear()  # stop playback immediately

            elif isinstance(event, asr.Result):
                if event.is_interim:
                    print(f"\r💭  {event.text}", end="", flush=True)
                    interim_shown = True
                else:
                    print(f"\r✅  You: {event.text}", flush=True)
                    interim_shown = False

            elif isinstance(event, asr.Done):
                pass  # session-level; nothing to display

            elif isinstance(event, dialogue.Delta):
                llm_buf += event.chunk
                print(f"\r🤖  AI: {llm_buf}", end="", flush=True)

            elif isinstance(event, dialogue.Done):
                print()  # newline after the streamed text
                print(f"   (tokens: {event.usage.extras})" if event.usage.extras else "")
                llm_buf = ""

            elif isinstance(event, tts.Delta):
                player.enqueue(event.chunk)

            elif isinstance(event, tts.Done):
                print(f"🔊  Audio done ({event.usage.chars} chars)")
                print("    Please speak…")

    try:
        async with orc:
            print("🟢  Ready — please speak")
            print("-" * 52)
            record_task = asyncio.create_task(_record(), name="mic-record")
            try:
                await _handle()
            finally:
                record_task.cancel()
                await asyncio.gather(record_task, return_exceptions=True)

    except KeyboardInterrupt:
        print("\n\n👋  Bye!")
    finally:
        mic.stop_stream()
        mic.close()
        pa.terminate()
        player.stop()
        print("🧹  Resources released")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="voice_chat",
        description="Interactive voice chat demo for s2s-proxy",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--config",
        "-c",
        metavar="FILE",
        type=Path,
        default=Path(__file__).parent / "voice_chat.yaml",
        help="YAML or JSON config file (default: voice_chat.yaml next to this script)",
    )
    parser.add_argument(
        "--interrupt",
        dest="interrupt",
        action="store_true",
        default=None,
        help="Override config: enable interrupt mode (AI stops when user speaks)",
    )
    parser.add_argument(
        "--no-interrupt",
        dest="interrupt",
        action="store_false",
        help="Override config: disable interrupt mode (AI finishes before processing next utterance)",
    )
    parser.add_argument(
        "--model",
        metavar="MODEL",
        default=None,
        help="Override the LLM model from config (e.g. gpt-4o, qwen-max-latest)",
    )
    parser.add_argument(
        "--voice",
        metavar="VOICE",
        default=None,
        help="Override the TTS voice from config (e.g. longxiaochun)",
    )

    args = parser.parse_args()
    config_path: Path = args.config

    if not config_path.exists():
        print(f"❌  Config file not found: {config_path}", file=sys.stderr)
        print("    Copy voice_chat.yaml from examples/ and fill in your API keys.", file=sys.stderr)
        sys.exit(1)

    cfg = _load_config(config_path)

    # Apply CLI overrides.
    if args.interrupt is not None:
        cfg.orchestrator.interrupt = args.interrupt
    if args.model is not None:
        cfg.llm.model = args.model
    if args.voice is not None:
        cfg.tts.voice = args.voice

    # Silence loguru by default so the UI is clean; re-enable with LOGURU_LEVEL.
    import os

    if "LOGURU_LEVEL" not in os.environ:
        logger.remove()

    try:
        asyncio.run(run(cfg))
    except KeyboardInterrupt:
        print("\n👋  Goodbye!")


if __name__ == "__main__":
    main()
