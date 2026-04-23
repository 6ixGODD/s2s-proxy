"""WebSocket S2S Client Demo.

Connects to a running s2s_server instance over WebSocket, streams microphone
audio to it, and plays synthesised speech back through the local speakers.
The full ASR → LLM → TTS pipeline runs on the server side.

Usage::

    # Run against a local Docker container (default):
    python examples/ws_client/ws_client.py

    # Custom server URL:
    python examples/ws_client/ws_client.py --url ws://192.168.1.100:8000/ws

    # Use a YAML/JSON config file for all options:
    python examples/ws_client/ws_client.py --config ws_client.yaml

    # Disable interrupt mode (let the AI finish speaking before processing new input):
    python examples/ws_client/ws_client.py --no-interrupt

Requirements (install separately)::

    pip install pyaudio pyyaml websockets protobuf
    # macOS:   brew install portaudio && pip install pyaudio
    # Windows: pip install pipwin && pipwin install pyaudio

Wire protocol
-------------
Every WebSocket binary frame is a serialised protobuf message defined in
``s2s_server/proto/s2s.proto``.  This script vendors a minimal copy of the
generated ``s2s_pb2.py`` alongside itself so it can be run standalone without
installing the server package.  Set ``--proto-path`` if you want to use the
project's generated bindings instead.

Audio format
------------
The client records mono 16-bit PCM at the sample rate configured on the
server (``S2S_ASR__SAMPLE_RATE``, default 16 000 Hz) and plays back TTS audio
in the format and sample rate configured on the server
(``S2S_TTS__FMT`` / ``S2S_TTS__SAMPLE_RATE``, default pcm / 16 000 Hz).
Both must match the server's configuration.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import queue
import sys
import threading

from pydantic import BaseModel
from pydantic import Field

try:
    from google.protobuf.message import DecodeError
    import pyaudio
    import websockets
    import websockets.exceptions
    import yaml
except ImportError as exc:
    pyaudio = None
    yaml = None
    websockets = None
    DecodeError = None
    print(f"Missing dependency: {exc}")
    print("Install with: pip install pyaudio pyyaml websockets protobuf")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Proto bindings — import from installed package or from project source tree
# ---------------------------------------------------------------------------


def _load_proto():
    """Return the s2s_pb2 module, searching installed packages then source."""
    try:
        from s2s_server.proto import s2s_pb2

        return s2s_pb2
    except ImportError:
        pass
    # Fall back to source tree (typical dev setup)
    import importlib.util

    candidates = [
        Path(__file__).parent.parent.parent / "s2s_server" / "proto" / "s2s_pb2.py",
        Path(__file__).parent / "s2s_pb2.py",
    ]
    for p in candidates:
        if p.exists():
            spec = importlib.util.spec_from_file_location("s2s_pb2", p)
            mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
            spec.loader.exec_module(mod)  # type: ignore[union-attr]
            return mod
    print("❌  Cannot find s2s_pb2.py.  Run 'python scripts/gen_proto.py' first.")
    sys.exit(1)


pb2 = _load_proto()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class AudioConfig(BaseModel):
    """Local audio device settings."""

    chunk_size: int = Field(default=1024, ge=128)
    """Frames per read/write call (lower = lower latency, higher CPU)."""
    channels: int = Field(default=1, ge=1, le=2)
    sample_rate: int = Field(default=16000)
    """Must match ``S2S_ASR__SAMPLE_RATE`` and ``S2S_TTS__SAMPLE_RATE`` on the server."""
    tts_sample_rate: int | None = None
    """Override playback rate if server TTS rate differs from ASR rate."""


class ClientConfig(BaseModel):
    """Root configuration for the ws_client demo."""

    server_url: str = "ws://localhost:8000/ws"
    """WebSocket URL of the s2s_server instance."""
    interrupt: bool = True
    """Clear the audio queue when ASRStart is received (interrupt mode)."""
    audio: AudioConfig = AudioConfig()


def _load_config(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if path.suffix in (".yaml", ".yml"):
        return yaml.safe_load(text) or {}
    if path.suffix == ".json":
        return json.loads(text)
    raise ValueError(f"Unsupported config format: {path.suffix!r}")


# ---------------------------------------------------------------------------
# Audio player (background thread)
# ---------------------------------------------------------------------------


class AudioPlayer:
    """Thread-safe playback queue backed by PyAudio."""

    def __init__(self, *, rate: int, channels: int, chunk: int) -> None:
        self._pa = pyaudio.PyAudio()
        self._q: queue.Queue[bytes] = queue.Queue()
        self._running = False
        self._thread: threading.Thread | None = None
        self._rate = rate
        self._channels = channels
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
        self._q.put(data)

    def clear(self) -> None:
        """Discard buffered audio (e.g. on interrupt)."""
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break

    def _worker(self) -> None:
        stream = self._pa.open(
            format=pyaudio.paInt16,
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
# Core client
# ---------------------------------------------------------------------------


async def run_client(cfg: ClientConfig) -> None:
    """Connect to the server, stream mic audio, and play back TTS audio."""
    play_rate = cfg.audio.tts_sample_rate or cfg.audio.sample_rate
    player = AudioPlayer(
        rate=play_rate,
        channels=cfg.audio.channels,
        chunk=cfg.audio.chunk_size,
    )
    player.start()

    pa = pyaudio.PyAudio()
    mic = pa.open(
        format=pyaudio.paInt16,
        channels=cfg.audio.channels,
        rate=cfg.audio.sample_rate,
        input=True,
        frames_per_buffer=cfg.audio.chunk_size,
    )

    print(f"🔗  Connecting to {cfg.server_url} …")
    try:
        async with websockets.connect(cfg.server_url, max_size=None) as ws:
            print("🟢  Connected.  Speak now — press Ctrl+C to stop.\n" + "─" * 50)

            async def _send_audio() -> None:
                """Read mic and stream AudioChunk frames to the server."""
                try:
                    while True:
                        pcm = mic.read(cfg.audio.chunk_size, exception_on_overflow=False)
                        msg = pb2.ClientMessage(audio_chunk=pb2.AudioChunk(data=pcm))
                        await ws.send(msg.SerializeToString())
                        await asyncio.sleep(0)  # yield
                except asyncio.CancelledError:
                    # Graceful shutdown: tell server we're done.
                    try:
                        finish = pb2.ClientMessage(finish_audio=pb2.FinishAudio())
                        await ws.send(finish.SerializeToString())
                    except Exception:
                        pass
                    raise

            async def _recv_events() -> None:
                """Receive ServerMessage frames and display/play them."""
                llm_buf = ""
                async for raw in ws:
                    if not isinstance(raw, bytes):
                        continue
                    try:
                        msg = pb2.ServerMessage.FromString(raw)
                    except DecodeError as e:
                        print(f"\n⚠️  Proto decode error: {e}")
                        continue

                    kind = msg.WhichOneof("payload")

                    if kind == "asr_start":
                        print("\n🎙️  Speech detected …")
                        if cfg.interrupt:
                            player.clear()

                    elif kind == "asr_result":
                        ev = msg.asr_result
                        prefix = "💭" if ev.is_interim else "✅"
                        label = "Interim" if ev.is_interim else "User"
                        print(f"\r{prefix} {label}: {ev.text}", end="", flush=True)
                        if not ev.is_interim:
                            print()

                    elif kind == "asr_done":
                        print("🏁  ASR done")

                    elif kind == "llm_delta":
                        llm_buf += msg.llm_delta.chunk
                        print(f"\r🤖  AI: {llm_buf}", end="", flush=True)

                    elif kind == "llm_done":
                        ev = msg.llm_done
                        print(f"\n✅  LLM done  (prompt={ev.prompt_tokens} completion={ev.completion_tokens} tokens)")
                        print("─" * 50)
                        llm_buf = ""

                    elif kind == "tts_delta":
                        player.enqueue(msg.tts_delta.chunk)

                    elif kind == "tts_done":
                        ev = msg.tts_done
                        print(f"🔊  TTS done  ({ev.chars_synthesised} chars synthesised)")
                        print("🎤  Listening …")

                    elif kind == "error":
                        ev = msg.error
                        severity = "❌ FATAL" if ev.fatal else "⚠️  ERROR"
                        print(f"\n{severity} [{ev.code}]: {ev.message}")
                        if ev.fatal:
                            return

            send_task = asyncio.create_task(_send_audio(), name="send-audio")
            recv_task = asyncio.create_task(_recv_events(), name="recv-events")
            try:
                await asyncio.gather(send_task, recv_task)
            except asyncio.CancelledError:
                send_task.cancel()
                recv_task.cancel()
                await asyncio.gather(send_task, recv_task, return_exceptions=True)

    except (websockets.exceptions.ConnectionClosed, websockets.exceptions.WebSocketException) as exc:
        print(f"\n🔴  Connection closed: {exc}")
    finally:
        mic.stop_stream()
        mic.close()
        pa.terminate()
        player.stop()
        print("\n🧹  Resources released.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="s2s WebSocket client demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--config",
        "-c",
        metavar="PATH",
        help="YAML or JSON config file (see ws_client.yaml for reference)",
    )
    p.add_argument(
        "--url",
        default=None,
        metavar="URL",
        help="Server WebSocket URL (default: ws://localhost:8000/ws)",
    )
    p.add_argument(
        "--sample-rate",
        type=int,
        default=None,
        metavar="HZ",
        help="Microphone and TTS playback sample rate (must match server config, default: 16000)",
    )
    p.add_argument(
        "--tts-sample-rate",
        type=int,
        default=None,
        metavar="HZ",
        help="Override playback rate if it differs from the mic rate",
    )
    p.add_argument(
        "--interrupt",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Clear playback queue on speech onset (default: True)",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    raw: dict = {}
    if args.config:
        raw = _load_config(Path(args.config))

    cfg = ClientConfig.model_validate(raw)

    # CLI overrides
    if args.url is not None:
        cfg.server_url = args.url
    if args.interrupt is not None:
        cfg.interrupt = args.interrupt
    if args.sample_rate is not None:
        cfg.audio.sample_rate = args.sample_rate
    if args.tts_sample_rate is not None:
        cfg.audio.tts_sample_rate = args.tts_sample_rate

    print("🤖  S2S WebSocket Client")
    print("=" * 50)
    print(f"   Server : {cfg.server_url}")
    print(f"   Mic rate: {cfg.audio.sample_rate} Hz")
    tts_rate = cfg.audio.tts_sample_rate or cfg.audio.sample_rate
    print(f"   TTS rate: {tts_rate} Hz")
    print(f"   Interrupt: {cfg.interrupt}")
    print("=" * 50)
    print("Press Ctrl+C to stop.\n")

    try:
        asyncio.run(run_client(cfg))
    except KeyboardInterrupt:
        print("\n👋  Goodbye!")


if __name__ == "__main__":
    main()
