# s2s-proxy

Real-time **speech-to-speech** (S2S) pipeline for Python.
ASR → LLM → TTS, orchestrated into a single streaming session.

---

## Repository layout

```
s2s/              # Core library — ASR, Dialogue, TTS abstractions + Orchestrator
s2s_server/       # Production-ready WebSocket server (FastAPI + protobuf)
examples/
  chat/           # voice_chat.py — direct in-process demo (no server needed)
  ws_client/      # ws_client.py — WebSocket client demo (connects to s2s_server)
scripts/          # gen_proto.py — regenerates protobuf Python bindings
```

---

## Quick start

### 1 — Local in-process demo (no server)

```bash
# Install extra deps for the demo
uv sync --group example
pip install pyaudio pyyaml   # PyAudio needs system portaudio

cp examples/chat/voice_chat.yaml my_config.yaml
# Edit my_config.yaml — set api_key fields
python examples/chat/voice_chat.py --config my_config.yaml
```

---

### 2 — Run s2s_server with Docker

```bash
cp .env.example .env
# Edit .env — set S2S_ASR__API_KEY, S2S_LLM__API_KEY, S2S_TTS__API_KEY

docker compose up --build
```

The server listens on `http://localhost:8000`.
Check liveness: `curl http://localhost:8000/health`

Then connect the demo client:

```bash
pip install pyaudio pyyaml websockets protobuf pydantic
python examples/ws_client/ws_client.py  # defaults to ws://localhost:8000/ws
```

---

### 3 — Run s2s_server without Docker

```bash
uv sync --group server
cp .env.example .env && vim .env

# Single worker:
s2s-server --config server.yaml

# Multi-worker (reads env only — no config file):
s2s-server --workers 4

# Or via uvicorn directly:
uvicorn s2s_server.app:get_application --factory --host 0.0.0.0 --port 8000 --workers 4
```

Configuration priority (highest → lowest):
**CLI flags** > **environment variables** (`S2S_*`) > **`.env` file** > **YAML/JSON config file** > **defaults**

---

## s2s_server — WebSocket API reference

### Endpoint

| | |
|---|---|
| **URL** | `ws://<host>:<port>/ws` |
| **Transport** | WebSocket (binary frames) |
| **Framing** | Each frame = one serialised protobuf message |
| **Schema** | `s2s_server/proto/s2s.proto` |

> **TLS** — terminate at your load balancer / reverse proxy (nginx, Caddy, etc.).
> The server itself speaks plain `ws://`.

---

### Wire protocol

Every frame sent in either direction is a binary-serialised protobuf message.
There is no additional framing header — the `oneof payload` field in the
top-level envelope identifies the message type.

```protobuf
// Client → Server
message ClientMessage {
  oneof payload {
    AudioChunk  audio_chunk  = 1;   // stream PCM audio
    FinishAudio finish_audio = 2;   // signal end of session
  }
}

// Server → Client
message ServerMessage {
  oneof payload {
    ASRStartEvent  asr_start  = 1;
    ASRResultEvent asr_result = 2;
    ASRDoneEvent   asr_done   = 3;
    LLMDeltaEvent  llm_delta  = 4;
    LLMDoneEvent   llm_done   = 5;
    TTSDeltaEvent  tts_delta  = 6;
    TTSDoneEvent   tts_done   = 7;
    ErrorEvent     error      = 8;
  }
}
```

---

### Client → Server messages

#### `AudioChunk`

Stream raw audio from the microphone.  Send chunks continuously throughout
the session — the server's ASR engine buffers and processes them in real time.

```protobuf
message AudioChunk {
  bytes data = 1;   // raw PCM bytes
}
```

**Wrap in `ClientMessage`:**

```python
msg = ClientMessage(audio_chunk=AudioChunk(data=pcm_bytes))
await ws.send(msg.SerializeToString())
```

#### `FinishAudio`

Signal that no more audio will be sent.  The server drains any in-flight
pipeline events (ASR result → LLM response → TTS audio) and then closes the
connection gracefully.

```python
msg = ClientMessage(finish_audio=FinishAudio())
await ws.send(msg.SerializeToString())
```

---

### Server → Client messages

All event messages include a `timestamp_ms` field (Unix epoch milliseconds,
UTC) so the client can measure end-to-end latencies.

#### `ASRStartEvent`

The ASR engine detected the onset of user speech (voice-activity detection).

```protobuf
message ASRStartEvent {
  int64 timestamp_ms = 1;
}
```

In **interrupt mode** (`S2S_ORCHESTRATOR__INTERRUPT=true`, the default),
the client should stop audio playback immediately when this event arrives.

#### `ASRResultEvent`

A transcription result.  May be emitted multiple times per utterance.

```protobuf
message ASRResultEvent {
  int64  timestamp_ms = 1;
  string text         = 2;
  bool   is_interim   = 3;  // true → unstable hypothesis; false → final commit
}
```

Display interim results as "live captions"; only act on `is_interim=false`.

#### `ASRDoneEvent`

The ASR session has finished for this turn.  No more `ASRResultEvent`s will
follow until the next utterance.

```protobuf
message ASRDoneEvent {
  int64 timestamp_ms = 1;
}
```

#### `LLMDeltaEvent`

One streaming token / chunk from the LLM response.  Accumulate chunks in
order to reconstruct the full response text.

```protobuf
message LLMDeltaEvent {
  int64  timestamp_ms = 1;
  string chunk        = 2;   // text delta
  int32  index        = 3;   // zero-based chunk position
}
```

#### `LLMDoneEvent`

The LLM has finished generating its response for this turn.

```protobuf
message LLMDoneEvent {
  int64 timestamp_ms      = 1;
  int32 prompt_tokens     = 2;   // provider-reported usage (may be 0)
  int32 completion_tokens = 3;
}
```

#### `TTSDeltaEvent`

One chunk of synthesised audio.  Play chunks **in order** — `index` confirms
the sequence.

```protobuf
message TTSDeltaEvent {
  int64 timestamp_ms = 1;
  bytes chunk        = 2;   // raw audio bytes (see Audio format below)
  int32 index        = 3;   // zero-based chunk position
}
```

#### `TTSDoneEvent`

TTS synthesis for this turn is complete.  No more `TTSDeltaEvent`s will
follow until the next turn.

```protobuf
message TTSDoneEvent {
  int64 timestamp_ms      = 1;
  int32 chars_synthesised = 2;   // number of text chars submitted to TTS
}
```

#### `ErrorEvent`

A recoverable or fatal pipeline error.

```protobuf
message ErrorEvent {
  string code    = 1;   // machine-readable, e.g. "ASRUnavailableError"
  string message = 2;   // human-readable description
  bool   fatal   = 3;   // if true, the session cannot continue
}
```

| `fatal` | Meaning |
|---|---|
| `false` | Transient error; the pipeline may recover automatically |
| `true` | Session is dead; close the WebSocket and reconnect |

Common fatal codes: `ASRUnavailableError`, `DialogueUnavailableError`, `InternalError`.

---

### Session flow

```
Client                          Server
  │                               │
  │──── AudioChunk ──────────────►│  (continuous stream)
  │                               │
  │◄─── ASRStartEvent ────────────│  speech detected → client stops playback
  │◄─── ASRResultEvent (interim) ─│  live caption
  │◄─── ASRResultEvent (final) ───│  committed transcript
  │◄─── ASRDoneEvent ─────────────│  ASR done for this turn
  │                               │
  │◄─── LLMDeltaEvent ────────────│  streaming LLM tokens
  │◄─── LLMDeltaEvent ────────────│
  │     ...                       │
  │◄─── LLMDoneEvent ─────────────│  LLM done
  │                               │
  │◄─── TTSDeltaEvent ────────────│  audio chunks → play in order
  │◄─── TTSDeltaEvent ────────────│
  │     ...                       │
  │◄─── TTSDoneEvent ─────────────│  TTS done for this turn
  │                               │
  │──── AudioChunk ──────────────►│  user speaks again → new turn
  │     ...                       │
  │──── FinishAudio ─────────────►│  end session
  │                               │
  │◄─── (drain remaining events) ─│
  │◄─── WebSocket close ──────────│
```

---

### Audio format

#### Microphone input (Client → Server)

| Parameter | Value | Controlled by |
|---|---|---|
| Encoding | **16-bit signed PCM, little-endian** | Fixed |
| Channels | **Mono (1)** | Fixed |
| Sample rate | **16 000 Hz** (default) | `S2S_ASR__SAMPLE_RATE` |
| Container | **Raw PCM** (no WAV/MP3 header) | `S2S_ASR__FMT=pcm` |

The client must send audio at the **exact sample rate** configured on the
server.  Mismatched rates cause degraded recognition or silence.

Supported formats via `S2S_ASR__FMT`: `pcm` (default), `opus` (provider-dependent).

#### TTS audio output (Server → Client)

| Parameter | Value | Controlled by |
|---|---|---|
| Encoding | **16-bit signed PCM, little-endian** | Fixed (when `fmt=pcm`) |
| Channels | **Mono (1)** | Fixed |
| Sample rate | **16 000 Hz** (default) | `S2S_TTS__SAMPLE_RATE` |
| Container | **Raw PCM** (no WAV header) | `S2S_TTS__FMT=pcm` |

Play TTS chunks through a speaker stream opened at `S2S_TTS__SAMPLE_RATE` Hz.

> **PyAudio example:**
> ```python
> import pyaudio
> pa = pyaudio.PyAudio()
> stream = pa.open(format=pyaudio.paInt16, channels=1, rate=16000, output=True)
> stream.write(tts_delta_chunk)
> ```

---

## Configuration reference

All settings are read from **environment variables** with the `S2S_` prefix.
Nested settings use `__` as a delimiter.  You can also provide them in a
`.env` file or a YAML/JSON config file passed via `--config`.

### Server

| Env var | Default | Description |
|---|---|---|
| `S2S_HOST` | `0.0.0.0` | Bind address |
| `S2S_PORT` | `8000` | Bind port |
| `S2S_LOG_LEVEL` | `info` | `debug` / `info` / `warning` / `error` / `critical` |
| `S2S_WORKERS` | `1` | Number of uvicorn worker processes (multi-worker requires env vars only) |

### ASR — Dashscope Paraformer

| Env var | Default | Description |
|---|---|---|
| `S2S_ASR__API_KEY` | *(required)* | Dashscope API key |
| `S2S_ASR__MODEL` | `paraformer-realtime-v2` | ASR model name |
| `S2S_ASR__FMT` | `pcm` | Audio encoding sent by the client |
| `S2S_ASR__SAMPLE_RATE` | `16000` | Client microphone sample rate (Hz) |
| `S2S_ASR__LANGUAGE_HINTS` | `null` | JSON array of BCP-47 language tags, e.g. `["zh","en"]` |
| `S2S_ASR__DISFLUENCY_REMOVAL_ENABLED` | `null` | Remove filler words |
| `S2S_ASR__SEMANTIC_PUNCTUATION` | `null` | Add punctuation to transcripts |
| `S2S_ASR__MAX_SENTENCE_SILENCE` | `null` | End-of-sentence silence threshold (ms) |
| `S2S_ASR__ITN` | `null` | Inverse text normalisation |
| `S2S_ASR__WORKSPACE` | `null` | Custom vocabulary workspace ID |

### LLM — OpenAI-compatible

| Env var | Default | Description |
|---|---|---|
| `S2S_LLM__API_KEY` | *(required)* | API key |
| `S2S_LLM__MODEL` | `gpt-4o` | Model name (e.g. `qwen-max-latest`) |
| `S2S_LLM__BASE_URL` | `null` | Custom OpenAI-compatible base URL (e.g. Dashscope) |
| `S2S_LLM__SYSTEM_PROMPT` | `""` | System message injected at the start of every session |
| `S2S_LLM__MAX_HISTORY` | `20` | Maximum number of messages kept in the context window |
| `S2S_LLM__TEMPERATURE` | `null` | Sampling temperature |
| `S2S_LLM__MAX_COMPLETION_TOKENS` | `null` | Maximum tokens to generate |
| `S2S_LLM__TOP_P` | `null` | Nucleus sampling |
| `S2S_LLM__FREQUENCY_PENALTY` | `null` | Frequency penalty |
| `S2S_LLM__PRESENCE_PENALTY` | `null` | Presence penalty |

**Dashscope / Qwen example:**

```bash
S2S_LLM__API_KEY=sk-...
S2S_LLM__MODEL=qwen-max-latest
S2S_LLM__BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
```

### TTS — Dashscope Cosyvoice

| Env var | Default | Description |
|---|---|---|
| `S2S_TTS__API_KEY` | *(required)* | Dashscope API key |
| `S2S_TTS__MODEL` | `cosyvoice-v1` | TTS model name |
| `S2S_TTS__VOICE` | `longxiaochun` | Speaker voice ID |
| `S2S_TTS__FMT` | `pcm` | Output audio encoding (determines `TTSDeltaEvent.chunk` format) |
| `S2S_TTS__SAMPLE_RATE` | `16000` | Output sample rate (Hz) — client must play at this rate |
| `S2S_TTS__VOLUME` | `null` | Volume 0–100 |
| `S2S_TTS__RATE` | `null` | Playback speed 0.5–2.0 |
| `S2S_TTS__PITCH` | `null` | Pitch shift 0.5–2.0 |
| `S2S_TTS__WORKSPACE` | `null` | Custom voice workspace ID |

### Orchestrator

| Env var | Default | Description |
|---|---|---|
| `S2S_ORCHESTRATOR__INTERRUPT` | `true` | Interrupt mode: stop TTS when user starts speaking |
| `S2S_ORCHESTRATOR__DEBOUNCE_AFTER_TTS` | `1.5` | Seconds to mute ASR after TTS ends (echo suppression, interrupt mode only) |
| `S2S_ORCHESTRATOR__ASR_MAX_RETRIES` | `3` | Max ASR restart attempts before raising `ASRUnavailableError` |
| `S2S_ORCHESTRATOR__DIALOGUE_MAX_RETRIES` | `2` | Max LLM retry attempts |
| `S2S_ORCHESTRATOR__TTS_MAX_RETRIES` | `2` | Max TTS retry attempts |
| `S2S_ORCHESTRATOR__MAX_HISTORY` | `20` | Dialogue history limit (synonym of `S2S_LLM__MAX_HISTORY`, orchestrator-side) |

---

## YAML config file format

Instead of (or in addition to) environment variables you can pass a YAML file
to the server CLI.  Env vars take priority over the file.

```yaml
# server.yaml
host: 0.0.0.0
port: 8000
log_level: info
workers: 1

asr:
  api_key: "sk-..."
  model: paraformer-realtime-v2
  fmt: pcm
  sample_rate: 16000
  language_hints: ["zh", "en"]
  disfluency_removal_enabled: true
  itn: true

llm:
  api_key: "sk-..."
  model: qwen-max-latest
  base_url: https://dashscope.aliyuncs.com/compatible-mode/v1
  max_history: 20
  system_prompt: "You are a helpful assistant."

tts:
  api_key: "sk-..."
  model: cosyvoice-v1
  voice: longxiaochun
  fmt: pcm
  sample_rate: 16000

orchestrator:
  interrupt: true
  debounce_after_tts: 1.5
  asr_max_retries: 3
```

```bash
s2s-server --config server.yaml
```

---

## Client integration guide

### Pseudocode (language-agnostic)

```
1. Open WebSocket connection to ws://<server>/ws

2. Start two concurrent tasks:

   SEND TASK:
     loop forever:
       read CHUNK bytes from microphone (16-bit PCM, mono, ASR_SAMPLE_RATE Hz)
       wrap in ClientMessage { audio_chunk { data: CHUNK } }
       send serialised protobuf binary frame

   RECV TASK:
     loop:
       raw = receive binary frame
       msg = parse ServerMessage from raw
       switch msg.WhichOneof("payload"):
         case "asr_start":
           if interrupt_mode: clear audio playback queue
         case "asr_result":
           if not is_interim: show transcript text
         case "asr_done":
           (optional: show "thinking…" indicator)
         case "llm_delta":
           append chunk to response buffer; update display
         case "llm_done":
           (optional: show token count)
         case "tts_delta":
           push chunk to audio playback queue
         case "tts_done":
           (optional: show "AI finished speaking")
         case "error":
           log error; if fatal: close connection

3. On user quit:
     send ClientMessage { finish_audio {} }
     wait for server to close or timeout
     close WebSocket
```

### Language-specific notes

**Python** — see `examples/ws_client/ws_client.py`.  Uses `websockets` and
the generated `s2s_pb2.py` (copy from `s2s_server/proto/s2s_pb2.py`).

**JavaScript / TypeScript**:
```ts
import protobuf from "protobufjs";
const root = await protobuf.load("s2s.proto");
const ClientMessage = root.lookupType("s2s.v1.ClientMessage");
const ServerMessage = root.lookupType("s2s.v1.ServerMessage");

const ws = new WebSocket("ws://localhost:8000/ws");
ws.binaryType = "arraybuffer";

// Send audio:
const msg = ClientMessage.create({ audioChunk: { data: pcmBytes } });
ws.send(ClientMessage.encode(msg).finish());

// Receive:
ws.onmessage = (e) => {
  const msg = ServerMessage.decode(new Uint8Array(e.data));
  const kind = msg.payload;   // "asrStart" | "asrResult" | ... (camelCase in JS)
};
```

**iOS (Swift)** — use `SwiftProtobuf` + `Starscream` or `URLSessionWebSocketTask`.
**Android (Kotlin)** — use `protobuf-kotlin-lite` + `OkHttp` WebSocket.

---

## Docker

### Build and run

```bash
# Build:
docker build -t s2s-server .

# Run with env vars:
docker run -p 8000:8000 \
  -e S2S_ASR__API_KEY=sk-... \
  -e S2S_LLM__API_KEY=sk-... \
  -e S2S_TTS__API_KEY=sk-... \
  s2s-server

# Or use docker compose (reads from .env):
docker compose up
```

### Health check

```bash
curl http://localhost:8000/health
# {"status":"ok","version":"0.1.0"}
```

---

## Development

```bash
# Install all groups:
uv sync --group server --group dev --group lint --group typing

# Regenerate protobuf bindings after editing s2s_server/proto/s2s.proto:
uv run python scripts/gen_proto.py

# Lint:
uv run ruff check .
uv run mypy s2s s2s_server
```

---

## License

MIT
