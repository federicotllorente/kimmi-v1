# Kimmi — local voice assistant

Kimmi is a voice AI assistant that runs **on your machine**. It listens for a wake word, transcribes what you say, reasons with a local LLM ([Ollama](https://ollama.com)) and can use scoped **tools**: open apps, search the web, background jobs (research / competition analysis), Docker, etc.

Replies are short and spoken (TTS), in **Spanish or English** (switched by command or detected automatically). Actions with side effects ask for **confirmation** by voice.

The usual UI is the [desktop HUD](../desktop/README.md) (Mosquitto + MQTT + the engine as a subprocess). You can also start only the engine from this folder.

## Installing dependencies

From `engine/`, with the project venv in `engine/proj-env` (the desktop starts the
engine with that interpreter). Python 3.12.

### Windows (NVIDIA GPU)

Install the CUDA builds of PyTorch first (they don't come from PyPI):

```powershell
python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

Note: if you don't have an NVIDIA GPU, install the CPU build from PyPI (or adapt the command to your GPU):

```powershell
python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1
```

Then:

```powershell
python -m pip install -r requirements.txt
```

### macOS (Apple Silicon)

PyAudio needs PortAudio, and the desktop uses Mosquitto:

```bash
brew install portaudio mosquitto
```

Venv with Python 3.12 (with [uv](https://docs.astral.sh/uv/), or with the Python of your choice):

```bash
uv venv --python 3.12 proj-env
source proj-env/bin/activate
uv pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1
uv pip install -r requirements.txt
```

PyAudio publishes no wheels for macOS and is compiled on install. If it fails with
`portaudio.h not found`, first export `CFLAGS="-I/opt/homebrew/include"` and
`LDFLAGS="-L/opt/homebrew/lib"`.

`requirements.txt` picks `onnxruntime-gpu` on Windows and `onnxruntime` (CPU) elsewhere.
Whisper runs on the CPU with `int8` (CTranslate2 has no Metal backend); see
[Devices](#devices-cpu--gpu).

Permissions: the first time, macOS asks for **microphone** access for the app that launches
Kimmi (Terminal, iTerm, VS Code…). If you denied it: System Settings → Privacy &
Security → Microphone.

> `requirements.txt` is UTF-8. In Windows PowerShell 5, `pip freeze > requirements.txt`
> rewrites it as UTF-16: edit it by hand or use `pip freeze | Out-File -Encoding utf8 requirements.txt`.

### Devices (CPU / GPU)

`device.py` decides at startup (it is printed in the log):

| Model | With CUDA (Windows + NVIDIA) | Without CUDA (macOS, etc.) |
|--------|-----------------------------|------------------------|
| Whisper (faster-whisper) | `cuda` / `float16` | `cpu` / `int8` |
| Kokoro (onnxruntime) | `CUDAExecutionProvider` → CPU | CPU |

Overrides: `KIMMI_STT_DEVICE` (`auto` / `cuda` / `cpu`), `KIMMI_STT_COMPUTE_TYPE`,
`KIMMI_TTS_PROVIDERS` (comma-separated list, e.g.
`CoreMLExecutionProvider,CPUExecutionProvider` to try CoreML on macOS).

---

## What's included

| Piece | Role |
|-------|-----|
| **openWakeWord** | Detects the wake word (`hey_kee_me`) |
| **Silero VAD** | End of turn / barge-in |
| **faster-whisper** (`small` + `tiny`) | Final STT; language + optional partials — see [Speech-to-text](#speech-to-text-stt) |
| **Ollama** (`qwen2.5:7b`) | A single model for intent, chat and tools (fits entirely on an 8 GB GPU) |
| **Kokoro ONNX** (or Piper) | Text-to-speech ES/EN |
| **MQTT** (`mqtt_bus.py`) | Pipeline states + toasts (desktop) |
| **JobManager** (`jobs.py`) | Long background tasks + notifications |
| **Memory** (ChromaDB + soft-auto) | Long-term facts + RAG; see [Kimmi's memory](#kimmis-memory) |
| **`tools/`** | Sandboxed / allowlisted local actions |

---

## Requirements

- Windows 11 or macOS (Apple Silicon). The OS-specific parts of `launch_app`,
  `focus_window` and the clipboard live in `platform_support/` (see "Desktop tools on macOS")
- Python 3.12+ with the engine venv (`engine/proj-env`)
- [Ollama](https://ollama.com) running, with:

```bash
ollama pull qwen2.5:7b
```

Optional but recommended:

- **SearXNG** running locally (JSON API) — web search, research and competition analysis
- **Mosquitto** — if you use the desktop with the MQTT bus (`KIMMI_UI_BUS=dual` or `mqtt`)
- **ripgrep** (`rg`) — regex searches in code
- **Docker CLI** — list, logs, stats and compose
- Embeddings for RAG / semantic search:

```bash
ollama pull nomic-embed-text
```

- `CURSOR_API_KEY` — Cursor agent (`cursor-sdk` is already in `requirements.txt`)
- Microphone and speakers/headphones

Expected Kokoro voice models (not in git; see `.gitignore`):

- `kokoro/kokoro-v1_0.onnx`
- `kokoro/voices-v1_0.bin`

Download them from the [kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx/releases) releases (`model-files-v1.0`: `kokoro-v1.0.onnx` and `voices-v1.0.bin`) and rename them with `_` as above.

Wake word: missing `oww/*.onnx` models are skipped at startup (with a note in the log).

---

## How to run Kimmi

### Engine only

From `engine/`:

```powershell
# Windows
.\proj-env\Scripts\Activate.ps1
python assistant.py
```

```bash
# macOS
source proj-env/bin/activate
python assistant.py
```

### Desktop (recommended)

See [`../desktop/README.md`](../desktop/README.md): it starts Mosquitto (if needed), MQTT and the engine as a subprocess.

When the engine is ready:

```text
=== KIMMI READY ===
```

1. Say **"Hey Kimmi"** (model `hey_kee_me`), or the request in the same sentence (**"Hey Kimmi, how are you?"**): if there is speech right after the wake word, Kimmi does **not** say the acknowledgement and transcribes the attached command (pre-roll + continuation).
2. If you only call it (silence afterwards), it replies right away with **"Sí, Fede?"** (name = `USER_NAME` in `assistant.py`) and listens.
3. On silence, it transcribes. Closings ("thanks", "no worries", "gracias"…) → short ack **without the LLM**.
4. Plain chat → chat model without tools (heuristic `looks_like_chat_only`). Actions → **model + tools** (with a spoken filler if it takes a while). With `ENABLE_INTENT_ROUTER=True` the intent is classified and the tool subset is limited.
5. After replying, the session stays active for a while (no need to repeat the wake word) until a closing or silence; you can interrupt the TTS (**barge-in**).
6. Long jobs (research / competition / demo): "I'll let you know" → toast + "shall I read it?" when they finish.

To quit: `Ctrl+C` (or close the desktop: it stops MQTT, the engine and its own Mosquitto).

### Useful environment variables

| Variable | Use |
|----------|-----|
| `CURSOR_API_KEY` | Cursor agent (`run_cursor_agent`) |
| `KIMMI_LLM_ACTIVE` | `local` / `claude`: provider at startup (wins over the saved choice and `llm.toml`) — see [Local or Claude](#local-or-claude) |
| `KIMMI_LLM_<ROLE>_MODEL` | Pins one role to a model, e.g. `KIMMI_LLM_TOOLS_MODEL=qwen2.5:14b`. Roles: `CHAT`, `TOOLS`, `SUMMARIZE`, `ROUTER`, `FOLLOWUP`, `MEMORY_EXTRACT`, `TRANSLATE` |
| `ANTHROPIC_API_KEY` | Anthropic API key, needed for any `claude-*` model. In the environment or in `engine/.env` |
| `KIMMI_CLAUDE_MODEL` | Claude model for the research jobs (default `claude-opus-5-5`) |
| `KIMMI_CLAUDE_EFFORT` | Claude effort: `low` (default, voice) / `medium` / `high` |
| `KIMMI_CLAUDE_FALLBACKS` | `0` disables the server-side fallback when Claude declines a request |
| `KIMMI_CLAUDE_RETRY_AFTER_SEC` | After Claude fails, seconds on the local model before trying Claude again (default `60`) |
| `KIMMI_VSCODE_PATH` / `KIMMI_CURSOR_PATH` / `KIMMI_BROWSER_PATH` / `KIMMI_TERMINAL_PATH` | Paths to executables if they are not on the PATH |
| `KIMMI_BROWSER_PROFILE_WORK` | Browser profile for `profile=work` |
| `KIMMI_WORKSPACE_ASSISTANT` | Overrides the `assistant` workspace alias |
| `KIMMI_MQTT_HOST` / `KIMMI_MQTT_PORT` / `KIMMI_MQTT_PREFIX` | MQTT bus (`127.0.0.1:1883`, prefix `kimmi`) |
| `KIMMI_MQTT_SMOKE_NOTIFY` | `1` = test toast on reaching READY |
| `KIMMI_UI_BUS` | Desktop: `dual` (default) / `mqtt` / `stdout` |
| `KIMMI_MOSQUITTO_BIN` | Path to `mosquitto.exe` (desktop) |
| `KIMMI_SEARXNG_URL` | SearXNG (default `http://127.0.0.1:8080`) |
| `ENABLE_DEMO_JOBS` | `1`/`0` — tool `run_demo_long_job` (on by default in code) |
| `KIMMI_RESEARCH_MODEL` / `KIMMI_FAST_MODEL` | Ollama models for job synthesis / planning |
| `KIMMI_CLAUDE_MODEL` / `KIMMI_CHATGPT_MODEL` | Cloud override |
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | Cloud synthesis (research / competition) |
| `KIMMI_SOFT_MEMORY` | `1` (default) = soft-auto memory in the background; `0` disables it |
| `KIMMI_PARTIAL_STT` | `1` = rolling partial STT (`[You~]:`) while you speak (default off); details in [Speech-to-text](#speech-to-text-stt) |

### Local or Claude

Kimmi runs on local models (Ollama) by default. To use Claude:

1. Put your Anthropic API key in `engine/.env` (gitignored; created by you, never committed):

   ```text
   ANTHROPIC_API_KEY=your-key
   ```

   A variable already set in the environment wins over the file.
2. Switch while Kimmi runs, without restarting:
   - by voice: *"use Claude"* / *"switch to the local model"* (also *"usa Claude"*, *"volvé al modelo local"*);
     *"which model are you using?"* answers with the current one;
   - from the desktop tray: **Model → Local / Claude**;
   - over MQTT: `mosquitto_pub -t kimmi/llm/set -m '{"active": "claude"}'`.

Y el engine se suscribe a:

- `kimmi/wake` — `{source}` (no retenido): empieza a escuchar como si hubiera oído la wake word (botón táctil del ESP32 en `touch-screen-esp32-test`). Los mensajes retenidos se ignoran, y los que llegan durante una sesión se descartan.

El engine publica desde [`mqtt_bus.py`](mqtt_bus.py). Al cerrar el desktop: MQTT → engine → Mosquitto **solo si** Kimmi lo spawneó (si el puerto ya estaba ocupado, no lo mata). Detalles en [`../desktop/README.md`](../desktop/README.md).

### Voz en el dispositivo ESP32

Con el dispositivo táctil de [`touch-screen-esp32-test`](../../touch-screen-esp32-test) conectado, la voz de Kimmi sale por **su altavoz** y el PC queda en silencio; si se desconecta o se apaga, Kimmi vuelve a los altavoces del PC sola, incluso a mitad de una conversación. Se decide para cada trozo de audio.

- [`device_audio.py`](device_audio.py): servidor TCP (puerto **8765**) al que se conecta el ESP32, el `DeviceSink` que envía el audio a ritmo real (16 kHz, 16 bits, mono; la voz de Kokoro de 24 kHz se convierte con `scipy.signal.resample_poly`) y el `RoutedSink`, que elige entre el dispositivo y el `AudioSink` local. `assistant.py` solo cambia la línea donde crea `audio_sink`.
- Protocolo: tramas `tipo (1) + longitud (2, big endian) + datos`. El dispositivo saluda con `HELLO` (versión + frecuencia, que debe ser 16000); el PC envía `AUDIO`, `CLEAR` (barge-in: el dispositivo corta con un fundido de 16 ms) y `PING`; los dos lados mandan un latido cada 2 s y cortan a los 6 s de silencio.
- Variables: `KIMMI_DEVICE_AUDIO=0` desactiva el servidor; `KIMMI_DEVICE_AUDIO_PORT` cambia el puerto.
- Hace falta una regla de firewall de entrada para el puerto (ver el README del dispositivo).
- **Micrófono**: con el dispositivo conectado, `mic_stream` (y el flujo del monitor de barge-in) lee del micrófono del ESP32 (`RoutedMicStream`: mismos `read()` / `get_read_available()` / `close()` que un stream de PyAudio); si se desconecta, vuelve al del PC, descartando antes lo que se acumuló en su buffer. Como Kimmi lee el micrófono desde dos hilos, cada lector tiene su propia cola (`MicQueue`) y el enlace reparte cada trozo a todas. Si el audio se atasca, `read()` devuelve silencio al ritmo real, para que el VAD y los temporizadores sigan funcionando.
- **Periodo de gracia**: si el dispositivo se desconecta, el micrófono espera hasta 5 s a que vuelva (oyendo silencio a ritmo real) antes de pasar al del PC; si vuelve a tiempo, no hay salto. Cada desconexión dice su razón y cuánto había durado la conexión (`ESP32 disconnected after 12 s: ...`). Los envíos esperan hasta 3 s al dispositivo antes de abandonarlo.
- El dispositivo anuncia en el saludo si tiene micrófono (byte de capacidades): con un firmware antiguo sin él, se sigue usando el del PC.
- El dispositivo **silencia** su micrófono (envía ceros) mientras suena su altavoz y 400 ms después, para que Kimmi no se oiga a sí misma. Mientras tanto no hay barge-in por voz.

Pruebas: `python tests/test_device_audio.py` (91 comprobaciones con un ESP32 falso, sin audio ni modelos) y `python tests/play_on_device.py [archivo.wav]` para oír un sonido en el dispositivo sin arrancar Kimmi (parar antes el engine: comparten puerto).

### Web search y jobs (Fase B)
The choice is saved (`.kimmi_cache/llm_state.json`) and restored on the next start.

Only the conversation follows the switch: the spoken reply (`chat`), the tools call (`tools`) and
docs summaries (`summarize`). The intent router, the follow-up rewrite, soft memory and the
`find_object` translation stay local; embeddings always stay on Ollama. To change models or
these assignments, copy `llm.example.toml` to `llm.toml` (gitignored) and edit it.

If Claude fails (no network, timeout, 5xx, rejected key), the turn is answered by the local model,
Kimmi says so once ("Claude isn't responding…") with a toast, and Claude is retried after
`KIMMI_CLAUDE_RETRY_AFTER_SEC`. A request Claude declines is also answered locally. The chat window
shows the provider answering (`CLAUDE ↓ LOCAL` while Claude is down). Research jobs where you
chose Claude never fall back silently: they fail with a clear error instead.

### MQTT (Phase A)

The desktop can start Mosquitto and subscribe to:

- `kimmi/pipeline/state` — HUD (`starting` / `idle` / `listening` / `processing` / `responding` / `error`)
- `kimmi/notify` — Windows toast
- `kimmi/tts/active` — animation reinforcement
- `kimmi/jobs/done` / `kimmi/jobs/failed` — job toasts (deduplicated with notify)
- `kimmi/chat/message` — `{role: user|assistant, text, turn_id}`: chat window bubbles
- `kimmi/chat/intent` — `{intent, confidence?, reason, turn_id}`: what the router decided
- `kimmi/tools/call` — `{call_id, name, arguments, status: running|done|error|cancelled, result, duration_ms?}`: tool cards (the same `call_id` updates the card)
- `kimmi/llm/state` (retained) — `{active, serving, online, models: {role: model}, claude_ready, claude_reason}`: tray Model menu and chat header
- `kimmi/llm/set` (desktop → engine) — `{active: local|claude}`: switch the provider

The engine publishes from [`mqtt_bus.py`](mqtt_bus.py). When the desktop closes: MQTT → engine → Mosquitto **only if** Kimmi spawned it (if the port was already taken, it doesn't kill it). Details in [`../desktop/README.md`](../desktop/README.md).

### Web search and jobs (Phase B)

1. Install and start [SearXNG](https://docs.searxng.org/) locally (JSON API), e.g. `http://127.0.0.1:8080`.
2. With `ENABLE_TOOLS = True`, *"look up tomorrow's weather"* → `web_search`.
3. No internet → `{"error":"no_internet"}` (Kimmi says so; it **doesn't make up** results).
4. No SearXNG → `searxng_unavailable`.
5. Demo: *"run a thirty-second demo job"* → `run_demo_long_job` → toast + "shall I read you the summary?".

### Research agent (Phase C)

1. *"Research X and give me a summary"* → asks **local / Claude / ChatGPT**.
2. `start_research(topic, provider)` queues a job: SearXNG + fetching public pages + synthesis.
   - `local` → Ollama (`KIMMI_RESEARCH_MODEL` or `qwen2.5:7b`)
   - `claude` → `ANTHROPIC_API_KEY`
   - `chatgpt` → `OPENAI_API_KEY`
3. Retrieval **always** goes through SearXNG (the cloud only synthesizes).
4. Public URLs only (private/loopback IPs are blocked). User-Agent: `KimmiResearchBot`.
5. When done: toast + "shall I read you the summary?".

### Competition analysis (Phase D)

1. *"Analyze the competition of X"* → same provider choice.
2. `start_competition_analysis(target, provider)` — a job of several minutes:
   - up to 5 SearXNG queries, up to 10 URLs with `web_fetch`, ~0.5 s delay
   - structured brief; pricing only if it appears in the sources; uncertainty flagged
3. Partial fetch failures → `sources.json` and the job continues; 0 sources → clear error.
4. Same env keys as Phase C.
5. Toast + "shall I read it?"; it doesn't make up the report ahead of time.

In [`assistant.py`](assistant.py) you can adjust:

- `ALLOWED_DATA_ROOT` — file sandbox
- `USER_NAME` — wake word acknowledgement
- `ENABLE_INTENT_ROUTER` — classify the intent (`False` by default; with `False` it uses the chat-only heuristic + tools when needed)
- `ENABLE_TOOLS` — function calling (`True` by default)
- `ENABLE_DEMO_JOBS` — demo job
- `FILLER_ENABLED` / `FILLER_AFTER_MS` — spoken filler if the turn takes a while (immediate on the tools path)
- Models per role: `llm.toml` (see [Local or Claude](#local-or-claude))
- `BARGE_IN_ENABLED` — interrupt the TTS by speaking
- `LANG_AUTO_DETECT_ENABLED` — automatic ES↔EN switch
- `TTS_ENGINE` — `kokoro` or `piper`
- `CURSOR_WORKSPACE` / `CURSOR_MODEL`
- `HISTORY_MAX_TURNS`
- `WHISPER_MODEL_SIZE` / `WHISPER_BEAM_SIZE`
- `ENABLE_PARTIAL_STT` via env `KIMMI_PARTIAL_STT` (partial STT; see [Speech-to-text](#speech-to-text-stt))

---

## How it works (flow)

```text
Microphone
   │
   ▼
Wake word ──► attached speech? ──yes──► STT command (no ack)
   │                          └──no──► TTS ack ──► VAD + recording
   ▼
Whisper (text) ──► STT filter / locale
   │
   ▼
Closing? (thanks / no worries / gracias…) ──yes──► TTS ack ──► wait
   │ no
   ▼
ENABLE_INTENT_ROUTER?
   ├─ False (default)
   │     ENABLE_TOOLS?
   │       ├─ no ──► chat model (+ filler if slow) ──► TTS
   │       └─ yes ──► chat-only heuristic?
   │              ├─ yes ──► model without tools ──► TTS
   │              └─ no ──► tools filler + model + tools ──► TTS
   └─ True ──► classify intent ──► chat or tool subset ──► TTS

(in parallel / between turns)
JobManager ──► jobs/done|failed + notify ──► "shall I read it?" ──► read_job_result
```

The (optional) router lives in [`tools/intent.py`](tools/intent.py). Tools are registered in [`tools/registry.py`](tools/registry.py). Cloud/local LLM helpers for jobs: [`tools/llm_cloud.py`](tools/llm_cloud.py).

**Safety limits:**

- Files: only inside `ALLOWED_DATA_ROOT`
- Apps: allowlist (`vscode`, `cursor`, `browser`, `terminal`)
- Docker: no arbitrary `exec` / `rm` / `run`; compose without `down -v`
- Web docs: allowlisted hosts; research/fetch: public URLs (anti-SSRF)
- Python REPL: restricted imports, timeout, no disk or network
- Confirmation on launch/write/cursor/scaffold/remember_fact and on Docker/clipboard actions with side effects

Local caches (embeddings, docs, jobs, TTS clips) → `.kimmi_cache/` (gitignored).  
Permanent memory (ChromaDB) → `memory/` (gitignored except `.gitkeep`).

---

## Speech-to-text (STT)

Kimmi doesn't transcribe end-to-end in streaming: **it first cuts the turn with the VAD**, and **then** passes the PCM to Whisper. The text that reaches the LLM is always that of the **final** STT (`small`). Optionally, behind a feature flag, it can emit partial hypotheses **while** you record (feedback / metrics only; they don't feed the LLM).

### Pieces

| Piece | Role |
|-------|-----|
| Silero VAD | Decides when the sentence starts and ends (`record_user_audio_vad`) |
| faster-whisper `small` | Authoritative transcript of the turn (`transcribe_audio` / `transcribe_for_turn`) |
| faster-whisper `tiny` | Language detection (~15 ms) and, if the flag is on, rolling partial STT |
| Locale (`locale_config`) | Fixed language for Whisper (`es` / `en`), `initial_prompt` with names and apps |

Capture audio: **16 kHz**, mono, PCM int16. The VAD works in chunks of 512 samples (~32 ms).

### Happy path (no partials)

```text
Mic → VAD (Silero)
        │  post-speech silence / timeout / max duration
        ▼
Full PCM of the turn
        │
        ├─ (optional) tiny.detect_language → switch locale?
        ▼
small.transcribe(language=active locale)
        │  no_speech / avg_logprob / minimum length filter
        ▼
[You]: "…"  →  LLM / tools / closing
```

1. **Recording** — `record_user_audio_vad` in [`assistant.py`](assistant.py): discards leading silence, keeps a short pre-roll (~0.3 s) so the first syllable isn't cut, accumulates frames while there is speech and stops after ~1 s of silence (`SILENCE_LIMIT_SEC`) or at the safety cap (`MAX_RECORD_SEC`).
2. **Attached wake** — if the command comes right after "Hey Kimmi", the wake word ring buffer is passed as `seed_audio` and recording continues; sometimes there is no TTS ack.
3. **Final STT** — `transcribe_for_turn`:
   - If `LANG_AUTO_DETECT_ENABLED`, the `tiny` model estimates the language (with hysteresis / duration and probability thresholds).
   - Whisper `small` transcribes with the locale's `language` (never `language=None` on the happy path), `beam_size=1`, `temperature=0.0`, without `vad_filter` (Silero already trimmed it).
   - `initial_prompt` biases proper names (e.g. `USER_NAME`, allowlisted apps).
4. **Quality** — segments with a high `no_speech_prob` or a very low `avg_logprob` are discarded; transcripts that are too short are marked `ok=False` and Kimmi asks you to repeat.
5. **Confirmations** — `_confirm_action` calls `transcribe_audio` **directly** (no language auto-switch), so a doubtful "yes/no" doesn't flip the session to another locale.

Useful constants in [`assistant.py`](assistant.py): `WHISPER_MODEL_SIZE`, `WHISPER_BEAM_SIZE`, `LANG_*`, `SILENCE_LIMIT_SEC`, `VAD_PRE_ROLL_SEC`.

### Partial STT (feature flag)

**Off** by default. Turn it on only to try live feedback and measure its cost:

```powershell
$env:KIMMI_PARTIAL_STT = "1"
python assistant.py
```

Turn it off (baseline):

```powershell
Remove-Item Env:KIMMI_PARTIAL_STT -ErrorAction SilentlyContinue
```

It also appears in the `Flags: … PARTIAL_STT=True|False` banner on reaching `KIMMI READY`.

#### What it does

While `record_user_audio_vad` captures, a background worker ([`partial_stt.py`](partial_stt.py)) reuses the Whisper **`tiny`** model (the same one as language detection) under a lock:

1. Each speech chunk is appended to a shared PCM buffer (`feed`).
2. Every ~**800 ms** (`PARTIAL_STT_INTERVAL_MS`), if there is at least ~**0.8 s** of audio (`PARTIAL_STT_MIN_AUDIO_SEC`) and no other transcription is running, it runs `tiny.transcribe` on a **copy** of the buffer.
3. If the text changes, it prints a line distinct from the final one:

```text
[You~]: open cursor please
[You~]: open cursor in this project
```

4. When the VAD cuts, the worker does **`stop` + join** before returning the PCM. Then the normal path (`small`) produces the authoritative `[You]:`.
5. Cost summary: `[partial_stt]: calls=N total_ms=M`, and in the turn's `[perf]` line: `partial_n` / `partial_ms` (next to `stt`).

```text
Mic → VAD ──feed──► PCM buffer ──tick──► tiny → [You~]: …
         │                                    (best-effort)
         └─ silence → stop worker → small → [You]: … → LLM
```

#### What it doesn't do

- It does **not** replace the final transcript.
- It does **not** start the LLM with the partial text (no prefetch).
- It does **not** publish MQTT nor animate the desktop HUD (the bridge still watches `[You]:` / `[Kimmi]:`; `[You~]:` is inert for the state).
- If a tick takes longer than the interval, the next one is **skipped** (not queued): the capture thread never waits for Whisper.

#### A/B and GPU contention

Compare the same sentence with the flag off/on looking at `[perf]`: `stt`, `ttfa`, `llm_ttft`, and with the flag on also `partial_n` / `partial_ms`. If the final `stt` rises a lot with the flag on, it signals a GPU fight between `tiny` (partials) and `small` (final); the current design favors isolation through lock + join, not a second model in VRAM.

### Related stdout markers

| Marker | Meaning |
|--------|-------------|
| `[VAD]:` | Speech start/end or listening timeout |
| `[You~]:` | Partial hypothesis (only with `KIMMI_PARTIAL_STT=1`) |
| `[You]:` | Final transcript of the turn |
| `[partial_stt]:` | Summary of calls / ms of the partial worker |
| `[perf]` | Turn latencies (`stt`, `partial_*`, …); inert for the HUD |

Voice pipeline latency details: [`ROADMAP.md`](ROADMAP.md).

---

## Kimmi's memory

Kimmi combines **two** distinct memories. Mixing them up is the usual cause of "why doesn't it remember?".

| Layer | Where it lives | What it keeps | Duration |
|------|------------|------------|----------|
| Short term | List in RAM (`conversation_history`) | Last user/assistant turns | Only the active session (~6 pairs; `HISTORY_MAX_TURNS`) |
| Long term | ChromaDB in [`memory/`](memory/) | Durable facts (IP, preferences, hardware, project…) | Across restarts and sessions |

The short term feeds the LLM as chat history. The long term is a classic **RAG**: embed → search by similarity → inject bullets into the user message (not into the system prompt, so as not to break Ollama's KV cache).

### Stack

- **Store:** ChromaDB (`PersistentClient`), collection `kimmi_knowledge`, cosine space.
- **Embeddings:** Ollama + `nomic-embed-text` (`keep_alive=24h`). You need the model: `ollama pull nomic-embed-text`.
- **Code:** [`tools/memory.py`](tools/memory.py) (CRUD + RAG), [`tools/soft_memory.py`](tools/soft_memory.py) (auto-save), [`tools/remember_fact.py`](tools/remember_fact.py) (explicit tool).
- **Metadata per fact:** `category`, `created_at`, `source` (`explicit` \| `soft_auto`).

### Reading (RAG, every turn)

Before the LLM, on the hot path:

1. Cheap gates: very short query, greetings/`rag_skip_re`, or empty collection → no embedding is paid for (`rag≈0`).
2. If there is data: embedding of what the user said + top-k in Chroma (up to 3).
3. Filter by cosine distance (`MAX_DISTANCE ≈ 0.45`) and margin relative to the best hit.
4. The block is appended to the **user message** ("Relevant memories retrieved…").

Asking *"What's the Pi's IP?"* is normal chat: it does **not** call tools; it answers with what the RAG injected (if there's a hit).

### Writing: two paths

```text
User mentions a fact
        │
        ├─ "Remember that…" / confirms a sensitive offer
        │     → intent/tool remember_fact (+ voice confirmation)
        │     → Chroma (source=explicit)
        │
        └─ Durable, low-risk fact, not asked for
              → normal reply (TTS)
              → in the background: soft-auto → Chroma (source=soft_auto)
```

#### 1) Explicit — `remember_fact`

- The user asks to save (*"remember that…"*, *"note that…"*) or confirms after an offer.
- It always asks for **voice confirmation** (it is in `ALWAYS_CONFIRM_TOOLS`).
- Typical schema categories: `general`, `network`, `hardware`, `preference`, `project`.

#### 2) Soft-auto (option A, on by default)

After the turn (once the TTS has played), a **single-thread** worker (`ThreadPoolExecutor`, not the `JobManager`) may save silently:

1. **Gate** (no LLM): short text (under ~20 chars), closing/greeting, detected secret, or no signs of a stable fact (IP, "my/mi", preferences, hardware, numbers…) → does nothing.
2. **Extractor:** `qwen2.5:7b` returns JSON with 0–2 facts; it only paraphrases the **user**; allowlisted categories `preference|network|hardware|project|general`.
3. **Filters:** secrets by regex, minimum groundedness, length.
4. **Dedup:** if there is already a neighbor at distance ≤ `0.25`, it doesn't write.
5. **Write** to Chroma with `source=soft_auto`. Logs only (`[Memory]: soft-auto saved|skipped|…`); it **never speaks**.

It doesn't run on closings, language switches, or if that turn already saved with `remember_fact`. Kill switch: `KIMMI_SOFT_MEMORY=0` (also `false` / `no` / `off`).

### Secrets and privacy

Soft-auto does **not** save passwords, PINs, API keys, tokens, etc. (extractor prompt + regex). For those, the model may offer to remember and, if the user accepts, it goes through `remember_fact` with confirmation.

Today there is **no** "forget X" / list-memories tool. During development: deleting the contents of `memory/` (except `.gitkeep`) resets the database.

### Requirements and limits

- `chromadb` package + Ollama with `nomic-embed-text`.
- English-centric embeddings: cross-lingual recall (fact in ES, question in EN) may degrade; moving to a multilingual embedder would mean reindexing.
- It doesn't index PDFs, the repo or the whole history: only facts that come in through soft-auto or `remember_fact`.
- The research agent (SearXNG) is a different channel; it doesn't use Chroma.

### Quick examples

| You say | What happens |
|-------|----------|
| *"The Pi's IP is 192.168.1.50"* | Soft-auto may save it in the background; later *"what's the IP?"* → RAG |
| *"Remember that the IP is …"* | `remember_fact` + voice confirmation |
| *"My lab password is …"* | Soft-auto doesn't save it; it may offer and ask for confirmation |
| *"Hi"* / *"thanks"* | No extractor or costly RAG (gates) |

---

## What you can ask (usage guide)

Speak in natural language, in English or Spanish. You don't need the exact tool name.

### Web, jobs, research and competition

- *"Look up tomorrow's weather"* / *"What's the news about …?"* → `web_search` (SearXNG)
- *"Research X and give me a summary"* → provider → `start_research`
- *"Analyze the competition of X"* → provider → `start_competition_analysis`
- *"Run a thirty-second demo job"* → `run_demo_long_job`
- *"How's the job going?"* / *"Read me the summary"* → `list_jobs` / `get_job_status` / `read_job_result`

### Memory

Full details in [Kimmi's memory](#kimmis-memory). Summary:

- Soft-auto saves preferences / IPs / hardware / project without you asking (`KIMMI_SOFT_MEMORY=0` to turn it off).
- *"Remember that …"* → `remember_fact` (confirmation).
- *"What's the Pi's IP?"* → RAG, no tool.
- Secrets don't go through soft-auto.

### Files and code

- *"List what's in the tools folder"* → `list_directory`
- *"Read the notes files"* → `read_directory_files`
- *"Write a README in draft.md with …"* → `write_file` (confirmation)
- *"Find the launch_app function in the code"* → `search_codebase` (`text` / `regex`)
- *"Which files mention Docker?"* → `search_codebase` (`files_only`)
- *"Find code related to the clipboard"* → `search_codebase` (`semantic`)

### Work environment

- *"Open Cursor in this project"* / *"Open VS Code"* → `launch_app` (confirmation)
- *"Focus the browser"* → `focus_window`
- *"Open the browser with the work profile"* → `launch_app` + `profile=work`
- Workspace alias: `assistant` points to the project (configurable by env)

### Desktop tools on macOS

- `launch_app` uses `open -a`: VS Code, Cursor, the first installed of Chrome, Brave,
  Edge, Firefox or Safari, and iTerm or Terminal. `KIMMI_<APP>_PATH` accepts an app
  name (`Arc`), an `.app` bundle or an executable. The `work` profile
  (`KIMMI_BROWSER_PROFILE_WORK`, default `Profile 1`; see `chrome://version` for
  yours) works on Chromium browsers only.
- `focus_window` with an `app_id` brings the app forward with no permission needed.
  By window title it goes through System Events and needs the **Accessibility**
  permission (System Settings → Privacy & Security → Accessibility) for the app that
  runs Kimmi (Terminal, iTerm or the desktop app's Python); without it Kimmi says so.
- The clipboard uses `pyperclip` (pbcopy/pbpaste).
- On Linux, `focus_window` isn't implemented and is not offered to the LLM.

### Clipboard and calculations

- *"What's on the clipboard?"* / *"Copy this text …"* → `manage_clipboard`
- *"Append to the clipboard …"* / *"Clear the clipboard"* / *"Clipboard history"*
- *"Convert 25 degrees Celsius to Fahrenheit"* → `exec_python_repl`

### New projects

- *"Create a FastAPI project called api-demo"* → `scaffold_project` (confirmation)  
  Templates: `python`, `nodejs`, `nextjs`, `micropython`, `fastapi`, `esp32`  
  Optional: `open_in` Cursor/VS Code

### Docker (debug)

- *"List the containers"* → `list`
- *"Show me the latest logs of my-container"* → `logs`
- *"How much CPU/memory are they using?"* → `stats`
- *"Inspect / restart X"* → `inspect` / `restart` / `start` / `top`  
  (`start` / `restart` / compose up-down ask for confirmation)
- Compose (inside the sandbox): *"Bring up the compose"*, *"logs of the web service"*, *"take down the stack"*

### Documentation

- *"Summarize the FastAPI docs on dependency injection"* → `fetch_web_docs`  
- Aliases: `python`, `nextjs`, `react`, `docker`, `micropython`, `tailwind`, `kicad`, …

### Cursor agent

- *"Refactor X with the Cursor agent"* → `run_cursor_agent` (confirmation)  
  Requires `CURSOR_API_KEY`. Short answer by default (better for TTS).

### Language

- *"Let's speak in English"* / *"Habla en español"* → locale switch
- Optional automatic detection (`LANG_AUTO_DETECT_ENABLED`) with hysteresis

---

## Repo structure (summary)

```text
assistant.py          # Loop: audio + chat/tools + job announcements + TTS
audio_out.py          # Sink, barge-in, streaming TTS
partial_stt.py        # Rolling partial STT (flag KIMMI_PARTIAL_STT)
clip_cache.py         # Pre-synthesized fixed phrases (acks, fillers)
locale_config.py      # ES/EN: phrases, closing regexes, STT prompts
mqtt_bus.py           # MQTT publishing (pipeline / notify / jobs)
jobs.py               # JobManager + notification queue
perf.py               # Per-turn latency marks
device.py             # CPU/GPU choice for Whisper and Kokoro
llm/                  # LLM providers (Ollama, Claude) and model config
tools/
  intent.py           # Optional router + confirmation
  registry.py         # Schemas, handlers, system prompt
  connectivity.py     # Network probe
  web_search.py       # SearXNG
  web_fetch.py        # Fetching public pages
  llm_cloud.py        # Ollama / Claude / ChatGPT (jobs)
  research_agent.py   # start_research + worker
  competition_agent.py
  remember_fact.py / memory.py / soft_memory.py
  …                   # apps, files, docker, clipboard, etc.
memory/               # ChromaDB (gitignored)
.kimmi_cache/         # Jobs, clips, docs cache
kokoro/               # TTS models
```

Roadmaps: [`ROADMAP.md`](ROADMAP.md) (voice/core), [`ROADMAP_2.md`](ROADMAP_2.md) (MQTT, web, research, competition), [`ROADMAP_3.md`](ROADMAP_3.md) (model-agnostic LLM, macOS).

---

## Tests (evals)

Scripts in [`tests/`](tests/) that call the real models and score the behavior. Use them **before and after** touching a prompt, a tool schema, a model or Whisper, and compare the numbers.

| Script | What it measures |
|---|---|
| `tests/eval_intent.py` | Chat shortcut (no LLM) + intent classifier. Separates phrases similar to the prompt's examples from new phrases, to detect whether the prompt only "memorizes". |
| `tests/eval_tools.py` | Full tools turn (follow-up rewriting, forced calls): right tool and right arguments. Runs the calculator and the `find_object` translation to check the final result. |
| `tests/eval_stt.py` | Whisper WER and latency by size. Uses phrases synthesized with Kokoro and, if present, your recordings in `tests/audio/` (`es_something.wav` + `es_something.txt`, 16 kHz mono). |
| `tests/test_llm_anthropic.py` | Offline unit tests of the Claude provider's translation (no key, no tokens). |
| `tests/test_llm_switching.py` | Offline unit tests of roles, the provider switch, the local fallback and the voice command. |
| `tests/test_platform_support.py` | Offline unit tests of the platform layer: launch argv per OS, macOS focus, hidden tools. |
| `tests/smoke_claude.py` | Live check of the Claude provider (needs `ANTHROPIC_API_KEY`; costs a few cents). |

From `engine/`:

```powershell
# Windows
proj-env\Scripts\python.exe tests\eval_intent.py
proj-env\Scripts\python.exe tests\eval_tools.py --model qwen2.5:14b
proj-env\Scripts\python.exe tests\eval_stt.py --sizes medium small
```

```bash
# macOS
proj-env/bin/python tests/eval_intent.py
proj-env/bin/python tests/eval_tools.py --model claude-opus-5-5
proj-env/bin/python -m unittest tests.test_llm_anthropic tests.test_llm_switching tests.test_platform_support
```

`eval_intent.py` and `eval_tools.py` exit with code 1 if any case fails.

---

## Usage tips

1. **Clear sentences and one intent per turn** — the VAD cuts on silence; avoid long monologues.
2. **Concrete names** — containers, folders and apps ("Cursor", not "the editor") improve function calling.
3. **Sandbox** — outside `ALLOWED_DATA_ROOT`, Kimmi will say it can't.
4. **GPU** — Whisper `small` + CUDA/`float16` (`medium` is somewhat more accurate but uses ~1.1 GB more; measure it with `tests/eval_stt.py`). If VRAM runs short, drop to CPU/`int8`. The `tiny` model (language / partials) is already loaded at boot.
5. **Voice** — no markdown on purpose (TTS). If the tools turn takes a while, you should hear a filler ("Déjame comprobarlo" / "Let me check that").
6. **Confirmation** — "yes" / "go ahead" or "no" / "cancel" (also "sí" / "dale" / "cancelar").
7. **SearXNG** — without it, web search, research and competition analysis fail (controlled errors, nothing made up).
8. **Microphone** — speak after the ack (if any); good audio helps the STT a lot.
9. **Partial STT** — `KIMMI_PARTIAL_STT=1` to see `[You~]:` while you speak; the LLM still uses only the final `[You]:`.

---

## License / status

Experimental local assistant project. The tools and allowlists are meant for personal productivity with explicit safety limits; extend them with care.
