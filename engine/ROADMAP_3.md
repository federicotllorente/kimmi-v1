# Kimmi — Roadmap 3: provider-agnostic LLM and macOS support

> Context document for planning and implementing in phases.
> It is not an execution plan: it is the source of truth for drafting plans
> **one phase at a time**.
>
> Related: [`ROADMAP.md`](ROADMAP.md) (i18n + latency) and
> [`ROADMAP_2.md`](ROADMAP_2.md) (MQTT, jobs, research). Project that depends on
> this roadmap: `~/Projects/interview-coach` (`PLAN.md` §12, voice interview
> practice).
>
> Last updated: 2026-12-03

---

## 0. Decisions made

### User's proposal (approved)

1. **Model-agnostic Kimmi.** Be able to switch between local models (Ollama) and
   Anthropic models (Claude, with your own API key) when needed, without touching
   code.
2. **Kimmi also runs on macOS**, in addition to Windows 11. Same repo, same
   features where possible; whatever can't be ported is disabled clearly.

### Constraints (non-negotiable in the design)

1. **Local stays the default.** Claude is opt-in: without `ANTHROPIC_API_KEY` or
   without a network, Kimmi works exactly as it does today.
2. **The model is chosen per role, not globally.** The intent router and the
   follow-up rewrite are short, frequent calls: they must be able to stay local even
   when the conversation/tools model is Claude.
3. **Embeddings don't change.** ChromaDB + `nomic-embed-text` via Ollama
   (`tools/memory.py`, `tools/search_codebase.py`). Anthropic offers no embeddings
   endpoint, and changing them would force reindexing the memory.
4. **No local latency regression.** The new layer is a thin wrapper: same
   options (`keep_alive`, `num_ctx`, streaming) when the provider is Ollama.
5. **The stdout `[Kimmi]:` contract with `desktop/bridge.py` doesn't change.**
   Streaming from any provider feeds `speech.feed` and the incremental print as today.
6. **Clean lifecycle** (cross-cutting rule of ROADMAP_2 §0.1): the cloud provider's
   HTTP clients are closed on exit; no threads left hanging on an in-flight request.
7. **macOS: first "it starts", then "parity".** First get the voice pipeline
   working end to end; then port the tools one by one.

---

## 1. Product goal

| Feature | Expected result |
|---|---|
| Provider switch | "Hey Kimmi, use Claude" / "switch to local" → Kimmi confirms by voice and the next turn uses that provider. Also from the desktop tray and by config. |
| Models per role | For example: local router (`qwen2.5:7b`), tools and chat with `claude-opus-5-5`, background research with whatever provider is asked for (as today). |
| Offline fallback | If Claude doesn't answer (no network, 5xx, no key), the turn is resolved locally and Kimmi says so in one sentence. |
| macOS | On an Apple Silicon Mac: wake word → STT → LLM → TTS work, the HUD opens, MQTT and toasts work, and tools that can't be ported say so instead of failing. |

---

## 2. Current state (baseline 2026-12-03)

### 2.1 LLM calls

All calls are direct `ollama.chat` / `ollama.embeddings`, with Ollama options
(`keep_alive`, `options.num_ctx`, `options.temperature`, `format`):

| File | Use | Relevant details |
|---|---|---|
| `assistant.py` `stream_ollama_to_tts` | **Streamed** chat reply → TTS | Uses `FAST_MODEL`, `LLM_CHAT_OPTIONS`; prints `[Kimmi]:` incrementally (contract with the bridge) |
| `assistant.py` `warmup` | Preloads `FAST_MODEL` / `LLM_MODEL` | `num_predict: 1` |
| `tools/tool_calls.py` `request_tool_call` | Call with tools (no streaming) | `temperature: 0`, returns the `ollama.chat` shape |
| `tools/tool_calls.py` `forced_tool_call` | "Forced" tool (`exec_python_repl`) | **Doesn't use `tool_choice`**: asks for the arguments via `format=` (structured output) and builds a `tool_calls` |
| `tools/intent.py` | Intent router | `format=_CLASSIFY_FORMAT`, `num_predict: 120` |
| `tools/followup.py` | Follow-up rewrite | `format=_REWRITE_FORMAT`, `temperature: 0` |
| `tools/soft_memory.py` | Background fact extraction | `temperature: 0.1`, free text |
| `tools/robot_vision.py` `_to_english` | Name/color translation | `format=`, `num_ctx: 4096` |
| `tools/fetch_web_docs.py` `_summarize` | Docs summary | free text |
| `tools/llm_cloud.py` | Research/competition: `local` / `claude` / `chatgpt` | Claude over **raw HTTP** (`urllib`), outdated default model `claude-sonnet-4-20250514`, `anthropic-version: 2023-06-01` |
| `tools/memory.py`, `tools/search_codebase.py` | Embeddings | Stay on Ollama (§0.3) |
| `tests/_common.py` `disable_thinking` | Monkeypatch of `ollama.chat` (`think=False`) | Breaks if the calls stop going through `ollama.chat` |

Models: constants in `assistant.py` (`LLM_MODEL = FAST_MODEL = "qwen2.5:7b"`), plus
`KIMMI_RESEARCH_MODEL`, `KIMMI_LLM_MODEL`, `KIMMI_FAST_MODEL` and `KIMMI_CLAUDE_MODEL`
read in `llm_cloud.py`.

### 2.2 Platform dependencies

| Area | Today | File |
|---|---|---|
| Whisper (final STT + language detector) | `device="cuda"`, `compute_type="float16"` **hard-coded** | `assistant.py` (`whisper_model`, `lang_detect_model`) |
| Kokoro TTS | `providers=["CUDAExecutionProvider", "CPUExecutionProvider"]`, already falls back to CPU | `assistant.py` `_load_kokoro` |
| torch / Silero VAD | CUDA torch installed by hand (README); `torch.hub.load` of Silero | `README.md`, `assistant.py` |
| Requirements | `onnxruntime-gpu==1.22.0` (CUDA 12). **Mixed encoding**: UTF-16LE without BOM (`pip freeze` from PowerShell) with ASCII lines appended at the end (`paho-mqtt`, `chromadb`) | `engine/requirements.txt` |
| Audio in | `PyAudio==0.2.14` (needs `portaudio` on macOS) | `assistant.py` |
| Audio out | `sounddevice` (portable) | `audio_out.py` |
| Mosquitto | `shutil.which("mosquitto")` and then `C:\Program Files\…` paths, win32 only | `desktop/mosquitto_supervisor.py` |
| Engine subprocess | Already distinguishes `proj-env/Scripts/python.exe` vs `proj-env/bin/python` | `desktop/bridge.py` |
| HUD aspect lock | `WM_SIZING` via `nativeEvent` (`windows_generic_MSG`) + `ctypes.windll`; on macOS the lock simply does nothing | `desktop/aspect_lock.py`, `desktop/app.py` |
| HUD | `QOpenGLWidget` painted with `QPainter` (no custom GLSL shaders) → low risk on macOS | `desktop/wave_gl.py` |
| `focus_window` | Win32 (`EnumWindows`/`SetForegroundWindow`); on Darwin it returns "not implemented yet" | `tools/focus_window.py` |
| `app_allowlist` / `launch_app` | Windows `.exe` paths + `shutil.which`; terminal falls back to `x-terminal-emulator`; **no Darwin branch** | `tools/app_allowlist.py`, `tools/launch_app.py` |
| Clipboard | `pyperclip` if present; otherwise Win32 through `ctypes`. **`pyperclip` is not in requirements** | `tools/manage_clipboard.py` |
| `exec_python_repl` | Portable (uses `sys.executable`; only blocks `ctypes` in the user's code) | `tools/exec_python_repl.py` |
| Wake word | openWakeWord with `inference_framework="onnx"` (portable) | `assistant.py` |
| Docs | PowerShell commands (`proj-env\Scripts\Activate.ps1`) | `README.md`s |

---

## 3. Target architecture (LLM)

```
engine/llm/
├── __init__.py        # chat/stream/warmup entry points; provider registry
├── types.py           # Message, ToolCall, ChatResult (internal format)
├── config.py          # loads llm.toml + env vars; roles → (provider, model, options)
├── ollama_provider.py # thin wrapper over ollama.chat (current behavior)
├── anthropic_provider.py  # official `anthropic` SDK
└── fallback.py        # primary provider → local if it fails
```

### 3.1 Interface

```python
class Provider(Protocol):
    name: str
    def chat(self, messages, *, model, tools=None, json_schema=None,
             max_tokens=None, temperature=None) -> ChatResult: ...
    def stream(self, messages, *, model, ...) -> Iterator[str]: ...
    def warmup(self, model) -> None: ...
```

- **Internal format = today's** (messages `{"role", "content"}`, tools in the
  Ollama/OpenAI format `{"type": "function", "function": {...}}`, `tool_calls` as
  `{"function": {"name", "arguments"}}`). That way the code that consumes the replies
  (`assistant.py`, `tool_calls.py`) changes as little as possible. Each provider
  translates to and from its API.
- `json_schema` replaces Ollama's `format=` (router, follow-up, translation,
  forced tool).
- `temperature` and options such as `num_ctx` / `keep_alive` / `num_predict` are
  **hints**: the Ollama provider applies them and the Anthropic one ignores those its
  API doesn't accept (see §6.3).

### 3.2 Roles

| Role | Today | Proposed default | Hot-switchable |
|---|---|---|---|
| `router` (intent) | `FAST_MODEL` | local | no (config) |
| `followup` (rewrite) | tools model | local | no (config) |
| `chat` (spoken reply) | `FAST_MODEL` | **active** | yes |
| `tools` (function calling) | `LLM_MODEL` | **active** | yes |
| `summarize` (`fetch_web_docs`) | `llm_model` | **active** | yes |
| `memory_extract` (soft memory) | configured model | local | no (config) |
| `translate` (`robot_vision`) | configured model | local | no (config) |
| `research` (jobs) | the tool's `provider` parameter | unchanged: the tool still picks `local` / `claude` / `chatgpt` | — |

"**active**" = the provider selected by voice/tray/config ("local" or "claude").

### 3.3 Configuration

`engine/llm.toml` (outside git, with a versioned `llm.example.toml`):

```toml
active = "local"            # "local" | "claude"

[local]
chat = "qwen2.5:7b"
tools = "qwen2.5:7b"

[claude]
chat = "claude-opus-5-5"
tools = "claude-opus-5-5"
effort = "low"             # voice: favor latency

[roles]
router = "local"
followup = "local"
memory_extract = "local"
translate = "local"
```

Env vars (they win over the file): `KIMMI_LLM_ACTIVE`, `KIMMI_LLM_<ROLE>_MODEL`
(e.g. `KIMMI_LLM_TOOLS_MODEL`). `KIMMI_LLM_MODEL` / `KIMMI_FAST_MODEL` stay as
compatibility aliases.

**API key:** `ANTHROPIC_API_KEY` from the environment, or from a gitignored
`engine/.env` file loaded at startup (a variable already set in the environment
wins). Never in `llm.toml` nor in any versioned file.

---

## 4. Phases (implementation order)

| Phase | Content | Depends on | Status |
|---|---|---|---|
| **A** | `llm/` layer with the Ollama provider only. Refactor with no behavior change | — | Done |
| **B** | Anthropic provider (official SDK), format translation, streaming to TTS | A | Code done; live check pending (needs the key) |
| **C** | Hot switching (voice, tray, MQTT) + offline fallback | B | Code done; live check pending (needs the key) |
| **D** | macOS: "it starts" (dependencies, devices, audio, Mosquitto) | — (in parallel with A–C) | Done |
| **E** | macOS: tool and HUD parity | D | Code done; checked on the Mac (Windows regression check pending) |

A–C and D–E are independent: they touch different files except `assistant.py`
(LLM calls vs. loading the audio models). If done in parallel, finish D before
starting B so as not to step on each other in `assistant.py`.

---

## 5. Phase A — `llm/` layer (Ollama only)

### 5.1 Goal

**No module** imports `ollama` for chat: everything goes through the `llm` package.
Behavior, latency and eval results don't change.

### 5.2 Technical work

- Create `engine/llm/` (`types.py`, `config.py`, `ollama_provider.py`, `__init__.py`).
- `OllamaProvider` reproduces the current calls exactly: `keep_alive="24h"`,
  `options` (includes `LLM_CHAT_OPTIONS`), `format=` from `json_schema`, `stream=True`.
- Migrate the call sites of §2.1 (except embeddings): `assistant.py`
  (`stream_ollama_to_tts` → `stream_llm_to_tts`, `warmup`), `tool_calls.py`,
  `intent.py`, `followup.py`, `soft_memory.py`, `robot_vision.py`,
  `fetch_web_docs.py`, `llm_cloud.ollama_chat`.
- Constants `LLM_MODEL` / `FAST_MODEL` → `llm/config.py` (roles).
- `tests/_common.py`: `disable_thinking` now configures the provider
  (`think=False` as an `OllamaProvider` option) instead of patching `ollama.chat`.

### 5.3 Acceptance criteria

- `grep -rn "ollama.chat" engine --include='*.py'` only appears in `llm/ollama_provider.py`.
- `tests/eval_intent.py` and `tests/eval_tools.py` give the same results as before the refactor.
- Chat TTFT (`llm_ttft` metric from `perf.py`) with no measurable regression.

### 5.4 Out of scope

Anthropic provider, hot switching, prompt changes.

---

## 6. Phase B — Anthropic provider

### 6.1 Goal

Be able to set `active = "claude"` in `llm.toml` and have chat, tools and summaries
work with Claude, speaking in streaming as today.

### 6.2 Technical work

- Dependency: the official **`anthropic`** SDK (Python). No raw HTTP.
- **Message translation:**
  - The first `system` message → the API's `system` parameter (Anthropic doesn't
    accept `role: "system"` as the first message).
  - Tool turns: Ollama returns `tool_calls` without an id. The provider generates/keeps
    the `tool_use.id` values and turns `role: "tool"` messages into `tool_result`
    blocks with `tool_use_id` inside a `user` message.
- **Tool translation:** `{"type": "function", "function": {name, description,
  parameters}}` → `{name, description, input_schema}`. Parse `tool_use.input`
  as a dict (never compare JSON strings).
- **Structured output** (`json_schema`): use structured outputs
  (`output_config.format` / `client.messages.parse()`). The current schemas
  (`_CLASSIFY_FORMAT`, `_REWRITE_FORMAT`, `_TRANSLATE_FORMAT`, the tools'
  `parameters`) may need `additionalProperties: false` and complete `required` lists:
  normalize them in the provider.
- **Forced tool** (`forced_tool_call`): keep the current trick (ask for the
  arguments through structured output and build the `tool_calls`). **Don't**
  translate it to `tool_choice: {"type": "tool"}`: Claude Opus 5.5 and Sonnet 5.5
  return 400 with `tool_choice` `any`/`tool`.
- **Streaming:** `client.messages.stream(...)`, iterate the text deltas →
  incremental `print` + `speech.feed` + barge-in check (same as
  `stream_ollama_to_tts`). On barge-in, close the stream.
- **Thinking and effort:**
  - Opus 5.5: thinking **can't be disabled** (`disabled` → 400) and the default
    effort is `medium`. For voice use `output_config.effort = "low"` (configurable).
  - Thinking blocks come back empty by default (they aren't read aloud) and are
    returned unchanged in the history within the same tools turn.
- **Parameters not sent to Claude:** `temperature` (Opus 5.5 rejects it, and since
  API version `2026-10-21` every model rejects it), `keep_alive`, `num_ctx`,
  `num_predict` (mapped to `max_tokens`). No assistant prefill either.
- **`stop_reason`:** check it before reading `content`. Handle `refusal`
  (short spoken sentence + local fallback) and `max_tokens`. Recommended: server-side
  model fallback (`fallbacks: "default"`, beta `server-side-fallback-2026-07-01`).
- **Prompt caching:** `assistant._build_messages` already keeps `[system] + history`
  stable across turns (for Ollama's KV cache). Take advantage of it with
  `cache_control` on the system prompt and tools.
- **`llm_cloud.py`:** `claude_chat` now uses `AnthropicProvider` (SDK, default model
  `claude-opus-5-5`, `KIMMI_CLAUDE_MODEL` as an override). `openai_chat` stays as it
  is (out of scope; it may become an `OpenAIProvider` later).
- **Warmup:** with Claude there is no model to load. `warmup()` only checks the key
  (without spending tokens) and doesn't block startup.

### 6.3 Acceptance criteria

- With `active = "claude"`: streamed spoken chat, a tool with confirmation
  (e.g. `write_file`), forced `exec_python_repl`, and a direct reply with no
  tool, in Spanish and English.
- `tests/eval_tools.py` runs against the Claude provider (with an explicit flag, since
  it spends tokens) and its success rate is no worse than local.
- Without `ANTHROPIC_API_KEY`: it starts locally and warns once.

### 6.4 Risks

- **Network latency** on every turn: mitigated by the existing filler
  (`arm_filler`, `_enqueue_filler`) and by a low `effort`. Measure TTFT with `perf.py`.
- **Cost:** the router and the follow-up stay local by default. Log `usage`
  per turn in `perf.py`.
- **Prompts tuned for a 7B** (very prescriptive rules in `system_prompt`):
  they may give worse results with Claude. Review the prompts per provider if the
  evals show it.

---

## 7. Phase C — Hot switching and fallback

### 7.1 Technical work

- **Deterministic voice command** (no LLM, like `match_language_switch` in
  `locale_config.py` and `apply_locale_switch` in `assistant.py`):
  `match_llm_switch(text)` recognizes "usa Claude", "cambia a local", "switch to
  Claude", "use local model"… It is evaluated before the router; Kimmi confirms in
  the active language ("Done, I'm using Claude now").
- **Status question:** "which model are you using?" → short answer with the
  provider and model.
- **MQTT** (prefix `kimmi`):
  - `kimmi/llm/state` (retained): `{"active": "claude", "models": {...}, "online": true}`
  - `kimmi/llm/set`: `{"active": "local"}`, published by the desktop
- **Desktop:** "Model" submenu in the tray (Local / Claude, with a check on the active
  one, Claude disabled without a key) and the active model visible in the chat window.
- **Fallback:** `llm/fallback.py` wraps the active provider. On a network error,
  timeout, 5xx or a `refusal` with no fallback, it retries the turn locally, says one
  sentence ("Claude isn't responding, I'll stay local") and publishes `kimmi/notify`.
  Reuse `tools/connectivity.py` so as not to retry every turn when there is no network.
- **Persistence:** the last chosen provider is saved (in a gitignored `state.json`)
  and restored at startup.

### 7.1.1 As implemented

- `llm/config.py`: `model_for(role)` per call; `active()` / `set_active()` with listeners;
  `claude_ready()`; precedence env → `engine/.env` → saved choice
  (`.kimmi_cache/llm_state.json`) → `llm.toml` → defaults. `[roles]` values: `local`,
  `claude`, `active` or a model id.
- `llm/fallback.py`: wraps calls to `claude-*` models. Network/timeout/5xx/429/auth →
  local + Claude paused for `KIMMI_CLAUDE_RETRY_AFTER_SEC` (extended while
  `check_internet` fails); refusal or 400 → local for that call only. A stream that
  already spoke text is not repeated. One spoken notice + toast per outage.
  `tools/llm_cloud.py` (research with Claude chosen) opts out with
  `fallback_to_local=False`.
- `locale_config.match_llm_command` (`claude` / `local` / `status`), checked right after
  the language switch; the follow-up rewrite now uses the `followup` role.
- MQTT: `kimmi/llm/state` (retained, includes `serving` and `online`) and `kimmi/llm/set`.
- Desktop: tray **Model** submenu (Claude disabled without a key) and the provider in the
  chat header (`CLAUDE ↓ LOCAL` while Claude is down).
- Starting with `active = claude` and no key: the run starts local (the saved choice stays)
  with one warning.

### 7.2 Acceptance criteria

- Switch by voice, by tray and by `mosquitto_pub` to `kimmi/llm/set`, without restarting the engine.
- Cutting the network with `active = "claude"`: the turn is answered locally with a notice.
- The HUD and the chat always show the real provider that answered.

---

## 8. Phase D — macOS: "it starts"

### 8.1 Goal

On an Apple Silicon Mac: `python app.py` in `desktop/` opens the HUD, starts
Mosquitto and the engine, and a voice turn completes end to end.

### 8.2 Technical work

- **Per-platform dependencies:**
  - Rewrite `engine/requirements.txt` as **UTF-8** (today it is mixed UTF-16LE +
    ASCII).
  - Split into `requirements-common.txt` + markers:
    `onnxruntime-gpu==1.22.0; sys_platform == "win32"` /
    `onnxruntime; sys_platform == "darwin"`.
  - torch: CUDA (cu121 index) on Windows, PyPI's default wheel on macOS.
    Document both. Ideally move to `uv` with `pyproject.toml` and per-platform
    sources.
- **Device selection** (`engine/device.py`, new):
  - Whisper: `cuda/float16` if `ctranslate2.get_cuda_device_count() > 0`, otherwise
    `cpu/int8`. Override: `KIMMI_STT_DEVICE`, `KIMMI_STT_COMPUTE_TYPE`.
  - Kokoro: providers list from `onnxruntime.get_available_providers()`
    (`CUDAExecutionProvider` → `CoreMLExecutionProvider` → CPU). Measure whether
    CoreML really helps Kokoro; if not, CPU.
  - Review `WHISPER_MODEL_SIZE` on the CPU: `small` + the `tiny` detector should be
    enough. Measure with `tests/eval_stt.py`. Faster alternative: `mlx-whisper`
    (later phase, different API).
  - Adjust the `warmup()` text ("Whisper's CUDA allocation").
- **Audio in:** `brew install portaudio` before `pip install pyaudio`, or move the
  capture to `sounddevice` (already a dependency through `audio_out.py`) and drop PyAudio.
  Microphone permission for Terminal/IDE (System Settings → Privacy & Security).
- **Mosquitto:** `brew install mosquitto`. In `mosquitto_supervisor.py`, add
  Darwin candidates: `/opt/homebrew/sbin/mosquitto` (Apple Silicon) and
  `/usr/local/sbin/mosquitto` (Intel), since `sbin` isn't usually on the `PATH`.
- **Ollama:** native macOS app (Metal). Same `ollama pull`. Check that
  `qwen2.5:7b` fits in the Mac's unified memory with room for Whisper and Kokoro.
- **Docs:** zsh commands next to the PowerShell ones in `engine/README.md` and
  `desktop/README.md`.

### 8.3 Acceptance criteria

- Full turn on macOS: wake word → ack → STT (es + en) → spoken reply.
- HUD animating states over MQTT, test toast (`KIMMI_MQTT_SMOKE_NOTIFY=1`) visible
  in Notification Center.
- Windows with no regressions (same CUDA setup).

### 8.4 Risks

- Higher STT latency on the CPU than on CUDA: measure and, if needed, use a smaller
  model or move to `mlx-whisper`.
- Silero's `torch.hub.load` downloads on the first start: document that it needs a network.

---

## 9. Phase E — macOS: parity

### 9.1 Technical work

- **Platform layer** `engine/platform_support/` with `windows.py` and `macos.py`
  for `focus_window`, `launch_app` and the clipboard. Tools call the layer,
  not `ctypes`.
- **`focus_window` (macOS):** AppleScript via `osascript`
  (`tell application "<App>" to activate`; for a window by title, System
  Events). Requires the **Accessibility** permission. If it's missing, say so
  clearly.
- **`app_allowlist` (macOS):** Darwin branch with `open -a "Visual Studio Code"`,
  `open -a Cursor`, `open -a "Google Chrome"` / Safari, `open -a Terminal` / iTerm.
  Respect the `KIMMI_*_PATH` env vars. `KIMMI_BROWSER_PROFILE_WORK` with
  `--args --profile-directory=…` in Chrome.
- **Clipboard:** add `pyperclip` to requirements (it uses `pbcopy`/`pbpaste` on
  macOS). The Win32 fallback stays for Windows only.
- **Per-platform tool registry:** `registry.py` hides from the LLM the tools that
  have no implementation on the current platform, instead of exposing them and failing.
- **Desktop:**
  - Aspect lock on macOS: reimplement without `WM_SIZING` (e.g. correct the size in
    `resizeEvent`, or `NSWindow.contentAspectRatio` via `pyobjc` for a native one).
    Check that `aspect_lock.py` imports without error on macOS (`ctypes.wintypes`).
  - `QOpenGLWidget` + `QPainter`: check rendering on Retina (`devicePixelRatio`) and
    that no specific `QSurfaceFormat` is needed (macOS goes up to OpenGL 4.1
    core).
  - Tray and toasts (`QSystemTrayIcon`): check them in the menu bar.
- **Wake word:** check the 5 `oww/*.onnx` models on macOS (same accuracy with
  the Mac's microphone).

### 9.2 Acceptance criteria

- `focus_window`, `launch_app` and `manage_clipboard` work on macOS for the allowlisted
  apps that exist on macOS.
- Tools with no macOS implementation don't appear in the schema sent to the LLM.
- The HUD keeps its square aspect ratio when resized on macOS.

### 9.3 As implemented

- `platform_support/` picks `windows`, `macos` or `other` once at import; each module
  exposes `UNSUPPORTED_TOOLS`, `launch_command`, `launch_argv`, `focus_window`,
  `get_clipboard` and `set_clipboard`. The Windows code was moved there unchanged.
- macOS launch: `open -a <App>` for the first installed app (Launch Services,
  `open -Ra`); with browser profile flags, `open -na <App> --args --profile-directory=…`
  (Chromium only; dropped for Safari/Firefox).
- macOS focus: `tell application id <bundle> to activate` if running (no permission);
  by title, a System Events script that gets the title as an argument (never spliced
  into the script). Missing Accessibility or Automation → a message saying where to
  enable it.
- Clipboard: `pyperclip==1.11.0` in requirements; fallback pbcopy/pbpaste on macOS,
  Win32 on Windows.
- `tools/registry.py` drops `UNSUPPORTED_TOOLS` from the schema and the handlers
  (`focus_window` on Linux).
- HUD: `NSWindow.contentAspectRatio` set in `showEvent` through the Objective-C runtime
  with ctypes (no pyobjc). Checked: the ratio reads back as 1:1.
- Checked on the Mac: 46 unit tests, tools eval 21/21, clipboard round trip with
  non-ASCII text, launching iTerm and Chrome, focusing iTerm and Chrome, focus by title
  returns the Accessibility message. Still to check by hand: dragging the HUD's corner,
  Retina rendering, the menu bar tray, the wake word models with the Mac's microphone.

---

## 10. Configuration and secrets

| Variable | Use |
|---|---|
| `ANTHROPIC_API_KEY` | Claude provider (environment or gitignored `engine/.env`) |
| `KIMMI_LLM_ACTIVE` | `local` / `claude` (wins over `llm.toml`) |
| `KIMMI_LLM_<ROLE>_MODEL` | Model per role |
| `KIMMI_CLAUDE_EFFORT` | `low` / `medium` / `high` for voice |
| `KIMMI_CLAUDE_MODEL` | Kept (research in `llm_cloud.py`) |
| `KIMMI_STT_DEVICE` / `KIMMI_STT_COMPUTE_TYPE` | Override of Whisper's autodetect |

`.env`, `llm.toml` and `state.json` in `.gitignore`. Version `llm.example.toml`.

---

## 11. File map

| Phase | New | Modified |
|---|---|---|
| A | `engine/llm/{__init__,types,config,ollama_provider}.py` | `assistant.py`, `tools/{tool_calls,intent,followup,soft_memory,robot_vision,fetch_web_docs,llm_cloud}.py`, `tests/_common.py` |
| B | `engine/llm/anthropic_provider.py`, `tests/{test_llm_anthropic,smoke_claude}.py` | `llm/config.py`, `tools/llm_cloud.py`, `requirements` (`anthropic`) |
| C | `engine/llm/fallback.py`, `llm.example.toml`, `tests/test_llm_switching.py` | `llm/config.py`, `locale_config.py` (`match_llm_switch` + phrases), `assistant.py`, `mqtt_bus.py`, `desktop/{app,mqtt_client,chat_window}.py` |
| D | `engine/device.py` | `requirements.txt`, `assistant.py` (model loading), `desktop/mosquitto_supervisor.py`, READMEs |
| E | `engine/platform_support/{__init__,windows,macos,other}.py`, `tests/test_platform_support.py` | `tools/{focus_window,app_allowlist,launch_app,manage_clipboard,registry}.py`, `desktop/{aspect_lock,app}.py` |

---

## 12. Relation to other projects

- **interview-coach** (`~/Projects/interview-coach/PLAN.md`): voice interview
  practice uses Kimmi as the voice layer (STT/TTS). The interviewer runs in
  interview-coach with Claude, so it **doesn't depend** on Phase B, but it does
  benefit from D–E (practicing from the Mac). The integration (direct import or an
  MCP client in Kimmi) is decided there.
- **MCP client in Kimmi** (future, outside this roadmap): once the `llm/` layer
  exists, it fits as another tool source in `registry.py`.
- **HP mini PC as Kimmi's "brain"** (future): Ollama and storage could live
  there. `llm/config.py` must accept a configurable Ollama host
  (`OLLAMA_HOST`) from Phase A on.

---

## 13. Roadmap 3 "definition of done" checklist

- [x] No `ollama.chat` outside `llm/ollama_provider.py`.
- [x] Intent and tools evals with no local regression.
- [ ] Claude works in chat, tools, forced tool and summaries, in es and en.
- [x] Provider switch by voice, tray and MQTT, without a restart (offline tests; live check pending).
- [x] Fallback to local with a notice when Claude is unavailable (offline tests; live check pending).
- [ ] No key in the repo or in versioned files.
- [x] Kimmi starts and completes voice turns on macOS.
- [x] Tools ported or cleanly disabled on macOS.
- [ ] Windows with no regressions.
- [x] READMEs with instructions for Windows and macOS.
