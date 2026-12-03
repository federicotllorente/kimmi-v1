# Kimmi

A voice assistant that runs entirely on my PC: wake word, speech-to-text, a local LLM
with tools, and text-to-speech, in Spanish and English. It can search the web, run long
research jobs, remember facts, work with my files and code, and see through a camera.

<!-- Demo GIF goes here: docs/images/demo.gif -->

> **Status:** experimental, in daily use, and a learning project.
>
> Part of a small family of robotics projects: Kimmi is the voice,
> **[robot-vision](https://github.com/federicotllorente/robot-vision)** is the eyes and
> **[robot-arm](https://github.com/federicotllorente/robot-arm)** is the hands. They talk
> to each other over MQTT.

## Highlights

- **Local first.** Speech recognition, the language model and the voice all run on the
  PC (an 8 GB GPU is enough). Nothing leaves the machine unless a tool needs the web.
- **Natural turn-taking.** Say "Hey Kimmi, what's the weather like?" in one breath, or
  call her first and wait. You can interrupt her while she speaks (barge-in), and the
  conversation stays open for a while without repeating the wake word.
- **Tools with guardrails.** Web search, research reports, files, code search, a Python
  sandbox, Docker, the clipboard, apps and windows, each with explicit limits (an
  allowlist, a folder sandbox, confirmation before anything with side effects).
- **Long jobs in the background.** "Research this and let me know": she keeps talking
  to you, then shows a toast and asks whether to read you the result.
- **Memory.** Facts you tell her ("remember that…") are stored locally and recalled
  when they matter (RAG with ChromaDB).
- **She can see.** With [robot-vision](https://github.com/federicotllorente/robot-vision)
  running, "where are my scissors?" gets an answer from the camera.
- **A desktop HUD.** An animated wave that shows what she is doing, a chat window with
  every tool call, and Windows notifications.

## How it works

```mermaid
flowchart TD
    Mic["Microphone"] --> Wake["Wake word<br/>openWakeWord"]
    Wake --> VAD["End of speech<br/>Silero VAD"]
    VAD --> STT["Speech to text<br/>faster-whisper"]
    STT --> LLM["Local LLM + tools<br/>Ollama (Qwen 2.5)"]
    LLM --> TTS["Text to speech<br/>Kokoro"]
    TTS --> Speaker["Speaker"]
    LLM <--> Tools["Tools<br/>web, files, code, memory,<br/>vision, jobs…"]
    LLM -- "MQTT" --> HUD["Desktop HUD<br/>wave, chat, toasts"]
    Tools <-- "MQTT" --> Vision["robot-vision"]
```

1. **Wake word.** [openWakeWord](https://github.com/dscripka/openWakeWord) listens for
   "Hey Kimmi" with a model trained for the name (`engine/oww/`).
2. **Listening.** [Silero VAD](https://github.com/snakers4/silero-vad) decides when you
   have stopped talking. If you said the request right after the wake word, she skips
   the "yes?" and transcribes it directly.
3. **Transcription.** [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
   detects the language and turns the audio into text.
4. **Thinking.** A local model through [Ollama](https://ollama.com) decides whether this
   is small talk or a task. For tasks, it picks and calls tools, and says a short filler
   ("one moment…") if they take a while.
5. **Speaking.** [Kokoro](https://github.com/thewh1teagle/kokoro-onnx) reads the answer
   aloud. In conversation it speaks in chunks while the model is still writing, so she
   starts talking before the whole answer is ready.
6. **Showing.** Every step is published over MQTT, so the desktop HUD can animate and
   other programs can follow along.

### Tools

| Area | What she can do |
|------|-----------------|
| Web | Search the web (a local [SearXNG](https://docs.searxng.org)), fetch docs from allowlisted sites |
| Long jobs | Research a topic, analyse competitors, then report back when done |
| Memory | Remember facts you tell her and recall them later |
| Files and code | List, read, search and write files inside one folder; search a codebase |
| Work environment | Open allowlisted apps, focus windows, manage the clipboard, inspect Docker containers |
| Code | Run Python in a sandbox (no disk, no network, with a timeout); scaffold new projects; hand a coding task to a Cursor agent |
| Vision | Describe what the camera sees, find an object by name and color ([robot-vision](https://github.com/federicotllorente/robot-vision)) |

Every tool with side effects asks for confirmation first. The full list lives in
[`engine/tools/registry.py`](engine/tools/registry.py).

## Repository structure

| Folder | What |
|--------|------|
| [`engine/`](engine/) | The voice pipeline and the tools: the assistant itself. [Engine README](engine/README.md) (in Spanish for now). |
| [`desktop/`](desktop/) | The HUD: PySide6 + OpenGL wave, chat window, tray icon. Starts the broker and the engine for you. [Desktop README](desktop/README.md). |
| `backend/`, `frontend/` | An early web prototype (FastAPI + Vite). Deprecated, kept for reference. |

## Getting started

Windows 10 or 11 (window focus and part of the clipboard use the Win32 API), Python 3.12,
a microphone, and a GPU with about 8 GB of memory for a smooth experience.

1. **Ollama** with the models:

   ```bash
   ollama pull qwen2.5:7b
   ollama pull nomic-embed-text      # memory and semantic search
   ```

2. **The engine**, in its own virtual environment:

   ```powershell
   cd engine
   python -m venv proj-env
   .\proj-env\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

   Then place the Kokoro voice files in `engine/kokoro/` (`kokoro-v1_0.onnx` and
   `voices-v1_0.bin`).

3. **The desktop HUD** (recommended way to run it), with its own environment:

   ```powershell
   cd desktop
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   python app.py
   ```

   It starts [Mosquitto](https://mosquitto.org) if it is installed and not already
   running, then the engine. When the engine prints `=== KIMMI READY ===`, say
   "Hey Kimmi".

Optional: SearXNG for web search, [ripgrep](https://github.com/BurntSushi/ripgrep) for
code search, the Docker CLI, and a `CURSOR_API_KEY` environment variable for the Cursor
agent. The engine README covers every setting.

## MQTT topics

Everything Kimmi does is published under `kimmi/`:

| Topic | What |
|-------|------|
| `kimmi/pipeline/state` | `idle`, `listening`, `processing`, `responding` (retained) |
| `kimmi/chat/message` | each user and assistant message |
| `kimmi/chat/intent` | what the router decided |
| `kimmi/tools/call` | each tool call: arguments, status, duration, result |
| `kimmi/jobs/progress`, `kimmi/jobs/done`, `kimmi/jobs/failed` | background jobs |
| `kimmi/notify` | toasts for the desktop |
| `kimmi/tts/active` | whether she is speaking |
| `kimmi/wake` | (she listens) start listening as if she had heard the wake word, e.g. from a button |

To see vision, Kimmi reads `robot/vision/objects` and writes the names to look for to
`robot/vision/targets` (see [robot-vision](https://github.com/federicotllorente/robot-vision#mqtt-messages)).

## Tests

The engine has evaluation scripts for intent routing, tool choice and speech-to-text in
[`engine/tests/`](engine/tests/), plus a test suite for the ESP32 audio device link that
runs without audio or models:

```bash
cd engine
python tests/test_device_audio.py
```

## Roadmap

- [x] Local voice pipeline with wake word, barge-in and follow-up turns
- [x] Tools with guardrails, background jobs and long-term memory
- [x] Desktop HUD over MQTT
- [x] Speaking and listening through a small ESP32 touch-screen device
- [x] Seeing through robot-vision
- [ ] Moving the [robot arm](https://github.com/federicotllorente/robot-arm) by voice
- [ ] English documentation for the engine

## License

Code under the [MIT License](LICENSE). The fonts in `desktop/assets/fonts/` are under the
SIL Open Font License (see the `OFL-*.txt` files next to them). The models (Whisper,
Qwen, Kokoro, Silero, openWakeWord) are downloaded from their own projects and keep
their own licenses.

Made by [Federico Tejedor Llorente](https://federicotllorente.com).
