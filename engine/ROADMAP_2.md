# Kimmi — Roadmap 2: Internet tools, background jobs and event bus

> Context document for planning and implementing in phases.
> It is not an execution plan: it is the source of truth for drafting plans
> (CreatePlan) **one phase at a time**.
>
> Related: [`ROADMAP.md`](ROADMAP.md) (i18n + voice latency). This file
> covers new product capabilities: network, search, long jobs, MQTT, toasts.
>
> Last updated: 2026-08-10

---

## 0. Opinion on the approach (decision made)

### User's proposal (approved)

1. **MQTT** as the event bus, replacing the stdout markers → desktop logic.
2. Windows toasts in the desktop app, fed by MQTT.
3. Adapt the desktop to MQTT.
4. Then: connectivity + `web_search` (SearXNG) + anti-hallucination prompt +
   jobs framework + notification on completion + "shall I read you the result?".
5. **Research agent** tool.
6. **Scraping / competition analysis** tool.

### Why MQTT makes sense here

Today the engine↔desktop contract is **text on stdout** parsed in
[`../desktop/bridge.py`](../desktop/bridge.py) (`parse_engine_line`, markers
such as `KIMMI READY`, `[Wake Detected`, `[Kimmi]:`, etc.). It works for the wave
HUD, but:

- It is fragile (a debug print can confuse states).
- It doesn't scale to several consumers (another UI, IoT, scripts, mobile).
- It doesn't model typed events well (`job.done`, `job.failed`, `notify`).
- It mixes human logs with the control protocol.

MQTT brings:

- Typed topics and several subscribers without coupling to the engine process.
- Retained messages / QoS if needed (e.g. the last pipeline state).
- A natural fit with home automation / sensors / "future implementations".
- The Windows toast and the voice can react to the **same** event
  `kimmi/jobs/{id}/done` without duplicating logic.

### Important constraints (non-negotiable in the design)

1. **Don't remove stdout entirely in phase 1.** The subprocess will keep printing
   logs for human debugging. What is **replaced** is the *control
   contract* (HUD states + job events). During a short migration
   window, the bridge may accept both; the final goal is MQTT-only
   for control.
2. **Local broker.** The desktop **spawns** Mosquitto on open and **stops** it on close if it is its child (`MosquittoSupervisor`). If `1883` is already taken, it reuses the existing broker and doesn't kill it. Variables: `KIMMI_MQTT_HOST`, `KIMMI_MQTT_PORT`, `KIMMI_MQTT_PREFIX` (default `kimmi`), `KIMMI_MOSQUITTO_BIN`.
3. **The engine is still a subprocess of the desktop.** MQTT doesn't replace
   spawning the process; it replaces stdout parsing as the UI/event bus.
4. **If the broker isn't there, degrade clearly:** HUD in `error` /
   "MQTT unavailable" message, don't silence failures.
5. **Clean lifecycle / shutdown (mandatory in every phase).** See §0.1.

### Assumptions confirmed by the user

| Topic | Decision |
|------|----------|
| SearXNG | Local URL, default `http://127.0.0.1:8080`, override `KIMMI_SEARXNG_URL`. Document it; don't package a SearXNG Docker setup in the first delivery unless there's a separate plan. |
| Claude / ChatGPT | Only if `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` exist. If they are missing, Kimmi says so by voice. |
| Notification on job completion | Windows toast **and** a spoken sentence ("it's ready; do you want me to read it?"), without cutting off a TTS reply in progress (wait for a gap / end of sentence). |
| Competition scraping | Search + a few public URLs + LLM summary. **No** aggressive crawler or anti-bot evasion. |
| Paid models | Optional; the default is local (Ollama + SearXNG). Kimmi explicitly **asks**: shall I search myself (local) or use Claude/ChatGPT? |
| No internet | Controlled error `{"error": "no_internet"}`; the system prompt forbids making up results. |
| Shutdown | When the desktop app closes or the engine stops: **all** child processes, network threads, MQTT clients and ports/sockets opened by Kimmi are stopped or closed. Nothing is left orphaned. |
| Mosquitto | The **desktop spawns** Mosquitto on open and **stops** it on close if it is its child. If the port was already taken by a system broker, it reuses it and does **not** kill it on exit. Mosquitto must be installed (PATH or `KIMMI_MOSQUITTO_BIN`); Kimmi doesn't download it. |

### 0.1 Lifecycle: clean shutdown (cross-cutting rule)

Any plan/implementation of phases A–D must include an explicit shutdown.
It is not a "nice-to-have": it is an acceptance criterion.

**When it fires**

1. The user closes the desktop window (`closeEvent`) / quits the app.
2. `EngineBridge.stop()` / terminate of the engine subprocess.
3. `KeyboardInterrupt` / normal exit of `assistant.py` (`finally`).
4. Controlled crash: best-effort cleanup in `atexit` / `try/finally`.

**What has to be closed (design checklist)**

| Resource | Who owns it | On close |
|---------|----------------|-----------|
| `assistant.py` subprocess | Desktop bridge | `terminate` → short wait → `kill` if needed (the pattern already exists; don't regress it) |
| Engine MQTT client | Engine `mqtt_bus` | `loop_stop` + `disconnect` + join of the network thread |
| Desktop MQTT client | Desktop listener | Same: disconnect + stop the thread before destroying Qt |
| Mic / PyAudio / TTS OutputStream | Engine | `stop_stream` / `close` / `terminate` (already in `finally`; don't break it) |
| Job workers (ThreadPool / threads) | `JobManager` | `shutdown(wait=False)` or cancel + `stopping` flag; accept no new jobs; leave no non-daemon threads hanging |
| In-flight HTTP (SearXNG, URL fetches, cloud APIs) | Workers / tools | Existing timeouts; on shutdown, don't retry; daemon or interruptible threads |
| Local sockets opened by Kimmi | Whoever listens | Explicit close |
| Mosquitto broker | Desktop `MosquittoSupervisor` | If `owned=True` (Kimmi spawned it): terminate/kill in `closeEvent`. If the port already had an external broker (`owned=False`): do **not** kill it. |
| SearXNG / Ollama | **External** (not spawned by Kimmi in the base design) | Kimmi does **not** kill them on exit. If in the future Kimmi **starts** one as a child, then it **must** stop it in the same teardown. |

**Golden rule:** if Kimmi (desktop or engine) **opens** a port, **creates** a child process or **starts** a long-running thread, the shutdown path must **undo** it. Services the user started by hand (SearXNG, Ollama, or a system Mosquitto already listening) aren't killed; the desktop's **child** Mosquitto is.

**Desktop → engine contract**

```text
closeEvent / quit
  → mqtt_desktop.disconnect()
  → bridge.stop()          # SIG/terminate engine
  → engine finally:
        job_manager.shutdown()
        mqtt_bus.disconnect()
        audio/mic cleanup
  → mosquitto_supervisor.stop()  # only if owned
  → tray/icon hide
```

**Manual test criteria (every phase)**

- [ ] After closing the app: no `python … assistant.py` is left in Task Manager.
- [ ] No Kimmi MQTT connections are left on the broker; if Kimmi spawned Mosquitto, that process isn't left either.
- [ ] With a job running: on close, the worker doesn't keep writing to disk indefinitely (it stops or finishes the current chunk and exits).
- [ ] Reopening the app starts clean (no "address already in use" from an orphaned child Mosquitto).
---

## 1. Product goal

Kimmi must be able to:

1. Know whether there is **internet** before network tools.
2. **Search the web** (SearXNG) and answer with facts, without hallucinating if the network fails.
3. Launch **long** tasks (research, competition) in the **background** while
   it keeps talking.
4. When done: **Windows toast** + voice notification + the question
   "shall I read you the result?".
5. Offer a **local** vs **Claude/ChatGPT** research backend (if they are
   configured).
6. Communicate UI/job state over **MQTT**, not through stdout markers.

---

## 2. Current state of the system (baseline 2026-08-10)

### 2.1 Voice pipeline

See [`ROADMAP.md`](ROADMAP.md) §2. Summary: wake word (openWakeWord) → VAD →
Whisper → (optional intent/tools) → Ollama → Kokoro TTS. Typical flags:

- `ENABLE_TOOLS` — often `False` on the hot path; **it must be turned on**
  for these features (or a finer flag `ENABLE_WEB_TOOLS`).
- `ENABLE_INTENT_ROUTER` — optional; if off, the model sees all the schemas.

### 2.2 Tools today

Central registry: [`tools/registry.py`](tools/registry.py)
(`build_tools`, `build_system_prompt`).

| Tool | Network | Sync | Notes |
|------|-----|------|--------|
| `fetch_web_docs` | Yes (host allowlist) | Sync, 15s timeout | Official docs, not general search |
| `run_cursor_agent` | Yes (Cursor API) | Sync, blocks the turn | Already "long" but it **blocks** the conversation |
| The rest (files, docker, clipboard, …) | No / local | Sync | — |

**Doesn't exist:** `web_search`, connectivity probe, job queue, research agent,
competitive scrape, MQTT client, toasts.

### 2.3 Confirmations

In [`tools/intent.py`](tools/intent.py) + `_confirm_action` in `assistant.py`:
yes/no by voice **before** running side effects. The research tools will have to
use a different pattern:

- **Prior** confirmation of "local or cloud?" (and possibly "shall I start the job?").
- **Later** confirmation of "shall I read you the result?" (once the job has finished).

### 2.4 Desktop

- [`../desktop/app.py`](../desktop/app.py) — 200×200 always-on-top window, PySide6.
- [`../desktop/bridge.py`](../desktop/bridge.py) — `Popen` of the engine + stdout parsing.
- **No** `QSystemTrayIcon`, **no** toasts, **no** MQTT.
- The FastAPI/WS backend (`../backend/`) is **deprecated**; don't base the new design on it.

### 2.5 Current concurrency

Only local threads (TTS, barge-in, clip priming). There is **no** job queue,
no job IDs, and no "keep talking while a tool runs".

### 2.6 Tool discipline prompt (extension point)

`build_system_prompt` says today: don't make up tool results; one tool per
turn; etc. Explicit rules must be **added** for:

- `error: no_internet` / `searxng_unavailable` / `provider_not_configured`
- Background jobs (don't pretend you already have the summary)
- Local vs cloud offer

---

## 3. Target architecture

```mermaid
flowchart LR
  subgraph engineProc [Engine process]
    Voice[Voice loop]
    Tools[Tool handlers]
    Jobs[Job manager]
    MqttPub[MQTT publisher]
    Voice --> Tools
    Tools --> Jobs
    Jobs --> MqttPub
    Voice --> MqttPub
  end

  Broker[MQTT broker localhost]

  subgraph desktopApp [Desktop PySide6]
    MqttSub[MQTT subscriber]
    HUD[Wave HUD]
    Toast[Windows toast]
    Spawn[Still spawns engine subprocess]
    MqttSub --> HUD
    MqttSub --> Toast
  end

  SearXNG[SearXNG]
  Ollama[Ollama local]
  Cloud[Claude / ChatGPT APIs]

  MqttPub --> Broker
  Broker --> MqttSub
  Jobs --> SearXNG
  Jobs --> Ollama
  Jobs --> Cloud
  Tools --> SearXNG
```

### 3.1 Proposed MQTT topics (contract)

Prefix: `kimmi` (configurable).

| Topic | Direction | Payload (JSON) | Use |
|-------|-----------|----------------|-----|
| `kimmi/pipeline/state` | engine → | `{state, message, ts}` | HUD: idle/listening/processing/responding/error/starting |
| `kimmi/pipeline/amplitude` | engine → | `{amplitude, ts}` | Wave (if published; it can stay local to the desktop if not needed) |
| `kimmi/tts/active` | engine → | `{active: bool}` | Desktop/others know whether it is speaking |
| `kimmi/jobs/queued` | engine → | `{job_id, kind, title, ts}` | Optional UI |
| `kimmi/jobs/progress` | engine → | `{job_id, pct?, stage, ts}` | Optional feedback |
| `kimmi/jobs/done` | engine → | `{job_id, kind, title, ok, summary_path?, error?, ts}` | Toast + voice notification queue |
| `kimmi/jobs/failed` | engine → | same as done with `ok:false` | Error toast |
| `kimmi/notify` | engine → | `{title, body, level, job_id?}` | Generic toast |
| `kimmi/desktop/ack` | desktop → | `{event_id, action}` | Future (click on toast); doesn't block phases 1–2 |

`pipeline/state` states must map 1:1 to the HUD's current ones:
`starting | idle | listening | processing | responding | error`.

### 3.2 Job model

```text
Job = {
  id: uuid,
  kind: "research" | "competition" | "web_search_batch" | ...,
  title: str,           # short, for toast/voice
  status: queued|running|done|failed|cancelled,
  provider: "local" | "claude" | "chatgpt",
  created_at, started_at, finished_at,
  result_path: path under .kimmi_cache/jobs/{id}/,
  error: optional structured code,
  speak_on_done: true
}
```

- Minimal persistence: JSON in `{ALLOWED_DATA_ROOT}/.kimmi_cache/jobs/`.
- Execution: `threading.Thread` or `concurrent.futures.ThreadPoolExecutor`
  (1–2 workers to start with; enough on a local PC).
- The voice loop **never** waits for the worker: the "start" tool returns to the LLM
  in &lt;1s with `{job_id, status: "queued", message: "..."}`.
- On completion: publish MQTT `jobs/done` + queue a spoken notification in the engine
  (`pending_job_announcements`, which the session loop drains when no TTS is active
  and, if needed, after a wake / session gap).

### 3.3 User notification flow (voice + toast)

```mermaid
sequenceDiagram
  participant U as User
  participant K as Kimmi voice
  participant J as Job worker
  participant M as MQTT
  participant D as Desktop

  U->>K: Research X
  K->>U: OK, I'm researching it, I'll let you know
  K->>J: start job
  J-->>M: jobs/queued
  Note over K,U: Normal conversation continues
  J-->>M: jobs/done
  M->>D: Windows toast
  J->>K: enqueue announcement
  K->>U: I finished researching X. Do you want me to read you the summary?
  U->>K: Yes
  K->>U: Reads summary + sources (from result_path)
```

Rules:

- Don't interrupt TTS mid-sentence for a job done (except for a user barge-in).
- If the user is in a conversational session: announce at the next gap.
- If idle (wake word only): either toast-only until they say the wake word,
  or a short announcement without requiring the wake word (product decision in the phase 2 plan;
  **documented preference:** a brief spoken announcement also when idle if the mic
  isn't in echo cooldown, so it feels "alive"; if echo is a concern,
  toast-first + announcement at the next wake).
- "Shall I read it?" → if yes, read the summary (TTS); if no, "Whenever you want, just ask."

---

## 4. Phases (implementation order)

Each phase must end in a demoable state. The CreatePlan plans are
drafted **per phase**, using this document as input.

| Phase | Name | Dependencies | Demo deliverable |
|------|--------|--------------|-----------------|
| **A** | MQTT + desktop toasts + HUD migration | None of B–D | HUD over MQTT; test toast when publishing `kimmi/notify` |
| **B** | Connectivity + `web_search` + jobs framework + notification | A (MQTT/toast) | "Search X" sync; long dummy job → toast + "shall I read it?" |
| **C** | Research agent | A + B | "Research Y" → real job → summary with sources |
| **D** | Competitive analysis | A + B (+ C helpers) | "Analyze the competition of Z" → long job → summary |

---

## 5. Phase A — MQTT, desktop migration, Windows toasts

### 5.1 Goals

1. Add an MQTT client to the **engine** (pipeline + notify publisher).
2. Add an MQTT client to the **desktop** (subscriber).
3. Replace `parse_engine_line` as the HUD's source of truth.
4. Implement the **Windows toast** (tray or WinRT).
5. Keep spawning the engine as today.
6. Document the broker + env vars.

### 5.2 Detailed technical work

#### Engine

- New module, e.g. [`tools/../mqtt_bus.py`](mqtt_bus.py) or `engine/mqtt_bus.py`:
  - connect/reconnect with backoff
  - `publish_state(state, message)`
  - `publish_notify(title, body, level=info, job_id=None)`
  - `publish_job_*` (stubs used in phase B)
- Instrument the points of the voice loop that today correspond to markers:
  - ready / idle
  - wake / listening
  - processing (STT/LLM/tools)
  - responding (TTS)
  - error
- Suggested library: `paho-mqtt` (add to `engine/requirements.txt`).
- Don't put business logic on the bus: transport only.

#### Desktop

- MQTT dependency (`paho-mqtt`) in `desktop/requirements.txt`.
- New `desktop/mqtt_bridge.py` (or extend `bridge.py`):
  - MQTT network thread → Qt signals (`state_updated`, `notify_requested`, …)
  - Symmetric `start()` / `stop()` API: `stop()` disconnects MQTT and joins the thread.
- Toasts:
  - Preferred option on Windows: `QSystemTrayIcon.showMessage(title, body)`
    (requires a tray icon; adds a tray presence even when the window is
    minimized — adding a minimal tray is **recommended**).
  - Alternative: `win11toast` / WinRT if `showMessage` turns out poor on Win11.
- `closeEvent` / quit: fixed order from §0.1 (desktop MQTT → `bridge.stop()` →
  hide tray). Don't exit Qt leaving the engine or the MQTT client alive.
- Migration:
  1. Dual path: MQTT if it connects; stdout fallback for one release.
  2. Flag `KIMMI_UI_BUS=mqtt|stdout|dual` (default `dual` → later `mqtt`).
- The stdout reader can stay just for the log window / debug, without mapping the HUD.

#### Broker

- Desktop `MosquittoSupervisor`: spawn on open, stop on close if `owned`.
- Mosquitto installed on the machine (PATH / `KIMMI_MOSQUITTO_BIN`); ephemeral conf, listener 1883.
- If the spawn fails and there's no broker: visible error / dual fallback.

### 5.3 Acceptance criteria (Phase A)

- [ ] With Mosquitto up, the HUD changes state **without** depending on markers.
- [ ] Publishing `kimmi/notify` (script or debug button) shows a Windows toast.
- [ ] Without a broker: visible error, no infinite hang.
- [ ] Closing the window ends the engine subprocess **and** disconnects MQTT
      (desktop + engine); no orphaned clients/threads (§0.1).
- [ ] engine/desktop READMEs updated (MQTT, env vars, dual mode, shutdown).

### 5.4 Out of scope (Phase A)

- Jobs, SearXNG, research, scraping.
- MQTT auth / TLS (localhost trusted in dev; TLS = future phase).
- Click-on-toast → action (`desktop/ack`).

### 5.5 Risks

| Risk | Mitigation |
|--------|------------|
| HUD latency if MQTT gets stuck | Non-blocking publishes; QoS 0 for frequent amplitude/state |
| Amplitude at 20 Hz over MQTT | Consider keeping amplitude local/synthetic in the desktop; MQTT only for state + events |
| Tray icon required for decent toasts | Add a simple icon to the repo (`desktop/assets/kimmi.ico`) |
| Two sources of truth in dual mode | Document the priority: MQTT wins if connected |

---

## 6. Phase B — Connectivity, `web_search`, jobs framework, spoken notification

### 6.1 Goals

1. Internet probe + structured errors.
2. `web_search` tool via SearXNG.
3. System prompt: don't hallucinate on network failures / tool errors.
4. **Background jobs** framework + minimal persistence.
5. On job completion: MQTT `jobs/done` → toast + spoken question "shall I read…?".
6. **Dummy** job (sleep + text) to validate the loop without research yet.
7. Test toast wired into the real jobs path (not just a manual publish).

### 6.2 Connectivity

Module, e.g. `tools/connectivity.py`:

- `check_internet(timeout=2.0) -> {"ok": bool, "error": optional}`
- Strategy (in order):
  1. TCP connect to `1.1.1.1:443` or `8.8.8.8:53` (fast, no misleading DNS).
  2. Optional: short HEAD/GET to the SearXNG health endpoint if already configured.
- **Don't** use ICMP ping as the only method (often blocked on Windows without admin).

All network tools call this (or a `require_internet()` wrapper) and
return stable JSON:

```json
{"error": "no_internet", "message": "No network connectivity"}
{"error": "searxng_unavailable", "message": "..."}
{"error": "provider_not_configured", "provider": "claude"}
{"error": "timeout", "message": "..."}
```

Convention: tool error strings in **English** (the LLM rephrases them into the user's
language). Aligned with [`ROADMAP.md`](ROADMAP.md) §3.2.

### 6.3 `web_search` tool

New file: `tools/web_search.py`.

**Suggested parameters (Ollama schema, English descriptions):**

- `query` (string, required)
- `max_results` (int, default 5, max 10)
- `language` (optional; default from Kimmi's locale)

**Behavior:**

1. `require_internet()` → if it fails, `no_internet`.
2. GET to the SearXNG JSON API:
   `{SEARXNG_URL}/search?q=...&format=json`
3. Short timeout (e.g. 10–15s).
4. Return a compact list: `title`, `url`, `snippet` (truncated).
5. Optional cache under `.kimmi_cache/search/` (short TTL, 1h).

**Registration:**

- Schema + handler in `registry.py`.
- Intent map: new `web` intent / reuse an extended `docs` — a separate
  `web` or `search` intent is preferable to `docs` (`fetch_web_docs` stays for
  allowlisted URLs).
- Confirmation: **not** needed for read-only search.
- System prompt: "For current facts (weather, news, prices) use web_search;
  never invent. If tool returns no_internet, tell the user you cannot search."

**Example flow (sync, single turn):**

> User: "Kimmi, look up tomorrow's weather"  
> → `web_search(query="weather tomorrow …")`  
> → LLM summarizes the snippets → TTS  
> If `no_internet` → "I don't have a connection right now, I can't look that up."

### 6.4 Jobs framework

Module, e.g. `engine/jobs.py` or `tools/jobs.py`:

- `JobManager.start(kind, title, fn, **meta) -> job_id`
- `get(job_id)`, `list_active()`, `read_result(job_id)`
- Worker thread(s); when done, it writes `result.json` + `summary.md` (or similar)
  and publishes over MQTT.
- Control tool (exposed to the LLM or internal):
  - `start_background_job` (generic, or only used by research/competition)
  - `get_job_status`
  - `read_job_result` — for when the user says "yes, read it to me" / "read the research"

**Validation dummy tool (dev only / flag):**  
`run_demo_long_job(seconds=30, title=...)` → tests the toast + announcement.

**Integration with the voice loop:**

- Queue `pending_announcements: deque`.
- After `jobs/done`, the worker does `announcements.append(...)`.
- The session / idle loop drains announcements when `not tts_active`.
- Fixed, localizable sentence (locale packs):  
  "Finished {title}. Want me to read the summary?"  
  (ES: "Ya terminé {title}. ¿Querés que te lea el resumen?")
- `JobManager.shutdown()` in the engine's `finally` (§0.1): no new jobs,
  workers stopped, no threads outliving the process.

**"Shall I read it?" confirmation:**

- Reuse the `parse_yes_no` / `_confirm_action` pattern, or a mini state
  `awaiting_job_read_confirm: job_id`.
- If yes → `read_job_result` + TTS of the summary (possibly chunked).
- If no → short ack.

### 6.5 Prompt — new rules (text to add)

Add to `build_system_prompt` (English, a single source):

```text
NETWORK: Before relying on live information, use web_search (or other network tools).
If a tool returns error "no_internet", "searxng_unavailable", "timeout", or
"provider_not_configured", tell the user clearly. Do NOT invent search results,
prices, news, weather, or citations.
BACKGROUND JOBS: When a long task is started, confirm briefly that you are working
on it and that you will notify them. Do not pretend the final report is ready.
When asked to read a finished job, use the job result tool; do not fabricate the report.
```

### 6.6 Acceptance criteria (Phase B)

- [ ] Without cable/Wi‑Fi (or with a firewall): `web_search` → Kimmi admits no_internet.
- [ ] With SearXNG: factual question → answer based on the snippets.
- [ ] 20–60s dummy job: Kimmi keeps chatting; when done, toast + spoken question.
- [ ] "Yes" → reads the job text; "No" → doesn't read.
- [ ] Tool errors don't produce made-up citations in the prompt path.
- [ ] With a dummy job running, closing the app stops the workers and the engine
      (§0.1); no fetches or threads left writing cache.

### 6.7 Out of scope (Phase B)

- Multi-step research and competition scraping (phases C/D).
- Rich progress UI in the HUD (toast + voice is enough).
- Cancelling jobs by voice (later nice-to-have).

### 6.8 Risks

| Risk | Mitigation |
|--------|------------|
| SearXNG not installed | `searxng_unavailable` error + clear message; README with setup |
| Spoken announcement when idle triggers wake/echo | Cooldown + don't evaluate the wake word during the announcement; or toast-first |
| LLM calls `web_search` on a greeting | Prompt discipline + intent router if needed |
| Very long spoken summary | Character limit / "short summary" vs "details if asked" |

---

## 7. Phase C — Research agent

### 7.1 Goal

Command: **"Kimmi, research [topic] and give me a summary."**

1. Kimmi asks: **Shall I search myself (local, SearXNG + Ollama) or use Claude/ChatGPT?**
2. If cloud and there's no API key → it says so and offers local.
3. If there's no internet → it says so and doesn't start.
4. Starts a `kind=research` job → "OK, I'm researching it, I'll let you know."
5. When done → toast + "shall I read you the summary?" → on yes, reads summary + sources.

### 7.2 Local agent design

Worker pipeline (without blocking the voice):

1. Expand the topic → 3–6 search queries (fast local LLM).
2. `web_search` / SearXNG per query (gentle rate limit).
3. Fetch the top N URLs (reuse `fetch_web_docs` patterns: timeout,
   max size, SSRF guards; **broader allowlist** or allow-by-public-IP
   with private ranges blocked — document the policy).
4. Extract clean text.
5. Summarize with Ollama (configurable heavy model, e.g. `qwen2.5:14b`).
6. Write `summary.md` + `sources.json` in the job directory.

### 7.3 Cloud design (Claude / ChatGPT)

- If the user picks Claude/ChatGPT:
  - Check the env key.
  - API call with tool use/browsing **only if** the product/API allows it
    with the user's key; if there is no native browsing, cloud = "reason over
    SearXNG results" (local SearXNG + cloud synthesis) — **preference:**
    SearXNG always for retrieval; cloud only for higher-quality synthesis.
- That way we avoid depending on proprietary browsing and unify retrieval.

### 7.4 Tools exposed to the conversation LLM

- `start_research(topic, provider)` → validates network/provider → queues the job → returns job_id.
- `read_job_result(job_id)` / implicit after confirmation.
- Possible: `list_jobs` if the user asks "how's the X thing going?".

Provider confirmation: by voice, **before** `start_research` (or the tool
returns `need_provider_choice` and the LLM asks — an explicit question in the
prompt + a tool that requires `provider` is preferable).

### 7.5 Acceptance criteria (Phase C)

- [ ] Local research produces a summary with real URLs.
- [ ] Without a cloud key: Kimmi doesn't pretend to use Claude/ChatGPT.
- [ ] Job &gt; 1 min: parallel conversation OK; notification at the end.
- [ ] Sources cited in a speakable way ("according to …").

### 7.6 Out of scope (Phase C)

- PDFs / deep academic papers.
- Aggressive parallel multi-agent.
- Web UI for the report (the cached `.md` is enough; opening the file = nice-to-have).

---

## 8. Phase D — Scraping / competition analysis

### 8.1 Goal

Command: **"Kimmi, analyze the competition of [product/company]."**

Same pattern of long job + toast + read confirmation. It may take
**several minutes** → initial feedback is mandatory.

### 8.2 Worker pipeline

1. Identify the company/product + market (LLM).
2. SearXNG queries: "X competitors", "X vs", reviews, pricing pages.
3. Select 5–15 candidate URLs (heuristic).
4. Fetch + extract (same stack as research; politeness: delay between requests,
   identifiable User-Agent `KimmiBot/…`, respect size/timeout).
5. Output structure:
   - players found
   - value proposition / pricing if it appears
   - strengths/weaknesses (cautiously; flag uncertainty)
   - sources
6. Save the report in the job dir.

### 8.3 Ethics / technical limits (mandatory in prompt and code)

- No CAPTCHA / login / paywall bypass.
- Don't scrape private IPs / localhost outside the docs allowlist.
- If the site blocks: note "not accessible" and continue.
- The report must label speculation vs evidence.

### 8.4 Tool

- `start_competition_analysis(target, provider)` → job `kind=competition`.
- Reuses JobManager + MQTT + read confirmation from phases A–C.

### 8.5 Acceptance criteria (Phase D)

- [ ] A several-minute job doesn't block the voice.
- [ ] Speakable report + sources.
- [ ] Partial fetch failures don't break the whole job.
- [ ] Same no_internet / provider guards.

---

## 9. Configuration and secrets (all phases)

| Variable | Phase | Use |
|----------|------|-----|
| `KIMMI_MQTT_HOST` | A | default `127.0.0.1` |
| `KIMMI_MQTT_PORT` | A | default `1883` |
| `KIMMI_MQTT_PREFIX` | A | default `kimmi` |
| `KIMMI_UI_BUS` | A | `mqtt` \| `stdout` \| `dual` |
| `KIMMI_SEARXNG_URL` | B | default `http://127.0.0.1:8080` |
| `ANTHROPIC_API_KEY` | C/D | Claude |
| `OPENAI_API_KEY` | C/D | ChatGPT |
| `KIMMI_RESEARCH_MODEL` | C | Ollama model override |
| `ENABLE_TOOLS` / `ENABLE_WEB_TOOLS` | B+ | enable schemas |

Never commit keys. `provider_not_configured` errors if they're missing.

---

## 10. Planned file changes (map)

### Phase A

- `engine/mqtt_bus.py` (new)
- `engine/assistant.py` — publish states
- `engine/requirements.txt` — `paho-mqtt`
- `desktop/mqtt_listener.py` or bridge refactor
- `desktop/app.py` — tray + toast
- `desktop/requirements.txt` — `paho-mqtt`
- `engine/README.md`, `desktop/README.md` (if it exists) — Mosquitto

### Phase B

- `engine/tools/connectivity.py`
- `engine/tools/web_search.py`
- `engine/jobs.py` (+ `tools/job_control.py` or handlers in the registry)
- `engine/tools/registry.py`, `intent.py` — schemas + prompt
- `engine/assistant.py` — drain announcements, wire the JobManager
- `.kimmi_cache/jobs/` (gitignore should already cover `.kimmi_cache`)

### Phase C

- `engine/tools/research_agent.py` (worker + `start_research`)
- Prompt + `research` intent

### Phase D

- `engine/tools/competition_agent.py`
- Reuse fetch/extract helpers (extract common code from `fetch_web_docs` if needed)

---

## 11. Relation to ROADMAP.md (voice / i18n)

- New spoken strings (job announcements, no_internet, provider choice)
  must go into **locale packs** when they exist; until then, follow the
  current `locale_config` pattern / EN+ES phrases per `KIMMI_LANG`.
- The stdout markers in [`ROADMAP.md`](ROADMAP.md) §7 are **deprecated as a
  UI contract** after Phase A; they can remain as logs.
- Latency: long jobs must **not** go through the blocking `_run_tools_turn`;
  only the "start" is sync and cheap. The TTS filler ("OK, I'm researching it")
  covers the feeling of being alive.

---

## 12. Suggested order of CreatePlan plans

When implementing, create **one plan per phase**, in this order:

1. **Phase A plan** — MQTT + desktop HUD + tray toast + dual mode.
2. **Phase B plan** — connectivity + web_search + JobManager + announcement loop
   + demo job.
3. **Phase C plan** — research agent with local/cloud choice.
4. **Phase D plan** — competition analysis.

Don't mix Phase C/D into the same plan as A: the bus and the toasts must exist
first for real "I'll let you know when it's done" demos.

---

## 13. Roadmap 2 global "definition of done" checklist

- [ ] Phase A merged and usable as a daily driver (desktop over MQTT).
- [ ] Phase B: factual search + dummy jobs end to end.
- [ ] Phase C: real research with sources.
- [ ] Phase D: competition analysis with ethical limits.
- [ ] Without internet / without SearXNG / without API keys: honest messages, zero
      hallucinated results.
- [ ] Mosquitto + SearXNG + env vars documented in the engine README.
- [ ] Clean shutdown verified (§0.1) on desktop close and on engine stop,
      also with active jobs.

---

## 14. Open questions (to settle in each phase's plan; they don't block this doc)

1. **Announcement when fully idle:** speak without the wake word or toast only until the
   next "Hey Kimmi"? (Current preference documented in §3.3: a brief announcement
   if it is echo-safe.)
2. **Amplitude over MQTT:** yes, or local synthesis in the desktop?
3. **Cancel a job by voice:** does it go into B as a nice-to-have or is it postponed?
4. **SSRF policy for research fetches:** dynamic allowlist vs "anything
   public, non-private".
5. **Default Ollama model** for research synthesis (3b vs 14b vs other).

These are closed when drafting the corresponding phase's CreatePlan, with an
explicit default in the plan.
