# Kimmi — Internationalization and latency roadmap

> Context document. It collects the analysis of the engine, the decisions made and the
> plan by batches. It serves as input for drafting the plans for batches 2–5
> without having to analyze the code from scratch again.
>
> Last updated: 2026-08-10

---

## 1. Goal

Kimmi is a local voice assistant (Jarvis style). Since batch 3 it supports **English
(default)** and **Spanish** (`KIMMI_LANG`). What we want:

1. **Support English and Spanish**, with **English as the default language**.
2. Sound **as natural as possible** in both languages.
3. **Reply as fast as possible**, and when it can't, **show signs of life
   while it thinks** so the user feels heard.

Conclusion of the analysis: language and latency are **independent** problems.
Batches 1–2 tackled latency; batch 3 the language; batch 4 the explicit hot switch;
batch 5 the automatic switch by detection.

---

## 2. Current state of the pipeline

```mermaid
flowchart TD
    Mic[Microphone] --> OWW["openWakeWord (hey_kee_me / kee_me)"]
    OWW -->|"trigger"| WakeCheck["speech_continues_after_wake"]
    WakeCheck -->|"attached command"| Record
    WakeCheck -->|"wake word only"| Ack["speak_wake_ack (live Kokoro)"]
    Ack --> Record["record_user_audio_vad (Silero VAD)"]
    Record --> STT["transcribe_audio (faster-whisper medium, beam 5)"]
    STT --> Closing{"is_conversation_closing?"}
    Closing -->|"yes"| ClosingAck["speak_closing_ack"]
    Closing -->|"no"| RAG["memory_db.search_memory (embedding + Chroma)"]
    RAG --> Prompt["build_system_prompt (includes memory)"]
    Prompt --> Router{"ENABLE_INTENT_ROUTER"}
    Router -->|"False (default)"| Chat["_chat_reply -> qwen2.5:3b stream"]
    Router -->|"True"| Intent["classify_intent -> chat or tools"]
    Chat --> TTS["tts_worker -> Kokoro -> sd.OutputStream"]
    TTS --> Speaker[Speaker]
```

Relevant files:

- [`assistant.py`](assistant.py) — main loop: audio, VAD, STT, LLM, TTS, barge-in,
  conversational session. Almost everything lives here.
- [`tools/registry.py`](tools/registry.py) — tool schemas for Ollama, handlers and
  `build_system_prompt`.
- [`tools/intent.py`](tools/intent.py) — intent classifier, confirmations,
  yes/no parsing.
- [`tools/memory.py`](tools/memory.py) — vector memory (ChromaDB + `nomic-embed-text`).
- External consumers of the engine: [`../backend/app/engine_bridge.py`](../backend/app/engine_bridge.py)
  and [`../desktop/bridge.py`](../desktop/bridge.py).

Current flags: `ENABLE_INTENT_ROUTER = False`, `ENABLE_TOOLS = False`, `TTS_ENGINE = "kokoro"`.
So the hot path today is: wake → VAD → Whisper → RAG → qwen2.5:3b streaming → Kokoro.

---

## 3. Where the language lives today

The language is not centralized: it is spread over about 12 places. They fall into three
categories because what to do with each one differs.

### 3.1 Depends on the user's language (must really be translated)

In [`assistant.py`](assistant.py):

- `transcribe_audio` → fixed `language="es"`.
- `STT_INITIAL_PROMPT` — bias prompt with Spanish command vocabulary.
  It is critical: without an English equivalent, "Kimmi" will be transcribed as "Kimmy/Jimmy/Kimi".
- `play_tts_kokoro` → `lang="es"`, plus `KOKORO_VOICE = "ef_dora"` (Spanish voice)
  and `KOKORO_SPEED = 1.2`.
- `WAKE_ACK_PHRASES` and `CLOSING_ACK_PHRASES`.
- `_CLOSING_RE` and `_CLOSING_SOFT_RE` (two large regexes, ~40 Spanish alternatives)
  and the `starters` tuple inside `is_conversation_closing`.
- `_WAKE_PHRASE_RE` — today it covers `hey|ey|ok|okay|hola`; it's missing `hi|yo|hey there` and the
  English transcription variants of the name.
- Loose, inline spoken messages spread across `run_conversation_session`,
  `_confirm_action`, `_run_tools_turn` and `handle_user_turn`:
  `"No te escuché bien, ¿puedes repetir?"`, `"Cancelado."`, `"No puedo usar esa herramienta."`,
  `"Listo."`, `"No estoy seguro de lo que pediste..."`, `"Esperando confirmación..."`,
  `"No te escuché. Cuando quieras, vuelve a llamarme."`.

In [`tools/intent.py`](tools/intent.py):

- `_YES_RE` / `_NO_RE`. Note: `_YES_RE` already matches `ok|okay`, but it's missing
  `yeah|yep|sure|go ahead|do it|please do`.
- `confirmation_prompt()` — 7 sentence templates.
- `_MEMORY_OFFER_RE` — detects that the assistant offered to remember something.

### 3.2 Better to always keep in English (don't translate)

- The **tool descriptions** in [`tools/registry.py`](tools/registry.py), which today are
  in Spanish. Qwen2.5 does function calling noticeably more reliably with English schemas,
  and they are fewer tokens in every turn's prefix.
- `_CLASSIFY_SYSTEM` in [`tools/intent.py`](tools/intent.py) (same argument).
- **The whole system prompt**: write it in English and leave a single variable line,
  `"Always reply in {language_name}."`. That keeps **one** prompt instead of two and
  prevents the closing and tool-discipline rules from drifting apart between languages.
- The internal error strings that reach the LLM as `role: "tool"`
  ([`tools/cursor_agent.py`](tools/cursor_agent.py), [`tools/memory.py`](tools/memory.py),
  [`tools/fetch_web_docs.py`](tools/fetch_web_docs.py)): the model rephrases them before
  speaking, so translating them adds nothing.

### 3.3 Breaks things if localized

The stdout markers. See section 7 (contract with the frontends).

### 3.4 Note on the vector memory

`nomic-embed-text` is an English-centric embeddings model. The facts already saved in
`memory/` are in Spanish; if asked in English, cross-lingual retrieval degrades
considerably. If we want real bilingualism in the RAG we have to move to a multilingual
embedder (`bge-m3` is available in Ollama), which means **reindexing** `memory/`.
Pending decision, see section 9.

---

## 4. Latency findings

Sorted by estimated impact. All verified by reading the code or the installed libraries.

### 4.1 Kokoro runs on the CPU

[`requirements.txt`](requirements.txt) lists `onnxruntime==1.28.0` (CPU build), confirmed in
`proj-env/Lib/site-packages/onnxruntime/capi/build_and_package_info.py`
(`package_name = 'onnxruntime'`).

Also, `kokoro_onnx.Kokoro.__init__` pins the provider to CPU and its GPU branch is dead:

```python
providers = ["CPUExecutionProvider"]
gpu_enabled = importlib.util.find_spec("onnxruntime-gpu")  # never positive
if gpu_enabled:
    providers = rt.get_available_providers()
env_provider = os.getenv("ONNX_PROVIDER")  # the only real way
if env_provider:
    providers = [env_provider]
```

`find_spec("onnxruntime-gpu")` can't be positive because the module is called `onnxruntime`.
The two real ways are the `ONNX_PROVIDER` variable or building the session by hand and passing it
through `Kokoro.from_session(session, voices_path)`, which does exist in the library.

Favorable detail: [`assistant.py`](assistant.py) imports `torch` (line 16) long before
loading Kokoro (line ~212), so PyTorch cu121's CUDA/cuDNN DLLs are already in the
process and `onnxruntime-gpu` can resolve them without installing the CUDA Toolkit.

### 4.2 Synthesis blocks playback

`tts_worker` is a **single-stage** queue: it takes a sentence, synthesizes it, plays it, and
only then takes the next one. Synthesis of sentence N+1 never overlaps with the audio of
sentence N. It needs two stages: `text_q → synthesis thread → audio_q → playback`.

### 4.3 A new audio stream is opened for every sentence

`_play_waveform_kokoro` does `with sd.OutputStream(...)` **and** opens a mic monitor with
PyAudio's `audio.open(...)`, per sentence. On Windows, opening an input stream costs on the order
of 50–200 ms. On top of that:

- `TTS_DEVICE_WARMUP_MS = 80` of warm-up silence, per sentence.
- `KOKORO_LEAD_IN_MS = 280` of leading silence, per sentence (in `_prepare_kokoro_waveform`).

That's about 400–600 ms of overhead multiplied by the number of sentences. The lead-in and the warmup
only make sense on the turn's first chunk, and they disappear entirely if the output stream
is never closed.

A fact that makes it easy: `kokoro_onnx.config.SAMPLE_RATE = 24000` is **constant**, so a
single 24 kHz output stream serves the whole process.

### 4.4 Barge-in in lockstep with the output

The `_play_waveform_kokoro` loop alternates `stream.write(chunk)` (blocking) with
`monitor.read(VAD_CHUNK)` (blocking). While the output is being written the mic isn't drained, so
the input buffer piles up and detection analyzes old audio. Also `speech_run_ms` and
`BARGE_IN_GRACE_MS` reset on every sentence, so an interruption that lands right on the
boundary between two sentences loses what had accumulated.

### 4.5 The system prompt changes every turn and kills the KV cache

In `handle_user_turn`:

```python
system_prompt = build_system_prompt(ALLOWED_DATA_ROOT, memory_context=retrieved_context)
```

The RAG memories are injected **inside the system message**. Ollama/llama.cpp only
reuses the cached prefix if it is byte-identical, so every turn forces a full re-prefill
of the prompt. Solution: a static system prompt, and the memory block appended to the **end of the
user message** (so the whole `[system] + history` prefix stays identical turn after turn).

### 4.6 The RAG runs synchronously on every turn

`memory_db.search_memory(user_text)` makes an embeddings call to Ollama plus a Chroma query
before touching the LLM, even for "hi, how are you". It can't be parallelized with the LLM
(the LLM needs the result), so the way forward is to make it cheaper:

- `_get_embedding` calls `ollama.embeddings(...)` **without `keep_alive`**, so
  `nomic-embed-text` uses the 5-minute default and is unloaded/reloaded, competing with qwen.
- Gate the RAG (skip it on greetings and very short utterances), cache `collection.count()`
  and memoize the last `query → context` pairs.

Side note: [`tools/memory.py`](tools/memory.py) instantiates `KimmiMemory()` at module level and
[`assistant.py`](assistant.py) creates **another** instance, i.e. two Chroma clients on the same path.

### 4.7 Whisper with beam 5 and duplicated VAD

`WHISPER_MODEL_SIZE = "medium"` with `beam_size=5` and `best_of=5`. Also `transcribe()` receives
`vad_filter=True`, but `record_user_audio_vad` **already** trimmed the audio with Silero VAD: it's
duplicated VAD on the same audio.

Future option (not in batch 1, requires a download): `large-v3-turbo` is available in
faster-whisper 1.2.1 (`_MODELS["large-v3-turbo"] = "mobiuslabsgmbh/faster-whisper-large-v3-turbo"`,
~1.6 GB). With `beam_size=1` it is usually faster than `medium` with beam 5 and more accurate
at the same time, thanks to its 4-layer decoder.

### 4.8 There is no prewarm

The first turn pays for loading the Ollama model into VRAM, Kokoro's first ORT inference
(the slowest) and espeak-ng's initialization.

### 4.9 1.25 s of dead time after speaking

`play_tts_sentence` calls `suppress_wake_word(WAKE_COOLDOWN_SEC)` = 1.25 s **after every
sentence**, and `_prepare_listen` busy-waits `while wake_word_suppressed()` before recording.
In a conversational session the wake word isn't used at all, so that's ~1.25 s of
mandatory silence between Kimmi finishing speaking and being able to hear you again. The
"wake word detector cooldown" has to be separated from "mic ready to record".

### 4.10 The first TTS chunk waits for a full stop

The chunking regex is `([^.!?\n]+[.!?\n]+)`, i.e. it waits for terminal punctuation. If the model
writes a 25-word first sentence, nothing plays until it closes it. For the
**first** chunk only, it's worth cutting on comma / semicolon / colon as well. Watch out for
decimals (`3.5`, `192.168.1.50`), which the current regex splits in two.

---

## 5. Verified library facts

Quick reference so we don't have to check again:

- **kokoro-onnx 0.5.0**: `SAMPLE_RATE = 24000` constant. `create(text, voice, speed, lang, ...)`
  phonemizes, chunks internally into batches of up to `MAX_PHONEME_LENGTH = 510` phonemes
  (cutting at punctuation) and concatenates. There is `create_stream()` (an async generator that emits
  per phoneme batch) and `Kokoro.from_session(session, voices_path)`.
- **Kokoro v1.0 voices** in `voices-v1_0.bin`, no download needed: Spanish `ef_dora` (F),
  `em_alex` / `em_santa` (M). US English: `af_heart` (default and the best quality),
  `af_bella`, `af_nicole`, `af_sarah`, `am_michael`, `am_puck`. UK English: `bf_emma`, `bm_george`.
- **Kokoro language codes**: `en-us`, `en-gb`, `es`, `fr-fr`, `it`, `pt-br`, `hi`, `ja`, `cmn`.
  Note: English uses a dictionary pipeline + espeak fallback, while Spanish goes
  straight through espeak-ng. They are different code paths; English must be tested, not assumed to work.
- **faster-whisper 1.2.1**: exposes `model.detect_language(audio=..., language_detection_segments=N)`,
  which runs only the encoder + one decoder token (on the order of 10–50 ms on GPU). Models
  available by name, among others: `medium`, `large-v3`, `large-v3-turbo` / `turbo`,
  `distil-small.en`, `distil-medium.en`.
- **Installed onnxruntime**: CPU build 1.28.0.
- **openWakeWord 0.6.0**: the `hey_kee_me` / `kee_me` models use English phonetics, so
  they **work the same in both languages**. Nothing needs retraining for English.

---

## 6. Decisions made

- **English by default**, Spanish available. Environment variable `KIMMI_LANG`, default `en`.
- **A `Locale` object** centralizes everything language-dependent. Hard rule:
  `assistant.py` must never again hold a spoken literal; everything synthesized comes from the locale.
- **Prompts and tool schemas always in English**, with a single line that sets the reply
  language. One prompt, not two.
- **Language switch within a session**: explicit command (batch 4) + conservative autodetection
  (batch 5: Whisper `tiny` + hysteresis). No `language=None` in the happy-path STT.
- **Kokoro on CUDA now** (`onnxruntime-gpu` + `Kokoro.from_session` with CPU fallback), in batch 1.
- **Whisper: first just `beam_size=1`** and drop the duplicated VAD, no downloads.
  `large-v3-turbo` stays as a measured option for later.
- **Latency first, i18n after.** The latency fixes are independent of the language and can
  be validated today in Spanish.

---

## 7. Contract with the frontends (don't break)

[`../backend/app/engine_bridge.py`](../backend/app/engine_bridge.py) and
[`../desktop/bridge.py`](../desktop/bridge.py) classify the pipeline state by **text
matching** on the engine's stdout. Constraints:

- Literals parsed **today** (batch 3, neutral): `KIMMI READY`, `KIMMI IDLE`,
  `[Wake Detected`, `[VAD]:`, `[You]:`, `[Intent]:`, `[LLM]:`, `[Tools]:`, `[Closing]:`,
  `[Session]:`, `[Memory]:`, `[RAG]:`, `[Kimmi]:`, `[Confirm]:`,
  `Listening (active session)`, `Using barge-in audio`, `[Running]:`.
- `desktop/bridge.py` defines `_SPEECH_MARKERS = ("[Kimmi]:", "[Confirm]:")` and ingests
  **character by character** everything printed after the marker to animate the wave. That's why
  `stream_ollama_to_tts` must keep printing token deltas incrementally with
  `flush=True`, even if its internals change.
- Metric lines use the `[perf]` prefix, which matches no marker of either
  bridge: they are inert.

---

## 8. Plan by batches

### Batch 1 — Voice pipeline latency (implemented)

> **Status: done.** Sections 2 to 6 of this document describe the pipeline **before**
> this batch and are kept because they explain the *why* of each change. The current pipeline
> is that of `engine/audio_out.py` + `engine/perf.py`. Results and findings at the end of this
> section.

Measurable goal: **TTFA** (time-to-first-audio), from when the VAD cuts the user's sentence
until the first audible sample. Estimated before at 2–3 s for a simple chat turn; goal
under 900 ms.

Scope (full detail in the Cursor plan `kimmi_latencia_tanda_1`):

1. **Instrumentation** — new `engine/perf.py`, one `[perf]` line per turn with
   `stt / rag / llm_ttft / synth1 / ttfa / total`. Measure the baseline before touching anything.
2. **Kokoro on GPU** — `onnxruntime-gpu==1.28.0` + `rt.InferenceSession(providers=[CUDA, CPU])`
   passed through `Kokoro.from_session`, with CPU fallback and a log of the effective provider.
3. **New audio layer** (`engine/audio_out.py`) — a single callback `sd.OutputStream` at
   24 kHz opened once; two-stage `SpeechPipeline`; `BargeInMonitor` on its own thread;
   `split_for_tts` with aggressive cutting on the first chunk only. Removes `KOKORO_LEAD_IN_MS` and
   `TTS_DEVICE_WARMUP_MS`.
4. **Static system prompt** + memory at the end of the user message; `keep_alive` on the
   embedding; RAG gating and caching; a single `KimmiMemory` instance.
5. **Prewarm** of Ollama, embeddings, Kokoro and Whisper; explicit `options` (`num_ctx`, `num_predict`).
6. **STT**: `beam_size=1`, `best_of=1`, drop the duplicated `vad_filter`.
7. **Separate** the wake word cooldown from `_prepare_listen`'s `MIC_SETTLE_SEC`.

#### Measured results

Three real chat turns against `qwen2.5:3b`, without a microphone (injected text), measuring from
the start of the turn to the first audible sample:

| Turn | `llm_ttft` | `synth1` | **`ttfa`** | audio spoken |
| --- | --- | --- | --- | --- |
| "Hola Kimmi, qué tal estás?" | 297 ms | 219 ms | **593 ms** | 1.0 s |
| "Cuánto es diecisiete por veintitrés?" | 186 ms | 202 ms | **468 ms** | 1.4 s |
| "Explícame qué es una GPU" | 202 ms | 343 ms | **750 ms** | 9.3 s |

In the long turn, 9.3 s of audio were spoken in 9.31 s of wall clock: synthesis never fell
behind and there were no gaps between chunks, which was the goal of the two-stage pipeline.

Cost removed, measured on this machine, **per sentence** on the previous path:
opening `sd.OutputStream` 63 ms + opening the barge-in mic 15 ms + `TTS_DEVICE_WARMUP_MS` 80 ms +
`KOKORO_LEAD_IN_MS` 280 ms = **438 ms fixed**, plus CPU synthesis.

Kokoro, same sentence, same machine (RTX 3060 Ti):

| | short chunk | long chunk |
| --- | --- | --- |
| CPU | 516 ms (RTF 0.31) | 906 ms (RTF 0.29) |
| CUDA | 110 ms (RTF 0.067) | 203 ms (RTF 0.064) |

#### Findings that change future decisions

- **`onnxruntime-gpu` stays at 1.22.0, not 1.28.0.** The 1.28 wheel is built against
  **CUDA 13.0** and fails with `CUDA failure 801` on driver 560.94 (which supports up to CUDA 12.6),
  silently falling back to CPU. 1.22.0 targets CUDA 12.2 and works. Don't bump the version without
  checking `onnxruntime.capi.build_and_package_info.cuda_version` against the installed driver.
- **The risk of `beam_size=1` with `MIN_AVG_LOGPROB` is ruled out.** Measured over 5 sentences:
  `avg_logprob` moves between -0.05 and -0.44, far from the -1.0 threshold. No need to
  loosen it to -1.2.
- **But beam 1 only saves ~40 ms** (390 → 360 ms on `medium`) and in 2 of 5 sentences it degraded
  proper names, including the wake word itself. If `strip_wake_phrase` failures show up,
  going back to beam 5 is cheap. STT is no longer the bottleneck.
- **The RAG is free today** (`rag=0 ms`) because the memory database is empty and the cached
  `count()` cuts before paying for the embedding. It must be measured again with a populated memory.

### Batch 2 — Immediate response (implemented)

> **Status: done.** The text below is the original design; the decisions that changed when
> measuring, and the results, are at the end of the section.

An unconditional filler **worsens** fast turns, because it puts speech ahead of a reply
that was already ready. The design has three layers, each activating only if the previous one didn't
arrive in time:

- **Layer 0 — earcon (~0 ms, language-free).** A short, soft tone as soon as the VAD cuts the
  user's sentence. A pregenerated numpy array, it doesn't go through TTS, has no language and no cost.
- **Layer 1 — prerecorded, conditional filler (~150 ms).** The LLM stream is started on a thread and
  a ~350–450 ms timer is armed. If the first token arrives earlier, nothing happens; otherwise a
  filler is played from the cache ("Mm-hm.", "One sec.", "Let me check."). Key: these clips are
  synthesized **once** at startup or cached in `.kimmi_cache/tts/`. Synthesizing them on the fly
  would cost more than the latency they try to cover.
- **Layer 2 — streaming**, which already exists, plus batch 1's aggressive first-chunk cutting.

The same audio cache solves something else: `WAKE_ACK_PHRASES` and `CLOSING_ACK_PHRASES` are
**fixed, closed** sets, and today `speak_wake_ack()` calls Kokoro live to say
"Sí, Fede?". Pregenerating the ~7 phrases of each set per locale (about 30 clips in total), the wake word
ack becomes instant. The `confirmation_prompt` templates with variable arguments
can't be cached whole, but their fixed prefix can.

Special case: `_run_tools_turn` calls the heavy model **without streaming** (blocking `ollama.chat`)
and only speaks at the end. It is by far the worst latency case, and there the filler must be
explicit ("Checking that now.") and fire without waiting for the timer, because we already know it will take a while.

Depends on: batch 1's audio infrastructure (the `AudioSink` is what plays the clips).

#### What changed when implementing it

- **The filler threshold went from 350–450 ms after the LLM to 1200 ms from the VAD cut.** Batch 1's
  measurements invalidated the original proposal: the first token arrives in 186–297 ms,
  so that timer would never fire. Counting from the start of the turn, and with the current
  830–1100 ms end to end, the filler only appears when something is really slow.
- **The earcon was implemented but left off** (`EARCON_ENABLED = False`).
- **`confirmation_prompt` prefixes are not cached.** Splitting them into a fixed prefix plus a live
  suffix introduces a prosody seam in exchange for almost nothing, and today `ENABLE_TOOLS = False`.
- **The filler prints nothing.** `desktop/bridge.py` ingests raw stdout after `[Kimmi]:` and cuts at
  the first `\n`; `stream_ollama_to_tts` leaves that line open before the first token, so
  any print from the timer thread would freeze the HUD wave for the rest of the reply.
  The filler is recorded only in the `[perf]` line, which comes out when the turn closes.
- **`AudioSink.enqueue` accepts `notify=False`.** Earcon and filler must not count as `ttfa`: that
  metric must keep measuring the first sample of the real reply and stay comparable with
  batch 1.

#### Measured results

Wake word ack ("Sí, Fede?"), same text, two runs:

| | live | cached |
| --- | --- | --- |
| first audio | 218 / 171 ms | **0 / 15 ms** |

The cache is 26 clips (`WAKE_ACK_PHRASES` + `CLOSING_ACK_PHRASES` + `FILLER_PHRASES` + `SPOKEN`).
First run: 5.4 s of synthesis inside `warmup()`. Second: 0 synthesized, 0.0 s, and the
full `warmup()` drops from 6.9 s to 1.3 s.

`ttfa` of the normal chat path against batch 1 — no regression:

| Turn | batch 1 | batch 2 |
| --- | --- | --- |
| "Hola Kimmi, qué tal estás?" | 593 ms | 577 / 547 ms |
| "Cuánto es diecisiete por veintitrés?" | 468 ms | 577 / 500 ms |
| "Explícame qué es una GPU" | 750 ms | 844 / 1140 ms |

The long turn moves because `synth1` follows the length of the first sentence the LLM produces
(343 / 375 / 500 ms), not because of the audio layer: in the cached ack the sink adds 0–16 ms over
`synth1`, which is all the deque's `(samples, notify)` tuple costs.

With `FILLER_AFTER_MS = 0` forced, the filler plays before the voice (`filler=0`, `ttfa=781`) and the
`[Kimmi]:` line comes out whole and unbroken, which was the feared regression. With audio already queued, the
`has_emitted_audio / pending_seconds` guard suppresses it.

Earcon (90 ms, peak 0.12, edges exactly at 0): wake word score **0.0009** against a threshold
of 0.5, and 0 of 2 chunks flagged as speech by the barge-in VAD, which also requires 400 ms in a row.
It triggers neither.

### Batch 3 — Internationalization (implemented)

> **Status: done.** English is the default (`KIMMI_LANG`, fallback `en`). Spanish is enabled with
> `KIMMI_LANG=es`. Everything spoken and the regexes live in `engine/locale_config.py` and are read per
> call via `current_locale()` / `set_locale()` (ready for batch 4).

Original design (summary): a frozen `Locale` per language, a single English system prompt with
`Always reply in {language_name}.`, tool schemas fixed in English, neutral stdout markers
shared by both bridges, and a clip cache per locale.

#### Decisions when implementing

- **Markers renamed, not JSON.** Same `[Tag]:` format. Desktop and backend updated together.
  `[Kimmi]:` was not touched (HUD streaming contract).
- **Tool schemas and `_CLASSIFY_SYSTEM` fixed in English** (not locale). The
  `confirmation_prompt` templates do go into the locale because they are spoken.
- **`nomic-embed-text` stays.** Empty memory; migrating to `bge-m3` is still free.
- **English voice: `af_heart` @ 1.0.** Compared with `af_bella`, `af_nicole` and `af_sarah` on the same
  sentence: nicole drags (~13 s vs ~9 s); heart/sarah/bella are close. Heart was chosen.
  `1.05` shortens little and sounds tenser; it stays at `1.0`. Spanish stays on `ef_dora` @ 1.2.
- **LLM: `qwen2.5:3b` stays.** Against `llama3.2:3b` in English: mean ttft 240 vs 312 ms, and
  qwen is shorter (better for voice). llama sounds good but doesn't justify the cost.
- **Anti-CJK guard in the system prompt.** Without it, qwen2.5:3b slips in CJK digits ~1 in 12
  English replies when asked to write numbers in words.

#### Measured results

Coverage (13 closings + 5 non-closings, strip_wake, yes/no, rag_skip, confirm) in both languages:
**all OK.** Bridges: 21/21 desktop and 21/21 backend; the old Spanish markers no longer match.

STT, sentence synthesized with Kokoro and re-transcribed with Whisper `medium` beam 1:

| Language | with `stt_initial_prompt` | without prompt |
| --- | --- | --- |
| en | "Kimmi" in 4/4, `avg_logprob` -0.06..-0.14 | "Kimmy" in 4/4 |
| es | "Kimmi" in 3/3 | "Kimi" in 1/3 |

The English bias prompt is critical: without it `strip_wake_phrase` stops working.

Chat path `ttfa` (injected text, no mic) against batch 2:

| Turn | batch 2 (es) | batch 3 en | batch 3 es |
| --- | --- | --- | --- |
| short greeting | 577 / 547 ms | 875 ms | 702 ms |
| short arithmetic | 577 / 500 ms | 641 ms | 719 ms |
| GPU explanation | 844 / 1140 ms | 2063 ms (`synth1=1483`) | 1782 ms (`synth1=938`, `filler=1203`) |

The short turns move with `synth1` (English at 1.0 is slower per chunk than Spanish at
1.2, and the LLM's first sentence isn't the same on every run). The cached ack stays at
`ttfa=0`. Caches: 27 clips per locale in separate directories; the second run synthesizes 0.

#### Findings after batch 3 (resolved or carried over)

- `set_locale()` + background clip priming: resolved in batch 4.
- qwen2.5:3b still fails short arithmetic ("thirty-four eleven" for 391) in both languages: it's
  not an i18n problem, but it's best not to trust it for exact numbers without the calc tool.
- The model still sometimes slips into "How can I assist you today?" despite the explicit ban.

### Batch 4 — Language switch (implemented)

> **Status: done.** Within the same session, without restarting: explicit command (main path) and
> `detect_language` only when the active locale's STT has already failed. Autodetection on the happy
> path = batch 5.

Three layers, fastest to slowest:

1. **Explicit command (~0 ms)**: `match_language_switch()` on the transcript before the LLM —
   `"speak spanish"`, `"in english"`, `"habla en inglés"`, `"cambia a español"`, etc.
   `apply_locale_switch` + prerecorded phrase in the **new** language (`language_switched`). If it
   was already in that language: `language_already`. A request attached in the same turn is ignored (the
   STT ran with the old language).
2. **Quality fallback**: `transcribe_with_locale_fallback` — if the STT fails, it runs
   `detect_language` (threshold 0.75), switches locale and re-transcribes. Not used in confirmations.
3. **Never** `language=None` on the happy path.

The new locale's clips are primed on a daemon thread when switching; the ack falls back to
live synthesis if they aren't ready yet. Marker `  [Locale]:` → `processing` in both bridges.

#### Measured results

- Command table: 25/25 (18 positive + 7 negative).
- `en → es` with `"speak Spanish"`: ack `"Vale, hablamos en español."`, voice `ef_dora`; next
  chat in Spanish (`ttfa=780`).
- Already in `es` + `"habla en español"`: `language_already`, no flip.
- `es → en` with `"speak English"`: ack in English, voice `af_heart`.
- Happy path without a switch: **no** `lang_detect` / `lang_switch` in `[perf]` (`ttfa=969`).
- Forced fallback (failing STT + Spanish audio): `lang_switch=es`, correct transcript
  (`"Hola Kimmi, qué hora es..."`). `lang_detect` ~2 s on that long audio; only paid when
  the turn was already going badly.
- Clip cache: 29 clips per locale; after the first switch, the background priming leaves 0
  resyntheses when switching back.

### Batch 5 — Language autodetection (implemented)

> **Status: done.** `detect_language` on the happy path with Whisper **`tiny`** (a model separate
> from the `medium` STT); switch only with strong evidence + hysteresis. **Silent** auto-switch
> (no `language_switched`); the spoken ack is kept for the explicit command. Flag
> `LANG_AUTO_DETECT_ENABLED` to turn it off without reverting.

**Approach A — conservative.** The language is detected on (almost) every turn, but the switch
only happens with strong evidence. Batch 4's explicit command **still wins**
if it appears: it is cheaper and has no false positives.

#### Flow

```mermaid
flowchart TD
    Audio["turn audio"] --> Detect["detect_language tiny"]
    Detect --> Policy{"auto policy"}
    Policy -->|"switch"| Apply["apply_locale_switch auto"]
    Policy -->|"no"| Keep["current locale"]
    Apply --> STT["transcribe_audio"]
    Keep --> STT
    STT --> Ok{"ok?"}
    Ok -->|"yes"| Out["transcript"]
    Ok -->|"no"| Fallback["batch 4 fallback without re-detecting"]
    Fallback -->|"other language p>=0.75"| ApplyFB["apply_locale_switch stt-fallback"]
    ApplyFB --> Restt["re-STT"]
    Fallback -->|"no"| Fail["ok=False"]
```

#### Switch policy (constants in `assistant.py`)

1. `LANG_AUTO_MIN_PROB = 0.80` and audio ≥ `LANG_AUTO_MIN_AUDIO_SEC = 1.5`.
2. Hysteresis: **2** turns in a row in the other language, **or** one turn ≥ 2.5 s with
   `LANG_AUTO_INSTANT_PROB = 0.90`.
3. Short filler words neither increase nor reset the other language's streak.
4. Batch 4 fallback (`LANG_DETECT_MIN_PROB = 0.75`) **skips** the hysteresis; it reuses the
   turn's detect (no second encode).
5. `medium.detect_language` cost ~2 s because of the encoder padding → dedicated `tiny` detector.

Confirmations (`_confirm_action`) still use `transcribe_audio` directly: no detect or flip.

#### Measured results (Kokoro audio, GPU)

| Case | Result |
| --- | --- |
| Filler word `vale` ~0.5 s in an `en` session | locale stays `en`; streak 0 |
| 2 ES sentences ≥ 1.5 s | switch on the 2nd turn (`lang_switch=es`, reason=auto); chat in ES |
| 1 long ES sentence ≥ 2.5 s, high p | immediate switch (auto) |
| `"speak Spanish"` | spoken ack; clears the hysteresis |
| EN happy path | `lang_detect` ~140–170 ms; no `lang_switch`; chat `ttfa` ~950 ms |
| STT fails + audio in the other language | `stt-fallback` without waiting for the hysteresis |

Note: the roadmap estimated 20–40 ms; with `tiny` on this hardware it's ~150 ms. Using `medium`
to detect would bring back ~2 s/turn and break the `ttfa` budget.

#### Out of scope

- **Code-switching within a sentence**: still "one turn, one language".
- Autodetection with `language=None` in the happy-path STT: still forbidden.
- More than two languages: this batch only arbitrates `en` ↔ `es`.

Depends on: batch 4 (command + fallback + multilingual STT) and batch 3's locale holder.

---

## 9. Open questions

- **Multilingual embeddings.** Closed in batch 3: we stay with `nomic-embed-text`. Review
  whether cross-lingual RAG hurts once there are real memories; migrating to `bge-m3` is still
  free while `memory/` is empty.
- **LLM for English.** Closed in batch 3: `qwen2.5:3b` beats `llama3.2:3b` on ttft and brevity.
- **English voice.** Closed in batch 3: `af_heart` @ 1.0.
- **`large-v3-turbo`.** Pending a measurement against `medium` with beam 1.
- **Code-switching** within one sentence (mixing English and Spanish). Multilingual Whisper
  tolerates it, but the TTS doesn't: `lang` is a per-call parameter. Batch 5 leaves it out of scope
  on purpose: "one turn, one language" still holds.
- **3B arithmetic.** qwen2.5:3b makes up short products in both languages; the `calc` tool
  (off today) is the real remedy, not the prompt.

---

## 10. How to measure

Main metric: **TTFA**, from the return of `record_user_audio_vad` (end of speech) to the
first non-silent block delivered by the audio callback.

Fixed battery of 5 cases, to compare between batches:

1. Short chat ("qué hora es" / "how are you").
2. Short chat with a memory hit (triggers the RAG).
3. Long multi-sentence reply (measures the gaps between sentences and how far ahead synthesis runs).
4. Barge-in halfway through a reply.
5. Follow-up turn within an active session (measures the post-TTS dead time).

Report each case's `[perf]` line, before and after. Any batch that doesn't move these
numbers didn't meet its goal.
