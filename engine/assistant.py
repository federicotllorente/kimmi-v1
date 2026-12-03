import os
import io
import json
import random
import re
import subprocess
import sys
import time
import wave
import threading
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyaudio
import torch
from openwakeword.model import Model
from faster_whisper import WhisperModel

import device
import llm
import perf
from llm import config as llm_config
from audio_out import (
    DEFAULT_SAMPLE_RATE,
    AudioSink,
    BargeInMonitor,
    SpeechPipeline,
    linear_resample,
)
from clip_cache import ClipCache, make_signature
from device_audio import DeviceAudioLink, RoutedSink, routed_mic
from locale_config import (
    LOCALES,
    Locale,
    current_locale,
    match_language_switch,
    match_llm_command,
    set_locale,
)
from partial_stt import PartialSttWorker
from mqtt_bus import bus as mqtt_bus
from jobs import JobManager, peek_announcement_count, pop_announcement
import jobs as jobs_mod
from tools.app_allowlist import list_allowed_app_ids
from tools.intent import (
    INTENT_CONFIDENCE_THRESHOLD,
    classify_intent,
    confirmation_prompt,
    history_expects_tool_followup,
    looks_like_small_talk,
    parse_yes_no,
    previous_user_fact,
    should_force_memory_save,
    tool_needs_confirmation,
)
from tools.registry import build_system_prompt, build_tools, format_memory_block, tools_for_intent
from tools.tool_calls import request_tool_call
from tools.memory import memory_db
from tools.soft_memory import (
    mark_memory_written_this_turn,
    reset_memory_written_this_turn,
    schedule_soft_memory,
)

# The reply is streamed to stdout token by token. On a Windows console that is
# cp1252 by default, a single curly quote or dash from the model raises
# UnicodeEncodeError and kills the turn. The bridges already set
# PYTHONIOENCODING, so this only covers running the engine straight from a shell.
for _stream in (sys.stdout, sys.stderr):
    reconfigure = getattr(_stream, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(encoding="utf-8", errors="replace")

# --- PARAMETERS ---
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000
# Silero VAD needs specific chunk sizes at 16kHz (512, 1024 or 1536 samples)
VAD_CHUNK = 512  # ~32 ms per chunk
OWW_CHUNK = 1280  # ~80 ms per chunk for openWakeWord

WAKE_WORD_THRESHOLD = 0.5
# After TTS / end of turn, ignore the wake word (speaker echo in the mic).
# Only applies to the wake word detector, not to listening within a session.
WAKE_COOLDOWN_SEC = 1.25
# Short pause before recording again in an active session (residual echo).
# Barge-in already covers talking over Kimmi, so nothing longer is needed.
MIC_SETTLE_SEC = 0.25
# Pre-roll while waiting for the wake word (attached command: "Hey Kimmi, …").
WAKE_RING_BUFFER_SEC = 2.0
# Post-wake window to decide whether the user keeps talking (no TTS ack).
WAKE_FOLLOW_SPEECH_SEC = 0.5
# Last N seconds of the ring buffer to inspect with the VAD.
WAKE_TAIL_SPEECH_SEC = 0.7
# After replying, keep listening without the wake word until a closing or silence.
CONVERSATION_MODE = True
# Seconds of silence (no speech) that close the session on follow-up turns.
CONVERSATION_FOLLOWUP_TIMEOUT_SEC = 8.0
SILENCE_LIMIT_SEC = 1.0  # A bit more margin so a sentence isn't cut in half
MAX_RECORD_SEC = 15.0  # Maximum recording time, for safety
# Keep a little audio from before speech is detected (avoids cutting the first syllable)
VAD_PRE_ROLL_SEC = 0.3

HISTORY_MAX_TURNS = 6  # user/assistant pairs ≈ 12 messages
MIN_TRANSCRIPT_CHARS = 3
MAX_NO_SPEECH_PROB = 0.6
# Reject very uncertain segments (more negative avg_logprob = worse)
MIN_AVG_LOGPROB = -1.0
TOOL_RESULT_MAX_CHARS = 500

# Sandbox: the assistant can only read/write files inside this directory
ALLOWED_DATA_ROOT = os.path.realpath("./")

# Cursor SDK (local one-shot). Requires: pip install cursor-sdk and CURSOR_API_KEY in the environment.
CURSOR_WORKSPACE = os.path.realpath("./")
CURSOR_MODEL = "composer-2.5"

PIPER_EXE = "proj-env/Scripts/piper" if device.IS_WINDOWS else "proj-env/bin/piper"

# TTS: "kokoro" or "piper" — change this variable to try one or the other.
# The voice, speed and language come from the active locale.
TTS_ENGINE = "kokoro"
KOKORO_MODEL = "kokoro/kokoro-v1_0.onnx"
KOKORO_VOICES = "kokoro/voices-v1_0.bin"
# Fade-in only on the turn's first chunk. The output stream is never
# closed, so neither a lead-in nor a device warmup is needed anymore.
KOKORO_FADE_IN_MS = 50

# Earcon: a short tone as soon as the VAD cuts the sentence, to confirm "I
# heard you" at ~0 ms. It doesn't go through TTS, so it has no language or cost.
EARCON_ENABLED = False
EARCON_FREQ_HZ = 880.0
EARCON_MS = 90
EARCON_GAIN = 0.12

# Barge-in: listen to the user while Kimmi speaks.
# If they interrupt: cut the TTS with a short fade-out and capture their sentence.
BARGE_IN_ENABLED = True
BARGE_IN_GRACE_MS = 400  # don't detect at the start (echo / speaker start-up)
BARGE_IN_MIN_SPEECH_MS = 400  # sustained speech to confirm an interruption
BARGE_IN_VAD_THRESHOLD = 0.72  # higher than the capture VAD (TTS echo)
BARGE_IN_MIN_RMS = 0.025
BARGE_IN_FADE_OUT_MS = 180  # cut the audio with a fade, not abruptly
BARGE_IN_CAPTURE_SILENCE_SEC = 0.85  # end of the user's sentence after cutting the TTS

# User's name for the wake word acknowledgement.
USER_NAME = "Fede"

def _env_flag(name: str, default: bool = False) -> bool:
    raw = (os.environ.get(name) or "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


# Feature flags
ENABLE_INTENT_ROUTER = True  # Classify the intent before replying (adds latency)
ENABLE_TOOLS = True  # Function calling / local actions (web_search, jobs, …)
ENABLE_DEMO_JOBS = True  # run_demo_long_job for Phase B validation
# Rolling Whisper (tiny) while the user speaks. Final medium STT is unchanged.
ENABLE_PARTIAL_STT = _env_flag("KIMMI_PARTIAL_STT", False)
PARTIAL_STT_INTERVAL_MS = 800
PARTIAL_STT_MIN_AUDIO_SEC = 0.8
# Kimmi's voice on the ESP32 touch device (device_audio.py): while the device is
# connected its speaker is used, otherwise the PC's. KIMMI_DEVICE_AUDIO=0 turns
# the TCP server off.
DEVICE_AUDIO_ENABLED = _env_flag("KIMMI_DEVICE_AUDIO", True)
DEVICE_AUDIO_PORT = int(os.environ.get("KIMMI_DEVICE_AUDIO_PORT") or 8765)

# Spoken filler when the turn runs late. The threshold is measured from the
# VAD cut, not from the LLM: a normal turn starts playing between 830
# and 1100 ms today, so at 1200 ms the filler only appears when something is slow.
# The phrases are in the locale.
FILLER_ENABLED = True
FILLER_AFTER_MS = 1200

# Models per role, the active provider and generation options live in
# llm/config.py. Roles are read per call: the provider can switch mid-session.
model_for = llm_config.model_for
LLM_CHAT_OPTIONS = llm_config.LLM_CHAT_OPTIONS

# STT: measured with tests/eval_stt.py (16 Kokoro phrases, ES + EN):
#   medium: WER 9.5%,  215 ms, 1747 MB VRAM
#   small:  WER 11.0%, 103 ms,  583 MB VRAM
# small frees ~1.1 GB next to the 7B on an 8 GB GPU. Re-check with your own
# recordings in tests/audio/ before trusting it for real speech.
# WHISPER_MODEL_SIZE = "tiny"
# WHISPER_MODEL_SIZE = "medium"
WHISPER_MODEL_SIZE = "small"
# beam 1: with temperature 0.0, beam search barely changes the result and
# costs a lot of latency. best_of only applies with sampling, so it's 1.

WHISPER_BEAM_SIZE = 1
# Only used when STT with the active locale already failed (batch 4 fallback).
# Bypasses auto-detect hysteresis: the turn was already going to fail.
LANG_DETECT_MIN_PROB = 0.75

# Batch 5: conservative auto language detection on the happy path.
# A separate tiny Whisper runs detect_language in ~15 ms; medium would cost ~2 s
# (full 30 s encoder pass) and would erase the latency work from batch 1.
LANG_AUTO_DETECT_ENABLED = True
LANG_DETECT_MODEL_SIZE = "tiny"
LANG_AUTO_MIN_PROB = 0.80
LANG_AUTO_MIN_AUDIO_SEC = 1.5
LANG_AUTO_INSTANT_AUDIO_SEC = 2.5
LANG_AUTO_INSTANT_PROB = 0.90
LANG_AUTO_HYSTERESIS = 2

_stt_prompt_cache: Dict[str, str] = {}


def stt_initial_prompt(loc: Locale) -> str:
    """Bias prompt for Whisper, with the user name and app list filled in.

    Cached per language: the app list is a join over the allowlist and this runs
    on every transcription.
    """
    cached = _stt_prompt_cache.get(loc.code)
    if cached is None:
        cached = loc.stt_initial_prompt.format(
            name=USER_NAME,
            apps=", ".join(list_allowed_app_ids()),
        )
        _stt_prompt_cache[loc.code] = cached
    return cached


# --- TTS (loads only the chosen engine) ---
TTS_ENGINE = TTS_ENGINE.strip().lower()
if TTS_ENGINE not in ("kokoro", "piper"):
    raise ValueError(f"Invalid TTS_ENGINE: {TTS_ENGINE!r}. Use 'kokoro' or 'piper'.")

def _load_kokoro():
    """Load Kokoro preferring CUDA.

    kokoro-onnx hardcodes CPUExecutionProvider and its GPU branch checks
    find_spec("onnxruntime-gpu"), which can never match because the module is
    named onnxruntime. Building the session here is the only way to get CUDA
    while keeping CPU as a fallback inside the same provider list.
    torch is imported above, so its CUDA/cuDNN DLLs are already in the process.
    """
    from kokoro_onnx import Kokoro

    print(f"Loading Kokoro TTS ({current_locale().tts_voice})...")
    if not (os.path.isfile(KOKORO_MODEL) and os.path.isfile(KOKORO_VOICES)):
        raise FileNotFoundError(
            f"Kokoro model files missing: {KOKORO_MODEL} and {KOKORO_VOICES} "
            "(see 'Modelos de voz Kokoro' in engine/README.md)."
        )
    try:
        import onnxruntime as ort

        options = ort.SessionOptions()
        # Errors only: the CUDA EP is chatty at load and the bridges parse stdout.
        options.log_severity_level = 3
        session = ort.InferenceSession(
            KOKORO_MODEL,
            sess_options=options,
            providers=device.tts_providers(),
        )
        engine = Kokoro.from_session(session, KOKORO_VOICES)
        providers = session.get_providers()
        print(f"  Kokoro providers: {providers}")
        if providers == ["CPUExecutionProvider"] and device.cuda_available():
            print("  Kokoro running on CPU: synthesis will be ~4x slower.")
        return engine
    except Exception as exc:  # noqa: BLE001
        print(f"  Kokoro GPU unavailable ({exc}); falling back to CPU.")
        return Kokoro(KOKORO_MODEL, KOKORO_VOICES)


kokoro = None
if TTS_ENGINE == "kokoro":
    kokoro = _load_kokoro()
else:
    print(f"Using Piper TTS ({current_locale().piper_model})...")

# --- TOOLS (FUNCTION CALLING) ---
jobs_mod.job_manager = JobManager(ALLOWED_DATA_ROOT)
tools_schema, available_tools = build_tools(
    allowed_root=ALLOWED_DATA_ROOT,
    cursor_workspace=CURSOR_WORKSPACE,
    cursor_model=CURSOR_MODEL,
    cursor_api_key=os.environ.get("CURSOR_API_KEY"),
    enable_demo_jobs=ENABLE_DEMO_JOBS,
)

# --- INICIALIZACIÓN DE COMPONENTES ---
print("Loading wake word model...")
# English phonetics, so these work in both languages; nothing to retrain.
WAKEWORD_MODELS = [
    "oww/kee_me.onnx",       # "Kimmi"
    "oww/ghee_me.onnx",       # "Kimmi" (closer to the Spanish pronunciation)
    "oww/hey_kee_me.onnx",   # "Hey Kimmi"
    "oww/okay_kee_me.onnx",  # "OK Kimmi"
    "oww/eigh_ghee_me.onnx", # "Ey Kimmi" (closer to the Spanish pronunciation)
]
# A checkout can lack a model (e.g. one that was never committed): load the rest
# instead of failing at boot, and say which one is missing.
_wakeword_present = [p for p in WAKEWORD_MODELS if os.path.isfile(p)]
for _missing in sorted(set(WAKEWORD_MODELS) - set(_wakeword_present)):
    print(f"  [Wake]: {_missing} not found; skipping it.")
if not _wakeword_present:
    raise FileNotFoundError("No wake word models found in oww/.")


def _ensure_oww_feature_models() -> None:
    """Download openWakeWord's shared feature models once per venv.

    The pip package ships without melspectrogram/embedding models; every new
    venv (a second machine, a rebuilt env) needs them before Model() loads.
    """
    import openwakeword
    from openwakeword.utils import download_file

    target = os.path.join(os.path.dirname(openwakeword.__file__), "resources", "models")
    os.makedirs(target, exist_ok=True)
    for feature in openwakeword.FEATURE_MODELS.values():
        url = feature["download_url"].replace(".tflite", ".onnx")
        if not os.path.isfile(os.path.join(target, url.rsplit("/", 1)[-1])):
            print(f"  [Wake]: downloading {url.rsplit('/', 1)[-1]} (first run in this venv)...")
            download_file(url, target)


_ensure_oww_feature_models()
oww_model = Model(
    wakeword_models=_wakeword_present,
    inference_framework="onnx",
)

print("Loading Silero VAD...")
vad_model, _ = torch.hub.load(
    repo_or_dir="snakers4/silero-vad",
    model="silero_vad",
    force_reload=False,
    onnx=False,
)
# Second instance for the barge-in thread. Silero is stateful, so sharing one
# model between the capture loop and the monitor thread would corrupt it.
barge_vad_model, _ = torch.hub.load(
    repo_or_dir="snakers4/silero-vad",
    model="silero_vad",
    force_reload=False,
    onnx=False,
)

print("Loading Faster-Whisper (STT)...")
STT_DEVICE, STT_COMPUTE_TYPE = device.stt_device()
print(
    f"  Whisper model: {WHISPER_MODEL_SIZE} (beam={WHISPER_BEAM_SIZE}, "
    f"{STT_DEVICE}/{STT_COMPUTE_TYPE})"
)
whisper_model = WhisperModel(
    WHISPER_MODEL_SIZE,
    device=STT_DEVICE,
    compute_type=STT_COMPUTE_TYPE,
)
print(f"Loading Whisper language detector ({LANG_DETECT_MODEL_SIZE})...")
lang_detect_model = WhisperModel(
    LANG_DETECT_MODEL_SIZE,
    device=STT_DEVICE,
    compute_type=STT_COMPUTE_TYPE,
)
# Shared with PartialSttWorker so rolling STT never races detect_language.
_partial_stt_lock = threading.Lock()
_last_partial_stt_stats: Optional[Dict[str, float]] = None

audio = pyaudio.PyAudio()

# Monotonic timestamp until which wake words are ignored (TTS anti-echo).
_wake_ignore_until = 0.0

_system_prompt_cache: Dict[str, str] = {}


def system_prompt(loc: Locale) -> str:
    """System prompt for the active language.

    Cached per language so the LLM prefix stays byte-identical between turns and
    Ollama can reuse its KV cache instead of re-prefilling the whole prompt.
    """
    cached = _system_prompt_cache.get(loc.code)
    if cached is None:
        cached = build_system_prompt(ALLOWED_DATA_ROOT, loc.language_name)
        _system_prompt_cache[loc.code] = cached
    return cached


def suppress_wake_word(seconds: float = WAKE_COOLDOWN_SEC) -> None:
    """Block wake word detection for N seconds."""
    global _wake_ignore_until
    _wake_ignore_until = max(_wake_ignore_until, time.monotonic() + seconds)


def wake_word_suppressed() -> bool:
    return time.monotonic() < _wake_ignore_until


def flush_mic_stream(stream, max_chunks: int = 25) -> None:
    """Drain audio queued in the mic (residual TTS echo)."""
    for _ in range(max_chunks):
        try:
            available = stream.get_read_available()
        except Exception:
            break
        if available < OWW_CHUNK:
            break
        stream.read(OWW_CHUNK, exception_on_overflow=False)


def reset_wake_word_model() -> None:
    """Limpia buffers internos de openWakeWord tras un turno/TTS."""
    try:
        buf = getattr(oww_model, "prediction_buffer", None)
        if isinstance(buf, dict):
            for key in list(buf.keys()):
                buf[key] = []
    except Exception:
        pass


def _iter_vad_chunks(audio_bytes: bytes):
    """Split mono int16 PCM into chunks of the size Silero VAD expects."""
    step = VAD_CHUNK * 2  # int16 → 2 bytes/muestra
    for i in range(0, len(audio_bytes) - step + 1, step):
        yield audio_bytes[i : i + step]


def _vad_has_speech(audio_bytes: bytes, threshold: float = 0.5) -> bool:
    """True if any chunk of the audio exceeds the VAD threshold."""
    if not audio_bytes or len(audio_bytes) < VAD_CHUNK * 2:
        return False
    vad_model.reset_states()
    for chunk in _iter_vad_chunks(audio_bytes):
        audio_int16 = np.frombuffer(chunk, dtype=np.int16)
        audio_float32 = audio_int16.astype(np.float32) / 32768.0
        speech_prob = float(vad_model(torch.from_numpy(audio_float32), RATE).item())
        if speech_prob > threshold:
            return True
    return False


def _audio_tail(audio_bytes: bytes, seconds: float) -> bytes:
    """Últimos N segundos de PCM int16 mono."""
    max_bytes = int(seconds * RATE) * 2
    if max_bytes <= 0 or len(audio_bytes) <= max_bytes:
        return audio_bytes
    # Alinear a muestra (2 bytes).
    max_bytes -= max_bytes % 2
    return audio_bytes[-max_bytes:]


def speech_continues_after_wake(
    seed_bytes: bytes,
    stream,
) -> Tuple[bool, bytes]:
    """Decide whether a command is attached after the wake word.

    1) VAD over the last WAKE_TAIL_SPEECH_SEC of the ring buffer.
    2) Always reads WAKE_FOLLOW_SPEECH_SEC from the mic (accumulated bytes).
    3) continues if there is speech in the peek (reliable); if the peek is
       silence, the tail alone is not used (the wake word lives there and
       would give false positives).

    Returns (continues, peeked_bytes).
    """
    tail = _audio_tail(seed_bytes, WAKE_TAIL_SPEECH_SEC)
    tail_speech = _vad_has_speech(tail, threshold=0.5)

    peek_chunks = max(1, int(WAKE_FOLLOW_SPEECH_SEC / (VAD_CHUNK / RATE)))
    peeked_parts: List[bytes] = []
    vad_model.reset_states()
    peek_speech = False
    for _ in range(peek_chunks):
        data = stream.read(VAD_CHUNK, exception_on_overflow=False)
        peeked_parts.append(data)
        audio_int16 = np.frombuffer(data, dtype=np.int16)
        audio_float32 = audio_int16.astype(np.float32) / 32768.0
        speech_prob = float(vad_model(torch.from_numpy(audio_float32), RATE).item())
        if speech_prob > 0.5:
            peek_speech = True

    peeked = b"".join(peeked_parts)
    # The peek decides the ack. The tail is logged for diagnostics.
    if peek_speech:
        continues = True
    elif tail_speech:
        # Speech in the buffer but silence right after the trigger → wake only.
        print("  [Wake]: speech in buffer, silence after trigger -> ack")
        continues = False
    else:
        continues = False
    return continues, peeked


def strip_wake_phrase(text: str) -> str:
    """Remove 'Hey Kimmi' (and variants) from the start of the transcript."""
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    stripped = current_locale().wake_phrase_re.sub("", cleaned, count=1).strip()
    stripped = re.sub(r"^[,.\s]+", "", stripped).strip()
    return stripped


def _apply_seed_audio_to_recording(
    seed_audio: bytes,
    frames: List[bytes],
    pre_roll: deque,
) -> Tuple[bool, int]:
    """Feed earlier audio into the VAD recording state.

    Returns (has_spoken, silent_chunks at the end of the seed).
    """
    has_spoken = False
    silent_chunks = 0
    if not seed_audio:
        return has_spoken, silent_chunks

    vad_model.reset_states()
    for data in _iter_vad_chunks(seed_audio):
        audio_int16 = np.frombuffer(data, dtype=np.int16)
        audio_float32 = audio_int16.astype(np.float32) / 32768.0
        speech_prob = float(vad_model(torch.from_numpy(audio_float32), RATE).item())
        if speech_prob > 0.5:
            if not has_spoken:
                has_spoken = True
                frames.extend(pre_roll)
                pre_roll.clear()
            frames.append(data)
            silent_chunks = 0
        else:
            if has_spoken:
                frames.append(data)
                silent_chunks += 1
            else:
                pre_roll.append(data)
    return has_spoken, silent_chunks


# --- AUDIO PLAYBACK AND SYNTHESIS ---
def _apply_fade_in(waveform: np.ndarray, sample_rate: int, fade_ms: int) -> np.ndarray:
    """Linear fade-in at the start of the turn's first chunk."""
    if fade_ms <= 0 or waveform.size == 0:
        return waveform
    n = min(len(waveform), int(sample_rate * (fade_ms / 1000.0)))
    if n <= 1:
        return waveform
    out = waveform.copy()
    out[:n] *= np.linspace(0.0, 1.0, n, dtype=np.float32)
    return out


def _mic_chunk_is_user_speech(
    audio_bytes: bytes,
    vad_threshold: float = BARGE_IN_VAD_THRESHOLD,
    min_rms: float = BARGE_IN_MIN_RMS,
) -> bool:
    """Anti-echo heuristic: high VAD + enough energy.

    Runs on the barge-in thread, so it uses its own Silero instance.
    """
    audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)
    audio_float32 = audio_int16.astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(np.square(audio_float32)))) if audio_float32.size else 0.0
    if rms < min_rms:
        return False
    tensor_chunk = torch.from_numpy(audio_float32)
    try:
        speech_prob = float(barge_vad_model(tensor_chunk, RATE).item())
    except Exception:
        return False
    return speech_prob >= vad_threshold


def _open_barge_in_stream():
    """Dedicated input stream for the barge-in monitor thread."""
    return routed_mic(
        audio.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=RATE,
            input=True,
            frames_per_buffer=VAD_CHUNK,
        ),
        _device_link,
    )


# The ESP32 touch device: its speaker and microphone are used while it is
# connected, the PC's otherwise (see device_audio.py)
_device_link = DeviceAudioLink(port=DEVICE_AUDIO_PORT) if DEVICE_AUDIO_ENABLED else None
_local_sink = AudioSink(
    sample_rate=DEFAULT_SAMPLE_RATE,
    on_first_audio=lambda: perf.mark("ttfa"),
)
# Same interface as AudioSink: plays on the ESP32 when it is connected, on the
# PC speakers when not
audio_sink = RoutedSink(
    _local_sink,
    _device_link,
    on_first_audio=lambda: perf.mark("ttfa"),
)


def _build_earcon(sample_rate: int) -> np.ndarray:
    """Sine under a raised-cosine envelope, so it fades in and out clickless."""
    n = int(sample_rate * (EARCON_MS / 1000.0))
    if n <= 1:
        return np.zeros(0, dtype=np.float32)
    ramp = np.arange(n, dtype=np.float32)
    tone = np.sin(2.0 * np.pi * EARCON_FREQ_HZ * ramp / sample_rate)
    envelope = 0.5 - 0.5 * np.cos(2.0 * np.pi * ramp / (n - 1))
    return (tone * envelope * EARCON_GAIN).astype(np.float32)


EARCON = _build_earcon(DEFAULT_SAMPLE_RATE)


def play_earcon() -> None:
    """Instant acknowledgement when the VAD cuts, even before transcribing.

    notify=False: it isn't the reply, so it must not count as ttfa.
    """
    if not EARCON_ENABLED or EARCON.size == 0:
        return
    audio_sink.enqueue(EARCON, notify=False)
    perf.mark("earcon")

barge_in_monitor = BargeInMonitor(
    open_stream=_open_barge_in_stream,
    is_user_speech=_mic_chunk_is_user_speech,
    reset_vad=barge_vad_model.reset_states,
    chunk_frames=VAD_CHUNK,
    chunk_ms=1000.0 * VAD_CHUNK / RATE,
    grace_ms=BARGE_IN_GRACE_MS,
    min_speech_ms=BARGE_IN_MIN_SPEECH_MS,
    capture_silence_sec=BARGE_IN_CAPTURE_SILENCE_SEC,
    max_capture_sec=MAX_RECORD_SEC,
    speech_threshold=BARGE_IN_VAD_THRESHOLD,
    speech_min_rms=BARGE_IN_MIN_RMS,
    # Once the TTS is cut the speaker no longer competes, so relax a bit.
    capture_threshold=0.55,
    capture_min_rms=0.015,
)


def take_barge_in_audio() -> Optional[bytes]:
    """Take the audio captured in the last barge-in (or None)."""
    return barge_in_monitor.take_audio()


def _synthesize_chunk(text: str, is_first: bool) -> Optional[np.ndarray]:
    """Synthesize one chunk at the sink's sample rate. Runs on the TTS thread."""
    if not text or not text.strip():
        return None

    loc = current_locale()
    started = time.monotonic()
    if TTS_ENGINE == "piper":
        waveform, sample_rate = _synthesize_piper(text, loc)
    else:
        samples, sample_rate = kokoro.create(
            text,
            voice=loc.tts_voice,
            speed=loc.tts_speed,
            lang=loc.tts_lang,
        )
        waveform = np.asarray(samples, dtype=np.float32).reshape(-1)

    if waveform is None or waveform.size == 0:
        return None
    if sample_rate != audio_sink.sample_rate:
        waveform = linear_resample(waveform, sample_rate, audio_sink.sample_rate)

    if is_first:
        waveform = _apply_fade_in(waveform, audio_sink.sample_rate, KOKORO_FADE_IN_MS)
        perf.duration("synth1", (time.monotonic() - started) * 1000.0)
    return waveform


def _synthesize_piper(text: str, loc: Locale) -> Tuple[Optional[np.ndarray], int]:
    """Piper fallback engine; kept working but no longer the default path."""
    if loc.piper_model is None:
        print(f"  [TTS Piper]: no Piper voice for {loc.code!r}; use TTS_ENGINE='kokoro'")
        return None, audio_sink.sample_rate

    wav_output = "temp_sentence.wav"
    cmd_piper = [PIPER_EXE, "--model", loc.piper_model, "--output_file", wav_output]
    process = subprocess.Popen(
        cmd_piper,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    process.communicate(input=text)
    if process.returncode != 0 or not os.path.exists(wav_output):
        print(f"  [TTS Piper]: synthesis failed (code={process.returncode})")
        return None, audio_sink.sample_rate

    with wave.open(wav_output, "rb") as wf:
        frames = wf.readframes(wf.getnframes())
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()

    if sampwidth != 2:
        print(f"  [TTS Piper]: unsupported format (sampwidth={sampwidth})")
        return None, framerate

    waveform = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        waveform = waveform.reshape(-1, channels).mean(axis=1)
    return waveform, framerate


speech = SpeechPipeline(
    synthesize=_synthesize_chunk,
    sink=audio_sink,
    monitor=barge_in_monitor,
    fade_out_ms=BARGE_IN_FADE_OUT_MS,
)

CLIP_CACHE_ROOT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), ".kimmi_cache", "tts"
)
_clip_caches: Dict[str, ClipCache] = {}


def clip_cache_for(loc: Locale) -> ClipCache:
    """Clip cache for one language, memoized.

    The signature covers voice, speed and language, so each locale lands in its
    own directory and switching back and forth never resynthesizes anything.
    """
    cache = _clip_caches.get(loc.code)
    if cache is None:
        cache = ClipCache(
            root=CLIP_CACHE_ROOT,
            synthesize=lambda text: _synthesize_chunk(text, True),
            signature=make_signature(
                TTS_ENGINE,
                loc.tts_voice if TTS_ENGINE == "kokoro" else loc.piper_model,
                loc.tts_speed,
                loc.tts_lang,
                audio_sink.sample_rate,
            ),
        )
        _clip_caches[loc.code] = cache
    return cache


def fixed_phrases(loc: Locale) -> List[str]:
    """Everything Kimmi says with fixed text, i.e. what can be cached."""
    phrases = [t.format(name=USER_NAME) for t in loc.wake_ack]
    phrases += list(loc.closing_ack)
    phrases += list(loc.filler)
    phrases.append(loc.filler_tools)
    # Skip templates with placeholders: they are never spoken as-is.
    phrases += [t for t in loc.spoken.values() if "{" not in t]
    return phrases


def _prime_clips_background(loc: Locale) -> None:
    """Warm the clip cache for ``loc`` without blocking the turn."""
    try:
        reused, synthesized = clip_cache_for(loc).prime(fixed_phrases(loc))
        print(
            f"  [Clips]: {reused + synthesized} cached for {loc.code} "
            f"({synthesized} synthesized, background)"
        )
    except Exception as exc:  # noqa: BLE001
        print(f"  [Clips]: background prime failed for {loc.code} ({exc})")


def apply_locale_switch(code: str, reason: str) -> Locale:
    """Swap the active language, log it, and prime clips in the background.

    The switch ack uses ``speak_text``, which falls back to live synthesis if
    the new locale's clips are not ready yet, so we never block ~5 s here.
    """
    old = current_locale().code
    loc = set_locale(code)
    print(f"  [Locale]: switched {old} -> {loc.code} ({reason})")
    reset_auto_lang_state()
    if reason != "already":
        thread = threading.Thread(
            target=_prime_clips_background,
            args=(loc,),
            daemon=True,
            name=f"clip-prime-{loc.code}",
        )
        thread.start()
    return loc


# Evidence for auto language switch (batch 5). Process-local; cleared on switch,
# on agreeing with the active locale, and when a conversation session ends.
_pending_auto_lang: Optional[str] = None
_pending_auto_count: int = 0


def reset_auto_lang_state() -> None:
    """Drop accumulated auto-detect evidence."""
    global _pending_auto_lang, _pending_auto_count
    _pending_auto_lang = None
    _pending_auto_count = 0


def _map_whisper_to_locale(lang: str) -> Optional[str]:
    """Map a Whisper language code onto one of our locale codes, or None."""
    key = (lang or "").strip().lower()
    if not key:
        return None
    for code, locale in LOCALES.items():
        if locale.whisper_language == key or code == key:
            return code
    return None


def maybe_auto_switch(target: Optional[str], prob: float, duration_sec: float) -> bool:
    """Apply conservative auto-switch policy. Returns True if locale changed.

    Short or low-confidence detections neither switch nor touch the streak.
    Matching the active locale clears the streak.
    """
    global _pending_auto_lang, _pending_auto_count

    if not LANG_AUTO_DETECT_ENABLED:
        return False

    current = current_locale().code
    if target is None or target == current:
        reset_auto_lang_state()
        return False

    if duration_sec < LANG_AUTO_MIN_AUDIO_SEC or prob < LANG_AUTO_MIN_PROB:
        return False

    # One long, high-confidence turn is enough.
    if (
        duration_sec >= LANG_AUTO_INSTANT_AUDIO_SEC
        and prob >= LANG_AUTO_INSTANT_PROB
    ):
        apply_locale_switch(target, reason="auto")
        perf.value("lang_switch", target)
        return True

    if target == _pending_auto_lang:
        _pending_auto_count += 1
    else:
        _pending_auto_lang = target
        _pending_auto_count = 1

    print(
        f"  [Locale]: auto pending {target} "
        f"({_pending_auto_count}/{LANG_AUTO_HYSTERESIS}) "
        f"p={prob:.2f} dur={duration_sec:.1f}s"
    )
    if _pending_auto_count >= LANG_AUTO_HYSTERESIS:
        apply_locale_switch(target, reason="auto")
        perf.value("lang_switch", target)
        return True
    return False


# A single filler per turn: if the tools path already played one, chat doesn't repeat it.
_filler_played = threading.Event()


def _enqueue_filler(phrase: str) -> bool:
    """Queue a filler if it is really needed. Prints nothing.

    Deliberately silent: desktop/bridge.py ingests characters after [Kimmi]:
    up to the first newline, and stream_llm_to_tts already left that line
    open. A print from here would freeze the wave for the rest of the reply.

    Only *pending* audio of the current turn is checked: ``has_emitted_audio``
    stays True after previous turns until the next ``begin_turn``, and
    blocking on it left the tools path silent for tens of seconds.
    """
    if not FILLER_ENABLED or _filler_played.is_set():
        return False
    # If there is still playback queued, the filler would land behind the voice.
    if audio_sink.pending_seconds() > 0:
        return False
    clip = clip_cache_for(current_locale()).get(phrase)
    if clip is None:
        # Cold cache / language just switched: synthesize live once.
        try:
            clip = _synthesize_chunk(phrase.strip(), True)
        except Exception:  # noqa: BLE001
            clip = None
        if clip is None or getattr(clip, "size", 0) == 0:
            return False
    _filler_played.set()
    audio_sink.enqueue(clip, notify=False)
    perf.mark("filler")
    return True


def arm_filler() -> Optional[threading.Timer]:
    """Schedule the filler so it only plays if the turn runs late."""
    if not FILLER_ENABLED or _filler_played.is_set():
        return None
    elapsed = perf.elapsed_ms() or 0
    delay = max(0.0, (FILLER_AFTER_MS - elapsed) / 1000.0)
    timer = threading.Timer(
        delay,
        _enqueue_filler,
        args=(random.choice(current_locale().filler),),
    )
    timer.daemon = True
    timer.start()
    return timer


def publish_pipeline(state: str, message: str = "") -> None:
    """Publish HUD pipeline state over MQTT (no-op if bus is down)."""
    try:
        mqtt_bus.publish_state(state, message)
    except Exception as exc:  # noqa: BLE001
        print(f"[MQTT]: publish_state failed ({exc})", flush=True)


def publish_tts(active: bool) -> None:
    try:
        mqtt_bus.publish_tts_active(active)
    except Exception as exc:  # noqa: BLE001
        print(f"[MQTT]: publish_tts_active failed ({exc})", flush=True)


# --- Events for the desktop chat window -------------------------------------
# Number of the current exchange: groups the user message, the intent, the
# tool calls and the reply of one turn in the chat window.
_chat_turn_id = 0

# Tool results can be long (file contents, web pages): the card shows a preview
TOOL_RESULT_PREVIEW_CHARS = 2000


def start_chat_turn(user_text: str) -> None:
    global _chat_turn_id
    _chat_turn_id += 1
    publish_chat("user", user_text)


def publish_chat(role: str, text: str) -> None:
    try:
        mqtt_bus.publish_chat_message(role, text, _chat_turn_id)
    except Exception as exc:  # noqa: BLE001
        print(f"[MQTT]: publish_chat_message failed ({exc})", flush=True)


def publish_intent(intent: str, confidence: Optional[float] = None, reason: str = "") -> None:
    try:
        mqtt_bus.publish_intent(_chat_turn_id, intent, confidence, reason)
    except Exception as exc:  # noqa: BLE001
        print(f"[MQTT]: publish_intent failed ({exc})", flush=True)


def publish_tool(
    call_id: str,
    name: str,
    arguments: Dict[str, Any],
    status: str,
    result: str = "",
    duration_ms: Optional[int] = None,
) -> None:
    try:
        mqtt_bus.publish_tool_call(
            call_id,
            _chat_turn_id,
            name,
            arguments,
            status,
            result[:TOOL_RESULT_PREVIEW_CHARS],
            duration_ms,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[MQTT]: publish_tool_call failed ({exc})", flush=True)


# --- LLM provider over MQTT and the fallback notice (ROADMAP_3 phase C) ------
def publish_llm_state() -> None:
    """kimmi/llm/state (retained): what the desktop tray and chat window show."""
    state = llm_config.snapshot()
    online = llm.fallback.claude_online()
    state["online"] = online
    # The provider that actually answers: local while Claude is down.
    state["serving"] = "local" if state["active"] == "claude" and not online else state["active"]
    try:
        mqtt_bus.publish_llm_state(state)
    except Exception as exc:  # noqa: BLE001
        print(f"[MQTT]: publish_llm_state failed ({exc})", flush=True)


def _on_llm_set(payload: Dict[str, Any]) -> None:
    """kimmi/llm/set {"active": "local"|"claude"} from the desktop tray (or mosquitto_pub)."""
    target = str(payload.get("active") or "").strip().lower()
    if target not in llm_config.PROVIDERS:
        print(f"  [LLM]: ignoring kimmi/llm/set {payload!r}")
        return
    if target == "claude":
        ready, reason = llm_config.claude_ready()
        if not ready:
            print(f"  [LLM]: can't switch to Claude ({reason})")
            mqtt_bus.publish_notify("Kimmi", f"Claude unavailable: {reason}", level="warning")
            publish_llm_state()  # puts the tray back on the real provider
            return
    if llm_config.set_active(target):
        print(f"  [LLM]: switched to {target} (MQTT); chat={model_for('chat')}")
    else:
        publish_llm_state()


def _on_llm_fallback(kind: str, detail: str) -> None:
    """Claude failed and the call went local: say so once, before the reply."""
    loc = current_locale()
    phrase = loc.spoken["llm_refused" if kind == "refusal" else "llm_fallback"]
    try:
        mqtt_bus.publish_notify("Kimmi", phrase, level="warning")
    except Exception:  # noqa: BLE001
        pass
    clip = clip_cache_for(loc).get(phrase)
    if clip is None:
        try:
            clip = _synthesize_chunk(phrase, True)
        except Exception:  # noqa: BLE001
            clip = None
    if clip is not None and getattr(clip, "size", 0):
        # Queued like a filler: no print (it would break the [Kimmi]: line the
        # desktop is reading), and it doesn't count as the reply's ttfa.
        audio_sink.enqueue(clip, notify=False)


def _on_llm_active_change(provider: str) -> None:
    llm.fallback.reset()
    publish_llm_state()


llm_config.on_active_change(_on_llm_active_change)
llm.fallback.on_change(lambda online: publish_llm_state())
llm.fallback.set_notifier(_on_llm_fallback)


def _tool_result_failed(result: str) -> bool:
    """Exceptions, and tools that answer with JSON like {"error": ...}."""
    if result.startswith(("Error de argumentos", "Error al ejecutar")):
        return True
    try:
        data = json.loads(result)
    except (json.JSONDecodeError, TypeError):
        return False
    return isinstance(data, dict) and bool(data.get("error"))


def speak_text(text: str, allow_barge_in: bool = True) -> bool:
    """Speak text through TTS (blocks until the audio ends).

    Returns True if there was a barge-in. The user's audio is kept in
    take_barge_in_audio() so they don't have to repeat themselves.
    """
    if not text or not text.strip():
        return False

    print(f"[Kimmi]: {text}")
    publish_pipeline("responding", text[:120])
    publish_tts(True)
    speech.begin_turn(allow_barge_in=allow_barge_in and BARGE_IN_ENABLED)
    # Fixed phrases come from the cache: a memcpy instead of ~250 ms of Kokoro.
    try:
        clip = clip_cache_for(current_locale()).get(text)
        if clip is not None:
            speech.play_clip(clip, notify=True)
        else:
            speech.feed(text.strip())
        barged = speech.end_turn()
    finally:
        publish_tts(False)
    # After speaking, the mic picks up the echo → don't accept the wake word for a moment.

    suppress_wake_word(WAKE_COOLDOWN_SEC)
    return barged


def speak_wake_ack():
    """Acuse inmediato tras la wake word; frase aleatoria."""
    template = random.choice(current_locale().wake_ack)
    ack = template.format(name=USER_NAME)
    # No barge-in on the short ack (very brief and easy to confuse with echo).
    speak_text(ack, allow_barge_in=False)


def is_conversation_closing(text: str) -> bool:
    """True if the user is closing the turn (thanks, that's all, etc.).

    If True, the LLM is NOT called: just a brief ack, with no new questions.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return False

    loc = current_locale()

    # Strip opening marks / final punctuation for more robust matching.
    normalized = cleaned.lower().strip()
    normalized = re.sub(r"^[¿¡\s]+", "", normalized)
    normalized = re.sub(r"[\s\.\!\?\,;:]+$", "", normalized)

    if loc.closing_re.match(cleaned) or loc.closing_re.match(normalized):
        return True

    # Short sentences ending in "thanks" or containing an explicit goodbye.
    # Length limit: avoids closing long requests that merely mention "thanks".
    if len(normalized) <= 90 and loc.closing_soft_re.search(normalized):
        return True

    return any(
        normalized == s
        or normalized.startswith(s + " ")
        or normalized.startswith(s + ",")
        or normalized.startswith(s + ".")
        for s in loc.closing_starters
    )


# Verbs / domains that usually need tools. Conservative: if one appears, we
# don't jump to the fast model without tools.
_TOOLISH_RE = re.compile(
    r"(?i)\b("
    r"open|launch|search|research|investigat\w*|compet\w*|analy[sz]\w*"
    r"|remember|docker|clipboard|calculat\w*|compute|write|list|fetch|job"
    r"|weather|news|price|browser|terminal|folder|file|code|scaffold"
    r"|summary|status|result|read\s+(?:it|that|the)|tell\s+me\s+what"
    r"|busca\w*|abre|investiga\w*|competencia|analiza\w*|recuerda\w*"
    r"|escribe|lista|calcula\w*|portapapeles|documentaci[oó]n|clima"
    r"|archivo|carpeta|navegador|contenedor|rese[nñ]a"
    r"|resumen|estado\s+del\s+job|le[eé]\w*"
    r"|local|claude|chatgpt|ollama"
    r")\b"
)

def looks_like_chat_only(
    text: str,
    history: Optional[List[Dict[str, Any]]] = None,
) -> bool:
    """Light heuristic: chat with no action → don't pay for the tools call.

    It doesn't replace the intent router; it only avoids the heavy path when
    the utterance is clearly social / an ack and the history isn't waiting for
    a tool follow-up (e.g. the local/Claude/ChatGPT choice).
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    if history_expects_tool_followup(history or []):
        return False
    if _TOOLISH_RE.search(cleaned):
        return False

    loc = current_locale()
    normalized = cleaned.lower().strip()
    normalized = re.sub(r"^[¿¡\s]+", "", normalized)
    normalized = re.sub(r"[\s\.\!\?\,;:]+$", "", normalized)

    if loc.rag_skip_re.match(cleaned) or loc.rag_skip_re.match(normalized):
        return True

    # Short sentences without an action verb: small talk / residual ack.
    if len(normalized) <= 48 and not _TOOLISH_RE.search(normalized):
        # Avoid sending short ambiguous requests ("hazlo", "ahora") to chat-only.
        if re.search(r"(?i)\b(hazlo|do\s+it|go\s+ahead|now|ahora|ya)\b", normalized):
            return False
        return True
    return False


def speak_closing_ack() -> str:
    """Brief closing; doesn't ask whether they need anything else."""
    ack = random.choice(current_locale().closing_ack)
    speak_text(ack, allow_barge_in=False)
    return ack


JOB_SUMMARY_SPEAK_CHARS = 1000


def drain_job_announcements(mic_stream) -> None:
    """Speak job-done prompts from the background queue (idle or between turns)."""
    if peek_announcement_count() <= 0:
        return

    ann = pop_announcement()
    if ann is None:
        return

    loc = current_locale()
    title = ann.title or ann.kind or "the job"
    if ann.ok:
        prompt = loc.spoken["job_done_ask_read"].format(title=title)
    else:
        prompt = loc.spoken["job_failed_ask"].format(title=title)

    print(f"[Jobs]: announce {ann.job_id} ok={ann.ok}")
    suppress_wake_word(2.0)
    speak_text(prompt, allow_barge_in=False)

    audio_bytes = record_user_audio_vad(
        mic_stream,
        max_wait_for_speech_sec=8.0,
    )
    if not audio_bytes:
        speak_text(loc.spoken["job_read_declined"], allow_barge_in=False)
        return

    transcript, ok = transcribe_audio(audio_bytes)
    print(f"[Jobs]: confirm {transcript!r} (ok={ok})")
    decision = parse_yes_no(transcript) if ok else None
    if decision is not True:
        speak_text(loc.spoken["job_read_declined"], allow_barge_in=False)
        return

    mgr = jobs_mod.get_job_manager()
    payload = mgr.read_result(ann.job_id)
    summary = (payload.get("summary") or "").strip()
    if not summary and payload.get("error"):
        summary = str(payload.get("message") or payload.get("error") or "")
    if not summary:
        speak_text(loc.spoken["job_no_result"], allow_barge_in=False)
        return

    spoken = summary
    more = False
    if len(spoken) > JOB_SUMMARY_SPEAK_CHARS:
        spoken = spoken[:JOB_SUMMARY_SPEAK_CHARS].rsplit(" ", 1)[0] + "…"
        more = True
    speak_text(spoken, allow_barge_in=True)
    if more:
        speak_text(loc.spoken["job_summary_more"], allow_barge_in=False)


# --- CAPTURE AND TRANSCRIPTION ---
def take_partial_stt_stats() -> Optional[Dict[str, float]]:
    """Consume stats from the last partial-STT capture (or None)."""
    global _last_partial_stt_stats
    stats = _last_partial_stt_stats
    _last_partial_stt_stats = None
    return stats


def _record_partial_stt_stats(stats: Dict[str, float]) -> None:
    """Stash + print summary so A/B works even before perf.start_turn."""
    global _last_partial_stt_stats
    calls = int(stats.get("calls", 0))
    total_ms = float(stats.get("total_ms", 0.0))
    _last_partial_stt_stats = {"calls": float(calls), "total_ms": total_ms}
    print(f"[partial_stt]: calls={calls} total_ms={total_ms:.0f}")


def _emit_partial_stt_perf() -> None:
    """Attach last partial STT stats to the active turn perf line."""
    stats = take_partial_stt_stats()
    if not stats:
        return
    calls = int(stats.get("calls", 0))
    if calls <= 0:
        return
    perf.value("partial_n", calls)
    perf.value("partial_ms", int(stats.get("total_ms", 0.0)))


def _start_partial_stt_worker() -> Optional[PartialSttWorker]:
    if not ENABLE_PARTIAL_STT:
        return None
    worker = PartialSttWorker(
        model=lang_detect_model,
        model_lock=_partial_stt_lock,
        language=current_locale().whisper_language,
        rate=RATE,
        interval_ms=PARTIAL_STT_INTERVAL_MS,
        min_audio_sec=PARTIAL_STT_MIN_AUDIO_SEC,
    )
    worker.start()
    return worker


def _stop_partial_stt_worker(worker: Optional[PartialSttWorker]) -> None:
    if worker is None:
        return
    stats = worker.stop()
    _record_partial_stt_stats(stats)


def record_user_audio_vad(
    stream,
    prompt: str = "",
    max_wait_for_speech_sec: Optional[float] = None,
    seed_audio: bytes = b"",
) -> bytes:
    """Record audio dynamically, stopping when silence follows speech.

    Discards the leading silence and keeps a short pre-roll so the start of
    the first word isn't cut.

    If seed_audio is given, it is treated as audio already captured (e.g. the
    wake word ring buffer) and recording continues until silence.

    If max_wait_for_speech_sec is set and there is no speech within that time,
    returns empty bytes (useful to close the conversational session).
    """
    if prompt:
        print(f"\n[Kimmi]: {prompt}")
    frames: List[bytes] = []
    has_spoken = False
    silent_chunks = 0
    wait_chunks = 0
    partial = _start_partial_stt_worker()

    chunk_duration_sec = VAD_CHUNK / RATE
    max_silent_chunks = int(SILENCE_LIMIT_SEC / chunk_duration_sec)
    max_total_chunks = int(MAX_RECORD_SEC / chunk_duration_sec)
    pre_roll_len = max(1, int(VAD_PRE_ROLL_SEC / chunk_duration_sec))
    pre_roll: deque = deque(maxlen=pre_roll_len)
    max_wait_chunks = (
        int(max_wait_for_speech_sec / chunk_duration_sec)
        if max_wait_for_speech_sec is not None and max_wait_for_speech_sec > 0
        else None
    )

    try:
        if seed_audio:
            has_spoken, silent_chunks = _apply_seed_audio_to_recording(
                seed_audio, frames, pre_roll
            )
            if has_spoken:
                print("  [VAD]: Voz detectada (pre-roll wake)...")
                for chunk in frames:
                    if partial is not None:
                        partial.feed(chunk)
                if silent_chunks >= max_silent_chunks:
                    print("  [VAD]: end of turn on silence (in seed).")
                    return b"".join(frames)

        total_chunks = 0
        vad_model.reset_states()

        while total_chunks < max_total_chunks:
            data = stream.read(VAD_CHUNK, exception_on_overflow=False)
            total_chunks += 1

            audio_int16 = np.frombuffer(data, dtype=np.int16)
            audio_float32 = audio_int16.astype(np.float32) / 32768.0
            tensor_chunk = torch.from_numpy(audio_float32)

            speech_prob = vad_model(tensor_chunk, RATE).item()

            if speech_prob > 0.5:
                if not has_spoken:
                    print("  [VAD]: Voz detectada...")
                    has_spoken = True
                    frames.extend(pre_roll)
                    if partial is not None:
                        for chunk in pre_roll:
                            partial.feed(chunk)
                frames.append(data)
                if partial is not None:
                    partial.feed(data)
                silent_chunks = 0
            else:
                if has_spoken:
                    frames.append(data)
                    if partial is not None:
                        partial.feed(data)
                    silent_chunks += 1
                    if silent_chunks >= max_silent_chunks:
                        print("  [VAD]: end of turn on silence.")
                        break
                else:
                    pre_roll.append(data)
                    wait_chunks += 1
                    if max_wait_chunks is not None and wait_chunks >= max_wait_chunks:
                        print("  [VAD]: Sin voz (timeout de escucha).")
                        return b""

        return b"".join(frames)
    finally:
        _stop_partial_stt_worker(partial)


def _pcm16_to_float32(audio_bytes: bytes) -> np.ndarray:
    """PCM int16 mono bytes -> float32 waveform in [-1, 1]."""
    if not audio_bytes:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0


def transcribe_audio(
    audio_bytes: bytes,
    loc: Optional[Locale] = None,
) -> Tuple[str, bool]:
    """STT con filtro de calidad. Devuelve (texto, ok).

    ``loc`` defaults to the active locale. Pass it explicitly after a mid-turn
    switch so the re-STT does not race the holder.
    """
    if not audio_bytes or len(audio_bytes) < RATE * 2 // 10:
        # Menos de ~0.1 s de audio 16-bit mono
        return "", False

    active = loc if loc is not None else current_locale()

    wav_buffer = io.BytesIO()
    with wave.open(wav_buffer, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(RATE)
        wf.writeframes(audio_bytes)

    wav_buffer.seek(0)
    # No vad_filter: record_user_audio_vad already trimmed the audio with Silero,
    # so running the VAD again here would be duplicated work.
    segments_iter, _info = whisper_model.transcribe(
        wav_buffer,
        language=active.whisper_language,
        task="transcribe",
        beam_size=WHISPER_BEAM_SIZE,
        best_of=WHISPER_BEAM_SIZE,
        temperature=0.0,
        condition_on_previous_text=False,
        without_timestamps=True,
        initial_prompt=stt_initial_prompt(active),
    )
    segments = list(segments_iter)
    if not segments:
        return "", False

    good = []
    for seg in segments:
        no_speech = getattr(seg, "no_speech_prob", 0.0)
        avg_lp = getattr(seg, "avg_logprob", 0.0)
        if no_speech > MAX_NO_SPEECH_PROB:
            continue
        if avg_lp < MIN_AVG_LOGPROB:
            continue
        text_part = (seg.text or "").strip()
        if text_part:
            good.append(text_part)

    if not good:
        return "", False

    text = " ".join(good).strip()
    text = re.sub(r"^[\s\-–—:]+", "", text)
    if len(text) < MIN_TRANSCRIPT_CHARS:
        return text, False
    return text, True


def _detect_language_sync(
    audio_f32: np.ndarray,
) -> Tuple[str, float, Optional[str], float]:
    """Run language detection on the tiny model. Returns (lang, prob, code, ms)."""
    started = time.monotonic()
    lang = ""
    prob = 0.0
    target: Optional[str] = None
    try:
        # Prefix only: enough signal for en vs es, less work before the pad-to-30s.
        prefix = audio_f32
        max_samples = RATE * 3
        if prefix.size > max_samples:
            prefix = prefix[:max_samples]
        with _partial_stt_lock:
            lang_raw, prob_raw, _all = lang_detect_model.detect_language(
                audio=prefix,
                language_detection_segments=1,
                language_detection_threshold=0.5,
            )
        lang = (lang_raw or "").strip().lower()
        prob = float(prob_raw)
        target = _map_whisper_to_locale(lang)
    except Exception as exc:  # noqa: BLE001
        print(f"  [Locale]: detect_language failed ({exc})")
    elapsed_ms = (time.monotonic() - started) * 1000.0
    return lang, prob, target, elapsed_ms


def transcribe_for_turn(audio_bytes: bytes) -> Tuple[str, bool]:
    """STT for a conversation turn with conservative auto language switch.

    Detects language with the tiny Whisper (~15 ms), maybe switches locale,
    then transcribes with medium. If the policy (or the tanda-4 quality fallback)
    changes locale after a first failed/wrong pass, re-STTs once.

    Never uses ``language=None``. Confirmation turns must call ``transcribe_audio``
    directly so a failed yes/no cannot flip the session language.
    """
    audio_f32 = _pcm16_to_float32(audio_bytes)
    duration_sec = float(audio_f32.size) / float(RATE) if audio_f32.size else 0.0

    lang = ""
    prob = 0.0
    target: Optional[str] = None
    can_detect = audio_f32.size >= RATE // 10

    if LANG_AUTO_DETECT_ENABLED and can_detect:
        lang, prob, target, detect_ms = _detect_language_sync(audio_f32)
        perf.duration("lang_detect", detect_ms)
        # Switch (if any) happens *before* STT so we only transcribe once.
        maybe_auto_switch(target, prob, duration_sec)

    text, ok = transcribe_audio(audio_bytes)
    if ok:
        return text, True

    # Tanda 4 fallback: detect now if auto was off; otherwise reuse the result.
    if not lang and can_detect:
        lang, prob, target, detect_ms = _detect_language_sync(audio_f32)
        perf.duration("lang_detect", detect_ms)

    if (
        target is not None
        and target != current_locale().code
        and prob >= LANG_DETECT_MIN_PROB
    ):
        new_loc = apply_locale_switch(target, reason="stt-fallback")
        perf.value("lang_switch", new_loc.code)
        return transcribe_audio(audio_bytes, loc=new_loc)

    if lang:
        print(
            f"  [Locale]: detect_language={lang!r} p={prob:.2f} "
            f"(no switch; need other lang >= {LANG_DETECT_MIN_PROB})"
        )
    return text, False


# Back-compat alias used by older call sites / probes.
transcribe_with_locale_fallback = transcribe_for_turn


def stream_llm_to_tts(messages, model: str) -> str:
    """Stream LLM → TTS in chunks. Returns the full text.

    The incremental print after the [Kimmi]: marker is a contract with
    desktop/bridge.py, which consumes it character by character to animate the wave.
    """
    chunks = llm.stream(
        messages,
        model=model,
        temperature=LLM_CHAT_OPTIONS["temperature"],
        max_tokens=LLM_CHAT_OPTIONS["num_predict"],
        num_ctx=LLM_CHAT_OPTIONS["num_ctx"],
        top_k=LLM_CHAT_OPTIONS["top_k"],
    )

    print("[Kimmi]: ", end="", flush=True)
    full_text = ""

    for content in chunks:
        perf.mark("llm_ttft")
        print(content, end="", flush=True)
        full_text += content
        speech.feed(content)
        if speech.barge_in_happened():
            break

    print()
    return full_text.strip()


def _truncate(text: str, max_chars: int = TOOL_RESULT_MAX_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def _build_messages(
    history: List[Dict[str, Any]],
    user_text: str,
    memory_block: str = "",
) -> List[Dict[str, Any]]:
    """Build the messages, keeping the prefix stable across turns.

    The memory block is appended to the user message, not the system prompt,
    so that [system] + history is byte-identical and the KV cache is reused.
    """
    max_msgs = HISTORY_MAX_TURNS * 2
    content = f"{user_text}\n\n{memory_block}" if memory_block else user_text
    return (
        [{"role": "system", "content": system_prompt(current_locale())}]
        + history[-max_msgs:]
        + [{"role": "user", "content": content}]
    )


def _confirm_action(stream, fn_name: str, fn_args: dict) -> bool:
    """Ask for confirmation by voice; True if the user accepts."""
    prompt = confirmation_prompt(fn_name, fn_args)
    speak_text(prompt)
    audio_bytes = record_user_audio_vad(stream, prompt="Waiting for confirmation...")
    transcript, ok = transcribe_audio(audio_bytes)
    print(f"[Confirm]: {transcript!r} (ok={ok})")
    if not ok:
        speak_text(current_locale().spoken["not_heard_cancelled"])
        return False
    decision = parse_yes_no(transcript)
    if decision is True:
        return True
    if decision is False:
        speak_text(current_locale().spoken["cancelled"])
        return False
    speak_text(current_locale().spoken["confirm_unclear"])
    return False


def _chat_reply(messages: List[Dict[str, Any]], model: str) -> str:
    publish_pipeline("responding", "LLM reply")
    publish_tts(True)
    speech.begin_turn(allow_barge_in=BARGE_IN_ENABLED)
    filler_timer = arm_filler()
    try:
        final = stream_llm_to_tts(messages, model=model)
    finally:
        if filler_timer is not None:
            filler_timer.cancel()
        speech.end_turn()
        publish_tts(False)
        suppress_wake_word(WAKE_COOLDOWN_SEC)
    return final or current_locale().spoken["done"]


def _run_tools_turn(
    messages: List[Dict[str, Any]],
    tools: List[dict],
    mic_stream,
) -> str:
    """One call with tools + confirmation + summary."""
    tools_model = model_for("tools")
    print(f"  [LLM]: using {tools_model} with tools...")
    # The tools call runs without streaming and only speaks at the end, so the
    # filler plays right away instead of waiting for the timer.
    _enqueue_filler(current_locale().filler_tools)
    # If the clip failed (cold cache), the chat timer covers the gap when there
    # is a direct reply; meanwhile we re-arm a short timer.
    filler_timer = None
    if not _filler_played.is_set():
        filler_timer = arm_filler()
    try:
        response = request_tool_call(
            messages, tools, tools_model, LLM_CHAT_OPTIONS["num_ctx"]
        )
    finally:
        if filler_timer is not None:
            filler_timer.cancel()

    tool_calls = response.tool_calls
    if not tool_calls:
        direct = response.content.strip()
        if direct:
            speak_text(direct)
            return direct
        return _chat_reply(messages, model_for("chat"))

    if len(tool_calls) > 1:
        print(
            f"  [Tools]: model asked for {len(tool_calls)} tools; "
            "only the first one runs."
        )
    tool_call = tool_calls[0]
    fn_name = tool_call.name
    fn_args = tool_call.arguments

    call_id = f"{_chat_turn_id}-{fn_name}-{time.monotonic_ns()}"

    if fn_name not in available_tools:
        publish_tool(call_id, fn_name, fn_args, "error", "Tool not available")
        final = current_locale().spoken["tool_unavailable"]
        speak_text(final)
        return final

    if tool_needs_confirmation(fn_name, fn_args):
        if not _confirm_action(mic_stream, fn_name, fn_args):
            publish_tool(call_id, fn_name, fn_args, "cancelled", "The user did not confirm")
            return current_locale().spoken["cancelled"]

    print(f"\n[Running]: {fn_name}")
    publish_pipeline("processing", f"tool {fn_name}")
    publish_tool(call_id, fn_name, fn_args, "running")
    started = time.monotonic()
    try:
        tool_result = available_tools[fn_name](**fn_args)
    except TypeError as exc:
        tool_result = f"Error de argumentos en {fn_name}: {exc}"
    except Exception as exc:  # noqa: BLE001
        tool_result = f"Error al ejecutar {fn_name}: {exc}"

    result_text = str(tool_result)
    publish_tool(
        call_id,
        fn_name,
        fn_args,
        "error" if _tool_result_failed(result_text) else "done",
        result_text,
        int((time.monotonic() - started) * 1000),
    )

    if fn_name == "remember_fact" and str(tool_result).startswith("Recuerdo guardado"):
        mark_memory_written_this_turn()

    messages.append(response.message())
    messages.append({
        "role": "tool",
        "content": _truncate(str(tool_result)),
    })
    # Same model as the tools call: the history now holds its tool call.
    return _chat_reply(messages, tools_model)


def speakable_model(model: str) -> str:
    """A model id as TTS should say it: claude-opus-5-5 -> "Claude Opus 5.5"."""
    if llm.is_claude(model):
        parts = model.split("-")
        family = parts[1].title() if len(parts) > 1 else ""
        version = ".".join(p for p in parts[2:] if p.isdigit())
        return " ".join(x for x in ("Claude", family, version) if x)
    return model.replace(":", " ").replace("-", " ")


def handle_llm_command(command: str) -> str:
    """Provider switch or "which model?" by voice: deterministic, no LLM."""
    loc = current_locale()
    publish_intent("llm", reason=f"provider command: {command}")
    if command == "status":
        model = model_for("chat")
        name = loc.spoken["llm_name_claude" if llm.is_claude(model) else "llm_name_local"]
        reply = loc.spoken["llm_status"].format(provider=name, model=speakable_model(model))
    elif command == "claude" and not llm_config.claude_ready()[0]:
        print(f"  [LLM]: can't switch to Claude ({llm_config.claude_ready()[1]})")
        reply = loc.spoken["llm_claude_unavailable"]
    elif llm_config.active() == command:
        reply = loc.spoken[f"llm_already_{command}"]
    else:
        llm_config.set_active(command)
        print(f"  [LLM]: switched to {command} (voice); chat={model_for('chat')}")
        reply = loc.spoken[f"llm_switched_{command}"]
    speak_text(reply)
    return reply


def handle_user_turn(
    user_text: str,
    history: List[Dict[str, Any]],
    mic_stream,
) -> str:
    """
    Pipeline: quick closing | (optional intent) | chat or tools.
    Returns the assistant's final text for the history.
    """
    _filler_played.clear()
    reset_memory_written_this_turn()

    # Explicit language switch: pre-baked ack in the NEW language, no LLM.
    target = match_language_switch(user_text)
    if target is not None:
        publish_intent("language", reason=f"switch to {target}")
        loc = current_locale()
        if loc.code == target:
            print(f"  [Locale]: already {loc.code} (command)")
            reset_auto_lang_state()
            ack = loc.spoken["language_already"]
            speak_text(ack)
            return ack
        new_loc = apply_locale_switch(target, reason="command")
        ack = new_loc.spoken["language_switched"]
        speak_text(ack)
        return ack

    # Provider switch ("use Claude", "switch to local") or "which model?": no LLM.
    llm_command = match_llm_command(user_text)
    if llm_command is not None:
        return handle_llm_command(llm_command)

    # Conversational closing: no LLM, no "anything else?"
    if is_conversation_closing(user_text):
        print("  [Closing]: goodbye/thanks detected")
        publish_intent("closing", reason="goodbye/thanks detected")
        return speak_closing_ack()

    # RAG: retrieve relevant memories before calling the LLM.
    retrieved_context = ""
    with perf.span("rag"):
        try:
            retrieved_context = memory_db.search_memory(user_text, n_results=3)
        except Exception as exc:  # noqa: BLE001
            print(f"  [Memory]: RAG failed: {exc}")
    if retrieved_context:
        print(f"\n[RAG]:\n{retrieved_context}")

    memory_block = format_memory_block(retrieved_context)

    # If the assistant offered to remember and the user confirms, force remember_fact.
    force_memory = ENABLE_TOOLS and should_force_memory_save(user_text, history)
    effective_user_text = user_text
    if force_memory:
        fact = previous_user_fact(history)
        if fact:
            effective_user_text = current_locale().spoken["force_memory_save"].format(
                fact=fact
            )
            print("  [Memory]: proactive confirmation -> remember_fact")
        else:
            force_memory = False

    messages = _build_messages(history, effective_user_text, memory_block)

    # --- Fast mode (no intent router) ---
    if not ENABLE_INTENT_ROUTER:
        if ENABLE_TOOLS:
            if force_memory:
                subset = tools_for_intent("memory", tools_schema)
                return _run_tools_turn(messages, subset or tools_schema, mic_stream)
            # Plain chat → model without tools (avoids the slow "with tools" call).
            if looks_like_chat_only(effective_user_text, history):
                print("  [LLM]: chat-only heuristic → fast model, no tools")
                return _chat_reply(messages, model_for("chat"))
            return _run_tools_turn(messages, tools_schema, mic_stream)
        return _chat_reply(messages, model_for("chat"))

    # --- Modo con router de intents ---
    if force_memory:
        subset = tools_for_intent("memory", tools_schema)
        if subset:
            publish_intent("memory", reason="confirmed a memory offer")
            return _run_tools_turn(messages, subset, mic_stream)

    # Obvious small talk ("can you hear me?", "hi"): skip the classifier call.
    if looks_like_small_talk(effective_user_text, history):
        print("  [Intent]: small talk → fast model, no classifier")
        publish_intent("chat", reason="small talk shortcut (no classifier)")
        return _chat_reply(messages, model_for("chat"))

    router_model = model_for("router")
    print(f"  [Intent]: classifying with {router_model}...")
    intent_result = classify_intent(
        effective_user_text,
        model=router_model,
        recent_context=history,
    )
    print(
        f"  [Intent]: {intent_result.intent} "
        f"(conf={intent_result.confidence:.2f}) — {intent_result.brief_reason}"
    )
    publish_intent(intent_result.intent, intent_result.confidence, intent_result.brief_reason)

    # Unclear or low confidence: let the LLM answer WITHOUT tools instead of a
    # fixed sentence. It sees the context, and can ask for clarification itself.
    low_confidence = intent_result.confidence < INTENT_CONFIDENCE_THRESHOLD
    if intent_result.intent == "clarify" or low_confidence:
        print("  [Intent]: unclear → chat model, no tools")
        return _chat_reply(messages, model_for("chat"))

    use_tools = ENABLE_TOOLS and intent_result.should_use_tools
    if not use_tools:
        return _chat_reply(messages, model_for("chat"))

    subset = tools_for_intent(intent_result.intent, tools_schema)
    if not subset:
        return _chat_reply(messages, model_for("chat"))
    return _run_tools_turn(messages, subset, mic_stream)


def _prepare_listen(mic_stream) -> None:
    """Anti-echo before recording again (flush + short pause).

    In an active session the wake word isn't used, so only the speaker's
    residual echo matters here: waiting for the full wake word cooldown added
    more than a second of dead time before every follow-up turn.
    """
    flush_mic_stream(mic_stream)
    reset_wake_word_model()
    settle_until = time.monotonic() + MIC_SETTLE_SEC
    while time.monotonic() < settle_until:
        try:
            mic_stream.read(OWW_CHUNK, exception_on_overflow=False)
        except Exception:
            break


def run_conversation_session(
    mic_stream,
    conversation_history: List[Dict[str, Any]],
    initial_audio: Optional[bytes] = None,
    strip_wake_on_first_turn: bool = False,
) -> None:
    """After the wake word: several turns in a row until a closing or silence.

    initial_audio: first turn already captured (command attached to the wake word).
    strip_wake_on_first_turn: remove 'Hey Kimmi' from the first turn's transcript.
    """
    first_turn = True
    pending_audio: Optional[bytes] = initial_audio

    try:
        while True:
            wait_sec = None if first_turn else CONVERSATION_FOLLOWUP_TIMEOUT_SEC

            if pending_audio is not None:
                if first_turn:
                    print("\n=== Using post-wake audio (command ran on) ===")
                else:
                    print("\n=== Using barge-in audio ===")
                user_audio_bytes = pending_audio
                pending_audio = None
            else:
                if not first_turn:
                    print("\n=== Listening (active session) ===")
                    publish_pipeline("listening", "active session")
                    _prepare_listen(mic_stream)
                else:
                    publish_pipeline("listening", "recording")

                user_audio_bytes = record_user_audio_vad(
                    mic_stream,
                    max_wait_for_speech_sec=wait_sec,
                )

            if not user_audio_bytes:
                if first_turn:
                    speak_text(current_locale().spoken["not_heard_session_end"])
                else:
                    print("  [Session]: silence -> conversation over")
                break

            # The turn starts when the user stops talking: everything after
            # that is latency they perceive.
            publish_pipeline("processing", "stt")
            perf.start_turn()
            play_earcon()
            with perf.span("stt"):
                _emit_partial_stt_perf()
                user_text, stt_ok = transcribe_for_turn(user_audio_bytes)
            if first_turn and stt_ok:
                stripped = strip_wake_phrase(user_text)
                if stripped != user_text:
                    print(f"  [Wake]: cleaned transcript {user_text!r} -> {stripped!r}")
                user_text = stripped
                if strip_wake_on_first_turn and not user_text.strip():
                    # Only the wake word in the seeded audio → ack and really listen.
                    print("  [Wake]: only the wake phrase after strip -> ack + listen")
                    speak_wake_ack()
                    strip_wake_on_first_turn = False
                    user_audio_bytes = record_user_audio_vad(mic_stream)
                    if not user_audio_bytes:
                        speak_text(current_locale().spoken["not_heard_session_end"])
                        break
                    perf.start_turn()
                    play_earcon()
                    with perf.span("stt"):
                        _emit_partial_stt_perf()
                        user_text, stt_ok = transcribe_for_turn(user_audio_bytes)
                    if stt_ok:
                        user_text = strip_wake_phrase(user_text)

            print(f"[You]: {user_text!r} (ok={stt_ok})")
            first_turn = False
            strip_wake_on_first_turn = False

            if not stt_ok or not (user_text or "").strip():
                speak_text(current_locale().spoken["not_heard_repeat"])
                perf.finish_turn()
                continue

            closing = is_conversation_closing(user_text)
            lang_switch = match_language_switch(user_text) is not None
            # Clear any previous capture just in case; speak_text/_chat_reply fill it.
            take_barge_in_audio()
            start_chat_turn(user_text)
            assistant_text = handle_user_turn(
                user_text,
                conversation_history,
                mic_stream,
            )
            publish_chat("assistant", assistant_text)
            perf.finish_turn()

            conversation_history.append({"role": "user", "content": user_text})
            conversation_history.append({
                "role": "assistant",
                "content": assistant_text,
            })
            max_msgs = HISTORY_MAX_TURNS * 2
            if len(conversation_history) > max_msgs:
                conversation_history[:] = conversation_history[-max_msgs:]

            # Soft-auto memory: after TTS, never on the TTFA path.
            schedule_soft_memory(
                user_text,
                assistant_text,
                model=model_for("memory_extract"),
                skip=closing or lang_switch,
            )

            if closing:
                print("  [Session]: closing detected")
                break

            # If the user interrupted, process what they said without asking them to repeat.
            barge_audio = take_barge_in_audio()
            if barge_audio:
                pending_audio = barge_audio
                print("  [Session]: barge-in -> next turn uses the captured audio")
                continue

            if not CONVERSATION_MODE:
                break

            # Background jobs may have finished while we were talking.
            drain_job_announcements(mic_stream)
    finally:
        # Don't carry a half-built streak into the next wake session.
        reset_auto_lang_state()


def capture_after_wake_word(mic_stream, ring_chunks: deque) -> Tuple[Optional[bytes], bool]:
    """Tras detectar wake word: ack inteligente + posible captura inmediata.

    Devuelve (initial_audio | None, strip_wake_on_first_turn).
    """
    seed = b"".join(ring_chunks)
    continues, peeked = speech_continues_after_wake(seed, mic_stream)
    seed_with_peek = seed + peeked

    if continues:
        print("[Wake]: command ran on -> no ack")
        first_audio = record_user_audio_vad(
            mic_stream,
            seed_audio=seed_with_peek,
        )
        if first_audio:
            return first_audio, True
        print("  [Wake]: empty capture after a ran-on command -> ack")

    speak_wake_ack()
    return None, False


def warmup() -> None:
    """Pay the one-off costs at boot instead of on the user's first turn.

    Covers the Ollama model load, the embedding model, Kokoro's first ONNX run
    (which also initializes espeak) and Whisper's first allocation (CUDA or CPU).
    """
    print("Warming up models...")
    loc = current_locale()

    # Every model a voice turn may use, once each (roles often share one).
    # A Claude model has nothing to load: warmup only checks the key and the id.
    roles = ["chat", "router", "memory_extract"] + (["tools", "followup"] if ENABLE_TOOLS else [])
    warm_models = dict.fromkeys(model_for(role) for role in roles)
    if llm_config.active() == "claude":
        # The fallback target: keep it loaded so a Claude outage isn't slow too.
        warm_models.update(dict.fromkeys(llm_config.local_model_for(r) for r in ("chat", "tools")))
    for model in warm_models:
        try:
            llm.warmup(model, num_ctx=LLM_CHAT_OPTIONS["num_ctx"])
        except Exception as exc:  # noqa: BLE001
            print(f"  [Warmup]: LLM {model} did not answer ({exc})")

    try:
        memory_db.warmup()
    except Exception as exc:  # noqa: BLE001
        print(f"  [Warmup]: embeddings unavailable ({exc})")

    if kokoro is not None:
        try:
            kokoro.create(
                loc.spoken["done"],
                voice=loc.tts_voice,
                speed=loc.tts_speed,
                lang=loc.tts_lang,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"  [Warmup]: Kokoro failed ({exc})")

    # After Kokoro: the first synthesis is the one that initializes espeak.
    # Only the active locale; the other one is primed on a language switch.

    try:
        started = time.monotonic()
        reused, synthesized = clip_cache_for(loc).prime(fixed_phrases(loc))
        print(
            f"  [Clips]: {reused + synthesized} cached for {loc.code} "
            f"({synthesized} synthesized in {time.monotonic() - started:.1f}s)"
        )
    except Exception as exc:  # noqa: BLE001
        print(f"  [Clips]: could not prepare the cache ({exc})")

    try:
        transcribe_audio(b"\x00\x00" * (RATE // 2))
    except Exception as exc:  # noqa: BLE001
        print(f"  [Warmup]: Whisper failed ({exc})")

    try:
        lang_detect_model.detect_language(
            audio=np.zeros(RATE // 2, dtype=np.float32),
            language_detection_segments=1,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"  [Warmup]: language detector failed ({exc})")


def main():
    mqtt_bus.subscribe("llm/set", _on_llm_set)
    mqtt_bus.start()
    publish_pipeline("starting", "engine boot")
    publish_llm_state()
    ready, reason = llm_config.claude_ready()
    if llm_config.active() == "claude" and not ready:
        # Start local for this run (the saved choice stays) and warn once.
        print(f"  [LLM]: Claude is the active provider but {reason}; starting local")
        llm_config.set_active("local", persist=False)
        mqtt_bus.publish_notify("Kimmi", f"Claude unavailable ({reason}); using local", level="warning")

    # Same read() as a PyAudio stream, but from the ESP32's microphone while it is connected
    mic_stream = routed_mic(
        audio.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=RATE,
            input=True,
            frames_per_buffer=OWW_CHUNK,
        ),
        _device_link,
    )

    audio_sink.start()
    barge_in_monitor.start()
    warmup()

    conversation_history: List[Dict[str, Any]] = []
    ring_maxlen = max(1, int(WAKE_RING_BUFFER_SEC * RATE / OWW_CHUNK))
    wake_ring: deque = deque(maxlen=ring_maxlen)

    print("\n=== KIMMI READY ===")
    publish_pipeline("idle", "KIMMI READY")
    if os.environ.get("KIMMI_MQTT_SMOKE_NOTIFY", "").strip() in ("1", "true", "yes"):
        mqtt_bus.publish_notify(
            "Kimmi",
            "MQTT notify smoke test — engine is ready.",
            level="info",
        )
    print(
        f"LLM: {llm_config.active()} ({llm_config.ACTIVE_SOURCE}) | chat: {model_for('chat')} | "
        f"tools: {model_for('tools')} | router: {model_for('router')} | User: {USER_NAME}"
    )
    print(
        f"Flags: INTENT_ROUTER={ENABLE_INTENT_ROUTER} | TOOLS={ENABLE_TOOLS} | "
        f"DEMO_JOBS={ENABLE_DEMO_JOBS} | PARTIAL_STT={ENABLE_PARTIAL_STT} | "
        f"TTS={TTS_ENGINE} | CONVERSATION={CONVERSATION_MODE} | "
        f"BARGE_IN={BARGE_IN_ENABLED}"
    )

    try:
        while True:
            data = mic_stream.read(OWW_CHUNK, exception_on_overflow=False)
            wake_ring.append(bytes(data))
            audio_data = np.frombuffer(data, dtype=np.int16)

            # A device (the ESP32 touch button) asked over MQTT. Checked before
            # the cooldown: a button press can't be speaker echo.
            wake_from_device = mqtt_bus.take_wake_request()

            if not wake_from_device:
                # Durante/tras TTS no evaluamos wake word (evita falsos positivos por eco).
                if wake_word_suppressed():
                    continue

                prediction = oww_model.predict(audio_data)
                scores = list(prediction.values())

            if wake_from_device or any(score >= WAKE_WORD_THRESHOLD for score in scores):
                if wake_from_device:
                    print("\n[Wake requested over MQTT!]")
                    publish_pipeline("listening", "Wake requested")
                    # No wake phrase in the audio to strip: ack, then listen
                    speak_wake_ack()
                    initial_audio, strip_wake = None, False
                else:
                    print("\n[Wake Detected!]")
                    publish_pipeline("listening", "Wake Detected")
                    initial_audio, strip_wake = capture_after_wake_word(
                        mic_stream, wake_ring
                    )
                wake_ring.clear()

                run_conversation_session(
                    mic_stream,
                    conversation_history,
                    initial_audio=initial_audio,
                    strip_wake_on_first_turn=strip_wake,
                )

                # Anti-echo before listening for the wake word again.
                flush_mic_stream(mic_stream)
                reset_wake_word_model()
                suppress_wake_word(WAKE_COOLDOWN_SEC)
                wake_ring.clear()
                # Button presses during the session must not start another one
                mqtt_bus.clear_wake_request()
                print("\n=== KIMMI IDLE ===")
                publish_pipeline("idle", "KIMMI IDLE")
                drain_job_announcements(mic_stream)

            # Idle: announce finished jobs without requiring a wake word.
            elif peek_announcement_count() > 0 and not wake_word_suppressed():
                drain_job_announcements(mic_stream)
                suppress_wake_word(WAKE_COOLDOWN_SEC)
                publish_pipeline("idle", "KIMMI IDLE")

    except KeyboardInterrupt:
        print("\nShutting down Kimmi...")
    finally:
        if jobs_mod.job_manager is not None:
            jobs_mod.job_manager.shutdown(wait=False)
        speech.close()
        barge_in_monitor.close()
        audio_sink.close()
        mic_stream.stop_stream()
        mic_stream.close()
        audio.terminate()
        mqtt_bus.stop()


if __name__ == "__main__":
    main()
