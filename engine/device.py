"""Pick the compute device for each model, per machine.

Windows with an NVIDIA GPU keeps the original setup (CUDA + float16). Anywhere
without CUDA (macOS, a laptop without NVIDIA) falls back to the CPU with int8,
which CTranslate2 runs well. Env vars override the choice for experiments:

    KIMMI_STT_DEVICE        cuda | cpu | auto (default)
    KIMMI_STT_COMPUTE_TYPE  float16 | int8 | int8_float16 | ... (default per device)
    KIMMI_TTS_PROVIDERS     comma-separated onnxruntime providers, in order
"""
from __future__ import annotations

import os
import sys
from functools import lru_cache
from typing import List, Tuple

IS_WINDOWS = sys.platform == "win32"
IS_MACOS = sys.platform == "darwin"

_DEFAULT_COMPUTE_TYPE = {"cuda": "float16", "cpu": "int8"}


def _env(name: str) -> str:
    return (os.environ.get(name) or "").strip()


@lru_cache(maxsize=1)
def cuda_available() -> bool:
    """True when CTranslate2 (the Whisper backend) can see a CUDA device."""
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:  # noqa: BLE001
        return False


def stt_device() -> Tuple[str, str]:
    """(device, compute_type) for faster-whisper."""
    device = _env("KIMMI_STT_DEVICE").lower() or "auto"
    if device == "auto":
        device = "cuda" if cuda_available() else "cpu"
    compute_type = _env("KIMMI_STT_COMPUTE_TYPE") or _DEFAULT_COMPUTE_TYPE.get(device, "default")
    return device, compute_type


def tts_providers() -> List[str]:
    """onnxruntime providers for Kokoro, best first, CPU always last.

    CUDA when this onnxruntime build has it (onnxruntime-gpu on Windows).
    CoreML is not added automatically on macOS: it only helps if it really is
    faster for Kokoro, so it is opt-in through KIMMI_TTS_PROVIDERS until measured.
    """
    custom = _env("KIMMI_TTS_PROVIDERS")
    if custom:
        wanted = [p.strip() for p in custom.split(",") if p.strip()]
    else:
        wanted = ["CUDAExecutionProvider"]

    try:
        import onnxruntime as ort

        available = set(ort.get_available_providers())
    except Exception:  # noqa: BLE001
        available = set()

    providers = [p for p in wanted if p in available and p != "CPUExecutionProvider"]
    providers.append("CPUExecutionProvider")
    return providers


def describe() -> str:
    """One line for the boot log."""
    device, compute_type = stt_device()
    return (
        f"platform={sys.platform} stt={device}/{compute_type} "
        f"tts={','.join(tts_providers())}"
    )
