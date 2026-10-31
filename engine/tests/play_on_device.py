"""Plays a sound on the ESP32 touch device without running Kimmi.

    python tests/play_on_device.py              a short test melody
    python tests/play_on_device.py voice.wav    any 16-bit WAV file (mono or stereo)

It uses the same code as Kimmi (device_audio.py): it listens on the device's
port, waits for the ESP32 to connect and sends the sound. Stop Kimmi's engine
first: both want the same port.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import wave
from typing import Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from device_audio import DEFAULT_PORT, DeviceAudioLink, DeviceSink  # noqa: E402

MELODY_RATE = 24000  # what Kokoro, Kimmi's voice, produces


def load_wav(path: str) -> Tuple[np.ndarray, int]:
    with wave.open(path, "rb") as wav:
        if wav.getsampwidth() != 2:
            raise SystemExit(f"{path}: only 16-bit WAV files are supported")
        rate = wav.getframerate()
        channels = wav.getnchannels()
        data = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, rate


def melody(rate: int = MELODY_RATE) -> np.ndarray:
    """C-E-G-C, a pause, then a sweep from 300 Hz to 3 kHz: enough to hear if anything is wrong."""
    parts = []
    for frequency in (523.25, 659.25, 783.99, 1046.50):
        t = np.arange(int(0.25 * rate)) / rate
        envelope = np.minimum(1.0, np.minimum(t, 0.25 - t) / 0.02)  # 20 ms fades: no clicks
        parts.append(0.5 * envelope * np.sin(2 * np.pi * frequency * t))
    parts.append(np.zeros(int(0.4 * rate)))
    t = np.arange(int(1.5 * rate)) / rate
    sweep = np.sin(2 * np.pi * (300 * t + (3000 - 300) / (2 * 1.5) * t * t))
    parts.append(0.4 * sweep * np.minimum(1.0, np.minimum(t, 1.5 - t) / 0.05))
    return np.concatenate(parts).astype(np.float32)


def run(port: int, wav_path: Optional[str], wait_seconds: float) -> int:
    samples, rate = load_wav(wav_path) if wav_path else (melody(), MELODY_RATE)
    link = DeviceAudioLink(port=port)
    if not link.start():
        print("Is Kimmi's engine running? Stop it first.")
        return 1
    sink = DeviceSink(link, rate)
    sink.start()
    try:
        print(f"Waiting for the ESP32 (up to {wait_seconds:.0f} s)...")
        deadline = time.monotonic() + wait_seconds
        while not link.connected:
            if time.monotonic() > deadline:
                print("No device connected. Check the firewall rule, MQTT_HOST in secrets.h and the ESP32's serial monitor.")
                return 2
            time.sleep(0.1)
        print(f"Playing {samples.size / rate:.1f} s of sound...")
        sink.enqueue(samples)
        sink.wait_drain(timeout=samples.size / rate + 10.0)
        print("Done.")
        return 0
    finally:
        sink.close()
        link.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("wav", nargs="?", help="a 16-bit WAV file (default: a test melody)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--wait", type=float, default=60.0, help="seconds to wait for the device")
    args = parser.parse_args()
    return run(args.port, args.wav, args.wait)


if __name__ == "__main__":
    sys.exit(main())
