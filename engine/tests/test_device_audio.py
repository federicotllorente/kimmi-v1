"""Checks device_audio.py against a fake ESP32 (a plain TCP client).

    python tests/test_device_audio.py        (from the engine folder)

No audio hardware, models or network needed: it runs on localhost in ~15 s.
"""
from __future__ import annotations

import os
import socket
import struct
import sys
import threading
import time
from typing import Callable, List, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from device_audio import (  # noqa: E402
    DEVICE_SAMPLE_RATE,
    MAX_PAYLOAD,
    TYPE_ALIVE,
    TYPE_AUDIO,
    TYPE_CLEAR,
    TYPE_HELLO,
    TYPE_PING,
    DeviceAudioLink,
    DeviceSink,
    FrameReader,
    RoutedSink,
    encode_frame,
    to_device_pcm,
)

checks = 0
failures: List[str] = []


def check(name: str, condition: bool) -> None:
    global checks
    checks += 1
    if not condition:
        failures.append(name)
        print(f"  FAILED: {name}")


def wait_for(condition: Callable[[], bool], timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


def tone(seconds: float, rate: int, frequency: float = 440.0, amplitude: float = 0.5) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (amplitude * np.sin(2 * np.pi * frequency * t)).astype(np.float32)


def dominant_frequency(samples: np.ndarray, rate: int) -> float:
    spectrum = np.abs(np.fft.rfft(samples.astype(np.float64) * np.hanning(samples.size)))
    return float(np.argmax(spectrum) * rate / samples.size)


class FakeDevice:
    """What the ESP32 does on the wire: connect, say hello, collect frames."""

    def __init__(self, port: int, rate: int = DEVICE_SAMPLE_RATE, version: int = 1, hello: bool = True) -> None:
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=2)
        self.sock.settimeout(0.2)
        self.frames: List[Tuple[float, int, bytes]] = []
        self.lock = threading.Lock()
        self.closed_by_peer = False
        self._reader = FrameReader()
        self._alive_every = 0.0
        self._stop = False
        if hello:
            self.send(TYPE_HELLO, bytes([version]) + struct.pack(">I", rate))
        threading.Thread(target=self._loop, daemon=True).start()

    def send(self, kind: int, payload: bytes = b"") -> None:
        self.sock.sendall(encode_frame(kind, payload))

    def send_alive_every(self, seconds: float) -> None:
        self._alive_every = seconds

    def _loop(self) -> None:
        last_alive = time.monotonic()
        while not self._stop:
            if self._alive_every and time.monotonic() - last_alive >= self._alive_every:
                last_alive = time.monotonic()
                try:
                    self.send(TYPE_ALIVE)
                except OSError:
                    return
            try:
                data = self.sock.recv(4096)
            except socket.timeout:
                continue
            except OSError:
                self.closed_by_peer = True
                return
            if not data:
                self.closed_by_peer = True
                return
            frames = self._reader.feed(data)
            now = time.monotonic()
            with self.lock:
                for kind, payload in frames:
                    self.frames.append((now, kind, payload))

    def of_kind(self, kind: int) -> List[Tuple[float, bytes]]:
        with self.lock:
            return [(t, p) for t, k, p in self.frames if k == kind]

    def audio(self) -> np.ndarray:
        data = b"".join(p for _, p in self.of_kind(TYPE_AUDIO))
        return np.frombuffer(data, dtype="<i2")

    def close(self) -> None:
        self._stop = True
        try:
            self.sock.close()
        except OSError:
            pass


class FakeLocal:
    """Stands in for the PC speakers' AudioSink."""

    sample_rate = 24000
    blocksize = 512

    def __init__(self) -> None:
        self.enqueued = 0

    def start(self) -> bool:
        return True

    def close(self) -> None:
        pass

    def reset_first_audio(self) -> None:
        pass

    def has_emitted_audio(self) -> bool:
        return False

    def enqueue(self, waveform: np.ndarray, notify: bool = True) -> None:
        self.enqueued += 1

    def pending_seconds(self) -> float:
        return 0.0

    def flush_with_fade(self, fade_ms: int) -> None:
        pass

    def wait_drain(self, timeout=None) -> bool:
        return True


def test_frames() -> None:
    print("frames")
    frames = [(TYPE_AUDIO, bytes(range(200))), (TYPE_CLEAR, b""), (TYPE_PING, b""), (TYPE_AUDIO, b"\x01\x02")]
    stream = b"".join(encode_frame(k, p) for k, p in frames)
    reader = FrameReader()
    got: List[Tuple[int, bytes]] = []
    for byte in stream:  # the worst case: one byte at a time
        got += reader.feed(bytes([byte]))
    check("byte by byte gives the same frames", got == frames)
    got = FrameReader().feed(stream)
    check("all at once gives the same frames", got == frames)
    reader = FrameReader()
    first = reader.feed(stream[:7]) + reader.feed(stream[7:300])
    check("split anywhere", first == frames[:len(first)] and len(first) >= 1)
    try:
        FrameReader().feed(bytes([TYPE_AUDIO]) + struct.pack(">H", MAX_PAYLOAD + 1) + b"x")
        check("oversize frame is refused", False)
    except ValueError:
        check("oversize frame is refused", True)
    try:
        encode_frame(TYPE_AUDIO, bytes(MAX_PAYLOAD + 1))
        check("oversize payload is refused", False)
    except ValueError:
        check("oversize payload is refused", True)
    check("max payload is accepted", len(encode_frame(TYPE_AUDIO, bytes(MAX_PAYLOAD))) == MAX_PAYLOAD + 3)


def test_conversion() -> None:
    print("24 kHz -> 16 kHz conversion")
    pcm = to_device_pcm(tone(1.0, 24000, 440.0, 0.5), 24000)
    check("length is 2/3", abs(pcm.size - 16000) <= 2)
    check("dtype is little-endian int16", pcm.dtype == np.dtype("<i2"))
    check("pitch is kept", abs(dominant_frequency(pcm, 16000) - 440.0) < 3.0)
    check("level is kept", abs(int(np.abs(pcm).max()) - 16383) < 600)
    # Content above the device's 8 kHz limit must be filtered out, not folded back
    high = to_device_pcm(tone(1.0, 24000, 10000.0, 0.5), 24000)
    check("10 kHz does not alias", int(np.abs(high[200:-200]).max()) < 600)
    loud = to_device_pcm(np.array([2.0, -2.0, 0.5], dtype=np.float32), 16000)
    check("clipping instead of wrapping", loud[0] == 32767 and loud[1] == -32768)
    check("empty stays empty", to_device_pcm(np.zeros(0, dtype=np.float32), 24000).size == 0)


def test_handshake() -> None:
    print("handshake")
    link = DeviceAudioLink(host="127.0.0.1", port=0)
    check("link starts", link.start())
    check("not connected at first", not link.connected)
    check("send without device fails", not link.send_audio(b"\x00\x00") and not link.send_clear())

    device = FakeDevice(link.port)
    check("device is accepted", wait_for(lambda: link.connected))
    device.close()
    check("closing the device is noticed", wait_for(lambda: not link.connected))

    wrong_rate = FakeDevice(link.port, rate=44100)
    check("wrong sample rate is refused", wait_for(lambda: wrong_rate.closed_by_peer) and not link.connected)
    wrong_version = FakeDevice(link.port, version=9)
    check("wrong version is refused", wait_for(lambda: wrong_version.closed_by_peer) and not link.connected)
    silent = FakeDevice(link.port, hello=False)
    check("no hello: refused after a few seconds", wait_for(lambda: silent.closed_by_peer, 5.0) and not link.connected)
    link.close()


def test_streaming() -> None:
    print("streaming")
    link = DeviceAudioLink(host="127.0.0.1", port=0)
    link.start()
    device = FakeDevice(link.port)
    wait_for(lambda: link.connected)

    firsts: List[int] = []
    sink = DeviceSink(link, 24000, on_first_audio=lambda: firsts.append(1))
    sink.start()
    seconds = 0.8
    started = time.monotonic()
    sink.enqueue(tone(seconds, 24000), notify=True)
    check("pending counts the queued audio", 0.5 < sink.pending_seconds() <= seconds + 0.01)

    wait_for(lambda: device.audio().size > 0, 1.0)
    first_at = device.of_kind(TYPE_AUDIO)[0][0]
    check("audio starts right away", first_at - started < 0.15)
    time.sleep(0.15)
    # 0.15 s after the start the device may hold at most LEAD + 0.15 s of audio (plus a chunk)
    early = device.audio().size / DEVICE_SAMPLE_RATE
    check(f"it does not flood the device ({early:.2f} s sent after 0.15 s)", early < 0.15 + DeviceSink.LEAD_SECONDS + 0.1)

    check("wait_drain finishes", sink.wait_drain(timeout=5.0))
    elapsed = time.monotonic() - started
    check(f"drain takes about the audio's length ({elapsed:.2f} s)", seconds - 0.05 < elapsed < seconds + 0.4)
    received = device.audio()
    check("all the audio arrives", abs(received.size - seconds * DEVICE_SAMPLE_RATE) < 60)
    check("pitch survives the trip", abs(dominant_frequency(received, DEVICE_SAMPLE_RATE) - 440.0) < 4.0)
    check("first-audio callback fired once", firsts == [1])
    check("nothing pending afterwards", sink.pending_seconds() < 0.01)

    # A second utterance after silence starts a new stretch, again right away
    before = device.audio().size
    mark = time.monotonic()
    sink.enqueue(tone(0.3, 24000), notify=False)
    wait_for(lambda: device.audio().size > before, 1.0)
    check("a new utterance starts right away", time.monotonic() - mark < 0.15)
    check("notify=False does not fire the callback", firsts == [1])
    sink.wait_drain(timeout=3.0)

    # Interruption: CLEAR reaches the device and the audio stops
    sink.reset_first_audio()
    size_before = device.audio().size
    sink.enqueue(tone(4.0, 24000), notify=True)
    time.sleep(0.4)
    sink.flush_with_fade(100)
    check("device is told to clear", wait_for(lambda: len(device.of_kind(TYPE_CLEAR)) == 1, 1.0))
    size_after_flush = device.audio().size
    time.sleep(0.4)
    check("no audio after the flush", device.audio().size == size_after_flush)
    check("nothing pending after the flush", sink.pending_seconds() < 0.01)
    sent = (size_after_flush - size_before) / DEVICE_SAMPLE_RATE
    check(f"far less than 4 s was sent ({sent:.2f} s)", 0.3 < sent < 1.0)

    # Big writes are split into frames the device can hold
    link.send_audio(bytes(10000))
    check("big payloads are split", wait_for(lambda: sum(len(p) for _, p in device.of_kind(TYPE_AUDIO)) >= size_after_flush * 2 + 10000))
    check("no frame is over the limit", all(len(p) <= MAX_PAYLOAD for _, p in device.of_kind(TYPE_AUDIO)))

    sink.close()
    device.close()
    link.close()


def test_routing() -> None:
    print("routing")
    link = DeviceAudioLink(host="127.0.0.1", port=0)
    local = FakeLocal()
    routed = RoutedSink(local, link)
    routed.start()
    check("sample_rate comes from the PC sink", routed.sample_rate == 24000)
    try:
        routed._nothing_here  # noqa: B018
        check("missing private attributes raise", False)
    except AttributeError:
        check("missing private attributes raise", True)

    routed.enqueue(tone(0.1, 24000))
    check("no device: audio goes to the PC", local.enqueued == 1)

    device = FakeDevice(link.port)
    wait_for(lambda: link.connected)
    routed.enqueue(tone(0.2, 24000))
    check("device connected: audio goes to it", wait_for(lambda: device.audio().size > 0, 1.0))
    check("and not to the PC", local.enqueued == 1)
    routed.wait_drain(timeout=3.0)

    device.close()
    wait_for(lambda: not link.connected)
    routed.enqueue(tone(0.1, 24000))
    check("device gone: back to the PC", local.enqueued == 2)

    second = FakeDevice(link.port)
    wait_for(lambda: link.connected)
    first_audio = second.audio().size
    routed.enqueue(tone(0.2, 24000))
    check("it reconnects", wait_for(lambda: second.audio().size > first_audio, 1.0))

    # A new device replaces the old one
    third = FakeDevice(link.port)
    check("the old device is dropped", wait_for(lambda: second.closed_by_peer, 2.0))
    check("the new one is connected", link.connected)
    routed.enqueue(tone(0.2, 24000))
    check("audio goes to the new one", wait_for(lambda: third.audio().size > 0, 1.0))
    routed.wait_drain(timeout=3.0)

    third.close()
    routed.close()


def test_keepalive() -> None:
    print("keep-alive")
    link = DeviceAudioLink(host="127.0.0.1", port=0, ping_seconds=0.2, dead_after_seconds=0.9)
    link.start()
    device = FakeDevice(link.port)
    wait_for(lambda: link.connected)
    time.sleep(0.8)
    check("the PC pings the device", len(device.of_kind(TYPE_PING)) >= 2)
    check("a silent device is dropped", wait_for(lambda: not link.connected, 2.0))
    device.close()

    alive = FakeDevice(link.port)
    alive.send_alive_every(0.2)
    wait_for(lambda: link.connected)
    time.sleep(2.0)
    check("a device that answers stays connected", link.connected)
    alive.close()
    link.close()


def main() -> int:
    test_frames()
    test_conversion()
    test_handshake()
    test_streaming()
    test_routing()
    test_keepalive()
    print(f"\n{checks} checks, {len(failures)} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
