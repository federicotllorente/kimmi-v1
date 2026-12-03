"""Checks device_audio.py against a fake ESP32 (a plain TCP client).

    python tests/test_device_audio.py        (from the engine folder)

No audio hardware, models or network needed: it runs on localhost in ~15 s.
"""
from __future__ import annotations

import contextlib
import io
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
    CAPABILITY_MIC,
    MAX_PAYLOAD,
    TYPE_ALIVE,
    TYPE_AUDIO,
    TYPE_CLEAR,
    TYPE_HELLO,
    TYPE_MIC,
    TYPE_PING,
    DeviceAudioLink,
    DeviceSink,
    FrameReader,
    MicQueue,
    RoutedMicStream,
    RoutedSink,
    encode_frame,
    routed_mic,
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

    def __init__(
        self,
        port: int,
        rate: int = DEVICE_SAMPLE_RATE,
        version: int = 1,
        hello: bool = True,
        capabilities: int = None,
        right_behind_hello: bytes = b"",
        reading: bool = True,
    ) -> None:
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=2)
        self.sock.settimeout(0.2)
        self.frames: List[Tuple[float, int, bytes]] = []
        self.lock = threading.Lock()
        self.closed_by_peer = False
        self._reader = FrameReader()
        self._alive_every = 0.0
        self._stop = False
        if hello:
            payload = bytes([version]) + struct.pack(">I", rate)
            if capabilities is not None:
                payload += bytes([capabilities])  # an old device sends 5 bytes and no capabilities
            # Anything in `right_behind_hello` travels in the same TCP segment
            self.sock.sendall(encode_frame(TYPE_HELLO, payload) + right_behind_hello)
        if reading:
            self.start_reading()

    def start_reading(self) -> None:
        threading.Thread(target=self._loop, daemon=True).start()

    def send(self, kind: int, payload: bytes = b"") -> None:
        self.sock.sendall(encode_frame(kind, payload))

    def send_mic(self, samples: np.ndarray) -> None:
        self.send(TYPE_MIC, samples.astype("<i2").tobytes())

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


class FakeLocalMic:
    """Stands in for a PyAudio input stream (the PC microphone)."""

    def __init__(self) -> None:
        self.backlog = 0  # frames "waiting in the driver"
        self.reads = 0
        self.closed = False

    def read(self, frames: int, exception_on_overflow: bool = False) -> bytes:
        self.reads += 1
        self.backlog = max(0, self.backlog - frames)
        return b"\x07\x00" * frames  # every sample is 7: easy to recognize

    def get_read_available(self) -> int:
        return self.backlog

    def stop_stream(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


def samples_of(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype="<i2")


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


def test_microphone() -> None:
    print("microphone")
    # The queue: exact reads, silence for what is missing, bounded memory
    queue = MicQueue(max_seconds=0.5)
    queue.push(np.arange(100, dtype="<i2").tobytes())
    check("queue counts frames", queue.available_frames() == 100)
    first = samples_of(queue.read(60, 0.1))
    check("queue returns the oldest samples first", list(first) == list(range(60)))
    started = time.monotonic()
    rest = samples_of(queue.read(100, 0.2))
    check("a short read waits, then pads with silence", 0.15 < time.monotonic() - started < 0.5)
    check("padding is zeros after the real samples", list(rest[:40]) == list(range(60, 100)) and not rest[40:].any())
    queue.push(np.arange(20000, dtype="<i2").tobytes())  # 1.25 s into a 0.5 s queue
    check("the queue keeps only the newest audio", queue.available_frames() == 8000)
    check("...the newest, not the oldest", samples_of(queue.read(1, 0.1))[0] == (20000 - 8000) % 32768)

    link = DeviceAudioLink(host="127.0.0.1", port=0)
    link.start()

    # No device: the PC microphone, exactly as before
    check("without a link the stream is returned untouched", routed_mic(object(), None) is not None)
    local = FakeLocalMic()
    check("no link: routed_mic returns the very same stream", routed_mic(local, None) is local)
    stream = routed_mic(local, link, grace_seconds=0.4)
    check("with a link it is wrapped", isinstance(stream, RoutedMicStream))
    check("no device: reads come from the PC", samples_of(stream.read(160))[0] == 7 and local.reads == 1)
    local.backlog = 3000
    check("no device: availability is the PC's", stream.get_read_available() == 3000)

    # A device without the microphone capability (old firmware): the PC microphone stays
    old = FakeDevice(link.port)  # 5-byte hello
    wait_for(lambda: link.connected)
    check("old device: connected", link.connected)
    check("old device: no microphone available", not link.mic_available)
    local.reads = 0
    check("old device: reads still come from the PC", samples_of(stream.read(160))[0] == 7 and local.reads == 1)
    old.close()
    wait_for(lambda: not link.connected)

    # A device with a microphone
    device = FakeDevice(link.port, capabilities=CAPABILITY_MIC)
    check("device with microphone is announced", wait_for(lambda: link.mic_available))
    local.backlog = 4000  # what piled up in the PC's driver while we were not reading it
    local.reads = 0
    started = time.monotonic()
    silence = samples_of(stream.read(160))  # the first read switches over and waits (nothing sent yet)
    check("switching: the stalled device gives silence, after a wait", not silence.any() and 0.2 < time.monotonic() - started < 0.8)
    check("switching: the PC microphone was not read", local.reads == 0)

    tone_samples = (np.sin(np.arange(2560) * 0.1) * 12000).astype("<i2")
    for at in range(0, 2560, 320):  # 8 frames of 20 ms
        device.send_mic(tone_samples[at:at + 320])
    got = np.concatenate([samples_of(stream.read(1280)), samples_of(stream.read(1280))])
    check("the device's samples arrive exactly", np.array_equal(got, tone_samples))
    check("availability is the device's", stream.get_read_available() == 0)

    # Two consumers (the main loop and the barge-in monitor) both hear everything
    second = routed_mic(FakeLocalMic(), link)
    second.read(1)  # switches over (and clears its queue)
    stream.read(1)
    block = (np.arange(640) % 1000).astype("<i2")
    device.send_mic(block[:320])
    device.send_mic(block[320:])
    a = samples_of(stream.read(640))
    b = samples_of(second.read(640))
    check("both consumers get all the audio", np.array_equal(a, block) and np.array_equal(b, block))

    # What the real device does: a continuous stream of 20 ms frames, in real time,
    # read in the 80 ms blocks the wake word detector uses. No gaps, no invented silence.
    stream.read(1)  # empty what is left
    stream._queue.clear()
    total = 1280 * 20  # 1.6 s
    long_tone = (np.sin(np.arange(total) * 0.05) * 9000).astype("<i2")

    def feed() -> None:
        next_at = time.monotonic()
        for at in range(0, total, 320):
            device.send_mic(long_tone[at:at + 320])
            next_at += 0.020
            time.sleep(max(0.0, next_at - time.monotonic()))

    feeder = threading.Thread(target=feed, daemon=True)
    started = time.monotonic()
    feeder.start()
    pieces = [samples_of(stream.read(1280)) for _ in range(20)]
    elapsed = time.monotonic() - started
    heard = np.concatenate(pieces)
    check("a real-time stream arrives without gaps", np.array_equal(heard, long_tone))
    check(f"reads are paced by the device ({elapsed:.2f} s for 1.6 s of audio)", 1.5 < elapsed < 2.2)
    feeder.join()

    # A stalled device: silence at about real time, so VAD and timers keep working
    started = time.monotonic()
    quiet = samples_of(stream.read(1280))  # 80 ms of audio that never comes
    waited = time.monotonic() - started
    check(f"a stalled device gives silence ({waited:.2f} s)", not quiet.any() and 0.3 < waited < 0.8)

    # The device goes away: the next read is the PC's, and its old backlog is thrown away
    local.reads = 0
    local.backlog = 2048
    device.close()
    wait_for(lambda: not link.mic_available)
    result = samples_of(stream.read(160))
    for _ in range(40):  # the grace period (0.4 s here) comes first: silence
        if result.any():
            break
        result = samples_of(stream.read(160))
    check("device gone: back to the PC microphone", result[0] == 7)
    check("the PC's stale backlog was discarded", local.backlog == 0 and local.reads >= 4)

    # Audio sent right behind the hello, in the same TCP segment, is not lost
    watcher = link.subscribe_mic()
    behind = FakeDevice(
        link.port,
        capabilities=CAPABILITY_MIC,
        right_behind_hello=encode_frame(TYPE_MIC, np.ones(320, dtype="<i2").tobytes()),
    )
    check("audio behind the hello is delivered", wait_for(lambda: watcher.available_frames() == 320, 2.0))
    # Half a sample can't be played: odd payloads lose their last byte
    watcher.clear()
    behind.send(TYPE_MIC, bytes(641))
    check("an odd payload is cut to whole samples", wait_for(lambda: watcher.available_frames() == 320, 2.0))
    # A device that sends microphone audio it never announced is ignored
    link.unsubscribe_mic(watcher)

    # Closing a stream unsubscribes it
    subscribers = len(link._mic_hub._queues)
    stream.close()
    check("closing a stream unsubscribes it", len(link._mic_hub._queues) == subscribers - 1)
    second.close()
    behind.close()
    link.close()

    # Audio from a device that never announced a microphone does not reach the queues
    link = DeviceAudioLink(host="127.0.0.1", port=0)
    link.start()
    watcher = link.subscribe_mic()
    liar = FakeDevice(link.port)  # 5-byte hello: no microphone
    wait_for(lambda: link.connected)
    liar.send_mic(np.ones(320, dtype="<i2"))
    time.sleep(0.3)
    check("unannounced microphone audio is ignored", watcher.available_frames() == 0)
    liar.close()
    link.close()


def test_grace_and_reasons() -> None:
    print("grace period, reasons and send tolerance")
    link = DeviceAudioLink(host="127.0.0.1", port=0)
    link.start()

    # The device drops: silence at real-time pace for the grace period, then the PC
    local = FakeLocalMic()
    stream = routed_mic(local, link, grace_seconds=0.6)
    device = FakeDevice(link.port, capabilities=CAPABILITY_MIC)
    wait_for(lambda: link.mic_available)
    stream.read(160)
    local.reads = 0
    device.close()
    wait_for(lambda: not link.connected)
    started = time.monotonic()
    silent = 0
    while time.monotonic() - started < 3.0:
        chunk = samples_of(stream.read(1600))  # 100 ms of audio
        if chunk.any():
            break
        silent += 1
    elapsed = time.monotonic() - started
    check(f"grace: silence for about the grace period ({elapsed:.2f} s)", 0.5 < elapsed < 1.1 and 4 <= silent <= 9)
    check("grace: the PC microphone is not touched during it, then takes over", local.reads == 1 and chunk[0] == 7)

    # The device comes back within the grace period: no jump to the PC at all
    local2 = FakeLocalMic()
    stream2 = routed_mic(local2, link, grace_seconds=2.0)
    first = FakeDevice(link.port, capabilities=CAPABILITY_MIC)
    wait_for(lambda: link.mic_available)
    stream2.read(160)
    first.close()
    wait_for(lambda: not link.connected)
    holder = {}

    def come_back() -> None:
        time.sleep(0.4)
        holder["device"] = FakeDevice(link.port, capabilities=CAPABILITY_MIC)
        wait_for(lambda: link.mic_available)
        for _ in range(100):  # then it talks, until the test closes it
            try:
                holder["device"].send_mic(np.full(320, 5, dtype="<i2"))
            except OSError:
                return
            time.sleep(0.02)

    threading.Thread(target=come_back, daemon=True).start()
    started = time.monotonic()
    heard_device = False
    while time.monotonic() - started < 1.5:
        chunk = samples_of(stream2.read(800))
        heard_device = heard_device or bool((chunk == 5).sum() > 400)
    check("reconnected in time: the device's audio is heard again", heard_device)
    check("reconnected in time: the PC microphone was never used", local2.reads == 0)
    holder["device"].close()
    stream.close()
    stream2.close()
    link.close()

    # Every drop says why, and how long the connection lasted
    link = DeviceAudioLink(host="127.0.0.1", port=0, ping_seconds=0.2, dead_after_seconds=0.9)
    link.start()
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        closing = FakeDevice(link.port, capabilities=CAPABILITY_MIC)
        wait_for(lambda: link.connected)
        closing.close()
        wait_for(lambda: not link.connected)
        silent_device = FakeDevice(link.port, capabilities=CAPABILITY_MIC)  # never says anything else
        wait_for(lambda: link.connected)
        wait_for(lambda: not link.connected, 3.0)
        a = FakeDevice(link.port, capabilities=CAPABILITY_MIC)
        a.send_alive_every(0.2)
        wait_for(lambda: link.connected)
        b = FakeDevice(link.port, capabilities=CAPABILITY_MIC)
        time.sleep(0.5)
        a.close()
        b.close()
        silent_device.close()
        link.close()
    text = log.getvalue()
    check("a closed connection says it was closed by the device", "closed by the device" in text)
    check("a silent device says it sent nothing", "it sent nothing for 0.9 s" in text)
    check("the log says how long the connection lasted", "disconnected after " in text and " s: " in text)
    check("a replaced connection says so", "was replaced by a new one" in text)

    # A device that is slow to read must not cost the connection...
    for timeout, survives in ((3.0, True), (0.3, False)):
        link = DeviceAudioLink(host="127.0.0.1", port=0, send_timeout_seconds=timeout)
        link.start()
        slow = FakeDevice(link.port, capabilities=CAPABILITY_MIC, reading=False)
        wait_for(lambda: link.connected)
        sender = threading.Thread(target=lambda: link.send_audio(bytes(4_000_000)), daemon=True)
        sender.start()
        time.sleep(1.2)  # the sender is stuck: the device is not reading
        slow.start_reading()
        sender.join(timeout=15.0)
        check(
            f"send timeout {timeout:g} s: a device that stops reading for 1.2 s "
            f"{'stays connected' if survives else 'is given up'}",
            link.connected == survives,
        )
        if survives:
            check("...and everything arrives", wait_for(lambda: sum(len(p) for _, p in slow.of_kind(TYPE_AUDIO)) == 4_000_000, 10.0))
        slow.close()
        link.close()


def main() -> int:
    test_frames()
    test_conversion()
    test_handshake()
    test_streaming()
    test_routing()
    test_keepalive()
    test_microphone()
    test_grace_and_reasons()
    print(f"\n{checks} checks, {len(failures)} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
