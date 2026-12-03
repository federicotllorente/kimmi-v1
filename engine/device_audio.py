"""Kimmi's voice and ears on the ESP32 touch device (see touch-screen-esp32-test).

While the device is connected, everything Kimmi says plays on its speaker and
the PC stays silent, and what the device's microphone hears is what Kimmi
listens to; when it is not connected, the PC's speakers and microphone are used,
exactly as before. The decision is taken for every chunk of audio, so
unplugging the device in the middle of a sentence only affects what comes next.

Wire format: one TCP connection, the device connects to the PC (default port
8765). Both directions use the same frames:

    type (1 byte) | payload length (2 bytes, big endian) | payload

    device -> PC   0x80 HELLO   protocol version (1 byte) + sample rate (4 bytes, big endian)
                                + capabilities (1 byte, optional: bit 0 = sends microphone audio)
                                first frame after connecting; the rate must be 16000
                   0x81 MIC     16-bit little-endian mono PCM at 16 kHz, continuous (the device
                                sends zeros while its own speaker is playing, so the stream
                                never has gaps)
                   0x82 ALIVE   keep-alive, empty, every ~2 s
    PC -> device   0x01 AUDIO   16-bit little-endian mono PCM at 16 kHz
                   0x02 CLEAR   stop and forget what is buffered (barge-in)
                   0x03 PING    keep-alive, empty, every ~2 s

Either side drops the connection when nothing arrives for a few seconds, so a
device that is powered off does not leave Kimmi talking to nobody. Every drop
says why in the log, and how long the connection had lasted.
"""
from __future__ import annotations

import math
import select
import socket
import struct
import threading
import time
from collections import deque
from typing import Any, Callable, Deque, List, Optional, Tuple

import numpy as np

DEVICE_SAMPLE_RATE = 16000
PROTOCOL_VERSION = 1
DEFAULT_PORT = 8765

TYPE_AUDIO = 0x01
TYPE_CLEAR = 0x02
TYPE_PING = 0x03
TYPE_HELLO = 0x80
TYPE_MIC = 0x81
TYPE_ALIVE = 0x82

CAPABILITY_MIC = 0x01  # in HELLO: the device sends microphone audio

_HEADER = struct.Struct(">BH")
MAX_PAYLOAD = 4096


def encode_frame(kind: int, payload: bytes = b"") -> bytes:
    if len(payload) > MAX_PAYLOAD:
        raise ValueError(f"payload of {len(payload)} bytes is over the {MAX_PAYLOAD} limit")
    return _HEADER.pack(kind, len(payload)) + payload


class FrameReader:
    """Cuts a byte stream into frames. The data may arrive in any pieces."""

    def __init__(self) -> None:
        self._buffer = bytearray()

    def feed(self, data: bytes) -> List[Tuple[int, bytes]]:
        """Returns the frames completed by `data`. Raises ValueError on garbage."""
        self._buffer += data
        frames: List[Tuple[int, bytes]] = []
        while len(self._buffer) >= _HEADER.size:
            kind, length = _HEADER.unpack_from(self._buffer)
            if length > MAX_PAYLOAD:
                raise ValueError(f"frame of {length} bytes is over the {MAX_PAYLOAD} limit")
            end = _HEADER.size + length
            if len(self._buffer) < end:
                break
            frames.append((kind, bytes(self._buffer[_HEADER.size:end])))
            del self._buffer[:end]
        return frames


def to_device_pcm(waveform: np.ndarray, source_rate: int) -> np.ndarray:
    """Float samples at `source_rate` -> 16-bit PCM at the device's 16 kHz."""
    samples = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if source_rate != DEVICE_SAMPLE_RATE and samples.size:
        factor = math.gcd(source_rate, DEVICE_SAMPLE_RATE)
        try:
            from scipy.signal import resample_poly

            samples = resample_poly(samples, DEVICE_SAMPLE_RATE // factor, source_rate // factor)
        except ImportError:
            # Without scipy: a crude resample. Kokoro's 24 kHz has content above the
            # device's 8 kHz limit that folds back as a faint hiss; install scipy.
            from audio_out import linear_resample

            samples = linear_resample(samples, source_rate, DEVICE_SAMPLE_RATE)
    return np.clip(np.asarray(samples) * 32767.0, -32768, 32767).astype("<i2")


class MicQueue:
    """Microphone audio from the device, waiting for ONE consumer to read it.

    Kimmi's engine reads the microphone from two places at the same time (the
    main loop and the barge-in monitor). With a PC microphone each opens its
    own stream and both get everything. The device has one microphone, so every
    consumer gets its own queue, and the link puts each chunk in all of them.
    """

    BYTES_PER_FRAME = 2  # 16-bit mono

    def __init__(self, max_seconds: float = 2.0) -> None:
        self._data = bytearray()
        self._cond = threading.Condition()
        self._max_bytes = int(max_seconds * DEVICE_SAMPLE_RATE) * self.BYTES_PER_FRAME

    def push(self, pcm: bytes) -> None:
        with self._cond:
            self._data += pcm
            overflow = len(self._data) - self._max_bytes
            if overflow > 0:
                del self._data[:overflow]  # a consumer that stalls loses the oldest audio
            self._cond.notify_all()

    def clear(self) -> None:
        with self._cond:
            self._data.clear()

    def available_frames(self) -> int:
        with self._cond:
            return len(self._data) // self.BYTES_PER_FRAME

    def read(self, frames: int, timeout: float) -> bytes:
        """Exactly `frames` samples. If they don't arrive in `timeout` seconds the
        missing part is silence, so whoever is reading keeps going."""
        wanted = frames * self.BYTES_PER_FRAME
        deadline = time.monotonic() + timeout
        with self._cond:
            while len(self._data) < wanted:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(timeout=remaining)
            taken = bytes(self._data[:wanted])
            del self._data[:wanted]
        return taken + bytes(wanted - len(taken))


class MicHub:
    """Hands every chunk of device microphone audio to all the queues."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._queues: List[MicQueue] = []

    def subscribe(self) -> MicQueue:
        queue = MicQueue()
        with self._lock:
            self._queues.append(queue)
        return queue

    def unsubscribe(self, queue: MicQueue) -> None:
        with self._lock:
            if queue in self._queues:
                self._queues.remove(queue)

    def publish(self, pcm: bytes) -> None:
        with self._lock:
            queues = list(self._queues)
        for queue in queues:
            queue.push(pcm)

    def clear(self) -> None:
        with self._lock:
            queues = list(self._queues)
        for queue in queues:
            queue.clear()


class DeviceAudioLink:
    """TCP server the ESP32 connects to. One device at a time: a new one replaces the old."""

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = DEFAULT_PORT,
        ping_seconds: float = 2.0,
        dead_after_seconds: float = 6.0,
        send_timeout_seconds: float = 3.0,
        on_change: Optional[Callable[[bool], None]] = None,
    ) -> None:
        self.host = host
        self.port = port
        self._ping_seconds = ping_seconds
        self._dead_after = dead_after_seconds
        # How long a send may wait for the device before the connection is given
        # up. The voice goes out at the speed of the sound and the device only
        # holds a few KB, so a Wi-Fi hiccup of half a second already makes sends
        # wait; that must not cost the connection.
        self._send_timeout = send_timeout_seconds
        self._on_change = on_change

        self._server: Optional[socket.socket] = None
        self._client: Optional[socket.socket] = None
        self._client_lock = threading.Lock()  # guards _client and _mic_capable
        self._send_lock = threading.Lock()  # one frame at a time on the wire
        self._closing = False
        self._mic_hub = MicHub()
        self._mic_capable = False  # the connected device announced a microphone
        self._connected_at = 0.0  # when the current connection started

    # -- lifecycle --

    def start(self) -> bool:
        """Start listening. Returns False (and logs) if the port can't be used."""
        if self._server is not None:
            return True
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            server.bind((self.host, self.port))
            server.listen(2)
        except OSError as exc:
            print(f"[Device audio]: cannot listen on {self.host}:{self.port} ({exc}); device output disabled", flush=True)
            server.close()
            return False
        self.port = server.getsockname()[1]  # useful when asked for port 0
        self._server = server
        self._closing = False
        threading.Thread(target=self._accept_loop, name="device-audio-accept", daemon=True).start()
        print(f"[Device audio]: waiting for the ESP32 on port {self.port}", flush=True)
        return True

    def close(self) -> None:
        self._closing = True
        server, self._server = self._server, None
        if server is not None:
            try:
                server.close()
            except OSError:
                pass
        self._drop(None, "the engine is closing")

    @property
    def connected(self) -> bool:
        with self._client_lock:
            return self._client is not None

    @property
    def mic_available(self) -> bool:
        """A device is connected and sends microphone audio."""
        with self._client_lock:
            return self._client is not None and self._mic_capable

    def subscribe_mic(self) -> MicQueue:
        """A queue that receives all the microphone audio from now on."""
        return self._mic_hub.subscribe()

    def unsubscribe_mic(self, queue: MicQueue) -> None:
        self._mic_hub.unsubscribe(queue)

    # -- sending --

    def send_audio(self, pcm: bytes) -> bool:
        """Send 16-bit PCM. Returns False if there is no device (or it just vanished)."""
        for start in range(0, len(pcm), MAX_PAYLOAD):
            if not self._send(TYPE_AUDIO, pcm[start:start + MAX_PAYLOAD]):
                return False
        return True

    def send_clear(self) -> bool:
        return self._send(TYPE_CLEAR)

    def _send(self, kind: int, payload: bytes = b"") -> bool:
        with self._client_lock:
            client = self._client
        if client is None:
            return False
        frame = encode_frame(kind, payload)
        try:
            with self._send_lock:
                client.sendall(frame)
            return True
        except OSError as exc:
            self._drop(client, f"could not send to it ({exc})")
            return False

    # -- connection handling --

    def _accept_loop(self) -> None:
        while not self._closing:
            server = self._server
            if server is None:
                return
            try:
                client, address = server.accept()
            except OSError:
                return
            threading.Thread(
                target=self._serve, args=(client, address), name="device-audio-client", daemon=True
            ).start()

    def _serve(self, client: socket.socket, address: Any) -> None:
        client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        client.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        client.settimeout(1.0)
        reader = FrameReader()

        accepted = self._handshake(client, reader, address)
        if accepted is None:
            try:
                client.close()
            except OSError:
                pass
            return
        capabilities, early_frames = accepted

        # Sends may wait this long; reading is paced separately with select()
        client.settimeout(self._send_timeout)
        # Wake up often enough to send pings and notice silence on time
        poll = min(1.0, max(0.05, min(self._ping_seconds, self._dead_after) / 4))

        # A new device replaces the old one
        with self._client_lock:
            previous, self._client = self._client, client
            self._mic_capable = bool(capabilities & CAPABILITY_MIC)
            self._connected_at = time.monotonic()
        self._mic_hub.clear()  # nothing left over from a previous device
        if previous is not None:
            print("[Device audio]: the previous connection was replaced by a new one", flush=True)
            try:
                previous.close()
            except OSError:
                pass
        microphone = "with microphone" if self._mic_capable else "without microphone"
        print(f"[Device audio]: ESP32 connected from {address[0]} ({microphone})", flush=True)
        self._notify(True)

        last_heard = time.monotonic()
        last_ping = last_heard
        reason = "the connection ended"
        self._handle_frames(client, early_frames)  # sent right behind the hello
        while not self._closing:
            with self._client_lock:
                if self._client is not client:
                    return  # replaced, or dropped from elsewhere
            now = time.monotonic()
            if now - last_heard > self._dead_after:
                reason = f"it sent nothing for {self._dead_after:g} s"
                break
            if now - last_ping >= self._ping_seconds:
                last_ping = now
                if not self._send(TYPE_PING):
                    return  # _send already dropped it, saying why
            try:
                readable, _, _ = select.select([client], [], [], poll)
            except (OSError, ValueError) as exc:
                reason = f"connection error ({exc})"
                break
            if not readable:
                continue
            try:
                data = client.recv(1024)
            except socket.timeout:
                continue
            except OSError as exc:
                reason = f"connection error ({exc})"
                break
            if not data:
                reason = "closed by the device"
                break
            try:
                frames = reader.feed(data)
            except ValueError as exc:
                reason = f"unreadable data ({exc})"
                break
            if frames:
                last_heard = time.monotonic()  # any frame proves it is alive
                self._handle_frames(client, frames)
        self._drop(client, reason)

    def _handle_frames(self, client: socket.socket, frames: List[Tuple[int, bytes]]) -> None:
        for kind, payload in frames:
            if kind == TYPE_MIC:
                with self._client_lock:
                    current = self._client is client and self._mic_capable
                if current:
                    self._mic_hub.publish(payload[: len(payload) & ~1])  # whole samples only
            # ALIVE (and anything unknown) only matters as proof of life

    def _handshake(
        self, client: socket.socket, reader: FrameReader, address: Any
    ) -> Optional[Tuple[int, List[Tuple[int, bytes]]]]:
        """Waits for HELLO. Returns (capabilities, frames that came behind it) or None."""
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not self._closing:
            try:
                data = client.recv(256)
            except socket.timeout:
                continue
            except OSError:
                return None
            if not data:
                return None
            try:
                frames = reader.feed(data)
            except ValueError:
                return None
            for position, (kind, payload) in enumerate(frames):
                if kind != TYPE_HELLO or len(payload) < 5:
                    continue
                version = payload[0]
                (rate,) = struct.unpack(">I", payload[1:5])
                if version != PROTOCOL_VERSION or rate != DEVICE_SAMPLE_RATE:
                    print(
                        f"[Device audio]: {address[0]} speaks protocol {version} at {rate} Hz; "
                        f"expected {PROTOCOL_VERSION} at {DEVICE_SAMPLE_RATE} Hz",
                        flush=True,
                    )
                    return None
                capabilities = payload[5] if len(payload) > 5 else 0
                return capabilities, frames[position + 1:]
        return None

    def _drop(self, client: Optional[socket.socket], reason: str = "") -> None:
        """Close `client` (or whichever is connected, if None) and tell the listener."""
        with self._client_lock:
            current = self._client
            if current is None or (client is not None and current is not client):
                dropped = None
            else:
                dropped, self._client = current, None
                self._mic_capable = False
                lasted = time.monotonic() - self._connected_at
        if dropped is None:
            return
        self._mic_hub.clear()
        try:
            dropped.close()
        except OSError:
            pass
        why = f": {reason}" if reason else ""
        print(f"[Device audio]: ESP32 disconnected after {lasted:.0f} s{why}", flush=True)
        self._notify(False)

    def _notify(self, connected: bool) -> None:
        callback = self._on_change
        if callback is not None:
            try:
                callback(connected)
            except Exception as exc:  # noqa: BLE001
                print(f"[Device audio]: listener failed ({exc})", flush=True)


class DeviceSink:
    """Plays audio on the device. Offers the methods of ``audio_out.AudioSink``.

    The device has a small buffer (half a second), and Kimmi synthesizes
    speech much faster than it is spoken, so audio is released at real-time
    pace, keeping the device `LEAD_SECONDS` ahead of what it is playing: enough
    to absorb Wi-Fi hiccups, little enough that cutting the speech short
    (barge-in) is quick.
    """

    LEAD_SECONDS = 0.25
    CHUNK_FRAMES = 320  # 20 ms at 16 kHz

    def __init__(
        self,
        link: DeviceAudioLink,
        source_rate: int,
        on_first_audio: Optional[Callable[[], None]] = None,
    ) -> None:
        self._link = link
        self._source_rate = source_rate
        self._on_first_audio = on_first_audio

        self._cond = threading.Condition()
        self._queue: Deque[Tuple[np.ndarray, bool]] = deque()  # (int16 samples, notify)
        self._queued_frames = 0
        self._run_start: Optional[float] = None  # when the current stretch of audio began
        self._sent_frames = 0
        self._emitted = False
        self._closing = False
        self._thread: Optional[threading.Thread] = None

    # -- lifecycle --

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._pump, name="device-sink", daemon=True)
            self._thread.start()

    def close(self) -> None:
        with self._cond:
            self._closing = True
            self._cond.notify_all()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=1.0)

    # -- producer side --

    def reset_first_audio(self) -> None:
        self._emitted = False

    def has_emitted_audio(self) -> bool:
        return self._emitted

    def enqueue(self, waveform: np.ndarray, notify: bool = True) -> None:
        if waveform is None or waveform.size == 0:
            return
        pcm = to_device_pcm(waveform, self._source_rate)
        with self._cond:
            self._queue.append((pcm, notify))
            self._queued_frames += pcm.size
            self._cond.notify_all()

    def pending_seconds(self) -> float:
        with self._cond:
            return self._queued_frames / float(DEVICE_SAMPLE_RATE) + self._ahead_locked()

    def flush_with_fade(self, fade_ms: int) -> None:
        """Drop what is queued and tell the device to stop (it fades out by itself)."""
        with self._cond:
            self._queue.clear()
            self._queued_frames = 0
            self._run_start = None
            self._sent_frames = 0
            self._cond.notify_all()
        self._link.send_clear()

    def wait_drain(self, timeout: Optional[float] = None) -> bool:
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while self._queued_frames > 0 or self._ahead_locked() > 0.0:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return False
                self._cond.wait(timeout=0.02 if remaining is None else min(0.02, remaining))
        time.sleep(0.05)  # the device's last samples are still on their way to the speaker
        return True

    # -- sender thread --

    def _ahead_locked(self) -> float:
        """Seconds of audio the device holds that it has not played yet."""
        if self._run_start is None:
            return 0.0
        return max(0.0, self._sent_frames / float(DEVICE_SAMPLE_RATE) - (time.monotonic() - self._run_start))

    def _pump(self) -> None:
        while True:
            with self._cond:
                while not self._closing:
                    if self._run_start is not None and self._queued_frames == 0 and self._ahead_locked() <= 0.0:
                        # The device played everything: the next audio starts a new stretch
                        self._run_start = None
                        self._sent_frames = 0
                        self._cond.notify_all()
                    if self._queued_frames > 0 and self._ahead_locked() < self.LEAD_SECONDS:
                        break
                    self._cond.wait(timeout=0.01)
                if self._closing:
                    return
                chunk, notify = self._take_locked(self.CHUNK_FRAMES)
                if self._run_start is None:
                    self._run_start = time.monotonic()
                self._sent_frames += chunk.size

            if not self._link.send_audio(chunk.tobytes()):
                # The device is gone: what is left can't be played there
                with self._cond:
                    self._queue.clear()
                    self._queued_frames = 0
                    self._run_start = None
                    self._sent_frames = 0
                    self._cond.notify_all()
                continue
            if notify and not self._emitted:
                self._emitted = True
                callback = self._on_first_audio
                if callback is not None:
                    callback()

    def _take_locked(self, frames: int) -> Tuple[np.ndarray, bool]:
        parts: List[np.ndarray] = []
        notify = False
        remaining = frames
        while remaining > 0 and self._queue:
            block, block_notify = self._queue[0]
            take = min(remaining, block.size)
            parts.append(block[:take])
            notify = notify or block_notify
            remaining -= take
            if take == block.size:
                self._queue.popleft()
            else:
                self._queue[0] = (block[take:], block_notify)
        chunk = np.concatenate(parts) if parts else np.zeros(0, dtype="<i2")
        self._queued_frames -= chunk.size
        return chunk, notify


class RoutedSink:
    """Sends audio to the device when it is connected, to the PC speakers when not.

    Offers the same methods as ``audio_out.AudioSink``, so nothing else in the
    engine has to know there are two places to play.
    """

    def __init__(
        self,
        local: Any,
        link: Optional[DeviceAudioLink] = None,
        on_first_audio: Optional[Callable[[], None]] = None,
    ) -> None:
        self._local = local
        self._link = link
        self._device = DeviceSink(link, local.sample_rate, on_first_audio) if link is not None else None
        self._route = "pc"

    def __getattr__(self, name: str) -> Any:
        # Anything else (sample_rate, blocksize...) is the PC sink's. Names that
        # start with "_" are ours: never look those up elsewhere, or a missing
        # `_local` would send this method into an endless loop.
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._local, name)

    # -- lifecycle --

    def start(self) -> bool:
        if self._device is not None and self._link is not None:
            self._device.start()
            self._link.start()
        return self._local.start()

    def close(self) -> None:
        if self._device is not None and self._link is not None:
            self._device.close()
            self._link.close()
        self._local.close()

    # -- producer side --

    def enqueue(self, waveform: np.ndarray, notify: bool = True) -> None:
        target = self._choose()
        target.enqueue(waveform, notify=notify)

    def reset_first_audio(self) -> None:
        self._local.reset_first_audio()
        if self._device is not None:
            self._device.reset_first_audio()

    def has_emitted_audio(self) -> bool:
        return self._local.has_emitted_audio() or (self._device is not None and self._device.has_emitted_audio())

    def pending_seconds(self) -> float:
        extra = self._device.pending_seconds() if self._device is not None else 0.0
        return self._local.pending_seconds() + extra

    def flush_with_fade(self, fade_ms: int) -> None:
        self._local.flush_with_fade(fade_ms)
        if self._device is not None:
            self._device.flush_with_fade(fade_ms)

    def wait_drain(self, timeout: Optional[float] = None) -> bool:
        local = self._local.wait_drain(timeout=timeout)
        device = self._device.wait_drain(timeout=timeout) if self._device is not None else True
        return local and device

    # -- routing --

    def _choose(self) -> Any:
        use_device = self._device is not None and self._link is not None and self._link.connected
        route = "device" if use_device else "pc"
        if route != self._route:
            self._route = route
            print(f"[Audio]: voice output -> {'ESP32 device' if use_device else 'PC speakers'}", flush=True)
        return self._device if use_device else self._local


class RoutedMicStream:
    """A microphone stream that listens to the device when it is connected, to the PC when not.

    Offers the methods of a PyAudio input stream that the engine uses (read,
    get_read_available, stop_stream, close), so nothing else has to know.

    When the device drops, the stream does not jump to the PC microphone at
    once: for `grace_seconds` it keeps waiting for the device and hears silence
    meanwhile, because a Wi-Fi hiccup usually ends in a reconnection within a
    second or two, and switching back and forth is worse than a short silence.
    Only if the device stays away longer does the PC microphone take over.
    """

    # How long a read may wait for the device, beyond the time its audio lasts
    SLACK_SECONDS = 0.3

    def __init__(self, local: Any, link: DeviceAudioLink, grace_seconds: float = 5.0) -> None:
        self._local = local
        self._link = link
        self._grace = grace_seconds
        self._queue = link.subscribe_mic()
        self._source = "local"
        self._lost_at: Optional[float] = None  # when the device was last seen going away

    def read(self, frames: int, exception_on_overflow: bool = False) -> bytes:
        if self._device_in_use():
            if self._source != "device":
                self._source = "device"
                self._queue.clear()
                print("[Audio]: listening through the ESP32 device microphone", flush=True)
            # Waiting out a drop: silence at the speed of real time, no more
            slack = self.SLACK_SECONDS if self._link.mic_available else 0.0
            return self._queue.read(frames, timeout=frames / DEVICE_SAMPLE_RATE + slack)
        if self._source != "local":
            self._source = "local"
            self._lost_at = None
            self._discard_local()
            print("[Audio]: listening through the PC microphone", flush=True)
        return self._local.read(frames, exception_on_overflow=exception_on_overflow)

    def get_read_available(self) -> int:
        if self._device_in_use():
            return self._queue.available_frames()
        return self._local.get_read_available()

    def stop_stream(self) -> None:
        self._local.stop_stream()

    def close(self) -> None:
        self._link.unsubscribe_mic(self._queue)
        self._local.close()

    def _device_in_use(self) -> bool:
        """True while the device is connected, and during the grace period after it drops."""
        if self._link.mic_available:
            if self._lost_at is not None:
                self._lost_at = None
                print("[Audio]: the device microphone is back", flush=True)
            return True
        if self._source != "device":
            return False
        now = time.monotonic()
        if self._lost_at is None:
            self._lost_at = now
            print(
                f"[Audio]: the device microphone dropped; waiting up to {self._grace:g} s before using the PC's",
                flush=True,
            )
        return now - self._lost_at < self._grace

    def _discard_local(self) -> None:
        """The PC microphone was not read while the device was in use: its buffer is old."""
        try:
            while self._local.get_read_available() >= 512:
                self._local.read(512, exception_on_overflow=False)
        except Exception:  # noqa: BLE001
            pass


def routed_mic(local: Any, link: Optional[DeviceAudioLink], grace_seconds: float = 5.0) -> Any:
    """`local` itself when there is no device link, else a stream that prefers the device."""
    return local if link is None else RoutedMicStream(local, link, grace_seconds)
