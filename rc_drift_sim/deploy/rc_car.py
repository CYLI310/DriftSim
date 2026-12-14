"""The real RC car (ESP32-S3 running ``firmware/driftcar``) as a ``CarInterface``, over ESP-NOW (through
the USB bridge, ``firmware/bridge``) or Wi-Fi UDP (``rc_link``).

    link = open_link()                         # auto: the bridge if one is on USB, else Wi-Fi 192.168.4.1
    link = open_link("espnow")                 # --link espnow;  open_link("udp", host=...): --link udp --host ...
    print(link.text("info"), link.params()["wheel_mpp"])
    car = RCCar(link)                          # driftsim-drive --car rc  /  driftsim-live --car rc
    driftsim-drive --model final --car rc --beta 30 --speed 1.5 --seconds 15

The car sends one telemetry frame every 20 ms; ``RCCar.read`` waits for the next one and ``write``
answers it at once, so the car's clock paces the loop (no host timer, no added delay). The firmware
puts the car in neutral by itself if the answers stop for 100 ms, so a crashed or slow host is safe.
``armed()`` is the car's dead-man state: mode auto, receiver fine, trigger held, no driver takeover.

A car without a receiver (parameter ``use_rc 0``) gets its wheel, trigger and dead-man from the laptop:
``VirtualTransmitter`` sends them 50 times a second (driftsim-live's Drive panel: hold Space, W/A/S/D or a
gamepad). Input that is not refreshed counts as everything let go, and the car treats a transmitter
silent for 100 ms as a lost receiver: neutral.
"""
from __future__ import annotations

import queue
import threading
import time

import numpy as np

from . import rc_protocol as P
from .car_loop import CarInterface
from .rc_link import DEFAULT_HOST, CarError, UdpTransport, open_transport

RESTART_GAP = 50                       # a telemetry seq this far back: the car restarted (not a late frame)


class CarLink:
    """Link to the car over a transport (``rc_link``: the ESP-NOW bridge or Wi-Fi UDP): a receive thread
    keeps the latest telemetry, ``text`` runs console commands."""

    def __init__(self, host: str = DEFAULT_HOST, port: int = P.PORT, keepalive_s: float = 0.5, transport=None):
        self.transport = transport if transport is not None else UdpTransport(host, port)
        self.addr = getattr(self.transport, "addr", None)
        self.latest: P.Telemetry | None = None
        self.cond = threading.Condition()
        self.texts: queue.Queue[str] = queue.Queue()
        self.text_lock = threading.Lock()
        self.received = self.dropped = 0
        self._last_send = 0.0
        self._closed = False
        self._keepalive = keepalive_s
        self._waiting_text = False
        self._rx = threading.Thread(target=self._receive, daemon=True, name="carlink-rx")
        self._rx.start()
        self._ka = threading.Thread(target=self._keep_alive, daemon=True, name="carlink-ka")
        self._ka.start()

    # ------------------------------------------------------------- transport
    def describe(self) -> str:
        return self.transport.describe()

    def _send(self, frame: bytes) -> None:
        self.transport.send(frame)
        self._last_send = time.perf_counter()

    def _receive(self) -> None:
        while not self._closed:
            try:
                data = self.transport.recv(0.05)
            except OSError:
                if self._closed:
                    return
                time.sleep(0.05)               # e.g. the car's network is not up yet
                continue
            if data is None:
                continue
            got = P.unpack(data)
            if got is None:
                continue
            kind, seq, payload = got
            if kind == P.TELEMETRY and len(payload) == P.TELEMETRY_FMT.size:
                t = P.Telemetry.from_payload(seq, payload, time.perf_counter())
                with self.cond:
                    last = self.latest.seq if self.latest is not None else None
                    if last is not None and last - RESTART_GAP < seq <= last:
                        continue               # late or repeated: keep the newer one
                    if last is not None and seq > last + 1:
                        self.dropped += seq - last - 1
                    self.latest = t
                    self.received += 1
                    self.cond.notify_all()
            elif kind == P.TEXT:
                line = payload.decode("utf-8", "replace")
                if line == "ok pong" and not self._waiting_text:
                    continue                   # a keep-alive answer
                self.texts.put(line)

    def _keep_alive(self) -> None:
        """The car only sends to a host it heard from in the last 2 s: ping while no commands flow."""
        while not self._closed:
            if time.perf_counter() - self._last_send > self._keepalive:
                try:
                    self._send(P.pack(P.TEXT, 0, b"ping"))
                except OSError:
                    pass
            time.sleep(self._keepalive / 2)

    def close(self) -> None:
        self._closed = True
        try:
            self.transport.close()
        except OSError:
            pass

    # ------------------------------------------------------------- telemetry and commands
    def wait_telemetry(self, after_seq: int | None = None, timeout: float = 0.2) -> P.Telemetry | None:
        """The first telemetry frame newer than ``after_seq`` (None: the next one), or None on timeout."""
        end = time.perf_counter() + timeout
        with self.cond:
            if after_seq is None:
                after_seq = self.latest.seq if self.latest is not None else -1
            while self.latest is None or after_seq - RESTART_GAP < self.latest.seq <= after_seq:
                left = end - time.perf_counter()
                if left <= 0 or not self.cond.wait(left):
                    return None
            return self.latest

    def send_command(self, ref: int, steer: float, throttle: float, kind: int = P.CMD_DRIVE) -> None:
        self._send(P.pack(P.COMMAND, ref, P.command_payload(ref, steer, throttle, kind)))

    def send_vrc(self, steer: float, throttle: float, aux: float = 1.0, hold: bool = False) -> None:
        """The virtual transmitter's state (cars with ``use_rc 0``); see ``VirtualTransmitter``."""
        self._send(P.pack(P.VRC, 0, P.vrc_payload(steer, throttle, aux, hold)))

    # ------------------------------------------------------------- console
    def text(self, command: str, timeout: float = 2.0) -> list[str]:
        """Run a console command; returns its lines (the last one starts with "ok"). Raises CarError."""
        with self.text_lock:
            while not self.texts.empty():
                self.texts.get_nowait()
            self._waiting_text = command.strip() == "ping"
            self._send(P.pack(P.TEXT, 0, command.encode()[:P.TEXT_MAX]))
            lines, end = [], time.perf_counter() + timeout
            try:
                while True:
                    left = end - time.perf_counter()
                    if left <= 0:
                        raise CarError(f"no answer from the car over {self.describe()} to {command!r} "
                                       f"({self.transport.hint})")
                    try:
                        line = self.texts.get(timeout=left)
                    except queue.Empty:
                        continue
                    lines.append(line)
                    if line.startswith("err"):
                        raise CarError(f"{command!r}: {line}")
                    if line.startswith("ok"):
                        return lines
            finally:
                self._waiting_text = False

    def params(self) -> dict[str, dict]:
        """name -> dict(value, default, help) of all car parameters."""
        for _ in range(3):                           # UDP: retry if a line got lost
            lines = self.text("list", timeout=3.0)
            out = {}
            for line in lines[:-1]:
                parts = line.split(" ", 4)
                if parts[0] == "p" and len(parts) >= 4:
                    out[parts[1]] = dict(value=float(parts[2]), default=float(parts[3]),
                                         help=parts[4] if len(parts) > 4 else "")
            if len(out) == int(lines[-1].split()[1]):
                return out
        raise CarError("the parameter list keeps arriving incomplete (a weak radio link?)")

    def get(self, name: str) -> float:
        return float(self.text(f"get {name}")[-1].split()[2])

    def set(self, name: str, value: float) -> float:
        return float(self.text(f"set {name} {float(value):.6g}")[-1].split()[2])

    def save(self) -> None:
        self.text("save")

    def mode(self, name: str) -> None:
        if name not in P.MODES:
            raise ValueError(f"mode must be one of {sorted(P.MODES)}")
        self.text(f"mode {name}")

    def rc_raw(self) -> tuple[list[float], list[int]]:
        """Raw receiver pulses (us) of steer, throttle, aux and their ages (ms)."""
        v = self.text("rc")[-1].split()[2:]
        return [float(x) for x in v[:3]], [int(x) for x in v[3:6]]

    def connect(self, timeout: float = 3.0) -> P.Telemetry:
        """Say hello and wait for telemetry; raises CarError if the car does not answer."""
        self.text("ping", timeout=timeout)
        t = self.wait_telemetry(timeout=timeout)
        if t is None:
            raise CarError(f"the car answers over {self.describe()} but sends no telemetry")
        return t

    def info(self) -> dict:
        """The car's "info" line as a dict: version, odom (otos | deadwheel | none), link, ch, mode, ..."""
        parts = self.text("info")[-1].split()
        out = {k: v for k, _, v in (p.partition("=") for p in parts[3:]) if _}
        out["version"] = parts[2] if len(parts) > 2 else "?"
        return out


def open_link(link: str | None = None, host: str | None = None, port: int = P.PORT, **kw) -> CarLink:
    """A ``CarLink`` from the command line's ``--link`` / ``--host`` / ``--port`` (see ``rc_link.open_transport``)."""
    return CarLink(transport=open_transport(link, host, port), **kw)


class VirtualTransmitter:
    """The laptop as the car's transmitter (``use_rc 0``): wheel, trigger, CH3 switch and the dead-man key,
    sent 50 times a second from a thread. ``set`` is a person's input (keys, gamepad) and expires after
    ``expire_s``: then everything counts as let go (a frozen page or a closed tab stops the car). ``pin``
    holds a state until ``release`` (the bounded bench tests of driftsim-car). ``throttle_max`` caps what
    the trigger can ask for (manual driving and takeover bypass the policy)."""

    def __init__(self, link: CarLink, rate_hz: float = 50.0, expire_s: float = 0.25, throttle_max: float = 0.5):
        self.link, self.period, self.expire_s, self.throttle_max = link, 1.0 / rate_hz, expire_s, throttle_max
        self._lock = threading.Lock()
        self._state = (0.0, 0.0, 1.0, False)
        self._at = -1e9
        self._pinned = False
        self.sent = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="virtual-transmitter")
        self._thread.start()

    def set(self, steer: float, throttle: float, hold: bool, aux: float = 1.0) -> None:
        tm = self.throttle_max
        with self._lock:
            self._state = (float(np.clip(steer, -1, 1)), float(np.clip(throttle, -tm, tm)), float(np.clip(aux, -1, 1)),
                           bool(hold))
            self._at = time.perf_counter()
            self._pinned = False

    def pin(self, steer: float = 0.0, throttle: float = 0.0, hold: bool = True, aux: float = 1.0) -> None:
        self.set(steer, throttle, hold, aux)
        with self._lock:
            self._pinned = True

    def release(self) -> None:
        with self._lock:
            self._state, self._pinned, self._at = (0.0, 0.0, 1.0, False), False, time.perf_counter()

    def state(self) -> dict:
        """What the car is being sent now (input older than expire_s: let go)."""
        with self._lock:
            fresh = self._pinned or time.perf_counter() - self._at <= self.expire_s
            st, th, aux, hold = self._state if fresh else (0.0, 0.0, 1.0, False)
        return dict(steer=st, throttle=th, aux=aux, hold=hold, fresh=fresh)

    def _run(self) -> None:
        nxt = time.perf_counter()
        while not self._stop.is_set():
            s = self.state()
            try:
                self.link.send_vrc(s["steer"], s["throttle"], s["aux"], s["hold"])
                self.sent += 1
            except (CarError, OSError):
                pass
            nxt += self.period
            delay = nxt - time.perf_counter()
            if delay < -0.1:
                nxt = time.perf_counter()
            self._stop.wait(max(0.0, delay))

    def close(self) -> None:
        self.release()
        time.sleep(2 * self.period)                # the car hears "let go" before the transmitter stops
        self._stop.set()
        self._thread.join(timeout=1)

    def __enter__(self) -> "VirtualTransmitter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def uses_receiver(link: CarLink) -> bool:
    return link.get("use_rc") > 0.5


class RCCar(CarInterface):
    """The real car for ``deploy.car_loop.drive`` and the live learner (``rc_drift_sim.live``)."""

    realtime = False                             # paced by the car's telemetry
    has_deadman = True                           # a person holds the trigger (the live learner waits for them)

    def __init__(self, link: CarLink | None = None, host: str = DEFAULT_HOST, port: int = P.PORT,
                 require_calibrated: bool = True, mode: str = "auto"):
        self.link = link or CarLink(host, port)
        self.require_calibrated = require_calibrated
        self.run_mode = mode
        self.t: P.Telemetry | None = None
        self.stale = 0
        self.link_lost = False
        self.rtts: list[float] = []
        self.start_dropped = 0
        self.transmitter: VirtualTransmitter | None = None     # cars without a receiver (use_rc 0)

    def start(self, runtime=None) -> None:
        self.t = self.link.connect()
        cal = int(self.link.get("calibrated"))
        required = P.CAL_REQUIRED
        if not uses_receiver(self.link):
            required &= ~P.CAL_RC                   # nothing to calibrate: the laptop is the transmitter
            if self.transmitter is None:
                self.transmitter = VirtualTransmitter(self.link)
        missing = P.missing_calibrations(cal, required)
        if missing and self.require_calibrated:
            raise CarError(f"the car is not calibrated ({', '.join(missing)}): run driftsim-car calibrate ... first "
                           "(or pass --uncalibrated for a shake-down)")
        self.link.mode(self.run_mode)
        self.start_dropped = self.link.dropped

    def read(self) -> dict:
        t = self.link.wait_telemetry(self.t.seq if self.t is not None else None, timeout=0.2)
        self.link_lost = t is None
        if t is None:
            self.stale += 1                          # keep the last reading; armed() is False meanwhile
        else:
            self.t = t
            if t.rtt_100us:
                self.rtts.append(t.rtt_ms)
        if self.t is None:
            raise CarError("no telemetry from the car")
        return self.t.sensors()

    def fresh(self) -> bool:
        return self.t is not None and time.perf_counter() - self.t.received < 0.1

    def write(self, steer: float, throttle: float) -> None:
        if self.t is not None:
            self.link.send_command(self.t.seq, steer, throttle)

    def armed(self) -> bool:
        return self.fresh() and self.t.can_drive and self.t.has(P.F_SENSORS_OK)

    def truth(self) -> dict:
        t = self.t
        return dict(x=t.pos_x, y=t.pos_y, heading=t.heading, rc_steer=t.rc_steer, rc_throttle=t.rc_throttle,
                    out_steer=t.out_steer, out_throttle=t.out_throttle, flags=t.flags, reason=t.reason,
                    rtt_ms=t.rtt_ms, battery_v=t.battery_v) if t is not None else {}

    def position(self) -> tuple[float, float] | None:
        return (self.t.pos_x, self.t.pos_y) if self.t is not None else None

    def status(self) -> str:
        if self.link_lost or not self.fresh():
            return "link lost"
        return P.REASONS.get(self.t.reason, "?") if self.t is not None else "no telemetry"

    def diagnostics(self) -> dict:
        r = np.array(self.rtts[-3000:]) if self.rtts else np.zeros(1)
        out = dict(link=self.link.describe(), link_received=self.link.received,
                   link_dropped=self.link.dropped - self.start_dropped, stale_reads=self.stale,
                   rtt_ms_mean=round(float(r.mean()), 2), rtt_ms_p99=round(float(np.percentile(r, 99)), 2),
                   rtt_ms_max=round(float(r.max()), 2), battery_v=round(self.t.battery_v, 2) if self.t is not None else None)
        out.update(self.link.transport.diagnostics())
        return out

    def stop(self) -> None:
        try:
            if self.t is not None:
                self.link.send_command(self.t.seq, 0.0, 0.0)
            self.link.mode("manual")
        except (CarError, OSError):
            pass
        if self.transmitter is not None:
            self.transmitter.close()
            self.transmitter = None


__all__ = ["CarLink", "RCCar", "VirtualTransmitter", "uses_receiver", "CarError", "DEFAULT_HOST", "open_link"]
