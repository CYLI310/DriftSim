"""How the host reaches the car: ESP-NOW through a USB bridge, or Wi-Fi UDP.

    the car <-- ESP-NOW --> bridge ESP32 (firmware/bridge) <-- USB serial --> this computer   --link espnow
    the car <-- Wi-Fi UDP (its access point "driftcar", or your network) --> this computer   --link udp

Both carry the same frames (``rc_protocol``), and ``rc_car.CarLink`` runs on either transport:

    open_transport()                                # auto: --host given -> UDP; a bridge on USB -> ESP-NOW;
                                                    #   else UDP to the car's access point 192.168.4.1
    open_transport("espnow")                        # the bridge, found on USB
    open_transport("espnow:/dev/cu.usbmodem1101")   # the bridge on that port ("...@115200": another baud rate)
    open_transport("udp", host="192.168.4.1")       # Wi-Fi ("udp:192.168.4.1:4210" works too)

The bridge's USB packets are COBS-encoded and end with a 0 byte; their first byte is the kind: 1 TX (a
frame for the car), 2 RX (rssi + a frame from the car), 3 CTRL (a bridge console line and its reply),
4 STATUS (the bridge's counters, twice a second). ``BridgeEmulator`` plays the bridge on a pseudo-terminal
and forwards to a car on UDP (the car emulator), so the whole ESP-NOW host path runs without hardware:

    driftsim-car emulate --bridge                   # prints --link espnow:/dev/ttysNNN@115200
"""
from __future__ import annotations

import os
import queue
import select
import socket
import struct
import sys
import threading
import time

from . import rc_protocol as P

DEFAULT_HOST = "192.168.4.1"
BRIDGE_BAUD = 921600                 # what the bridge firmware opens; USB CDC boards (XIAO ESP32-S3) ignore it
B_TX, B_RX, B_CTRL, B_STATUS = 1, 2, 3, 4
# USB vendor ids of boards that can be the bridge: Espressif native USB, Seeed, CP210x, CH34x, FTDI
BRIDGE_VIDS = (0x303A, 0x2886, 0x10C4, 0x1A86, 0x0403)
STALE_S = 0.2                        # after opening the port: frames and replies the bridge held from before


class CarError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- COBS (firmware/bridge/cobs.h)
def cobs_encode(data: bytes) -> bytes:
    """COBS-encode (no 0 terminator added); byte for byte the firmware's ``cobs_encode``."""
    out = bytearray(b"\x00")
    code_at, code, n = 0, 1, len(data)
    for i, b in enumerate(data):
        if b:
            out.append(b)
            code += 1
        if b == 0 or code == 0xFF:
            out[code_at] = code
            code = 1
            code_at = len(out)
            if b == 0 or i + 1 < n:
                out.append(0)
    if code_at < len(out):
        out[code_at] = code
    return bytes(out)


def cobs_decode(data: bytes) -> bytes:
    """Decode one packet (without its 0 terminator); raises ValueError if it is malformed."""
    out, r, n = bytearray(), 0, len(data)
    while r < n:
        code = data[r]
        r += 1
        if code == 0 or r + code - 1 > n or 0 in data[r:r + code - 1]:
            raise ValueError("malformed COBS packet")
        out += data[r:r + code - 1]
        r += code - 1
        if code != 0xFF and r < n:
            out.append(0)
    return bytes(out)


def bridge_packet(kind: int, body: bytes) -> bytes:
    return cobs_encode(bytes([kind]) + body) + b"\x00"


def _num(v: str):
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def parse_kv(line: str) -> dict:
    """``key=value`` tokens of a status / info line."""
    return {k: _num(v) for k, _, v in (tok.partition("=") for tok in line.split()) if _ and k}


# ----------------------------------------------------------------------------- transports
class UdpTransport:
    """Wi-Fi: the car's access point (192.168.4.1) or your network."""

    kind = "udp"

    def __init__(self, host: str = DEFAULT_HOST, port: int = P.PORT):
        self.addr = (host, int(port))
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", 0))
        self._timeout = 0.05
        self.sock.settimeout(self._timeout)
        self.hint = ("is this computer on the car's Wi-Fi, and is the car in Wi-Fi mode? A car on ESP-NOW (the "
                     "default) is reached through the USB bridge: --link espnow")

    def describe(self) -> str:
        return f"Wi-Fi UDP {self.addr[0]}:{self.addr[1]}"

    def send(self, frame: bytes) -> None:
        self.sock.sendto(frame, self.addr)

    def recv(self, timeout: float) -> bytes | None:
        if timeout != self._timeout:
            self._timeout = timeout
            self.sock.settimeout(timeout)
        try:
            data, _ = self.sock.recvfrom(2048)
        except (socket.timeout, TimeoutError):
            return None
        return data

    def diagnostics(self) -> dict:
        return {}

    def close(self) -> None:
        self.sock.close()


class BridgeTransport:
    """ESP-NOW through the bridge ESP32 on a serial port. A reader thread splits the bridge's packets into
    car frames (``recv``), console replies (``command``) and its status counters (``status``); an unplugged
    bridge is reopened on the same port when it comes back."""

    kind = "espnow"

    def __init__(self, port: str, baud: int = BRIDGE_BAUD):
        try:
            import serial
        except ImportError as e:
            raise CarError("the ESP-NOW bridge needs pyserial: pip install pyserial") from e
        self._serial = serial
        self.port, self.baud = port, int(baud)
        self.ser = self._open()
        self.frames: queue.Queue[bytes] = queue.Queue(maxsize=256)
        self.ctrl: queue.Queue[str] = queue.Queue()
        self.status: dict = {}
        self.status_at = 0.0
        self.rssi = 0
        self.rx = self.bad = self.overflow = self.reopened = 0
        self._wlock = threading.Lock()
        self._cmd_lock = threading.Lock()
        self._closed = False
        self._fresh_after = time.perf_counter() + STALE_S
        self.hint = ("is the car on, in ESP-NOW mode and on the bridge's channel (driftsim-car link)? are both "
                     "antennas attached?")
        self._rx = threading.Thread(target=self._reader, daemon=True, name="bridge-rx")
        self._rx.start()

    def _open(self):
        try:                                     # exclusive: two readers on one port would starve each other
            ser = self._serial.Serial(self.port, self.baud, timeout=0.05, write_timeout=1.0, exclusive=True)
        except (self._serial.SerialException, OSError, ValueError) as e:
            if any(w in str(e).lower() for w in ("lock", "access is denied", "resource busy")):   # POSIX / Windows
                raise CarError(f"the bridge on {self.port} is in use by another program (another driftsim-car / "
                               "-drive / -live, or a serial monitor): close it first") from e
            raise CarError(f"cannot open the bridge on {self.port}: {e}") from e
        ser.reset_input_buffer()
        ser.write(b"\x00")                       # ends whatever partial packet the bridge holds
        return ser

    def describe(self) -> str:
        return f"ESP-NOW bridge on {self.port}"

    # ------------------------------------------------------------- reader
    def _reader(self) -> None:
        buf = bytearray()
        while not self._closed:
            try:
                ser = self.ser
                chunk = ser.read(max(1, ser.in_waiting)) if ser is not None else None
            except (OSError, self._serial.SerialException, TypeError, AttributeError):
                chunk = None
            if chunk is None:                    # unplugged (or closing): try to reopen it
                if self._closed:
                    return
                self._drop_port()
                time.sleep(0.5)
                try:
                    self.ser = self._open()
                    self.reopened += 1
                    self._fresh_after = time.perf_counter() + STALE_S
                    buf.clear()
                except CarError:
                    pass
                continue
            if not chunk:
                continue
            buf += chunk
            while True:
                i = buf.find(0)
                if i < 0:
                    break
                pkt = bytes(buf[:i])
                del buf[:i + 1]
                if pkt:
                    self._dispatch(pkt)
            if len(buf) > 4096:                  # no terminator in sight: not the bridge talking
                buf.clear()
                self.bad += 1

    def _drop_port(self) -> None:
        ser, self.ser = self.ser, None
        if ser is not None:
            try:
                ser.close()
            except (OSError, self._serial.SerialException):
                pass

    def _dispatch(self, pkt: bytes) -> None:
        try:
            body = cobs_decode(pkt)
        except ValueError:
            self.bad += 1
            return
        if not body:
            return
        kind = body[0]
        if kind == B_STATUS:
            self.status = parse_kv(body[1:].decode("utf-8", "replace"))
            self.status_at = time.perf_counter()
            return
        if time.perf_counter() < self._fresh_after:
            return                               # held by the bridge from before this host opened the port
        if kind == B_RX and len(body) > 2:
            rssi = struct.unpack("b", body[1:2])[0]
            if rssi:
                self.rssi = rssi
            self.rx += 1
            try:
                self.frames.put_nowait(body[2:])
            except queue.Full:                   # nobody reads: keep the newest
                try:
                    self.frames.get_nowait()
                except queue.Empty:
                    pass
                self.overflow += 1
                self.frames.put_nowait(body[2:])
        elif kind == B_CTRL:
            self.ctrl.put(body[1:].decode("utf-8", "replace"))
        else:
            self.bad += 1

    # ------------------------------------------------------------- the transport interface
    def _write(self, kind: int, body: bytes) -> None:
        ser = self.ser
        if ser is None:
            raise OSError(f"the bridge on {self.port} is unplugged")
        with self._wlock:
            ser.write(bridge_packet(kind, body))

    def send(self, frame: bytes) -> None:
        self._write(B_TX, frame)

    def recv(self, timeout: float) -> bytes | None:
        try:
            return self.frames.get(timeout=timeout)
        except queue.Empty:
            return None

    def command(self, line: str, timeout: float = 1.0) -> str:
        """Run a bridge console command; returns its "ok ..." reply, raises CarError."""
        with self._cmd_lock:
            left = self._fresh_after - time.perf_counter()
            if left > 0:
                time.sleep(left)
            while not self.ctrl.empty():
                self.ctrl.get_nowait()
            try:
                self._write(B_CTRL, line.encode()[:P.TEXT_MAX])
            except OSError as e:
                raise CarError(str(e)) from e
            try:
                reply = self.ctrl.get(timeout=timeout)
            except queue.Empty:
                raise CarError(f"no answer from {self.port} to {line!r}: is it the DriftCar bridge (firmware/bridge)?") \
                    from None
        if reply.startswith("err"):
            raise CarError(f"bridge: {reply}")
        return reply

    def diagnostics(self) -> dict:
        s = self.status
        out = {f"bridge_{k}": s[k] for k in ("ack_fail", "tx_err", "usb_drop", "rx_other") if k in s}
        out.update(bridge_rssi=self.rssi or None, bridge_bad_packets=self.bad, bridge_reopened=self.reopened)
        return out

    def close(self) -> None:
        self._closed = True
        self._drop_port()
        self._rx.join(timeout=1)


# ----------------------------------------------------------------------------- finding the bridge
def bridge_candidates() -> list[str]:
    """Serial ports that may be the bridge (USB serial ports of ESP32-type boards)."""
    try:
        from serial.tools import list_ports
    except ImportError:
        return []
    out = []
    for p in list_ports.comports():
        dev = p.device
        if sys.platform == "darwin" and dev.startswith("/dev/tty."):
            dev = "/dev/cu." + dev[len("/dev/tty."):]       # cu: no waiting for a carrier
        if "Bluetooth" in dev or "debug-console" in dev:
            continue
        if p.vid in BRIDGE_VIDS or any(s in dev for s in ("usbmodem", "usbserial", "wchusbserial", "ttyACM", "ttyUSB")):
            out.append(dev)
    return list(dict.fromkeys(sorted(out)))


def probe_bridge(port: str, baud: int = BRIDGE_BAUD, timeout: float = 1.0) -> str | None:
    """The bridge's "info" line if ``port`` is a DriftCar bridge, else None; CarError if it is in use."""
    try:
        t = BridgeTransport(port, baud)
    except CarError as e:
        if "in use" in str(e):
            raise
        return None
    try:
        reply = t.command("info", timeout)
        return reply if reply.startswith("ok bridge") else None
    except (CarError, OSError):
        return None
    finally:
        t.close()


def find_bridge(baud: int = BRIDGE_BAUD, timeout: float = 1.0) -> str:
    ports, busy = bridge_candidates(), []
    for port in ports:
        try:
            if probe_bridge(port, baud, timeout):
                return port
        except CarError:
            busy.append(port)
    if busy:
        raise CarError(f"{', '.join(busy)} in use by another program (another driftsim-car / -drive / -live, or a "
                       "serial monitor): close it, or name the bridge with --link espnow:PORT")
    raise CarError("no DriftCar bridge found on USB" + (f" (asked {', '.join(ports)})" if ports else "")
                   + ": plug in the bridge ESP32 (firmware/bridge), or name its port: --link espnow:/dev/cu.usbmodemXXXX")


def open_transport(link: str | None = None, host: str | None = None, port: int = P.PORT):
    """A transport from a ``--link`` value (auto | espnow[:PORT[@BAUD]] | udp[:HOST[:PORT]] | wifi)."""
    spec = (link or "auto").strip()
    kind, _, arg = spec.partition(":")
    kind = kind.lower()
    if kind in ("udp", "wifi"):
        h, _, p = arg.partition(":")
        return UdpTransport(h or host or DEFAULT_HOST, int(p) if p else port)
    if kind == "espnow":
        dev, _, baud = arg.partition("@")
        baud = int(baud) if baud else BRIDGE_BAUD
        return BridgeTransport(dev or find_bridge(baud), baud)
    if kind == "auto":
        if host:
            return UdpTransport(host, port)
        try:
            return BridgeTransport(find_bridge())
        except CarError:
            t = UdpTransport(DEFAULT_HOST, port)
            t.hint = ("no ESP-NOW bridge was found on USB, so this tried Wi-Fi: plug in the bridge (firmware/bridge) "
                      "or join the car's Wi-Fi")
            return t
    raise ValueError(f"--link {spec!r}: use auto, espnow[:PORT], udp[:HOST[:PORT]]")


# ----------------------------------------------------------------------------- a bridge without hardware
class BridgeEmulator:
    """The bridge firmware's USB side on a pseudo-terminal (POSIX), carrying frames to and from a car on UDP
    (the car emulator). Same packets, frame checks, console and status as firmware/bridge; ``spec`` is the
    ``--link`` value that reaches it."""

    CAR_MAC = "EC:DA:3B:0C:A2:01"
    MAC = "EC:DA:3B:0B:B1:00"

    def __init__(self, car_port: int, car_host: str = "127.0.0.1", channel: int = 1, rssi: int = -45,
                 status_s: float = 0.5):
        import tty
        self.master, self.slave = os.openpty()
        tty.setraw(self.slave)
        os.set_blocking(self.master, False)
        self.path = os.ttyname(self.slave)
        self.spec = f"espnow:{self.path}@115200"
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.car = (car_host, int(car_port))
        self.channel, self.rssi, self.status_s = channel, rssi, status_s
        self.have_car = False
        self.n = dict(rx=0, rx_bad=0, tx=0, host_bad=0, usb_drop=0, usb_bad=0)
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True, name="bridge-emulator")

    def start(self) -> "BridgeEmulator":
        self.thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self.thread.is_alive():
            self.thread.join(timeout=2)
        for fd in (self.master, self.slave):
            try:
                os.close(fd)
            except OSError:
                pass
        self.sock.close()

    def _out(self, kind: int, body: bytes) -> None:
        try:
            os.write(self.master, bridge_packet(kind, body))
        except (BlockingIOError, OSError):
            self.n["usb_drop"] += 1

    def _text(self, kind: int, line: str) -> None:
        self._out(kind, line.encode()[:P.TEXT_MAX])

    def _status(self) -> str:
        return (f"car={self.CAR_MAC if self.have_car else 'none'} ch={self.channel} rx={self.n['rx']} tx={self.n['tx']} "
                f"tx_err=0 ack_fail=0 rx_other=0 usb_drop={self.n['usb_drop']} rssi={self.rssi} car_age_ms=0")

    def console(self, line: str) -> None:
        a = line.split()
        if not a:
            return
        if a[0] == "ping":
            self._text(B_CTRL, "ok pong")
        elif a[0] == "info":
            self._text(B_CTRL, f"ok bridge emulator mac={self.MAC} ch={self.channel} "
                               f"car={self.CAR_MAC if self.have_car else 'none'} pinned=0 rssi=on")
        elif a[0] == "stats":
            self._text(B_CTRL, "ok stats " + self._status())
        elif a[0] == "channel" and len(a) > 1 and a[1].isdigit() and 1 <= int(a[1]) <= 13:
            self.channel = int(a[1])
            self._text(B_CTRL, f"ok channel {self.channel}")
        elif a[0] in ("reset", "peer", "rssi", "reboot"):
            self._text(B_CTRL, "ok " + " ".join(a))
        else:
            self._text(B_CTRL, f"err unknown command {a[0]}")

    def _packet(self, pkt: bytes) -> None:
        try:
            body = cobs_decode(pkt)
        except ValueError:
            self.n["usb_bad"] += 1
            return
        if not body:
            return
        if body[0] == B_TX:
            if P.unpack(body[1:]) is None:
                self.n["host_bad"] += 1
                return
            self.sock.sendto(body[1:], self.car)
            self.n["tx"] += 1
        elif body[0] == B_CTRL:
            self.console(body[1:].decode("utf-8", "replace"))
        else:
            self.n["usb_bad"] += 1

    def run(self) -> None:
        buf = bytearray()
        next_status = time.perf_counter()
        while not self._stop.is_set():
            try:
                r, _, _ = select.select([self.master, self.sock], [], [], 0.05)
            except (OSError, ValueError):
                return
            if self.master in r:
                try:
                    buf += os.read(self.master, 4096)
                except (BlockingIOError, OSError):
                    pass
                while (i := buf.find(0)) >= 0:
                    pkt = bytes(buf[:i])
                    del buf[:i + 1]
                    if pkt:
                        self._packet(pkt)
            if self.sock in r:
                data = self.sock.recv(2048)
                if P.unpack(data) is None:
                    self.n["rx_bad"] += 1
                else:
                    self.have_car = True
                    self.n["rx"] += 1
                    self._out(B_RX, struct.pack("b", self.rssi) + data)
            now = time.perf_counter()
            if now >= next_status:
                next_status = now + self.status_s
                self._text(B_STATUS, self._status())


__all__ = ["CarError", "UdpTransport", "BridgeTransport", "BridgeEmulator", "open_transport", "find_bridge",
           "probe_bridge", "bridge_candidates", "cobs_encode", "cobs_decode", "parse_kv", "DEFAULT_HOST"]
