# Jog.py
"""Interactive CLI and reusable serial jog helper for Rotrics DexArm."""

from __future__ import annotations

import re
import threading
import time

import serial

PORT, BAUD = "COM10", 115200
DEFAULT_FEED = 600

_M114_AXIS_RE = re.compile(r"\b([XYZ]):\s*(-?\d+(?:\.\d+)?)", re.IGNORECASE)


def parse_m114_position(line: str) -> tuple[float, float, float] | None:
    """Parse an M114 response line into (x, y, z) in mm, ignoring any 'Count' suffix."""
    head = line.split("Count", 1)[0]
    coords: dict[str, float] = {}
    for axis, val in _M114_AXIS_RE.findall(head):
        coords[axis.upper()] = float(val)
    if "X" in coords and "Y" in coords and "Z" in coords:
        return (coords["X"], coords["Y"], coords["Z"])
    return None


def send(
    ser: serial.Serial,
    cmd: str,
    log_cb=None,
    stop_event=None,
    max_wait_s: float = 60.0,
) -> list[str]:
    """Send one G-code command over serial and return lines received before 'ok'."""
    def log(msg: str):
        if log_cb:
            log_cb(msg)
        else:
            print(msg)

    ser.write((cmd + "\r\n").encode())
    lines: list[str] = []
    deadline = time.monotonic() + max_wait_s
    while True:
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError("Jog command cancelled.")
        line = ser.readline().decode(errors="ignore").strip()
        if line:
            lines.append(line)
            log(line)
            if line.startswith("ok"):
                return lines
            if line.lower().startswith("error"):
                raise RuntimeError(f"DexArm returned error for '{cmd}': {line}")
        elif time.monotonic() > deadline:
            raise TimeoutError(f"Timed out waiting for 'ok' after '{cmd}'.")


class DexArmJogger:
    """Thread-safe serial jog controller for calibrating Z-axis touch height on DexArm."""

    def __init__(self):
        self._ser: serial.Serial | None = None
        self._lock = threading.Lock()
        self.port: str | None = None
        self.last_position: tuple[float, float, float] | None = None

    @property
    def is_connected(self) -> bool:
        return self._ser is not None and self._ser.is_open

    def connect(
        self,
        port: str = PORT,
        baud: int = BAUD,
        home_on_connect: bool = True,
        log_cb=None,
    ) -> tuple[float, float, float] | None:
        """Open serial port, optionally initialize pen module (M888 P0) and home (M1112)."""
        with self._lock:
            self._close_unlocked()
            ser = serial.Serial(port, baud, timeout=2)
            try:
                time.sleep(2.0)
                ser.reset_input_buffer()
                self._ser = ser
                self.port = port
                self.last_position = None
                self._send_unlocked("M888 P0", log_cb=log_cb)
                if home_on_connect:
                    self._send_unlocked("M1112", log_cb=log_cb)
                self._send_unlocked("M114", log_cb=log_cb)
                return self.last_position
            except Exception:
                self._close_unlocked()
                raise

    def disconnect(self):
        """Close the serial port if open."""
        with self._lock:
            self._close_unlocked()

    def _close_unlocked(self):
        if self._ser is not None:
            try:
                if self._ser.is_open:
                    self._ser.close()
            except Exception:
                pass
            self._ser = None
            self.port = None

    def _require_ser(self) -> serial.Serial:
        if self._ser is None or not self._ser.is_open:
            raise ConnectionError("DexArm is not connected.")
        return self._ser

    def _send_unlocked(self, cmd: str, log_cb=None) -> list[str]:
        ser = self._require_ser()
        if log_cb:
            log_cb(f"> {cmd}")
        lines = send(
            ser,
            cmd,
            log_cb=(lambda line: log_cb(f"< {line}")) if log_cb else None,
        )
        for line in lines:
            pos = parse_m114_position(line)
            if pos is not None:
                self.last_position = pos
        return lines

    def home(self, log_cb=None) -> tuple[float, float, float] | None:
        """Home DexArm (M1112) and read current position (M114)."""
        with self._lock:
            self._send_unlocked("M1112", log_cb=log_cb)
            self._send_unlocked("M114", log_cb=log_cb)
            return self.last_position

    def read_position(self, log_cb=None) -> tuple[float, float, float] | None:
        """Query current position via M114."""
        with self._lock:
            self._send_unlocked("M114", log_cb=log_cb)
            return self.last_position

    def jog_axis(
        self,
        axis: str,
        delta: float,
        feed: int = DEFAULT_FEED,
        log_cb=None,
    ) -> tuple[float, float, float] | None:
        """Perform a relative jog along X, Y, or Z, then restore G90 and query M114."""
        ax = axis.strip().upper()
        if ax not in ("X", "Y", "Z"):
            raise ValueError(f"Unsupported axis '{axis}'. Must be X, Y, or Z.")
        with self._lock:
            self._send_unlocked("G91", log_cb=log_cb)
            try:
                self._send_unlocked(f"G1 {ax}{delta:.3f} F{int(feed)}", log_cb=log_cb)
            finally:
                if self.is_connected:
                    self._send_unlocked("G90", log_cb=log_cb)
            self._send_unlocked("M114", log_cb=log_cb)
            return self.last_position

    def move_to(
        self,
        x: float | None = None,
        y: float | None = None,
        z: float | None = None,
        feed: int = DEFAULT_FEED,
        log_cb=None,
    ) -> tuple[float, float, float] | None:
        """Move to absolute coordinates (G90) and query M114."""
        parts = ["G1"]
        if x is not None:
            parts.append(f"X{x:.3f}")
        if y is not None:
            parts.append(f"Y{y:.3f}")
        if z is not None:
            parts.append(f"Z{z:.3f}")
        if len(parts) == 1:
            return self.last_position
        parts.append(f"F{int(feed)}")
        with self._lock:
            self._send_unlocked("G90", log_cb=log_cb)
            self._send_unlocked(" ".join(parts), log_cb=log_cb)
            self._send_unlocked("M114", log_cb=log_cb)
            return self.last_position

    def send_raw(self, cmd: str, log_cb=None) -> list[str]:
        """Send an arbitrary G-code / M-code command."""
        clean = cmd.strip()
        if not clean:
            return []
        with self._lock:
            return self._send_unlocked(clean, log_cb=log_cb)


def main(port: str = PORT, baud: int = BAUD):
    with serial.Serial(port, baud, timeout=2) as ser:
        time.sleep(2)
        ser.reset_input_buffer()
        send(ser, "M888 P0")
        send(ser, "M1112")
        print("Commands: 'z -0.5', 'x 5', 'y -2', 'p' (print position), 'h' (home), 'q'")
        print("Or type any G-code, e.g. G1 X0 Y280 F600")
        while True:
            c = input("> ").split()
            if not c:
                continue
            if c[0] == "q":
                break
            if c[0].lower().startswith(("g", "m")):
                send(ser, " ".join(c).upper())
                continue
            if c[0] == "p":
                send(ser, "M114")
            elif c[0] == "h":
                send(ser, "M1112")
            elif c[0] in "xyz" and len(c) == 2:
                send(ser, "G91")
                send(ser, f"G1 {c[0].upper()}{c[1]} F{DEFAULT_FEED}")
                send(ser, "G90")
                send(ser, "M114")


if __name__ == "__main__":
    main()
