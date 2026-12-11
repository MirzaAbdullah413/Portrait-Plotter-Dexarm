import sys
import time
from pathlib import Path

import serial
from serial.tools import list_ports

PORT, BAUD = "COM10", 115200
AVAILABLE_PORTS = ("COM3", "COM10")


def list_detected_ports() -> list[str]:
    """Return serial port device names detected on the system."""
    return [p.device for p in list_ports.comports()]


def _is_candidate_dexarm_port(port_info) -> bool:
    """Return True if a serial port looks like a USB/serial device rather than Bluetooth or Intel AMT."""
    hwid = (getattr(port_info, "hwid", "") or "").upper()
    desc = (getattr(port_info, "description", "") or "").upper()
    mfg = (getattr(port_info, "manufacturer", "") or "").upper()

    if "BTHENUM" in hwid or "BLUETOOTH" in desc:
        return False
    if "ACTIVE MANAGEMENT" in desc:
        return False

    combined = f"{hwid} {desc} {mfg}"
    return any(
        tok in combined
        for tok in ("USB", "DEXARM", "ROTRICS", "STM", "CH340", "CP210", "FTDI", "ARDUINO", "CDC", "UART")
    )


def list_candidate_dexarm_ports(preferred_port: str | None = None) -> list[str]:
    """Return ordered candidate serial ports that could be a connected DexArm."""
    candidates = [p.device for p in list_ports.comports() if _is_candidate_dexarm_port(p)]
    priority: list[str] = []
    for p in (preferred_port, PORT, *AVAILABLE_PORTS):
        if p and p in candidates and p not in priority:
            priority.append(p)
    for p in candidates:
        if p not in priority:
            priority.append(p)
    return priority


def _probe_dexarm_port(port: str, baud: int = BAUD) -> tuple[bool, str]:
    """Open a candidate serial port briefly and verify DexArm responds to M115/M114."""
    firmware = ""
    with serial.Serial(port, baud, timeout=0.4) as ser:
        time.sleep(1.8)
        ser.reset_input_buffer()

        for cmd, wait_s in (("M115", 1.5), ("M114", 1.2)):
            ser.write((cmd + "\r\n").encode())
            deadline = time.monotonic() + wait_s
            saw_ok = False
            saw_data = False
            while time.monotonic() < deadline:
                line = ser.readline().decode(errors="ignore").strip()
                if not line:
                    continue
                if "FIRMWARE_NAME" in line.upper():
                    firmware = line
                    saw_data = True
                elif "X:" in line.upper() and "Y:" in line.upper():
                    saw_data = True
                if line.lower().startswith("ok"):
                    saw_ok = True
                    break
            if saw_ok or saw_data:
                return True, firmware
    return False, ""


def detect_dexarm(preferred_port: str | None = None, baud: int = BAUD) -> dict:
    """Detect whether a Rotrics DexArm is connected on any candidate USB serial port."""
    all_ports = list_detected_ports()
    candidates = list_candidate_dexarm_ports(preferred_port=preferred_port)
    if not candidates:
        return {
            "connected": False,
            "port": None,
            "firmware": "",
            "detected_ports": all_ports,
            "candidates": [],
            "reason": "No USB serial port for Rotrics DexArm was detected.",
        }

    errors: list[str] = []
    for port in candidates:
        try:
            ok, firmware = _probe_dexarm_port(port, baud=baud)
            if ok:
                return {
                    "connected": True,
                    "port": port,
                    "firmware": firmware,
                    "detected_ports": all_ports,
                    "candidates": candidates,
                    "reason": f"Rotrics DexArm detected on {port}.",
                }
            errors.append(f"{port}: no response")
        except Exception as exc:
            errors.append(f"{port}: {exc}")

    return {
        "connected": False,
        "port": None,
        "firmware": "",
        "detected_ports": all_ports,
        "candidates": candidates,
        "reason": f"DexArm not detected ({'; '.join(errors)}).",
    }


def send(ser: serial.Serial, cmd: str, log_cb=None, stop_event=None, max_wait_s: float = 120.0):
    """Send a single G-code command and wait for DexArm's 'ok' acknowledgement."""
    def log(msg: str):
        if log_cb:
            log_cb(msg)
        else:
            print(msg)

    ser.write((cmd + "\r\n").encode())
    deadline = time.monotonic() + max_wait_s
    while True:
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError("G-code streaming stopped by user.")
        line = ser.readline().decode(errors="ignore").strip()
        if line:
            log(f"> {cmd}   < {line}")
            if line.startswith("ok"):
                return
            if line.lower().startswith("error"):
                raise RuntimeError(f"DexArm returned error for '{cmd}': {line}")
        elif time.monotonic() > deadline:
            raise TimeoutError(f"Timed out waiting for 'ok' from DexArm after '{cmd}'.")


def _sleep_interruptible(seconds: float, stop_event=None):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError("G-code streaming stopped by user.")
        time.sleep(min(0.1, max(0.0, end - time.monotonic())))


def send_gcode_file(
    path,
    port: str = PORT,
    baud: int = BAUD,
    log_cb=None,
    progress_cb=None,
    stop_event=None,
):
    """Stream a G-code file to Rotrics DexArm over serial."""
    def log(msg: str):
        if log_cb:
            log_cb(msg)
        else:
            print(msg)

    gcode_path = Path(path)
    if not gcode_path.exists():
        raise FileNotFoundError(f"G-code file not found: {gcode_path}")

    commands = []
    for raw in gcode_path.read_text(encoding="utf-8").splitlines():
        cmd = raw.split(";")[0].strip()
        if cmd:
            commands.append(cmd)
    if not commands:
        raise ValueError(f"No G-code commands found in {gcode_path}")

    total = len(commands)
    log(f"Connecting to Rotrics DexArm on {port} @ {baud} baud ({total} commands)...")

    with serial.Serial(port, baud, timeout=2) as ser:
        _sleep_interruptible(2.0, stop_event=stop_event)
        ser.reset_input_buffer()
        send(ser, "M888 P0", log_cb=log_cb, stop_event=stop_event)
        send(ser, "M1112", log_cb=log_cb, stop_event=stop_event)

        try:
            for idx, cmd in enumerate(commands, start=1):
                if stop_event is not None and stop_event.is_set():
                    raise InterruptedError("G-code streaming stopped by user.")
                send(ser, cmd, log_cb=log_cb, stop_event=stop_event)
                if progress_cb:
                    progress_cb(idx, total)
        except InterruptedError:
            log("Stop requested — lifting pen and returning home (M1112)...")
            try:
                ser.write(b"M1112\r\n")
            except Exception:
                pass
            raise

    log(f"Finished sending {total} commands to DexArm on {port}.")
    return {"port": port, "baud": baud, "commands_sent": total}


def home_dexarm(port: str = PORT, baud: int = BAUD, log_cb=None):
    """Connect briefly to set pen holder module (M888 P0) and home DexArm (M1112)."""
    def log(msg: str):
        if log_cb:
            log_cb(msg)
        else:
            print(msg)

    log(f"Homing DexArm on {port} @ {baud} baud...")
    with serial.Serial(port, baud, timeout=2) as ser:
        time.sleep(2.0)
        ser.reset_input_buffer()
        send(ser, "M888 P0", log_cb=log_cb)
        send(ser, "M1112", log_cb=log_cb)
    log(f"DexArm homed on {port}.")


def main(path, port=PORT):
    send_gcode_file(path, port=port)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python Send_GCode.py <gcode_path> [COM3|COM10]")
    cli_port = sys.argv[2] if len(sys.argv) >= 3 else PORT
    main(sys.argv[1], port=cli_port)
