"""Listen to the ears' raw-audio stream (firmware: ../src/bin/main.rs).

Prints the level of each I2S slot every 100 ms, so tapping one mic shows which slot it is.
Optionally saves the stream as a 48 kHz stereo WAV for spectra.

    conda run -n monogokoro python rust/cochlea/host/listen.py
    conda run -n monogokoro python rust/cochlea/host/listen.py --wav tap.wav --seconds 20
"""

import argparse
import contextlib
import struct
import sys
import time
import wave

import numpy as np
import serial
from serial.tools import list_ports

MAGIC = b"PCv0"
HEADER = struct.Struct("<4sIHH")  # magic, seq, dropped, frames
RATE_HZ = 48_000
FRAMES = 384  # per packet; the 16 kHz firmware (before 2026-12-28) sent 128
ESPRESSIF_VID = 0x303A


def find_port() -> str:
    """Return the XIAO's USB Serial/JTAG port; refuse to guess when there is not exactly one."""
    ports = [p.device for p in list_ports.comports() if p.vid == ESPRESSIF_VID]
    if len(ports) != 1:
        sys.exit(f"expected one Espressif USB port (VID 303a), found {ports}; pass --port")
    return ports[0]


def packets(ser: serial.Serial):
    """Yield (seq, dropped, frames[n, 2] int16), resyncing on the magic after any garbage."""
    buf = b""
    while True:
        buf += ser.read(4096)
        while True:
            i = buf.find(MAGIC)
            if i < 0:
                buf = buf[-3:]
                break
            if len(buf) < i + HEADER.size:
                buf = buf[i:]
                break
            _, seq, dropped, n = HEADER.unpack_from(buf, i)
            end = i + HEADER.size + 4 * n
            if len(buf) < end:
                buf = buf[i:]
                break
            frames = np.frombuffer(buf[i + HEADER.size : end], dtype="<i2").reshape(n, 2)
            buf = buf[end:]
            yield seq, dropped, frames


def dbfs(x: np.ndarray) -> float:
    """RMS level of int16 samples in dB relative to full scale."""
    rms = np.sqrt(np.mean(x.astype(np.float64) ** 2))
    return 20 * np.log10(max(rms, 1e-9) / 32768)


def bar(db: float, floor: float = -96.0) -> str:
    """A text bar, one character per 2 dB above the 16-bit floor."""
    n = int(max(0.0, db - floor) / 2)
    return "#" * n


def main() -> None:
    """Parse the arguments, then print levels (and write the WAV) until stopped."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="serial device (default: the one Espressif USB port)")
    ap.add_argument("--wav", help="also save the stream here (48 kHz, slot 0 = left)")
    ap.add_argument("--seconds", type=float, help="stop after this long")
    args = ap.parse_args()

    port = args.port or find_port()
    with contextlib.ExitStack() as stack:
        wav = None
        if args.wav:
            wav = stack.enter_context(wave.open(args.wav, "wb"))
            wav.setnchannels(2)
            wav.setsampwidth(2)
            wav.setframerate(RATE_HZ)
        listen(port, wav, args.seconds)


def listen(port: str, wav, seconds: float | None) -> None:
    """Read packets from `port`, print slot levels every 100 ms, append frames to `wav` if given."""
    with serial.Serial(port, timeout=0.2) as ser:
        print(f"listening on {port}; slot 0 | slot 1 in dBFS every 100 ms (Ctrl-C to stop)")
        start = time.monotonic()
        last_seq = None
        gaps = 0
        window = []
        try:
            for seq, dropped, frames in packets(ser):
                if len(frames) != FRAMES:
                    sys.exit(f"{len(frames)} frames per packet, not {FRAMES}: not the 48 kHz firmware")
                if last_seq is not None and seq != (last_seq + 1) & 0xFFFFFFFF:
                    gaps += 1
                last_seq = seq
                if wav:
                    wav.writeframes(frames.tobytes())
                window.append(frames)
                if sum(len(f) for f in window) >= RATE_HZ // 10:
                    w = np.concatenate(window)
                    window = []
                    a, b = dbfs(w[:, 0]), dbfs(w[:, 1])
                    print(
                        f"seq {seq:7d} drop {dropped:3d} gap {gaps:3d} | {a:6.1f} {bar(a):<40} | {b:6.1f} {bar(b)}"
                    )
                if seconds and time.monotonic() - start > seconds:
                    break
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
