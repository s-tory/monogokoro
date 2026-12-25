"""Hold the hunger LED at one stage, to check the wiring. The daemon must not be running.

python host/led.py 1        # 0 off, 1 on, 2 blink 1.5 s on/off, 3 blink 0.3 s on/off,
                            # 4 breathe

Sends the stage once a second and keeps reading, as the daemon does. After it exits the LED should
go dark by itself within about 3 s; if it stays lit, the timeout in the firmware is not working.
"""

import argparse
import glob
import time

import serial

p = argparse.ArgumentParser()
p.add_argument("stage", choices=list("01234"))
p.add_argument("--seconds", type=float, default=8.0)
p.add_argument("--port", default=None)
args = p.parse_args()

port = args.port or glob.glob("/dev/serial/by-id/usb-Espressif_*")[0]
with serial.Serial(port, 115200, timeout=0.1, exclusive=True) as s:
    end = time.monotonic() + args.seconds
    due = 0.0
    received = 0
    while (now := time.monotonic()) < end:
        if now >= due:
            s.write(b"L" + args.stage.encode())
            due = now + 1.0
        received += len(s.read(4096))
print(f"stage {args.stage}: held {args.seconds} s, {received} bytes of audio read meanwhile")
