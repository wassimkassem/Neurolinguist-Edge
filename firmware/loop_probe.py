# Times each stage of the RAM recording loop for ~3 s of audio.
#     mpremote connect COM3 run loop_probe.py
# Real time budget: 64 ms per 4096-byte read (1024 samples at 16 kHz).
import time

import audio
import config

READ = audio._READ
raw = bytearray(READ)
pcm = bytearray(READ // 2)
ram = bytearray(32000 * 4)
ram_mv = memoryview(ram)
pcm_mv = memoryview(pcm)
mic = audio.make_mic()
for _ in range(4):
    mic.readinto(raw)

t = {"read": 0, "to16": 0, "peak": 0, "copy": 0}
iters = 0
total = 0
t0 = time.ticks_us()
while total + READ // 2 <= len(ram):
    a = time.ticks_us()
    n = mic.readinto(raw)
    b = time.ticks_us()
    audio._to16(raw, pcm, n // 4)
    c = time.ticks_us()
    audio._peak16(pcm, n // 4)
    d = time.ticks_us()
    ram_mv[total:total + n // 2] = pcm_mv[:n // 2]
    e = time.ticks_us()
    t["read"] += time.ticks_diff(b, a)
    t["to16"] += time.ticks_diff(c, b)
    t["peak"] += time.ticks_diff(d, c)
    t["copy"] += time.ticks_diff(e, d)
    total += n // 2
    iters += 1
wall = time.ticks_diff(time.ticks_us(), t0) / 1e6
mic.deinit()
print("iters {}  bytes/read {}  audio {:.2f} s  wall {:.2f} s".format(
    iters, n, total / 32000, wall))
for k, v in t.items():
    print("  {:5s} {:7.2f} ms per iteration".format(k, v / iters / 1000))
