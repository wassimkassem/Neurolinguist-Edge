# Dropout diagnostic: records 10 s exactly like audio.record and times every step.
#     mpremote connect COM3 run rec_probe.py
# The I2S buffer holds ibuf / (rate * 4) seconds of audio. Any loop iteration longer than
# that loses audio (heard as a chop). Prints the slowest writes and iterations.
import time
from machine import Pin

import audio
import config
import storage

storage.mount(storage.make_bus())
slack_ms = 40000 * 1000 // (config.SAMPLE_RATE * 4)
raw = bytearray(audio._READ)
pcm = bytearray(audio._READ // 2)
mic = audio.make_mic()
path = storage.ROOT + "/probe.wav"
writes, loops = [], []
t_end = time.ticks_add(time.ticks_ms(), 10000)
with open(path, "wb") as f:
    for _ in range(4):
        mic.readinto(raw)
    last = time.ticks_ms()
    while time.ticks_diff(t_end, time.ticks_ms()) > 0:
        n = mic.readinto(raw)
        audio._to16(raw, pcm, n // 4)
        t0 = time.ticks_ms()
        f.write(pcm)
        t1 = time.ticks_ms()
        writes.append(time.ticks_diff(t1, t0))
        loops.append(time.ticks_diff(t1, last))
        last = t1
mic.deinit()
import os
os.remove(path)
writes.sort()
loops.sort()
print("storage:", storage.ROOT, " buffer slack:", slack_ms, "ms")
print("writes: n={} median={} ms  slowest={}".format(len(writes), writes[len(writes) // 2], writes[-5:]))
print("loop:   median={} ms  slowest={}".format(loops[len(loops) // 2], loops[-5:]))
over = sum(1 for x in loops if x > slack_ms)
print("iterations longer than slack (= dropouts):", over)
