# Dropout diagnostic.
#     mpremote connect COM3 run rec_probe.py
# A: true sample rate (read only, no writes).
# B: flash write speed by chunk size (recording needs 31 KB/s, with headroom).
# C: the real record loop at two read sizes: audio captured vs wall time. Any shortfall
#    means the I2S buffer overflowed and audio was skipped (heard as jitter).
import os
import time

import audio
import config
import storage
from machine import I2S, Pin

storage.mount(storage.make_bus())
RATE = config.SAMPLE_RATE


def mic(ibuf=40000):
    return I2S(0, sck=Pin(config.PIN_MIC_BCLK), ws=Pin(config.PIN_MIC_WS),
               sd=Pin(config.PIN_MIC_DOUT), mode=I2S.RX, bits=32,
               format=I2S.MONO, rate=RATE, ibuf=ibuf)


# A
m = mic()
buf = bytearray(4096)
for _ in range(4):
    m.readinto(buf)
t0 = time.ticks_ms()
got = 0
while time.ticks_diff(time.ticks_ms(), t0) < 5000:
    got += m.readinto(buf)
dt = time.ticks_diff(time.ticks_ms(), t0)
m.deinit()
print("A rate: {:.0f} samples/s (target {})".format(got / 4 * 1000 / dt, RATE))

# B
path = storage.ROOT + "/probe.bin"
for size in (2048, 8192, 16384, 32768):
    block = bytearray(size)
    n = max(1, 262144 // size)
    t0 = time.ticks_ms()
    with open(path, "wb") as f:
        for _ in range(n):
            f.write(block)
    dt = time.ticks_diff(time.ticks_ms(), t0)
    os.remove(path)
    print("B write {:>5} B chunks: {:.0f} KB/s".format(size, n * size / 1024 * 1000 / max(dt, 1)))


# C
def loop(read_bytes, secs=8):
    m = mic()
    raw = bytearray(read_bytes)
    pcm = bytearray(read_bytes // 2)
    for _ in range(4):
        m.readinto(raw)
    total = 0
    t0 = time.ticks_ms()
    with open(path, "wb") as f:
        while time.ticks_diff(time.ticks_ms(), t0) < secs * 1000:
            n = m.readinto(raw)
            audio._to16(raw, pcm, n // 4)
            f.write(pcm)
            total += n // 2
    dt = time.ticks_diff(time.ticks_ms(), t0)
    m.deinit()
    os.remove(path)
    audio_s = total / 2 / RATE
    print("C read {:>5} B: {:.2f} s audio in {:.2f} s wall -> {}".format(
        read_bytes, audio_s, dt / 1000, "OK" if audio_s >= dt / 1000 - 0.1 else "SKIPPING"))


loop(4096)
loop(16384)
