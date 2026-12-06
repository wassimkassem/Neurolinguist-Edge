# Mic diagnostic: reads BOTH I2S slots at three clock rates and prints what each slot holds.
#     mpremote connect COM3 run mic_probe.py      (talk continuously while it runs)
# A live slot shows many distinct values and a min/max spread that grows when you talk.
# A dead/floating slot shows 1-2 distinct values (all 0x00000000 or all 0xffffffff).
import struct
import time
from machine import I2S, Pin

import config


def probe(rate):
    m = I2S(0, sck=Pin(config.PIN_MIC_BCLK), ws=Pin(config.PIN_MIC_WS),
            sd=Pin(config.PIN_MIC_DOUT), mode=I2S.RX, bits=32,
            format=I2S.STEREO, rate=rate, ibuf=20000)
    buf = bytearray(8192)
    for _ in range(6):            # let the mic wake up
        m.readinto(buf)
    m.readinto(buf)
    m.deinit()
    w = struct.unpack("<2048i", buf)
    a = [w[i] for i in range(0, len(w), 2)]
    b = [w[i] for i in range(1, len(w), 2)]
    for name, ch in (("slot A", a), ("slot B", b)):
        s = [x >> 14 for x in ch]   # 18-bit samples
        print("{:>5} Hz {}: distinct {:4d}  min {:7d}  max {:7d}  first {}".format(
            rate, name, len(set(ch)), min(s), max(s),
            " ".join("{:08x}".format(x & 0xFFFFFFFF) for x in ch[:3])))
    time.sleep_ms(200)


print("talk continuously...")
for r in (16000, 32000, 44100):
    probe(r)
