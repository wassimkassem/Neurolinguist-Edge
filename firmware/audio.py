# I2S capture from the SPH0645 straight to a WAV file on the microSD.
# Never holds the recording in RAM: 4 KB in, 2 KB (16-bit) or 4 KB (32-bit) out.

import struct
import time
import micropython
from machine import I2S, Pin

import config

_READ = 4096                      # 1024 32-bit I2S slots per read (64 ms at 16 kHz)


@micropython.viper
def _to16(src: ptr32, dst: ptr16, n: int):
    # SPH0645 sends 18 data bits MSB-first in a 32-bit slot: keep the top 16.
    for i in range(n):
        dst[i] = src[i] >> 16


@micropython.viper
def _peak16(buf: ptr16, n: int) -> int:
    m = 0
    for i in range(n):
        v = buf[i]
        if v > 32767:             # ptr16 reads unsigned; fold to magnitude
            v = 65536 - v
        if v > m:
            m = v
    return m


@micropython.viper
def _peak32(buf: ptr32, n: int) -> int:
    m = 0
    for i in range(n):
        v = (buf[i] >> 16) & 0xFFFF
        if v > 32767:
            v = 65536 - v
        if v > m:
            m = v
    return m


def wav_header(data_bytes, rate=config.SAMPLE_RATE, bits=config.BITS, channels=1):
    block = channels * bits // 8
    return struct.pack("<4sI4s4sIHHIIHH4sI",
                       b"RIFF", 36 + data_bytes, b"WAVE",
                       b"fmt ", 16, 1, channels, rate, rate * block, block, bits,
                       b"data", data_bytes)


def make_mic():
    # SEL tied to GND = left channel. If a recording comes back silent at bring-up
    # step 5, move SEL to 3V (right channel) before touching the code.
    return I2S(0,
               sck=Pin(config.PIN_MIC_BCLK), ws=Pin(config.PIN_MIC_WS),
               sd=Pin(config.PIN_MIC_DOUT),
               mode=I2S.RX, bits=32, format=I2S.MONO,
               rate=config.SAMPLE_RATE, ibuf=40000)   # ~0.6 s of slack for SD stalls


def record(path, seconds, button, on_tick=None):
    """Record to path until `seconds` pass or the button is pressed.

    on_tick(elapsed_s, peak_0_to_32767) is called about every 0.5 s for the level bar.
    Returns the number of audio data bytes written.
    """
    bits = config.BITS
    raw = bytearray(_READ)
    pcm = bytearray(_READ // 2)
    raw_mv, pcm_mv = memoryview(raw), memoryview(pcm)
    limit = config.SAMPLE_RATE * (bits // 8) * seconds
    mic = make_mic()
    total = 0
    peak = 0
    t0 = time.ticks_ms()
    last_tick = t0
    try:
        with open(path, "wb") as f:
            f.write(wav_header(0))            # placeholder; patched below
            # Discard the first 0.25 s: the SPH0645 needs a moment after clocks start.
            for _ in range(4):
                mic.readinto(raw)
            while total < limit:
                if button.value() == 0 and time.ticks_diff(time.ticks_ms(), t0) > 1000:
                    break
                n = mic.readinto(raw)
                if bits == 16:
                    _to16(raw, pcm, n // 4)
                    take = min(n // 2, limit - total)      # stop exactly at the limit
                    f.write(pcm_mv[:take])
                    total += take
                    p = _peak16(pcm, take // 2)
                else:
                    take = min(n, limit - total)
                    f.write(raw_mv[:take])
                    total += take
                    p = _peak32(raw, take // 4)
                if p > peak:
                    peak = p
                now = time.ticks_ms()
                if on_tick and time.ticks_diff(now, last_tick) >= 500:
                    on_tick(time.ticks_diff(now, t0) // 1000, peak)
                    peak = 0
                    last_tick = now
            f.seek(0)
            f.write(wav_header(total))        # real sizes
    finally:
        mic.deinit()
    return total
