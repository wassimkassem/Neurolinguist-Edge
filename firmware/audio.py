# I2S capture from the SPH0645 straight to a WAV file on the microSD.
# microSD: streams 4 KB in, 2 KB out. Internal flash: buffers in RAM, writes after.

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
def _to16_at(src: ptr32, dst: ptr16, off: int, n: int) -> int:
    # Same conversion, written straight into the RAM recording at sample offset `off`
    # (no slice copy: memoryview slice assignment into a 1.8 MB buffer is far too slow).
    # Returns half the block's peak-to-peak swing: the level meter's input. The SPH0645
    # has a large DC offset, so a plain peak would sit near -16 dBFS even in silence.
    lo = 32767
    hi = -32768
    for i in range(n):
        v = src[i] >> 16
        dst[off + i] = v
        v = v & 0xFFFF
        if v > 32767:
            v = v - 65536
        if v < lo:
            lo = v
        if v > hi:
            hi = v
    return (hi - lo) >> 1


@micropython.viper
def _peak16(buf: ptr16, n: int) -> int:
    # Half peak-to-peak (DC-free), as _to16_at.
    lo = 32767
    hi = -32768
    for i in range(n):
        v = buf[i]
        if v > 32767:             # ptr16 reads unsigned; make it signed
            v = v - 65536
        if v < lo:
            lo = v
        if v > hi:
            hi = v
    return (hi - lo) >> 1


@micropython.viper
def _peak32(buf: ptr32, n: int) -> int:
    lo = 32767
    hi = -32768
    for i in range(n):
        v = (buf[i] >> 16) & 0xFFFF
        if v > 32767:
            v = v - 65536
        if v < lo:
            lo = v
        if v > hi:
            hi = v
    return (hi - lo) >> 1


def wav_header(data_bytes, rate=config.SAMPLE_RATE, bits=config.BITS, channels=1):
    block = channels * bits // 8
    return struct.pack("<4sI4s4sIHHIIHH4sI",
                       b"RIFF", 36 + data_bytes, b"WAVE",
                       b"fmt ", 16, 1, channels, rate, rate * block, block, bits,
                       b"data", data_bytes)


def make_mic():
    # SEL tied to GND = left channel. If a recording comes back silent at bring-up
    # step 5, move SEL to 3V (right channel) before touching the code.
    # Bigger DMA buffer = more slack while the screen redraws. Falls back if internal
    # DMA memory is short.
    for ibuf in (80000, 40000):
        try:
            return I2S(0,
                       sck=Pin(config.PIN_MIC_BCLK), ws=Pin(config.PIN_MIC_WS),
                       sd=Pin(config.PIN_MIC_DOUT),
                       mode=I2S.RX, bits=32, format=I2S.MONO,
                       rate=config.SAMPLE_RATE, ibuf=ibuf)
        except (OSError, MemoryError, ValueError):
            pass
    raise OSError("I2S init failed")


_RAM = None                       # one recording buffer, allocated once and reused


def ram_seconds():
    """Longest recording that fits in RAM (PSRAM on the Feather V2), with margin.
    Once the buffer is reserved, that buffer's length is the answer."""
    per_s = config.SAMPLE_RATE * config.BITS // 8
    if _RAM is not None:
        return len(_RAM) // per_s
    import gc
    gc.collect()
    return max(0, (gc.mem_free() - 200 * 1024) // per_s)


def reserve(seconds):
    """Allocate the recording buffer once, early (at boot). A fresh 1.8 MB allocation per
    session fails after the first upload fragments the heap."""
    global _RAM
    if _RAM is None:
        per_s = config.SAMPLE_RATE * config.BITS // 8
        _RAM = bytearray(min(seconds, ram_seconds()) * per_s)
    return len(_RAM)


def record(path, seconds, button, on_tick=None, to_ram=None, on_save=None):
    """Record to path until `seconds` pass or the button is pressed.

    to_ram=True captures into RAM and writes the file after the button press. Internal
    flash writes at ~64 KB/s and stalls the I2S reads, so streaming to flash skips audio
    (measured: 6.9 s kept per 8.1 s spoken). Default: RAM unless recording to microSD.
    on_tick(elapsed_s, peak_0_to_32767) is called every config.TICK_MS for the live display.
    Returns the number of audio data bytes written.
    """
    bits = config.BITS
    if to_ram is None:
        to_ram = not path.startswith(config.SD_MOUNT)
    raw = bytearray(_READ)
    pcm = bytearray(_READ // 2)
    raw_mv, pcm_mv = memoryview(raw), memoryview(pcm)
    limit = config.SAMPLE_RATE * (bits // 8) * seconds
    ram = None
    if to_ram:
        reserve(seconds)
        limit = min(limit, len(_RAM))
        ram = _RAM
        ram_mv = memoryview(ram)
    mic = make_mic()
    total = 0
    peak = 0
    f = None
    # Latch the stop press in an interrupt: a quick tap can fall between two polls while
    # the loop is busy reading I2S or drawing the level bar.
    stop = [False]
    armed = [time.ticks_add(time.ticks_ms(), 1000)]

    def _on_press(_):
        if time.ticks_diff(time.ticks_ms(), armed[0]) > 0:
            stop[0] = True
    try:
        button.irq(trigger=Pin.IRQ_FALLING, handler=_on_press)
    except (AttributeError, TypeError):
        pass                                  # test shim without irq
    try:
        if not to_ram:
            f = open(path, "wb")
            f.write(wav_header(0))            # placeholder; patched below
        # Discard the first 0.25 s: the SPH0645 needs a moment after clocks start.
        for _ in range(4):
            mic.readinto(raw)
        t0 = time.ticks_ms()
        last_tick = t0
        while total < limit:
            if stop[0] or (button.value() == 0 and time.ticks_diff(time.ticks_ms(), t0) > 1000):
                break
            n = mic.readinto(raw)
            if bits == 16:
                take = min(n // 2, limit - total)      # stop exactly at the limit
                if to_ram:
                    p = _to16_at(raw, ram, total // 2, take // 2)
                else:
                    _to16(raw, pcm, n // 4)
                    f.write(pcm_mv[:take])
                    p = _peak16(pcm, take // 2)
            else:
                take = min(n, limit - total)
                if to_ram:
                    ram_mv[total:total + take] = raw_mv[:take]
                else:
                    f.write(raw_mv[:take])
                p = _peak32(raw, take // 4)
            total += take
            if p > peak:
                peak = p
            now = time.ticks_ms()
            if on_tick and time.ticks_diff(now, last_tick) >= config.TICK_MS:
                on_tick(time.ticks_diff(now, t0) // 1000, peak)
                peak = 0
                last_tick = now
    finally:
        mic.deinit()
        try:
            button.irq(handler=None)
        except (AttributeError, TypeError):
            pass
    if to_ram:
        with open(path, "wb") as f:
            f.write(wav_header(total))
            for i in range(0, total, 32768):
                if on_save:
                    on_save(i / max(total, 1))
                f.write(ram_mv[i:min(i + 32768, total)])
        ram = ram_mv = None
    else:
        f.seek(0)
        f.write(wav_header(total))        # real sizes
        f.close()
    return total
