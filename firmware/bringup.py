# Bring-up ladder (steps 2-6 of the build plan). Runs every step in order and prints
# PASS/FAIL with the fix for each failure:
#     mpremote connect COM3 run bringup.py
# Or one step at a time from the REPL:  import bringup; bringup.step_display()

import os
import time
from machine import I2C, Pin

import config
import storage


def step_display(spi):
    """Step 2: color bars on the TFT (or a test line on the OLED)."""
    from display import make_screen
    scr = make_screen(spi)
    if scr.kind == "tft":
        for i, c in enumerate((scr.RED, scr.GREEN, scr.ACCENT, scr.WHITE)):
            scr.d.fill_rectangle(i * 80, 0, 80, 120, c)
        scr.title(8, 140, "R  G  B  W")
        scr.text(8, 180, "Bars should read red, green, blue, white.")
        print("step 2: TFT. Bars must read red, green, blue, white, left to right.")
        print("        rotated/mirrored -> change TFT_ROTATION / TFT_MIRROR; red and blue swapped -> TFT_BGR")
    else:
        scr._lines("OLED OK", "bring-up step 2")
        print("step 2: no TFT found, using the OLED. Text should read 'OLED OK'.")
    return scr


def step_i2c():
    """Step 3: I2C devices. TFT V2 touch = 0x48, Lab 6 OLED = 0x3C."""
    i2c = I2C(0, scl=Pin(config.PIN_SCL), sda=Pin(config.PIN_SDA), freq=400000)
    found = [hex(a) for a in i2c.scan()]
    print("step 3: I2C devices:", found or "none")
    print("        0x48 = TFT touch, 0x3c = OLED. TFT with no 0x48 is fine for the demo (touch unused).")


def step_storage(spi):
    """Step 4: mount, then write/read back 1 MB."""
    mode = storage.mount(spi)
    block = bytes(range(256)) * 16           # 4 KB
    path = storage.ROOT + "/bringup.bin"
    t0 = time.ticks_ms()
    with open(path, "wb") as f:
        for _ in range(256):
            f.write(block)
    t_w = time.ticks_diff(time.ticks_ms(), t0)
    ok = True
    with open(path, "rb") as f:
        for _ in range(256):
            if f.read(4096) != block:
                ok = False
                break
    os.remove(path)
    rate = 1024 * 1000 / max(t_w, 1)
    need = config.SAMPLE_RATE * config.BITS // 8 / 1024
    print("step 4: storage = {}; 1 MB in {} ms ({:.0f} KB/s, need {:.0f}); read back {}".format(
        mode, t_w, rate, need, "PASS" if ok else "FAIL"))
    print("        max recording now: {} s".format(storage.max_record_seconds()))
    if mode == "flash":
        print("        no microSD: check it is inserted and FAT32. Flash works, just shorter.")


def step_mic(seconds=5):
    """Step 5: 5 s of speech. Prints peak levels; copy the file off and listen."""
    import audio
    btn = Pin(config.PIN_BUTTON, Pin.IN)
    peaks = []
    path = storage.ROOT + "/mic_test.wav"
    print("step 5: speak now for {} s...".format(seconds))
    n = audio.record(path, seconds, btn, on_tick=lambda s, p: peaks.append(p))
    top = max(peaks) if peaks else 0
    print("        {} bytes, peak per 0.5 s: {}".format(n, peaks))
    if top < 300:
        print("        FAIL: silent. Check BCLK/LRCL/DOUT wiring, then move SEL from GND to 3V.")
    elif top > 32000:
        print("        WARN: clipping. Speak from 30 cm, not into the mic.")
    else:
        print("        PASS. Listen: mpremote cp :{} .".format(path))


def step_record60():
    """Step 6: a 60 s file must have exactly 60 s of audio (no dropped blocks)."""
    import audio
    btn = Pin(config.PIN_BUTTON, Pin.IN)
    secs = min(60, storage.max_record_seconds())
    path = storage.ROOT + "/rec_test.wav"
    print("step 6: recording {} s, stay quiet or talk...".format(secs))
    audio.record(path, secs, btn)
    size = storage.size(path)
    expect = config.SAMPLE_RATE * config.BITS // 8 * secs + 44
    print("        file {} bytes, expected {}: {}".format(
        size, expect, "PASS" if size == expect else "FAIL (dropped audio: lower SPI_BAUD)"))
    os.remove(path)


def run_all():
    spi = storage.make_bus()
    step_display(spi)
    step_i2c()
    step_storage(spi)
    step_mic()
    step_record60()
    print("bring-up done. Next: deploy.ps1 without -NoMain, then press RESET.")


if __name__ == "__main__":
    run_all()
