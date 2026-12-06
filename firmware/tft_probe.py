# TFT diagnostic: tries the display at a slow 1 MHz clock with the likely jumper mix-ups
# (CS/DC swapped, MO/MI swapped). Each try fills the screen with a color for 4 s.
#     mpremote connect COM3 run tft_probe.py
# Note which line was printed when the screen changed color.
import time
from machine import SPI, Pin

import config
from ili9341 import Display, color565


class NoPin:
    OUT = 0

    def init(self, *a, **k):
        pass

    def __call__(self, *a):
        pass


tries = [
    ("as wired (CS=15, DC=33, MO=19, MI=21)", 15, 33, 19, 21, (255, 0, 0)),
    ("CS/DC swapped", 33, 15, 19, 21, (0, 255, 0)),
    ("MO/MI swapped", 15, 33, 21, 19, (0, 0, 255)),
    ("both swapped", 33, 15, 21, 19, (255, 255, 0)),
]
Pin(config.PIN_SD_CS, Pin.OUT, value=1)
for name, cs, dc, mosi, miso, rgb in tries:
    Pin(cs, Pin.OUT, value=1)
    spi = SPI(1, baudrate=1_000_000, polarity=0, phase=0,
              sck=Pin(config.PIN_SCK), mosi=Pin(mosi), miso=Pin(miso))
    print("try:", name, "-> screen should turn", rgb)
    try:
        d = Display(spi, cs=Pin(cs), dc=Pin(dc), rst=NoPin(), width=320, height=240,
                    rotation=config.TFT_ROTATION, mirror=config.TFT_MIRROR, bgr=config.TFT_BGR)
        d.clear(color565(*rgb))
    except Exception as e:
        print("   error:", e)
    time.sleep(4)
    spi.deinit()
print("done")
