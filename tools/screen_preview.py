"""Render every device screen to PNG on a laptop, through the real firmware code.

The ILI9341 driver (firmware/lib/ili9341.py) and display.py run unchanged; a fake SPI
bus decodes the column/page/RAM-write commands into a 320x240 image. Lets the UI be
reviewed before flashing.

    python tools/screen_preview.py            # writes previews/*.png and previews/all.png
"""
import os
import sys
import types

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FW = os.path.join(ROOT, "firmware")
OUT = os.path.join(ROOT, "previews")

# MicroPython's built-in 8x8 font (extmod/font_petme128_8x8.h, MIT, Damien P. George):
# 96 glyphs x 8 column bytes, LSB = top row.
FONT = bytes.fromhex("00000000000000000000004f4f0000000007070000070700147f7f14147f7f1400242e6b6b3a1200006333180c66630000327f4d4d777250000000040603010000001c3e63410000000041633e1c0000082a3e1c1c3e2a080008083e3e080800000080e0600000000008080808080800000000606000000000406030180c0602003e7f49457f3e000040447f7f40400000627351494f460000226349497f360000181814167f7f1000276745457d3900003e7f49497b3200000303797d07030000367f49497f360000266f49497f3e000000002424000000000080e46400000000081c3663414100001414141414140000414163361c080000020351590f0600003e7f414d4f2e00007c7e0b0b7e7c00007f7f49497f3600003e7f4141632200007f7f41633e1c00007f7f4949414100007f7f0909010100003e7f41497b3a00007f7f08087f7f000000417f7f410000002060417f3f0100007f7f1c36634100007f7f4040404000007f7f060c067f7f007f7f0e1c7f7f00003e7f41417f3e00007f7f09090f0600001e3f21617f5e00007f7f19396f460000266f49497b32000001017f7f010100003f7f40407f3f00001f3f60603f1f00007f7f3018307f7f0063771c1c77630000070f78780f0700006171594d47430000007f7f414100000002060c18306040000041417f7f000000080c06060c0800c0c0c0c0c0c0c0c0000001030604000000207454547c7800007f7f44447c380000387c44446c280000387c44447f7f0000387c54545c580000087e7f090302000098bca4a4fc7c00007f7f04047c78000000007d7d0000000040c08080fd7d00007f7f30386c44000000417f7f400000007c7c1830187c7c007c7c04047c780000387c44447c380000fcfc24243c180000183c2424fcfc00007c7c04040c080000485c545474200004043f7f44642000003c7c40407c3c00001c3c60603c1c00001c7c3018307c1c00446c38386c4400009cbca0a0fc7c00004464745c4c44000008083e77414100000000ffff000000004141773e0808000002030103020301aa55aa55aa55aa55")

# ---------------------------------------------------------------- MicroPython shims
mp = types.ModuleType("micropython")
mp.const = lambda x: x
mp.viper = mp.native = lambda f: f
sys.modules["micropython"] = mp
import builtins  # noqa: E402
builtins.ptr8 = builtins.ptr16 = builtins.ptr32 = object   # viper annotations (bytes view)

fb = types.ModuleType("framebuf")
fb.RGB565, fb.MONO_HLSB, fb.MONO_VLSB = 1, 3, 0


class FrameBuffer:
    def __init__(self, buf, w, h, fmt):
        self.buf, self.w, self.h, self.fmt = buf, w, h, fmt

    def pixel(self, x, y, c=None):
        if not (0 <= x < self.w and 0 <= y < self.h):
            return 0
        if self.fmt == fb.RGB565:
            i = 2 * (y * self.w + x)
            if c is None:
                return self.buf[i] | (self.buf[i + 1] << 8)
            self.buf[i], self.buf[i + 1] = c & 0xFF, (c >> 8) & 0xFF
        else:                                           # MONO_HLSB
            i = (y * self.w + x) // 8
            bit = 7 - (x % 8)
            if c is None:
                return (self.buf[i] >> bit) & 1
            if c:
                self.buf[i] |= 1 << bit
            else:
                self.buf[i] &= ~(1 << bit) & 0xFF

    def fill(self, c):
        for y in range(self.h):
            for x in range(self.w):
                self.pixel(x, y, c)

    def text(self, s, x0, y0, c=1):
        for k, ch in enumerate(s):
            o = ord(ch)
            if not 32 <= o <= 127:
                o = 127
            g = FONT[(o - 32) * 8:(o - 32) * 8 + 8]
            for col in range(8):
                for row in range(8):
                    if (g[col] >> row) & 1:
                        self.pixel(x0 + 8 * k + col, y0 + row, c)


fb.FrameBuffer = FrameBuffer
sys.modules["framebuf"] = fb

machine = types.ModuleType("machine")


class Pin:
    OUT, IN = 1, 0

    def __init__(self, *a, **k):
        self.v = 0

    def init(self, *a, **k):
        pass

    def __call__(self, v=None):
        if v is not None:
            self.v = v
        return self.v


machine.Pin = Pin
machine.I2C = object
sys.modules["machine"] = machine


class FakeSPI:
    """Decodes ILI9341 CASET/PASET/RAMWR traffic into an RGB image."""

    def __init__(self):
        self.img = Image.new("RGB", (320, 240))
        self.px = self.img.load()
        self.dc = None
        self.cmd = None
        self.win = [0, 0, 319, 239]
        self.pos = 0
        self.writes = 0
        self.bytes = 0

    def write(self, data):
        self.writes += 1
        self.bytes += len(data)
        if self.dc() == 0:
            self.cmd = data[0]
            self.pos = 0
            return
        if self.cmd in (0x2A, 0x2B) and len(data) == 4:
            a, b = (data[0] << 8) | data[1], (data[2] << 8) | data[3]
            if self.cmd == 0x2A:
                self.win[0], self.win[2] = a, b
            else:
                self.win[1], self.win[3] = a, b
        elif self.cmd == 0x2C:
            x0, y0, x1, y1 = self.win
            w = x1 - x0 + 1
            for i in range(0, len(data) - 1, 2):
                n = self.pos + i // 2
                x, y = x0 + n % w, y0 + n // w
                if 0 <= x < 320 and 0 <= y < 240:
                    v = (data[i] << 8) | data[i + 1]
                    r, g, b = (v >> 11) & 0x1F, (v >> 5) & 0x3F, v & 0x1F
                    self.px[x, y] = (r * 255 // 31, g * 255 // 63, b * 255 // 31)
            self.pos += len(data) // 2


# ---------------------------------------------------------------- firmware import
sys.path[:0] = [FW, os.path.join(FW, "lib")]
os.chdir(FW)                                      # font path is relative
sys.modules["secrets"] = types.SimpleNamespace(
    WIFI_SSID="x", WIFI_PASSWORD="x", BRIDGE_URL="http://x", DEVICE_KEY="x")
import ili9341  # noqa: E402

ili9341.sleep = lambda s: None                    # skip init delays
import display  # noqa: E402

spi = FakeSPI()
_orig_init = ili9341.Display.__init__


def _init(self, spi_, cs, dc, rst, **k):
    spi_.dc = dc
    _orig_init(self, spi_, cs, dc, rst, **k)


ili9341.Display.__init__ = _init
scr = display.TftScreen(spi)


def snap(name):
    os.makedirs(OUT, exist_ok=True)
    big = spi.img.resize((640, 480), Image.NEAREST)
    big.save(os.path.join(OUT, name + ".png"))
    return big


import math  # noqa: E402
import random  # noqa: E402

config_mod = sys.modules["config"]
shots = []
scr.idle(4.14, 0, "flash", 57); shots.append(snap("01_idle"))
scr.stimulus(None); scr.countdown(3); shots.append(snap("02_prompt"))
scr._label = None
scr.recording(0, 57, 0)                           # pre-draw before capture
spi.writes = spi.bytes = 0
random.seed(3)
cost = []
for k in range(1, 95):                            # ~23 s of speech at 4 Hz
    syll = abs(math.sin(k * 0.9)) * (0.4 + 0.6 * random.random())
    gap = (k % 17) in (0, 1, 2)                   # pauses
    peak = 0 if gap else int(32767 * (10 ** ((-40 + 38 * syll) / 20)))
    w0, b0 = spi.writes, spi.bytes
    scr.recording(k // 4, 57, peak)
    cost.append((spi.writes - w0, spi.bytes - b0))
shots.append(snap("03_recording"))
scr.progress("Saving", 0.4); shots.append(snap("04_saving"))
scr.progress("Uploading", 0.7); shots.append(snap("05_uploading"))
scr.waiting(12); shots.append(snap("06_analyzing"))
feats = [
    ("filler_rate", 4.5, 99.9, 0.083, 0.021), ("repetition_rate", 4.5, 99.9, 0.05, 0.01),
    ("pitch_range", -4.2, 0.1, 61.2, 150.3), ("fragment_rate", 2.1, 98.2, 0.03, 0.01),
    ("information_unit_coverage", -1.3, 9.7, 0.31, 0.52), ("pitch_variability", -1.1, 13.6, 21.4, 31.0),
    ("words_per_utterance", 0.6, 72.6, 11.4, 9.8), ("mean_pause_duration", 0.4, 65.5, 0.62, 0.55)]
res = {"prediction": "Dementia", "confidence": 88.0,
       "top_features": [{"name": n, "z_score": z} for n, z, *_ in feats[:3]],
       "features": [{"name": n, "z": z, "pct": p, "value": v, "mean": m} for n, z, p, v, m in feats]}
scr.result(res); shots.append(snap("07_result_dementia"))
scr.result({"prediction": "Control", "confidence": 71.0, "top_features": [
    {"name": "syntactic_complexity", "z_score": 3.2}, {"name": "pitch_variability", "z_score": -2.3},
    {"name": "words_per_utterance", "z_score": 2.1}]}); shots.append(snap("08_result_control"))
for pg in range(2):
    scr.markers(res, pg); shots.append(snap("{:02d}_markers{}".format(9 + pg, pg + 1)))
scr.error("WiFi: could not join iPhone"); shots.append(snap("13_error"))

cols = 4
rows = (len(shots) + cols - 1) // cols
sheet = Image.new("RGB", (cols * 660 + 20, rows * 500 + 20), (40, 40, 40))
for i, im in enumerate(shots):
    sheet.paste(im, (20 + (i % cols) * 660, 20 + (i // cols) * 500))
sheet.save(os.path.join(OUT, "all.png"))
sec = [c for k, c in enumerate(cost, 1) if k % 4 == 0]
sub = [c for k, c in enumerate(cost, 1) if k % 4]
print("recording tick: sweep-only {} writes / {} B; with timer {} writes / {} B".format(
    max(w for w, b in sub), max(b for w, b in sub), max(w for w, b in sec), max(b for w, b in sec)))
print("wrote", OUT)
