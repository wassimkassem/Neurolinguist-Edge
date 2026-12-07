# Anti-aliased text for the TFT: 4-bit coverage glyphs blended against a known
# background. Fonts are built by tools/make_fonts.py (Inter, SIL OFL 1.1).
#
# The pixel loops are viper: no per-pixel heap objects. That matters during recording,
# when the 1.8 MB audio buffer leaves little heap and every garbage collection has to
# scan that buffer (hundreds of ms). draw(..., buf=) renders into a caller-owned buffer
# so the 1 Hz timer allocates nothing at all.
import struct

import micropython


@micropython.viper
def _fill(buf: ptr8, n: int, hi: int, lo: int):
    p = 0
    for i in range(n):
        buf[p] = hi
        buf[p + 1] = lo
        p += 2


@micropython.viper
def _blit(data: ptr8, off: int, rb: int, gw: int, h: int,
          buf: ptr8, stride: int, x0: int, lut: ptr8):
    for row in range(h):
        base = off + row * rb
        p = row * stride + 2 * x0
        for px in range(gw):
            v = data[base + (px >> 1)]
            if px & 1:
                a = v & 15
            else:
                a = v >> 4
            if a:
                buf[p] = lut[2 * a]
                buf[p + 1] = lut[2 * a + 1]
            p += 2


def _rgb(c):
    return ((c >> 11) & 0x1F) * 255 // 31, ((c >> 5) & 0x3F) * 255 // 63, (c & 0x1F) * 255 // 31


def _565(r, g, b):
    return ((r & 0xF8) << 8) | ((g & 0xFC) << 3) | (b >> 3)


class AAFont:
    def __init__(self, path):
        with open(path, "rb") as f:
            d = f.read()
        if d[:4] != b"AAF1":
            raise ValueError("not an AAF font: " + path)
        self.height, self.ascent, self.first, self.count = d[4], d[5], d[6], d[7]
        n = self.count
        self.widths = d[8:8 + n]
        self.offsets = struct.unpack("<" + "H" * n, d[8 + n:8 + 3 * n])
        self.data = d[8 + 3 * n:]
        self._luts = {}

    def _w(self, ch):
        i = ord(ch) - self.first
        return self.widths[i] if 0 <= i < self.count else 0

    def measure(self, s, tracking=0):
        if not s:
            return 0
        return sum(self._w(c) for c in s) + tracking * (len(s) - 1)

    def _lut(self, fg, bg):
        """32 bytes: big-endian RGB565 for coverage 0..15 between bg and fg."""
        key = (fg << 16) | bg
        lut = self._luts.get(key)
        if lut is None:
            fr, fg_, fb = _rgb(fg)
            br, bg_, bb = _rgb(bg)
            lut = bytearray(32)
            for a in range(16):
                c = _565(br + (fr - br) * a // 15, bg_ + (fg_ - bg_) * a // 15,
                         bb + (fb - bb) * a // 15)
                lut[2 * a] = (c >> 8) & 0xFF
                lut[2 * a + 1] = c & 0xFF
            if len(self._luts) > 24:
                self._luts.clear()
            self._luts[key] = lut
        return lut

    def draw(self, disp, x, y, s, fg, bg, tracking=0, max_w=None, buf=None):
        """Draw s with its top-left at (x, y) as one block. Returns the width drawn.
        buf: optional preallocated bytearray (at least width*height*2) to render into."""
        if max_w is not None:
            while s and self.measure(s, tracking) > max_w:
                s = s[:-1]
        w = self.measure(s, tracking)
        if w <= 0:
            return 0
        h = self.height
        n = w * h
        lut = self._lut(fg, bg)
        if buf is None or len(buf) < 2 * n:
            buf = bytearray(2 * n)
        _fill(buf, n, lut[0], lut[1])
        data = self.data
        cx = 0
        for ch in s:
            i = ord(ch) - self.first
            if 0 <= i < self.count:
                gw = self.widths[i]
                _blit(data, self.offsets[i], (gw + 1) >> 1, gw, h, buf, 2 * w, cx, lut)
                cx += gw + tracking
        disp.block(x, y, x + w - 1, y + h - 1,
                   buf if len(buf) == 2 * n else memoryview(buf)[:2 * n])
        return w
