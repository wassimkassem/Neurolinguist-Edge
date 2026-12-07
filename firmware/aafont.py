# Anti-aliased text for the TFT: 4-bit coverage glyphs blended against a known
# background. Fonts are built by tools/make_fonts.py (Inter, SIL OFL 1.1).
import struct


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
        key = (fg << 16) | bg
        lut = self._luts.get(key)
        if lut is None:
            fr, fg_, fb = _rgb(fg)
            br, bg_, bb = _rgb(bg)
            lut = []
            for a in range(16):
                c = _565(br + (fr - br) * a // 15, bg_ + (fg_ - bg_) * a // 15,
                         bb + (fb - bb) * a // 15)
                lut.append(bytes(((c >> 8) & 0xFF, c & 0xFF)))
            if len(self._luts) > 24:
                self._luts.clear()
            self._luts[key] = lut
        return lut

    def draw(self, disp, x, y, s, fg, bg, tracking=0, max_w=None):
        """Draw s with its top-left at (x, y) as one block. Returns the width drawn."""
        if max_w is not None:
            while s and self.measure(s, tracking) > max_w:
                s = s[:-1]
        w = self.measure(s, tracking)
        if w <= 0:
            return 0
        h = self.height
        lut = self._lut(fg, bg)
        buf = bytearray(lut[0] * (w * h))
        data = self.data
        stride = 2 * w
        cx = 0
        for ch in s:
            i = ord(ch) - self.first
            if not 0 <= i < self.count:
                continue
            gw = self.widths[i]
            off = self.offsets[i]
            rb = (gw + 1) >> 1
            for row in range(h):
                base = off + row * rb
                p = row * stride + 2 * cx
                for bx in range(rb):
                    v = data[base + bx]
                    if v:
                        hi = v >> 4
                        if hi:
                            buf[p:p + 2] = lut[hi]
                        lo = v & 15
                        if lo and 2 * bx + 1 < gw:
                            buf[p + 2:p + 4] = lut[lo]
                    p += 4
            cx += gw + tracking
        disp.block(x, y, x + w - 1, y + h - 1, buf)
        return w
