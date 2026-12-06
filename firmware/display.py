# Screens. Uses the 2.4" TFT FeatherWing (ILI9341, 320x240) when present, and falls
# back to the Lab 6 OLED FeatherWing (SSD1306, 128x32, I2C 0x3C) so a late TFT never
# blocks a demo. Both classes expose the same methods; main.py does not care which.

from machine import I2C, Pin

import config


def make_screen(spi):
    choice = config.DISPLAY
    i2c = None
    if choice in ("auto", "oled"):
        try:
            i2c = I2C(0, scl=Pin(config.PIN_SCL), sda=Pin(config.PIN_SDA), freq=400000)
            found = i2c.scan()
        except Exception:
            found = []
        if choice == "auto":
            # TFT V2 touch controller answers at 0x48; the OLED at 0x3C.
            choice = "oled" if (0x3C in found and 0x48 not in found) else "tft"
    if choice == "oled":
        return OledScreen(i2c)
    return TftScreen(spi)


# ====================================================================== TFT
class _NoPin:
    # The Wing's display reset is tied to the board reset; the driver still wants
    # a pin, so give it one that does nothing (the driver also sends a soft reset).
    OUT = 0

    def init(self, *a, **k):
        pass

    def __call__(self, *a):
        pass


class TftScreen:
    """320x240 ILI9341. Visual style: dark navy, one accent blue, status header on
    every screen, a 4-step pipeline tracker while sending. Only recording() runs during
    capture, so it redraws just the timer and the level meter."""
    W, H = 320, 240
    kind = "tft"
    HEADER = 26
    STEPS = ("Record", "Send", "Analyze", "Result")

    def __init__(self, spi):
        from ili9341 import Display, color565
        from xglcd_font import XglcdFont
        c = color565
        self.BLACK = 0
        self.BG = c(8, 12, 26)
        self.PANEL = c(22, 30, 52)
        self.LINE = c(48, 60, 92)
        self.WHITE = c(255, 255, 255)
        self.GREY = c(150, 160, 182)
        self.DIM = c(90, 100, 128)
        self.ACCENT = c(70, 140, 255)
        self.GREEN = c(60, 200, 120)
        self.AMBER = c(255, 180, 40)
        self.RED = c(235, 70, 70)
        self.d = Display(spi, cs=Pin(config.PIN_TFT_CS), dc=Pin(config.PIN_TFT_DC),
                         rst=_NoPin(), width=self.W, height=self.H,
                         rotation=config.TFT_ROTATION, mirror=config.TFT_MIRROR,
                         bgr=config.TFT_BGR)
        self.big = XglcdFont("fonts/IBMPlexMono12x24.c", 12, 24)
        self._label = None

    # -------------------------------------------------- primitives
    def clear(self):
        self._label = None
        self.d.clear(self.BG)

    def text(self, x, y, s, color=None, bg=None):
        # 8x8 text is opaque; give it the colour it sits on. Rows wider than 320 px
        # wrap into garbage on this panel, so clip.
        s = s[:max(0, (self.W - x) // 8)]
        self.d.draw_text8x8(x, y, s, self.WHITE if color is None else color,
                            self.BG if bg is None else bg)

    def ctext(self, y, s, color=None, bg=None):
        self.text(max(0, (self.W - 8 * len(s)) // 2), y, s, color, bg)

    def title(self, x, y, s, color=None, bg=None):
        s = s[:max(0, (self.W - x) // 12)]
        self.d.draw_text(x, y, s, self.big, self.WHITE if color is None else color,
                         self.BG if bg is None else bg)

    def center_title(self, y, s, color=None, bg=None):
        self.title(max(0, (self.W - self.big.measure_text(s)) // 2), y, s, color, bg)

    def text2x(self, x, y, s, color=None, bg=None):
        """8x8 font doubled to 16x16, for mid-size labels on static screens."""
        import framebuf
        s = s[:max(0, (self.W - x) // 16)]
        w = 8 * len(s)
        if not w:
            return
        src = framebuf.FrameBuffer(bytearray(w), w, 8, framebuf.MONO_HLSB)
        src.text(s, 0, 0, 1)
        fg = self.WHITE if color is None else color
        bgc = self.BG if bg is None else bg
        f = bytes(((fg >> 8) & 0xFF, fg & 0xFF))
        b = bytes(((bgc >> 8) & 0xFF, bgc & 0xFF))
        row = bytearray(4 * w)
        for yy in range(8):
            for xx in range(w):
                px = f if src.pixel(xx, yy) else b
                i = 4 * xx
                row[i:i + 2] = px
                row[i + 2:i + 4] = px
            self.d.block(x, y + 2 * yy, x + 2 * w - 1, y + 2 * yy + 1, row + row)

    def ctext2x(self, y, s, color=None, bg=None):
        self.text2x(max(0, (self.W - 16 * len(s)) // 2), y, s, color, bg)

    def rrect(self, x, y, w, h, color, r=6):
        d = self.d
        d.fill_rectangle(x + r, y, w - 2 * r, h, color)
        d.fill_rectangle(x, y + r, r, h - 2 * r, color)
        d.fill_rectangle(x + w - r, y + r, r, h - 2 * r, color)
        for cx, cy in ((x + r, y + r), (x + w - r - 1, y + r),
                       (x + r, y + h - r - 1), (x + w - r - 1, y + h - r - 1)):
            d.fill_circle(cx, cy, r, color)

    def arrow(self, cx, y, up, color, size=5):
        """Solid triangle, apex up (above the mean) or down (below)."""
        for i in range(size):
            w = 2 * (i if up else size - 1 - i) + 1
            self.d.fill_rectangle(cx - w // 2, y + i, w, 1, color)

    def bar(self, x, y, w, h, frac, color=None, track=None):
        frac = 0 if frac < 0 else 1 if frac > 1 else frac
        fill = int(w * frac)
        if fill:
            self.d.fill_rectangle(x, y, fill, h, self.ACCENT if color is None else color)
        if w - fill:
            self.d.fill_rectangle(x + fill, y, w - fill, h, self.LINE if track is None else track)

    def header(self, status, color=None):
        self.d.fill_rectangle(0, 0, self.W, self.HEADER, self.PANEL)
        self.d.fill_rectangle(0, self.HEADER, self.W, 1, self.LINE)
        self.d.fill_circle(13, 13, 4, self.ACCENT)
        self.text(24, 9, "NeuroLinguist Edge", self.WHITE, self.PANEL)
        if status:
            col = self.GREY if color is None else color
            w = 8 * len(status) + 14
            self.d.fill_rectangle(self.W - w - 6, 5, w, 16, self.BG)   # plain: cheap during REC
            self.text(self.W - w + 1, 9, status, col, self.BG)

    def steps(self, current, y=58):
        """Pipeline tracker: Record > Send > Analyze > Result."""
        n = len(self.STEPS)
        x0, x1 = 40, self.W - 40
        gap = (x1 - x0) // (n - 1)
        for i in range(n - 1):
            col = self.GREEN if i < current else self.LINE
            self.d.fill_rectangle(x0 + i * gap, y - 1, gap, 3, col)
        for i, name in enumerate(self.STEPS):
            cx = x0 + i * gap
            if i < current:
                self.d.fill_circle(cx, y, 8, self.GREEN)
            elif i == current:
                self.d.fill_circle(cx, y, 10, self.ACCENT)
                self.d.fill_circle(cx, y, 4, self.WHITE)
            else:
                self.d.fill_circle(cx, y, 8, self.LINE)
                self.d.fill_circle(cx, y, 5, self.BG)
            col = self.WHITE if i == current else self.GREEN if i < current else self.DIM
            self.text(cx - 4 * len(name), y + 16, name, col)

    @staticmethod
    def _px(color):
        return bytes(((color >> 8) & 0xFF, color & 0xFF))

    @staticmethod
    def _pretty(name):
        name = (name or "").replace("_", " ").strip()
        return (name[:1].upper() + name[1:])[:22]

    def _wrap(self, msg, width=36, lines=6):
        out, cur = [], ""
        for word in msg.split():
            while len(word) > width:                 # break very long tokens
                out.append(word[:width])
                word = word[width:]
            if len(cur) + len(word) + (1 if cur else 0) > width:
                out.append(cur)
                cur = word
            else:
                cur = word if not cur else cur + " " + word
        if cur:
            out.append(cur)
        return out[:lines]

    # -------------------------------------------------- screens
    def idle(self, vbat, queued, store, max_s):
        self.clear()
        self.header("READY", self.GREEN)
        self.center_title(52, "NeuroLinguist")
        self.center_title(80, "Edge", self.ACCENT)
        self.ctext(116, "Speech-based cognitive screening", self.GREY)
        self.rrect(50, 140, 220, 40, self.PANEL, r=8)
        self.d.fill_circle(76, 160, 7, self.ACCENT)
        self.text(92, 156, "Press SW38 to begin", self.WHITE, self.PANEL)
        self.d.fill_rectangle(0, 212, self.W, 1, self.LINE)
        self.text(10, 222, "Up to {} s".format(max_s), self.GREY)
        self.text(118, 222, "microSD" if store == "sd" else "RAM + flash", self.DIM)
        if queued:
            self.text(214, 222, "{} queued".format(queued), self.AMBER)
        elif vbat < config.LOW_BATTERY_V and vbat > 2.5:   # real battery only
            self.text(226, 222, "LOW BATT", self.RED)

    def stimulus(self, path):
        if path:
            try:
                self.d.draw_image(path, 0, 0, self.W, self.H)
                self._image = True
                return True
            except OSError:
                pass
        self._image = False
        self.clear()
        self.header("PROMPT", self.ACCENT)
        self.ctext2x(52, "Picture task", self.WHITE)
        self.rrect(30, 84, 260, 92, self.PANEL, r=8)
        self.ctext(98, "Look at the picture card.", self.WHITE, self.PANEL)
        self.ctext(118, "Describe everything you see", self.GREY, self.PANEL)
        self.ctext(134, "happening in the scene, in", self.GREY, self.PANEL)
        self.ctext(150, "as much detail as you can.", self.GREY, self.PANEL)
        return False

    def countdown(self, n):
        self.d.fill_rectangle(0, 192, self.W, 48, self.PANEL)
        self.d.fill_rectangle(0, 192, self.W, 1, self.LINE)
        self.text(16, 212, "Recording starts in", self.GREY, self.PANEL)
        self.d.fill_circle(260, 216, 17, self.ACCENT)
        self.title(260 - self.big.measure_text(str(n)) // 2, 204, str(n), self.WHITE, self.ACCENT)

    def recording(self, elapsed, total, peak):
        # Runs inside the capture loop (1 Hz): only the timer and meter are redrawn.
        if self._label != "rec":
            self.d.fill_rectangle(0, 192, self.W, 48, self.PANEL)
            self.d.fill_rectangle(0, 192, self.W, 1, self.LINE)
            self.d.fill_circle(18, 208, 6, self.RED)
            self.text(30, 205, "REC", self.RED, self.PANEL)
            self.text(16, 225, "press SW38 to stop", self.DIM, self.PANEL)
            if not getattr(self, "_image", False):
                self.header("RECORDING", self.RED)
            self._label = "rec"
        self.text(62, 205, "{:d}:{:02d} / {:d}:{:02d}".format(
            elapsed // 60, elapsed % 60, total // 60, total % 60), self.WHITE, self.PANEL)
        # 12-segment level meter, sent as ONE block (one SPI burst instead of 12)
        level = peak / 32767
        lit = int(level * 12 + 0.5)
        gap = self._px(self.PANEL) * 3
        row = b""
        for i in range(12):
            col = (self.RED if i >= 11 else self.AMBER if i >= 9 else self.GREEN) if i < lit else self.LINE
            row += self._px(col) * 8 + (gap if i < 11 else b"")
        self.d.block(176, 202, 176 + 128, 215, row * 14)   # 12x8 + 11x3 = 129 px
        self.bar(176, 224, 130, 4, elapsed / max(total, 1), self.ACCENT, self.LINE)

    def progress(self, label, frac):
        step = 0 if label == "Saving" else 1
        if self._label != label:                 # static parts once per label
            self.clear()
            self.header("SENDING" if step else "SAVING", self.ACCENT)
            self.steps(step)
            self.ctext2x(116, label, self.WHITE)
            self._label = label
        self.bar(40, 152, 240, 10, frac)
        self.ctext(172, "{:3d}%".format(int(frac * 100)), self.GREY)

    def waiting(self, seconds):
        if self._label != "wait":
            self.clear()
            self.header("ANALYZING", self.AMBER)
            self.steps(2)
            self.ctext2x(108, "Analyzing speech", self.WHITE)
            self.rrect(24, 140, 272, 44, self.PANEL, r=8)
            self.ctext(150, "filter > Whisper ASR > CHAT", self.GREY, self.PANEL)
            self.ctext(166, "> 32 features > classifier", self.GREY, self.PANEL)
            self._label = "wait"
        self.ctext(204, " {:3d} s ".format(seconds), self.DIM)

    def result(self, res):
        self.clear()
        label = res.get("prediction") or "?"
        conf = res.get("confidence")
        good = label == "Control"
        col = self.GREEN if good else self.AMBER
        self.header("RESULT", col)
        # banner
        self.rrect(12, 34, 296, 46, col, r=8)
        self.title(26, 45, label.upper(), self.BG, col)
        if conf is not None:
            pct = "{:.0f}%".format(conf)
            self.title(296 - self.big.measure_text(pct), 45, pct, self.BG, col)
        # confidence bar
        self.text(14, 90, "Model confidence", self.GREY)
        self.bar(150, 90, 156, 8, (conf or 0) / 100, col)
        # features: deviation from the training mean (z), as a bar around 0 plus an
        # arrow: up = above the mean, down = below
        self.text(14, 112, "Key speech markers", self.GREY)
        self.arrow(214, 113, True, self.ACCENT)
        self.arrow(226, 114, False, self.AMBER)
        self.text(236, 112, "vs mean", self.DIM)
        self.d.fill_rectangle(14, 122, 292, 1, self.LINE)
        y = 130
        mid = 234
        for f in res.get("top_features", [])[:3]:
            z = f.get("z_score") or 0
            bc = self.ACCENT if z > 0 else self.AMBER
            self.text(14, y + 3, self._pretty(f.get("name")), self.WHITE)
            self.d.fill_rectangle(mid, y, 1, 14, self.DIM)
            w = int(min(abs(z), 4.0) / 4.0 * 30)
            if w:
                self.d.fill_rectangle(mid + 2 if z > 0 else mid - 1 - w, y + 3, w, 8, bc)
            if z:
                self.arrow(275, y + 4, z > 0, bc)
            self.text(284, y + 3, "{:+.1f}".format(z), self.GREY)
            y += 22
        self.d.fill_rectangle(0, 212, self.W, 1, self.LINE)
        self.text(10, 222, "Screening aid, not a diagnosis", self.DIM)
        self.text(266, 222, "SW38>", self.ACCENT)

    def error(self, msg):
        self.clear()
        self.header("ERROR", self.RED)
        self.rrect(12, 38, 296, 36, self.RED, r=8)
        self.title(24, 44, "Something failed", self.WHITE, self.RED)
        y = 90
        for line in self._wrap(msg):
            self.text(16, y, line, self.WHITE)
            y += 14
        self.d.fill_rectangle(0, 212, self.W, 1, self.LINE)
        self.text(10, 222, "Press SW38 to go back", self.ACCENT)


# ====================================================================== OLED
class OledScreen:
    # 128x32: four lines of 16 characters.
    kind = "oled"

    def __init__(self, i2c):
        import ssd1306
        self.o = ssd1306.SSD1306_I2C(128, 32, i2c)
        self._label = None

    def _lines(self, *lines):
        self.o.fill(0)
        for i, s in enumerate(lines[:4]):
            self.o.text(s[:16], 0, i * 8)
        self.o.show()

    def _bar(self, y, frac):
        frac = 0 if frac < 0 else 1 if frac > 1 else frac
        self.o.rect(0, y, 128, 7, 1)
        self.o.fill_rect(0, y, int(128 * frac), 7, 1)

    def clear(self):
        self._lines()

    def idle(self, vbat, queued, store, max_s):
        self._lines("NeuroLinguist", "Press SW38",
                    "{} s {}".format(max_s, "SD" if store == "sd" else "flash"),
                    "{:.2f}V  Q:{}".format(vbat, queued))

    def stimulus(self, path):
        self._lines("Show the", "picture card")
        return False

    def countdown(self, n):
        self._lines("Describe what", "you see.", "Start in {}".format(n))

    def recording(self, elapsed, total, peak):
        self.o.fill(0)
        self.o.text("REC {:02d}/{:02d}s".format(elapsed, total), 0, 0)
        self.o.text("press to stop", 0, 8)
        self._bar(20, peak / 32767)
        self.o.show()

    def progress(self, label, frac):
        self.o.fill(0)
        self.o.text(label[:16], 0, 0)
        self.o.text("{:3d}%".format(int(frac * 100)), 0, 10)
        self._bar(22, frac)
        self.o.show()

    def waiting(self, seconds):
        self._lines("Analyzing...", "{} s".format(seconds))

    def result(self, res):
        label = (res.get("prediction") or "?").upper()
        conf = res.get("confidence")
        top = res.get("top_features") or [{}]
        self._lines(label, "{:.0f}% conf".format(conf) if conf is not None else "",
                    (top[0].get("name") or "")[:16], "not a diagnosis")

    def error(self, msg):
        self._lines("ERROR", msg[:16], msg[16:32], msg[32:48])
