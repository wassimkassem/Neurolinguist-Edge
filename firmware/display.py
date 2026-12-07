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
    """320x240 ILI9341. Instrument-style UI: near-black ground, hairline rules,
    anti-aliased Inter type (aafont.py), one accent, colour only where it carries
    meaning. Only recording() runs during capture; it redraws the timer and two thin
    bars (about the same SPI traffic as the old 8x8 version)."""
    W, H = 320, 240
    M = 16                                   # outer margin
    kind = "tft"
    STEPS = ("Record", "Send", "Analyze", "Result")

    def __init__(self, spi):
        from ili9341 import Display, color565
        from aafont import AAFont
        c = color565
        self.BLACK = 0
        self.BG = c(10, 12, 16)
        self.HAIR = c(38, 43, 52)
        self.T1 = c(236, 238, 241)
        self.T2 = c(152, 160, 172)
        self.T3 = c(96, 104, 116)
        self.ACCENT = c(122, 162, 247)
        self.POS = c(86, 184, 142)           # Control
        self.NEG = c(226, 166, 92)           # Dementia
        self.RED = c(229, 83, 75)
        self.WHITE, self.GREEN, self.GREY = self.T1, self.POS, self.T2   # bring-up names
        self.d = Display(spi, cs=Pin(config.PIN_TFT_CS), dc=Pin(config.PIN_TFT_DC),
                         rst=_NoPin(), width=self.W, height=self.H,
                         rotation=config.TFT_ROTATION, mirror=config.TFT_MIRROR,
                         bgr=config.TFT_BGR)
        self.f_label = AAFont("fonts/label.aaf")
        self.f_body = AAFont("fonts/body.aaf")
        self.f_strong = AAFont("fonts/strong.aaf")
        self.f_title = AAFont("fonts/title.aaf")
        self.f_num = AAFont("fonts/num.aaf")
        self._label = None
        self._image = False

    # -------------------------------------------------- primitives
    def clear(self):
        self._label = None
        self.d.clear(self.BG)

    def put(self, font, x, y, s, color=None, bg=None, track=0, align="l", max_w=None):
        color = self.T1 if color is None else color
        bg = self.BG if bg is None else bg
        if align != "l":
            w = font.measure(s, track)
            x = x - w if align == "r" else x - w // 2
        return font.draw(self.d, x, y, s, color, bg, track, max_w)

    def label(self, x, y, s, color=None, align="l", bg=None):
        """Small caps-style label: uppercase, tracked out."""
        return self.put(self.f_label, x, y, s.upper(), self.T3 if color is None else color,
                        bg, 1, align)

    # kept for bringup.py
    def text(self, x, y, s, color=None, bg=None):
        self.put(self.f_body, x, y, s, color, bg, max_w=self.W - x)

    def title(self, x, y, s, color=None, bg=None):
        self.put(self.f_title, x, y, s, color, bg, max_w=self.W - x)

    def hair(self, y, x0=None, x1=None):
        x0 = self.M if x0 is None else x0
        x1 = self.W - self.M if x1 is None else x1
        self.d.fill_rectangle(x0, y, x1 - x0, 1, self.HAIR)

    def dot(self, cx, cy, color, r=3):
        self.d.fill_circle(cx, cy, r, color)

    def line_bar(self, x, y, w, frac, color, h=2, track=None):
        frac = 0 if frac < 0 else 1 if frac > 1 else frac
        f = int(w * frac)
        if f:
            self.d.fill_rectangle(x, y, f, h, color)
        if w - f:
            self.d.fill_rectangle(x + f, y, w - f, h, self.HAIR if track is None else track)

    def arrow(self, cx, y, up, color, size=4):
        for i in range(size):
            w = 2 * (i if up else size - 1 - i) + 1
            self.d.fill_rectangle(cx - w // 2, y + i, w, 1, color)

    def header(self, status, color=None):
        M = self.M
        self.label(M, 14, "NeuroLinguist Edge", self.T2)
        col = self.T2 if color is None else color
        w = self.label(self.W - M, 14, status, col, align="r")
        self.dot(self.W - M - w - 9, 20, col)
        self.hair(36)

    def stepper(self, current, y=52):
        M = self.M
        seg = (self.W - 2 * M - 3 * 8) // 4
        for i, name in enumerate(self.STEPS):
            x = M + i * (seg + 8)
            col = self.ACCENT if i == current else self.T2 if i < current else self.HAIR
            self.d.fill_rectangle(x, y, seg, 2, col)
            tc = self.T1 if i == current else self.T2 if i < current else self.T3
            self.label(x, y + 8, name, tc)

    def wrap(self, font, msg, width):
        out, cur = [], ""
        for word in msg.split():
            trial = word if not cur else cur + " " + word
            if font.measure(trial) <= width:
                cur = trial
            else:
                if cur:
                    out.append(cur)
                cur = word
        if cur:
            out.append(cur)
        return out

    @staticmethod
    def _pretty(name):
        name = (name or "").replace("_", " ").strip()
        return name[:1].upper() + name[1:]

    # -------------------------------------------------- screens
    def idle(self, vbat, queued, store, max_s):
        M = self.M
        self.clear()
        self.header("Ready", self.POS)
        self.put(self.f_title, M, 62, "Speech screening")
        self.put(self.f_body, M, 98, "Picture description task", self.T2)
        self.put(self.f_body, M, 118, "Speak for up to {} seconds".format(max_s), self.T3)
        self.hair(196)
        self.put(self.f_strong, M, 210, "Press SW38 to begin")
        right = "{} queued".format(queued) if queued else ("microSD" if store == "sd" else "RAM capture")
        self.label(self.W - M, 214, right, self.NEG if queued else self.T3, align="r")
        if not queued and 2.5 < vbat < config.LOW_BATTERY_V:     # real battery only
            self.label(self.W - M, 180, "Battery low", self.RED, align="r")

    def stimulus(self, path):
        M = self.M
        if path:
            try:
                self.d.draw_image(path, 0, 0, self.W, self.H)
                self._image = True
                return True
            except OSError:
                pass
        self._image = False
        self.clear()
        self.header("Instructions", self.ACCENT)
        self.put(self.f_title, M, 58, "Describe the picture")
        y = 98
        for line in self.wrap(self.f_body, "Look at the picture card and describe everything you "
                              "see happening, in as much detail as you can.", self.W - 2 * M):
            self.put(self.f_body, M, y, line, self.T2)
            y += 20
        return False

    def countdown(self, n):
        M = self.M
        self.d.fill_rectangle(0, 188, self.W, 52, self.BG)
        self.hair(188, 0, self.W)
        self.label(M, 210, "Recording begins in", self.T2)
        self.d.fill_rectangle(self.W - M - 40, 196, 40, 36, self.BG)
        self.put(self.f_title, self.W - M, 200, str(n), self.T1, align="r")

    def recording(self, elapsed, total, peak):
        # Inside the capture loop at 1 Hz: timer text + two thin bars only.
        M = self.M
        if self._label != "rec":
            self.d.fill_rectangle(0, 188, self.W, 52, self.BG)
            self.hair(188, 0, self.W)
            self.dot(M + 3, 204, self.RED)
            self.label(M + 12, 198, "Recording", self.RED)
            self.label(self.W - M, 198, "SW38 to stop", self.T3, align="r")
            self.label(176, 218, "Level", self.T3)
            self.put(self.f_body, 58, 214, "/ {:d}:{:02d}".format(total // 60, total % 60), self.T3)
            if not self._image:
                self.d.fill_rectangle(0, 0, self.W, 36, self.BG)
                self.header("Recording", self.RED)
            self._label = "rec"
        self.put(self.f_strong, M, 214, "{:d}:{:02d}".format(elapsed // 60, elapsed % 60),
                 max_w=50)
        self.line_bar(218, 223, self.W - M - 218, peak / 32767, self.T1, h=3)
        self.line_bar(0, 238, self.W, elapsed / max(total, 1), self.ACCENT, h=2,
                      track=self.BG)

    _DETAIL = {
        "Saving": "Writing the recording to storage",
        "Connecting": "Joining the network",
        "Uploading": "Sending audio to the analysis server",
    }

    def progress(self, label, frac):
        M = self.M
        if self._label != label:
            self.clear()
            self.header("Saving" if label == "Saving" else "Sending", self.ACCENT)
            self.stepper(0 if label == "Saving" else 1)
            self.put(self.f_title, M, 100, label)
            self.put(self.f_body, M, 136, self._DETAIL.get(label, ""), self.T2)
            self._label = label
        self.d.fill_rectangle(self.W - M - 50, 170, 50, 13, self.BG)
        self.label(self.W - M, 170, "{:d}%".format(int(frac * 100)), self.T2, align="r")
        self.line_bar(M, 190, self.W - 2 * M, frac, self.ACCENT)

    def waiting(self, seconds):
        M = self.M
        if self._label != "wait":
            self.clear()
            self.header("Analyzing", self.ACCENT)
            self.stepper(2)
            self.put(self.f_title, M, 96, "Analyzing speech")
            y = 134
            for line in ("Noise reduction and normalization",
                         "Whisper transcription with word timing",
                         "CHAT transcript, 32 speech features",
                         "Task-routed ensemble classifier"):
                self.dot(M + 2, y + 9, self.T3, r=1)
                self.put(self.f_body, M + 12, y, line, self.T2, max_w=self.W - 2 * M - 12)
                y += 20
            self._label = "wait"
        self.d.fill_rectangle(self.W - M - 60, 222, 60, 13, self.BG)
        self.label(self.W - M, 222, "{:d} s elapsed".format(seconds), self.T3, align="r")

    def result(self, res):
        M = self.M
        self.clear()
        label = res.get("prediction") or "Unknown"
        conf = res.get("confidence")
        col = self.POS if label == "Control" else self.NEG
        self.header("Complete", col)
        self.label(M, 50, "Screening result")
        self.dot(M + 4, 82, col, r=4)
        self.put(self.f_title, M + 16, 68, label)
        if conf is not None:
            self.put(self.f_num, self.W - M, 44, "{:.0f}%".format(conf), align="r")
        self.label(self.W - M, 98, "Confidence", align="r")
        self.line_bar(M, 116, self.W - 2 * M, (conf or 0) / 100, col)
        self.label(M, 130, "Speech markers")
        self.label(self.W - M, 130, "z vs population mean", align="r")
        y = 148
        mid = 212
        for f in res.get("top_features", [])[:3]:
            z = f.get("z_score") or 0
            self.put(self.f_body, M, y, self._pretty(f.get("name")), self.T1, max_w=mid - M - 30)
            self.d.fill_rectangle(mid, y + 3, 1, 12, self.HAIR)
            w = int(min(abs(z), 4.0) / 4.0 * 32)
            if w:
                self.d.fill_rectangle(mid + 2 if z > 0 else mid - 1 - w, y + 7, w, 4, self.T2)
            if z:
                self.arrow(self.W - M - 42, y + 7, z > 0, self.ACCENT if z > 0 else self.NEG)
            self.put(self.f_strong, self.W - M, y, "{:+.1f}".format(z), self.T1, align="r")
            y += 20
        self.hair(212)
        self.label(M, 222, "Screening aid, not a diagnosis")
        self.label(self.W - M, 222, "SW38", self.T2, align="r")

    def error(self, msg):
        M = self.M
        self.clear()
        self.header("Error", self.RED)
        self.label(M, 50, "Session interrupted")
        self.put(self.f_title, M, 66, "Something went wrong")
        y = 108
        for line in self.wrap(self.f_body, msg, self.W - 2 * M)[:4]:
            self.put(self.f_body, M, y, line, self.T2)
            y += 20
        self.hair(212)
        self.label(M, 222, "SW38 to return", self.T2)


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
