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
    W, H = 320, 240
    kind = "tft"

    def __init__(self, spi):
        from ili9341 import Display, color565
        from xglcd_font import XglcdFont
        self.BLACK = 0
        self.WHITE = color565(255, 255, 255)
        self.GREY = color565(140, 140, 140)
        self.ACCENT = color565(70, 140, 255)
        self.GREEN = color565(60, 200, 120)
        self.AMBER = color565(255, 180, 40)
        self.RED = color565(235, 70, 70)
        self.d = Display(spi, cs=Pin(config.PIN_TFT_CS), dc=Pin(config.PIN_TFT_DC),
                         rst=_NoPin(), width=self.W, height=self.H,
                         rotation=config.TFT_ROTATION, mirror=config.TFT_MIRROR,
                         bgr=config.TFT_BGR)
        self.big = XglcdFont("fonts/IBMPlexMono12x24.c", 12, 24)
        self._label = None

    # -------------------------------------------------- primitives
    def clear(self):
        self._label = None
        self.d.clear(self.BLACK)

    def text(self, x, y, s, color=None, bg=0):
        # The panel wraps any row wider than 320 px into garbage: clip to the screen.
        s = s[:max(0, (self.W - x) // 8)]
        self.d.draw_text8x8(x, y, s, self.WHITE if color is None else color, bg)

    def title(self, x, y, s, color=None):
        s = s[:max(0, (self.W - x) // 12)]
        self.d.draw_text(x, y, s, self.big, self.WHITE if color is None else color)

    def center_title(self, y, s, color=None):
        self.title(max(0, (self.W - 13 * len(s)) // 2), y, s, color)

    def bar(self, x, y, w, h, frac, color=None):
        frac = 0 if frac < 0 else 1 if frac > 1 else frac
        fill = int(w * frac)
        self.d.fill_rectangle(x, y, fill, h, self.ACCENT if color is None else color)
        self.d.fill_rectangle(x + fill, y, w - fill, h, self.GREY)

    # -------------------------------------------------- screens
    def idle(self, vbat, queued, store, max_s):
        self.clear()
        self.center_title(40, "NeuroLinguist Edge")
        self.text(56, 110, "Press the button to start")
        self.text(56, 126, "(SW38, next to USB)", self.GREY)
        self.text(56, 150, "Up to {} s, {}".format(max_s, "microSD" if store == "sd" else "internal flash"),
                  self.GREY if store == "sd" else self.AMBER)
        self.text(8, 224, "Battery {:.2f} V".format(vbat),
                  self.RED if vbat < config.LOW_BATTERY_V else self.GREY)
        if queued:
            self.text(160, 224, "{} waiting to upload".format(queued), self.AMBER)

    def stimulus(self, path):
        if path:
            try:
                self.d.draw_image(path, 0, 0, self.W, self.H)
                return True
            except OSError:
                pass
        self.clear()
        self.center_title(90, "Picture card")
        self.text(40, 130, "Show the printed picture now", self.GREY)
        return False

    def countdown(self, n):
        self.d.fill_rectangle(0, 208, self.W, 32, self.BLACK)
        self.text(8, 220, "Describe what you see. Start in {}".format(n))

    def recording(self, elapsed, total, peak):
        # Called during capture: keep it cheap. Static parts are drawn once; each tick
        # only overwrites the counter (opaque background) and the level bar.
        if self._label != "rec":
            self.d.fill_rectangle(0, 208, self.W, 32, self.BLACK)
            self.d.fill_circle(14, 224, 6, self.RED)
            self.text(28, 228, "press to stop", self.GREY)
            self._label = "rec"
        self.text(28, 214, "REC {:02d}/{:02d} s".format(elapsed, total))   # 8x8 text is drawn opaque
        level = peak / 32767
        color = self.RED if level > 0.95 else self.GREEN if level > 0.05 else self.AMBER
        self.bar(160, 216, 150, 14, level, color)

    def progress(self, label, frac):
        if self._label != label:                 # redraw the title only when it changes
            self.clear()
            self.center_title(80, label)
            self._label = label
        self.bar(40, 130, 240, 16, frac)
        self.text(140, 156, "{:3d}%".format(int(frac * 100)), self.GREY)

    def waiting(self, seconds):
        self.d.fill_rectangle(0, 100, self.W, 60, self.BLACK)
        self.center_title(100, "Analyzing...")
        self.text(140, 140, "{:3d} s".format(seconds), self.GREY)

    def result(self, res):
        self.clear()
        label = res.get("prediction") or "?"
        conf = res.get("confidence")
        self.center_title(24, "Screening result", self.GREY)
        self.center_title(64, label.upper(), self.GREEN if label == "Control" else self.AMBER)
        if conf is not None:
            self.center_title(100, "{:.0f}% confidence".format(conf))
        y = 144
        self.text(16, y, "Most distinctive features:", self.GREY)
        for f in res.get("top_features", [])[:3]:
            y += 16
            z = f.get("z_score")
            self.text(16, y, "{:<28} z={:+.1f}".format((f.get("name") or "")[:28],
                                                        z if z is not None else 0))
        self.text(8, 224, "Screening aid only, not a diagnosis", self.GREY)

    def error(self, msg):
        self.clear()
        self.center_title(60, "Something failed", self.RED)
        for i in range(0, min(len(msg), 160), 38):
            self.text(8, 110 + (i // 38) * 14, msg[i:i + 38])
        self.text(8, 224, "Press to go back (recording kept)", self.GREY)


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
