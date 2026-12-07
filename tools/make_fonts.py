"""Build the anti-aliased screen fonts (firmware/fonts/*.aaf) from Inter.

Each glyph is stored as 4-bit coverage (16 levels), so text is blended smoothly against
its background on the device instead of the 1-bit pixel look. Digits use tabular widths
(OpenType 'tnum') so timers and percentages do not jitter.

Format (little endian):
    b"AAF1", u8 height, u8 ascent, u8 first_char, u8 count,
    count x u8 advance width, count x u16 offset, then glyph rows,
    each row ceil(width / 2) bytes, high nibble = left pixel.

    python tools/make_fonts.py        (needs Pillow with raqm, and Inter installed)

Inter is licensed under the SIL Open Font License 1.1 (rsms.me/inter).
"""
import math
import os
import struct

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "firmware", "fonts")
INTER = "/usr/share/fonts/opentype/inter/"
ASCII = "".join(chr(c) for c in range(32, 127))

FONTS = [
    # name,      file,                     px, chars
    ("label",  "Inter-SemiBold.otf",        10, ASCII),
    ("body",   "Inter-Regular.otf",         14, ASCII),
    ("strong", "Inter-Medium.otf",          14, ASCII),
    ("title",  "InterDisplay-Medium.otf",   24, ASCII),
    ("num",    "InterDisplay-Light.otf",    44, " %+-.0123456789:"),
]


def build(name, file, px, chars):
    font = ImageFont.truetype(os.path.join(INTER, file), px)
    ascent, descent = font.getmetrics()
    height = ascent + descent
    first, last = ord(chars[0]), ord(chars[-1])
    count = last - first + 1
    widths, blobs = [], []
    for code in range(first, first + count):
        ch = chr(code)
        if ch not in chars:
            widths.append(0)
            blobs.append(b"")
            continue
        adv = max(1, int(round(font.getlength(ch, features=["tnum"]))))
        img = Image.new("L", (adv + 8, height), 0)
        ImageDraw.Draw(img).text((4, 0), ch, font=font, fill=255, features=["tnum"])
        img = img.crop((4, 0, 4 + adv, height))
        px_ = img.load()
        rb = (adv + 1) // 2
        data = bytearray(rb * height)
        for y in range(height):
            for x in range(adv):
                a = px_[x, y] / 255.0
                q = int(round(15 * (a ** 0.85)))          # slight gamma: crisper on TFT
                if x % 2 == 0:
                    data[y * rb + x // 2] |= q << 4
                else:
                    data[y * rb + x // 2] |= q
        widths.append(adv)
        blobs.append(bytes(data))
    offsets, pos = [], 0
    for b in blobs:
        offsets.append(pos)
        pos += len(b)
    out = bytearray(b"AAF1")
    out += bytes([height, ascent, first, count])
    out += bytes(widths)
    out += b"".join(struct.pack("<H", o) for o in offsets)
    out += b"".join(blobs)
    path = os.path.join(OUT, name + ".aaf")
    with open(path, "wb") as f:
        f.write(out)
    print("{:7s} {:2d}px  height {:2d}  {:5d} bytes".format(name, px, height, len(out)))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for spec in FONTS:
        build(*spec)
