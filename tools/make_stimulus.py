"""
Convert a picture to the 320x240 RGB565 raw file the device shows during a session.

    pip install pillow
    python tools/make_stimulus.py picture.png stimulus.raw
    copy stimulus.raw to the root of the microSD card

The image is letterboxed on black to keep its aspect ratio. Byte order is
big-endian RGB565, which is what ili9341.Display.draw_image() expects.
Keep clinical test pictures out of the public repo (licensing).
"""

import struct
import sys

from PIL import Image

W, H = 320, 240


def convert(src, dst):
    img = Image.open(src).convert("RGB")
    img.thumbnail((W, H), Image.LANCZOS)
    canvas = Image.new("RGB", (W, H), (0, 0, 0))
    canvas.paste(img, ((W - img.width) // 2, (H - img.height) // 2))
    out = bytearray()
    rgb = canvas.tobytes()
    for i in range(0, len(rgb), 3):
        r, g, b = rgb[i], rgb[i + 1], rgb[i + 2]
        out += struct.pack(">H", (r & 0xF8) << 8 | (g & 0xFC) << 3 | b >> 3)
    with open(dst, "wb") as f:
        f.write(out)
    print("wrote {} ({} bytes)".format(dst, len(out)))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    convert(sys.argv[1], sys.argv[2])
