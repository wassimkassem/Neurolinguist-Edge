# Shared SPI bus + recording storage.
# Records to the microSD when one is present; otherwise falls back to the board's
# internal flash with a shorter maximum length, so a missing card never blocks a demo.
# Recordings wait in <root>/queue until the bridge has them, so a failed upload is
# retried at the next boot instead of being lost.

import os
from machine import SPI, Pin

import config

ROOT = None          # "/sd" (microSD) or "/rec" (internal flash), set by mount()


def make_bus():
    # Both chip selects high before any traffic, so neither device listens
    # while the other is being initialised.
    Pin(config.PIN_TFT_CS, Pin.OUT, value=1)
    Pin(config.PIN_SD_CS, Pin.OUT, value=1)
    return SPI(1, baudrate=config.SPI_BAUD, polarity=0, phase=0,
               sck=Pin(config.PIN_SCK), mosi=Pin(config.PIN_MOSI),
               miso=Pin(config.PIN_MISO))


def _mkdir(d):
    try:
        os.mkdir(d)
    except OSError:
        pass


def mount(spi):
    """Mount the microSD at /sd, or fall back to internal flash. Returns 'sd' or 'flash'."""
    global ROOT
    try:
        import sdcard
        sd = sdcard.SDCard(spi, Pin(config.PIN_SD_CS, Pin.OUT, value=1),
                           baudrate=config.SPI_BAUD)
        os.mount(os.VfsFat(sd), config.SD_MOUNT)
        ROOT = config.SD_MOUNT
        mode = "sd"
    except Exception as e:                      # no card, wrong format, wiring
        print("microSD unavailable ({}); recording to internal flash".format(e))
        # The SD driver drops the shared bus to 100 kHz for card init and leaves it
        # there when no card answers; restore it or every TFT redraw takes ~2.5 s.
        spi.init(baudrate=config.SPI_BAUD, polarity=0, phase=0)
        ROOT = "/rec"
        mode = "flash"
    _mkdir(ROOT)
    _mkdir(queue_dir())
    _mkdir(done_dir())
    return mode


def queue_dir():
    return ROOT + "/queue"


def done_dir():
    return ROOT + "/done"


def exists(path):
    try:
        os.stat(path)
        return True
    except OSError:
        return False


def free_bytes():
    s = os.statvfs(ROOT)
    return s[0] * s[4]                          # f_bsize * f_bavail


def max_record_seconds():
    """Longest recording that fits, capped at config.RECORD_SECONDS."""
    per_s = config.SAMPLE_RATE * config.BITS // 8
    fit = int((free_bytes() - 64 * 1024) * 0.9) // per_s
    if ROOT != config.SD_MOUNT:              # flash: the recording is buffered in RAM first
        import audio
        fit = min(fit, audio.ram_seconds())
    return max(0, min(config.RECORD_SECONDS, fit))


def stimulus_path():
    for p in (ROOT + "/stimulus.raw", "/stimulus.raw"):
        if exists(p):
            return p
    return None


def new_recording_path():
    # Monotonic counter kept with the recordings (the ESP32 has no real-time clock).
    counter = ROOT + "/counter.txt"
    n = 0
    if exists(counter):
        with open(counter) as f:
            n = int(f.read().strip() or 0)
    n += 1
    with open(counter, "w") as f:
        f.write(str(n))
    return "{}/rec_{:05d}.wav".format(queue_dir(), n)


def queued():
    return sorted(queue_dir() + "/" + n for n in os.listdir(queue_dir()) if n.endswith(".wav"))


def mark_done(path, session_id):
    """Record which session got this file. On internal flash, delete the audio to free space."""
    name = path.rsplit("/", 1)[1]
    with open("{}/{}.sid".format(done_dir(), name), "w") as f:
        f.write(session_id)
    if ROOT == config.SD_MOUNT:
        os.rename(path, "{}/{}".format(done_dir(), name))
    else:
        os.remove(path)


def size(path):
    return os.stat(path)[6]
