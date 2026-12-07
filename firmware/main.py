# NeuroLinguist Edge - device state machine.
# Idle -> Prompt -> Record -> Upload -> Wait -> Result -> Idle   (any failure -> Error)

import gc
import sys
import time
from machine import ADC, Pin

sys.path.append("/lib")

import config
import storage
import audio
import net
from display import make_screen

MIN_SECONDS = 5

button = Pin(config.PIN_BUTTON, Pin.IN)       # onboard pull-up, reads 0 when pressed
vbat_adc = ADC(Pin(config.PIN_VBAT))
vbat_adc.atten(ADC.ATTN_11DB)


def vbat():
    return vbat_adc.read_uv() * 2 / 1_000_000


def wait_press():
    """Block until SW38 is pressed and released. Returns how long it was held (ms)."""
    while button.value() == 1:
        time.sleep_ms(20)
    t0 = time.ticks_ms()
    time.sleep_ms(30)                              # debounce
    while button.value() == 0:
        time.sleep_ms(20)
    return time.ticks_diff(time.ticks_ms(), t0)


def browse(scr, res):
    """After the result: tap SW38 for the next marker page, hold it to finish."""
    n = len(res.get("features") or [])
    pages = (n + scr.PER_PAGE - 1) // scr.PER_PAGE
    page = 0
    while True:
        if wait_press() >= 700 or page >= pages:
            return
        scr.markers(res, page)
        page += 1


def send_and_show(scr, path):
    """Upload one queued recording, wait for its result, show it."""
    total = storage.size(path)                     # whole file, header included
    scr.progress("Connecting", 0)
    net.connect()
    sid = net.upload(path, total, on_progress=lambda f: scr.progress("Uploading", f))
    storage.mark_done(path, sid)                   # the bridge has every byte now
    scr.clear()
    res = net.wait_result(sid, on_wait=scr.waiting)
    scr.result(res)
    if hasattr(scr, "markers"):
        browse(scr, res)
    else:
        wait_press()


def session(scr):
    seconds = storage.max_record_seconds()
    if seconds < MIN_SECONDS:
        raise net.NetError("Storage full: {} recordings waiting to upload".format(len(storage.queued())))
    # Prompt
    scr.stimulus(storage.stimulus_path())
    for n in range(config.COUNTDOWN_S, 0, -1):
        scr.countdown(n)
        time.sleep(1)
    # Record. Draw the recording panel before the mic starts, so the only redraws
    # during capture are the cheap 1 Hz timer/meter updates.
    scr.recording(0, seconds, 0)
    path = storage.new_recording_path()
    nbytes = audio.record(path, seconds, button,
                          on_tick=lambda s, p: scr.recording(s, seconds, p),
                          on_save=lambda f: scr.progress("Saving", f))
    while button.value() == 0:                     # let go of the stop press
        time.sleep_ms(20)
    if nbytes < config.SAMPLE_RATE * (config.BITS // 8) * MIN_SECONDS:
        storage.mark_done(path, "too_short")
        raise net.NetError("Recording under {} s, try again".format(MIN_SECONDS))
    gc.collect()
    send_and_show(scr, path)


def flush_queue(scr):
    """Send recordings left over from a failed upload, newest first."""
    for path in reversed(storage.queued()):
        try:
            send_and_show(scr, path)
        except Exception as e:                     # keep it queued, try next boot
            scr.error("Queued upload: {}".format(e))
            wait_press()
            return


def main():
    spi = storage.make_bus()
    scr = make_screen(spi)                         # display first, so it can report problems
    store = storage.mount(spi)                     # microSD, or internal flash fallback
    if store == "flash":
        audio.reserve(config.RECORD_SECONDS)       # one RAM buffer for every session
    if storage.queued():
        flush_queue(scr)
    while True:
        scr.idle(vbat(), len(storage.queued()), store, storage.max_record_seconds())
        wait_press()
        try:
            session(scr)                           # ends after the result pages
        except Exception as e:
            scr.error(str(e))
            wait_press()
        gc.collect()


main()
