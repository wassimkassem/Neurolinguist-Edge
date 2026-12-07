"""
Minimal CPython stand-ins for the MicroPython modules the firmware imports, so
audio.py and net.py run unchanged on a laptop against a real bridge server.

Only what the firmware touches is emulated. Viper functions run as plain Python:
the decorator casts bytearray arguments to 32-/16-bit views from their ptr32/ptr16
annotations, which is what the viper emitter does on the ESP32.
"""

import math
import sys
import time
import types

# ------------------------------------------------------------------ time
# Virtual millisecond clock: the fake I2S advances it by the duration of each block it
# delivers, so the recorder's 0.5 s level ticks happen exactly as on the device.
_clock = [0]
time.ticks_ms = lambda: _clock[0]
time.ticks_diff = lambda a, b: a - b
time.ticks_add = lambda a, b: a + b
import gc as _gc
_gc.mem_free = lambda: 4 * 1024 * 1024   # MicroPython-only call; plenty of PSRAM
time.sleep_ms = lambda ms: time.sleep(ms / 1000)


# ------------------------------------------------------------------ micropython
class ptr32:  # noqa: N801 - names match MicroPython's viper types
    pass


class ptr16:  # noqa: N801
    pass


class ptr8:  # noqa: N801 - byte view: bytearray indexing already matches
    pass


def viper(fn):
    ann = fn.__annotations__

    def wrapped(*args):
        names = fn.__code__.co_varnames[:fn.__code__.co_argcount]
        cast = []
        for name, a in zip(names, args):
            t = ann.get(name)
            if t is ptr32:
                a = memoryview(a).cast("I")
            elif t is ptr16:
                a = memoryview(a).cast("H")
            cast.append(a)
        return fn(*cast)
    return wrapped


micropython = types.ModuleType("micropython")
micropython.viper = viper
micropython.native = lambda f: f
micropython.const = lambda x: x
import builtins  # noqa: E402
builtins.ptr32, builtins.ptr16, builtins.ptr8 = ptr32, ptr16, ptr8


# ------------------------------------------------------------------ machine
class Pin:
    IN, OUT = 0, 1

    def __init__(self, n, mode=None, value=1):
        self.n, self._v = n, value

    def value(self, v=None):
        if v is None:
            return self._v
        self._v = v

    def init(self, *a, **k):
        pass

    def __call__(self, v=None):
        return self.value(v)


class I2S:
    """Feeds a 440 Hz tone, laid out like the SPH0645: 18 data bits at the top of a 32-bit slot."""
    RX, MONO = 0, 1
    AMPLITUDE = 20000                      # in 16-bit units

    def __init__(self, *a, rate=16000, **k):
        self.rate, self.n = rate, 0

    def readinto(self, buf):
        view = memoryview(buf).cast("I")
        for i in range(len(view)):
            s16 = int(self.AMPLITUDE * math.sin(2 * math.pi * 440 * self.n / self.rate))
            view[i] = ((s16 << 16) | 0x8000) & 0xFFFFFFFF   # low bits: below-16-bit detail
            self.n += 1
        _clock[0] += len(view) * 1000 // self.rate
        return len(buf)

    def deinit(self):
        pass


machine = types.ModuleType("machine")
machine.Pin, machine.I2S = Pin, I2S
machine.SPI = machine.I2C = machine.ADC = machine.SoftI2C = object


# ------------------------------------------------------------------ network
class WLAN:
    def __init__(self, *_):
        pass

    def active(self, *_):
        return True

    def isconnected(self):
        return True

    def connect(self, *_):
        pass

    def ifconfig(self):
        return ("127.0.0.1", "", "", "")


network = types.ModuleType("network")
network.STA_IF, network.WLAN = 0, WLAN


# ------------------------------------------------------------------ requests (MicroPython API)
class Faults:
    """Chunk PUTs listed here raise OSError (a WiFi drop) the given number of times."""
    put_failures = {}
    puts = []


def make_requests():
    import requests as real

    class Resp:
        def __init__(self, r):
            self.status_code, self.text = r.status_code, r.text

        def close(self):
            pass

    def request(method, url, data=None, headers=None):
        if isinstance(data, memoryview):
            data = bytes(data)
        return Resp(real.request(method, url, data=data, headers=headers, timeout=10))

    def put(url, data=None, headers=None):
        idx = int(url.rsplit("/", 1)[1])
        Faults.puts.append(idx)
        if Faults.put_failures.get(idx, 0) > 0:
            Faults.put_failures[idx] -= 1
            raise OSError("ECONNRESET (simulated WiFi drop)")
        return request("PUT", url, data, headers)

    m = types.ModuleType("requests")
    m.request, m.put = request, put
    return m


def install(bridge_url, device_key):
    import json
    secrets = types.ModuleType("secrets")
    secrets.WIFI_SSID, secrets.WIFI_PASSWORD = "sim", "sim"
    secrets.BRIDGE_URL, secrets.DEVICE_KEY = bridge_url, device_key
    sys.modules.update({
        "micropython": micropython, "machine": machine, "network": network,
        "ujson": json, "secrets": secrets,
    })
