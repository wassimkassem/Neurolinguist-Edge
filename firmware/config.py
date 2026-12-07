# NeuroLinguist Edge - device configuration.
# Secrets (WiFi, server URL, device key) live in secrets.py, which is not committed.
# Copy secrets_example.py to secrets.py and fill it in.

try:
    from secrets import WIFI_SSID, WIFI_PASSWORD, BRIDGE_URL, DEVICE_KEY
except ImportError:
    raise ImportError("copy secrets_example.py to secrets.py and fill it in")

DEVICE_ID = "edge-01"
TASK = "cookie"              # Cookie Theft picture description

# Recording
SAMPLE_RATE = 16000
RECORD_SECONDS = 60          # SW38 stops early
BITS = 16                    # 16 = convert on device (viper); 32 = raw I2S slots, bridge converts
COUNTDOWN_S = 3

# Upload / result
CHUNK_BYTES = 32768
CHUNK_RETRIES = 3
RESUME_ROUNDS = 3            # full resume passes before giving up
POLL_EVERY_S = 2
POLL_TIMEOUT_S = 240        # generous: the first session after a restart loads models
TICK_MS = 250                # live mic display update period during recording
WIFI_TIMEOUT_S = 25          # phone hotspots can take ~10-20 s to hand out an address

# Pins - Adafruit ESP32 Feather V2 + 2.4" TFT FeatherWing V2 (see the plan's pin map)
PIN_SCK, PIN_MOSI, PIN_MISO = 5, 19, 21
PIN_TFT_CS, PIN_TFT_DC = 15, 33
PIN_SD_CS = 14
PIN_MIC_BCLK, PIN_MIC_WS, PIN_MIC_DOUT = 26, 25, 36   # A0, A1, A4
PIN_SCL, PIN_SDA = 20, 22    # I2C: TFT touch (0x48) or Lab 6 OLED (0x3C), same setup as Lab 6
PIN_BUTTON = 38              # onboard SW38, active low, onboard pull-up
PIN_VBAT = 35                # battery monitor, 200k/200k divider -> multiply by 2
LOW_BATTERY_V = 3.5

# Shared SPI bus: ILI9341 and the microSD run at the same clock after SD init.
# Drop to 4_000_000 if the SD card mount or writes are flaky.
SPI_BAUD = 10_000_000

# Display: "auto" picks the TFT if present, else the Lab 6 OLED FeatherWing.
DISPLAY = "auto"             # "auto" | "tft" | "oled"
# TFT orientation; change at bring-up step 2 if the image is rotated or mirrored.
TFT_ROTATION = 90
TFT_MIRROR = False
TFT_BGR = True

SD_MOUNT = "/sd"              # without a card, recordings go to internal flash (shorter max length)
# Optional picture: stimulus.raw (320x240 RGB565, tools/make_stimulus.py) on the card root
# or the board root. Without it the device asks for the printed picture card.
