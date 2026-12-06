# Wiring (as built, verified at bring-up)

ESP32 Feather V2 in the breadboard, connected by jumpers. Laptop USB powers everything.

## ESP32 -> 2.4" TFT FeatherWing V2

Wing held with its back facing you, microSD slot bottom-left. Middle header = 16 rows,
right header = 12 rows, bottom rows aligned. Both sockets in a row are the same node.

Middle header:

| Row from top | ESP32 pin |
|---|---|
| 1 | RST |
| 2 | 3V |
| 4 | GND |
| 11 | SCK |
| 12 | MO |
| 13 | MI |

Right header:

| Row from top | ESP32 pin | Signal |
|---|---|---|
| 7 | 33 | TFT DC |
| 8 | 15 | TFT CS |
| 10 | 14 | SD CS |

All other rows empty. Wing switch ON.

## ESP32 -> SPH0645 mic

| Mic pin | ESP32 pin |
|---|---|
| SEL | GND (left channel) |
| LRCL | A1 (GPIO 25) |
| DOUT | A4 (GPIO 36) |
| BCLK | A0 (GPIO 26) |
| GND | GND |
| 3V | 3V |

## Firmware note

MicroPython must be the SPIRAM build (ESP32_GENERIC-SPIRAM v1.29.0, flashed at 0x1000).
Without a microSD card, recordings are captured in PSRAM and written to flash after
stopping; streaming straight to internal flash skipped ~15% of the audio.
