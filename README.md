<div align="center">

# Neurolinguist - Edge

**A $56 handheld that screens for cognitive impairment from one minute of speech.**

An ESP32 records a spoken description of the Cookie Theft picture. A cloud bridge turns the speech into a clinical CLAN/CHAT transcript and a filtered MP3, and a pre-trained classifier returns the result and the speech markers behind it to the device's screen.

Columbia University · EECS E4764 AIoT · Fall 2026
Wassim Kassem · Parnika Dasgupta · Sashank Raja

[Demo video](https://youtu.be/Hqk4wMhSSsA) · [Report (PDF)](docs/NeuroLinguist_Edge_report.pdf) · [Wiring](firmware/WIRING.md) · [Run it](#run-it) · [Results](#results)

![Python](https://img.shields.io/badge/Python-3.11-blue) ![MicroPython](https://img.shields.io/badge/MicroPython-1.29%20SPIRAM-2b2728) ![ESP32](https://img.shields.io/badge/ESP32-Feather%20V2-e7352c) ![Docker](https://img.shields.io/badge/Docker-compose-2496ed) ![License](https://img.shields.io/badge/License-MIT-yellow)

</div>

> Research and educational screening prototype. Not a diagnostic device.

## Demo

[![Neurolinguist - Edge demo video](https://img.youtube.com/vi/Hqk4wMhSSsA/hqdefault.jpg)](https://youtu.be/Hqk4wMhSSsA)

*Overview of the system, then two live runs on the device: imitated impaired speech, then normal speech.*

![Device screens: idle, recording with live microphone, result, marker curves](docs/img/ui_screens.png)

*The device's own screens, rendered from the firmware's display code: ready, recording with a live microphone trace, result with the markers that drove it, and each marker placed on the training distribution.*

## How it works

```
 ESP32 Feather V2 + 2.4" TFT                            GCP VM (docker compose)
 ┌──────────────────────────────┐   WAV, 32 KB chunks   ┌───────────────────────────────────────────┐
 │ SPH0645 mic ─I2S─► PSRAM     │ ── PUT + CRC32 ─────► │ bridge                                    │
 │ (16 kHz, 16-bit, real time)  │    resumable          │  filter (ffmpeg) ─► s.mp3                 │
 │ PSRAM ─► flash after stop    │                       │  faster-whisper (word times) ─► CHAT      │
 │                              │                       │  builder ─► s.cha ─► training cleaner     │
 │ TFT: prompt, live mic,       │ ◄── poll result ───── │  └─► classifier /predict (text + MP3)     │
 │      result, marker curves   │                       │                                           │
 └──────────────────────────────┘                       └───────────────────────────────────────────┘
```

Three tiers:

1. **Classifier** (`classifier/`): the NeuroLinguist model, a task-routed ensemble over 32 acoustic, linguistic and semantic features, trained on the DementiaBank Pitt corpus in an earlier project ([credits](#credits)). Used here as is; no training in this project.
2. **Bridge** (`bridge/`): receives the recording, rebuilds a CHAT transcript with the hesitations put back, and calls the classifier.
3. **Device** (`firmware/`): records, uploads, and explains the result on screen.

### Speech to CHAT

Filler, pause, repetition and fragment rates are model features, and standard speech-to-text deletes them. The bridge writes them back in CHAT notation from the ASR word timings:

| Speech event | Detected from | Written as |
| --- | --- | --- |
| Filled pause (uh, um, er, ah, hm, mm) | ASR word in the filler set | `&-uh`, `&-um`, ... |
| Silent gap between words | word timestamps | `(.)` 0.25-0.5 s, `(..)` 0.5-1 s, `(...)` 1-2 s, `(2.4)` 2 s and over |
| Immediate repeat | two identical consecutive words | `the [/] the` |
| Broken-off word | ASR token ending in `-` | `&+th` |
| Utterance end | sentence punctuation | new `*PAR:` line |

The `.cha` is then normalized with the same functions that built the classifier's training data (`classifier/scripts/preprocess_transcripts/`), so fillers reach the model exactly as they did in training.

### Real-time capture on a microcontroller

Streaming straight to internal flash lost audio whenever a flash write stalled. The device now records into a PSRAM buffer reserved once at boot and writes it to flash after the speaker stops. Five faults stood between the first recording and real-time capture:

| Fault | Audio kept / wall time, before | After fix |
| --- | --- | --- |
| Flash writes during capture | 6.91 / 8.10 s | capture to RAM |
| PSRAM not enabled | 166 KB heap | 2.09 MB heap (SPIRAM build) |
| Slice copy into the buffer | 4.86 / 33.2 s | 30.21 / 30.76 s (viper copy) |
| SPI left at 100 kHz by the SD driver | 1.09 / 25.75 s | 28.35 / 28.92 s |
| Per-pixel heap objects in the display | 4.86 / 21.63 s | 25.34 / 25.97 s (allocation-free drawing) |

The remaining 0.55-0.63 s is fixed start-up. With the fixes, a screen update averages 18 ms during recording.

### Interface

Text is anti-aliased Inter, rendered from 4-bit glyph files by viper code (`firmware/aafont.py`). Each marker on the result screen gets an arrow colored by the direction the classifier itself associates with it: orange toward AD, green toward control. Directions come from a perturbation analysis of the four models (`tools/feature_directions.py`): a marker is colored only when at least 3 of the 4 models agree.

## Results

End-to-end sessions on the device (one speaker, Cookie Theft):

| # | Speech | Result | Most unusual markers (z) |
| --- | --- | --- | --- |
| 1 | normal | Control 71% | syntactic complexity +3.2, pitch variability -2.3, words/utterance +2.1 |
| 2 | imitated impairment | Dementia 88% | filler rate +4.5, repetition rate +4.5, pitch range -4.2 |
| 3 | normal | Control 62% | pitch range -3.5, semantic drift -2.3, syntactic complexity +2.3 |
| 4 | normal | Control 77% | pitch range +0.1, pitch variability -1.4 |

Stage latency in seconds (cold: first synthetic session; warm: real device speech):

| Stage | Cold | Warm |
| --- | ---: | ---: |
| Filter (ffmpeg) | 1.38 | 0.88 |
| MP3 encode | 0.13 | 0.21 |
| ASR (`small.en`, int8, 4 vCPU) | 5.25 | 7.71 |
| CHAT build + normalize | <0.01 | <0.01 |
| Classifier | 8.08 | 0.40 |
| **Total cloud processing** | **14.84** | **9.20** |
| Device save, 30.2 s of audio (RAM to flash) | - | 19.97 |

## Hardware

| Part | Role | Cost (USD) |
| --- | --- | ---: |
| ESP32 Feather V2 (course kit) | controller, 2 MB PSRAM, WiFi | - |
| Adafruit 2.4" TFT FeatherWing V2 | display | 34.95 |
| Adafruit SPH0645 I2S microphone | speech capture | 6.95 |
| LiPo 3.7 V, 1200 mAh | optional power (tests ran on USB) | 9.95 |
| Male/male jumpers | interconnect | 3.90 |
| **Total** | | **55.75** |

The Feather sits in a breadboard. The FeatherWing connects by nine jumpers and the microphone by six; full pin-by-pin tables are in [`firmware/WIRING.md`](firmware/WIRING.md).

| Bus | Signal | GPIO |
| --- | --- | --- |
| SPI (TFT + SD slot) | SCK / MOSI / MISO | 5 / 19 / 21 |
| | TFT CS / DC, SD CS | 15 / 33, 14 |
| I2S (SPH0645) | BCLK / LRCL / DOUT | 26 / 25 / 36 |
| Button | SW38 (on board) | 38 |

## Run it

**1. Server (GCP VM, about 10 minutes the first time)**

```bash
git clone https://github.com/wassimkassem/Neurolinguist-Edge && cd Neurolinguist-Edge && bash setup.sh
```

`setup.sh` installs Docker, creates a random device key, builds and starts both services, pushes a synthetic speech sample through the whole pipeline, and prints the exact flashing command for step 2. The VM needs TCP port 5000 open.

**2. Firmware (Windows PowerShell, from `firmware/`)**

Flash MicroPython `ESP32_GENERIC-SPIRAM` v1.29.0 first; the SPIRAM build is required for RAM capture.

```powershell
python -m esptool --port COM3 --baud 460800 write_flash 0x1000 mp_spiram.bin
powershell -ExecutionPolicy Bypass -File .\deploy.ps1 -Port COM3 -NoMain
python -m mpremote connect COM3 run bringup.py
powershell -ExecutionPolicy Bypass -File .\deploy.ps1 -Port COM3 -Ssid "hotspot" -Password "pass" -BridgeUrl "http://IP:5000" -DeviceKey "KEY"
```

`bringup.py` checks the display, storage, mic level and an exact-length recording, and prints the fix for anything that fails. The last line is printed by `setup.sh` with your IP and key. The device joins 2.4 GHz WPA2 networks (a phone hotspot works); OWE campus networks are not supported by the ESP32 MicroPython build.

**Use:** press SW38, describe the picture, press again to stop (or wait for the limit), read the result. Tap SW38 to page through the marker curves; hold it to return. Every session also appears on the dashboard at `http://IP:5000/`.

### Built-in fallbacks

| If this is missing | The device does this |
| --- | --- |
| microSD card | records to PSRAM, then writes to internal flash |
| TFT FeatherWing | uses the Lab 6 OLED FeatherWing (auto-detected at 0x3C) |
| `stimulus.raw` picture | asks for the printed picture card |
| WiFi during upload | retries each chunk, then resumes only the missing chunks |
| Upload fails completely | keeps the recording and sends it at the next boot |

## Bridge API

| Call | Body | Reply |
| --- | --- | --- |
| `POST /v1/sessions` | `{"device_id", "task", "sample_rate", "bits", "channels", "total_bytes", "chunk_bytes"}` | `201 {"session_id", "n_chunks"}` |
| `PUT /v1/sessions/<id>/chunks/<n>` | raw bytes, header `X-CRC32` | `200`; `400` on CRC or size mismatch |
| `GET /v1/sessions/<id>` | | `{"have": [...], "n_chunks", "status"}` |
| `POST /v1/sessions/<id>/finalize` | | `202 queued`; `409 {"missing": [...]}` |
| `GET /v1/sessions/<id>/result` | | `processing`, `done` + prediction and per-feature z-scores, or `error` + stage |
| `DELETE /v1/sessions/<id>` | | removes every file of the session |
| `POST /v1/upload_wav` | multipart `audio` | runs a WAV through the same pipeline (testing) |

All device calls need the `X-Device-Key` header. Chunk upload is a PUT, so a retried chunk overwrites instead of duplicating.

## Tests

```bash
pip install flask requests waitress pytest
pytest bridge/tests firmware/tests
```

27 tests: every CHAT rule, a round trip through the training cleaner, upload, resume and CRC handling, path safety, the per-feature result, and a device simulation that runs the real `audio.py` and `net.py` against a live bridge (WAV format, exact 32-to-16-bit conversion, byte-exact server copy, RAM capture matching streaming capture, resume after a simulated WiFi drop). CI also compiles every firmware file for the ESP32 with `mpy-cross`.

`tools/screen_preview.py` renders the real display code to PNG on a laptop, which is how the screens above were made.

## Known limits

- One speaker, four sessions, and imitated impairment: this demonstrates the pipeline, not clinical accuracy.
- Pitch range (max minus min) is fragile: one octave error or one noise spike moves it far. Pitch variability measured in Hz is larger for higher voices, so low voices read as flatter.
- Whisper tends to drop fillers; the filler-laden prompt helps. A parity check against hand-transcribed DementiaBank CHAT (`tools/parity_check.py`) is built but not yet run.
- The device mic sounds different from the Pitt recordings, which can shift the acoustic features.
- Saving to flash takes about 20 s for 30 s of audio. Uploading straight from RAM would remove most of it.

## Repository layout

```
setup.sh            one-command server install + smoke test
docker-compose.yml  bridge (public :5000) + classifier (VM-only :5001)
bridge/             Flask API, CHAT builder, audio + ASR pipeline, Dockerfile, tests
firmware/           MicroPython: state machine, I2S capture, storage, display, upload;
                    deploy.ps1, bringup.py, probes, WIRING.md
tools/              screen_preview.py, make_fonts.py, feature_directions.py, parity_check.py, make_stimulus.py
classifier/         the NeuroLinguist classifier and web app (see classifier/README.md)
docs/               report (PDF and LaTeX source), figures
```

## Credits

- **Classifier:** W. Kassem, A. El Hajj, T. Lammam, "AI detection for cognitive impairment: Alzheimer's disease," B.E. final-year project, American University of Beirut, 2026. MIT, see `classifier/LICENSE`. Trained on the DementiaBank Pitt corpus (Becker et al., 1994); the corpus is not included and is available to members through TalkBank.
- `firmware/lib/ili9341.py`, `xglcd_font.py`, `fonts/IBMPlexMono12x24.c`: [micropython-ili9341](https://github.com/rdagger/micropython-ili9341), MIT
- `firmware/lib/sdcard.py`, `ssd1306.py`: [micropython-lib](https://github.com/micropython/micropython-lib), MIT
- `firmware/fonts/*.aaf`: rendered from [Inter](https://github.com/rsms/inter), SIL Open Font License 1.1 (`firmware/fonts/LICENSE-Inter.txt`)
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper), MIT

Licensed under MIT (see `LICENSE`) for everything outside `classifier/`, `firmware/lib/` and `firmware/fonts/`, which keep their own licenses.
