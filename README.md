# NeuroLinguist Edge

A handheld ESP32 device that records a spoken picture description, sends it to a cloud bridge that turns the speech into a CLAN/CHAT transcript and a filtered MP3, and shows a cognitive-screening result on its screen.

Columbia University, EECS E4764 AIoT, Fall 2026. Wassim Kassem, Parnika Dasgupta, Sashank Raja.

> Research and educational screening prototype. Not a diagnostic device.

## Run it in three steps

**1. Server (on the GCP VM, about 10 minutes the first time)**

```bash
git clone https://github.com/wassimkassem/neurolinguist-edge && cd neurolinguist-edge && bash setup.sh
```

`setup.sh` installs Docker, creates a random device key, builds and starts both services, pushes a synthetic speech sample through the whole pipeline, and prints the exact flashing command for step 3. The VM needs TCP port 5000 open (firewall rule `allow-flask-5000`).

**2. Hardware (about 30 minutes)**

| Part | How |
| --- | --- |
| ESP32 Feather V2 + 2.4" TFT FeatherWing V2 | solder stacking headers on the Feather, plug it into the Wing |
| microSD | FAT32, into the Wing's slot |
| SPH0645 mic | 5 jumpers, table below |
| LiPo | JST plug, after USB testing works |

| SPH0645 | Feather V2 pin | GPIO |
| --- | --- | --- |
| BCLK | A0 | 26 |
| LRCL | A1 | 25 |
| DOUT | A4 | 36 |
| SEL | GND | - |
| 3V, GND | 3V, GND | - |

No other wiring: the screen and card slot ride on the Wing, and the start button is the board's own SW38.

**3. Firmware (Windows PowerShell, from `firmware/`)**

```powershell
powershell -ExecutionPolicy Bypass -File .\deploy.ps1 -Port COM3 -NoMain     # bring-up files only
mpremote connect COM3 run bringup.py                                          # hardware check, once
powershell -ExecutionPolicy Bypass -File .\deploy.ps1 -Port COM3 -Ssid "hotspot" -Password "pass" -BridgeUrl "http://IP:5000" -DeviceKey "KEY"
```

The second line is printed by `setup.sh` with your IP and key filled in. `bringup.py` checks the display, I2C, storage speed, mic level, and an exact 60 s recording, and prints the fix for anything that fails.

**Use:** press SW38 (next to USB), describe the picture, press again to stop or wait for 60 s, read the result. Sessions also appear on the dashboard at `http://IP:5000/`.

### Built-in fallbacks

| If this is missing | The device does this |
| --- | --- |
| microSD card | records to internal flash; maximum length shrinks to what fits |
| TFT FeatherWing | uses the Lab 6 OLED FeatherWing (auto-detected at 0x3C) |
| `stimulus.raw` picture | asks for the printed picture card |
| WiFi during upload | retries each chunk, then resumes only the missing chunks |
| Upload fails completely | keeps the recording and sends it at the next boot |

## How it works

```
 ESP32 Feather V2 + TFT FeatherWing                     GCP VM (docker compose)
 ┌──────────────────────────────┐   WAV, 32 KB chunks   ┌───────────────────────────────────────────┐
 │ SPH0645 mic ─I2S─► microSD   │ ── PUT + CRC32 ─────► │ bridge                                    │
 │ (16 kHz, 16-bit, streamed)   │    resumable          │  filter (ffmpeg) ─► s.mp3                 │
 │                              │                       │  faster-whisper (word times) ─► CHAT      │
 │ TFT: prompt, level, progress │ ◄── poll result ───── │  builder ─► s.cha ─► training cleaner     │
 │      result                  │                       │  └─► classifier /predict (text + MP3)     │
 └──────────────────────────────┘                       └───────────────────────────────────────────┘
```

The CHAT builder is what decides accuracy. Filler, pause, repetition and fragment rates are model features, and standard speech-to-text deletes them. The builder writes them back in CHAT notation from the ASR word timings:

| Speech event | Detected from | Written as |
| --- | --- | --- |
| Filled pause (uh, um, er, ah, hm, mm) | ASR word in the filler set | `&-uh`, `&-um`, ... |
| Silent gap between words | word timestamps | `(.)` 0.25-0.5 s, `(..)` 0.5-1 s, `(...)` 1-2 s, `(2.4)` 2 s and over |
| Immediate repeat | two identical consecutive words | `the [/] the` |
| Broken-off word | ASR token ending in `-` | `&+th` |
| Utterance end | sentence punctuation | new `*PAR:` line |

The `.cha` is converted to text with the same cleaning functions that built the classifier's training data (`classifier/scripts/preprocess_transcripts/`), so fillers stay as words exactly as in training.

## Repository layout

```
setup.sh            one-command server install + smoke test
docker-compose.yml  bridge (public :5000) + classifier (VM-only :5001)
bridge/             Flask API, CHAT builder, audio + ASR pipeline, Dockerfile, tests
firmware/           MicroPython: state machine, I2S capture, storage, display, upload; deploy.ps1, bringup.py
tools/              parity_check.py (bridge CHAT vs hand CHAT), make_stimulus.py
classifier/         the NeuroLinguist speech classifier and web app (see classifier/README.md, classifier/LICENSE)
```

## Bridge API

| Call | Body | Reply |
| --- | --- | --- |
| `POST /v1/sessions` | `{"device_id", "task", "sample_rate", "bits", "channels", "total_bytes", "chunk_bytes"}` | `201 {"session_id", "n_chunks"}` |
| `PUT /v1/sessions/<id>/chunks/<n>` | raw bytes, header `X-CRC32` | `200`; `400` on CRC or size mismatch |
| `GET /v1/sessions/<id>` | | `{"have": [...], "n_chunks", "status"}` |
| `POST /v1/sessions/<id>/finalize` | | `202 queued`; `409 {"missing": [...]}` |
| `GET /v1/sessions/<id>/result` | | `processing`, `done` + prediction, or `error` + stage |
| `DELETE /v1/sessions/<id>` | | removes every file of the session |
| `POST /v1/upload_wav` | multipart `audio` | runs a WAV through the same pipeline (testing) |

All device calls need the `X-Device-Key` header. Chunk upload is a PUT, so a retried chunk overwrites instead of duplicating.

## Tests and evaluation

```bash
pip install flask requests waitress pytest
pytest bridge/tests firmware/tests
```

24 tests: every CHAT rule, a round trip through the training cleaner, upload, resume and CRC handling, path safety, and a device simulation that runs the real `audio.py` and `net.py` against a live bridge (WAV format, exact 32-to-16-bit sample conversion, byte-exact server copy, resume after a simulated WiFi drop, server error reporting). CI also compiles every firmware file for the ESP32 with `mpy-cross`.

Parity check (needs DementiaBank Pitt recordings with their hand `.cha`, run on the VM):

```bash
python3 tools/parity_check.py --pairs pitt/ --out parity/            # table for the report
python3 tools/parity_check.py --pairs pitt/ --out parity/ --sweep    # tune pause thresholds
```

Pitt audio includes the examiner, so the tool keeps only the participant's time-bulleted spans. Both transcripts are classified with the same MP3, which isolates the effect of the transcript.

## Known limits

- Whisper tends to drop fillers. The filler-laden prompt helps; if the parity check still shows missing fillers, swap the model for CrisperWhisper (verbatim, with fillers).
- The classifier counts unfilled pauses as `...` in plain text, while CHAT marks them `(.)`. `PAUSE_DOTS=1` in `.env` makes the bridge send `...` per pause; decide with the parity check.
- The device mic sounds different from the Pitt recordings, which can shift the acoustic features.

## Third-party code

- `firmware/lib/ili9341.py`, `xglcd_font.py`, `fonts/IBMPlexMono12x24.c`: [micropython-ili9341](https://github.com/rdagger/micropython-ili9341), MIT
- `firmware/lib/sdcard.py`, `ssd1306.py`: [micropython-lib](https://github.com/micropython/micropython-lib), MIT
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper), MIT
- `classifier/`: see `classifier/LICENSE`

Licensed under MIT (see `LICENSE`) for everything outside `classifier/` and `firmware/lib/`, which keep their own licenses.
