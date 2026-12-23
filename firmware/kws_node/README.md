# kws_node (ESP32)

Listens for the wake word "Hey Nova" and publishes `home/kws/event` (see [docs/mqtt-topics.md](../../docs/mqtt-topics.md)).

```
INMP441 -I2S-> audio_task -stream buffer-> feature_task -queue-> infer_task -> MQTT
```

| File | Role | Status |
| --- | --- | --- |
| `audio.c` | I2S capture, 16 kHz mono int16 | written, not yet tested on hardware |
| `log_mel.c` | log-mel features | tested on PC against `training/features.py`, not yet on hardware |
| `model.c` | int8 model | placeholder (reacts to loud sound) |
| `net.c` | WiFi + MQTT | written, not yet tested on hardware |

## Wiring (INMP441)
| INMP441 | ESP32 |
| --- | --- |
| VDD | 3V3 |
| GND, L/R | GND |
| SCK | GPIO26 |
| WS | GPIO25 |
| SD | GPIO33 |

## Build (ESP-IDF v6.x)
```
idf.py set-target esp32
idf.py menuconfig     # "KWS node"
idf.py build
```
