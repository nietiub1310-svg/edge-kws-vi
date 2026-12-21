# actuator_node (ESP32-C3)

Receives MQTT commands and drives a relay/LED. Topic contract: [docs/mqtt-topics.md](../../docs/mqtt-topics.md).

## Build (ESP-IDF v6.x)
```
idf.py set-target esp32c3
idf.py menuconfig     # "Actuator node": WiFi, broker URI, device id, GPIO
idf.py build
idf.py -p COMx flash monitor
```
The MQTT client is pulled from the component registry (`espressif/mqtt`) on first build.
