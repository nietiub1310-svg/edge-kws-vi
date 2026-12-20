# edge-kws-vi

Nhận dạng wake word tiếng Việt chạy hoàn toàn trên vi điều khiển (ESP32 + ESP32-C3), điều khiển thiết bị qua MQTT và kết nối với hệ thống [Smarthome_KWS](#).

> 🚧 Đang phát triển (12/2026 – 02/2027)

## Kiến trúc
- **ESP32 (node nghe):** mic INMP441 (I2S) → log-mel → model int8 (TFLite Micro) → MQTT
- **ESP32-C3 (node chấp hành):** nhận lệnh MQTT, điều khiển relay/LED, báo trạng thái
- **PC:** Mosquitto, Smarthome_KWS (ASR + Rasa), dashboard

## Cấu trúc thư mục
```
firmware/kws_node/       Firmware ESP32: thu âm, trích đặc trưng, suy luận, MQTT
firmware/actuator_node/  Firmware ESP32-C3: relay/LED, MQTT, OTA
training/                Train, lượng tử hoá int8, export model
tools/                   Công cụ thu dữ liệu, stream âm thanh
server/                  Docker compose: Mosquitto, Node-RED/Grafana
docs/                    Kiến trúc, benchmark, quyết định thiết kế
data/                    Mô tả dataset (không chứa file âm thanh)
```

## Kết quả
_Sẽ cập nhật: độ trễ, RAM, flash, độ chính xác, số lần báo nhầm/giờ trên ESP32 và ESP32-C3._

## License
MIT
