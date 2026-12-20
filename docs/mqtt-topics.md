# MQTT topics

| Topic | Direction | Payload | Retained |
| --- | --- | --- | --- |
| `home/kws/event` | kws_node → all | JSON `{"keyword": "hey_nova", "score": 0.93, "ts_ms": 123456}` | no |
| `home/device/<id>/set` | PC / kws_node → actuator | `ON` \| `OFF` \| `TOGGLE` | no |
| `home/device/<id>/state` | actuator → all | `ON` \| `OFF` | yes |
| `home/device/<id>/status` | actuator → all | `online` \| `offline` (LWT) | yes |
