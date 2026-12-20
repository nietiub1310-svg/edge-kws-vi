"""Fake ESP32-C3 actuator node.

Simulates firmware/actuator_node on the PC until the real board is available.
It speaks the same MQTT contract as the firmware:

  subscribe  home/device/<id>/set     payload: "ON" | "OFF" | "TOGGLE"
  publish    home/device/<id>/state   payload: "ON" | "OFF"   (retained)
  publish    home/device/<id>/status  payload: "online" | "offline" (retained, LWT)
  subscribe  home/kws/event           payload: JSON from kws_node, e.g.
             {"keyword": "hey_nova", "score": 0.93, "ts_ms": 123456}

Usage:
  pip install -r tools/requirements.txt
  python tools/fake_actuator.py --host localhost --device light1
"""
import argparse
import json
import time

import paho.mqtt.client as mqtt


def main() -> None:
    ap = argparse.ArgumentParser(description="Fake actuator node (ESP32-C3 simulator)")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--device", default="light1")
    args = ap.parse_args()

    base = f"home/device/{args.device}"
    state = {"on": False}

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"fake-{args.device}")
    client.will_set(f"{base}/status", "offline", qos=1, retain=True)

    def publish_state() -> None:
        client.publish(f"{base}/state", "ON" if state["on"] else "OFF", qos=1, retain=True)

    def on_connect(c, userdata, flags, reason_code, properties):
        print(f"[connected] {args.host}:{args.port} rc={reason_code}")
        c.subscribe([(f"{base}/set", 1), ("home/kws/event", 0)])
        c.publish(f"{base}/status", "online", qos=1, retain=True)
        publish_state()

    def on_message(c, userdata, msg):
        payload = msg.payload.decode(errors="replace").strip()
        if msg.topic == "home/kws/event":
            try:
                ev = json.loads(payload)
                print(f"[kws] keyword={ev.get('keyword')} score={ev.get('score')}")
            except json.JSONDecodeError:
                print(f"[kws] bad payload: {payload!r}")
            return

        cmd = payload.upper()
        if cmd == "ON":
            state["on"] = True
        elif cmd == "OFF":
            state["on"] = False
        elif cmd == "TOGGLE":
            state["on"] = not state["on"]
        else:
            print(f"[set] ignored unknown command {payload!r}")
            return
        print(f"[set] {cmd} -> {'ON' if state['on'] else 'OFF'}  ({time.strftime('%H:%M:%S')})")
        publish_state()

    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(args.host, args.port, keepalive=30)
    try:
        client.loop_forever()
    except KeyboardInterrupt:
        client.publish(f"{base}/status", "offline", qos=1, retain=True)
        client.disconnect()


if __name__ == "__main__":
    main()
