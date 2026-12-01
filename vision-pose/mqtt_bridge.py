import json
import logging
from typing import Any, Callable, Optional

import paho.mqtt.client as mqtt

log = logging.getLogger("mqtt_bridge")

NODE_ID = "phone_vision_kiosk"
BASE_TOPIC = f"phone_vision/{NODE_ID}"
DISCOVERY_PREFIX = "homeassistant"

DEVICE_INFO = {
    "identifiers": [NODE_ID],
    "name": "旧手机在场感应 (Phone Vision)",
    "manufacturer": "Phone Vision HA",
    "model": "FrontCam Presence Desk Clock",
    "sw_version": "1.0.0",
}


class MqttHomeAssistantBridge:
    def __init__(
        self,
        host: str,
        port: int = 1883,
        username: str = "",
        password: str = "",
        on_mode_change: Optional[Callable[[str], None]] = None,
    ):
        self.host = host
        self.port = port
        self.on_mode_change = on_mode_change
        self.connected = False

        self.client = mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id=f"{NODE_ID}_bridge",
        )
        if username:
            self.client.username_pw_set(username, password or None)
        self.client.will_set(f"{BASE_TOPIC}/availability", "offline", qos=1, retain=True)
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message

    def start(self) -> None:
        self.client.reconnect_delay_set(min_delay=1, max_delay=15)
        try:
            self.client.connect_async(self.host, self.port, keepalive=60)
            self.client.loop_start()
        except Exception as e:
            log.warning("MQTT async connect init error: %s", e)

    def stop(self) -> None:
        try:
            self.client.publish(f"{BASE_TOPIC}/availability", "offline", qos=1, retain=True)
            self.client.loop_stop()
            self.client.disconnect()
        except Exception:
            pass

    def _on_connect(self, client, userdata, flags, reason_code, properties=None) -> None:
        if reason_code == 0:
            self.connected = True
            log.info("Connected to MQTT broker %s:%s", self.host, self.port)
            client.subscribe(f"{BASE_TOPIC}/mode/set", qos=1)
            client.publish(f"{BASE_TOPIC}/availability", "online", qos=1, retain=True)
            self.publish_discovery()
        else:
            log.warning("MQTT connect failed: %s", reason_code)

    def _on_disconnect(self, client, userdata, flags, reason_code, properties=None) -> None:
        self.connected = False
        log.warning("Disconnected from MQTT broker (%s)", reason_code)

    def _on_message(self, client, userdata, msg) -> None:
        if msg.topic == f"{BASE_TOPIC}/mode/set":
            val = msg.payload.decode("utf-8", errors="ignore").strip()
            if val in ("auto", "always_on", "paused") and self.on_mode_change:
                log.info("HA set mode -> %s", val)
                self.on_mode_change(val)
                self.publish_raw(f"{BASE_TOPIC}/mode", val, retain=True)

    def publish_raw(self, topic: str, payload: str, retain: bool = True) -> None:
        if not self.connected:
            return
        self.client.publish(topic, payload, qos=0, retain=retain)

    def publish_discovery(self) -> None:
        """Publish Home Assistant MQTT Auto-Discovery for 6 clean entities (zero YAML needed)."""
        avail = f"{BASE_TOPIC}/availability"
        state_topic = f"{BASE_TOPIC}/state"

        entities: list[tuple[str, str, dict[str, Any]]] = [
            (
                "binary_sensor",
                "occupancy",
                {
                    "name": "房间有人",
                    "device_class": "occupancy",
                    "state_topic": state_topic,
                    "value_template": "{{ 'ON' if value_json.occupancy else 'OFF' }}",
                    "payload_on": "ON",
                    "payload_off": "OFF",
                    "icon": "mdi:motion-sensor",
                },
            ),
            (
                "sensor",
                "person_count",
                {
                    "name": "画面人数",
                    "state_topic": state_topic,
                    "value_template": "{{ value_json.person_count }}",
                    "unit_of_measurement": "人",
                    "icon": "mdi:account-multiple",
                },
            ),
            (
                "sensor",
                "brightness",
                {
                    "name": "画面亮度",
                    "state_topic": state_topic,
                    "value_template": "{{ value_json.brightness }}",
                    "state_class": "measurement",
                    "icon": "mdi:brightness-6",
                },
            ),
            (
                "sensor",
                "phone_battery",
                {
                    "name": "旧手机电量",
                    "device_class": "battery",
                    "state_topic": state_topic,
                    "value_template": "{{ value_json.phone_battery if value_json.phone_battery is not none else '' }}",
                    "unit_of_measurement": "%",
                    "state_class": "measurement",
                },
            ),
            (
                "binary_sensor",
                "phone_charging",
                {
                    "name": "旧手机充电中",
                    "device_class": "battery_charging",
                    "state_topic": state_topic,
                    "value_template": "{{ 'ON' if value_json.phone_charging else 'OFF' }}",
                    "payload_on": "ON",
                    "payload_off": "OFF",
                },
            ),
            (
                "select",
                "mode",
                {
                    "name": "感知模式",
                    "state_topic": f"{BASE_TOPIC}/mode",
                    "command_topic": f"{BASE_TOPIC}/mode/set",
                    "options": ["auto", "always_on", "paused"],
                    "icon": "mdi:tune",
                },
            ),
        ]

        for component, obj_id, cfg in entities:
            unique_id = f"{NODE_ID}_{obj_id}"
            payload = {
                "unique_id": unique_id,
                "object_id": unique_id,
                "availability_topic": avail,
                "device": DEVICE_INFO,
                **cfg,
            }
            topic = f"{DISCOVERY_PREFIX}/{component}/{NODE_ID}/{obj_id}/config"
            self.client.publish(topic, json.dumps(payload, ensure_ascii=False), qos=1, retain=True)
        log.info("Published %d Home Assistant MQTT discovery entities", len(entities))

    def publish_state(self, state: dict[str, Any]) -> None:
        if not self.connected:
            return
        compact = {
            "occupancy": state["occupancy"],
            "person_count": state["person_count"],
            "brightness": state["brightness"],
            "phone_battery": state["phone_battery"],
            "phone_charging": state["phone_charging"],
            "updated_at": round(state["updated_at"], 2),
        }
        self.client.publish(f"{BASE_TOPIC}/state", json.dumps(compact, ensure_ascii=False), qos=0, retain=True)
        self.client.publish(f"{BASE_TOPIC}/mode", state["mode"], qos=0, retain=True)
