"""Kleiner Helfer fuer paho-mqtt 2.x mit automatischem Wiederverbinden."""
import logging
import time
import uuid

import paho.mqtt.client as mqtt

from . import config as C

log = logging.getLogger("mqtt")


def make_client(client_id: str, subscriptions=(), on_message=None, will=None):
    """subscriptions: Liste von (topic, qos). Abos werden bei jedem (Re-)Connect erneuert."""
    client_id = f"{client_id}-{uuid.uuid4().hex[:6]}"
    cl = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id, clean_session=True)
    if C.MQTT_USER:
        cl.username_pw_set(C.MQTT_USER, C.MQTT_PASSWORD)
    if will:
        cl.will_set(*will)
    cl.reconnect_delay_set(1, 10)

    def _on_connect(client, userdata, flags, rc, props=None):
        if rc == 0:
            log.info("MQTT verbunden mit %s:%s", C.MQTT_HOST, C.MQTT_PORT)
            for t, q in subscriptions:
                client.subscribe(t, q)
        else:
            log.warning("MQTT-Verbindung abgelehnt: %s", rc)

    def _on_disconnect(client, userdata, flags, rc, props=None):
        if getattr(rc, "is_failure", rc != 0):
            log.warning("MQTT getrennt (%s) - verbinde neu ...", rc)

    cl.on_connect = _on_connect
    cl.on_disconnect = _on_disconnect
    if on_message:
        cl.on_message = on_message
    return cl


def connect(cl, retries=0):
    """Verbindet (blockierend bis erfolgreich, ausser retries>0) und startet den Netzwerk-Thread."""
    n = 0
    while True:
        try:
            cl.connect(C.MQTT_HOST, C.MQTT_PORT, keepalive=30)
            break
        except OSError as e:
            n += 1
            if retries and n >= retries:
                raise
            log.warning("MQTT %s:%s nicht erreichbar (%s) - neuer Versuch in 3 s", C.MQTT_HOST, C.MQTT_PORT, e)
            time.sleep(3)
    cl.loop_start()
    return cl


def setup_logging():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
