"""Live-Erkennung (ML-Dienst).

- abonniert robustear/+/audio (Binaerbloecke vom ESP32) und haelt je Geraet einen Ringpuffer
- alle LIVE_HOP_S Sekunden: letztes 1-s-Fenster -> aktives Modell -> robustear/<id>/prediction
- aktives Modell kommt aus robustear/control/model (retained; gesetzt per Joystick,
  Grafana-Link oder HTTP); neu trainierte Modelle werden automatisch nachgeladen
- kleine HTTP-API auf Port 8000:  /  (Auswahlseite)   /model/<name>   /status
"""
import json
import logging
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from . import config as C
from . import dsp, mqtt_util, protocol, runtime

log = logging.getLogger("live")


class DeviceStream:
    """Ringpuffer der letzten 1.5 s eines ESP32 (native Abtastrate, int16, 2 Kanaele)."""

    def __init__(self, dev):
        self.dev = dev
        self.lock = threading.Lock()
        self.sr = None
        self.buf = None
        self.last_seq = None
        self.new_frames = 0
        self.lost_blocks = 0
        self.last_rx = 0.0

    def add(self, b: protocol.AudioBlock):
        with self.lock:
            if self.sr != b.sample_rate or self.buf is None or self.buf.shape[1] != b.channels:
                self.sr = b.sample_rate
                self.buf = np.zeros((0, b.channels), np.int16)
                self.last_seq = None
                log.info("[%s] Stream: %d Hz, %d Kanaele, %d Frames/Block", self.dev, b.sample_rate, b.channels, b.frames)
            if self.last_seq is not None:
                gap = (b.seq - self.last_seq - 1) & 0xFFFFFFFF
                if gap > 1000:            # ESP neu gestartet o.ae.
                    self.buf = self.buf[:0]
                elif gap > 0:              # verlorene Bloecke -> mit Stille (DC) auffuellen
                    self.lost_blocks += gap
                    fill = np.repeat(self.buf[-1:] if len(self.buf) else np.zeros((1, b.channels), np.int16),
                                     gap * b.frames, axis=0)
                    self.buf = np.concatenate([self.buf, fill])
            self.last_seq = b.seq
            self.buf = np.concatenate([self.buf, b.pcm])[-int(self.sr * 1.5):]
            self.new_frames += b.frames
            self.last_rx = time.time()

    def take_window(self):
        """-> Liste der Kanaele (float32, 16 kHz, genau 1 s) oder None."""
        with self.lock:
            if self.buf is None or self.new_frames == 0:
                return None
            need = int(np.ceil(self.sr * C.WIN_S))
            if len(self.buf) < need:
                return None
            w = self.buf[-need:].copy()
            sr = self.sr
            self.new_frames = 0
        return [dsp.fix_length(dsp.resample(dsp.to_float(w[:, c]), sr)) for c in range(w.shape[1])]


class LiveService:
    def __init__(self):
        self.streams = {}
        self.streams_lock = threading.Lock()
        self.active = C.DEFAULT_MODEL
        self.models = {}          # name -> runtime.Model
        self.last_scan = 0.0
        self.last_pred = {}
        self.cl = mqtt_util.make_client(
            "robustear-ml",
            subscriptions=[(C.T_AUDIO, 0), (C.T_CONTROL_MODEL, 1)],
            on_message=self.on_message,
        )

    # ------------------------------------------------------------ MQTT
    def on_message(self, client, userdata, msg):
        try:
            if msg.topic == C.T_CONTROL_MODEL:
                name = msg.payload.decode().strip().strip('"')
                if name in C.MODELS and name != self.active:
                    log.info("Aktives Modell: %s", name)
                    self.active = name
                    self.publish_active()
                return
            if msg.topic.endswith("/audio"):
                dev = protocol.device_from_topic(msg.topic)
                blk = protocol.parse_audio(msg.payload)
                with self.streams_lock:
                    st = self.streams.setdefault(dev, DeviceStream(dev))
                st.add(blk)
        except Exception as e:  # noqa: BLE001
            log.warning("Nachricht auf %s verworfen: %s", msg.topic, e)

    def set_model(self, name):
        self.cl.publish(C.T_CONTROL_MODEL, name, qos=1, retain=True)

    def publish_active(self):
        m = self.models.get(self.active)
        self.cl.publish(C.T_ML_ACTIVE, json.dumps({
            "model": self.active, "available": m is not None,
            "labels": m.labels if m else [], "available_models": sorted(self.models),
        }), qos=1, retain=True)

    # ------------------------------------------------------------ Modelle
    def scan_models(self):
        changed = False
        avail = runtime.available_models()
        for name, path in avail.items():
            m = self.models.get(name)
            try:
                if m is None or os.path.getmtime(path) != m.mtime:
                    time.sleep(0.5)            # falls die Datei gerade noch geschrieben wird
                    self.models[name] = runtime.Model(path)
                    log.info("Modell geladen: %s (%s, Klassen %s)", name, path, self.models[name].labels)
                    changed = True
            except Exception as e:  # noqa: BLE001
                log.error("Modell %s konnte nicht geladen werden: %s", name, e)
        for name in list(self.models):
            if name not in avail:
                del self.models[name]
                changed = True
        if changed:
            self.publish_active()

    # ------------------------------------------------------------ Inferenz
    def infer_once(self):
        model = self.models.get(self.active)
        if model is None:
            return
        with self.streams_lock:
            streams = list(self.streams.values())
        for st in streams:
            chans = st.take_window()
            if chans is None:
                continue
            if C.CHANNEL_MODE == "left":
                use = [0]
            elif C.CHANNEL_MODE == "right" and len(chans) > 1:
                use = [1]
            else:
                # tote Kanaele (Mikrofon liefert nur Nullen) nicht mitteln
                use = [c for c in range(len(chans)) if np.ptp(chans[c]) > 0] or [0]
            probs, times = [], []
            for c in use:
                p, t = model.predict(chans[c])
                probs.append(p)
                times.append(t)
            p = np.mean(probs, axis=0)
            k = int(np.argmax(p))
            msg = {
                "model": model.name,
                "class": model.labels[k],
                "confidence": round(float(p[k]), 4),
                "probs": {lab: round(float(v), 4) for lab, v in zip(model.labels, p)},
                "conf_ch": [round(float(q[k]), 4) for q in probs],
                "latency_ms": round(sum(t["total_ms"] for t in times), 2),
                "prep_ms": round(sum(t["prep_ms"] for t in times), 2),
                "infer_ms": round(sum(t["infer_ms"] for t in times), 2),
                "rms_db": round(dsp.rms_db(chans[use[0]]), 1),
                "lost_blocks": st.lost_blocks,
                "ts": time.time(),
            }
            self.last_pred[st.dev] = msg
            self.cl.publish(C.T_PREDICTION.format(dev=st.dev), json.dumps(msg), qos=0)

    def loop(self):
        nxt = time.monotonic()
        while True:
            if time.time() - self.last_scan > 5:
                self.last_scan = time.time()
                self.scan_models()
            try:
                self.infer_once()
            except Exception:  # noqa: BLE001
                log.exception("Fehler in der Inferenz")
            nxt += C.LIVE_HOP_S
            delay = nxt - time.monotonic()
            if delay < 0:          # zu langsam -> nicht aufholen, sondern weiterlaufen
                nxt = time.monotonic()
            else:
                time.sleep(delay)

    # ------------------------------------------------------------ HTTP
    def status(self):
        with self.streams_lock:
            streams = {d: {"sample_rate": s.sr, "lost_blocks": s.lost_blocks,
                           "seconds_since_rx": round(time.time() - s.last_rx, 1)} for d, s in self.streams.items()}
        return {"active": self.active, "available": sorted(self.models), "streams": streams,
                "last_prediction": self.last_pred}

    def start_http(self):
        svc = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body, ctype="text/html; charset=utf-8", extra=None):
                data = body.encode()
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Access-Control-Allow-Origin", "*")
                for k, v in (extra or {}).items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                parts = [p for p in self.path.split("?")[0].split("/") if p]
                if parts[:1] == ["status"]:
                    return self._send(200, json.dumps(svc.status(), indent=1), "application/json")
                if len(parts) == 2 and parts[0] == "model":
                    if parts[1] not in C.MODELS:
                        return self._send(404, f"Unbekanntes Modell {parts[1]}")
                    svc.set_model(parts[1])
                    back = self.headers.get("Referer")
                    if back:
                        return self._send(303, "", extra={"Location": back})
                    return self._send(303, "", extra={"Location": "/"})
                rows = "".join(
                    f'<a class="b{" on" if n == svc.active else ""}{"" if n in svc.models else " na"}" '
                    f'href="/model/{n}">{C.MODEL_LABELS[n]}</a>' for n in C.MODELS)
                lp = next(iter(svc.last_pred.values()), None)
                cur = (f"<p>Erkannt: <b>{lp['class']}</b> ({lp['confidence']*100:.0f} %)</p>" if lp else "")
                self._send(200, f"""<!doctype html><meta charset=utf-8><meta http-equiv=refresh content=2>
<title>RobustEar</title><style>body{{font-family:sans-serif;margin:2em}}
.b{{display:inline-block;padding:.8em 1.2em;margin:.3em;border:2px solid #888;border-radius:8px;
text-decoration:none;color:#222}}.on{{background:#2a7;color:#fff;border-color:#2a7}}.na{{opacity:.4}}</style>
<h2>RobustEar - aktives Modell</h2>{rows}{cur}<p><small>ausgegraut = noch nicht trainiert</small></p>""")

        srv = ThreadingHTTPServer(("0.0.0.0", C.API_PORT), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        log.info("HTTP-API auf Port %d", C.API_PORT)

    def run(self):
        mqtt_util.connect(self.cl)
        self.scan_models()
        self.last_scan = time.time()
        if not self.models:
            log.warning("Noch keine Modelle in %s - Erkennung startet automatisch nach dem Training.", C.MODELS_DIR)
        self.start_http()
        self.loop()


def main():
    mqtt_util.setup_logging()
    LiveService().run()


if __name__ == "__main__":
    main()
