"""MQTT -> InfluxDB Bridge. Schreibt alle Zeitreihen fuer Grafana.

Measurements im Bucket (Tags in [ ]):
  level        [device]          rms_l, rms_r, peak_l, peak_r (dBFS), seq, dropped   (ESP32, ~4 Hz)
  stream       [device]          blocks, lost, bytes   (je Sekunde, aus den Audio-Bloecken)
  esp_status   [device]          online (1/0)
  prediction   [device, model]   class, confidence, latency_ms, prep_ms, infer_ms, rms_db, p_<klasse>
  active_model                   model, available
  env          [source]          temperature, humidity, pressure  (SenseHat)
  model_eval   [model, snr]      accuracy, f1 (+ latency_ms, robustness bei snr=clean)
  learning_curve [model, n_clips] accuracy, acc_std, f1, acc_10db, acc_0db, n_train_windows, n_test, run
  audio_clip   [device, model, reason]  class, confidence, rms_db, bytes   (Metadaten des Ausschnitts)
  review       [device, model]   predicted, truth, correct   (Pruefergebnis, gleicher Zeitpunkt wie der Ausschnitt)
Eigener Bucket AUDIO_BUCKET (kurze Aufbewahrung):
  audio        [device]          data (FLAC, Base64), codec, sr, channels
prediction, audio_clip, audio und review tragen den Zeitpunkt der Vorhersage (ms) -> lassen sich zuordnen.
"""
import json
import logging
import threading
import time
from collections import defaultdict

from influxdb_client import BucketRetentionRules, InfluxDBClient, Point, WriteOptions, WritePrecision

from . import clipstore
from . import config as C
from . import mqtt_util, protocol

log = logging.getLogger("bridge")


class Bridge:
    def __init__(self):
        self.influx = InfluxDBClient(url=C.INFLUX_URL, token=C.INFLUX_TOKEN, org=C.INFLUX_ORG)
        self.write = self.influx.write_api(write_options=WriteOptions(batch_size=500, flush_interval=1000))
        self.stats = defaultdict(lambda: {"blocks": 0, "lost": 0, "bytes": 0, "last_seq": None})
        self.lock = threading.Lock()
        self.cl = mqtt_util.make_client("robustear-bridge", subscriptions=[
            (C.T_AUDIO, 0), (C.T_LEVEL, 0), (C.T_STATUS, 1), ("robustear/+/prediction", 0),
            (C.T_ML_ACTIVE, 1), (C.T_ML_EVAL, 1), (C.T_ML_LEARNING, 1), (C.T_ENV, 0),
            (C.T_CLIP_ALL, 1), (C.T_ML_REVIEW, 1),
        ], on_message=self.on_message)
        self.last_learning_run = None

    def put(self, p: Point, bucket=None):
        self.write.write(bucket=bucket or C.INFLUX_BUCKET, org=C.INFLUX_ORG, record=p)

    def ensure_audio_bucket(self):
        """Eigener Bucket fuer die Audio-Ausschnitte, damit sie nach AUDIO_RETENTION_DAYS
        automatisch geloescht werden (die Ergebnisse im Haupt-Bucket bleiben)."""
        if C.AUDIO_STORE == "off":
            return
        try:
            api = self.influx.buckets_api()
            if api.find_bucket_by_name(C.AUDIO_BUCKET) is None:
                api.create_bucket(bucket_name=C.AUDIO_BUCKET, org=C.INFLUX_ORG, retention_rules=BucketRetentionRules(
                    type="expire", every_seconds=C.AUDIO_RETENTION_DAYS * 86400))
                log.info("Bucket %s angelegt (Aufbewahrung %d Tage)", C.AUDIO_BUCKET, C.AUDIO_RETENTION_DAYS)
            else:
                log.info("Audio-Ausschnitte in Bucket %s", C.AUDIO_BUCKET)
        except Exception as e:  # noqa: BLE001
            log.error("Bucket %s konnte nicht angelegt werden (%s) - bitte in InfluxDB von Hand anlegen",
                      C.AUDIO_BUCKET, e)

    def on_message(self, client, userdata, msg):
        t = msg.topic
        try:
            if t.endswith("/audio"):
                return self.on_audio(t, msg.payload)
            if not (t in (C.T_ML_EVAL, C.T_ML_ACTIVE, C.T_ML_LEARNING, C.T_ENV, C.T_ML_REVIEW)
                    or t.endswith(("/level", "/status", "/prediction", "/clip"))):
                return
            data = json.loads(msg.payload.decode() or "null")
            if data is None:
                return
            if t == C.T_ML_EVAL:
                return self.on_eval(data)
            if t == C.T_ML_LEARNING:
                return self.on_learning(data)
            if t == C.T_ML_REVIEW:
                return self.put(Point("review").tag("device", data["device"]).tag("model", data["model"])
                                .field("predicted", data["predicted"]).field("truth", data["truth"])
                                .field("correct", int(data["correct"]))
                                .time(int(data["ts_ms"]) * 1_000_000, WritePrecision.NS))
            if t == C.T_ML_ACTIVE:
                return self.put(Point("active_model").field("model", data["model"])
                                .field("available", int(bool(data.get("available")))))
            if t == C.T_ENV:
                p = Point("env").tag("source", data.get("source", "sensehat"))
                for k in ("temperature", "humidity", "pressure", "cpu_temp"):
                    if data.get(k) is not None:
                        p.field(k, float(data[k]))
                return self.put(p)
            dev = protocol.device_from_topic(t)
            if t.endswith("/level"):
                p = Point("level").tag("device", dev)
                for k, v in data.items():
                    if isinstance(v, (int, float)):
                        p.field(k, float(v) if k.startswith(("rms", "peak")) else int(v))
                return self.put(p)
            if t.endswith("/status"):
                return self.put(Point("esp_status").tag("device", dev)
                                .field("online", int(data.get("state") == "online")))
            if t.endswith("/clip"):
                return self.on_clip(dev, data)
            if t.endswith("/prediction"):
                p = (Point("prediction").tag("device", dev).tag("model", data["model"])
                     .field("class", data["class"]).field("confidence", float(data["confidence"])))
                if "ts" in data:      # Zeitpunkt der Vorhersage (passt zum Audio-Ausschnitt)
                    p.time(clipstore.ns_of(float(data["ts"])), WritePrecision.NS)
                for k in ("latency_ms", "prep_ms", "infer_ms", "rms_db"):
                    if k in data:
                        p.field(k, float(data[k]))
                for lab, v in data.get("probs", {}).items():
                    p.field(f"p_{lab}", float(v))
                return self.put(p)
        except Exception as e:  # noqa: BLE001
            log.warning("Fehler bei %s: %s", t, e)

    def on_audio(self, topic, payload):
        dev = protocol.device_from_topic(topic)
        b = protocol.parse_audio(payload)
        with self.lock:
            s = self.stats[dev]
            if s["last_seq"] is not None:
                gap = (b.seq - s["last_seq"] - 1) & 0xFFFFFFFF
                if 0 < gap < 1000:
                    s["lost"] += gap
            s["last_seq"] = b.seq
            s["blocks"] += 1
            s["bytes"] += len(payload)

    def on_clip(self, dev, d):
        ns = clipstore.ns_of(float(d["ts"]))
        self.put(Point("audio").tag("device", dev).field("data", d["data"]).field("codec", d["codec"])
                 .field("sr", int(d["sr"])).field("channels", int(d["channels"]))
                 .time(ns, WritePrecision.NS), bucket=C.AUDIO_BUCKET)
        self.put(Point("audio_clip").tag("device", dev).tag("model", d["model"]).tag("reason", d["reason"])
                 .field("class", d["class"]).field("confidence", float(d["confidence"]))
                 .field("rms_db", float(d["rms_db"])).field("bytes", int(d["bytes"]))
                 .time(ns, WritePrecision.NS))

    def on_eval(self, results):
        for r in results:
            for snr, v in r["snr"].items():
                p = (Point("model_eval").tag("model", r["model"]).tag("snr", snr)
                     .field("accuracy", float(v["accuracy"])).field("f1", float(v["f1"])))
                if snr == "clean":
                    p.field("latency_ms", float(r["latency_ms"])).field("robustness", float(r["robustness"]))
                    p.field("n_test", int(r["n_test"]))
                self.put(p)
        log.info("Evaluationsergebnisse fuer %d Modelle gespeichert", len(results))

    def on_learning(self, rows):
        """Lernkurve: ein Punkt je (Modell, Aufnahmen/Klasse). Die retained Nachricht kommt bei
        jedem Neustart der Bridge erneut -> denselben Lauf nur einmal schreiben."""
        run = rows[0].get("run") if rows else None
        if run is None or run == self.last_learning_run:
            return
        self.last_learning_run = run
        for r in rows:
            p = (Point("learning_curve").tag("model", r["model"]).tag("n_clips", f"{int(r['n_clips']):03d}")
                 .field("accuracy", float(r["accuracy"])).field("acc_std", float(r["acc_std"]))
                 .field("f1", float(r["f1"])).field("acc_10db", float(r["acc_10db"]))
                 .field("acc_0db", float(r["acc_0db"])).field("n_train_windows", int(r["n_train_windows"]))
                 .field("n_test", int(r["n_test"])).field("run", str(run)))
            self.put(p)
        log.info("Lernkurve (%s) mit %d Punkten gespeichert", run, len(rows))

    def stats_loop(self):
        while True:
            time.sleep(1)
            with self.lock:
                for dev, s in self.stats.items():
                    self.put(Point("stream").tag("device", dev).field("blocks", s["blocks"])
                             .field("lost", s["lost"]).field("bytes", s["bytes"]))
                    s.update(blocks=0, lost=0, bytes=0)

    def run(self):
        while True:
            try:
                if self.influx.ping():
                    break
            except Exception:  # noqa: BLE001
                pass
            log.info("warte auf InfluxDB %s ...", C.INFLUX_URL)
            time.sleep(3)
        log.info("InfluxDB erreichbar (Bucket %s)", C.INFLUX_BUCKET)
        self.ensure_audio_bucket()
        mqtt_util.connect(self.cl)
        self.stats_loop()


def main():
    mqtt_util.setup_logging()
    Bridge().run()


if __name__ == "__main__":
    main()
