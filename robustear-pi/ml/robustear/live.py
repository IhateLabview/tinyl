"""Live-Erkennung (ML-Dienst).

- abonniert robustear/+/audio (Binaerbloecke vom ESP32) und haelt je Geraet einen Ringpuffer
- alle LIVE_HOP_S Sekunden: letztes 1-s-Fenster -> aktives Modell -> robustear/<id>/prediction
- aktives Modell kommt aus robustear/control/model (retained; gesetzt per Joystick,
  Grafana-Link oder HTTP); neu trainierte Modelle werden automatisch nachgeladen
- ausgewaehlte Fenster (erkannt / unsicher / laut) gehen als FLAC an die Bridge -> InfluxDB,
  damit man falsche Vorhersagen anhoeren und pruefen kann (siehe clipstore.py)
- kleine HTTP-API auf Port 8000:  /  (Auswahlseite)   /model/<name>   /status
                                  /clips (Ausschnitte anhoeren + pruefen)   /clip.wav   /review
"""
import json
import logging
import os
import threading
import time
from collections import deque
from datetime import datetime
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

from . import config as C
from . import clipstore, dsp, mqtt_util, protocol, runtime
from . import dataset as D

log = logging.getLogger("live")
SAFE = re.compile(r"[A-Za-z0-9_.-]{1,64}")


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
        self.floor_db = None            # Grundrauschen (fuer "laut")
        self.last_clip = 0.0
        self.clip_times = deque()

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
        """-> (Liste der Kanaele float32 16 kHz genau 1 s, int16-Fenster, Rate) oder None."""
        with self.lock:
            if self.buf is None or self.new_frames == 0:
                return None
            need = int(np.ceil(self.sr * C.WIN_S))
            if len(self.buf) < need:
                return None
            w = self.buf[-need:].copy()
            sr = self.sr
            self.new_frames = 0
        chans = [dsp.fix_length(dsp.resample(dsp.to_float(w[:, c]), sr)) for c in range(w.shape[1])]
        return chans, w, sr

    def clip_reason(self, cls, conf, rms_db, now):
        """Soll dieses Fenster gespeichert werden? -> Grund oder None"""
        loud = self.floor_db is not None and rms_db > self.floor_db + C.AUDIO_LOUD_DB
        # Grundrauschen: faellt sofort, steigt langsam (0.05 dB je Fenster)
        self.floor_db = rms_db if self.floor_db is None else min(rms_db, self.floor_db + 0.05)
        if C.AUDIO_STORE == "off":
            return None
        if C.AUDIO_STORE == "all":
            reason = "alle"
        elif cls != C.BACKGROUND_CLASS:
            reason = "erkannt"
        elif conf < C.CONF_THRESHOLD:
            reason = "unsicher"
        elif loud:
            reason = "laut"          # laut, aber als Hintergrund erkannt -> evtl. verpasst
        else:
            return None
        while self.clip_times and now - self.clip_times[0] > 60:
            self.clip_times.popleft()
        if now - self.last_clip < C.AUDIO_MIN_GAP_S or len(self.clip_times) >= C.AUDIO_MAX_PER_MIN:
            return None
        self.last_clip = now
        self.clip_times.append(now)
        return reason


class LiveService:
    def __init__(self):
        self.streams = {}
        self.streams_lock = threading.Lock()
        self.active = C.DEFAULT_MODEL
        self.models = {}          # name -> runtime.Model
        self.last_scan = 0.0
        self.last_pred = {}
        self._reader = None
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
            got = st.take_window()
            if got is None:
                continue
            chans, pcm, sr = got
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
                "ts": round(time.time(), 3),
            }
            self.last_pred[st.dev] = msg
            self.cl.publish(C.T_PREDICTION.format(dev=st.dev), json.dumps(msg), qos=0)
            reason = st.clip_reason(msg["class"], msg["confidence"], msg["rms_db"], msg["ts"])
            if reason:
                blob = clipstore.pack(pcm, sr, keep_channels=use)
                if blob:
                    blob.update({k: msg[k] for k in ("model", "class", "confidence", "rms_db", "ts")},
                                reason=reason)
                    self.cl.publish(C.T_CLIP.format(dev=st.dev), json.dumps(blob), qos=1)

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

    # ------------------------------------------------------------ Ausschnitte pruefen
    @property
    def reader(self):
        if self._reader is None:
            self._reader = clipstore.Reader()
        return self._reader

    def labels(self):
        for name in [self.active] + sorted(self.models):
            if name in self.models:
                return list(self.models[name].labels)
        return []

    def review(self, dev, t_ms, truth, save):
        if not SAFE.fullmatch(dev) or truth not in self.labels():
            raise ValueError("ungueltiges Geraet oder Klasse")
        meta = self.reader.clips(t_ms, t_ms, dev)
        if not meta:
            raise LookupError("Ausschnitt nicht gefunden")
        m = meta[0]
        self.cl.publish(C.T_ML_REVIEW, json.dumps({
            "device": dev, "model": m["model"], "ts_ms": t_ms, "predicted": m["class"], "truth": truth,
            "correct": int(m["class"] == truth)}), qos=1)
        saved = None
        if save:
            got = self.reader.audio(dev, t_ms)
            if got is None:
                raise LookupError("Audio nicht mehr vorhanden (Aufbewahrungsfrist abgelaufen?)")
            pcm, sr = got
            stamp = datetime.fromtimestamp(t_ms / 1000).strftime("%Y%m%d_%H%M%S") + f"_{t_ms % 1000:03d}"
            rel = f"raw/{truth}/live_{truth}_{stamp}{D.DEVICE_SEP}{dev}.wav"
            D.write_wav(os.path.join(C.DATA_DIR, rel), sr, pcm)
            saved = rel
            log.info("Ausschnitt als Trainingsaufnahme gespeichert: %s", rel)
        return {"ok": True, "correct": m["class"] == truth, "saved": saved}

    def clips_page(self, qs):
        dev = qs.get("dev", "")
        if dev and not SAFE.fullmatch(dev):
            dev = ""
        reason = qs.get("reason", "")
        now = int(time.time() * 1000)
        if qs.get("t"):
            t = int(float(qs["t"]))
            span = int(float(qs.get("span", 5)) * 1000)
            start, stop = t - span, t + span
        else:
            stop = int(float(qs.get("to", now)))
            start = int(float(qs.get("from", stop - 3600_000)))
        rows = self.reader.clips(start, stop, dev or None, reason or None)
        labels = self.labels()
        focus = int(float(qs["t"])) if qs.get("t") else None
        if focus is not None and rows:
            nearest = min(rows, key=lambda r: abs(r["t_ms"] - focus))["t_ms"]
        else:
            nearest = None
        items = []
        for r in rows:
            truth = r.get("truth")
            st = ("" if truth is None else
                  f'<span class="ok">geprueft: richtig</span>' if truth == r["class"] else
                  f'<span class="bad">geprueft: falsch, war {truth}</span>')
            btns = "".join(
                f'<button onclick="rv(this,\'{r["device"]}\',{r["t_ms"]},\'{lab}\')" '
                f'class="{"yes" if lab == r["class"] else ""}">'
                f'{"richtig (" + lab + ")" if lab == r["class"] else "war: " + lab}</button>' for lab in labels)
            items.append(f"""<div class="clip{' focus' if r['t_ms'] == nearest else ''}" id="c{r['t_ms']}">
<div class="hd"><b class="t" data-ms="{r['t_ms']}"></b> &middot; {r['device']} &middot; Modell {r['model']}
 &middot; erkannt <b>{r['class']}</b> ({float(r.get('confidence', 0)) * 100:.0f} %)
 &middot; {float(r.get('rms_db', 0)):.0f} dBFS &middot; Grund: {r['reason']} <span class="st">{st}</span></div>
<canvas width="600" height="70" data-src="/clip.wav?dev={r['device']}&t={r['t_ms']}"></canvas>
<audio controls preload="none" src="/clip.wav?dev={r['device']}&t={r['t_ms']}"></audio>
<div class="bt">{btns}</div></div>""")
        opts = "".join(f'<option{" selected" if reason == o else ""}>{o}</option>'
                       for o in ("", "erkannt", "unsicher", "laut", "alle"))
        return f"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>RobustEar - Ausschnitte pruefen</title>
<style>body{{font-family:sans-serif;margin:1.5em;max-width:1000px}}.clip{{border:1px solid #ccc;border-radius:8px;
padding:.6em;margin:.6em 0}}.focus{{border:3px solid #2a7}}canvas{{display:block;width:100%;height:70px;background:#f6f6f6;
margin:.3em 0}}audio{{width:100%}}button{{margin:.2em;padding:.4em .8em;border-radius:6px;border:1px solid #888;
background:#fff;cursor:pointer}}button.yes{{background:#2a7;color:#fff;border-color:#2a7}}.ok{{color:#2a7;font-weight:bold}}
.bad{{color:#c22;font-weight:bold}}</style>
<h2>Gespeicherte Audio-Ausschnitte</h2>
<form>Geraet <input name=dev value="{dev}" size=14> Grund <select name=reason>{opts}</select>
<input type=hidden name=from value="{start}"><input type=hidden name=to value="{stop}">
<button>filtern</button> &middot; <a href="/clips">letzte Stunde</a> &middot; <a href="/">Modellwahl</a></form>
<p><span class="t" data-ms="{start}"></span> bis <span class="t" data-ms="{stop}"></span>: {len(rows)} Ausschnitte.
<label><input type=checkbox id=save> beim Pruefen auch als Trainingsaufnahme speichern (data/raw/&lt;klasse&gt;)</label></p>
{''.join(items) or '<p>Keine Ausschnitte in diesem Zeitraum.</p>'}
<script>
document.querySelectorAll('.t').forEach(e=>e.textContent=new Date(+e.dataset.ms).toLocaleString());
function rv(b,dev,t,truth){{const s=document.getElementById('save').checked?1:0;
 fetch(`/review?dev=${{dev}}&t=${{t}}&truth=${{truth}}&save=${{s}}`).then(r=>r.json()).then(j=>{{
  const el=document.querySelector('#c'+t+' .st');
  if(!j.ok){{el.innerHTML='<span class=bad>'+j.error+'</span>';return}}
  el.innerHTML=(j.correct?'<span class=ok>geprueft: richtig</span>':'<span class=bad>geprueft: falsch, war '+truth+'</span>')
   +(j.saved?' &middot; gespeichert: '+j.saved:'');}})}}
const io=new IntersectionObserver(es=>es.forEach(e=>{{if(!e.isIntersecting)return;io.unobserve(e.target);draw(e.target)}}));
document.querySelectorAll('canvas').forEach(c=>io.observe(c));
function draw(c){{fetch(c.dataset.src).then(r=>r.arrayBuffer()).then(b=>{{const v=new DataView(b);
 const ch=v.getUint16(22,true),n=(b.byteLength-44)/2/ch,g=c.getContext('2d'),W=c.width,H=c.height;
 const col=['#1f77b4','#ff7f0e'];for(let k=0;k<ch;k++){{g.strokeStyle=col[k%2];g.beginPath();
 for(let x=0;x<W;x++){{let lo=0,hi=0;const a=Math.floor(x*n/W),e=Math.floor((x+1)*n/W);
  for(let i=a;i<e;i++){{const s=v.getInt16(44+2*(i*ch+k),true)/32768;if(s<lo)lo=s;if(s>hi)hi=s}}
  g.moveTo(x,H/2-hi*H/2);g.lineTo(x,H/2-lo*H/2)}}g.stroke()}}}}).catch(()=>{{const g=c.getContext('2d');
 g.fillText('Audio nicht mehr vorhanden (Aufbewahrungsfrist abgelaufen)',10,40)}})}}
const f=document.querySelector('.focus');if(f)f.scrollIntoView({{block:'center'}});
</script>"""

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

            def _bytes(self, data, ctype):
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                parts = [p for p in self.path.split("?")[0].split("/") if p]
                qs = {k: v[-1] for k, v in parse_qs(urlparse(self.path).query).items()}
                try:
                    if parts == ["clips"]:
                        return self._send(200, svc.clips_page(qs))
                    if parts == ["clip.wav"]:
                        got = svc.reader.audio(qs.get("dev", ""), int(float(qs.get("t", 0))))
                        if got is None:
                            return self._send(404, "Audio nicht (mehr) vorhanden", "text/plain; charset=utf-8")
                        return self._bytes(clipstore.to_wav(*got), "audio/wav")
                    if parts == ["review"]:
                        try:
                            res = svc.review(qs.get("dev", ""), int(float(qs.get("t", 0))), qs.get("truth", ""),
                                             qs.get("save") == "1")
                        except (ValueError, LookupError) as e:
                            res = {"ok": False, "error": str(e)}
                        return self._send(200, json.dumps(res), "application/json")
                except Exception as e:  # noqa: BLE001  (z.B. InfluxDB nicht erreichbar)
                    log.exception("HTTP %s", self.path)
                    return self._send(500, f"Fehler: {e}", "text/plain; charset=utf-8")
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
                self._send(200, f"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><meta http-equiv=refresh content=2>
<title>RobustEar</title><style>body{{font-family:sans-serif;margin:2em}}
.b{{display:inline-block;padding:.8em 1.2em;margin:.3em;border:2px solid #888;border-radius:8px;
text-decoration:none;color:#222}}.on{{background:#2a7;color:#fff;border-color:#2a7}}.na{{opacity:.4}}</style>
<h2>RobustEar - aktives Modell</h2>{rows}{cur}<p><small>ausgegraut = noch nicht trainiert</small></p>
<p><a href="/clips">Gespeicherte Audio-Ausschnitte anhoeren und pruefen</a></p>""")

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
