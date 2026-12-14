"""Trainingsdaten aufnehmen (direkt vom ESP32-Stream, beide Mikrofone als Stereo-WAV).

    python -m robustear.record --label klatschen --count 30
    python -m robustear.record --label hintergrund --count 30 --no-countdown
    python -m robustear.record --noise --count 10 --seconds 10      # Stoergeraeusche fuer Robustheitstest

Ablauf je Aufnahme: --seconds Sekunden aufnehmen (LED-Matrix rot), dann --pause
Sekunden Pause (Standard 0.5 s). Optional vorher ein Countdown (--countdown 3 = 3-2-1).
Gespeichert wird ROH (inkl. DC-Offset) als
data/raw/<label>/<label>_<zeit>_<nr>.wav bzw. data/noise/noise_<zeit>_<nr>.wav

Mehrere ESP32 (verschiedene Geraete-IDs) werden automatisch GLEICHZEITIG aufgenommen,
eine Datei pro Geraet: <label>_<zeit>_<nr>__<geraet>.wav. Dateien desselben Moments
landen beim Training immer zusammen in train ODER test (kein Datenleck).
Nur ein Geraet: --device esp32s3-01
"""
import argparse
import json
import os
import queue
import time

import numpy as np

from . import config as C
from . import dataset, mqtt_util, protocol


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", help="Klassenname (Ordnername), z.B. klatschen")
    ap.add_argument("--noise", action="store_true", help="Stoergeraeusch-Aufnahme nach data/noise/")
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--seconds", type=float, default=1.5)
    ap.add_argument("--pause", type=float, default=0.5, help="Pause zwischen Aufnahmen in s (Standard 0.5)")
    ap.add_argument("--countdown", type=int, default=0,
                    help="Countdown vor jeder Aufnahme, z.B. 3 fuer 3-2-1 (Standard: keiner)")
    ap.add_argument("--countdown-step", type=float, default=0.6, help="Sekunden pro Countdown-Schritt")
    ap.add_argument("--no-countdown", action="store_true", help="(alt) gleich wie ohne --countdown")
    ap.add_argument("--device", default="+",
                    help="ESP-ID; Standard '+' = ALLE aktiven ESP32 gleichzeitig (eine Datei pro Geraet)")
    ap.add_argument("--discover", type=float, default=1.5, help="Sekunden zum Einsammeln der Geraete beim Start")
    ap.add_argument("--data", default=C.DATA_DIR)
    a = ap.parse_args()
    if not a.noise and not a.label:
        ap.error("--label oder --noise angeben")
    label = "noise" if a.noise else a.label.strip().lower().replace(" ", "_")
    outdir = os.path.join(a.data, "noise" if a.noise else os.path.join("raw", label))

    q = queue.Queue()

    def on_msg(client, userdata, msg):
        q.put((msg.topic, msg.payload))

    cl = mqtt_util.make_client(f"robustear-rec-{os.getpid()}",
                               subscriptions=[(f"robustear/{a.device}/audio", 0)], on_message=on_msg)
    mqtt_util.connect(cl, retries=3)

    def display(state, n=None):
        cl.publish(C.T_DISPLAY, json.dumps({"mode": "record", "state": state, "n": n, "label": label}))

    def next_block(timeout=3.0):
        topic, payload = q.get(timeout=timeout)
        return protocol.device_from_topic(topic), protocol.parse_audio(payload)

    print("Warte auf Audio vom ESP32 ...")
    devs, sr = {}, None
    t0 = time.time()
    try:
        while time.time() - t0 < a.discover:          # alle aktiven Geraete einsammeln
            d, b = next_block(10 if not devs else max(0.1, a.discover - (time.time() - t0)))
            if d not in devs:
                devs[d] = b
                print(f"Geraet '{d}': {b.sample_rate} Hz, {b.channels} Kanaele, {b.frames} Frames/Block")
    except queue.Empty:
        if not devs:
            raise SystemExit("Kein Audio empfangen. Laeuft der ESP32 und ist MQTT_HOST korrekt?")
    rates = {b.sample_rate for b in devs.values()}
    if len(rates) > 1:
        raise SystemExit(f"Geraete senden mit verschiedenen Abtastraten {rates} - bitte angleichen.")
    sr = rates.pop()
    names = sorted(devs)
    multi = len(names) > 1
    os.makedirs(outdir, exist_ok=True)
    existing = len([f for f in os.listdir(outdir) if f.endswith(".wav")])
    print(f"Nehme auf von: {', '.join(names)}" + ("  (eine Datei pro Geraet, gleichzeitig)" if multi else ""))
    print(f"Ziel: {outdir}  (bereits {existing} Dateien)\n")

    try:
        for i in range(a.count):
            if a.countdown and not a.no_countdown:
                for n in range(a.countdown, 0, -1):
                    display("countdown", n)
                    print(f"\r[{i+1}/{a.count}] {label}: {n} ...   ", end="", flush=True)
                    time.sleep(a.countdown_step)
            display("rec")
            print(f"\r[{i+1}/{a.count}] {label}: >>> JETZT <<<   ", end="", flush=True)
            while not q.empty():               # alte Bloecke verwerfen
                q.get_nowait()
            need = int(a.seconds * sr)
            st = {d: {"parts": [], "got": 0, "last": None, "lost": 0} for d in names}
            while any(s["got"] < need for s in st.values()):
                try:
                    d, blk = next_block()
                except queue.Empty:
                    missing = [d for d in names if st[d]["got"] < need]
                    raise SystemExit(f"\nAudio-Stream abgebrochen (3 s nichts von {', '.join(missing)}) "
                                     "- WLAN/ESP32 pruefen.")
                s = st.get(d)
                if s is None or s["got"] >= need:
                    continue
                if s["last"] is not None and (blk.seq - s["last"] - 1) & 0xFFFFFFFF:
                    gap = (blk.seq - s["last"] - 1) & 0xFFFFFFFF
                    if gap < 1000:
                        s["lost"] += gap
                        s["parts"].append(np.repeat(blk.pcm[:1], gap * blk.frames, axis=0))
                        s["got"] += gap * blk.frames
                s["last"] = blk.seq
                s["parts"].append(blk.pcm)
                s["got"] += blk.frames
            display("idle")
            stamp = time.strftime('%Y%m%d_%H%M%S')
            info = []
            for d in names:
                pcm = np.concatenate(st[d]["parts"])[:need]
                suffix = f"{dataset.DEVICE_SEP}{d}" if multi else ""
                fn = os.path.join(outdir, f"{label}_{stamp}_{i:03d}{suffix}.wav")
                dataset.write_wav(fn, sr, pcm)
                lvl = 20 * np.log10(np.std(pcm.astype(np.float32), axis=0) / 32768 + 1e-9)
                warn = f" ACHTUNG {st[d]['lost']} Bloecke verloren" if st[d]["lost"] else ""
                tag = f"{d}: " if multi else ""
                info.append(f"{tag}L {lvl[0]:.0f} / R {lvl[-1]:.0f} dBFS{warn}")
            print(f"\r[{i+1}/{a.count}] {label}: gespeichert  (" + " | ".join(info) + ")")
            time.sleep(a.pause)
    except KeyboardInterrupt:
        print("\nabgebrochen")
    finally:
        display("idle")
        cl.loop_stop()
    total = len([f for f in os.listdir(outdir) if f.endswith(".wav")])
    print(f"\n{outdir}: jetzt {total} Aufnahmen")


if __name__ == "__main__":
    main()
