"""Trainingsdaten aufnehmen (direkt vom ESP32-Stream, beide Mikrofone als Stereo-WAV).

    python -m robustear.record --label klatschen --count 30
    python -m robustear.record --label hintergrund --count 30 --no-countdown
    python -m robustear.record --noise --count 10 --seconds 10      # Stoergeraeusche fuer Robustheitstest

Ablauf je Aufnahme: Countdown 3-2-1 (auch auf der SenseHat-LED-Matrix), dann
--seconds Sekunden aufnehmen. Gespeichert wird ROH (inkl. DC-Offset) als
data/raw/<label>/<label>_<zeit>.wav bzw. data/noise/noise_<zeit>.wav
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
    ap.add_argument("--pause", type=float, default=1.0, help="Pause zwischen Aufnahmen")
    ap.add_argument("--no-countdown", action="store_true")
    ap.add_argument("--device", default="+", help="ESP-ID (Standard: erstes Geraet)")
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
    try:
        dev, b = next_block(10)
    except queue.Empty:
        raise SystemExit("Kein Audio empfangen. Laeuft der ESP32 und ist MQTT_HOST korrekt?")
    print(f"Geraet '{dev}': {b.sample_rate} Hz, {b.channels} Kanaele, {b.frames} Frames/Block")
    sr = b.sample_rate
    os.makedirs(outdir, exist_ok=True)
    existing = len([f for f in os.listdir(outdir) if f.endswith(".wav")])
    print(f"Ziel: {outdir}  (bereits {existing} Aufnahmen)\n")

    try:
        for i in range(a.count):
            if not a.no_countdown:
                for n in (3, 2, 1):
                    display("countdown", n)
                    print(f"\r[{i+1}/{a.count}] {label}: {n} ...   ", end="", flush=True)
                    time.sleep(0.6)
            display("rec")
            print(f"\r[{i+1}/{a.count}] {label}: >>> JETZT <<<   ", end="", flush=True)
            while not q.empty():               # alte Bloecke verwerfen
                q.get_nowait()
            need = int(a.seconds * sr)
            parts, got, last_seq, lost = [], 0, None, 0
            while got < need:
                try:
                    d, blk = next_block()
                except queue.Empty:
                    raise SystemExit("\nAudio-Stream abgebrochen (3 s nichts empfangen) - WLAN/ESP32 pruefen.")
                if d != dev:
                    continue
                if last_seq is not None and (blk.seq - last_seq - 1) & 0xFFFFFFFF:
                    gap = (blk.seq - last_seq - 1) & 0xFFFFFFFF
                    lost += gap
                    parts.append(np.repeat(blk.pcm[:1], gap * blk.frames, axis=0))
                    got += gap * blk.frames
                last_seq = blk.seq
                parts.append(blk.pcm)
                got += blk.frames
            pcm = np.concatenate(parts)[:need]
            display("idle")
            fn = os.path.join(outdir, f"{label}_{time.strftime('%Y%m%d_%H%M%S')}_{i:03d}.wav")
            dataset.write_wav(fn, sr, pcm)
            lvl = 20 * np.log10(np.std(pcm.astype(np.float32), axis=0) / 32768 + 1e-9)
            warn = f"  ACHTUNG {lost} Bloecke verloren" if lost else ""
            print(f"\r[{i+1}/{a.count}] {label}: gespeichert  (Pegel L {lvl[0]:.0f} / R {lvl[-1]:.0f} dBFS){warn}")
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
