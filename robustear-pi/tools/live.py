#!/usr/bin/env python3
"""Live-Anzeige der Erkennung in der Konsole (Ctrl+C beendet).

    python3 tools/live.py                 # alle ESP32
    python3 tools/live.py esp32s3-01      # nur dieses Geraet
    python3 tools/live.py --alle          # auch jede 'hintergrund'-Zeile zeigen (sonst nur Wechsel)
"""
import json
import subprocess
import sys

GRAU, GRUEN, GELB, ENDE = "\033[90m", "\033[92m", "\033[93m", "\033[0m"
args = [x for x in sys.argv[1:] if not x.startswith("--")]
alle = "--alle" in sys.argv
geraet = args[0] if args else "+"

p = subprocess.Popen(["docker", "exec", "mosquitto", "mosquitto_sub", "-v", "-t", f"robustear/{geraet}/prediction"],
                     stdout=subprocess.PIPE, text=True)
letzte = {}
print(f"Warte auf Erkennungen von {'allen Geraeten' if geraet == '+' else geraet} ... (Ctrl+C beendet)")
print(f"{'Geraet':<12} {'Modell':<7} {'Klasse':<12} {'Konf.':>5}  {'':20}  {'Pegel':>8}  {'Latenz':>8}")
try:
    for line in p.stdout:
        topic, _, payload = line.partition(" ")
        try:
            d = json.loads(payload)
        except ValueError:
            continue
        dev = topic.split("/")[1]
        modell, klasse, c = d["model"], d["class"], d["confidence"]
        # Hintergrund nur anzeigen, wenn er neu beginnt - sonst rollt die Stille alles weg
        if klasse == "hintergrund" and letzte.get(dev) == "hintergrund" and not alle:
            continue
        letzte[dev] = klasse
        farbe = GRAU if klasse == "hintergrund" else (GRUEN if c >= 0.8 else GELB)
        balken = "#" * round(c * 20)
        print(f"{farbe}{dev:<12} {modell:<7} {klasse:<12} {c*100:4.0f}% {balken:20}  "
              f"{d['rms_db']:6.1f} dB  {d['latency_ms']:5.1f} ms{ENDE}", flush=True)
except KeyboardInterrupt:
    pass
finally:
    p.terminate()
