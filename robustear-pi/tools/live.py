#!/usr/bin/env python3
"""Live-Anzeige der Erkennung in der Konsole (Ctrl+C beendet)."""
import json
import subprocess

GRAU, GRUEN, GELB, ENDE = "\033[90m", "\033[92m", "\033[93m", "\033[0m"
p = subprocess.Popen(["docker", "exec", "mosquitto", "mosquitto_sub", "-t", "robustear/+/prediction"],
                     stdout=subprocess.PIPE, text=True)
try:
    for line in p.stdout:
        try:
            d = json.loads(line)
        except ValueError:
            continue
        modell, klasse, c = d["model"], d["class"], d["confidence"]
        farbe = GRAU if klasse == "hintergrund" else (GRUEN if c >= 0.8 else GELB)
        balken = "#" * round(c * 20)
        print(f"{farbe}{modell:7} {klasse:12} {c*100:4.0f}% {balken:20}  "
              f"{d['rms_db']:6.1f} dB  {d['latency_ms']:5.1f} ms{ENDE}", flush=True)
except KeyboardInterrupt:
    pass
finally:
    p.terminate()
