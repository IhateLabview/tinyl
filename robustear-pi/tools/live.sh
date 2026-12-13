#!/bin/sh
# Live-Anzeige der Erkennung in der Konsole (Ctrl+C beendet)
docker exec mosquitto mosquitto_sub -t 'robustear/+/prediction' | python3 -u -c '
import sys, json
for line in sys.stdin:
    try:
        d = json.loads(line)
    except ValueError:
        continue
    c = d["confidence"]
    bar = "#" * round(c * 20)
    farbe = "\033[90m" if d["class"] == "hintergrund" else ("\033[92m" if c >= 0.8 else "\033[93m")
    print(f"{farbe}{d[\"model\"]:7} {d[\"class\"]:12} {c*100:4.0f}% {bar:20}  {d[\"rms_db\"]:6.1f} dB  {d[\"latency_ms\"]:5.1f} ms\033[0m")
'
