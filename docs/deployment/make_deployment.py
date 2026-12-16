"""Erzeugt das UML-Deployment-Diagramm docs/deployment/RobustEar_Deployment.svg
    python docs/deployment/make_deployment.py
"""
import os
from xml.sax.saxutils import escape

W, H = 1420, 900
D = 12                                   # Tiefe der 3D-Knoten
out = []

C_NODE, C_DOCKER, C_CONT, C_ART, C_NEW = "#eef3fb", "#f4fbf4", "#ffffff", "#fffbe8", "#e8f6ee"
LINE = "#333"


def text(x, y, s, size=12, weight="normal", anchor="start", color="#111", italic=False):
    st = ' font-style="italic"' if italic else ""
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" '
               f'fill="{color}"{st}>{escape(s)}</text>')


def lines(x, y, rows, size=11, gap=15, anchor="start"):
    for i, r in enumerate(rows):
        bold = r.startswith("**")
        r = r.strip("*")
        text(x, y + i * gap, r, size=size, weight="bold" if bold else "normal", anchor=anchor)


def node(x, y, w, h, stereo, name, fill=C_NODE):
    """UML-Knoten (3D-Quader)."""
    out.append(f'<polygon points="{x},{y} {x+D},{y-D} {x+w+D},{y-D} {x+w},{y}" fill="#d9e3f3" stroke="{LINE}"/>')
    out.append(f'<polygon points="{x+w},{y} {x+w+D},{y-D} {x+w+D},{y+h-D} {x+w},{y+h}" fill="#c4d2ea" stroke="{LINE}"/>')
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{LINE}"/>')
    text(x + 8, y + 16, f"«{stereo}»", 11, italic=True, color="#444")
    text(x + 8, y + 32, name, 13, "bold")


def box(x, y, w, h, stereo, name, rows=(), fill=C_CONT, dashed=False, icon=True):
    """Container / Artefakt."""
    dash = ' stroke-dasharray="6,4"' if dashed else ""
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{fill}" stroke="{LINE}"{dash}/>')
    if icon:   # Artefakt-Symbol (Blatt mit Eselsohr)
        ix, iy = x + w - 18, y + 6
        out.append(f'<path d="M{ix},{iy} h8 l4,4 v10 h-12 z M{ix+8},{iy} v4 h4" fill="#fff" stroke="#555"/>')
    text(x + 6, y + 14, f"«{stereo}»", 10, italic=True, color="#555")
    text(x + 6, y + 29, name, 12, "bold")
    lines(x + 6, y + 45, rows, size=10.5, gap=14)


def path(pts, label=None, lx=None, ly=None, arrow="end", dashed=False, anchor="middle", size=10.5):
    d = " ".join(f"{'M' if i == 0 else 'L'}{px},{py}" for i, (px, py) in enumerate(pts))
    m = ""
    if arrow in ("end", "both"):
        m += ' marker-end="url(#a)"'
    if arrow in ("start", "both"):
        m += ' marker-start="url(#as)"'
    dash = ' stroke-dasharray="5,4"' if dashed else ""
    out.append(f'<path d="{d}" fill="none" stroke="{LINE}" stroke-width="1.4"{dash}{m}/>')
    if label:
        for i, part in enumerate(label.split("\n")):
            out.append(f'<text x="{lx}" y="{ly + i * 13}" font-size="{size}" text-anchor="{anchor}" fill="#0b4f9c" '
                       f'paint-order="stroke" stroke="#fff" stroke-width="3">{escape(part)}</text>')


# ------------------------------------------------------------------ Kopf
text(30, 34, "RobustEar – UML-Deployment-Diagramm", 20, "bold")
text(30, 54, "Stand 16.12.2026 · Repository IhateLabview/tinyl · Pi-App: robustear-pi/", 12, color="#555")

# ------------------------------------------------------------------ Hardware links
node(30, 150, 290, 240, "device", "ESP32-S3 (XIAO)  × 2")
lines(38, 200, ["esp32s3-01, esp32s3-02 (menuconfig)"], size=11)
box(42, 212, 262, 166, "artifact", "Firmware  main/main.c", [
    "ESP-IDF 6.0, C",
    "I2S 16 kHz, 24 → 16 Bit, L = Mikrofon",
    "+18 dB digital (GAIN_SHIFT 13)",
    "Blöcke à 1024 Frames, Header REA1",
    "publiziert robustear/<id>/",
    "   audio · level (4 Hz) · status (LWT)",
    "keine Filterung auf dem ESP32",
], fill=C_ART)
node(30, 480, 290, 92, "device", "INMP441  × 2  (1 pro ESP32)")
lines(38, 530, ["L/R = GND → linker Kanal", "rechter Kanal frei (wird als 0 gesendet", "und automatisch übersprungen)"], size=10.5, gap=14)
path([(175, 480), (175, 390)], arrow="end")
path([], "I2S  (1 : 1)", 185, 428, anchor="start")
path([], "BCLK 3 · WS 5 · SD 4", 185, 442, anchor="start", size=10)

# ------------------------------------------------------------------ Raspberry Pi
node(370, 66, 770, 794, "device", "Raspberry Pi  (192.168.1.55, Raspberry Pi OS)")
out.append(f'<rect x="390" y="104" width="730" height="526" rx="6" fill="{C_DOCKER}" stroke="{LINE}" stroke-dasharray="8,4"/>')
text(398, 121, "«executionEnvironment»  Docker Engine", 11, italic=True, color="#444")
for i, t in enumerate(["mosquitto, influxdb, grafana:", "  bestehender Stack des Pi", "robustear-*, trainer, record:",
                       "  docker-compose.pi.yml", "  (Projekt robustear-app)"]):
    text(905, 520 + i * 15, t, 10.5, color="#555")

box(410, 150, 210, 100, "container", "mosquitto", ["Eclipse Mosquitto (MQTT-Broker)", "Port 1883", "Topics robustear/#"])
box(660, 150, 200, 100, "container", "robustear-bridge2", ["bridge.py", "MQTT → InfluxDB", "legt Audio-Bucket an"])
box(900, 150, 200, 100, "container", "influxdb  2.9", ["Port 8086, Org meine_org",
    "robustear_ml (30 Tage):", "  Live-Ergebnisse, Eval, Reviews",
    ], fill=C_CONT)
text(906, 243, "robustear_ml_audio (7 T): FLAC", 10.5, "bold", color="#1a7f45")

box(410, 290, 210, 180, "container", "robustear-ml", [
    "live.py: Ringpuffer je ESP32,",
    "  Filter (dsp.py) + LiteRT-Inferenz",
    "  alle 250 ms → prediction",
    "clipstore.py: auffällige Fenster",
    "  als FLAC → robustear/<id>/clip",
    "models/*.tflite (raw, light,",
    "  strong, transfer)",
    "HTTP :8000  /model  /clips  /review",
], fill=C_NEW)
box(660, 290, 200, 100, "container", "robustear-sensehat", ["sensehat.py", "LED: Klasse + Modell", "Joystick → control/model", "Sensoren → pi/env"])
box(900, 290, 200, 100, "container", "grafana", ["Port 3000", "Dashboard robustear.json", "Live-Block je ESP32 ($device)"])

box(410, 510, 210, 104, "container", "trainer  (Profil train)", [
    "Image robustear/trainer (TF 2.20)",
    "train · train_transfer (YAMNet)",
    "evaluate: Modellvergleich",
    "→ MQTT ml/eval",
], dashed=True)
box(660, 510, 200, 104, "container", "record  (bei Bedarf)", [
    "Image robustear/app",
    "record.py: abonniert audio,",
    "schreibt 1.5-s-Clips je Label",
    "(--device + = alle ESP32)",
], dashed=True)

box(410, 660, 450, 92, "artifact", "Dateisystem  ~/Downloads/robustear-pi  (Volumes)", [
    "data/raw/<klasse>/*.wav  – Trainingsdaten (WAV, 16 kHz, Mikrofon links) + data/split.json",
    "models/*.tflite + *.json  ·  results/ (eval.md)",
], fill=C_ART)
node(900, 676, 215, 116, "device", "Sense HAT")
lines(908, 728, ["LED-Matrix 8×8", "Joystick (Modellwahl)", "Temperatur · Feuchte · Druck"], size=11)

# ------------------------------------------------------------------ Clients rechts
node(1180, 70, 210, 104, "device", "PC (Windows, optional)")
box(1190, 110, 190, 56, "artifact", "robustear_pc.py", ["monitor · geraete · analyze"], fill=C_ART, icon=False)
node(1180, 290, 210, 170, "device", "Browser (Benutzer)")
lines(1188, 342, ["Grafana-Dashboard", "  Klasse, Konfidenz, Pegel,", "  Testergebnis aktives Modell", "Prüfseite /clips:", "  anhören, richtig/falsch,", "  als Trainingsclip speichern", "Modellwahl /model/<name>"], size=10.5, gap=14)

# ------------------------------------------------------------------ Kommunikationspfade
path([(332, 200), (410, 200)], "MQTT", 371, 193)
path([], "WLAN, QoS 1", 371, 222, size=10)
path([(620, 200), (660, 200)], arrow="both")
path([(860, 200), (900, 200)], "write", 880, 193, size=10)
path([(515, 250), (515, 290)], arrow="both")
path([], "audio ↓   prediction, clip ↑", 418, 278, anchor="start", size=10)
path([(600, 290), (600, 270), (950, 270), (950, 250)], "Flux: Ausschnitte lesen", 760, 266)
path([(620, 238), (680, 290)], arrow="both")
path([(1000, 290), (1000, 250)], "Flux", 1018, 276, size=10)
path([(860, 340), (878, 340), (878, 740), (900, 740)], arrow="both")
path([], "I2C / GPIO", 884, 656, anchor="start", size=10)
path([(1180, 340), (1100, 340)], "HTTP :3000", 1140, 332, size=10)
path([(1180, 440), (620, 440)], "HTTP :8000  (/clips, /model)", 940, 434)
path([(1180, 140), (1150, 140), (1150, 136), (515, 136), (515, 150)], "MQTT (audio, prediction)", 860, 131, arrow="end")
path([(470, 614), (470, 660)], arrow="both")
path([], "Volume", 476, 641, anchor="start", size=10)
path([(760, 614), (760, 660)], arrow="end")
path([(410, 400), (400, 400), (400, 706), (410, 706)], arrow="both")

# ------------------------------------------------------------------ Legende
lx, ly = 30, 600
out.append(f'<rect x="{lx}" y="{ly}" width="315" height="260" rx="4" fill="#fafafa" stroke="#999"/>')
text(lx + 10, ly + 20, "Legende", 12, "bold")
out.append(f'<rect x="{lx+12}" y="{ly+32}" width="22" height="14" fill="{C_NODE}" stroke="{LINE}"/>')
text(lx + 42, ly + 44, "«device» Knoten (Hardware)", 10.5)
out.append(f'<rect x="{lx+12}" y="{ly+54}" width="22" height="14" fill="{C_DOCKER}" stroke="{LINE}" stroke-dasharray="4,2"/>')
text(lx + 42, ly + 66, "«executionEnvironment» Docker", 10.5)
out.append(f'<rect x="{lx+12}" y="{ly+76}" width="22" height="14" fill="{C_CONT}" stroke="{LINE}"/>')
text(lx + 42, ly + 88, "«container» dauerhaft (gestrichelt: bei Bedarf)", 10.5)
out.append(f'<rect x="{lx+12}" y="{ly+98}" width="22" height="14" fill="{C_NEW}" stroke="{LINE}"/>')
text(lx + 42, ly + 110, "ML-Dienst (Live-Erkennung + Prüfseite)", 10.5)
out.append(f'<rect x="{lx+12}" y="{ly+120}" width="22" height="14" fill="{C_ART}" stroke="{LINE}"/>')
text(lx + 42, ly + 132, "«artifact» Software / Dateien", 10.5)
path([(lx + 12, ly + 150), (lx + 34, ly + 150)])
text(lx + 42, ly + 154, "Kommunikationspfad (Protokoll)", 10.5)
text(lx + 10, ly + 180, "Datenhaltung", 11.5, "bold")
lines(lx + 10, ly + 197, [
    "Trainingsdaten  → WAV-Dateien (data/raw)",
    "Live-Ergebnisse → InfluxDB robustear_ml",
    "Audio zu auffälligen Vorhersagen",
    "  → InfluxDB robustear_ml_audio (FLAC, 7 T)",
], size=10.5, gap=14)

svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
       f'font-family="Segoe UI, Arial, Helvetica, sans-serif">\n'
       '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto">'
       f'<path d="M0,0 L10,5 L0,10 z" fill="{LINE}"/></marker>'
       '<marker id="as" viewBox="0 0 10 10" refX="1" refY="5" markerWidth="8" markerHeight="8" orient="auto">'
       f'<path d="M10,0 L0,5 L10,10 z" fill="{LINE}"/></marker></defs>\n'
       f'<rect width="{W}" height="{H}" fill="#fff"/>\n' + "\n".join(out) + "\n</svg>\n")
dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "RobustEar_Deployment.svg")
with open(dst, "w", encoding="utf-8") as f:
    f.write(svg)
print("geschrieben:", dst)
