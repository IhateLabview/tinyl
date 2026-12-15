# RobustEar – Robuste Geräuscherkennung mit Edge-ML

Zwei INMP441-Mikrofone an einer Seeed XIAO ESP32-S3 streamen Rohaudio per MQTT
an einen Raspberry Pi (Mosquitto, InfluxDB, Grafana in Docker). Daraus werden
Modelle mit Rohdaten, leicht und stark gefilterten Daten trainiert und verglichen.

> **Vollständige Projektdokumentation (Abgabe, Replikation, Befehle, Ergebnisse):**
> [docs/RobustEar_Projektdokumentation.md](docs/RobustEar_Projektdokumentation.md)
>
> Was auf dem Raspberry Pi läuft (ML-Service, SenseHat, Bridge, Grafana), liegt in
> [`robustear-pi/`](robustear-pi/). Die Ordner `pi/` und `ml/` sind ältere Vorversionen.

```
ESP32-S3 ──MQTT──> Mosquitto ──> robustear-bridge ──> InfluxDB ──> Grafana
 2x INMP441          (Pi)            (Pi, Docker)        (Pi)
                       └──────────> PC: robustear_pc.py live (Mithören)
                                    PC: robustear_pc.py fetch (WAV aus InfluxDB)
```

## Ordner

| Ordner | Inhalt |
|---|---|
| `main/` | ESP32-S3-Firmware (ESP-IDF v6.0) |
| `pi/` | MQTT→InfluxDB-Bridge als Docker-Container für den Raspberry Pi |
| `pc/` | PC-Werkzeug: live mithören, Trainingsdaten aufnehmen, aus InfluxDB holen, prüfen |
| `ml/` | Filter, Log-Mel-Merkmale, Training und Vergleich der drei Varianten |
| `data/` | Aufnahmen und Datensatz (nur lokal, nicht im Git) |

## 1. Firmware (ESP32-S3)

Verdrahtung (beide Mikrofone parallel am selben Bus):

| INMP441 | XIAO ESP32-S3 |
|---|---|
| SCK  | GPIO3 (BCLK) |
| WS   | GPIO5 (LRCL) |
| SD   | GPIO4 (DIN)  |
| VDD / GND | 3V3 / GND |
| L/R Mikrofon 1 | GND → linker Kanal |
| L/R Mikrofon 2 | 3V3 → rechter Kanal |

```
idf.py menuconfig        # "RobustEar Konfiguration": WLAN, MQTT-URI (IP des Pi), ggf. MQTT-Login
idf.py -p COM9 flash monitor
```

Beim Start prüft ein Selbsttest beide Kanäle und meldet typische Verdrahtungsfehler.

MQTT-Topics (`<id>` = Geräte-ID, Standard `esp32s3-01`):

| Topic | Inhalt |
|---|---|
| `robustear/<id>/audio`  | binär: 28-Byte-Header `REA1` + int16 L,R interleaved, 1024 Frames (64 ms) |
| `robustear/<id>/level`  | JSON: `rms_l, rms_r, peak_l, peak_r` (dBFS), `seq`, `dropped`, ~4 Hz |
| `robustear/<id>/status` | JSON: `online` / `offline` (retained, Last Will) |

Header (little endian): `magic[4]="REA1", uint32 seq, uint64 timestamp_us, uint32 sample_rate, uint16 channels, uint16 bits, uint32 frames`.

## 2. Bridge auf dem Raspberry Pi

Ordner `pi/` auf den Pi kopieren (oder Repo klonen), dann:

```
cd pi
cp .env.example .env
nano .env                       # INFLUX_ORG, INFLUX_TOKEN, ggf. MQTT_USER/MQTT_PASS
docker compose up -d --build
docker compose logs -f bridge   # alle 10 s: Blöcke/s, verlorene Blöcke
```

Die Bridge legt die Buckets `robustear` (Pegel, Status) und `robustear_raw`
(Rohaudio, Standard 48 h Aufbewahrung, ca. 300 MB/h) an, falls das Token das darf.

InfluxDB-Daten:

| Bucket | Measurement | Felder |
|---|---|---|
| `robustear_raw` | `audio` | `pcm` (base64), `seq`, `gap`, `rms_l`, `rms_r`, `esp_ts_us`, … |
| `robustear` | `level` | `rms_l`, `rms_r`, `peak_l`, `peak_r`, `dropped` |
| `robustear` | `status` | `state`, `online` |
| `robustear` | `bridge` | `blocks_per_s`, `lost_blocks`, `bad_blocks` |

Grafana-Beispiel (Flux):
```
from(bucket: "robustear")
  |> range(start: v.timeRangeStart, stop: v.timeRangeStop)
  |> filter(fn: (r) => r._measurement == "level" and (r._field == "rms_l" or r._field == "rms_r"))
```

## 3. PC-Werkzeug

```
cd pc
pip install -r requirements.txt
copy .env.example .env          # IP des Pi, InfluxDB-Token eintragen

python robustear_pc.py live                         # live mithören + Pegel/Lücken/Korrelation
python robustear_pc.py live --record test.wav       # dabei als WAV speichern
python robustear_pc.py live --channel L --gain 30   # nur linkes Mikrofon, lauter
python robustear_pc.py fetch --start -10m --out x.wav   # aus InfluxDB holen
python robustear_pc.py analyze x.wav                # DC, Pegel, Clipping, L/R-Korrelation
```

WAV-Dateien enthalten immer die unveränderten Rohdaten. Nur die Wiedergabe über
Lautsprecher entfernt den DC-Offset und verstärkt (`--gain`, Standard +20 dB).

**Validierung:** Bei einem lauten Geräusch vor beiden Mikrofonen sollte die
L/R-Korrelation deutlich positiv sein (> 0.5), `verloren` sollte nahe 0 bleiben,
und `clip` sollte 0 sein.

## 4. Trainingsdaten aufnehmen

Pro Klasse z. B. 5 Minuten das Geräusch machen (Start nach Countdown, Pegelanzeige läuft mit):

```
cd pc
robustear record --label hintergrund --minuten 5    # Pflicht: Raum ohne Geräusch
robustear record --label pfeifen --minuten 5
robustear record --label schluessel --minuten 5 --notiz "Schlüsselbund schütteln, 30 cm"
robustear record --label klatschen --minuten 5
robustear record --label klopfen --minuten 5
```

Gespeichert wird in `data/raw/<label>/<label>_<zeit>.wav` + `.json` (Lücken, tote Kanäle, Notiz).
Pausen zwischen den Geräuschen sind kein Problem: stille Fenster werden beim
Datensatz-Bau automatisch verworfen (Schwelle relativ zur Klasse `hintergrund`).
Optional: Störgeräusche (Lüfter, Musik, TV) als WAV in `data/noise/` für den Robustheitstest.

## 5. Drei Modelle trainieren und vergleichen

```
cd ml
pip install -r requirements.txt
python robustear_ml.py dataset            # 1-s-Fenster, Train/Val/Test in 20-s-Blöcken
python robustear_ml.py compare --seeds 3  # roh / leicht / stark, je 3 Durchläufe
```

| Variante | Vorverarbeitung |
|---|---|
| roh | keine (inkl. DC-Offset) |
| leicht | Butterworth-Hochpass 4. Ordnung, 80 Hz |
| stark | Hochpass 80 Hz + Bandpass 100–7000 Hz + Spectral Gating (Rauschprofil aus `hintergrund`) + RMS-Normalisierung |

Alle Varianten: gleiche Fenster, gleiche Aufteilung, gleiche Log-Mel-Merkmale
(64 Bänder, 32-ms-Fenster, 10 ms Schritt) und dasselbe kleine CNN.
Ergebnis in `ml/runs/compare_<zeit>/summary.md` mit Accuracy, F1, Accuracy bei
SNR 20/10/0 dB und Latenz (Filter + Merkmale + TFLite-Inferenz pro Fenster),
dazu Diagramme und Konfusionsmatrizen. Die Modelle liegen als `.keras` und `.tflite` daneben.

## 6. Wie viele Daten braucht es? (Lernkurve)

Aufnahmen werden nie verworfen: Jede `robustear record`-Aufnahme ist eine eigene Datei in `data/raw/`,
`dataset` baut immer aus **allen** Dateien, und alte Dateien behalten ihre Train/Val/Test-Aufteilung.

```
python robustear_ml.py daten                 # Minuten pro Klasse
python robustear_ml.py dataset               # zeigt, welche Aufnahmen neu dazugekommen sind
python robustear_ml.py lernkurve --seeds 2   # 40, 80, 160, ... Fenster/Klasse, je ein eigenes Modell
python robustear_ml.py lernkurve --sizes 80 160 320 --variants roh
```

Die Testmenge bleibt für alle Stufen gleich, die kleinen Trainingsmengen sind in den großen enthalten
(gezogen in ganzen 20-s-Blöcken). Ergebnis: `ml/runs/lernkurve_<zeit>/summary.md` + `lernkurve.png`,
inkl. Empfehlung „ab wie vielen Minuten pro Klasse wird es nicht mehr besser“.
Jeder `compare`- und `lernkurve`-Lauf hängt eine Zeile an `ml/runs/verlauf.csv` an, so sieht man
über die Zeit, wie das Ergebnis mit der Datenmenge wächst.

Hinweis: Auf dem Pi löscht InfluxDB Rohaudio nach `RAW_RETENTION_HOURS` (Standard 48 h).
Trainingsdaten deshalb mit `robustear record` lokal sichern.
