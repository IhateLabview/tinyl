# RobustEar – Raspberry-Pi-Seite

Empfängt die Audiodaten des ESP32 (2× INMP441) per MQTT, speichert Zeitreihen in InfluxDB,
zeigt alles in Grafana, trainiert/vergleicht die Modelle **roh / leicht gefiltert / stark gefiltert /
Transfer Learning** und zeigt die erkannte Klasse live im Dashboard und auf der SenseHat-LED-Matrix.

```
ESP32 ──MQTT──► Mosquitto ──► bridge ──► InfluxDB ──► Grafana ◄── Browser
                    │                        ▲
                    ├──► ml (Filter + Live-Erkennung) ──► robustear/<id>/prediction
                    │         ▲ Modelle (models/*.tflite)
                    │         └─ trainer (Training, nur bei Bedarf)
                    └──► sensehat (LED-Matrix, Joystick, Temp/Feuchte/Druck)
```

| Container | Aufgabe |
|---|---|
| `mosquitto` | MQTT-Broker (Port 1883) |
| `influxdb` | Time-Series-DB (Port 8086), Bucket `robustear` |
| `grafana` | Dashboard (Port 3000), Datenquelle + Dashboard werden automatisch eingerichtet |
| `bridge` | MQTT → InfluxDB (Pegel, Übertragungsstatistik, Vorhersagen, Umweltdaten, Evaluationsergebnisse) |
| `ml` | Filter + Live-Erkennung mit dem aktiven Modell, HTTP-API zur Modellwahl (Port 8000) |
| `sensehat` | LED-Matrix, Joystick (Modellwahl), Temperatur/Luftfeuchte/Luftdruck |
| `trainer` | TensorFlow-Training (Profil `train`, läuft nur auf Befehl) |

---

## 1. Raspberry Pi vorbereiten (einmalig)

Raspberry Pi OS **64-bit** (Bookworm), Pi 4 oder 5 mit mind. 4 GB RAM empfohlen.

```bash
# Docker installieren
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker $USER        # danach ab- und wieder anmelden

# I2C fuer den SenseHat einschalten
sudo raspi-config nonint do_i2c 0
sudo reboot
```

Nach dem Neustart prüfen, ob der SenseHat erkannt wird:
```bash
cat /sys/class/graphics/fb*/name          # sollte "RPi-Sense FB" enthalten
ls /sys/bus/iio/devices/                  # hts221 / lps25h  (Umweltsensoren)
```
Falls nichts erscheint: in `/boot/firmware/config.txt` die Zeile `dtoverlay=rpi-sense` ergänzen und neu starten.

## 2. Stack starten

```bash
# Projektordner auf den Pi kopieren, z.B. mit scp, dann:
cd robustear-pi
cp .env.example .env          # Passwoerter und INFLUX_TOKEN aendern!
docker compose up -d --build
docker compose ps             # alle Dienste "running"?
```

- Grafana: `http://<pi-ip>:3000` (Login aus `.env`, Standard admin / robustear) → Dashboard *RobustEar*
- Modellwahl-Seite: `http://<pi-ip>:8000`
- Im Dashboard oben das Feld **Pi-Adresse** auf die IP/den Hostnamen des Pi setzen (für die Modell-Links).

## 2b. Variante: Mosquitto, InfluxDB und Grafana laufen schon (bestehender Stack)

Dann **nicht** `docker-compose.yml` verwenden (Ports 1883/3000/8086 sind belegt), sondern
`docker-compose.pi.yml`. Es startet nur `bridge`, `ml`, `sensehat` (und bei Bedarf `trainer`) und
nutzt deine bestehenden Container über `localhost`.

```bash
cd robustear-pi
sh tools/inspect_existing.sh          # zeigt Token, Org, Bucket, MQTT-Login deines Stacks
cp .env.example .env                  # INFLUX_TOKEN, INFLUX_ORG, INFLUX_BUCKET, MQTT_USER/PASSWORD,
nano .env                             # GRAFANA_USER/GRAFANA_PASSWORD eintragen
python3 tools/setup_existing.py       # Bucket + Grafana-Datenquelle (Flux) + Dashboard einrichten
docker compose -f docker-compose.pi.yml up -d --build
```

- **Alte `robustear-bridge`:** Die neue Bridge schreibt alles, was das Dashboard braucht. Läuft die
  alte parallel in denselben Bucket, gibt es doppelte/abweichende Daten. Wenn die alte nur einen
  Test war: `docker stop robustear-bridge && docker update --restart=no robustear-bridge`
  (rückgängig: `docker start robustear-bridge`). Alternativ für RobustEar einen eigenen Bucket
  wählen (`INFLUX_BUCKET=robustear`), dann stören sich die beiden nicht.
- **Token:** Er braucht Lese- und Schreibrecht auf den Bucket (für `setup_existing.py` auch
  Recht zum Anlegen von Buckets – der Admin-Token aus `docker exec influxdb influx auth list`).
- **MQTT-Login:** Wenn Mosquitto (z.B. wegen Home Assistant) mit Passwort läuft,
  `MQTT_USER`/`MQTT_PASSWORD` in `.env` setzen – dieselben Daten auch in der ESP-Konfiguration.
- Alle weiteren Befehle in dieser Anleitung dann mit `-f docker-compose.pi.yml`, z.B.
  `docker compose -f docker-compose.pi.yml run --rm ml python -m robustear.record --label klatschen --count 40`

## 3. ESP32 verbinden

In der ESP-Konfiguration (`idf.py menuconfig`):
- `CONFIG_RE_MQTT_URI` = `mqtt://<pi-ip>:1883`
- `CONFIG_RE_SAMPLE_RATE` = **16000** empfohlen (das Modell arbeitet mit 16 kHz; andere Raten werden auf dem Pi umgerechnet)

Kontrolle, ob Daten ankommen:
```bash
docker compose exec mosquitto mosquitto_sub -t 'robustear/+/level' -v
docker compose logs -f ml        # zeigt "Stream: 16000 Hz, 2 Kanaele ..."
```
Im Dashboard muss der Pegelverlauf beider Mikrofone erscheinen.

**Ohne ESP testen:** `docker compose run --rm ml python -m robustear.fake_esp` sendet synthetisches
Audio (Klatschen / Pfeifen / Stille) im exakt gleichen Binärformat.

---

## 4. Ablauf der Untersuchung

### 4.1 Trainingsdaten aufnehmen

Klassen frei wählbar (= Ordnername). **Immer auch `hintergrund` aufnehmen**, sonst erkennt das
Modell bei Stille trotzdem eine Geräuschklasse. Pro Klasse mind. 30, besser 50+ Aufnahmen.

```bash
docker compose run --rm ml python -m robustear.record --label klatschen --count 40
docker compose run --rm ml python -m robustear.record --label pfeifen   --count 40
docker compose run --rm ml python -m robustear.record --label klopfen   --count 40
docker compose run --rm ml python -m robustear.record --label hintergrund --count 40 --no-countdown
```
Countdown 3-2-1 läuft auch auf der LED-Matrix (rot = Aufnahme läuft). Gespeichert wird **roh**
(inkl. DC-Offset) als Stereo-WAV in `data/raw/<klasse>/`. Variieren: Abstand, Richtung, Lautstärke.

Optional für den Robustheitstest echte Störgeräusche aufnehmen (Lüfter, Musik, Gespräche):
```bash
docker compose run --rm ml python -m robustear.record --noise --count 6 --seconds 10 --no-countdown
```
(ohne Aufnahmen in `data/noise/` wird rosa Rauschen verwendet)

### 4.2 Trainieren

Auf dem Pi (der Trainings-Container wird beim ersten Mal gebaut, dauert etwas):
```bash
docker compose --profile train run --rm trainer python -m robustear.train --variant all
docker compose --profile train run --rm trainer python -m robustear.train_transfer   # Bonus
```
Alternativ schneller auf dem Laptop (Python 3.11/3.12):
```bash
pip install -r ml/requirements-train.txt
cd ml && DATA_DIR=../data MODELS_DIR=../models RESULTS_DIR=../results python -m robustear.train --variant all
```
danach `models/` auf den Pi kopieren. TensorFlow bitte bei **2.20** lassen (passt zur LiteRT-Laufzeit auf dem Pi).

- Train/Test-Aufteilung erfolgt **pro Aufnahme** und wird in `data/split.json` festgehalten →
  alle Varianten sehen exakt dieselben Daten. Beide Mikrofone einer Aufnahme bleiben im selben Teil.
- Jede Variante: identische CNN (3× Conv+BN+Pool, ~24 000 Parameter) auf Log-Mel-Spektrogramm (40 Bänder, 1 s).
- Der ML-Dienst lädt neue Modelle automatisch (kein Neustart nötig).

### 4.3 Vergleichen

**Auf dem Pi** ausführen (damit die Latenz auf der Zielhardware gemessen wird):
```bash
docker compose run --rm ml python -m robustear.evaluate
```
Ergebnis: `results/eval.md` (Tabelle + Konfusionsmatrizen, direkt für den Bericht), `results/eval.json`,
und die Panels *Modellvergleich* im Grafana-Dashboard:

| Kennzahl | Wie gemessen |
|---|---|
| Accuracy, Macro-F1 | Testaufnahmen (20 % je Klasse), beide Mikrofone |
| Robustheit | Störgeräusche bei 20 / 10 / 5 / 0 dB SNR beigemischt; Kennzahl = mittlere Accuracy |
| Latenz | Median/p95 pro 1-s-Fenster: Filter + Merkmale + Inferenz mit LiteRT auf dem Pi |

### 4.4 Live-Demo

- Geräusche vor den Mikrofonen machen → Dashboard zeigt Klasse, Konfidenz, Wahrscheinlichkeiten, Pegel.
- **Modell wechseln:** Joystick links/rechts, Links im Dashboard oder `http://<pi-ip>:8000`.
- **LED-Matrix:** Farbe = Klasse (Helligkeit ~ Konfidenz, gedimmt unter 60 %), unterste Zeile = Konfidenzbalken,
  Pixel oben rechts = aktives Modell (orange Roh, blau leicht, violett stark, gelb Transfer).
  Beim Umschalten erscheint kurz R / L / S / T (rot = Modell noch nicht trainiert).
  Joystick Mitte = Modell anzeigen, oben/unten = Helligkeit.
- Eigene Klassenfarben: `config/classes.example.json` nach `config/classes.json` kopieren und anpassen.
- **Falsche Vorhersagen prüfen:** Auffällige Fenster (Klasse erkannt, unsicher, oder laut aber „hintergrund“)
  speichert der ML-Dienst verlustfrei als FLAC in InfluxDB (Bucket `<INFLUX_BUCKET>_audio`, 7 Tage).
  Klick im Klassenverlauf oder in der Tabelle „Gespeicherte Audio-Ausschnitte“ → Prüfseite
  `http://<pi-ip>:8000/clips`: anhören, als richtig/falsch markieren (→ `review` in InfluxDB),
  optional als neue Trainingsaufnahme nach `data/raw/<klasse>/` übernehmen.
  Einstellungen in `.env`: `AUDIO_STORE=events|all|off`, `AUDIO_RETENTION_DAYS=7`.

---

## 5. Die Filtervarianten

Definiert zentral in `ml/robustear/dsp.py` (Training, Evaluation und Live nutzen dieselbe Funktion):

| Variante | Verarbeitung |
|---|---|
| `raw` | keine – inkl. DC-Offset des INMP441 (unterstes Mel-Band beginnt bewusst bei 0 Hz) |
| `light` | Butterworth-Hochpass 2. Ordnung, 80 Hz (DC-Offset, Rumpeln, Trittschall) |
| `strong` | Bandpass 100–7000 Hz (4. Ordnung) + spektrale Rauschunterdrückung + RMS-Normalisierung auf −20 dBFS (max. +30 dB, ohne Übersteuern) |
| `transfer` | YAMNet (vortrainiert auf AudioSet) + eigener Klassifikationskopf, Eingang leicht gefiltert |

Die Filter sind laut Projektbeschreibung noch nicht festgelegt → zum Ausprobieren nur `dsp.py`
ändern und alle Varianten neu trainieren. Hinweis: Die Rauschunterdrückung schätzt das Rauschen
innerhalb des 1-s-Fensters; ein Dauerton, der fast das ganze Fenster füllt, wird dadurch selbst
gedämpft – ein interessanter Punkt für die Diskussion.

## 6. Daten und Topics

**MQTT**

| Topic | Von → an | Inhalt |
|---|---|---|
| `robustear/<id>/audio` | ESP → ml, bridge | binär, 28-Byte-Header + int16 L/R |
| `robustear/<id>/level` | ESP → bridge | Pegel JSON |
| `robustear/<id>/status` | ESP → bridge | online/offline (Last Will) |
| `robustear/<id>/prediction` | ml → bridge, sensehat | Klasse, Konfidenz, Wahrscheinlichkeiten, Latenz |
| `robustear/control/model` | Joystick/HTTP → ml, sensehat | aktives Modell (retained) |
| `robustear/ml/active` | ml → bridge, sensehat | Rückmeldung inkl. „verfügbar“ |
| `robustear/ml/eval` | evaluate → bridge | Vergleichsergebnisse |
| `robustear/pi/env` | sensehat → bridge | Temperatur, Feuchte, Druck, CPU-Temp. |

**InfluxDB-Measurements:** `level`, `stream`, `esp_status`, `prediction`, `active_model`, `env`, `model_eval`
(Details im Kopf von `ml/robustear/bridge.py`).

**Warum das Roh-Audio nicht Sample für Sample in InfluxDB liegt:** 2 × 16 000 Werte/s wären
~2,8 Mrd. Punkte pro Tag – zu viel für eine Time-Series-DB auf dem Pi. Deshalb: Audio für das
Training als WAV-Datensatz (roh, `data/raw`), in InfluxDB die Zeitreihen *über* das Audio
(Pegel, Übertragungsverluste, Vorhersagen, Messbedingungen, Ergebnisse). Die Filterung erfolgt
im ML-Dienst aus denselben Rohdaten – das entspricht den Blöcken „Influxdb Rohdaten → Filter →
ML“ im Deployment-Diagramm.

## 7. Fehlersuche

| Problem | Lösung |
|---|---|
| Keine Daten in Grafana | `docker compose logs bridge` – wartet sie auf InfluxDB? Stimmt `INFLUX_TOKEN`? Token nach dem ersten Start ändern → Volume löschen: `docker compose down -v` |
| ESP verbindet nicht | Pi-IP in `CONFIG_RE_MQTT_URI`, Port 1883 frei? `docker compose logs mosquitto` |
| „verloren“ im Panel *Übertragung* steigt | WLAN-Empfang, ESP näher an den Router; `FRAMES_PER_MSG` vergrössern |
| Erkennung zeigt immer dieselbe Klasse | Klasse `hintergrund` aufgenommen? Mehr/abwechslungsreichere Aufnahmen |
| LED/Joystick „nicht gefunden“ | `docker compose logs sensehat`; Schritt 1 (I2C, `dtoverlay=rpi-sense`) prüfen |
| Temperatur zu hoch | Normal: der SenseHat wird von der CPU mitgeheizt (CPU-Temp. wird mitgeloggt) |
| `train_transfer` lädt YAMNet nicht | braucht Internet; URL ggf. per `YAMNET_URL` setzen |

## 8. Projektstruktur

```
docker-compose.yml        alle Dienste
.env.example              Passwoerter, Token, Einstellungen
mosquitto/                Broker-Konfiguration
grafana/                  Datenquelle, Dashboard (make_dashboard.py erzeugt robustear.json)
ml/robustear/
  config.py               Topics, Pfade, Signalparameter
  protocol.py             Binaerformat der ESP-Nachrichten
  dsp.py                  Filtervarianten + Log-Mel-Merkmale
  dataset.py              WAV-Datensatz, Train/Test-Split, Stoergeraeusche
  train.py                Training raw/light/strong
  train_transfer.py       Bonus: YAMNet Transfer Learning
  evaluate.py             Vergleich Accuracy/F1/Robustheit/Latenz
  runtime.py              TFLite/LiteRT-Laufzeit
  live.py                 ML-Dienst (Live-Erkennung + HTTP-API)
  bridge.py               MQTT -> InfluxDB
  sensehat.py             LED-Matrix, Joystick, Umweltsensoren
  record.py               Aufnahme-Tool
  fake_esp.py             ESP32-Simulator
data/  models/  results/  config/
```
