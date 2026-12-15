---
title: RobustEar – Projektdokumentation
modul: TinL1 (FHNW)
autor: Andreas Ronner
datum: 2026-12-15
repository: https://github.com/IhateLabview/tinyl
tags: [tinl1, edge-ml, esp32, raspberry-pi, mqtt, influxdb, grafana, sensehat]
---

# RobustEar – Robuste Geräuscherkennung mit Edge-ML: Rohdaten vs. gefilterte Daten

> [!abstract] Kurzfassung
> Ein ESP32-S3 nimmt mit I2S-MEMS-Mikrofonen (INMP441) Audio auf und streamt es per MQTT an einen
> Raspberry Pi. Dort laufen in Docker Mosquitto, InfluxDB, Grafana und ein ML-Service. Mit
> **derselben CNN-Architektur** werden drei Varianten trainiert: **Rohdaten**, **leicht gefiltert**
> und **stark gefiltert**. Verglichen werden Accuracy, F1-Score, Robustheit gegenüber Störgeräuschen
> und Latenz. Die erkannte Klasse erscheint live in Grafana, in der Konsole und auf der
> SenseHat-LED-Matrix. Mit dem Joystick wird das aktive Modell umgeschaltet.
>
> **Ergebnis:** Alle drei Varianten erreichen auf ungestörten Testdaten 97–98 % Accuracy.
> Mit beigemischtem Rauschen sind die **Rohdaten am robustesten**, und starke Filterung
> verschlechtert die Robustheit. Für diese Geräuschklassen ist eine Vorverarbeitung also nicht nötig.

---

## Inhalt
1. [[#1 Fragestellung und Ziel]]
2. [[#2 Systemübersicht]]
3. [[#3 Hardware]]
4. [[#4 Software und Repository]]
5. [[#5 Replikation Schritt für Schritt]]
6. [[#6 Daten aufnehmen]]
7. [[#7 Training, Lernkurve und Evaluation]]
8. [[#8 Live-Betrieb]]
9. [[#9 Ergebnisse]]
10. [[#10 Erfüllung der Anforderungen]]
11. [[#11 Grenzen, Erkenntnisse, Ausblick]]
12. [[#12 Befehlsreferenz]]
13. [[#13 Fehlersuche]]

---

## 1 Fragestellung und Ziel

**Wie stark müssen Audiodaten vorverarbeitet werden, damit ein ML-Modell Geräusche robust erkennt?**
Funktioniert ein Modell direkt mit Rohdaten, oder muss gefiltert werden, und wenn ja, wie stark?

Klassen: `hintergrund`, `klatschen`, `klopfen` und `pfeifen`. Weitere Klassen entstehen einfach durch einen neuen Ordnernamen.

| Variante | Vorverarbeitung (`robustear-pi/ml/robustear/dsp.py`) |
|---|---|
| **raw** (Rohdaten) | keine, inkl. DC-Offset des INMP441 |
| **light** (leicht) | Butterworth-Hochpass 2. Ordnung, 80 Hz (DC-Offset, Rumpeln) |
| **strong** (stark) | Bandpass 100–7000 Hz (4. Ordnung) + spektrale Rauschunterdrückung + RMS-Normalisierung auf −20 dBFS |
| **transfer** (Bonus) | YAMNet (vortrainiert auf AudioSet) + eigener Klassifikationskopf, Eingang leicht gefiltert |

Für **alle** Varianten sind Merkmale und Modell gleich, nur der Filter unterscheidet sich:
- **Merkmale:** Log-Mel-Spektrogramm, 1-s-Fenster, 16 kHz, FFT 512 (32 ms), Hop 160 (10 ms), 40 Mel-Bänder
- **Modell:** CNN mit 3 × (Conv2D + BatchNorm + ReLU + MaxPool) (16/32/64 Filter), GlobalAveragePooling, Dropout 0.3, Softmax. Etwa 24 000 Parameter, als TFLite exportiert.

---

## 2 Systemübersicht

```mermaid
flowchart LR
    subgraph HW["Hardware (Benutzer)"]
        M1["INMP441 Mic 1<br/>(L/R = GND -> links)"] --> E1["ESP32-S3<br/>esp32s3-01"]
        M2["INMP441 Mic 2<br/>(L/R = 3V3 -> rechts)"] --> E1
        E2["ESP32-S3<br/>esp32s3-02 (optional)"]
        SH["SenseHat<br/>LED, Joystick, Sensoren"]
    end
    subgraph PI["Raspberry Pi 192.168.1.55 (Docker)"]
        MQ["Mosquitto<br/>:1883"]
        BR["bridge<br/>MQTT -> InfluxDB"]
        ML["ml<br/>Filter + Live-Erkennung<br/>HTTP :8000"]
        SE["sensehat"]
        TR["trainer<br/>(nur bei Bedarf)"]
        DB[("InfluxDB :8086<br/>Bucket robustear_ml")]
        GF["Grafana :3000"]
        FS[("data/ models/ results/<br/>WAV-Datensatz, Modelle")]
    end
    E1 -- "MQTT audio/level/status" --> MQ
    E2 -- MQTT --> MQ
    MQ --> BR --> DB --> GF
    MQ --> ML -- prediction --> MQ
    MQ --> SE
    SE --- SH
    TR --- FS
    ML --- FS
    GF --> U["Browser"]
    PC["PC-Tool<br/>robustear monitor"] -. MQTT .- MQ
```

**Datenfluss:**
1. Der ESP32 liest beide Mikrofone über einen I2S-Bus (Stereo, 16 kHz, 24 Bit). Er wandelt die Werte in 16 Bit um (+18 dB digitale Verstärkung) und sendet Blöcke à 1024 Frames per MQTT (QoS 1). **Auf dem ESP32 wird nicht gefiltert**, damit alle Varianten aus denselben Rohdaten entstehen.
2. Die **bridge** schreibt Pegel, Übertragungsstatistik, Vorhersagen, Messbedingungen und Evaluationsergebnisse in InfluxDB.
3. Der **ml**-Service puffert pro Gerät 1 s Audio, wendet den Filter des aktiven Modells an und klassifiziert alle 250 ms. Das Ergebnis sendet er auf `robustear/<id>/prediction`.
4. **sensehat** zeigt die Klasse auf der LED-Matrix, liest den Joystick (Modellwahl) und die Umweltsensoren.
5. **Grafana** zeigt alles live an.

> [!note] Warum liegt das Rohaudio nicht in InfluxDB?
> 2 × 16 000 Werte/s wären ~2.8 Mrd. Punkte pro Tag, zu viel für eine Time-Series-DB auf dem Pi.
> Das Audio für Training und Test liegt deshalb als **WAV-Datensatz** in `data/raw/`. In InfluxDB stehen die
> Zeitreihen *über* das Audio: Pegel, Verluste, Vorhersagen, Messbedingungen und Ergebnisse.

### MQTT-Topics

| Topic | Von → an | Inhalt |
|---|---|---|
| `robustear/<id>/audio` | ESP32 → ml, bridge | binär: 28-Byte-Header (`REA1`, seq, Zeitstempel, Rate, Kanäle, Bits, Frames) + int16 L/R |
| `robustear/<id>/level` | ESP32 → bridge | JSON: RMS/Peak pro Kanal in dBFS (~4 Hz) |
| `robustear/<id>/status` | ESP32 → bridge | online/offline (retained, Last Will) |
| `robustear/<id>/prediction` | ml → bridge, sensehat | Klasse, Konfidenz, Wahrscheinlichkeiten, Latenz |
| `robustear/control/model` | Joystick/HTTP → ml | aktives Modell (retained) |
| `robustear/ml/active` | ml → alle | Rückmeldung aktives Modell |
| `robustear/ml/eval` | evaluate → bridge | Vergleichsergebnisse |
| `robustear/ml/lernkurve` | lernkurve → bridge | Ergebnis vs. Datenmenge |
| `robustear/pi/env` | sensehat → bridge | Temperatur, Feuchte, Druck, CPU-Temperatur |

---

## 3 Hardware

| Teil | Anzahl | Bemerkung |
|---|---|---|
| Seeed XIAO ESP32-S3 | 1–2 | Firmware mit ESP-IDF v6.0 |
| INMP441 I2S-MEMS-Mikrofon | 2 | linker und rechter Kanal auf **einem** I2S-Bus |
| Raspberry Pi (4/5, 64-Bit-OS) | 1 | Docker |
| Raspberry Pi SenseHat | 1 | LED-Matrix 8×8, Joystick, Temperatur-, Feuchte- und Drucksensor |
| Widerstand 100 kΩ | 1 | Pulldown an der gemeinsamen SD-Leitung (falls nicht auf dem Breakout) |

### Verdrahtung (beide Mikrofone am selben Bus)

| INMP441 | Mikrofon 1 | Mikrofon 2 | ESP32-S3 |
|---|---|---|---|
| VDD | 3V3 | 3V3 | 3V3 |
| GND | GND | GND | GND |
| SCK | ● | ● | **GPIO 3** (BCLK) |
| WS | ● | ● | **GPIO 5** (WS) |
| SD | ● | ● | **GPIO 4** (DIN), gemeinsame Leitung |
| **L/R** | **GND** → linker Kanal | **3V3** → rechter Kanal | – |

> [!tip] Warum funktioniert die gemeinsame SD-Leitung?
> Jedes Mikrofon sendet nur in seiner Hälfte des WS-Takts und ist in der anderen Hälfte hochohmig.
> Ein nicht angeschlossenes Mikrofon zeigt sich als Kanal mit **exakt 0**. Das PC-Tool, Grafana
> und der Selbsttest der Firmware machen das sichtbar.

> [!warning] Kühlung
> Der SenseHat sitzt direkt über der CPU. Beim Training wurden **~90 °C** gemessen, ab 85 °C drosselt
> sich der Pi selbst. Ein Flachbandkabel oder Abstandshalter und ein Kühlkörper sind empfohlen.
> Die SenseHat-Temperatur liegt durch die Abwärme über der Raumtemperatur, deshalb wird die
> CPU-Temperatur mitgeloggt.

---

## 4 Software und Repository

Repository: **https://github.com/IhateLabview/tinyl** (Branch `main`)

```
tinyl/
├── main/                     ESP32-Firmware (C, ESP-IDF v6.0)
│   ├── main.c                I2S -> 16 Bit (+18 dB) -> MQTT, Selbsttest, Pegel
│   └── Kconfig.projbuild     menuconfig "RobustEar Konfiguration"
├── robustear-pi/             <- ALLES, was auf dem Raspberry Pi laeuft
│   ├── docker-compose.pi.yml bridge, ml, sensehat, trainer (bestehender Mosquitto/Influx/Grafana)
│   ├── docker-compose.yml    Variante: kompletter Stack inkl. Mosquitto/InfluxDB/Grafana
│   ├── .env.example          Zugangsdaten-Vorlage (-> .env, nicht im Git)
│   ├── ml/robustear/
│   │   ├── config.py         Topics, Pfade, Signalparameter
│   │   ├── protocol.py       Binaerformat der ESP-Nachrichten
│   │   ├── dsp.py            Filtervarianten + Log-Mel-Merkmale
│   │   ├── dataset.py        WAV-Datensatz, feste Train/Val/Test-Aufteilung
│   │   ├── record.py         Aufnahme-Tool (alle ESP32 gleichzeitig)
│   │   ├── train.py          Training raw/light/strong
│   │   ├── train_transfer.py Bonus: YAMNet Transfer Learning
│   │   ├── lernkurve.py      Modelle mit wachsender Datenmenge
│   │   ├── evaluate.py       Vergleich Accuracy/F1/Robustheit/Latenz
│   │   ├── live.py           ML-Dienst: Live-Erkennung + HTTP-API :8000
│   │   ├── bridge.py         MQTT -> InfluxDB
│   │   └── sensehat.py       LED-Matrix, Joystick, Umweltsensoren
│   ├── grafana/              Dashboard (make_dashboard.py erzeugt robustear.json)
│   └── tools/                setup_existing.py (Grafana-Import), live.py (Konsolen-Anzeige)
├── pc/                       PC-Werkzeug: monitor, geraete, live, record, fetch, analyze
├── docs/                     diese Dokumentation
├── pi/, ml/                  aeltere Vorversionen (ersetzt durch robustear-pi/)
```

Auf dem Pi liegt `robustear-pi/` unter `~/Downloads/robustear-pi`. **Nicht im Git**, weil zu groß oder vertraulich: `.env`, `data/` (WAV-Aufnahmen), `models/` und `results/`.

---

## 5 Replikation Schritt für Schritt

> [!info] Wo läuft welcher Befehl?
> Befehle mit `C:\...` laufen in **PowerShell auf dem PC**. Befehle mit `docker`, `~/...` oder `python3` laufen
> **auf dem Pi** (PuTTY/SSH). In PowerShell lokale Programme immer mit `.\` starten, z. B. `.\robustear`.

### 5.1 Raspberry Pi vorbereiten (einmalig)
```bash
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker $USER          # danach ab- und wieder anmelden
sudo raspi-config nonint do_i2c 0      # I2C fuer den SenseHat
sudo reboot
```
Kontrolle: `cat /sys/class/graphics/fb*/name` muss `RPi-Sense FB` enthalten.
Falls nicht: in `/boot/firmware/config.txt` die Zeile `dtoverlay=rpi-sense` ergänzen.

### 5.2 Grundstack (Mosquitto, InfluxDB, Grafana)
**Variante A, ohne bestehenden Stack:**
```bash
cd ~/Downloads/robustear-pi
cp .env.example .env && nano .env      # Passwoerter + INFLUX_TOKEN setzen
docker compose up -d --build
```
**Variante B, Mosquitto, InfluxDB und Grafana laufen schon (so im Projekt eingesetzt):**
```bash
cd ~/Downloads/robustear-pi
sh tools/inspect_existing.sh           # zeigt Token, Org, Bucket des bestehenden Stacks
cp .env.example .env && nano .env      # INFLUX_TOKEN, INFLUX_ORG=meine_org, INFLUX_BUCKET=robustear_ml,
                                       # GRAFANA_USER / GRAFANA_PASSWORD
python3 tools/setup_existing.py        # Bucket + Grafana-Datenquelle + Dashboard
docker compose -f docker-compose.pi.yml up -d --build
docker compose -f docker-compose.pi.yml --profile train build trainer
```

Code vom PC auf den Pi kopieren, zum Beispiel nach Änderungen (PowerShell):
```powershell
scp -r C:\Users\AndiR\tinlv2\robustear-pi\ml\robustear andi@192.168.1.55:~/Downloads/robustear-pi/ml/
scp -r C:\Users\AndiR\tinlv2\robustear-pi\grafana andi@192.168.1.55:~/Downloads/robustear-pi/
```
Danach auf dem Pi `docker compose -f docker-compose.pi.yml up -d --build` ausführen. Der Code steckt im Docker-Image, deshalb ist ein Rebuild nötig.

### 5.3 ESP32-Firmware
In VS Code mit der ESP-IDF-Erweiterung oder im ESP-IDF-Terminal:
```bash
idf.py set-target esp32s3
idf.py menuconfig      # -> "RobustEar Konfiguration"
idf.py build flash monitor
```
| Einstellung (menuconfig) | Wert |
|---|---|
| WLAN SSID / Passwort | eigenes WLAN |
| MQTT Broker URI | `mqtt://192.168.1.55:1883` |
| Geräte-ID | `esp32s3-01`, beim zweiten ESP32 **`esp32s3-02`**. Muss eindeutig sein! |
| Abtastrate | 16000 |
| Frames pro Nachricht | 1024 |
| GPIO BCLK / WS / DIN | 3 / 5 / 4 |

Im Serial-Monitor sollte `Verstaerkung +18 dB (Shift 13)` stehen, mit RMS-Werten für L und R über −96 dBFS und `clip=0`.

### 5.4 PC-Werkzeug (optional, Windows)
```powershell
cd C:\Users\AndiR\tinlv2\pc
py -3.11 -m pip install -r requirements.txt
copy .env.example .env      # RE_MQTT_HOST=192.168.1.55, RE_DEVICE=esp32s3-01
.\robustear geraete         # findet alle ESP32 mit ID
.\robustear monitor         # Live-Fenster + Wiedergabe
```

### 5.5 Funktionskontrolle
| Was | Wie | Erwartung |
|---|---|---|
| ESP32 sendet | `.\robustear geraete` (PC) | Gerät `online`, ~15.6 Blöcke/s |
| Audio und Pegel | `.\robustear monitor` (PC) | Wellenform, Pegel, 0 verlorene Blöcke |
| Erkennung | `python3 tools/live.py` (Pi) | Klassenzeilen mit Konfidenz |
| Dashboard | `http://192.168.1.55:3000/d/robustear` | Live-Block je ESP32 |
| Modellwahl | Joystick links/rechts oder `http://192.168.1.55:8000` | LED zeigt kurz R/L/S/T |

---

## 6 Daten aufnehmen

Alle Befehle laufen auf dem Pi in `~/Downloads/robustear-pi`:
```bash
docker compose -f docker-compose.pi.yml run --rm ml python -m robustear.record --label klatschen --count 30
```
- Jede Aufnahme dauert **1.5 s**, danach folgen **0.5 s Pause**. Die LED-Matrix ist **rot**, solange aufgenommen wird.
- Gespeichert wird **roh** als Stereo-WAV in `data/raw/<label>/`. Neue Aufnahmen werden **immer hinzugefügt**, nie überschrieben.
- **Mehrere ESP32** werden automatisch gleichzeitig aufgenommen, eine Datei pro Gerät: `<label>_<zeit>_<nr>__<geraet>.wav`.
- Optionen: `--countdown 3` (3-2-1 vor jeder Aufnahme), `--pause 0.3`, `--seconds 2`, `--device esp32s3-01`.

Alle Klassen nacheinander, mit Enter vor jeder Klasse:
```bash
cd ~/Downloads/robustear-pi; for L in klatschen pfeifen klopfen hintergrund; do read -p ">>> Weiter mit '$L'? Enter = los, Strg+C = Ende " _; docker compose -f docker-compose.pi.yml run --rm ml python -m robustear.record --label $L --count 30; done
```
Echte Störgeräusche für den Robustheitstest aufnehmen (sonst wird rosa Rauschen verwendet):
```bash
docker compose -f docker-compose.pi.yml run --rm ml python -m robustear.record --noise --count 6 --seconds 10
```

> [!tip] Gute Trainingsdaten
> Variiere Abstand (30 cm bis 2 m), Richtung, Lautstärke und Raum. Nimm `hintergrund` in verschiedenen
> Situationen auf: Stille, Lüfter, leises Reden. Klatsche nicht direkt am Mikrofon, sonst übersteuert es.

### Aufteilung Train / Val / Test
- Aufgeteilt wird **pro Aufnahme**, nicht pro Fenster: ~65 % Train, ~15 % Val, ~20 % Test. Festgehalten wird das in `data/split.json`.
- **Neue Aufnahmen** werden über einen Hash des Dateinamens fest zugeteilt. Alte Aufnahmen bleiben, wo sie sind, und die Testmenge wächst mit.
- Gleichzeitige Aufnahmen mehrerer ESP32 und beide Kanäle einer Aufnahme landen **immer im selben Teil**. So gibt es kein Datenleck zwischen Train und Test.
- **Tote Kanäle** (Mikrofon liefert nur Nullen) werden beim Training, beim Test und live automatisch übersprungen.

---

## 7 Training, Lernkurve und Evaluation

Präfix für alle Befehle auf dem Pi:
`docker compose -f docker-compose.pi.yml --profile train run --rm trainer` (kurz: `TRAIN`)

| Schritt | Befehl | Ergebnis |
|---|---|---|
| Live-Modelle trainieren | `TRAIN python -m robustear.train --variant all` | `models/raw|light|strong.tflite`, werden vom ML-Dienst automatisch geladen |
| Transfer Learning (Bonus) | `TRAIN python -m robustear.train_transfer` | `models/transfer.tflite` (braucht Internet für YAMNet) |
| Lernkurve | `TRAIN python -m robustear.lernkurve` | `results/lernkurve/<zeit>/lernkurve.md`, Grafana-Zeile „Lernkurve“ |
| Vergleich | `docker compose -f docker-compose.pi.yml run --rm ml python -m robustear.evaluate` | `results/eval.md`, Grafana „Modellvergleich“ |

### Lernkurve: wie viele Daten braucht es?
Für jede Datenmenge (Standard: 5, 10, 20, 40, 80 … Aufnahmen pro Klasse) und jede Variante wird ein
**eigenes Modell** trainiert, mit 2 Seeds. Alle Modelle werden auf **derselben Testmenge** geprüft. Die kleinen
Trainingsmengen sind in den großen enthalten. Optionen:

| Option | Wirkung |
|---|---|
| `--sizes 10 25 50 100` | eigene Stufen (Aufnahmen pro Klasse fürs Training) |
| `--variants light strong` | nur diese Filter |
| `--seeds 1` | eine Wiederholung statt zwei (halb so lange, aber ohne Streuung) |

Lange Läufe im Hintergrund starten, damit sie auch nach dem Schließen von PuTTY weiterlaufen:
```bash
nohup docker compose -f docker-compose.pi.yml --profile train run --rm -T trainer python -m robustear.lernkurve > lernkurve.log 2>&1 &
tail -f lernkurve.log
```

### Evaluation: was wird gemessen?
| Kennzahl | Messung |
|---|---|
| Accuracy, Macro-F1 | Testaufnahmen, die das Modell nie gesehen hat |
| Robustheit | Störgeräusch bei 20 / 10 / 5 / 0 dB SNR beigemischt; Kennzahl = mittlere Accuracy |
| Latenz | Median und p95 pro 1-s-Fenster: Filter + Merkmale + TFLite-Inferenz auf dem Pi |

---

## 8 Live-Betrieb

| Ansicht | Start | Zeigt |
|---|---|---|
| **Grafana** | `http://192.168.1.55:3000/d/robustear` | pro ESP32: Klasse (farbig), Konfidenz, Wahrscheinlichkeiten, Pegel L/R, Zustand, Verläufe. Dazu Modellvergleich, Lernkurve, Messbedingungen, System |
| **LED-Matrix** | automatisch | Farbe = Klasse, Helligkeit ~ Konfidenz, unterste Zeile = Konfidenzbalken, Pixel oben rechts = aktives Modell |
| **Konsole (Pi)** | `python3 tools/live.py [geraet]` | eine Zeile pro Erkennung (Gerät, Modell, Klasse, Konfidenz, Pegel, Latenz) |
| **PC-Monitor** | `.\robustear monitor` | Wellenform, Pegel, Spektrogramm, Erkennung + **Audio-Wiedergabe** |

**Modell umschalten:** Joystick links/rechts (die LED zeigt kurz R, L, S oder T), die Links im Dashboard oder
`http://192.168.1.55:8000/model/<raw|light|strong|transfer>`.

> [!note] Wo wird gerechnet?
> Die Erkennung läuft **auf dem Pi** im Container `robustear-ml`. Grafana, das PC-Tool und die Konsole
> zeigen nur die Ergebnisse an, die der Pi per MQTT veröffentlicht.

---

## 9 Ergebnisse

### 9.1 Modellvergleich (Stand 15.12.2026)
Datensatz: 575 Aufnahmen à 1.5 s (je ~175 für klatschen, klopfen und pfeifen; 50 für hintergrund). Testmenge: 116 Fenster.
Störgeräusch: synthetisches rosa Rauschen.

| Modell | Accuracy | Macro-F1 | Robustheit (Ø 20…0 dB) | Latenz Median | p95 |
|---|---|---|---|---|---|
| Rohdaten | 0.974 | 0.955 | **0.767** | **4.4 ms** | 13.2 ms |
| leicht gefiltert | 0.974 | 0.955 | 0.692 | 7.3 ms | 21.5 ms |
| stark gefiltert | **0.983** | **0.969** | 0.621 | 8.9 ms | 17.1 ms |

**Interpretation**
1. **Ohne Störung sind alle Varianten gleichwertig.** 0.974 zu 0.983 entspricht einem von 116 Testfenstern. Das CNN lernt die Unterschiede auch aus Rohdaten.
2. **Mit Störgeräusch gilt: je stärker gefiltert, desto schlechter.** Rauschunterdrückung und Normalisierung verändern das Signal, sobald Rauschen dazukommt. Diese Verzerrung kennt das Modell aus dem Training nicht.
3. **Rohdaten sind am schnellsten**, weil kein Filter gerechnet wird. Alle Varianten liegen weit unter dem Analyseintervall von 250 ms.

### 9.2 Lernkurve (vorläufig)
Erster Lauf, Rohdaten, Mittel aus 2 Seeds, 116 Testfenster:

| Aufnahmen pro Klasse (Train) | 5 | 10 | 20 | 40 |
|---|---|---|---|---|
| Accuracy (raw) | 0.79 | 0.78 | 0.97 | 0.97 |
| Accuracy bei 10 dB (raw) | 0.38 | 0.30 | 0.69 | 0.73 |

Ab etwa **20 Aufnahmen pro Klasse (30 s Audio)** ist die Accuracy auf ungestörten Daten gesättigt. Mehr Daten verbessern
vor allem noch die Robustheit gegenüber Störgeräuschen.

> [!todo] Ergänzen
> Vollständige Lernkurve (alle Varianten, Stufe 80) aus `results/lernkurve/<zeit>/lernkurve.md` übernehmen,
> ebenso die Konfusionsmatrizen aus `results/eval.md` und das Ergebnis von Transfer Learning.

---

## 10 Erfüllung der Anforderungen

| Anforderung (Projektbeschreibung) | Umsetzung | Status |
|---|---|---|
| Raspberry Pi, Docker | alle Dienste als Container (`docker-compose.pi.yml`) | ✅ |
| MQTT | Mosquitto; Audio, Pegel, Status, Vorhersagen und Steuerung | ✅ |
| Time-Series-DB | InfluxDB 2.9, Bucket `robustear_ml` | ✅ |
| Grafana | Live-Dashboard je ESP32, Modellvergleich, Lernkurve, System | ✅ |
| SenseHat: LED-Matrix | Klasse als Farbe, Konfidenzbalken, aktives Modell | ✅ |
| SenseHat: Joystick | Modell umschalten | ✅ |
| SenseHat: Umweltsensoren | Temperatur, Feuchte, Druck (+ CPU-Temp.) in InfluxDB/Grafana | ✅ |
| 2× INMP441 an ESP32 (I2S) | Firmware und Verdrahtung für Stereo auf einem Bus | ⚠️ Mic 2 bei den Messungen nicht angeschlossen |
| Varianten roh / leicht / stark, gleiche Architektur | `dsp.py` + identisches CNN | ✅ |
| Vergleich Accuracy, F1, Robustheit, Latenz | `evaluate.py`, `results/eval.md`, Grafana | ✅ |
| Live: Klasse, Konfidenz, Pegelverlauf | Grafana, LED, Konsole, PC-Monitor | ✅ |
| Bonus: Transfer Learning | `train_transfer.py` (YAMNet) | ⏳ implementiert, Ergebnis ausstehend |
| Zusätzlich: Lernkurve | `lernkurve.py`, Grafana-Zeile „Lernkurve“ | ✅ |

---

## 11 Grenzen, Erkenntnisse, Ausblick

**Grenzen**
- Der **rechte Kanal (Mikrofon 2)** war bei allen Aufnahmen nicht angeschlossen. Ausgewertet wurde nur ein Mikrofon pro ESP32.
- **Störgeräusch synthetisch** (rosa Rauschen). Echte Geräusche wie Musik, Lüfter oder Sprache können andere Ergebnisse liefern.
- **Klasse `hintergrund` unterrepräsentiert** (50 statt ~175 Aufnahmen).
- **Latenz** zum Teil gemessen, während gleichzeitig trainiert wurde (p95 erhöht). Außerdem war die CPU durch den SenseHat überhitzt.
- Aufnahmen aus wenigen Räumen und von einer Person. Die Generalisierung auf andere Umgebungen ist nicht geprüft.

**Erkenntnisse aus der Umsetzung**
- **Tote Kanäle verfälschen die Bewertung stark:** Mit dem stummen rechten Kanal lag die Accuracy anfangs bei 0.61. Das Modell sagte für Stille immer „klopfen“. Seit tote Kanäle übersprungen werden, sind es 0.97.
- **Digitale Verstärkung:** Die obersten 16 der 24 Bit des INMP441 sind sehr leise. Ein Shift von 13 statt 16 (+18 dB) nutzt den Wertebereich besser, ohne bei normaler Lautstärke zu übersteuern.
- **MQTT QoS 1** mit Duplikaterkennung über die Sequenznummer: 0 verlorene Blöcke im Normalbetrieb.

**Ausblick**
- Mikrofon 2 anschließen und Ein- gegen Zwei-Mikrofon-Training in der Lernkurve vergleichen.
- Echte Störgeräusche aufnehmen (`record --noise`) und mit Störgeräusch-Augmentierung trainieren. Das würde die Robustheit gezielt verbessern.
- Transfer Learning auswerten.
- Optional: Inferenz direkt auf dem ESP32 (TFLite Micro).

---

## 12 Befehlsreferenz

### PC (PowerShell, Ordner `C:\Users\AndiR\tinlv2\pc`)
| Befehl | Zweck |
|---|---|
| `.\robustear geraete` | alle ESP32 mit ID und Status |
| `.\robustear monitor` | Live-Fenster (Wellenform, Pegel, Spektrogramm, Erkennung) + Wiedergabe |
| `.\robustear --device auto monitor` | Gerät suchen, bei mehreren nachfragen |
| `.\robustear live --channel L --gain 30` | nur hören, Textausgabe |
| `.\robustear analyze datei.wav` | WAV prüfen (DC, Pegel, Clipping, Korrelation) |

Tasten im Monitor: `l` / `r` / `b` wählen den Wiedergabekanal, `m` schaltet stumm, `+` / `-` regelt die Lautstärke.

### Pi (PuTTY, Ordner `~/Downloads/robustear-pi`)
| Befehl | Zweck |
|---|---|
| `docker compose -f docker-compose.pi.yml up -d --build` | Dienste (neu) bauen und starten |
| `docker compose -f docker-compose.pi.yml --profile train build trainer` | Trainings-Image bauen |
| `docker compose -f docker-compose.pi.yml logs -f ml` | Log des ML-Dienstes |
| `docker compose -f docker-compose.pi.yml run --rm ml python -m robustear.record --label X --count 30` | Aufnahmen |
| `TRAIN python -m robustear.train --variant all` | Live-Modelle trainieren |
| `TRAIN python -m robustear.train_transfer` | Transfer Learning |
| `TRAIN python -m robustear.lernkurve` | Lernkurve |
| `docker compose -f docker-compose.pi.yml run --rm ml python -m robustear.evaluate` | Modellvergleich |
| `python3 tools/live.py` | Erkennung live in der Konsole |
| `python3 tools/setup_existing.py` | Grafana-Datenquelle + Dashboard (neu) einspielen |
| `docker ps` | laufende Container |

`TRAIN` = `docker compose -f docker-compose.pi.yml --profile train run --rm trainer`

### Grafana-Dashboard ändern
```bash
python3 grafana/make_dashboard.py      # erzeugt grafana/dashboards/robustear.json
python3 tools/setup_existing.py        # in Grafana importieren
```

---

## 13 Fehlersuche

| Problem | Ursache / Lösung |
|---|---|
| Grafana / InfluxDB im Browser nicht erreichbar | VPN aktiv? Ausschalten oder LAN-Zugriff erlauben. Adresse mit `http://`, nicht `https://` |
| `setup_existing.py`: Grafana-Login 401 | `GRAFANA_PASSWORD` in `.env` stimmt nicht. Zurücksetzen: `docker exec grafana grafana cli admin reset-admin-password NEU` |
| `robustear` in PowerShell nicht gefunden | mit `.\robustear` starten |
| `scp`: „Could not resolve hostname c“ | `scp` mit `C:\...` muss in PowerShell **auf dem PC** laufen, nicht in PuTTY |
| Ein Kanal „KEIN SIGNAL / alles 0“ | Mikrofon nicht angeschlossen oder L/R-Pin falsch. Tausch-Test: SD von Mic 1 lösen, L/R von Mic 2 auf GND |
| Zwei ESP32 trennen sich ständig | gleiche Geräte-ID → in menuconfig eindeutige IDs vergeben |
| Clipping / Übersteuerung | Abstand vergrößern (≥ 30 cm) oder `GAIN_SHIFT` in `main.c` erhöhen. Danach nicht mit alten Aufnahmen mischen |
| Training sehr langsam | CPU-Temperatur prüfen (Panel „Messbedingungen“), Pi kühlen. Keine zwei Trainings gleichzeitig |
| Lernkurve bricht ohne Meldung ab | Speicher voll: `sudo dmesg \| grep -i killed`. Mit `--seeds 1` oder weniger Stufen starten |
| Neue Modelle nicht aktiv | `docker compose -f docker-compose.pi.yml logs ml`. Der Dienst lädt `models/*.tflite` automatisch |
