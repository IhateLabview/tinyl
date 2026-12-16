---
title: RobustEar – Projektdokumentation
modul: TinL1 (FHNW)
autor: Andreas Ronner
datum: 2026-12-16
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
> SenseHat-LED-Matrix. Mit dem Joystick wird das aktive Modell umgeschaltet. Als Bonus wird ein
> **Transfer-Learning-Modell** (YAMNet) mit denselben Daten verglichen. Auffällige Live-Vorhersagen werden
> mit dem zugehörigen Audio (FLAC) in InfluxDB abgelegt und lassen sich im Browser anhören und als
> richtig oder falsch markieren.
>
> **Ergebnis:** Alle drei CNN-Varianten erreichen auf ungestörten Testdaten 97–98 % Accuracy, Transfer
> Learning 99 %. Mit beigemischtem Rauschen sind die **Rohdaten am robustesten** (gleichauf mit Transfer
> Learning), und starke Filterung verschlechtert die Robustheit deutlich. Für diese Geräuschklassen ist eine
> Vorverarbeitung also nicht nötig.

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

### 2.1 UML-Deployment-Diagramm

![RobustEar – UML-Deployment-Diagramm](deployment/RobustEar_Deployment.png)

Vektorversion: [deployment/RobustEar_Deployment.svg](deployment/RobustEar_Deployment.svg), neu erzeugen mit
`python docs/deployment/make_deployment.py`.

| Knoten («device») | Ausführungsumgebung / Artefakte | Kommunikation |
|---|---|---|
| **INMP441 Mic 1 + 2** | – | I2S auf einem Bus (BCLK 3, WS 5, SD 4), L/R-Pin wählt den Kanal |
| **ESP32-S3 (XIAO) × 2** | Firmware `main/main.c` (ESP-IDF 6.0) | MQTT über WLAN (QoS 1) an Mosquitto |
| **Raspberry Pi** | Docker Engine mit den Containern `mosquitto`, `influxdb`, `grafana` (bestehender Stack) sowie `robustear-bridge2`, `robustear-ml`, `robustear-sensehat` (dauerhaft) und `trainer`, `record` (bei Bedarf); Dateisystem mit `data/`, `models/`, `results/` | MQTT intern, HTTP/Flux zu InfluxDB, Volumes |
| **Sense HAT** | – | I2C/GPIO zum Container `robustear-sensehat` (privileged) |
| **Browser** | Grafana-Dashboard, Prüfseite `/clips`, Modellwahl `/model` | HTTP :3000 (Grafana), HTTP :8000 (ML-Dienst) |
| **PC (optional)** | `pc/robustear_pc.py` | MQTT (Audio mithören, Monitor) |

> [!info] Unterschiede zum Diagramm der Projektbeschreibung
> - **„Influxdb Rohdaten“ → WAV-Dateien.** Die Trainingsdaten liegen als WAV im Dateisystem des Pi
>   (Begründung im Kasten unten). InfluxDB enthält die **Live-Ergebnisse** und zu auffälligen
>   Vorhersagen das **Audio als FLAC** zum Nachprüfen.
> - **„Filter“ / „Influxdb filter“ → Funktion statt Container.** Gefiltert wird in `dsp.py`, und zwar beim
>   Training und live jeweils passend zum gewählten Modell. Eine gefilterte Kopie der Daten zu speichern ist
>   unnötig, weil sich der Filter jederzeit aus den Rohdaten neu berechnen lässt.
> - **„ML Training“ / „ML Test“** entsprechen den Containern `trainer` (train, evaluate, lernkurve) und
>   `robustear-ml` (Live-Erkennung). Die SenseHat-Anbindung läuft über einen eigenen Container.

### 2.2 Datenfluss im Überblick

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
        DB[("InfluxDB :8086<br/>robustear_ml: Live-Ergebnisse<br/>robustear_ml_audio: FLAC-Ausschnitte, 7 Tage")]
        GF["Grafana :3000"]
        FS[("data/ models/ results/<br/>WAV-Datensatz, Modelle")]
    end
    E1 -- "MQTT audio/level/status" --> MQ
    E2 -- MQTT --> MQ
    MQ --> BR --> DB --> GF
    MQ --> ML -- "prediction, clip" --> MQ
    MQ --> SE
    SE --- SH
    TR --- FS
    ML --- FS
    GF --> U["Browser"]
    U -. "Klick: Ausschnitt anhoeren/pruefen" .-> ML
    ML -. liest Ausschnitte .-> DB
    PC["PC-Tool<br/>robustear monitor"] -. MQTT .- MQ
```

**Datenfluss:**
1. Der ESP32 liest beide Mikrofone über einen I2S-Bus (Stereo, 16 kHz, 24 Bit). Er wandelt die Werte in 16 Bit um (+18 dB digitale Verstärkung) und sendet Blöcke à 1024 Frames per MQTT (QoS 1). **Auf dem ESP32 wird nicht gefiltert**, damit alle Varianten aus denselben Rohdaten entstehen.
2. Die **bridge** schreibt Pegel, Übertragungsstatistik, Vorhersagen, Messbedingungen und Evaluationsergebnisse in InfluxDB.
3. Der **ml**-Service puffert pro Gerät 1 s Audio, wendet den Filter des aktiven Modells an und klassifiziert alle 250 ms. Das Ergebnis sendet er auf `robustear/<id>/prediction`.
4. Bei auffälligen Fenstern (Klasse erkannt, Modell unsicher oder laut, aber „hintergrund“) schickt **ml** zusätzlich genau das 1-s-Fenster, das das Modell bekommen hat, **verlustfrei als FLAC** auf `robustear/<id>/clip`. Die bridge legt es in InfluxDB ab (siehe [[#8.1 Falsche Vorhersagen prüfen]]).
5. **sensehat** zeigt die Klasse auf der LED-Matrix, liest den Joystick (Modellwahl) und die Umweltsensoren.
6. **Grafana** zeigt alles live an.

> [!note] Aufteilung: Dateien für das Training, Datenbank für den Live-Betrieb
> - **Trainingsdaten** liegen als **WAV-Dateien auf dem Pi** in `data/raw/<klasse>/`. Ein Dauerstream von
>   2 × 16 000 Werten/s wären ~2.8 Mrd. Punkte pro Tag, zu viel für eine Time-Series-DB auf dem Pi. Fürs Training
>   werden zusammenhängende Fenster gebraucht, die man aus Dateien direkt liest.
> - **InfluxDB** enthält die **Live-Ergebnisse**: welches Modell aktiv ist, jede Vorhersage mit Konfidenz und Latenz,
>   die Testergebnisse der Modelle, Pegel und Messbedingungen.
> - Zusätzlich enthält sie **kurze Audio-Ausschnitte** zu auffälligen Vorhersagen (FLAC, verlustfrei, ~13 KB je Sekunde
>   statt 64 KB). Sie dienen nur zum **Nachprüfen**: Man sieht im Verlauf eine falsche Erkennung, klickt darauf und hört,
>   was das Modell gehört hat. Verlustbehaftete Formate (MP3/Opus) wären kleiner, würden aber wie ein zusätzlicher
>   Filter wirken und den Vergleich „roh vs. gefiltert“ verfälschen.

### 2.3 Ablauf einer Live-Erkennung

```mermaid
sequenceDiagram
    autonumber
    participant ESP as ESP32
    participant MQ as Mosquitto
    participant ML as robustear-ml
    participant BR as bridge
    participant DB as InfluxDB
    participant GF as Grafana / Browser
    participant SH as SenseHat
    ESP->>MQ: robustear/ID/audio (1024 Frames, ~15.6/s)
    MQ->>ML: Audioblock -> Ringpuffer (1.5 s)
    loop alle 250 ms
        ML->>ML: 1-s-Fenster, Filter des aktiven Modells, Log-Mel, TFLite
        ML->>MQ: robustear/ID/prediction (Klasse, Konfidenz, Latenz)
        MQ->>BR: prediction
        BR->>DB: Measurement prediction [device, model]
        MQ->>SH: prediction -> Farbe auf der LED-Matrix
        opt auffällig (erkannt / unsicher / laut)
            ML->>MQ: robustear/ID/clip (FLAC, Base64)
            MQ->>BR: clip
            BR->>DB: audio_clip (Metadaten) + audio (Bucket _audio)
        end
    end
    GF->>DB: Flux-Abfragen (1 s Refresh)
    GF->>ML: Klick: /clips?dev=..&t=..
    ML->>DB: Ausschnitt lesen -> WAV im Browser
    GF->>ML: /review (richtig/falsch)
    ML->>MQ: robustear/ml/review
    MQ->>BR: review
    BR->>DB: Measurement review
```

Modellwechsel: Joystick oder `/model/<name>` → `robustear/control/model` (retained) → der ML-Dienst schaltet um
und meldet `robustear/ml/active` → Grafana zeigt das neue Modell mit seinen Testergebnissen.

### 2.4 MQTT-Topics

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
| `robustear/<id>/clip` | ml → bridge | Audio-Ausschnitt zu einer Vorhersage: FLAC (Base64), Klasse, Konfidenz, Grund |
| `robustear/ml/review` | ml (Prüfseite) → bridge | Prüfergebnis: vorhergesagt, tatsächlich, richtig 1/0 |

### 2.5 InfluxDB-Measurements (Bucket `robustear_ml`)

| Measurement | Tags | Felder |
|---|---|---|
| `prediction` | device, model | class, confidence, p_<klasse>, latency_ms, rms_db |
| `active_model` | – | model, available |
| `model_eval` | model, snr | accuracy, f1, robustness, latency_ms, n_test |
| `learning_curve` | model, n_clips | accuracy, acc_std, f1, acc_10db, acc_0db |
| `audio_clip` | device, model, reason | class, confidence, rms_db, bytes |
| `review` | device, model | predicted, truth, correct |
| `level`, `stream`, `esp_status`, `env` | device / source | Pegel, Übertragung, online, Messbedingungen |

Bucket **`robustear_ml_audio`** (legt die bridge selbst an, Aufbewahrung 7 Tage): `audio` [device] mit data (FLAC, Base64), codec, sr, channels.
`prediction`, `audio_clip`, `audio` und `review` haben **denselben Zeitstempel** (ms) und lassen sich so einander zuordnen.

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
│   │   ├── live.py           ML-Dienst: Live-Erkennung + HTTP-API :8000 (/model, /clips, /review)
│   │   ├── clipstore.py      Audio-Ausschnitte: FLAC kodieren, aus InfluxDB lesen
│   │   ├── bridge.py         MQTT -> InfluxDB
│   │   └── sensehat.py       LED-Matrix, Joystick, Umweltsensoren
│   ├── grafana/              Dashboard (make_dashboard.py erzeugt robustear.json)
│   └── tools/                setup_existing.py (Grafana-Import), live.py (Konsolen-Anzeige)
├── pc/                       PC-Werkzeug: monitor, geraete, live, record, fetch, analyze
├── docs/                     diese Dokumentation
│   └── deployment/           UML-Deployment-Diagramm (SVG/PNG + Generator)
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
scp -r C:\Users\AndiR\tinlv2\robustear-pi\ml andi@192.168.1.55:~/Downloads/robustear-pi/
scp -r C:\Users\AndiR\tinlv2\robustear-pi\grafana andi@192.168.1.55:~/Downloads/robustear-pi/
scp C:\Users\AndiR\tinlv2\robustear-pi\docker-compose.pi.yml andi@192.168.1.55:~/Downloads/robustear-pi/
```
Danach auf dem Pi:
```bash
docker compose -f docker-compose.pi.yml up -d --build    # Code steckt im Image -> Rebuild noetig
python3 tools/setup_existing.py                          # nur wenn sich das Dashboard geaendert hat
docker logs robustear-bridge2 2>&1 | grep -i bucket      # "Bucket robustear_ml_audio angelegt"
```
Im Dashboard oben die Variable **„Pi-Adresse“** auf `192.168.1.55` setzen und speichern.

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
| Modellwahl | Joystick links/rechts oder `http://192.168.1.55:8000` | LED zeigt kurz R/L/S/T, Grafana-Kopf zeigt Modell + Testergebnis |
| Audio-Ausschnitte | ein paarmal klatschen, dann Tabelle „Gespeicherte Audio-Ausschnitte“ | Zeilen mit Grund `erkannt`; Klick spielt das Audio ab |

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
| Transfer Learning (Bonus) | `TRAIN python -m robustear.train_transfer` | `models/transfer.tflite` (braucht beim ersten Mal Internet für YAMNet) |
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

### Transfer Learning (Bonus)
YAMNet (Google, vortrainiert auf AudioSet: ~2 Mio. Clips, 521 Klassen) wird **eingefroren** und liefert pro
0.48 s ein 1024-dimensionales Embedding. Über das 1-s-Fenster gemittelt, geht es in einen kleinen, neu
trainierten Kopf: Dense 256 + ReLU → Dropout 0.3 → Dense 4 + Softmax. Eingang ist die leicht gefilterte
Wellenform (`--filter` wählbar). Train/Val/Test-Aufteilung und Augmentierung sind dieselben wie bei den CNNs.
YAMNet und Kopf werden zu **einem** TFLite-Modell zusammengesetzt. Danach wird automatisch geprüft, ob TFLite
und TensorFlow dasselbe Ergebnis liefern.

### Evaluation: was wird gemessen?
| Kennzahl | Messung |
|---|---|
| Accuracy, Macro-F1 | Testaufnahmen, die das Modell nie gesehen hat |
| Robustheit | Störgeräusch bei 20 / 10 / 5 / 0 dB SNR beigemischt; Kennzahl = mittlere Accuracy |
| Latenz | Median und p95 pro 1-s-Fenster: Filter + Merkmale + TFLite-Inferenz auf dem Pi |

---

## 8 Live-Betrieb

### 8.0 Werkzeuge für Live-Tests (Übersicht)

> [!tip] Empfohlener Ablauf für einen Live-Test
> 1. **Grafana** im Browser öffnen: `http://192.168.1.55:3000/d/robustear`
> 2. **Modell wählen** mit dem Joystick oder auf `http://192.168.1.55:8000`
> 3. Geräusche machen und Klasse, Konfidenz und Pegel in Grafana und auf der LED-Matrix beobachten
> 4. Bei einer **falschen Erkennung** im Klassenverlauf auf die Stelle klicken → Prüfseite → anhören → richtig/falsch
> 5. Zum Vergleich auf ein anderes Modell umschalten und dasselbe Geräusch wiederholen

**Im Browser** (PC, Handy oder Tablet im selben Netz)

| Werkzeug | Adresse | Wofür |
|---|---|---|
| **Grafana-Dashboard** | `http://192.168.1.55:3000/d/robustear` | Hauptansicht. Kopf: aktives Modell + Testergebnis (Accuracy, F1, Robustheit, Latenz) + Anteil live richtig. Pro ESP32: erkannte Klasse (farbig), Konfidenz, Wahrscheinlichkeit je Klasse, Pegel L/R, Zustand (online, Latenz, Verluste), Klassenverlauf (Klick = Audio), Pegelverlauf, Tabelle der Audio-Ausschnitte. Darunter Modellvergleich, Lernkurve, System |
| **ML-Dienst: Modellwahl** | `http://192.168.1.55:8000` | große Knöpfe für Rohdaten / leicht / stark / Transfer, zuletzt erkannte Klasse (aktualisiert alle 2 s). Gut fürs Handy |
| Modell direkt setzen | `http://192.168.1.55:8000/model/raw` (`light`, `strong`, `transfer`) | ein Link pro Modell, z. B. als Lesezeichen |
| **Prüfseite** | `http://192.168.1.55:8000/clips` | gespeicherte Audio-Ausschnitte der letzten Stunde: Wellenform, abspielen, „richtig“ / „war: …“ markieren, optional als Trainingsaufnahme speichern. Filter nach Gerät und Grund |
| Prüfseite zu einem Zeitpunkt | `http://192.168.1.55:8000/clips?dev=esp32s3-01&t=<ms>` | öffnet Grafana per Klick automatisch |
| **Status (JSON)** | `http://192.168.1.55:8000/status` | aktives Modell, geladene Modelle, je ESP32 Abtastrate, verlorene Blöcke, Sekunden seit dem letzten Empfang, letzte Vorhersage |
| InfluxDB-Oberfläche | `http://192.168.1.55:8086` → Data Explorer | Rohwerte ansehen (Bucket `robustear_ml`), z. B. `prediction`, `audio_clip`, `review` |

**Auf dem Pi** (PuTTY, Ordner `~/Downloads/robustear-pi`)

| Werkzeug | Befehl | Wofür |
|---|---|---|
| **Konsolen-Live** | `python3 tools/live.py` | eine Zeile pro Erkennung: Gerät, Modell, Klasse, Konfidenz-Balken, Pegel, Latenz. „hintergrund“ nur bei Wechsel |
| nur ein Gerät | `python3 tools/live.py esp32s3-02` | |
| jede Zeile | `python3 tools/live.py --alle` | auch jedes „hintergrund“-Fenster |
| MQTT roh mitlesen | `docker exec mosquitto mosquitto_sub -v -t 'robustear/#' -T 'robustear/+/audio'` | alle Nachrichten außer dem binären Audio (Vorhersagen, Pegel, Status, Modellwahl) |
| nur Vorhersagen | `docker exec mosquitto mosquitto_sub -v -t 'robustear/+/prediction'` | JSON mit allen Wahrscheinlichkeiten |
| Modell per MQTT setzen | `docker exec mosquitto mosquitto_pub -r -t robustear/control/model -m strong` | wie Joystick |
| Logs ML-Dienst | `docker logs -f robustear-ml` | geladene Modelle, Fehler, gespeicherte Trainingsclips |
| Logs Bridge | `docker logs -f robustear-bridge2` | Schreiben in InfluxDB, Audio-Bucket |
| Container-Status | `docker ps` | laufen `robustear-ml`, `-bridge2`, `-sensehat`? |
| CPU-Temperatur | `vcgencmd measure_temp` | Überhitzung prüfen (> 80 °C) |

**Am Sense HAT**

| Element | Bedeutung |
|---|---|
| LED-Farbe | erkannte Klasse; Helligkeit ~ Konfidenz, gedimmt unter 60 % |
| unterste LED-Zeile | Konfidenzbalken |
| Pixel oben rechts | aktives Modell: orange = Rohdaten, blau = leicht, violett = stark, gelb = Transfer |
| Joystick links/rechts | Modell wechseln (LED zeigt kurz R / L / S / T; rot = Modell fehlt) |
| Joystick Mitte / oben / unten | aktives Modell anzeigen / Helligkeit |

**Am PC** (PowerShell, Ordner `C:\Users\AndiR\tinlv2\pc`, optional)

| Werkzeug | Befehl | Wofür |
|---|---|---|
| **Monitor** | `.\robustear monitor` | Fenster mit Wellenform L/R, Pegel, Spektrogramm, Erkennung des Pi und **Ton über die PC-Lautsprecher**. Tasten: `l`/`r`/`b` Kanal, `m` stumm, `+`/`-` Lautstärke |
| Gerät wählen | `.\robustear --device esp32s3-02 monitor` oder `--device auto` | bei zwei ESP32 |
| Geräte finden | `.\robustear geraete` | alle ESP32 mit ID, Status, Blöcke/s |
| nur hören | `.\robustear live --channel L --gain 30` | Ton + Textausgabe, ohne Fenster |
| WAV prüfen | `.\robustear analyze datei.wav` | DC-Offset, Pegel, Clipping, Kanal-Korrelation |

**Modell umschalten:** Joystick links/rechts (die LED zeigt kurz R, L, S oder T), die Links im Dashboard oder
`http://192.168.1.55:8000/model/<raw|light|strong|transfer>`.

> [!note] Wo wird gerechnet?
> Die Erkennung läuft **auf dem Pi** im Container `robustear-ml`. Grafana, das PC-Tool und die Konsole
> zeigen nur die Ergebnisse an, die der Pi per MQTT veröffentlicht.

> [!important] Grafana-Variable `pihost`
> Die Links zur Modellwahl und zur Prüfseite verwenden oben im Dashboard das Feld **„Pi-Adresse“**.
> Dort `192.168.1.55` eintragen und das Dashboard speichern.

### 8.1 Falsche Vorhersagen prüfen

**Ablauf**
1. Im Verlauf „Erkannte Klassen“ fällt eine falsche Erkennung auf, z. B. „klopfen“, obwohl geklatscht wurde.
2. **Klick auf die Stelle** → „Audio zu diesem Zeitpunkt anhören und prüfen“. Alternativ eine Zeile in der Tabelle
   „Gespeicherte Audio-Ausschnitte“ anklicken.
3. Die Prüfseite öffnet sich beim passenden Ausschnitt. Sie zeigt Wellenform, Audio-Player, Modell, Klasse,
   Konfidenz, Pegel und den Grund der Speicherung.
4. Mit **„richtig“** oder **„war: <klasse>“** markieren. Das Ergebnis geht als `review` in InfluxDB.
   Optional speichert ein Häkchen den Ausschnitt gleich als **neue Trainingsaufnahme** in `data/raw/<klasse>/`.
   Beim nächsten Training wird er automatisch der Train-, Val- oder Testmenge zugeteilt.

**Welche Fenster werden gespeichert?** (`AUDIO_STORE=events`, Standard)

| Grund | Bedingung | typischer Fehler |
|---|---|---|
| `erkannt` | Klasse ≠ hintergrund | Fehlalarm oder Verwechslung |
| `unsicher` | Konfidenz < 0.6 | Modell schwankt |
| `laut` | als hintergrund erkannt, aber ≥ 10 dB über dem Grundrauschen | **verpasstes** Geräusch |

Begrenzung: höchstens 1 Ausschnitt pro Sekunde und 30 pro Minute und Gerät. Größe ~13 KB/s (FLAC, Stereo mit stummem
Kanal), im ungünstigsten Fall ~0.5 GB pro Tag und Gerät. Nach 7 Tagen löscht InfluxDB die Audiodaten selbst
(`AUDIO_RETENTION_DAYS`). Die Metadaten und Prüfergebnisse bleiben im Haupt-Bucket. `AUDIO_STORE=off` schaltet das
Speichern ab, `all` speichert jedes Fenster.

> [!warning] „Live geprüft“ ist keine Zufallsstichprobe
> Geprüft werden nur gespeicherte, also auffällige Fenster. Der Anteil „richtig“ ist deshalb eher **pessimistisch**
> und nicht direkt mit der Test-Accuracy vergleichbar. Er zeigt, wie zuverlässig ein Modell in der echten Umgebung ist,
> und hilft, typische Fehler zu finden.

---

## 9 Ergebnisse

### 9.1 Modellvergleich (Stand 16.12.2026)
Datensatz: 575 Aufnahmen à 1.5 s (je ~175 für klatschen, klopfen und pfeifen; 50 für hintergrund). Testmenge: 116 Fenster
aus Aufnahmen, die kein Modell beim Training gesehen hat. Störgeräusch: synthetisches rosa Rauschen.
Die Latenz wurde gemessen, während kein Training lief.

| Modell | Accuracy | Macro-F1 | Robustheit (Ø 20…0 dB) | Latenz (Median) |
|---|---|---|---|---|
| Rohdaten | 0.974 | 0.955 | **0.767** | **1.1 ms** |
| leicht gefiltert | 0.974 | 0.955 | 0.692 | 1.5 ms |
| stark gefiltert | 0.983 | 0.969 | 0.621 | 5.4 ms |
| Transfer Learning (YAMNet) | **0.991** | **0.984** | 0.765 | 7.1 ms |

**Accuracy bei Störgeräusch (SNR)**

| Modell | ohne | 20 dB | 10 dB | 5 dB | 0 dB |
|---|---|---|---|---|---|
| Rohdaten | 0.974 | **0.966** | **0.819** | 0.690 | 0.595 |
| leicht gefiltert | 0.974 | **0.966** | 0.750 | 0.612 | 0.440 |
| stark gefiltert | 0.983 | 0.681 | 0.621 | 0.560 | **0.621** |
| Transfer Learning | **0.991** | 0.948 | 0.767 | **0.724** | **0.621** |

**Interpretation**
1. **Ohne Störung sind alle CNN-Varianten gleichwertig.** 0.974 zu 0.983 entspricht einem von 116 Testfenstern. Das CNN lernt die Unterschiede auch aus Rohdaten. Transfer Learning ist mit einem Fehler auf 116 Fenster am besten.
2. **Mit Störgeräusch gilt: je stärker gefiltert, desto schlechter.** Schon bei 20 dB fällt „stark“ auf 0.68. Rauschunterdrückung und Normalisierung verändern das Signal, sobald Rauschen dazukommt, und diese Verzerrung kennt das Modell aus dem Training nicht. Der leichte Hochpass schadet bei 10–0 dB ebenfalls.
3. **Transfer Learning ist ähnlich robust wie Rohdaten** (0.765 vs. 0.767), aber bei starkem Rauschen (5 dB) am besten. YAMNet hat auf realen, verrauschten Aufnahmen gelernt. Bei mittlerem Rauschen (10 dB) ist das kleine Rohdaten-CNN besser.
4. **Latenz:** Alle Modelle liegen weit unter dem Analyseintervall von 250 ms. Rohdaten sind am schnellsten, weil kein Filter gerechnet wird. Transfer Learning ist trotz ~3.7 Mio. Parametern mit 7 ms noch problemlos echtzeitfähig. Das Modell ist aber ~15 MB groß, das CNN ~100 KB, und läuft deshalb nicht auf dem ESP32.

> [!success] Antwort auf die Fragestellung
> Für diese vier Klassen braucht es **keine Vorverarbeitung**: Das CNN auf Rohdaten ist gleich genau, am robustesten
> und am schnellsten. Starke Filterung bringt ohne Störung nichts und schadet mit Störung. Transfer Learning
> lohnt sich, wenn höchste Genauigkeit gefragt ist und Rechenleistung sowie Speicher vorhanden sind.

### 9.2 Lernkurve (Zusatz, Stichprobe)
Erster Lauf, Rohdaten, Mittel aus 2 Seeds, 116 Testfenster:

| Aufnahmen pro Klasse (Train) | 5 | 10 | 20 | 40 |
|---|---|---|---|---|
| Accuracy (raw) | 0.79 | 0.78 | 0.97 | 0.97 |
| Accuracy bei 10 dB (raw) | 0.38 | 0.30 | 0.69 | 0.73 |

Ab etwa **20 Aufnahmen pro Klasse (30 s Audio)** ist die Accuracy auf ungestörten Daten gesättigt. Mehr Daten verbessern
vor allem noch die Robustheit gegenüber Störgeräuschen.

Die Lernkurve ist eine freiwillige Ergänzung und nicht Teil der Anforderungen. Ausgewertet wurde nur dieser erste
Lauf mit Rohdaten.

> [!todo] Ergänzen
> Konfusionsmatrizen aus `results/eval.md` übernehmen.

### 9.3 Live-Prüfung
Live-Vorhersagen pro Modell sind in InfluxDB gespeichert (Measurement `prediction`, z. B. 3 Tage: ~11 500 Fenster mit
„leicht gefiltert“ auf zwei ESP32). Seit dem 16.12.2026 werden auffällige Fenster mit Audio gespeichert und
können geprüft werden. Der Anteil richtig geprüfter Ausschnitte erscheint im Dashboard („live geprüft“) und im
Balkendiagramm „Testdaten vs. live geprüft“.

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
| Nutzer wählt Modell (roh, leicht, stark, Transfer) | Joystick, Grafana-Links, `/model/<name>`; Grafana zeigt Testergebnis des aktiven Modells | ✅ |
| Vergleichsergebnisse als Panels | Zeile „Modellvergleich“ (Accuracy/F1, Robustheit, Latenz, Tabelle, Test vs. live) | ✅ |
| UML-Deployment-Diagramm | [[#2.1 UML-Deployment-Diagramm]] | ✅ |
| Deployment-Diagramm: Rohdaten → InfluxDB, ML Test → Grafana | Live-Ergebnisse + Audio-Ausschnitte (FLAC) in InfluxDB, Prüfseite; Trainingsdaten bewusst als WAV-Dateien (Begründung in Kapitel 2) | ✅ angepasst |
| Bonus: Transfer Learning | `train_transfer.py` (YAMNet), Accuracy 0.991 | ✅ |
| Zusätzlich: Lernkurve | `lernkurve.py`, Grafana-Zeile „Lernkurve“ | ✅ (Zusatz, Stichprobe mit Rohdaten) |
| Zusätzlich: Fehlvorhersagen prüfen | Audio-Ausschnitte (FLAC) in InfluxDB, Prüfseite, `review` | ✅ |

---

## 11 Grenzen, Erkenntnisse, Ausblick

**Grenzen**
- Der **rechte Kanal (Mikrofon 2)** war bei allen Aufnahmen nicht angeschlossen. Ausgewertet wurde nur ein Mikrofon pro ESP32.
- **Störgeräusch synthetisch** (rosa Rauschen). Echte Geräusche wie Musik, Lüfter oder Sprache können andere Ergebnisse liefern.
- **Klasse `hintergrund` unterrepräsentiert** (50 statt ~175 Aufnahmen).
- **Testmenge klein** (116 Fenster): Ein Fenster entspricht 0.9 Prozentpunkten. Unterschiede unter ~2 % sind nicht aussagekräftig.
- **CPU-Temperatur:** Der SenseHat über der CPU heizt den Pi auf (bis ~90 °C beim Training), was die Latenz beeinflussen kann.
- Aufnahmen aus wenigen Räumen und von einer Person. Die Generalisierung auf andere Umgebungen ist nicht geprüft.

**Erkenntnisse aus der Umsetzung**
- **Tote Kanäle verfälschen die Bewertung stark:** Mit dem stummen rechten Kanal lag die Accuracy anfangs bei 0.61. Das Modell sagte für Stille immer „klopfen“. Seit tote Kanäle übersprungen werden, sind es 0.97.
- **Digitale Verstärkung:** Die obersten 16 der 24 Bit des INMP441 sind sehr leise. Ein Shift von 13 statt 16 (+18 dB) nutzt den Wertebereich besser, ohne bei normaler Lautstärke zu übersteuern.
- **MQTT QoS 1** mit Duplikaterkennung über die Sequenznummer: 0 verlorene Blöcke im Normalbetrieb.

**Ausblick**
- Mikrofon 2 anschließen und Ein- gegen Zwei-Mikrofon-Training in der Lernkurve vergleichen.
- Echte Störgeräusche aufnehmen (`record --noise`) und mit Störgeräusch-Augmentierung trainieren. Das würde die Robustheit gezielt verbessern.
- Fehler aus der Live-Prüfung gezielt als Trainingsdaten übernehmen (Häkchen auf der Prüfseite) und neu trainieren.
- Transfer Learning mit Rohdaten statt leicht gefiltertem Eingang vergleichen (`--filter raw`).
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
| Browser `http://192.168.1.55:8000/clips` | gespeicherte Ausschnitte anhören und prüfen |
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
| Tabelle „Gespeicherte Audio-Ausschnitte“ bleibt leer | Ausschnitte gibt es erst ab diesem Update und nur bei auffälligen Fenstern. Bridge-Log prüfen: `docker logs robustear-bridge2 \| grep -i bucket` |
| Bridge: „Bucket … konnte nicht angelegt werden“ | Token ohne Rechte zum Anlegen. In InfluxDB (`:8086` → Buckets) `robustear_ml_audio` mit 7 Tagen Aufbewahrung von Hand anlegen |
| Prüfseite: „Audio nicht mehr vorhanden“ | älter als `AUDIO_RETENTION_DAYS` (7 Tage). Metadaten und Prüfergebnisse bleiben erhalten |
| Klick in Grafana öffnet falsche Adresse | Dashboard-Variable „Pi-Adresse“ (`pihost`) auf `192.168.1.55` setzen und speichern |
