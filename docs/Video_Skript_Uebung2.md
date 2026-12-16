---
title: RobustEar – Video-Skript Übung 2 (MAS Automation Management)
autor: Andreas Ronner
dauer: ca. 8–9 Minuten (Vorgabe 5–10 min)
---

# RobustEar – Video-Skript für Übung 2

> [!abstract] Ziel des Videos
> Technische Führung durch alle Teilsysteme, Demonstration der Funktion, mündlich kommentiert (Vorgabe: 5–10 Minuten,
> Handyvideo oder Teams-Aufzeichnung reicht). Jede Szene ist einem Bewertungskriterium zugeordnet, damit nichts fehlt.

---

## 1 Abdeckung der Kriterien

| Kriterium (Rahmenbedingungen) | Wie RobustEar es erfüllt | Szene |
|---|---|---|
| **Funktion** – erkennbarer Zweck, demonstrierbar | Geräusche (Klatschen, Klopfen, Pfeifen) werden live erkannt; Vergleich: Wie viel Filterung braucht ein ML-Modell? | 1, 5 |
| **Integration** – ≥ 2 Teilsysteme mit definierter Schnittstelle | 8 Teilsysteme: 2× ESP32, Mosquitto, ML-Dienst (inkl. REST-API und Prüfseite), Bridge, InfluxDB, Grafana, SenseHat-Dienst; optional PC-Tool | 2, 3 |
| **Kommunikation** – ≥ 2 Protokolle, eines webbasiert | **MQTT** (ESP32 ↔ Pi, Dienste untereinander), **HTTP/REST** (ML-Dienst-API `/model`, `/status`, `/clips`, `/review`; InfluxDB-HTTP-API; Grafana), dazu I2S (Mikrofon), I2C (SenseHat) | 2, 3 |
| **Eigenständige Systeme** – definierte Schnittstellen, nicht unnötig abhängig | jeder Dienst ein eigener Docker-Container, gekoppelt nur über MQTT-Topics und HTTP; Neustart eines Dienstes stoppt die anderen nicht | 3d |
| **Visualisierung** – Dashboard mit relevanten Infos | Grafana: Klasse, Konfidenz, Wahrscheinlichkeiten, Pegel, Zustand, Modellvergleich | 4 |
| **Dynamik** – Änderungen automatisch sichtbar | Grafana aktualisiert jede Sekunde; Modellwechsel und Prüfergebnisse erscheinen sofort | 5 |
| **Smartphone** – mind. eine Funktion | Modellwahl, Dashboard und Prüfseite (Audio anhören, richtig/falsch) auf dem Handy | 5b, 5c |
| **Zusatz** – technisch/kreativ | Edge-ML mit 4 Modellen inkl. Transfer Learning, Audio-Ausschnitte als FLAC in der Datenbank, Rückmeldung richtig/falsch | 5c, 6 |
| FHNW-Broker (optional, 2 P.) | ⚠️ **noch nicht umgesetzt** – siehe Abschnitt 5 | – |
| Teamarbeit | ⚠️ selbst eintragen: Einzel- oder Teamarbeit, ggf. zusätzliches Teilsystem pro Mitglied | 1 |

---

## 2 Vorbereitung (vor der Aufnahme)

- [ ] Beide ESP32 eingeschaltet, `.\robustear geraete` zeigt `esp32s3-01` und `esp32s3-02` online
- [ ] `docker ps` auf dem Pi: `robustear-ml`, `robustear-bridge2`, `robustear-sensehat`, `mosquitto`, `influxdb`, `grafana` laufen
- [ ] Alle 4 Modelle trainiert (`http://192.168.1.55:8000` zeigt keine grauen Knöpfe)
- [ ] Grafana `http://192.168.1.55:3000/d/robustear` offen, Zeitraum **letzte 2 Minuten**, Variable „Pi-Adresse“ = `192.168.1.55`
- [ ] Smartphone im **selben WLAN**, Lesezeichen `http://192.168.1.55:8000` und `…/clips`
- [ ] PuTTY offen im Ordner `~/Downloads/robustear-pi`
- [ ] Deployment-Diagramm `docs/deployment/RobustEar_Deployment.png` geöffnet
- [ ] Ruhige Umgebung; ein Handy filmt den Aufbau (ESP32 + Pi mit LED-Matrix)
- [ ] Bildschirmaufnahme: Teams-Aufzeichnung, OBS oder Windows `Win + Alt + R`

**Tipp:** Ein ESP32 nah am Geschehen reicht für die Demo; der zweite darf weiterlaufen. Kurze Geräusche wie Klatschen sieht man am
besten im **Klassenverlauf**; für die große Anzeige lieber 2–3 s pfeifen.

---

## 3 Drehbuch

Sprechtext ist Hochdeutsch und so geschrieben, dass er frei gesprochen werden kann (~130 Wörter pro Minute).

### Szene 1 – Einleitung und Zweck · 0:00–0:45
**Bild:** Handykamera auf den Aufbau (ESP32 mit Mikrofon, Raspberry Pi mit Sense HAT), danach Titelfolie oder Dashboard.

> „Hallo, ich bin Andreas Ronner und zeige mein Projekt **RobustEar**. RobustEar erkennt Geräusche – Klatschen, Klopfen und
> Pfeifen – in Echtzeit mit Machine Learning. Die eigentliche Frage dahinter: Muss man Audiodaten zuerst filtern, damit ein
> Modell zuverlässig funktioniert, oder geht es auch mit Rohdaten? Dafür laufen vier Modelle mit unterschiedlicher
> Vorverarbeitung, und ich kann live zwischen ihnen umschalten – am Gerät, im Dashboard oder mit dem Smartphone.
> Im Video zeige ich zuerst die Architektur, dann die einzelnen Teilsysteme und danach die Funktion in der Demonstration.“

### Szene 2 – Architektur und Schnittstellen · 0:45–2:00
**Bild:** Deployment-Diagramm, mit der Maus den Datenfluss von links nach rechts zeigen.

> „Hier das Deployment-Diagramm. Links die Hardware: **zwei ESP32-S3**, jeder mit einem I2S-MEMS-Mikrofon. Die ESP32 senden
> das Audio über WLAN per **MQTT** an den Raspberry Pi.
> Auf dem Pi läuft alles in **Docker**, jeder Dienst in einem eigenen Container: der MQTT-Broker **Mosquitto**, der
> **ML-Dienst**, der die Geräusche erkennt, eine **Bridge**, die alle Ergebnisse in die Zeitreihendatenbank **InfluxDB**
> schreibt, **Grafana** als Dashboard und ein Dienst für den **Sense HAT** mit LED-Matrix und Joystick.
> Rechts der Benutzer: Browser oder Smartphone greifen per **HTTP** auf Grafana und auf die REST-Schnittstelle des ML-Dienstes zu.
> Ich verwende also zwei Hauptprotokolle: **MQTT** für die Geräte und die Dienste untereinander und **HTTP/REST** fürs Web.
> Dazu kommen auf Hardware-Ebene I2S für das Mikrofon und I2C für den Sense HAT.“

### Szene 3 – Technische Führung durch die Teilsysteme · 2:00–4:30

**3a ESP32 und MQTT · 2:00–2:40**
**Bild:** Kamera auf ESP32 + Mikrofon; dann PuTTY:
```bash
docker exec mosquitto mosquitto_sub -v -t 'robustear/#' -T 'robustear/+/audio'
```
> „Die Firmware auf dem ESP32 ist in C mit ESP-IDF geschrieben. Sie liest das Mikrofon mit 16 kHz und sendet etwa 16 Audioblöcke
> pro Sekunde auf das Topic `robustear/<Geräte-ID>/audio`. Zusätzlich gibt es Pegel- und Statusmeldungen – die sieht man hier
> live im Broker. Jedes Gerät hat eine eigene ID, deshalb lassen sich beliebig viele ESP32 anschließen.“

**3b ML-Dienst und REST-Schnittstelle · 2:40–3:20**
**Bild:** Browser `http://192.168.1.55:8000/status`, danach `http://192.168.1.55:8000`
> „Der ML-Dienst abonniert die Audioblöcke, hält pro Gerät die letzte Sekunde im Speicher und klassifiziert alle 250
> Millisekunden. Das Ergebnis – Klasse, Konfidenz, Latenz – veröffentlicht er wieder per MQTT. Zusätzlich hat er eine
> **REST-Schnittstelle**: `/status` liefert den Zustand als JSON, über `/model` wählt man das aktive Modell, und `/clips`
> ist eine Prüfseite, zu der ich gleich komme.“

**3c Bridge und InfluxDB · 3:20–3:50**
**Bild:** InfluxDB `http://192.168.1.55:8086` → Data Explorer → Measurement `prediction` als Tabelle
> „Die Bridge schreibt alles, was über MQTT kommt, in InfluxDB: jede Vorhersage mit allen Wahrscheinlichkeiten, Pegel,
> Messbedingungen vom Sense HAT und die Testergebnisse der Modelle. Bei auffälligen Vorhersagen wird auch das zugehörige
> Audio verlustfrei als FLAC gespeichert – damit kann man Fehler später nachhören.“

**3d Eigenständige Systeme · 3:50–4:30**
**Bild:** PuTTY `docker ps`, dann `docker restart robustear-ml`, gleichzeitig Grafana sichtbar
> „Alle Dienste sind unabhängig: Sie kennen sich nicht direkt, sondern nur die MQTT-Topics und HTTP-Endpunkte. Wenn ich
> zum Beispiel den ML-Dienst neu starte, laufen Pegelanzeige, Datenbank und Dashboard weiter. Nach wenigen Sekunden ist die
> Erkennung wieder da und übernimmt das zuletzt gewählte Modell, weil die Auswahl als *retained message* im Broker liegt.“

### Szene 4 – Dashboard (Visualisierung) · 4:30–5:15
**Bild:** Grafana `http://192.168.1.55:3000/d/robustear`, von oben nach unten scrollen
> „Das Grafana-Dashboard zeigt oben das aktive Modell mit seinen Testergebnissen – Accuracy, F1, Robustheit und Latenz.
> Darunter pro ESP32 ein eigener Block: die erkannte Klasse in Farbe, die Konfidenz, die Wahrscheinlichkeit jeder Klasse,
> der Pegel, der Zustand der Verbindung und der Verlauf. Weiter unten der Vergleich aller Modelle und Systemwerte wie Latenz
> und Temperatur. Das Dashboard aktualisiert sich jede Sekunde automatisch.“

### Szene 5 – Demonstration · 5:15–7:45

**5a Live-Erkennung · 5:15–6:00**
**Bild:** geteilter Bildschirm oder Schnitt: Grafana + Handykamera auf LED-Matrix
**Aktion:** klatschen, klopfen, 3 s pfeifen, dann Ruhe
> „Jetzt die Funktion: Ich klatsche … das wird als Klatschen erkannt, im Dashboard grün, auf der LED-Matrix rot.
> Klopfen … und Pfeifen – hier mit fast 100 Prozent Sicherheit. Bei Ruhe zeigt das System ‚Hintergrund‘ und die LED geht aus.
> Unten auf der LED sieht man die Konfidenz als Balken.“

**5b Modell wechseln – Joystick und Smartphone · 6:00–6:45**
**Bild:** Kamera auf Joystick, dann Smartphone (Bildschirmaufnahme oder abfilmen) mit `http://192.168.1.55:8000`
> „Das aktive Modell wechsle ich mit dem Joystick – die LED zeigt kurz den Buchstaben, hier ‚S‘ für stark gefiltert.
> Dasselbe geht mit dem **Smartphone**: Ich tippe auf ‚Transfer Learning‘ … und sofort ändert sich im Dashboard das aktive
> Modell und seine Testwerte. Alle drei Wege – Joystick, Dashboard und Handy – schreiben auf dasselbe MQTT-Topic.“

**5c Falsche Vorhersage prüfen – auf dem Smartphone · 6:45–7:45**
**Bild:** Grafana Klassenverlauf → auf einen Balken klicken → Prüfseite; dann dieselbe Seite auf dem Handy
> „Wenn das Modell etwas falsch erkennt, klicke ich im Verlauf auf die Stelle. Es öffnet sich die Prüfseite mit genau der
> Sekunde Audio, die das Modell gehört hat. Ich kann sie anhören … und markieren: richtig oder – wie hier – ‚war eigentlich
> Klopfen‘. Das Ergebnis landet in der Datenbank, und oben im Dashboard sieht man, wie viele live geprüfte Vorhersagen
> richtig waren. Das funktioniert genauso auf dem Smartphone. Auf Wunsch wird der Ausschnitt direkt als neue
> Trainingsaufnahme gespeichert.“

### Szene 6 – Ergebnis und Fazit · 7:45–8:45
**Bild:** Grafana-Zeile „Modellvergleich“ (Balkendiagramme)
> „Zum Ergebnis: Ohne Störgeräusche erkennen alle Modelle rund 97 bis 99 Prozent richtig. Mit Rauschen ist das Modell auf
> **Rohdaten am robustesten**, starke Filterung verschlechtert die Erkennung sogar. Transfer Learning mit dem vortrainierten
> YAMNet ist am genauesten, braucht aber mehr Rechenzeit – mit 7 Millisekunden immer noch problemlos in Echtzeit.
> Zusammengefasst: Das System verbindet zwei ESP32, einen Raspberry Pi mit sechs Docker-Diensten, ein Dashboard und das
> Smartphone über MQTT und HTTP. Danke fürs Zuschauen.“

---

## 4 Kurzfassung für die Präsentation in der Klasse (5–8 Minuten)

| Zeit | Inhalt | Zeigen |
|---|---|---|
| 0:00–1:00 | Zweck und Fragestellung | Aufbau in der Hand / Titelfolie |
| 1:00–2:30 | Überblick Teilsysteme und Protokolle | Deployment-Diagramm |
| 2:30–5:30 | Demo: Geräusche erkennen, Modell per Joystick und Handy wechseln, Fehlvorhersage prüfen | Grafana live, LED-Matrix, Smartphone |
| 5:30–6:30 | Ergebnis Modellvergleich | Grafana „Modellvergleich“ |
| 6:30–7:00 | Fragen | – |

> [!tip] Netz bei der Präsentation
> Im Schulungsraum gibt es das Heim-WLAN nicht. Entweder vorher alles auf einen eigenen Hotspot umstellen (ESP32 neu
> flashen, Pi-IP anpassen) oder den Pi selbst als Access Point betreiben (feste IP `10.42.0.1`). Smartphone und Laptop
> müssen im selben Netz sein. **Unbedingt vorher testen.** Als Rückfallebene das Video bereithalten.

---

## 5 Offene Punkte vor der Abgabe

- **FHNW-Broker (optional, 2 Punkte):** noch nicht umgesetzt. Umsetzbar als kleiner Dienst, der z. B. alle 30 s den Status
  (online, aktives Modell, letzte Klasse, Anzahl Geräte) an den FHNW-Broker sendet. Dafür nötig: Adresse, Port, ggf.
  Benutzer/Passwort und vorgegebenes Topic-Schema des FHNW-Brokers.
- **Teamarbeit:** In der Einleitung erwähnen, ob Einzel- oder Teamarbeit. Bei Teams pro zusätzlichem Mitglied ein weiteres
  Teilsystem nennen (z. B. Prüfseite mit Audio-Rückmeldung oder Transfer-Learning-Modell).
- **Abgabe:** Video als `.zip`, beschriftet mit Namen, z. B. `Ronner_Andreas_RobustEar_Uebung2.zip`, per MS Teams.
