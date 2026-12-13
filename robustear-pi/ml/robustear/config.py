"""Zentrale Konfiguration. Alles kann per Umgebungsvariable (.env) ueberschrieben werden."""
import os


def _env(name, default):
    return os.environ.get(name, default)


# ---- Netzwerk / Dienste ----
MQTT_HOST = _env("MQTT_HOST", "localhost")
MQTT_PORT = int(_env("MQTT_PORT", "1883"))
MQTT_USER = _env("MQTT_USER", "")
MQTT_PASSWORD = _env("MQTT_PASSWORD", "")

INFLUX_URL = _env("INFLUX_URL", "http://localhost:8086")
INFLUX_TOKEN = _env("INFLUX_TOKEN", "robustear-token")
INFLUX_ORG = _env("INFLUX_ORG", "robustear")
INFLUX_BUCKET = _env("INFLUX_BUCKET", "robustear")

# ---- Verzeichnisse (im Container gemountet) ----
DATA_DIR = _env("DATA_DIR", "./data")          # data/raw/<klasse>/*.wav, data/noise/*.wav
MODELS_DIR = _env("MODELS_DIR", "./models")    # <modell>.tflite + <modell>.json
RESULTS_DIR = _env("RESULTS_DIR", "./results")

# ---- MQTT-Topics ----
T_AUDIO = "robustear/+/audio"           # vom ESP32 (binaer)
T_LEVEL = "robustear/+/level"           # vom ESP32 (JSON)
T_STATUS = "robustear/+/status"         # vom ESP32 (JSON, retained)
T_PREDICTION = "robustear/{dev}/prediction"
T_CONTROL_MODEL = "robustear/control/model"   # retained: aktives Modell
T_ML_ACTIVE = "robustear/ml/active"           # retained: Rueckmeldung ML-Dienst
T_ML_EVAL = "robustear/ml/eval"               # Ergebnisse der Evaluation
T_ML_LEARNING = "robustear/ml/lernkurve"      # Lernkurve (Ergebnis vs. Datenmenge)
T_ENV = "robustear/pi/env"                    # SenseHat-Umweltdaten
T_DISPLAY = "robustear/pi/display"            # Anzeige-Befehle (z.B. Countdown beim Aufnehmen)

# ---- Modelle ----
MODELS = ["raw", "light", "strong", "transfer"]
MODEL_LABELS = {
    "raw": "Rohdaten",
    "light": "leicht gefiltert",
    "strong": "stark gefiltert",
    "transfer": "Transfer Learning (YAMNet)",
}
DEFAULT_MODEL = _env("DEFAULT_MODEL", "light")

# ---- Signalverarbeitung (fuer ALLE Varianten identisch) ----
SR = 16000              # Zielrate; alles wird auf 16 kHz gebracht
WIN_S = 1.0             # Fensterlaenge fuer ein Klassifikationsergebnis
WIN = int(SR * WIN_S)
N_FFT = 512             # 32 ms
HOP = 160               # 10 ms
N_MELS = 40
FMIN = 0.0              # bewusst 0 Hz: im Rohdaten-Modell soll der DC-Offset sichtbar bleiben
FMAX = SR / 2

# ---- Live-Erkennung ----
LIVE_HOP_S = float(_env("LIVE_HOP_S", "0.25"))       # alle 250 ms ein Ergebnis
CHANNEL_MODE = _env("CHANNEL_MODE", "mean")         # mean | left | right
CONF_THRESHOLD = float(_env("CONF_THRESHOLD", "0.6"))
API_PORT = int(_env("API_PORT", "8000"))
