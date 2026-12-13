"""SenseHat-Dienst: LED-Matrix (erkannte Klasse), Joystick (Modellwahl), Umweltsensoren.

Nutzt direkt die Linux-Kernel-Treiber (kein sense_hat/RTIMULib noetig -> laeuft im Docker-Container):
  LED-Matrix : Framebuffer /dev/fbN  ("RPi-Sense FB", 8x8 RGB565)
  Joystick   : /dev/input/eventN     ("Raspberry Pi Sense HAT Joystick")
  Sensoren   : IIO (/sys/bus/iio: hts221, lps25h/lps22hb) oder direkt I2C (smbus2)
Ohne SenseHat laeuft der Dienst im Simulationsmodus weiter (Ausgaben nur im Log).

Joystick:  links/rechts = Modell wechseln   Mitte = aktives Modell anzeigen
           oben/unten   = Helligkeit
LED:       ganze Matrix in der Farbe der Klasse (Helligkeit ~ Konfidenz),
           unterste Zeile = Konfidenzbalken, Pixel oben rechts = Farbe des aktiven Modells
"""
import glob
import json
import logging
import os
import struct
import threading
import time

from . import config as C
from . import mqtt_util

log = logging.getLogger("sensehat")

# Farben der Modelle (Pixel oben rechts / Buchstabe beim Umschalten)
MODEL_COLORS = {"raw": (255, 60, 0), "light": (0, 160, 255), "strong": (160, 0, 255), "transfer": (255, 200, 0)}
MODEL_LETTER = {"raw": "R", "light": "L", "strong": "S", "transfer": "T"}
# Klassenfarben: feste Palette nach Reihenfolge der Labels; Klassen wie "hintergrund"/"ruhe" -> aus
PALETTE = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255), (255, 0, 255),
           (255, 128, 0), (128, 255, 0), (255, 255, 255), (128, 0, 255)]
QUIET = ("hintergrund", "ruhe", "stille", "background", "silence", "noise")
CLASS_COLOR_FILE = os.environ.get("CLASS_COLORS", "/config/classes.json")

GLYPHS = {  # 3x5
    "0": "111101101101111", "1": "010110010010111", "2": "111001111100111", "3": "111001111001111",
    "4": "101101111001001", "5": "111100111001111", "6": "111100111101111", "7": "111001001010010",
    "8": "111101111101111", "9": "111101111001111", "R": "110101110101101", "L": "100100100100111",
    "S": "111100111001111", "T": "111010010010010", "X": "101101010101101", "?": "111001011000010",
}


# ======================================================================= LED
class Matrix:
    def __init__(self):
        self.dev = None
        for p in glob.glob("/sys/class/graphics/fb*/name"):
            try:
                if "sense" in open(p).read().lower():
                    self.dev = "/dev/" + p.split("/")[-2]
            except OSError:
                pass
        self.brightness = 0.6
        self.lock = threading.Lock()
        self.f = open(self.dev, "wb", buffering=0) if self.dev else None
        log.info("LED-Matrix: %s", self.dev or "nicht gefunden (Simulation)")

    def show(self, pixels):
        """pixels: 64 x (r,g,b) zeilenweise oben links beginnend."""
        if not self.f:
            return
        buf = bytearray()
        for r, g, b in pixels:
            r, g, b = (int(max(0, min(255, v * self.brightness))) for v in (r, g, b))
            buf += struct.pack("<H", ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3))
        with self.lock:
            try:
                self.f.seek(0)
                self.f.write(buf)
            except OSError as e:
                log.warning("LED-Schreibfehler: %s", e)

    def fill(self, color):
        self.show([color] * 64)

    def glyph(self, ch, color, bg=(0, 0, 0)):
        """3x5-Zeichen, horizontal doppelt breit -> 6x5, zentriert."""
        px = [bg] * 64
        g = GLYPHS.get(ch, GLYPHS["?"])
        for row in range(5):
            for col in range(3):
                if g[row * 3 + col] == "1":
                    for dx in (0, 1):
                        px[(row + 1) * 8 + 1 + col * 2 + dx] = color
        self.show(px)


# ======================================================================= Sensoren
class EnvSensors:
    def __init__(self):
        self.iio = {}
        for d in glob.glob("/sys/bus/iio/devices/iio:device*"):
            try:
                name = open(os.path.join(d, "name")).read().strip()
                self.iio[name] = d
            except OSError:
                pass
        self.bus = None
        if not any(n.startswith(("hts221", "lps2")) for n in self.iio):
            try:
                from smbus2 import SMBus
                self.bus = SMBus(1)
                self._init_i2c()
            except Exception as e:  # noqa: BLE001
                self.bus = None
                log.info("Umweltsensoren per I2C nicht verfuegbar: %s", e)
        log.info("Umweltsensoren: %s", "IIO " + ", ".join(self.iio) if self.iio else ("I2C" if self.bus else "keine"))

    @staticmethod
    def _rd(d, base):
        def f(n):
            p = os.path.join(d, f"{base}_{n}")
            return float(open(p).read()) if os.path.exists(p) else None
        if f("input") is not None:
            return f("input")
        raw = f("raw")
        if raw is None:
            return None
        return (raw + (f("offset") or 0.0)) * (f("scale") or 1.0)

    # --- direktes I2C (falls die IIO-Treiber nicht geladen sind)
    def _init_i2c(self):
        b = self.bus
        if b.read_byte_data(0x5F, 0x0F, force=True) != 0xBC:
            raise RuntimeError("HTS221 nicht gefunden")
        b.write_byte_data(0x5F, 0x20, 0x85, force=True)          # an, BDU, 1 Hz
        r = lambda a: b.read_byte_data(0x5F, a, force=True)      # noqa: E731
        s16 = lambda lo, hi: struct.unpack("<h", bytes([r(lo), r(hi)]))[0]  # noqa: E731
        msb = r(0x35)
        self.cal = {
            "h0": r(0x30) / 2, "h1": r(0x31) / 2,
            "t0": (r(0x32) | ((msb & 0x3) << 8)) / 8, "t1": (r(0x33) | ((msb & 0xC) << 6)) / 8,
            "h0_out": s16(0x36, 0x37), "h1_out": s16(0x3A, 0x3B), "t0_out": s16(0x3C, 0x3D), "t1_out": s16(0x3E, 0x3F),
        }
        self.lps = b.read_byte_data(0x5C, 0x0F, force=True)
        if self.lps == 0xBD:                                     # LPS25H
            b.write_byte_data(0x5C, 0x20, 0x90, force=True)
        elif self.lps == 0xB1:                                   # LPS22HB
            b.write_byte_data(0x5C, 0x10, 0x10, force=True)

    def _read_i2c(self):
        b, c = self.bus, self.cal
        r = lambda dev, a: b.read_byte_data(dev, a, force=True)  # noqa: E731
        h_out = struct.unpack("<h", bytes([r(0x5F, 0x28), r(0x5F, 0x29)]))[0]
        t_out = struct.unpack("<h", bytes([r(0x5F, 0x2A), r(0x5F, 0x2B)]))[0]
        hum = c["h0"] + (h_out - c["h0_out"]) * (c["h1"] - c["h0"]) / (c["h1_out"] - c["h0_out"])
        temp = c["t0"] + (t_out - c["t0_out"]) * (c["t1"] - c["t0"]) / (c["t1_out"] - c["t0_out"])
        p = r(0x5C, 0x28) | (r(0x5C, 0x29) << 8) | (r(0x5C, 0x2A) << 16)
        if p & 0x800000:
            p -= 1 << 24
        return {"temperature": temp, "humidity": max(0.0, min(100.0, hum)), "pressure": p / 4096.0}

    def read(self):
        out = {}
        try:
            if self.bus:
                out = self._read_i2c()
            else:
                for name, d in self.iio.items():
                    if name.startswith("hts221"):
                        t, h = self._rd(d, "in_temp"), self._rd(d, "in_humidityrelative")
                        if t is not None:
                            out["temperature"] = t / 1000.0          # IIO: milli-Grad
                        if h is not None:
                            out["humidity"] = h / 1000.0             # IIO: milli-Prozent
                    elif name.startswith("lps"):
                        p = self._rd(d, "in_pressure")
                        if p is not None:
                            out["pressure"] = p * 10.0               # IIO: kPa -> hPa
        except Exception as e:  # noqa: BLE001
            log.warning("Sensorfehler: %s", e)
        try:
            out["cpu_temp"] = int(open("/sys/class/thermal/thermal_zone0/temp").read()) / 1000.0
        except OSError:
            pass
        return {k: round(v, 2) for k, v in out.items()}


# ======================================================================= Joystick
class Joystick:
    KEYS = {103: "up", 108: "down", 105: "left", 106: "right", 28: "middle"}
    FMT = "llHHi"

    def __init__(self, on_press):
        self.dev = None
        for p in glob.glob("/sys/class/input/event*/device/name"):
            try:
                if "sense" in open(p).read().lower():
                    self.dev = "/dev/input/" + p.split("/")[-3]
            except OSError:
                pass
        self.on_press = on_press
        log.info("Joystick: %s", self.dev or "nicht gefunden (Simulation)")
        if self.dev:
            threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        size = struct.calcsize(self.FMT)
        while True:
            try:
                with open(self.dev, "rb", buffering=0) as f:
                    while True:
                        data = f.read(size)
                        _, _, typ, code, val = struct.unpack(self.FMT, data)
                        if typ == 1 and val == 1 and code in self.KEYS:   # EV_KEY, gedrueckt
                            self.on_press(self.KEYS[code])
            except Exception as e:  # noqa: BLE001
                log.warning("Joystick-Fehler: %s - neuer Versuch", e)
                time.sleep(2)


# ======================================================================= Dienst
class SenseHatService:
    def __init__(self):
        self.led = Matrix()
        self.env = EnvSensors()
        self.active = C.DEFAULT_MODEL
        self.available = True
        self.overlay_until = 0.0
        self.last_pred_t = 0.0
        self.class_colors = {}
        if os.path.exists(CLASS_COLOR_FILE):
            try:
                self.class_colors = {k: tuple(v) for k, v in json.load(open(CLASS_COLOR_FILE)).items()}
                log.info("Klassenfarben aus %s", CLASS_COLOR_FILE)
            except Exception as e:  # noqa: BLE001
                log.warning("%s ungueltig: %s", CLASS_COLOR_FILE, e)
        self.cl = mqtt_util.make_client("robustear-sensehat", subscriptions=[
            ("robustear/+/prediction", 0), (C.T_CONTROL_MODEL, 1), (C.T_ML_ACTIVE, 1), (C.T_DISPLAY, 0)],
            on_message=self.on_message)
        self.joy = Joystick(self.on_joystick)

    def color_for(self, label, labels):
        if label in self.class_colors:
            return self.class_colors[label]
        if any(q in label.lower() for q in QUIET):
            return (0, 0, 0)
        others = [l for l in labels if not any(q in l.lower() for q in QUIET)]
        return PALETTE[others.index(label) % len(PALETTE)] if label in others else (255, 255, 255)

    def show_model(self, dur=1.5):
        col = MODEL_COLORS.get(self.active, (255, 255, 255)) if self.available else (255, 0, 0)
        self.led.glyph(MODEL_LETTER.get(self.active, "?"), col)
        self.overlay_until = time.time() + dur
        log.info("Anzeige Modell: %s%s", self.active, "" if self.available else " (NICHT trainiert)")

    # --- Joystick
    def on_joystick(self, key):
        if key in ("left", "right"):
            i = C.MODELS.index(self.active) if self.active in C.MODELS else 0
            new = C.MODELS[(i + (1 if key == "right" else -1)) % len(C.MODELS)]
            log.info("Joystick %s -> Modell %s", key, new)
            self.cl.publish(C.T_CONTROL_MODEL, new, qos=1, retain=True)
            self.active = new
            self.show_model()
        elif key == "middle":
            self.show_model()
        elif key in ("up", "down"):
            self.led.brightness = min(1.0, max(0.1, self.led.brightness + (0.15 if key == "up" else -0.15)))
            self.led.fill((80, 80, 80))
            self.overlay_until = time.time() + 0.4

    # --- MQTT
    def on_message(self, client, userdata, msg):
        try:
            if msg.topic == C.T_CONTROL_MODEL:
                name = msg.payload.decode().strip().strip('"')
                if name in C.MODELS and name != self.active:
                    self.active = name
                    self.show_model()
                return
            data = json.loads(msg.payload.decode())
            if msg.topic == C.T_ML_ACTIVE:
                if data.get("model") == self.active:
                    self.available = bool(data.get("available"))
                    if not self.available:
                        self.show_model(3)
                return
            if msg.topic == C.T_DISPLAY:
                return self.on_display(data)
            if msg.topic.endswith("/prediction"):
                self.on_prediction(data)
        except Exception as e:  # noqa: BLE001
            log.warning("Nachricht %s: %s", msg.topic, e)

    def on_display(self, d):
        if d.get("mode") != "record":
            return
        st = d.get("state")
        if st == "countdown":
            self.led.glyph(str(d.get("n", "?")), (255, 160, 0))
            self.overlay_until = time.time() + 5
        elif st == "rec":
            self.led.fill((255, 0, 0))
            self.overlay_until = time.time() + 30
        else:
            self.led.fill((0, 0, 0))
            self.overlay_until = 0

    def on_prediction(self, p):
        if p.get("model") != self.active:
            return
        self.last_pred_t = time.time()
        if time.time() < self.overlay_until:
            return
        labels = list(p.get("probs", {}).keys()) or [p["class"]]
        conf = float(p["confidence"])
        base = self.color_for(p["class"], labels)
        k = 1.0 if conf >= C.CONF_THRESHOLD else 0.25            # unsicher -> gedimmt
        col = tuple(int(c * (0.3 + 0.7 * conf) * k) for c in base)
        px = [col] * 64
        bar = round(conf * 8)
        for x in range(8):
            px[56 + x] = (200, 200, 200) if x < bar else (20, 20, 20)
        px[7] = MODEL_COLORS.get(self.active, (255, 255, 255))
        self.led.show(px)

    def env_loop(self):
        while True:
            v = self.env.read()
            if v:
                v["source"] = "sensehat"
                self.cl.publish(C.T_ENV, json.dumps(v))
            # keine Vorhersagen mehr (ESP aus?) -> Matrix nach 5 s dunkel, nur Modell-Pixel
            if time.time() - self.last_pred_t > 5 and time.time() > self.overlay_until:
                px = [(0, 0, 0)] * 64
                px[7] = MODEL_COLORS.get(self.active, (255, 255, 255)) if self.available else (255, 0, 0)
                self.led.show(px)
            time.sleep(10 if self.env.iio or self.env.bus else 5)

    def run(self):
        mqtt_util.connect(self.cl)
        self.led.fill((0, 80, 0))                  # Startanzeige
        time.sleep(0.8)
        self.show_model()
        self.env_loop()


def main():
    mqtt_util.setup_logging()
    SenseHatService().run()


if __name__ == "__main__":
    main()
