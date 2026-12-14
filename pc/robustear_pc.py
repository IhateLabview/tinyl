"""
RobustEar PC-Werkzeug: Audio vom ESP32 mithoeren, aufnehmen, aus InfluxDB holen und pruefen.

  monitor  Live-Fenster: Wellenform L/R, Pegel, Spektrogramm, erkannte Klasse + Wiedergabe
  geraete  alle ESP32 (Geraete-IDs) im MQTT finden
  live     MQTT live abhoeren (Lautsprecher) + Pegel/Luecken/Korrelation anzeigen,
           optional gleichzeitig als WAV speichern (--record)
  fetch    Rohaudio eines Zeitraums aus InfluxDB holen und als WAV speichern
  analyze  WAV-Datei pruefen (DC-Offset, Pegel, Clipping, L/R-Korrelation, Spektrum)

Beispiele:
  python robustear_pc.py geraete
  python robustear_pc.py monitor                      # Geraet aus pc/.env (RE_DEVICE)
  python robustear_pc.py --device auto monitor        # Geraet suchen, bei mehreren nachfragen
  python robustear_pc.py --device esp32s3-02 monitor --channel L
  python robustear_pc.py live --host 192.168.1.55
  python robustear_pc.py live --host 192.168.1.55 --record test.wav --no-play
  python robustear_pc.py fetch --start -5m --out letzte5min.wav
  python robustear_pc.py analyze letzte5min.wav

Verbindungsdaten koennen statt als Argument auch in pc/.env stehen
(siehe pc/.env.example).

Die WAV-Dateien enthalten die unveraenderten Rohdaten (inkl. DC-Offset).
Nur die Wiedergabe ueber Lautsprecher entfernt den DC-Anteil und verstaerkt.
"""

import argparse
import base64
import json
import os
import queue
import struct
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np

HDR = struct.Struct("<4sIQIHHI")  # magic, seq, ts_us, rate, channels, bits, frames


# ------------------------------------------------------------------ Konfiguration
def load_env():
    """Liest pc/.env (KEY=VALUE) in os.environ, ohne bestehende Werte zu ueberschreiben."""
    p = Path(__file__).with_name(".env")
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def env(name, default=None):
    v = os.environ.get(name)
    return v if v not in (None, "") else default


# ------------------------------------------------------------------ Analyse
def dbfs(x):
    return -96.0 if x < 1.0 else 20 * np.log10(x / 32768.0)


def channel_stats(x: np.ndarray) -> dict:
    x = x.astype(np.float64)
    dc = x.mean()
    ac = x - dc
    return {
        "dc": dc,
        "rms": dbfs(np.sqrt(np.mean(ac**2))) if len(ac) else -96.0,
        "peak": dbfs(np.max(np.abs(ac))) if len(ac) else -96.0,
        "clip": int(np.sum((x >= 32767) | (x <= -32768))),
    }


def correlation(l: np.ndarray, r: np.ndarray) -> float:
    l = l.astype(np.float64) - l.mean()
    r = r.astype(np.float64) - r.mean()
    d = np.sqrt(np.sum(l * l) * np.sum(r * r))
    return float(np.sum(l * r) / d) if d > 0 else 0.0


# ------------------------------------------------------------------ Wiedergabe
class Player:
    """Spielt Bloecke mit kleinem Jitter-Puffer ab. Entfernt DC, verstaerkt."""

    def __init__(self, rate, channel, gain_db, buffer_ms=200):
        import sounddevice as sd

        self.channel = channel
        self.gain = 10 ** (gain_db / 20)
        self.buf = np.zeros((0, 2), dtype=np.float32)
        self.lock = threading.Lock()
        self.prefill = int(rate * buffer_ms / 1000)
        self.started = False
        self.underruns = 0
        self.dc = np.zeros(2)
        self.stream = sd.OutputStream(
            samplerate=rate, channels=2, dtype="float32", callback=self._cb, blocksize=256
        )
        self.stream.start()

    def push(self, stereo_i16: np.ndarray):
        x = stereo_i16.astype(np.float32)
        # langsamer DC-Abgleich (nur fuer die Wiedergabe)
        self.dc = 0.95 * self.dc + 0.05 * x.mean(axis=0)
        x = (x - self.dc) * self.gain / 32768.0
        if self.channel == "L":
            x[:, 1] = x[:, 0]
        elif self.channel == "R":
            x[:, 0] = x[:, 1]
        np.clip(x, -1, 1, out=x)
        with self.lock:
            self.buf = np.concatenate([self.buf, x])
            # bei zu grossem Rueckstau aufholen (max. 1 s)
            if len(self.buf) > 5 * self.prefill:
                self.buf = self.buf[-self.prefill:]

    def _cb(self, out, frames, t, status):
        with self.lock:
            if not self.started:
                if len(self.buf) < self.prefill:
                    out.fill(0)
                    return
                self.started = True
            n = min(frames, len(self.buf))
            out[:n] = self.buf[:n]
            out[n:] = 0
            self.buf = self.buf[n:]
            if n < frames:
                self.underruns += 1
                self.started = False  # neu vorpuffern

    def close(self):
        self.stream.stop()
        self.stream.close()


# ------------------------------------------------------------------ live
def cmd_live(a):
    import paho.mqtt.client as mqtt

    topic = f"{a.base}/{a.device}/audio"
    q: queue.Queue = queue.Queue(maxsize=200)

    def on_connect(c, u, flags, rc, props=None):
        if rc.is_failure:
            print(f"MQTT Verbindung abgelehnt: {rc}")
            return
        print(f"MQTT verbunden mit {a.host}:{a.port}, abonniere {topic}")
        c.subscribe(topic, qos=1)
        c.subscribe(f"{a.base}/{a.device}/status", qos=1)

    def on_message(c, u, msg):
        if msg.topic.endswith("/status"):
            print(f"\n[status] {msg.topic}: {msg.payload.decode(errors='replace')}")
            return
        try:
            q.put_nowait((msg.topic.split("/")[1], msg.payload))
        except queue.Full:
            pass

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"robustear-pc-{os.getpid()}")
    if a.user:
        client.username_pw_set(a.user, a.password)
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(a.host, a.port, keepalive=30)
    client.loop_start()

    player = None
    wav = None
    last_seq = None
    lost = blocks = bad = dups = 0
    window = []
    t_print = time.time()
    t_end = time.time() + a.seconds if a.seconds else None
    rate = None

    print("Warte auf Audio ... (Strg+C zum Beenden)")
    try:
        while t_end is None or time.time() < t_end:
            try:
                dev, payload = q.get(timeout=1.0)
            except queue.Empty:
                if time.time() - t_print > 3:
                    print("\r... keine Daten (laeuft der ESP32? stimmt --device?)        ", end="")
                    t_print = time.time()
                continue

            if len(payload) < HDR.size:
                bad += 1
                continue
            magic, seq, ts, r, nch, bits, frames = HDR.unpack_from(payload)
            pcm = np.frombuffer(payload, dtype="<i2", offset=HDR.size)
            if magic != b"REA1" or bits != 16 or nch != 2 or len(pcm) != frames * nch:
                bad += 1
                continue
            stereo = pcm.reshape(-1, 2)

            if rate is None:
                rate = r
                print(f"Erster Block von '{dev}': {r} Hz, {nch} Kanaele, {frames} Frames/Block")
                if not a.no_play:
                    player = Player(rate, a.channel, a.gain)
                if a.record:
                    wav = wave.open(a.record, "wb")
                    wav.setnchannels(2)
                    wav.setsampwidth(2)
                    wav.setframerate(rate)

            if last_seq is not None and last_seq - 100 < seq <= last_seq:
                dups += 1  # QoS 1: doppelt oder verspaetet zugestellt -> ueberspringen
                continue
            if last_seq is not None and seq > last_seq + 1:
                missing = seq - last_seq - 1
                lost += missing
                if wav:  # Luecken mit Stille fuellen, damit die Zeitachse stimmt
                    wav.writeframes(np.zeros(missing * frames * 2, dtype="<i2").tobytes())
            elif last_seq is not None and seq <= last_seq:
                print(f"\n[info] seq sprang von {last_seq} auf {seq} -> ESP32 neu gestartet?")
            last_seq = seq
            blocks += 1

            if wav:
                wav.writeframes(pcm.astype("<i2").tobytes())
            if player:
                player.push(stereo)

            window.append(stereo)
            if time.time() - t_print >= 1.0:
                w = np.concatenate(window)
                window.clear()
                L, R = channel_stats(w[:, 0]), channel_stats(w[:, 1])
                corr = correlation(w[:, 0], w[:, 1])
                ur = f" underruns={player.underruns}" if player else ""
                print(
                    f"\rseq={seq:7d} bloecke={blocks:6d} verloren={lost:4d} ungueltig={bad}"
                    f" | L {L['rms']:6.1f} dBFS DC={L['dc']:7.0f}"
                    f" | R {R['rms']:6.1f} dBFS DC={R['dc']:7.0f}"
                    f" | corr={corr:+.2f} clip={L['clip'] + R['clip']}{ur}   ",
                    end="",
                )
                t_print = time.time()
    except KeyboardInterrupt:
        pass
    finally:
        print()
        client.loop_stop()
        client.disconnect()
        if player:
            player.close()
        if wav:
            wav.close()
            print(f"Gespeichert: {a.record}")
        total = blocks + lost
        if total:
            print(f"Empfangen {blocks} Bloecke, verloren {lost} ({100 * lost / total:.1f} %), "
                  f"doppelt {dups}, ungueltig {bad}")


# ------------------------------------------------------------------ Geraete finden
def mqtt_client(a, name):
    import paho.mqtt.client as mqtt

    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"robustear-{name}-{os.getpid()}")
    if a.user:
        c.username_pw_set(a.user, a.password)
    return c


def discover_devices(a, seconds=3.0):
    """Sucht ESP32 ueber MQTT: retained status + aktive Audio-Streams. -> {id: info}"""
    devs = {}

    def on_connect(c, u, flags, rc, props=None):
        c.subscribe(f"{a.base}/+/status", qos=1)
        c.subscribe(f"{a.base}/+/audio", qos=0)

    def on_message(c, u, msg):
        parts = msg.topic.split("/")
        if len(parts) != 3 or parts[1] in ("ml", "pi", "control"):
            return
        d = devs.setdefault(parts[1], {"state": "?", "audio": 0, "rate": None})
        if parts[2] == "status":
            try:
                d["state"] = json.loads(msg.payload).get("state", "?")
            except ValueError:
                pass
        elif parts[2] == "audio" and len(msg.payload) >= HDR.size:
            d["audio"] += 1
            d["rate"] = HDR.unpack_from(msg.payload)[3]

    c = mqtt_client(a, "scan")
    c.on_connect, c.on_message = on_connect, on_message
    c.connect(a.host, a.port, keepalive=30)
    c.loop_start()
    time.sleep(seconds)
    c.loop_stop()
    c.disconnect()
    return devs


def print_devices(devs):
    if not devs:
        print("Keine Geraete gefunden (laeuft der ESP32? stimmt --host?)")
        return
    print(f"{'Nr':<4}{'Geraete-ID':<20}{'Status':<10}{'Audio':<18}")
    for i, (dev, d) in enumerate(sorted(devs.items()), 1):
        audio = f"{d['audio']} Bloecke, {d['rate']} Hz" if d["audio"] else "kein Audio"
        print(f"{i:<4}{dev:<20}{d['state']:<10}{audio:<18}")


def cmd_devices(a):
    print(f"Suche Geraete auf {a.host}:{a.port} ...")
    print_devices(discover_devices(a))


def choose_device(a):
    """--device fest -> diese ID. Sonst: das eine aktive Geraet, bei mehreren nachfragen."""
    if a.device not in ("+", "auto", ""):
        return a.device
    devs = discover_devices(a)
    active = sorted(d for d, v in devs.items() if v["audio"])
    if len(active) == 1:
        print(f"Gefunden: '{active[0]}'")
        return active[0]
    print_devices(devs)
    if not devs:
        sys.exit(1)
    names = sorted(devs)
    while True:
        s = input("Welches Geraet? Nr oder ID: ").strip()
        if s.isdigit() and 1 <= int(s) <= len(names):
            return names[int(s) - 1]
        if s in devs:
            return s


# ------------------------------------------------------------------ monitor (Live-Fenster)
def cmd_monitor(a):
    """Live-Fenster: Wellenform L/R, Pegel, Spektrogramm, erkannte Klasse + Wiedergabe."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    dev = choose_device(a)
    base = f"{a.base}/{dev}"
    lock = threading.Lock()
    S = {"rate": None, "ring": np.zeros((0, 2), np.int16), "new": [], "seq": None, "blocks": 0, "lost": 0,
         "dups": 0, "clip": [0, 0], "pred": None, "status": "?", "t_last": 0.0, "player": None}
    keep_s = max(a.window, 1.0)

    def on_connect(c, u, flags, rc, props=None):
        c.subscribe(f"{base}/audio", qos=1)
        c.subscribe(f"{base}/status", qos=1)
        c.subscribe(f"{base}/prediction", qos=0)

    def on_message(c, u, msg):
        t = msg.topic.rsplit("/", 1)[-1]
        if t == "status":
            try:
                S["status"] = json.loads(msg.payload).get("state", "?")
            except ValueError:
                pass
            return
        if t == "prediction":
            try:
                S["pred"] = (time.time(), json.loads(msg.payload))
            except ValueError:
                pass
            return
        p = msg.payload
        if len(p) < HDR.size:
            return
        magic, seq, ts, r, nch, bits, frames = HDR.unpack_from(p)
        pcm = np.frombuffer(p, dtype="<i2", offset=HDR.size)
        if magic != b"REA1" or bits != 16 or nch != 2 or len(pcm) != frames * 2:
            return
        x = pcm.reshape(-1, 2)
        with lock:
            if S["seq"] is not None and S["seq"] - 100 < seq <= S["seq"]:
                S["dups"] += 1
                return
            if S["seq"] is not None and seq > S["seq"] + 1:
                S["lost"] += seq - S["seq"] - 1
            S["seq"] = seq
            S["blocks"] += 1
            S["t_last"] = time.time()
            if S["rate"] is None:
                S["rate"] = r
                if not a.no_play:
                    S["player"] = Player(r, a.channel, a.gain)
            S["ring"] = np.concatenate([S["ring"], x])[-int(keep_s * r):]
            S["new"].append(x)
            S["clip"][0] += int(np.sum(np.abs(x[:, 0].astype(np.int32)) >= 32767))
            S["clip"][1] += int(np.sum(np.abs(x[:, 1].astype(np.int32)) >= 32767))
        if S["player"]:
            S["player"].push(x)

    client = mqtt_client(a, "monitor")
    client.on_connect, client.on_message = on_connect, on_message
    client.connect(a.host, a.port, keepalive=30)
    client.loop_start()

    print(f"Warte auf Audio von '{dev}' ...")
    t0 = time.time()
    while S["rate"] is None:
        if time.time() - t0 > 10:
            client.loop_stop()
            sys.exit(f"Kein Audio von '{dev}' (ESP32 an? Geraete anzeigen: robustear geraete)")
        time.sleep(0.1)
    rate = S["rate"]

    # ---- Figur
    plt.rcParams["toolbar"] = "None"
    fig = plt.figure(figsize=(13, 8))
    fig.canvas.manager.set_window_title(f"RobustEar live - {dev}")
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.3], width_ratios=[6, 6, 1, 1], hspace=0.45, wspace=0.35)
    ax_l = fig.add_subplot(gs[0, :2])
    ax_r = fig.add_subplot(gs[1, :2], sharex=ax_l)
    ax_m = fig.add_subplot(gs[0:2, 2:])
    ax_s = fig.add_subplot(gs[2, :3])
    ax_p = fig.add_subplot(gs[2, 3])
    n_show = int(a.window * rate)
    dec = max(1, n_show // 4000)
    tx = np.arange(0, n_show, dec) / rate - a.window
    ln_l, = ax_l.plot(tx, np.zeros_like(tx), lw=0.6, color="tab:blue")
    ln_r, = ax_r.plot(tx, np.zeros_like(tx), lw=0.6, color="tab:orange")
    for ax, name in ((ax_l, "Mikrofon 1 (L)"), (ax_r, "Mikrofon 2 (R)")):
        ax.set_ylim(-1, 1)
        ax.set_ylabel(name)
        ax.grid(alpha=0.3)
    ax_r.set_xlabel("Zeit [s]  (DC entfernt, Skala +-1 = Vollaussteuerung)")
    txt_l = ax_l.text(0.01, 0.92, "", transform=ax_l.transAxes, va="top", fontsize=9, family="monospace")
    txt_r = ax_r.text(0.01, 0.92, "", transform=ax_r.transAxes, va="top", fontsize=9, family="monospace")

    bars = ax_m.bar([0, 1], [0, 0], color=["tab:blue", "tab:orange"], width=0.6)
    peak_marks = ax_m.plot([-0.3, 0.3], [-96, -96], "k-", [0.7, 1.3], [-96, -96], "k-", lw=2)
    ax_m.set_xticks([0, 1], ["L", "R"])
    ax_m.set_ylim(-96, 0)
    ax_m.set_ylabel("Pegel [dBFS]")
    ax_m.axhspan(-3, 0, color="red", alpha=0.15)
    ax_m.grid(axis="y", alpha=0.3)
    ax_m.set_title("RMS / Peak", fontsize=9)

    n_fft, hop = 512, 256
    cols = int(a.spec_s * rate / hop)
    spec = np.full((n_fft // 2 + 1, cols), -100.0, np.float32)
    img = ax_s.imshow(spec, origin="lower", aspect="auto", cmap="magma", vmin=-100, vmax=-20,
                      extent=[-a.spec_s, 0, 0, rate / 2000])
    ax_s.set_ylabel("Frequenz [kHz]")
    ax_s.set_xlabel("Zeit [s]")
    ax_s.set_title("Spektrogramm (Mittel L/R, ohne tote Kanaele)", fontsize=9)
    fig.colorbar(img, ax=ax_s, pad=0.01, label="dBFS")
    ax_p.axis("off")
    txt_p = ax_p.text(0.0, 1.0, "", va="top", fontsize=10, family="monospace", transform=ax_p.transAxes)
    title = fig.suptitle("", fontsize=11)
    hann = np.hanning(n_fft).astype(np.float32)
    st = {"tail": np.zeros(0, np.float32), "peak": [-96.0, -96.0], "spec": spec, "ylim": [1.0, 1.0]}

    def on_key(ev):
        pl = S["player"]
        if ev.key in ("l", "r", "b") and pl:
            pl.channel = {"l": "L", "r": "R", "b": "both"}[ev.key]
        elif ev.key == "m" and pl:
            pl.gain = 0.0 if pl.gain else 10 ** (a.gain / 20)
        elif ev.key in ("+", "up") and pl:
            pl.gain *= 10 ** (3 / 20)
        elif ev.key in ("-", "down") and pl:
            pl.gain /= 10 ** (3 / 20)

    fig.canvas.mpl_connect("key_press_event", on_key)

    def update(_):
        with lock:
            ring = S["ring"].astype(np.float32)
            new = np.concatenate(S["new"]).astype(np.float32) if S["new"] else np.zeros((0, 2), np.float32)
            S["new"].clear()
        if len(ring) == 0:
            return
        w = ring[-n_show:]
        w = np.vstack([np.zeros((n_show - len(w), 2), np.float32), w]) if len(w) < n_show else w
        dead = [not np.any(ring[:, c]) for c in (0, 1)]
        for c, ln, tx_, ax in ((0, ln_l, txt_l, ax_l), (1, ln_r, txt_r, ax_r)):
            y = w[:, c] - w[:, c].mean()
            ln.set_ydata(y[::dec][: len(tx)] / 32768.0)
            if not a.fixed_scale:   # automatische Skala, damit auch leise Signale sichtbar sind
                target = min(1.0, max(0.002, 1.3 * float(np.max(np.abs(y))) / 32768.0))
                cur = st["ylim"][c]
                st["ylim"][c] = target if target > cur else 0.9 * cur + 0.1 * target
                ax.set_ylim(-st["ylim"][c], st["ylim"][c])
            last = ring[-rate // 4:, c]
            ac = last - last.mean()
            rms = dbfs(float(np.sqrt(np.mean(ac ** 2))))
            pk = dbfs(float(np.max(np.abs(ac)))) if len(ac) else -96
            st["peak"][c] = max(pk, st["peak"][c] - 1.5)
            bars[c].set_height(rms + 96)
            bars[c].set_y(-96)
            peak_marks[c].set_ydata([st["peak"][c]] * 2)
            if dead[c]:
                tx_.set_text("KEIN SIGNAL (alles 0) - Mikrofon angeschlossen? L/R-Pin?")
                tx_.set_color("red")
            else:
                tx_.set_text(f"RMS {rms:6.1f} dBFS  Peak {pk:6.1f} dBFS  DC {last.mean():7.0f}  Clip {S['clip'][c]}")
                tx_.set_color("red" if pk > -1 else "black")
        live = [c for c in (0, 1) if not dead[c]] or [0]
        if len(new):
            mono = np.concatenate([st["tail"], new[:, live].mean(axis=1) - ring[:, live].mean()])
            n = (len(mono) - n_fft) // hop + 1
            if n > 0:
                fr = np.lib.stride_tricks.sliding_window_view(mono, n_fft)[::hop][:n] * hann
                db = 20 * np.log10(np.abs(np.fft.rfft(fr, axis=1)) / (n_fft / 4 * 32768) + 1e-10)
                st["spec"] = np.hstack([st["spec"], db.T.astype(np.float32)])[:, -cols:]
                img.set_data(st["spec"])
                st["tail"] = mono[n * hop:]
            else:
                st["tail"] = mono
        corr = f"{correlation(w[:, 0], w[:, 1]):+.2f}" if not any(dead) else "-"
        age = time.time() - S["t_last"]
        pl = S["player"]
        play = "aus" if not pl else ("stumm" if not pl.gain else f"{pl.channel}, {20 * np.log10(pl.gain):+.0f} dB")
        title.set_text(f"{dev} [{S['status']}]  {rate} Hz  |  Bloecke {S['blocks']}  verloren {S['lost']}  "
                       f"doppelt {S['dups']}  |  Korrelation L/R {corr}  |  Wiedergabe: {play}"
                       + ("   ** KEINE DATEN **" if age > 2 else ""))
        title.set_color("red" if age > 2 else "black")
        pred = S["pred"]
        if pred and time.time() - pred[0] < 3:
            d = pred[1]
            lines = [f"Modell: {d.get('model', '?')}", "", f"{d.get('class', '?').upper()}",
                     f"{100 * d.get('confidence', 0):.0f} %", ""]
            for lab, v in sorted(d.get("probs", {}).items(), key=lambda kv: -kv[1]):
                lines.append(f"{lab[:11]:<11} {100 * v:3.0f}% {'#' * int(round(v * 5))}")
            txt_p.set_text("\n".join(lines))
        else:
            txt_p.set_text("Erkennung:\n(keine Daten\n vom ML-Dienst)")

    fig.text(0.01, 0.005, "Tasten: l / r / b = Wiedergabe links / rechts / beide,  m = stumm,  "
             "+ / - = lauter / leiser,  Fenster schliessen = Ende", fontsize=8, color="gray")
    anim = FuncAnimation(fig, update, interval=int(1000 / a.fps), cache_frame_data=False)  # noqa: F841
    try:
        plt.show()
    finally:
        client.loop_stop()
        client.disconnect()
        if S["player"]:
            S["player"].close()
        print(f"Empfangen {S['blocks']} Bloecke, verloren {S['lost']}, doppelt {S['dups']}")


# ------------------------------------------------------------------ record
def open_audio_stream(a):
    """Verbindet mit MQTT und liefert (client, queue) mit (seq, frames, rate, stereo_int16)."""
    import paho.mqtt.client as mqtt

    q: queue.Queue = queue.Queue(maxsize=400)
    topic = f"{a.base}/{a.device}/audio"

    def on_connect(c, u, flags, rc, props=None):
        if rc.is_failure:
            print(f"MQTT Verbindung abgelehnt: {rc}")
            return
        c.subscribe(topic, qos=1)

    def on_message(c, u, msg):
        p = msg.payload
        if len(p) < HDR.size:
            return
        magic, seq, ts, r, nch, bits, frames = HDR.unpack_from(p)
        pcm = np.frombuffer(p, dtype="<i2", offset=HDR.size)
        if magic != b"REA1" or bits != 16 or nch != 2 or len(pcm) != frames * 2:
            return
        try:
            q.put_nowait((seq, frames, r, pcm.reshape(-1, 2)))
        except queue.Full:
            pass

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"robustear-rec-{os.getpid()}")
    if a.user:
        client.username_pw_set(a.user, a.password)
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(a.host, a.port, keepalive=30)
    client.loop_start()
    return client, q


def level_bar(db, width=20):
    n = int(np.clip((db + 90) / 90 * width, 0, width))
    return "#" * n + "." * (width - n)


def cmd_record(a):
    """Nimmt N Minuten mit einem Label auf: data/raw/<label>/<label>_<zeit>.wav + .json"""
    label = a.label.strip().lower().replace(" ", "_")
    out_dir = Path(a.data) / "raw" / label
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    wav_path = out_dir / f"{label}_{stamp}.wav"

    client, q = open_audio_stream(a)
    print(f"Verbinde mit {a.host}:{a.port}, warte auf Audio von '{a.device}' ...")
    try:
        seq, frames, rate, stereo = q.get(timeout=10)
    except queue.Empty:
        client.loop_stop()
        sys.exit("Keine Audiodaten erhalten (laeuft der ESP32? stimmt --device / --host?)")

    total = int(a.minuten * 60 * rate)
    print(f"\nLabel: {label}   Dauer: {a.minuten:g} min   -> {wav_path}")
    for i in range(a.countdown, 0, -1):
        print(f"\r  Start in {i} ...  ", end="", flush=True)
        time.sleep(1)
    while not q.empty():  # alles vor dem Start verwerfen
        q.get_nowait()
    print(f"\r  >>> LOS! Jetzt '{label}' machen. (Strg+C beendet vorzeitig)\n")

    wav = wave.open(str(wav_path), "wb")
    wav.setnchannels(2)
    wav.setsampwidth(2)
    wav.setframerate(rate)

    written = lost = dups = 0
    gaps = []  # [start_frame, n_frames] mit Stille gefuellt
    last_seq = None
    sumsq = np.zeros(2)
    nz = np.zeros(2, dtype=np.int64)
    win = []
    t_print = time.time()
    t_start_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    try:
        while written < total:
            try:
                seq, frames, r, stereo = q.get(timeout=2.0)
            except queue.Empty:
                print("\r  !! keine Daten seit 2 s (WLAN/MQTT?)                       ", end="")
                continue
            if last_seq is not None and last_seq - 100 < seq <= last_seq:
                dups += 1
                continue
            if last_seq is not None and seq > last_seq + 1:
                missing = min((seq - last_seq - 1) * frames, total - written)
                gaps.append([written, missing])
                wav.writeframes(bytes(missing * 4))
                written += missing
                lost += seq - last_seq - 1
            last_seq = seq
            n = min(len(stereo), total - written)
            chunk = stereo[:n]
            wav.writeframes(chunk.astype("<i2").tobytes())
            written += n
            nz += np.count_nonzero(chunk, axis=0)
            win.append(chunk)

            if time.time() - t_print >= 1.0 and win:
                w = np.concatenate(win).astype(np.float64)
                win.clear()
                w -= w.mean(axis=0)
                rms = np.sqrt(np.mean(w**2, axis=0))
                sumsq += np.sum(w**2, axis=0)
                rest = (total - written) / rate
                l_db, r_db = dbfs(rms[0]), dbfs(rms[1])
                print(
                    f"\r  noch {int(rest // 60):02d}:{int(rest % 60):02d}  "
                    f"L {l_db:6.1f} dBFS [{level_bar(l_db)}]  R {r_db:6.1f} dBFS [{level_bar(r_db)}]  "
                    f"verloren={lost}   ",
                    end="",
                )
                t_print = time.time()
    except KeyboardInterrupt:
        print("\n  vorzeitig beendet.")
    finally:
        wav.close()
        client.loop_stop()
        client.disconnect()

    dead = [ch for i, ch in enumerate("LR") if nz[i] == 0]
    meta = {
        "label": label,
        "file": wav_path.name,
        "start_utc": t_start_utc,
        "duration_s": round(written / rate, 2),
        "sample_rate": rate,
        "channels": 2,
        "device": a.device,
        "lost_blocks": lost,
        "duplicate_blocks": dups,
        "gaps": gaps,
        "dead_channels": dead,
        "note": a.notiz or "",
    }
    wav_path.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n  FERTIG: {written / rate:.1f} s gespeichert in {wav_path}")
    print(f"  verlorene Bloecke: {lost}" + (f"   tote Kanaele: {', '.join(dead)} (werden beim Training ignoriert)" if dead else ""))


# ------------------------------------------------------------------ fetch
def cmd_fetch(a):
    from influxdb_client import InfluxDBClient

    if not (a.influx_token and a.influx_org):
        sys.exit("INFLUX_TOKEN und INFLUX_ORG fehlen (Argumente oder pc/.env)")

    dev_filter = f' and r.device == "{a.device}"' if a.device != "+" else ""
    stop = f", stop: {a.stop}" if a.stop else ""
    flux = f"""
from(bucket: "{a.bucket}")
  |> range(start: {a.start}{stop})
  |> filter(fn: (r) => r._measurement == "audio"{dev_filter})
  |> filter(fn: (r) => r._field == "pcm" or r._field == "seq" or r._field == "frames" or r._field == "sample_rate")
  |> pivot(rowKey: ["_time", "device"], columnKey: ["_field"], valueColumn: "_value")
  |> group()
  |> sort(columns: ["_time"])
"""
    print(f"Hole Audio aus InfluxDB ({a.influx_url}, Bucket {a.bucket}, Start {a.start}) ...")
    with InfluxDBClient(url=a.influx_url, token=a.influx_token, org=a.influx_org, timeout=120_000) as c:
        records = c.query_api().query_stream(flux)
        wav = None
        last_seq = None
        blocks = lost = resets = 0
        devices = set()
        t_first = t_last = None
        for rec in records:
            v = rec.values
            devices.add(v.get("device"))
            if len(devices) > 1:
                sys.exit(f"Mehrere Geraete im Zeitraum: {devices} -> --device angeben")
            frames, rate, seq = int(v["frames"]), int(v["sample_rate"]), int(v["seq"])
            pcm = base64.b64decode(v["pcm"])
            if wav is None:
                wav = wave.open(a.out, "wb")
                wav.setnchannels(2)
                wav.setsampwidth(2)
                wav.setframerate(rate)
            if last_seq is not None:
                if seq > last_seq + 1:
                    missing = seq - last_seq - 1
                    lost += missing
                    if missing * frames <= rate * a.max_gap:
                        wav.writeframes(bytes(missing * frames * 4))
                elif seq <= last_seq:
                    resets += 1
            last_seq = seq
            wav.writeframes(pcm)
            blocks += 1
            t_first = t_first or v["_time"]
            t_last = v["_time"]

    if wav is None:
        sys.exit("Keine Audiodaten im Zeitraum gefunden.")
    wav.close()
    print(f"Gespeichert: {a.out}")
    print(f"  Zeitraum   {t_first}  bis  {t_last}")
    print(f"  Bloecke    {blocks}, verloren {lost} (mit Stille gefuellt), ESP-Neustarts {resets}")
    analyze_file(a.out)


# ------------------------------------------------------------------ analyze
def analyze_file(path):
    with wave.open(path, "rb") as w:
        rate, nch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        if sw != 2:
            sys.exit("Nur 16-Bit-WAV wird unterstuetzt")
        x = np.frombuffer(w.readframes(n), dtype="<i2").reshape(-1, nch)

    print(f"\nAnalyse {path}: {n / rate:.1f} s, {rate} Hz, {nch} Kanaele")
    names = ["L (Mic L/R=GND)", "R (Mic L/R=3V3)"]
    for c in range(nch):
        s = channel_stats(x[:, c])
        # dominante Frequenz (ohne DC)
        seg = x[: min(len(x), rate * 10), c].astype(np.float64)
        seg -= seg.mean()
        spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) if len(seg) > 16 else np.zeros(1)
        freqs = np.fft.rfftfreq(len(seg), 1 / rate) if len(seg) > 16 else np.zeros(1)
        f_dom = freqs[np.argmax(spec[1:]) + 1] if len(spec) > 1 else 0
        silent = np.all(x[:, c] == x[0, c])
        print(
            f"  {names[c] if c < 2 else c}: DC={s['dc']:8.1f}  RMS={s['rms']:6.1f} dBFS  "
            f"Peak={s['peak']:6.1f} dBFS  Clipping={s['clip']}  dominant ~{f_dom:.0f} Hz"
            + ("  !! KONSTANT -> Mikrofon/Verdrahtung pruefen" if silent else "")
        )
    if nch == 2:
        corr = correlation(x[:, 0], x[:, 1])
        print(f"  L/R-Korrelation: {corr:+.3f}", end="  ")
        if np.array_equal(x[:, 0], x[:, 1]):
            print("!! Kanaele identisch -> beide L/R-Pins gleich verdrahtet?")
        elif corr > 0.5:
            print("(gut: beide Mikrofone hoeren dasselbe Signal)")
        elif corr < -0.5:
            print("(stark negativ: ein Mikrofon phasengedreht?)")
        else:
            print("(niedrig: bei Stille normal; bei lautem Geraeusch Mikrofone pruefen)")


def cmd_analyze(a):
    analyze_file(a.file)


# ------------------------------------------------------------------ main
def main():
    load_env()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default=env("RE_DEVICE", "esp32s3-01"), help="Geraete-ID ('+' = alle)")
    p.add_argument("--base", default=env("RE_MQTT_BASE", "robustear"))
    sub = p.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("live", help="MQTT live abhoeren/aufnehmen")
    pl.add_argument("--host", default=env("RE_MQTT_HOST", "localhost"), help="IP des Raspberry Pi")
    pl.add_argument("--port", type=int, default=int(env("RE_MQTT_PORT", "1883")))
    pl.add_argument("--user", default=env("RE_MQTT_USER"))
    pl.add_argument("--password", default=env("RE_MQTT_PASS"))
    pl.add_argument("--record", metavar="DATEI.wav", help="Rohdaten zusaetzlich als WAV speichern")
    pl.add_argument("--no-play", action="store_true", help="nicht abspielen (nur anzeigen/aufnehmen)")
    pl.add_argument("--channel", choices=["L", "R", "both"], default="both", help="Wiedergabe-Kanal")
    pl.add_argument("--gain", type=float, default=20.0, help="Wiedergabe-Verstaerkung in dB (Standard 20)")
    pl.add_argument("--seconds", type=float, default=0, help="nach N Sekunden beenden")
    pl.set_defaults(func=cmd_live)

    def mqtt_args(sp):
        sp.add_argument("--host", default=env("RE_MQTT_HOST", "localhost"), help="IP des Raspberry Pi")
        sp.add_argument("--port", type=int, default=int(env("RE_MQTT_PORT", "1883")))
        sp.add_argument("--user", default=env("RE_MQTT_USER"))
        sp.add_argument("--password", default=env("RE_MQTT_PASS"))

    pm = sub.add_parser("monitor", help="Live-Fenster: Wellenform, Pegel, Spektrogramm, Erkennung + Wiedergabe")
    mqtt_args(pm)
    pm.add_argument("--no-play", action="store_true", help="nicht abspielen, nur anzeigen")
    pm.add_argument("--channel", choices=["L", "R", "both"], default="both", help="Wiedergabe-Kanal")
    pm.add_argument("--gain", type=float, default=20.0, help="Wiedergabe-Verstaerkung in dB (Standard 20)")
    pm.add_argument("--window", type=float, default=2.0, help="angezeigte Wellenform in s")
    pm.add_argument("--spec-s", type=float, default=6.0, help="angezeigtes Spektrogramm in s")
    pm.add_argument("--fps", type=float, default=20.0)
    pm.add_argument("--fixed-scale", action="store_true", help="Wellenform immer +-1 (sonst automatisch)")
    pm.set_defaults(func=cmd_monitor)

    pg = sub.add_parser("geraete", help="ESP32-Geraete und ihre IDs finden")
    mqtt_args(pg)
    pg.set_defaults(func=cmd_devices)

    pr = sub.add_parser("record", help="Trainingsdaten mit Label aufnehmen")
    pr.add_argument("--label", required=True, help="z. B. pfeifen, schluessel, klatschen, hintergrund")
    pr.add_argument("--minuten", type=float, default=5.0, help="Aufnahmedauer (Standard 5)")
    pr.add_argument("--countdown", type=int, default=5, help="Sekunden bis zum Start")
    pr.add_argument("--notiz", default="", help="z. B. 'Wohnzimmer, 1 m Abstand'")
    pr.add_argument("--data", default=str(Path(__file__).resolve().parent.parent / "data"), help="Datenordner")
    pr.add_argument("--host", default=env("RE_MQTT_HOST", "localhost"))
    pr.add_argument("--port", type=int, default=int(env("RE_MQTT_PORT", "1883")))
    pr.add_argument("--user", default=env("RE_MQTT_USER"))
    pr.add_argument("--password", default=env("RE_MQTT_PASS"))
    pr.set_defaults(func=cmd_record)

    pf = sub.add_parser("fetch", help="Zeitraum aus InfluxDB als WAV holen")
    pf.add_argument("--influx-url", default=env("RE_INFLUX_URL", "http://localhost:8086"))
    pf.add_argument("--influx-token", default=env("RE_INFLUX_TOKEN"))
    pf.add_argument("--influx-org", default=env("RE_INFLUX_ORG"))
    pf.add_argument("--bucket", default=env("RE_INFLUX_BUCKET_RAW", "robustear_raw"))
    pf.add_argument("--start", default="-5m", help="Flux-Zeit: -5m, -1h oder 2026-11-19T14:00:00Z")
    pf.add_argument("--stop", default=None, help="Flux-Zeit, Standard: jetzt")
    pf.add_argument("--max-gap", type=float, default=5.0, help="Luecken bis N s mit Stille fuellen")
    pf.add_argument("--out", default="robustear_fetch.wav")
    pf.set_defaults(func=cmd_fetch)

    pa = sub.add_parser("analyze", help="WAV-Datei pruefen")
    pa.add_argument("file")
    pa.set_defaults(func=cmd_analyze)

    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
