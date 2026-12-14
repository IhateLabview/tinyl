"""Datensatz: WAV-Aufnahmen in data/raw/<klasse>/*.wav (Stereo, so wie vom ESP32 geliefert).

- Train/Test-Aufteilung erfolgt pro AUFNAHME (nicht pro Fenster) und wird in
  data/split.json gespeichert -> alle Varianten werden mit exakt denselben
  Daten trainiert und getestet (Vergleichbarkeit!).
- Beide Mikrofone liefern je ein Trainingsbeispiel (doppelte Datenmenge);
  beide Kanaele einer Aufnahme landen immer im selben Teil (kein Datenleck).
"""
import glob
import json
import os
import random
import zlib

import numpy as np
from scipy.io import wavfile

from . import config as C
from . import dsp

SPLIT_FILE = "split.json"


def read_wav(path):
    sr, x = wavfile.read(path)
    if x.ndim == 1:
        x = x[:, None]
    if x.dtype != np.int16:
        raise ValueError(f"{path}: erwartet 16-Bit-PCM, ist {x.dtype}")
    return sr, x


def write_wav(path, sr, pcm_int16):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    wavfile.write(path, sr, np.asarray(pcm_int16, dtype=np.int16))


def list_clips(data_dir=C.DATA_DIR):
    base = os.path.join(data_dir, "raw")
    labels = sorted(d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))
                    and glob.glob(os.path.join(base, d, "*.wav"))) if os.path.isdir(base) else []
    clips = []
    for lab in labels:
        for p in sorted(glob.glob(os.path.join(base, lab, "*.wav"))):
            clips.append((os.path.relpath(p, data_dir).replace(os.sep, "/"), lab))   # wie in split.json
    return labels, clips


def make_split(data_dir=C.DATA_DIR, test_frac=0.2, val_frac=0.15, seed=42, force=False):
    path = os.path.join(data_dir, SPLIT_FILE)
    labels, clips = list_clips(data_dir)
    if not clips:
        raise SystemExit(f"Keine Aufnahmen in {data_dir}/raw/<klasse>/*.wav gefunden. Zuerst aufnehmen (record).")
    if os.path.exists(path) and not force:
        with open(path, encoding="utf-8") as f:
            split = json.load(f)
        known = set(split["train"]) | set(split["val"]) | set(split["test"])
        new = [c for c, _ in clips if c not in known]
        if new or split["labels"] != labels:
            # Neue Aufnahmen fest (per Dateiname) auf train/val/test verteilen: alte Aufnahmen
            # bleiben wo sie sind, die Testmenge waechst mit -> nichts wird verworfen.
            counts = {"train": 0, "val": 0, "test": 0}
            for c in new:
                part = _part_of(c, test_frac, val_frac, seed)
                split[part].append(c)
                counts[part] += 1
            print(f"{len(new)} neue Aufnahmen aufgeteilt: {counts['train']} train / {counts['val']} val / "
                  f"{counts['test']} test. Alle Varianten neu trainieren, damit sie vergleichbar bleiben.")
            split["labels"] = labels
            with open(path, "w", encoding="utf-8") as f:
                json.dump(split, f, indent=1)
        return split

    rng = random.Random(seed)
    split = {"labels": labels, "train": [], "val": [], "test": [], "seed": seed}
    for lab in labels:
        # nach Ereignis gruppieren: gleichzeitige Aufnahmen mehrerer ESP32 bleiben zusammen
        groups = {}
        for c, l in clips:
            if l == lab:
                groups.setdefault(event_of(c), []).append(c)
        ev = sorted(groups)
        rng.shuffle(ev)
        n_test = max(1, round(len(ev) * test_frac)) if len(ev) >= 3 else 0
        n_val = max(1, round(len(ev) * val_frac)) if len(ev) >= 5 else 0
        for part, sel in (("test", ev[:n_test]), ("val", ev[n_test:n_test + n_val]),
                          ("train", ev[n_test + n_val:])):
            split[part] += [c for e in sel for c in groups[e]]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(split, f, indent=1)
    print(f"split.json erstellt: {len(split['train'])} train / {len(split['val'])} val / "
          f"{len(split['test'])} test Aufnahmen, Klassen: {labels}")
    return split


DEVICE_SEP = "__"   # <label>_<zeit>_<nr>__<geraet>.wav = Aufnahme eines Geraets bei mehreren ESP32


def event_of(relpath):
    """Aufnahme-Ereignis ohne Geraeteteil: gleichzeitige Aufnahmen mehrerer ESP32 -> gleicher Schluessel."""
    rp = relpath.replace(os.sep, "/")
    stem, ext = os.path.splitext(rp)
    return stem.split(DEVICE_SEP)[0] + ext


def _part_of(relpath, test_frac, val_frac, seed):
    """Feste Zuteilung einer Aufnahme ueber einen Hash des Ereignisses (reproduzierbar).
    Alle Geraete eines Ereignisses landen im selben Teil (kein Datenleck zwischen train und test)."""
    h = zlib.crc32(f"{seed}:{event_of(relpath)}".encode()) / 2**32
    return "test" if h < test_frac else "val" if h < test_frac + val_frac else "train"


def label_of(relpath):
    return os.path.basename(os.path.dirname(relpath))


# ---------------------------------------------------------------- Fenster
def _envelope(x):
    """Energieverlauf (10 ms) eines hochpassgefilterten Signals - nur zur Fensterwahl."""
    y = dsp.f_light(x)
    n = len(y) // C.HOP
    return (y[: n * C.HOP].reshape(n, C.HOP) ** 2).mean(axis=1)


def crop_window(x, rng=None, max_shift_s=0.15):
    """1-s-Fenster um das lauteste Ereignis der Aufnahme (optional zufaellig verschoben)."""
    if len(x) <= C.WIN:
        return dsp.fix_length(x)
    env = _envelope(x)
    center = (int(np.argmax(env)) * C.HOP + C.HOP // 2) if len(env) else len(x) // 2
    if rng is not None:
        center += int(rng.uniform(-max_shift_s, max_shift_s) * C.SR)
    start = int(np.clip(center - C.WIN // 2, 0, len(x) - C.WIN))
    return x[start:start + C.WIN].astype(np.float32)


DEAD_CHANNELS = {"n": 0}   # Zaehler: uebersprungene tote Kanaele (Mikrofon liefert nur Nullen)


def load_clip_channels(relpath, data_dir=C.DATA_DIR):
    """-> Liste der Kanaele als float32 @16 kHz (ungefiltert). Tote Kanaele (konstant, z.B. alles 0,
    weil ein Mikrofon nicht angeschlossen ist) werden weggelassen - sonst lernt/testet das Modell Stille."""
    sr, pcm = read_wav(os.path.join(data_dir, relpath))
    out = []
    for c in range(pcm.shape[1]):
        if np.ptp(pcm[:, c]) == 0:
            DEAD_CHANNELS["n"] += 1
            continue
        out.append(dsp.resample(dsp.to_float(pcm[:, c]), sr))
    return out


def windows_for(relpaths, labels, data_dir=C.DATA_DIR, augment=0, seed=0):
    """Erzeugt (fenster_roh, label_idx, clip) fuer alle Kanaele aller Aufnahmen.
    augment = Anzahl zusaetzlicher zufaellig verschobener/verstaerkter Kopien je Kanal."""
    rng = np.random.default_rng(seed)
    out = []
    for rp in relpaths:
        y = labels.index(label_of(rp))
        for ch in load_clip_channels(rp, data_dir):
            out.append((crop_window(ch), y, rp))
            for _ in range(augment):
                w = crop_window(ch, rng)
                g = 10 ** (rng.uniform(-6, 6) / 20)          # +-6 dB, nur auf den Wechselanteil
                m = float(np.mean(w))
                out.append((m + g * (w - m), y, rp))
    return out


# ---------------------------------------------------------------- Stoergeraeusche
def load_noise(data_dir=C.DATA_DIR):
    """Stoergeraeusche aus data/noise/*.wav; falls keine vorhanden: rosa Rauschen."""
    files = sorted(glob.glob(os.path.join(data_dir, "noise", "*.wav")))
    chunks = []
    for p in files:
        sr, pcm = read_wav(p)
        for c in range(pcm.shape[1]):
            x = dsp.resample(dsp.to_float(pcm[:, c]), sr)
            chunks.append(x - x.mean())
    if chunks:
        return np.concatenate(chunks), "aufgenommen (data/noise)"
    rng = np.random.default_rng(1)
    white = rng.standard_normal(C.SR * 30)
    f = np.fft.rfftfreq(len(white), 1 / C.SR)
    spec = np.fft.rfft(white) / np.sqrt(np.maximum(f, 20))
    pink = np.fft.irfft(spec, len(white)).astype(np.float32)
    return pink / np.std(pink) * 0.05, "synthetisch (rosa Rauschen)"


def mix_noise(x, noise, snr_db, rng):
    start = int(rng.integers(0, max(1, len(noise) - len(x))))
    n = noise[start:start + len(x)]
    ac = x - x.mean()
    p_sig = float(np.mean(ac * ac)) + 1e-12
    p_noise = float(np.mean(n * n)) + 1e-12
    n = n * np.sqrt(p_sig / (p_noise * 10 ** (snr_db / 10)))
    return np.clip(x + n, -1, 1).astype(np.float32)
