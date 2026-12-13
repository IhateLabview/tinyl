"""Filtervarianten und Merkmalsberechnung.

Die drei Varianten der Untersuchung:
  raw    - keine Filterung (inkl. DC-Offset des INMP441)
  light  - Hochpass 80 Hz (entfernt DC-Offset und Rumpeln)
  strong - Bandpass 100-7000 Hz + spektrale Rauschunterdrueckung + Pegel-Normalisierung

Fuer alle Varianten werden danach DIESELBEN Merkmale (Log-Mel-Spektrogramm) und
DIESELBE Modellarchitektur verwendet -> nur die Vorverarbeitung unterscheidet sich.

Die Filterfunktionen sind hier zentral definiert; Training, Evaluation und
Live-Erkennung rufen alle preprocess() auf, damit sie garantiert identisch sind.
Wer andere Filter testen will, aendert nur diese Datei und trainiert neu.
"""
from functools import lru_cache
from math import gcd

import numpy as np
from scipy import signal

from . import config as C


# ---------------------------------------------------------------- Grundlagen
def to_float(pcm_int16: np.ndarray) -> np.ndarray:
    return pcm_int16.astype(np.float32) / 32768.0


def resample(x: np.ndarray, sr: int, target: int = C.SR) -> np.ndarray:
    if sr == target:
        return x.astype(np.float32, copy=False)
    g = gcd(int(sr), int(target))
    return signal.resample_poly(x, target // g, sr // g).astype(np.float32)


def fix_length(x: np.ndarray, n: int = C.WIN) -> np.ndarray:
    if len(x) >= n:
        return x[-n:]
    pad_val = float(np.mean(x)) if len(x) else 0.0     # mit DC auffuellen, kein Sprung
    return np.concatenate([np.full(n - len(x), pad_val, np.float32), x]).astype(np.float32)


def rms_db(x: np.ndarray) -> float:
    ac = x - np.mean(x)
    r = float(np.sqrt(np.mean(ac * ac)) + 1e-12)
    return 20 * np.log10(r)


# ---------------------------------------------------------------- Filter
@lru_cache(maxsize=None)
def _sos(kind: str):
    nyq = C.SR / 2
    if kind == "hp80":
        return signal.butter(2, 80 / nyq, btype="highpass", output="sos")
    if kind == "bp":
        return signal.butter(4, [100 / nyq, 7000 / nyq], btype="bandpass", output="sos")
    raise KeyError(kind)


def _sosfilt(sos, x):
    # Anfangszustand = eingeschwungen auf den ersten Wert -> kein Einschwing-Knall durch DC
    zi = signal.sosfilt_zi(sos) * x[0]
    y, _ = signal.sosfilt(sos, x, zi=zi)
    return y.astype(np.float32)


def spectral_gate(x: np.ndarray, oversub: float = 1.5, floor: float = 0.1) -> np.ndarray:
    """Einfache spektrale Subtraktion. Rauschprofil = 10. Perzentil je Frequenz
    innerhalb des Fensters (stationaeres Rauschen wird gedaempft, kurze Ereignisse bleiben).
    Achtung: ein Ton, der >90 % des Fensters fuellt, gilt hier selbst als "Rauschen"."""
    nper, nover = 512, 384
    _, _, Z = signal.stft(x, nperseg=nper, noverlap=nover, boundary="even")
    mag = np.abs(Z)
    noise = np.percentile(mag, 10, axis=1, keepdims=True)
    gain = np.maximum(1.0 - oversub * noise / (mag + 1e-10), floor)
    # Randframes ueberlappen die Spiegel-Erweiterung (Sprung -> breitbandig) und wuerden
    # sonst ungedaempft durchgelassen -> Daempfung der Nachbarframes uebernehmen
    k = nper // (nper - nover) // 2
    if gain.shape[1] > 2 * k + 1:
        gain[:, :k] = gain[:, k:k + 1]
        gain[:, -k:] = gain[:, -k - 1:-k]
    _, y = signal.istft(Z * gain, nperseg=nper, noverlap=nover, boundary=True)
    y = y[: len(x)]
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    # 16 ms Ein-/Ausblenden gegen Rand-Artefakte (Filter-Einschwingen, STFT-Rand)
    n = min(256, len(y) // 4)
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))
    y[:n] *= ramp
    y[-n:] *= ramp[::-1]
    return y.astype(np.float32)


def rms_normalize(x: np.ndarray, target_db: float = -20.0, max_gain_db: float = 30.0) -> np.ndarray:
    """RMS auf target_db bringen, hoechstens max_gain_db verstaerken und nie uebersteuern."""
    peak_db = 20 * np.log10(float(np.max(np.abs(x))) + 1e-12)
    gain_db = min(target_db - rms_db(x), max_gain_db, -0.5 - peak_db)
    y = x * (10 ** (gain_db / 20))
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def f_raw(x):
    return x.astype(np.float32, copy=False)


def f_light(x):
    return _sosfilt(_sos("hp80"), x)


def f_strong(x):
    y = _sosfilt(_sos("bp"), x)
    y = spectral_gate(y)
    return rms_normalize(y)


FILTERS = {"raw": f_raw, "light": f_light, "strong": f_strong}


def preprocess(x16k: np.ndarray, variant: str) -> np.ndarray:
    """x16k: float32-Fenster (16 kHz, ein Kanal, ungefiltert). Gibt gefiltertes Fenster zurueck."""
    return FILTERS[variant](x16k)


# ---------------------------------------------------------------- Merkmale
def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10 ** (m / 2595.0) - 1.0)


@lru_cache(maxsize=None)
def mel_filterbank() -> np.ndarray:
    n_bins = C.N_FFT // 2 + 1
    freqs = np.linspace(0, C.SR / 2, n_bins)
    mels = np.linspace(_hz_to_mel(C.FMIN), _hz_to_mel(C.FMAX), C.N_MELS + 2)
    hz = _mel_to_hz(mels)
    fb = np.zeros((C.N_MELS, n_bins), np.float32)
    for i in range(C.N_MELS):
        lo, ce, hi = hz[i], hz[i + 1], hz[i + 2]
        up = (freqs - lo) / max(ce - lo, 1e-6)
        down = (hi - freqs) / max(hi - ce, 1e-6)
        fb[i] = np.maximum(0, np.minimum(up, down))
    fb[0, 0] = max(fb[0, 0], 1.0)   # DC-Bin explizit im ersten Band (sonst faellt er bei FMIN=0 knapp raus)
    return fb


@lru_cache(maxsize=None)
def _window():
    return np.hanning(C.N_FFT).astype(np.float32)


def n_frames(n_samples: int = C.WIN) -> int:
    return 1 + (n_samples - C.N_FFT) // C.HOP


def logmel(x: np.ndarray) -> np.ndarray:
    """Log-Mel-Spektrogramm, Form (frames, N_MELS) = (97, 40) fuer 1 s."""
    nf = n_frames(len(x))
    idx = np.arange(C.N_FFT)[None, :] + C.HOP * np.arange(nf)[:, None]
    frames = x[idx] * _window()
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    mel = power @ mel_filterbank().T
    return np.log(mel + 1e-6).astype(np.float32)


FEATURE_SHAPE = (n_frames(), C.N_MELS, 1)
