"""
RobustEar Signalverarbeitung: Filtervarianten + Log-Mel-Merkmale.

Wird vom Training (robustear_ml.py) UND spaeter vom Live-Dienst auf dem Pi
verwendet, damit beide exakt dieselbe Verarbeitung haben.

Ablauf pro 1-s-Fenster:
    Rohsignal (int16, mit 0.25 s Vorlauf) -> Filter (roh/leicht/stark) -> Log-Mel (immer gleich)

Der Vorlauf (CTX) ist noetig, damit die IIR-Filter eingeschwungen sind, bevor
das eigentliche Fenster beginnt. Live laeuft der Filter durchgehend, dort gibt
es kein Einschwingen; mit dem Vorlauf verhalten sich Training und Live gleich.
"""

import numpy as np
from scipy.signal import butter, istft, sosfilt, stft

SR = 16000          # Abtastrate
WIN = SR            # Fensterlaenge 1 s
CTX = SR // 4       # 0.25 s Vorlauf fuer die Filter
N_FFT = 512         # 32 ms
HOP = 160           # 10 ms
N_MELS = 64
FMIN, FMAX = 20, 8000
N_FRAMES = 1 + (WIN - N_FFT) // HOP   # 97

VARIANTS = ("roh", "leicht", "stark")
VARIANT_INFO = {
    "roh": "keine Vorverarbeitung (inkl. DC-Offset)",
    "leicht": "Butterworth-Hochpass 4. Ordnung 80 Hz (DC + Rumpeln)",
    "stark": "Hochpass 80 Hz + Bandpass 100-7000 Hz + Rauschunterdrueckung (Spectral Gating) + RMS-Normalisierung",
}

_SOS_HP = butter(4, 80, btype="highpass", fs=SR, output="sos")
_SOS_BP = butter(4, [100, 7000], btype="bandpass", fs=SR, output="sos")
_GATE_NPERSEG, _GATE_NOVERLAP = 512, 384
_GATE_K = 1.5          # Schwelle = Mittelwert + K * Std des Rauschens
_GATE_FLOOR = 0.1      # min. Verstaerkung (-20 dB), vermeidet "musical noise"
_TARGET_RMS = 0.1      # -20 dBFS nach Normalisierung

_MEL = None


def _mel_basis():
    global _MEL
    if _MEL is None:
        import librosa

        _MEL = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX).astype(np.float32)
    return _MEL


# ------------------------------------------------------------------ Filter
def _hp_bp(x):
    return sosfilt(_SOS_BP, sosfilt(_SOS_HP, x))


def estimate_noise_profile(windows_ctx):
    """Rauschprofil (pro Frequenz) aus Hintergrund-Fenstern, nach Hoch-/Bandpass.

    windows_ctx: Iterable von int16-Arrays der Laenge CTX+WIN.
    Rueckgabe: Schwelle pro STFT-Bin (Betrag), oder None ohne Daten.
    """
    mags = []
    for w in windows_ctx:
        y = _hp_bp(w.astype(np.float32) / 32768.0)[CTX:]
        _, _, Z = stft(y, nperseg=_GATE_NPERSEG, noverlap=_GATE_NOVERLAP)
        mags.append(np.abs(Z))
    if not mags:
        return None
    m = np.concatenate(mags, axis=1)
    return (m.mean(axis=1) + _GATE_K * m.std(axis=1)).astype(np.float32)


def spectral_gate(y, noise_profile):
    if noise_profile is None:
        return y
    _, _, Z = stft(y, nperseg=_GATE_NPERSEG, noverlap=_GATE_NOVERLAP)
    mag = np.abs(Z) + 1e-12
    gain = np.sqrt(np.clip(1.0 - (noise_profile[:, None] / mag) ** 2, 0.0, 1.0))
    gain = np.maximum(gain, _GATE_FLOOR)
    _, out = istft(Z * gain, nperseg=_GATE_NPERSEG, noverlap=_GATE_NOVERLAP)
    out = out[: len(y)]
    if len(out) < len(y):
        out = np.pad(out, (0, len(y) - len(out)))
    return out.astype(np.float32)


def rms_normalize(y):
    rms = float(np.sqrt(np.mean(y**2)))
    if rms < 1e-6:
        return y
    return np.clip(y * (_TARGET_RMS / rms), -1.0, 1.0).astype(np.float32)


def apply_filter(x_ctx, variant, noise_profile=None):
    """int16-Fenster mit Vorlauf (CTX+WIN) -> gefiltertes float32-Fenster (WIN), Skala +-1."""
    x = x_ctx.astype(np.float32) / 32768.0
    if variant == "roh":
        return x[CTX:]
    if variant == "leicht":
        return sosfilt(_SOS_HP, x)[CTX:].astype(np.float32)
    if variant == "stark":
        y = _hp_bp(x)[CTX:].astype(np.float32)
        y = spectral_gate(y, noise_profile)
        return rms_normalize(y)
    raise ValueError(f"unbekannte Variante: {variant}")


# ------------------------------------------------------------------ Merkmale
def logmel(y):
    """float32-Fenster (WIN) -> Log-Mel (N_FRAMES x N_MELS) in dB."""
    frames = np.lib.stride_tricks.sliding_window_view(y, N_FFT)[::HOP]
    spec = np.abs(np.fft.rfft(frames * np.hanning(N_FFT).astype(np.float32), axis=1)) ** 2
    mel = spec @ _mel_basis().T
    return (10.0 * np.log10(mel + 1e-10)).astype(np.float32)


def features(x_ctx, variant, noise_profile=None):
    return logmel(apply_filter(x_ctx, variant, noise_profile))


def window_rms_dbfs(x_ctx):
    """Pegel eines Fensters nach 80-Hz-Hochpass (fuer die Aktivitaetserkennung)."""
    y = sosfilt(_SOS_HP, x_ctx.astype(np.float32) / 32768.0)[CTX:]
    rms = float(np.sqrt(np.mean(y**2)))
    return -120.0 if rms <= 0 else 20.0 * np.log10(rms)
