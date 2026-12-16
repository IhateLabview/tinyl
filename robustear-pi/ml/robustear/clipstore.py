"""Audio-Ausschnitte der Live-Erkennung in InfluxDB (zum Nachpruefen von Fehlvorhersagen).

Idee: Die Trainingsdaten liegen als WAV-Dateien auf dem Pi (data/raw). In der Datenbank
liegen die LIVE-Ergebnisse. Damit man eine verdaechtige Vorhersage im Dashboard anhoeren
kann, speichert der ML-Dienst zu ausgewaehlten Vorhersagen genau das 1-s-Fenster, das das
Modell bekommen hat - verlustfrei komprimiert (FLAC), damit nichts verfaelscht wird.

  Bucket <INFLUX_BUCKET>        audio_clip [device, model, reason]  class, confidence, rms_db, bytes
                                review     [device, model]          predicted, truth, correct (1/0)
  Bucket <AUDIO_BUCKET>         audio      [device]                 data (Base64), codec, sr, channels
  (eigener Bucket mit kurzer Aufbewahrung, Standard 7 Tage)

Gleicher Zeitstempel = gleiche Vorhersage: prediction, audio_clip, audio und review teilen
sich den Zeitpunkt der Vorhersage (ts aus dem ML-Dienst).
"""
import base64
import io
import logging
import re
import wave
import zlib
from datetime import datetime, timezone

import numpy as np

from . import config as C

log = logging.getLogger("clips")

MAX_FIELD = 60_000      # InfluxDB: Text-Felder max. 64 KB


# ------------------------------------------------------------------ Kodierung
def encode(pcm: np.ndarray, sr: int):
    """int16 (frames, ch) -> (codec, bytes). FLAC (verlustfrei); ohne soundfile zlib."""
    pcm = np.ascontiguousarray(pcm, dtype=np.int16)
    try:
        import soundfile as sf
        buf = io.BytesIO()
        sf.write(buf, pcm, sr, format="FLAC", subtype="PCM_16")
        return "flac", buf.getvalue()
    except Exception:  # noqa: BLE001  (soundfile fehlt o.ae.)
        return "pcm16-zlib", zlib.compress(pcm.astype("<i2").tobytes(), 6)


def decode(codec: str, data: bytes, channels: int):
    """-> int16 (frames, ch)"""
    if codec == "flac":
        import soundfile as sf
        x, _ = sf.read(io.BytesIO(data), dtype="int16", always_2d=True)
        return x
    if codec == "pcm16-zlib":
        return np.frombuffer(zlib.decompress(data), dtype="<i2").reshape(-1, channels)
    raise ValueError(f"unbekannter Codec {codec}")


def pack(pcm: np.ndarray, sr: int, keep_channels=None):
    """-> dict fuer MQTT (Base64). Passt es nicht in ein Influx-Feld, nur die genutzten Kanaele."""
    for chans in (None, keep_channels, (keep_channels or [0])[:1]):
        x = pcm if chans is None else pcm[:, list(chans)]
        codec, data = encode(x, sr)
        b64 = base64.b64encode(data).decode()
        if len(b64) <= MAX_FIELD:
            return {"codec": codec, "sr": int(sr), "channels": int(x.shape[1]), "data": b64,
                    "bytes": len(data), "raw_bytes": int(x.nbytes)}
    log.warning("Ausschnitt zu gross fuer InfluxDB (%d Byte) - nicht gespeichert", len(b64))
    return None


def to_wav(pcm: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(pcm.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.ascontiguousarray(pcm, dtype="<i2").tobytes())
    return buf.getvalue()


def ns_of(ts: float) -> int:
    """Sekunden (float) -> Nanosekunden, auf ms gerundet (gleich in allen Measurements)."""
    return int(round(ts * 1000)) * 1_000_000


def dt_of_ms(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc)


# ------------------------------------------------------------------ Lesen (fuer die Pruefseite)
_SAFE = re.compile(r"[A-Za-z0-9_.-]{1,64}")


def _s(v):
    """Flux-String-Literal; nur harmlose Zeichen erlaubt."""
    if not _SAFE.fullmatch(str(v)):
        raise ValueError(f"ungueltiger Wert {v!r}")
    return f'"{v}"'


def _t(ms):
    return dt_of_ms(int(ms)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

class Reader:
    def __init__(self):
        from influxdb_client import InfluxDBClient
        self.cl = InfluxDBClient(url=C.INFLUX_URL, token=C.INFLUX_TOKEN, org=C.INFLUX_ORG, timeout=15_000)
        self.q = self.cl.query_api()

    def _rows(self, flux):
        out = []
        for table in self.q.query(flux):
            for rec in table.records:
                out.append(rec.values)
        return out

    def clips(self, start_ms, stop_ms, device=None, reason=None, limit=200):
        """Metadaten der Ausschnitte im Zeitraum, neueste zuerst, inkl. Pruefergebnis.
        (InfluxDB OSS kennt keine Query-Parameter -> Werte geprueft und als Literal eingesetzt)"""
        rng = f"range(start: {_t(start_ms)}, stop: {_t(stop_ms + 1)})"
        flt = f" and r.device == {_s(device)}" if device else ""
        if reason:
            flt_r = f" and r.reason == {_s(reason)}"
        else:
            flt_r = ""
        meta = self._rows(f'''
from(bucket: {_s(C.INFLUX_BUCKET)}) |> {rng}
  |> filter(fn: (r) => r._measurement == "audio_clip"{flt}{flt_r})
  |> pivot(rowKey: ["_time"], columnKey: ["_field"], valueColumn: "_value")
  |> group() |> sort(columns: ["_time"], desc: true) |> limit(n: {int(limit)})''')
        rev = self._rows(f'''
from(bucket: {_s(C.INFLUX_BUCKET)}) |> {rng}
  |> filter(fn: (r) => r._measurement == "review"{flt})
  |> pivot(rowKey: ["_time"], columnKey: ["_field"], valueColumn: "_value") |> group()''')
        reviews = {(r["device"], int(round(r["_time"].timestamp() * 1000))): r for r in rev}
        for m in meta:
            m["t_ms"] = int(round(m["_time"].timestamp() * 1000))
            r = reviews.get((m["device"], m["t_ms"]))
            m["truth"] = r.get("truth") if r else None
        return meta

    def audio(self, device, t_ms):
        """-> (pcm int16 (frames, ch), sr) oder None (z.B. Aufbewahrungsfrist abgelaufen)"""
        from influxdb_client.rest import ApiException
        try:
            rows = self._audio_rows(device, t_ms)
        except ApiException as e:
            if e.status == 404:          # Bucket (noch) nicht vorhanden
                return None
            raise
        if not rows:
            return None
        r = rows[0]
        pcm = decode(r["codec"], base64.b64decode(r["data"]), int(r["channels"]))
        return pcm, int(r["sr"])

    def _audio_rows(self, device, t_ms):
        return self._rows(f'''
from(bucket: {_s(C.AUDIO_BUCKET)}) |> range(start: {_t(t_ms)}, stop: {_t(t_ms + 1)})
  |> filter(fn: (r) => r._measurement == "audio" and r.device == {_s(device)})
  |> pivot(rowKey: ["_time"], columnKey: ["_field"], valueColumn: "_value")''')
