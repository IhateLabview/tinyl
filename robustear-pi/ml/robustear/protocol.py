"""Binaerformat der Audio-Nachrichten vom ESP32 (siehe Firmware, audio_hdr_t).

    char     magic[4]      "REA1"
    uint32   seq
    uint64   timestamp_us
    uint32   sample_rate
    uint16   channels      (2)
    uint16   bits          (16)
    uint32   frames
    int16    pcm[frames * channels]   interleaved L,R
alles little endian, Header = 28 Byte.
"""
import struct
from dataclasses import dataclass

import numpy as np

HEADER = struct.Struct("<4sIQIHHI")
MAGIC = b"REA1"
assert HEADER.size == 28


@dataclass
class AudioBlock:
    seq: int
    timestamp_us: int
    sample_rate: int
    channels: int
    frames: int
    pcm: np.ndarray          # int16, Form (frames, channels)


def parse_audio(payload: bytes) -> AudioBlock:
    if len(payload) < HEADER.size:
        raise ValueError(f"Nachricht zu kurz ({len(payload)} Byte)")
    magic, seq, ts, sr, ch, bits, frames = HEADER.unpack_from(payload, 0)
    if magic != MAGIC:
        raise ValueError(f"falsches Magic {magic!r}")
    if bits != 16:
        raise ValueError(f"nur 16 Bit unterstuetzt, bekommen {bits}")
    n = frames * ch
    expected = HEADER.size + 2 * n
    if len(payload) < expected:
        raise ValueError(f"Nachricht {len(payload)} Byte, erwartet {expected}")
    pcm = np.frombuffer(payload, dtype="<i2", count=n, offset=HEADER.size).reshape(frames, ch)
    return AudioBlock(seq, ts, sr, ch, frames, pcm)


def build_audio(seq: int, timestamp_us: int, sample_rate: int, pcm: np.ndarray) -> bytes:
    """Gegenstueck zu parse_audio (fuer den ESP-Simulator und Tests)."""
    pcm = np.ascontiguousarray(pcm, dtype="<i2")
    frames, ch = pcm.shape
    return HEADER.pack(MAGIC, seq & 0xFFFFFFFF, timestamp_us, sample_rate, ch, 16, frames) + pcm.tobytes()


def device_from_topic(topic: str) -> str:
    # robustear/<id>/audio -> <id>
    parts = topic.split("/")
    return parts[1] if len(parts) >= 3 else "unknown"
