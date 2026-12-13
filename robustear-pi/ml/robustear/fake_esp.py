"""ESP32-Simulator: sendet Audio im exakt gleichen Binaerformat wie die Firmware.
Praktisch zum Testen des ganzen Stacks ohne Hardware.

    python -m robustear.fake_esp                       # synthetisch: Klatschen / Pfeifen / Stille
    python -m robustear.fake_esp --wav data/raw/klatschen/*.wav   # echte Aufnahmen abspielen (Schleife)
"""
import argparse
import json
import time

import numpy as np

from . import config as C
from . import dataset, mqtt_util, protocol


def synth_event(kind, sr, rng):
    n = int(sr * 1.0)
    t = np.arange(n) / sr
    if kind == "klatschen":
        env = np.exp(-t * 40)
        x = rng.standard_normal(n) * env * 0.5
    elif kind == "pfeifen":
        f = rng.uniform(1500, 2500)
        env = np.clip(np.minimum(t / 0.05, (0.6 - t) / 0.05), 0, 1)
        x = 0.3 * np.sin(2 * np.pi * (f + 80 * np.sin(2 * np.pi * 5 * t)) * t) * env
    else:
        x = np.zeros(n)
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="sim")
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--frames", type=int, default=512)
    ap.add_argument("--wav", nargs="*", help="WAV-Dateien abspielen statt Synthese")
    ap.add_argument("--qos", type=int, default=0)
    a = ap.parse_args()

    rng = np.random.default_rng()
    base = f"robustear/{a.device}"
    cl = mqtt_util.make_client(f"robustear-fake-{a.device}",
                               will=(f"{base}/status", json.dumps({"state": "offline"}), 1, True))
    mqtt_util.connect(cl)
    cl.publish(f"{base}/status", json.dumps({"state": "online", "sample_rate": a.sr, "channels": 2}), 1, True)

    def source():
        """liefert endlos Stereo-Float-Segmente (n, 2)"""
        if a.wav:
            while True:
                for p in a.wav:
                    sr, pcm = dataset.read_wav(p)
                    if sr != a.sr:
                        raise SystemExit(f"{p}: {sr} Hz, Simulator laeuft mit --sr {a.sr}")
                    if pcm.shape[1] == 1:
                        pcm = np.repeat(pcm, 2, axis=1)
                    print(f"spiele {p}")
                    yield pcm.astype(np.float32) / 32768, True
        kinds = ["stille", "klatschen", "stille", "pfeifen"]
        i = 0
        while True:
            kind = kinds[i % len(kinds)]
            i += 1
            x = synth_event(kind, a.sr, rng)
            print(f"sende: {kind}")
            st = np.stack([x, x * 0.9], axis=1)
            yield st, False

    seq, t0 = 0, time.monotonic()
    dc = np.array([-0.035, -0.028])                       # typischer INMP441-DC-Offset
    hum_ph = 0.0
    sent_level = 0
    for seg, is_wav in source():
        pos = 0
        while pos < len(seg):
            blk = seg[pos:pos + a.frames]
            pos += a.frames
            if len(blk) < a.frames:
                blk = np.pad(blk, ((0, a.frames - len(blk)), (0, 0)), mode="edge" if is_wav else "constant")
            if not is_wav:
                n = len(blk)
                hum = 0.004 * np.sin(hum_ph + 2 * np.pi * 50 * np.arange(n) / a.sr)
                hum_ph += 2 * np.pi * 50 * n / a.sr
                blk = blk + dc + hum[:, None] + rng.standard_normal((n, 2)) * 0.003
            pcm = np.clip(blk * 32768, -32768, 32767).astype(np.int16)
            ts = int((time.monotonic() - t0) * 1e6)
            cl.publish(f"{base}/audio", protocol.build_audio(seq, ts, a.sr, pcm), qos=a.qos)
            seq += 1
            sent_level += 1
            if sent_level >= 4:
                sent_level = 0
                ac = pcm.astype(np.float32) - pcm.mean(axis=0)
                rms = 20 * np.log10(np.sqrt((ac ** 2).mean(axis=0)) / 32768 + 1e-9)
                pk = 20 * np.log10(np.abs(ac).max(axis=0) / 32768 + 1e-9)
                cl.publish(f"{base}/level", json.dumps({"rms_l": round(float(rms[0]), 1), "rms_r": round(float(rms[1]), 1),
                                                        "peak_l": round(float(pk[0]), 1), "peak_r": round(float(pk[1]), 1),
                                                        "seq": seq, "dropped": 0}))
            # Echtzeit einhalten
            target = t0 + seq * a.frames / a.sr
            d = target - time.monotonic()
            if d > 0:
                time.sleep(d)


if __name__ == "__main__":
    main()
