"""Lernkurve: Wie viele Aufnahmen braucht es, bis das Modell gut ist?

    python -m robustear.lernkurve                       # 5, 10, 20, 40, ... Aufnahmen/Klasse, alle Varianten
    python -m robustear.lernkurve --sizes 5 10 20 30 --variants light --seeds 3

Ablauf:
  - Testmenge = alle Test-Aufnahmen aus data/split.json (fuer ALLE Stufen gleich).
  - Fuer jede Stufe n wird ein EIGENES Modell (gleiche CNN wie train.py) mit nur
    n Trainings-Aufnahmen pro Klasse trainiert. Die kleinen Mengen sind in den
    grossen enthalten (gleiche Zufallsreihenfolge) -> "so viel haette ich nur aufgenommen".
  - Mehrere Seeds je Stufe -> Mittelwert +- Streuung.
  - Neue Aufnahmen (python -m robustear.record ...) kommen einfach dazu; split.json
    verteilt sie fest auf train/val/test, nichts wird verworfen.

Ergebnis: results/lernkurve/<zeit>/lernkurve.md + .json, die Modelle daneben in models/
(nicht im Live-Ordner), eine Zeile je Stufe in results/lernkurve/verlauf.csv und per
MQTT robustear/ml/lernkurve -> Bridge -> InfluxDB -> Grafana-Panel "Lernkurve".
"""
import argparse
import json
import os
import time

import numpy as np

from . import config as C
from . import dataset as D
from . import train as T

NOISY = (10, 0)   # zusaetzlich gemessene Stoerabstaende (dB)


def nested_clip_subsets(train_clips, labels, sizes, seed):
    """{n: set(clips)} mit hoechstens n Aufnahmen pro Klasse, verschachtelt (n1 < n2 -> Teilmenge)."""
    rng = np.random.default_rng(1000 + seed)
    out = {n: set() for n in sizes}
    for lab in labels:
        groups = {}
        for c in train_clips:
            if D.label_of(c) == lab:
                groups.setdefault(D.event_of(c), []).append(c)   # mehrere ESP32 = ein Ereignis
        ev = sorted(groups)
        order = [ev[i] for i in rng.permutation(len(ev))]
        for n in sizes:
            out[n].update(c for e in order[:n] for c in groups[e])
    return out


def evaluate(model, X, y, n_classes):
    from .evaluate import metrics
    p = model.predict(X, verbose=0).argmax(1)
    acc, f1, _ = metrics(y.tolist(), p.tolist(), n_classes)
    return acc, f1


def noisy_features(windows, variant, noise, snr, seed=0):
    rng = np.random.default_rng(seed)
    noisy = [(D.mix_noise(w, noise, snr, rng), y, c) for w, y, c in windows]
    return T.to_features(noisy, variant)[0]


def run(a):
    import tensorflow as tf

    split = D.make_split(a.data, seed=a.split_seed)
    labels = split["labels"]
    if not split["test"]:
        raise SystemExit("Keine Testdaten - mindestens 3 Aufnahmen pro Klasse noetig.")
    per_class = {lab: len({D.event_of(c) for c in split["train"] if D.label_of(c) == lab}) for lab in labels}
    n_max = max(per_class.values())
    if a.sizes:
        sizes = sorted({min(s, n_max) for s in a.sizes} | {n_max})
    else:
        sizes, s = [], a.start
        while s < n_max:
            sizes.append(s)
            s *= 2
        sizes.append(n_max)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = os.path.join(a.results, "lernkurve", stamp)
    os.makedirs(os.path.join(out, "models"), exist_ok=True)

    D.DEAD_CHANNELS["n"] = 0
    test_w = D.windows_for(split["test"], labels, a.data)
    val_w = D.windows_for(split["val"], labels, a.data) if split["val"] else []
    train_w = D.windows_for(split["train"], labels, a.data, augment=a.augment, seed=0)
    noise, noise_src = D.load_noise(a.data)
    if D.DEAD_CHANNELS["n"]:
        print(f"Hinweis: {D.DEAD_CHANNELS['n']} tote Mikrofon-Kanaele (nur Nullen) uebersprungen.")
    print(f"Train-Aufnahmen pro Klasse: {per_class}")
    print(f"Stufen (Aufnahmen pro Klasse): {sizes}   Testfenster (fest): {len(test_w)}   "
          f"Stoergeraeusch: {noise_src}")
    print(f"Varianten {a.variants} x {len(sizes)} Stufen x {a.seeds} Seeds = "
          f"{len(a.variants) * len(sizes) * a.seeds} Modelle\n")

    subsets = {s: nested_clip_subsets(split["train"], labels, sizes, s) for s in range(a.seeds)}
    train_clip = np.array([c for _, _, c in train_w])
    rows = []
    for v in a.variants:
        print(f"=== {v} ({C.MODEL_LABELS[v]})")
        Xtr, ytr = T.to_features(train_w, v)
        Xte, yte = T.to_features(test_w, v)
        Xva, yva = T.to_features(val_w, v) if val_w else (None, None)
        Xnoisy = {snr: noisy_features(test_w, v, noise, snr, seed=snr) for snr in NOISY}
        for n in sizes:
            res = []
            for s in range(a.seeds):
                m = np.isin(train_clip, list(subsets[s][n]))
                tf.keras.utils.set_random_seed(s)
                model = T.build_cnn(len(labels))
                model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
                kw = {}
                if Xva is not None:
                    kw["validation_data"] = (Xva, yva)
                    kw["callbacks"] = [tf.keras.callbacks.EarlyStopping(
                        monitor="val_loss", patience=10, restore_best_weights=True)]
                model.fit(Xtr[m], ytr[m], epochs=a.epochs, batch_size=32, shuffle=True, verbose=0, **kw)
                model.save(os.path.join(out, "models", f"{v}_n{n:03d}_s{s}.keras"))
                acc, f1 = evaluate(model, Xte, yte, len(labels))
                noisy = {snr: evaluate(model, Xnoisy[snr], yte, len(labels))[0] for snr in NOISY}
                res.append({"acc": acc, "f1": f1, **{f"acc_{k}db": x for k, x in noisy.items()},
                            "n_windows": int(m.sum())})
                print(f"  {n:>4} Aufn./Klasse  seed {s}:  Acc {acc:.3f}  F1 {f1:.3f}  "
                      + "  ".join(f"@{k}dB {x:.3f}" for k, x in noisy.items()))
            agg = {k: float(np.mean([r[k] for r in res])) for k in res[0]}
            rows.append({
                "model": v, "n_clips": n, "n_train_windows": int(agg["n_windows"]), "n_test": len(test_w),
                "accuracy": agg["acc"], "acc_std": float(np.std([r["acc"] for r in res])), "f1": agg["f1"],
                **{f"acc_{k}db": agg[f"acc_{k}db"] for k in NOISY}, "seeds": a.seeds, "run": stamp,
            })

    write_results(rows, sizes, a, out, labels, noise_src, len(test_w))
    if not a.no_publish:
        publish(rows)


def write_results(rows, sizes, a, out, labels, noise_src, n_test):
    with open(os.path.join(out, "lernkurve.json"), "w", encoding="utf-8") as f:
        json.dump({"labels": labels, "noise": noise_src, "rows": rows}, f, indent=1)

    lines = ["# RobustEar - Lernkurve", "",
             f"Klassen: {', '.join(labels)}  ", f"Testfenster (fest): {n_test}  ",
             f"Seeds je Stufe: {a.seeds}, Stoergeraeusch: {noise_src}  ", f"Lauf: {os.path.basename(out)}", "",
             "| Modell | Aufnahmen/Klasse | Trainingsfenster | Accuracy | Macro-F1 | Acc. 10 dB | Acc. 0 dB |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['n_clips']} | {r['n_train_windows']} | {r['accuracy']:.3f} +- "
                     f"{r['acc_std']:.3f} | {r['f1']:.3f} | {r['acc_10db']:.3f} | {r['acc_0db']:.3f} |")
    lines += ["", "## Wie viel reicht?", ""]
    for v in a.variants:
        rs = [r for r in rows if r["model"] == v]
        accs = [r["accuracy"] for r in rs]
        best = max(accs)
        enough = next(r["n_clips"] for r in rs if r["accuracy"] >= best - a.plateau)
        rising = len(accs) >= 2 and accs[-1] > max(accs[:-1]) + a.plateau
        lines.append(f"- **{v}**: beste Accuracy {best:.3f}; bis auf {a.plateau * 100:.0f} Prozentpunkte erreicht "
                     f"ab **{enough} Aufnahmen pro Klasse**. "
                     + ("Kurve steigt am Ende noch -> mehr aufnehmen lohnt sich." if rising
                        else "Kurve ist am Ende flach -> mehr Aufnahmen derselben Art bringen wenig."))
    md = "\n".join(lines) + "\n"
    with open(os.path.join(out, "lernkurve.md"), "w", encoding="utf-8") as f:
        f.write(md)

    hist = os.path.join(a.results, "lernkurve", "verlauf.csv")
    new = not os.path.exists(hist)
    with open(hist, "a", encoding="utf-8") as f:
        if new:
            f.write("lauf;modell;aufnahmen_pro_klasse;trainingsfenster;testfenster;accuracy;acc_std;f1;acc_10db;acc_0db\n")
        for r in rows:
            f.write(f"{r['run']};{r['model']};{r['n_clips']};{r['n_train_windows']};{r['n_test']};"
                    f"{r['accuracy']:.4f};{r['acc_std']:.4f};{r['f1']:.4f};{r['acc_10db']:.4f};{r['acc_0db']:.4f}\n")
    print("\n" + md)
    print(f"Gespeichert: {out}/lernkurve.md (+ Modelle in models/), Verlauf: {hist}")


def publish(rows):
    try:
        from . import mqtt_util
        cl = mqtt_util.make_client(f"robustear-lernkurve-{os.getpid()}")
        mqtt_util.connect(cl, retries=2)
        cl.publish(C.T_ML_LEARNING, json.dumps(rows), qos=1, retain=True).wait_for_publish(5)
        cl.loop_stop()
        cl.disconnect()
        print("Lernkurve an MQTT gesendet -> Grafana")
    except Exception as e:  # noqa: BLE001
        print(f"(MQTT nicht erreichbar, Ergebnisse nur als Datei: {e})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=["raw", "light", "strong"], choices=["raw", "light", "strong"])
    ap.add_argument("--sizes", nargs="+", type=int, help="Aufnahmen pro Klasse, z.B. 5 10 20 30")
    ap.add_argument("--start", type=int, default=5, help="kleinste Stufe beim Verdoppeln")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--augment", type=int, default=3)
    ap.add_argument("--plateau", type=float, default=0.02, help="'gut genug' = so nah am besten Ergebnis")
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--data", default=C.DATA_DIR)
    ap.add_argument("--results", default=C.RESULTS_DIR)
    ap.add_argument("--no-publish", action="store_true")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
