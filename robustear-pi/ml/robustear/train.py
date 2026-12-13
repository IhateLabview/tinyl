"""Training der Varianten raw / light / strong mit IDENTISCHER CNN-Architektur.

    python -m robustear.train --variant all
    python -m robustear.train --variant light --epochs 60

Ergebnis je Variante: models/<variant>.tflite, .json (Meta), .keras, results/train_<variant>.json
"""
import argparse
import json
import os
import time

import numpy as np

from . import config as C
from . import dataset as D
from . import dsp


def build_cnn(n_classes, input_shape=dsp.FEATURE_SHAPE):
    import tensorflow as tf
    L = tf.keras.layers
    inp = L.Input(shape=input_shape)
    x = L.BatchNormalization()(inp)          # lernt Skalierung der Log-Mel-Werte (gilt fuer alle Varianten)
    for filters in (16, 32, 64):
        x = L.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = L.BatchNormalization()(x)
        x = L.ReLU()(x)
        x = L.MaxPooling2D(2)(x)
    x = L.GlobalAveragePooling2D()(x)
    x = L.Dropout(0.3)(x)
    out = L.Dense(n_classes, activation="softmax")(x)
    return tf.keras.Model(inp, out, name="robustear_cnn")


def to_features(windows, variant):
    X = np.stack([dsp.logmel(dsp.preprocess(w, variant)) for w, _, _ in windows])[..., None]
    y = np.array([lab for _, lab, _ in windows], np.int32)
    return X, y


def export_tflite(model, path):
    import contextlib
    import io

    import tensorflow as tf
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    with contextlib.redirect_stdout(io.StringIO()):     # Konverter ist sehr gespraechig
        data = conv.convert()
    with open(path, "wb") as f:
        f.write(data)
    return len(data)


def train_variant(variant, split, epochs, augment, seed, data_dir, models_dir, results_dir):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    labels = split["labels"]
    print(f"\n=== Variante '{variant}' ({C.MODEL_LABELS[variant]}) ===")
    t0 = time.time()
    tr = D.windows_for(split["train"], labels, data_dir, augment=augment, seed=seed)
    va = D.windows_for(split["val"], labels, data_dir) if split["val"] else []
    Xtr, ytr = to_features(tr, variant)
    print(f"Trainingsfenster: {len(Xtr)}  Validierung: {len(va)}  (Merkmale {time.time()-t0:.1f}s)")

    model = build_cnn(len(labels))
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    cbs = []
    fit_kw = {}
    if va:
        Xva, yva = to_features(va, variant)
        fit_kw["validation_data"] = (Xva, yva)
        cbs.append(tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True))
    hist = model.fit(Xtr, ytr, epochs=epochs, batch_size=32, shuffle=True, callbacks=cbs, verbose=2, **fit_kw)

    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    model.save(os.path.join(models_dir, f"{variant}.keras"))
    size = export_tflite(model, os.path.join(models_dir, f"{variant}.tflite"))
    meta = {
        "name": variant, "filter": variant, "input": "mel", "labels": labels, "sr": C.SR,
        "window_s": C.WIN_S, "n_mels": C.N_MELS, "params": int(model.count_params()),
        "tflite_bytes": size, "train_windows": int(len(Xtr)), "epochs_run": len(hist.history["loss"]),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(models_dir, f"{variant}.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    with open(os.path.join(results_dir, f"train_{variant}.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "history": {k: [float(v) for v in vs] for k, vs in hist.history.items()}}, f, indent=1)
    print(f"-> models/{variant}.tflite ({size/1024:.1f} KB, {meta['params']} Parameter, {time.time()-t0:.0f}s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="all", choices=["all", "raw", "light", "strong"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--augment", type=int, default=3, help="zusaetzliche verschobene Kopien je Kanal")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resplit", action="store_true", help="Train/Test-Aufteilung neu erzeugen")
    ap.add_argument("--data", default=C.DATA_DIR)
    ap.add_argument("--models", default=C.MODELS_DIR)
    ap.add_argument("--results", default=C.RESULTS_DIR)
    a = ap.parse_args()

    split = D.make_split(a.data, seed=a.seed, force=a.resplit)
    variants = ["raw", "light", "strong"] if a.variant == "all" else [a.variant]
    for v in variants:
        train_variant(v, split, a.epochs, a.augment, a.seed, a.data, a.models, a.results)
    print("\nFertig. Jetzt evaluieren:  python -m robustear.evaluate")


if __name__ == "__main__":
    main()
