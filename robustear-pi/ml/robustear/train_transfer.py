"""BONUS: Transfer Learning mit YAMNet (vortrainiert auf AudioSet, 521 Klassen).

YAMNet wird eingefroren und liefert 1024-dimensionale Embeddings; trainiert wird nur
ein kleiner Klassifikationskopf. Exportiert wird ein kombiniertes TFLite-Modell
(Wellenform 16000 Samples -> Klassenwahrscheinlichkeiten).

    python -m robustear.train_transfer                 # Eingang: leicht gefiltert
    python -m robustear.train_transfer --filter raw

Benoetigt Internet beim ersten Start (YAMNet-Download von Kaggle/TF-Hub).
"""
import argparse
import json
import os
import time

import numpy as np

from . import config as C
from . import dataset as D
from . import dsp

YAMNET_URL = os.environ.get("YAMNET_URL", "https://www.kaggle.com/models/google/yamnet/TensorFlow2/yamnet/1")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--filter", default="light", choices=["raw", "light", "strong"])
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--augment", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data", default=C.DATA_DIR)
    ap.add_argument("--models", default=C.MODELS_DIR)
    ap.add_argument("--results", default=C.RESULTS_DIR)
    a = ap.parse_args()

    import tensorflow as tf
    import tensorflow_hub as hub
    tf.keras.utils.set_random_seed(a.seed)

    split = D.make_split(a.data, seed=a.seed)
    labels = split["labels"]
    print(f"Lade YAMNet von {YAMNET_URL} ...")
    yamnet = hub.load(YAMNET_URL)

    def embed(windows):
        E = []
        for w, _, _ in windows:
            wav = tf.constant(dsp.preprocess(w, a.filter), tf.float32)
            _, emb, _ = yamnet(wav)
            E.append(tf.reduce_mean(emb, axis=0).numpy())
        return np.stack(E), np.array([y for _, y, _ in windows], np.int32)

    t0 = time.time()
    Xtr, ytr = embed(D.windows_for(split["train"], labels, a.data, augment=a.augment, seed=a.seed))
    va = D.windows_for(split["val"], labels, a.data)
    print(f"Embeddings: {len(Xtr)} Training ({time.time()-t0:.0f}s)")

    L = tf.keras.layers
    head = tf.keras.Sequential([
        L.Input(shape=(1024,)),
        L.Dense(256, activation="relu"),
        L.Dropout(0.3),
        L.Dense(len(labels), activation="softmax"),
    ], name="yamnet_head")
    head.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    kw, cbs = {}, []
    if va:
        kw["validation_data"] = embed(va)
        cbs.append(tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True))
    hist = head.fit(Xtr, ytr, epochs=a.epochs, batch_size=32, callbacks=cbs, verbose=2, **kw)

    # ---- kombiniertes Modell: Wellenform -> YAMNet -> Mittelwert -> Kopf
    # Der Keras-3-Kopf wird als reine TF-Operation mit festen Gewichten nachgebaut, weil
    # Keras-3-Variablen in tf.Module beim TFLite-Export nicht sauber eingefroren werden (-> NaN).
    w1, b1, w2, b2 = [tf.constant(w) for w in head.get_weights()]

    class Combined(tf.Module):
        def __init__(self, yam):
            super().__init__()
            self.yam = yam

        @tf.function(input_signature=[tf.TensorSpec([C.WIN], tf.float32)])
        def __call__(self, wave):
            _, emb, _ = self.yam(wave)
            e = tf.reduce_mean(emb, axis=0, keepdims=True)
            return tf.nn.softmax(tf.nn.relu(e @ w1 + b1) @ w2 + b2)

    comb = Combined(yamnet)
    # Kontrolle: kombiniertes Modell == Keras-Kopf
    xchk = tf.constant(dsp.preprocess(D.windows_for(split["train"][:1], labels, a.data)[0][0], a.filter))
    _, e_chk, _ = yamnet(xchk)
    diff = np.abs(comb(xchk).numpy() - head(tf.reduce_mean(e_chk, 0, keepdims=True)).numpy()).max()
    print(f"Kontrolle kombiniertes Modell vs. Keras: max. Abweichung {diff:.2e}")
    os.makedirs(a.models, exist_ok=True)
    conv = tf.lite.TFLiteConverter.from_concrete_functions([comb.__call__.get_concrete_function()], comb)
    try:
        data = conv.convert()
    except Exception as e:  # noqa: BLE001
        print(f"Reine TFLite-Konvertierung fehlgeschlagen ({e}); versuche mit SELECT_TF_OPS ...")
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS, tf.lite.OpsSet.SELECT_TF_OPS]
        data = conv.convert()
        print("ACHTUNG: Modell braucht Flex-Ops -> laeuft nur mit vollem TensorFlow, nicht mit LiteRT.")
    try:   # Kontrolle des exportierten TFLite-Modells
        it = tf.lite.Interpreter(model_content=data)
        it.allocate_tensors()
        it.set_tensor(it.get_input_details()[0]["index"], xchk.numpy())
        it.invoke()
        out = it.get_tensor(it.get_output_details()[0]["index"])
        d2 = np.abs(out - comb(xchk).numpy()).max()
        print(f"Kontrolle TFLite vs. TensorFlow: max. Abweichung {d2:.2e}")
        if not np.isfinite(d2) or d2 > 1e-3:
            print("WARNUNG: TFLite-Modell weicht ab - Ergebnisse des Transfer-Modells nicht verwenden!")
    except Exception as e:  # noqa: BLE001
        print(f"(TFLite-Kontrolle nicht moeglich: {e})")
    with open(os.path.join(a.models, "transfer.tflite"), "wb") as f:
        f.write(data)
    head.save(os.path.join(a.models, "transfer_head.keras"))
    meta = {"name": "transfer", "filter": a.filter, "input": "wave", "labels": labels, "sr": C.SR,
            "window_s": C.WIN_S, "base": "YAMNet", "head_params": int(head.count_params()),
            "tflite_bytes": len(data), "train_windows": int(len(Xtr)),
            "epochs_run": len(hist.history["loss"]), "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(a.models, "transfer.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    os.makedirs(a.results, exist_ok=True)
    with open(os.path.join(a.results, "train_transfer.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "history": {k: [float(v) for v in vs] for k, vs in hist.history.items()}}, f, indent=1)
    print(f"-> models/transfer.tflite ({len(data)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
