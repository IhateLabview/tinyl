"""
RobustEar ML-Pipeline: Datensatz bauen, drei Varianten trainieren und vergleichen.

  dataset   data/raw/<label>/*.wav (von "robustear record") -> data/dataset.npz
            1-s-Fenster (0.5 s Schritt), Aufteilung Train/Val/Test in 20-s-Bloecken
            (keine ueberlappenden Fenster zwischen Train und Test), stille Fenster
            bei Geraeusch-Klassen werden verworfen.
  train     eine Variante (roh | leicht | stark) trainieren und auswerten
  compare   alle drei Varianten x mehrere Seeds, Tabelle + Diagramme
  daten     Uebersicht: Minuten Aufnahme pro Klasse
  lernkurve gleiches Modell mit 40, 80, 160, ... Trainingsfenstern pro Klasse
            (feste Testmenge) -> ab wann lohnt sich mehr Aufnehmen nicht mehr?

Neue Aufnahmen werden nie verworfen: data/raw waechst, "dataset" baut aus ALLEN
Dateien neu, alte Dateien behalten ihre Train/Val/Test-Aufteilung. Jeder Lauf
haengt eine Zeile an runs/verlauf.csv an (Ergebnis vs. Datenmenge ueber die Zeit).

Beispiele:
  python robustear_ml.py daten
  python robustear_ml.py dataset
  python robustear_ml.py train --variant leicht
  python robustear_ml.py compare --seeds 3
  python robustear_ml.py lernkurve --seeds 2
  python robustear_ml.py lernkurve --sizes 80 160 320 --variants roh

Alle Varianten nutzen dieselben Fenster, dieselbe Aufteilung, dieselben
Log-Mel-Merkmale und dasselbe CNN. Der einzige Unterschied ist der Filter.
"""

import argparse
import json
import sys
import time
import wave
import zlib
from pathlib import Path

import numpy as np

import audio_proc as ap

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RUNS = Path(__file__).resolve().parent / "runs"
BACKGROUND = {"hintergrund", "stille", "background", "noise"}
SPLITS = ("train", "val", "test")
SNRS = (20, 10, 0)


# ================================================================== Datensatz
def read_wav(path):
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2 or w.getframerate() != ap.SR:
            raise ValueError(f"{path}: erwartet 16 Bit / {ap.SR} Hz")
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        return x.reshape(-1, w.getnchannels())


def cmd_dataset(a):
    data = Path(a.data)
    metas = sorted((data / "raw").glob("*/*.json"))
    if not metas:
        sys.exit(f"Keine Aufnahmen in {data / 'raw'} (zuerst: robustear record --label ...)")

    recs = []
    for mp in metas:
        m = json.loads(mp.read_text(encoding="utf-8"))
        x = read_wav(mp.with_suffix(".wav"))
        chans = [c for c in range(x.shape[1]) if "LR"[c] not in m.get("dead_channels", []) and np.any(x[:, c])]
        recs.append({"meta": m, "x": x, "chans": chans, "label": m["label"], "file": mp.with_suffix(".wav").name})

    classes = sorted({r["label"] for r in recs})
    has_bg = any(c in BACKGROUND for c in classes)
    block = int(a.block_s * ap.SR)
    step = int(a.step_s * ap.SR)
    span = ap.CTX + ap.WIN

    # Fenster-Kandidaten
    cand = []  # (rec_idx, ch, start, split)
    for ri, r in enumerate(recs):
        n = len(r["x"])
        nb = int(np.ceil(n / block))
        rng = np.random.default_rng(a.seed + zlib.crc32(r["file"].encode()))
        order = rng.permutation(nb)
        n_test = max(1, round(a.test * nb)) if nb >= 3 else 0
        n_val = max(1, round(a.val * nb)) if nb >= 3 else 0
        split_of = np.zeros(nb, dtype=np.int8)
        split_of[order[:n_test]] = 2
        split_of[order[n_test:n_test + n_val]] = 1
        if nb < 3:
            print(f"  Warnung: {r['file']} ist kuerzer als 3 Bloecke -> nur Training")
        gaps = r["meta"].get("gaps", [])
        for s in range(0, n - span + 1, step):
            b = s // block
            if (s + span - 1) // block != b:
                continue  # Fenster darf keine Blockgrenze ueberschreiten
            if any(g0 < s + span and s < g0 + gl for g0, gl in gaps):
                continue  # Fenster enthaelt verlorene Bloecke
            for ch in r["chans"]:
                cand.append((ri, ch, s, int(split_of[b])))

    # Aktivitaet: stille Fenster bei Geraeusch-Klassen verwerfen
    levels = np.array([ap.window_rms_dbfs(recs[ri]["x"][s:s + span, ch]) for ri, ch, s, _ in cand])
    is_bg = np.array([recs[ri]["label"] in BACKGROUND for ri, _, _, _ in cand])
    if has_bg:
        bg_level = float(np.median(levels[is_bg]))
        thr = {ri: bg_level + a.activity_db for ri in range(len(recs))}
        print(f"Hintergrundpegel {bg_level:.1f} dBFS -> Geraeusch-Fenster brauchen > {bg_level + a.activity_db:.1f} dBFS")
    else:
        print("Warnung: keine Klasse 'hintergrund' -> Schwelle pro Datei (20%-Perzentil + activity_db)."
              " Empfehlung: 5 min 'hintergrund' aufnehmen.")
        thr = {}
        for ri in range(len(recs)):
            lv = levels[[c[0] == ri for c in cand]]
            thr[ri] = float(np.percentile(lv, 20)) + a.activity_db if len(lv) else 0
    keep = np.array([is_bg[i] or levels[i] > thr[c[0]] for i, c in enumerate(cand)])

    sel = [c for c, k in zip(cand, keep) if k]
    X = np.stack([recs[ri]["x"][s:s + span, ch] for ri, ch, s, _ in sel]).astype(np.int16)
    y = np.array([classes.index(recs[ri]["label"]) for ri, _, _, _ in sel], dtype=np.int16)
    split = np.array([sp for *_, sp in sel], dtype=np.int8)
    rec = np.array([ri for ri, *_ in sel], dtype=np.int16)
    ch = np.array([c for _, c, _, _ in sel], dtype=np.int8)
    start = np.array([s for _, _, s, _ in sel], dtype=np.int64)

    # Vergleich mit dem vorherigen Datensatz: was ist neu dazugekommen?
    old_files = set()
    if (data / "dataset.json").exists():
        old_files = set(json.loads((data / "dataset.json").read_text(encoding="utf-8")).get("files", []))
    new_files = [r["file"] for r in recs if r["file"] not in old_files]

    out = data / "dataset.npz"
    np.savez(out, X=X, y=y, split=split, rec=rec, ch=ch, start=start,
             classes=np.array(classes), files=np.array([r["file"] for r in recs]),
             block_s=np.array(a.block_s), step_s=np.array(a.step_s))
    if old_files:
        print(f"Neu seit dem letzten Datensatz: {len(new_files)} Aufnahme(n)"
              + (": " + ", ".join(new_files) if new_files else " (nichts Neues)"))

    # Uebersicht
    print(f"\nDatensatz: {out}  ({len(X)} Fenster a 1 s, {X.nbytes / 1e6:.0f} MB)")
    print(f"{'Klasse':<16}{'train':>7}{'val':>7}{'test':>7}{'verworfen (still)':>20}")
    summary = {}
    for k, c in enumerate(classes):
        cnt = [int(np.sum((y == k) & (split == s))) for s in range(3)]
        dropped = int(np.sum([(not kk) and recs[cc[0]]["label"] == c for cc, kk in zip(cand, keep)]))
        summary[c] = dict(zip(SPLITS, cnt), dropped_silent=dropped)
        print(f"{c:<16}{cnt[0]:>7}{cnt[1]:>7}{cnt[2]:>7}{dropped:>20}")
        if cnt[2] == 0:
            print(f"  !! '{c}' hat keine Testfenster -> laenger aufnehmen")
    (data / "dataset.json").write_text(json.dumps({
        "classes": classes, "counts": summary, "step_s": a.step_s, "block_s": a.block_s,
        "activity_db": a.activity_db, "files": [r["file"] for r in recs], "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, indent=2, ensure_ascii=False), encoding="utf-8")


def load_dataset(data):
    p = Path(data) / "dataset.npz"
    if not p.exists():
        sys.exit(f"{p} fehlt (zuerst: python robustear_ml.py dataset)")
    d = np.load(p)
    return {k: d[k] for k in d.files}


# ================================================================== Merkmale / Rauschen
def compute_features(X, variant, profile):
    F = np.empty((len(X), ap.N_FRAMES, ap.N_MELS), dtype=np.float32)
    t0 = time.time()
    for i, x in enumerate(X):
        F[i] = ap.features(x, variant, profile)
        if i and i % 1000 == 0:
            print(f"    {variant}: {i}/{len(X)} Fenster ({time.time() - t0:.0f} s)")
    return F


def noise_source(data, n_needed):
    """Stoergeraeusch fuer den Robustheitstest: data/noise/*.wav, sonst rosa Rauschen."""
    files = sorted((Path(data) / "noise").glob("*.wav"))
    if files:
        parts = [read_wav(f).astype(np.float32).reshape(-1) for f in files]
        return np.concatenate(parts), "data/noise: " + ", ".join(f.name for f in files)
    rng = np.random.default_rng(0)
    white = rng.standard_normal(n_needed)
    f = np.fft.rfftfreq(n_needed)
    f[0] = f[1]
    pink = np.fft.irfft(np.fft.rfft(white) / np.sqrt(f), n_needed)
    return (pink / pink.std() * 1000).astype(np.float32), "rosa Rauschen (synthetisch)"


def add_noise(X, noise, snr_db, seed=0):
    rng = np.random.default_rng(seed)
    span = X.shape[1]
    out = np.empty_like(X)
    for i, x in enumerate(X):
        xf = x.astype(np.float32)
        o = rng.integers(0, len(noise) - span)
        n = noise[o:o + span]
        ps = np.var(xf[ap.CTX:]) + 1e-9
        pn = np.var(n) + 1e-9
        out[i] = np.clip(xf + n * np.sqrt(ps / (pn * 10 ** (snr_db / 10))), -32768, 32767).astype(np.int16)
    return out


# ================================================================== Modell
def build_model(n_classes):
    import tensorflow as tf
    from tensorflow.keras import layers

    inp = layers.Input((ap.N_FRAMES, ap.N_MELS, 1))
    x = inp
    for f in (16, 32, 64):
        x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D(2)(x)
    x = layers.Conv2D(64, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    m = tf.keras.Model(inp, out)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


def evaluate(model, F, y, mean, std):
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    p = model.predict(((F - mean) / std)[..., None], verbose=0).argmax(1)
    return {
        "accuracy": float(accuracy_score(y, p)),
        "f1_macro": float(f1_score(y, p, average="macro")),
        "confusion": confusion_matrix(y, p, labels=list(range(int(y.max()) + 1))).tolist(),
    }


def tflite_latency(model, X_ctx, variant, profile, mean, std, out_path):
    """Exportiert TFLite und misst die Zeit pro Fenster (Filter + Merkmale + Inferenz)."""
    import tensorflow as tf

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    tfl = conv.convert()
    out_path.write_bytes(tfl)
    it = tf.lite.Interpreter(model_content=tfl, num_threads=1)
    it.allocate_tensors()
    i_in, i_out = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
    times = []
    for x in X_ctx[:150]:
        t0 = time.perf_counter()
        f = (ap.features(x, variant, profile) - mean) / std
        it.set_tensor(i_in, f[None, ..., None].astype(np.float32))
        it.invoke()
        it.get_tensor(i_out)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times[10:] if len(times) > 20 else times)), len(tfl)


def train_variant(ds, variant, seed, epochs, data, run_dir, feats=None, profile=None, verbose=1,
                  train_mask=None, export=True):
    """train_mask: nur diese Trainingsfenster verwenden (Lernkurve). export=False: ohne TFLite/Latenz."""
    import tensorflow as tf

    classes = [str(c) for c in ds["classes"]]
    X, y, split = ds["X"], ds["y"].astype(np.int64), ds["split"]
    if feats is None:
        profile = make_profile(ds, classes) if variant == "stark" else None
        feats = compute_features(X, variant, profile)
    tr = (split == 0) if train_mask is None else train_mask
    va, te = (split == 1), (split == 2)
    mean, std = float(feats[tr].mean()), float(feats[tr].std() + 1e-6)

    tf.keras.utils.set_random_seed(seed)
    model = build_model(len(classes))
    counts = np.bincount(y[tr], minlength=len(classes))
    cw = {k: float(len(y[tr]) / (len(classes) * max(c, 1))) for k, c in enumerate(counts)}
    norm = lambda F: ((F - mean) / std)[..., None]
    hist = model.fit(
        norm(feats[tr]), y[tr], validation_data=(norm(feats[va]), y[va]) if va.any() else None,
        epochs=epochs, batch_size=32, class_weight=cw, verbose=verbose,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss" if va.any() else "loss",
                                                     patience=6, restore_best_weights=True)],
    )

    res = {"variant": variant, "seed": seed, "classes": classes, "epochs_run": len(hist.history["loss"]),
           "n_train": int(tr.sum()), "n_train_per_class": [int(c) for c in counts]}
    res["test"] = evaluate(model, feats[te], y[te], mean, std)

    # Robustheit: Testfenster + Stoergeraeusch bei verschiedenen SNR
    noise, src = noise_source(data, 30 * ap.SR)
    res["noise_source"] = src
    res["noisy"] = {}
    for snr in SNRS:
        Fn = compute_features(add_noise(X[te], noise, snr, seed=snr), variant, profile)
        r = evaluate(model, Fn, y[te], mean, std)
        res["noisy"][str(snr)] = {"accuracy": r["accuracy"], "f1_macro": r["f1_macro"]}

    run_dir.mkdir(parents=True, exist_ok=True)
    model.save(run_dir / "model.keras")
    if export:
        res["latency_ms"], res["tflite_bytes"] = tflite_latency(model, X[te] if te.any() else X, variant, profile,
                                                               mean, std, run_dir / "model.tflite")
    else:
        res["latency_ms"], res["tflite_bytes"] = None, None
    if profile is not None:
        np.save(run_dir / "noise_profile.npy", profile)
    (run_dir / "meta.json").write_text(json.dumps({
        "variant": variant, "variant_info": ap.VARIANT_INFO[variant], "classes": classes, "mean": mean, "std": std,
        "seed": seed, "sr": ap.SR, "win": ap.WIN, "ctx": ap.CTX, "n_fft": ap.N_FFT, "hop": ap.HOP,
        "n_mels": ap.N_MELS, "fmin": ap.FMIN, "fmax": ap.FMAX, "noise_profile": profile is not None,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res


def make_profile(ds, classes):
    bg = [k for k, c in enumerate(classes) if c in BACKGROUND]
    m = (ds["split"] == 0) & np.isin(ds["y"], bg)
    if not m.any():
        print("  Warnung: keine Hintergrund-Fenster -> 'stark' ohne Rauschunterdrueckung")
        return None
    return ap.estimate_noise_profile(ds["X"][m])


def print_result(r):
    t = r["test"]
    noisy = "  ".join(f"SNR {k} dB: {v['accuracy']:.3f}" for k, v in r["noisy"].items())
    lat = f"Latenz {r['latency_ms']:.1f} ms" if r.get("latency_ms") is not None else ""
    print(f"  {r['variant']:<7} seed {r['seed']}: Accuracy {t['accuracy']:.3f}  F1 {t['f1_macro']:.3f}  "
          f"{lat} | {noisy}")


def cmd_train(a):
    ds = load_dataset(a.data)
    run = RUNS / f"{time.strftime('%Y%m%d_%H%M%S')}_{a.variant}_s{a.seed}"
    print(f"Trainiere '{a.variant}' ({ap.VARIANT_INFO[a.variant]}) ...")
    r = train_variant(ds, a.variant, a.seed, a.epochs, a.data, run)
    print_result(r)
    print(f"Konfusionsmatrix (Zeilen = echt, Spalten = erkannt), Klassen {r['classes']}:")
    for row in r["test"]["confusion"]:
        print("   ", row)
    print(f"Gespeichert in {run}")


# ================================================================== Vergleich
def cmd_compare(a):
    ds = load_dataset(a.data)
    classes = [str(c) for c in ds["classes"]]
    out = RUNS / f"compare_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    all_res = []
    for v in a.variants:
        print(f"\n=== Variante '{v}': {ap.VARIANT_INFO[v]}")
        profile = make_profile(ds, classes) if v == "stark" else None
        feats = compute_features(ds["X"], v, profile)
        for s in range(a.seeds):
            r = train_variant(ds, v, s, a.epochs, a.data, out / f"{v}_s{s}", feats=feats, profile=profile, verbose=0)
            print_result(r)
            all_res.append(r)
    (out / "results.json").write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")
    write_summary(all_res, classes, out, ds)
    for v in a.variants:
        rs = [r for r in all_res if r["variant"] == v]
        append_history("compare", v, ds, rs, out.name)
    print(f"\nErgebnisse: {out / 'summary.md'}")
    print(f"Verlauf ueber alle Laeufe: {RUNS / 'verlauf.csv'}")


def write_summary(all_res, classes, out, ds):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    variants = list(dict.fromkeys(r["variant"] for r in all_res))
    agg = {}
    for v in variants:
        rs = [r for r in all_res if r["variant"] == v]
        f = lambda key: np.array([key(r) for r in rs])
        agg[v] = {
            "acc": f(lambda r: r["test"]["accuracy"]), "f1": f(lambda r: r["test"]["f1_macro"]),
            "lat": f(lambda r: r["latency_ms"]),
            "noisy": {snr: f(lambda r, s=snr: r["noisy"][str(s)]["accuracy"]) for snr in SNRS},
        }
    ms = lambda a_: f"{a_.mean():.3f} ± {a_.std():.3f}"
    lines = [
        "# RobustEar – Vergleich roh / leicht / stark", "",
        f"Klassen: {', '.join(classes)}  ",
        f"Testfenster: {int(np.sum(ds['split'] == 2))}, Seeds pro Variante: {len(all_res) // len(variants)}  ",
        f"Stoergeraeusch: {all_res[0]['noise_source']}", "",
        "| Variante | Accuracy | F1 (macro) | " + " | ".join(f"Acc. SNR {s} dB" for s in SNRS) + " | Latenz (ms) |",
        "|---|---|---|" + "---|" * len(SNRS) + "---|",
    ]
    for v in variants:
        g = agg[v]
        lines.append(f"| {v} | {ms(g['acc'])} | {ms(g['f1'])} | " + " | ".join(ms(g["noisy"][s]) for s in SNRS)
                     + f" | {g['lat'].mean():.1f} |")
    lines += ["", "Filter:", *[f"- **{v}**: {ap.VARIANT_INFO[v]}" for v in variants], "",
              "![Vergleich](vergleich.png)", "", "![Robustheit](robustheit.png)", "", "![Konfusion](konfusion.png)"]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines[5:5 + 2 + len(variants)]))

    x = np.arange(len(variants))
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (key, name) in enumerate((("acc", "Accuracy"), ("f1", "F1 (macro)"))):
        ax.bar(x + (i - 0.5) * 0.35, [agg[v][key].mean() for v in variants], 0.35,
               yerr=[agg[v][key].std() for v in variants], capsize=4, label=name)
    ax.set_xticks(x, variants)
    ax.set_ylim(0, 1)
    ax.set_title("Testergebnis ohne Stoergeraeusch")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "vergleich.png", dpi=120)

    fig, ax = plt.subplots(figsize=(7, 4))
    xs = ["sauber"] + [f"{s} dB" for s in SNRS]
    for v in variants:
        m = [agg[v]["acc"].mean()] + [agg[v]["noisy"][s].mean() for s in SNRS]
        ax.plot(xs, m, marker="o", label=v)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy")
    ax.set_title("Robustheit gegen Stoergeraeusch (SNR)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "robustheit.png", dpi=120)

    fig, axes = plt.subplots(1, len(variants), figsize=(4.5 * len(variants), 4))
    for ax, v in zip(np.atleast_1d(axes), variants):
        cm = np.sum([r["test"]["confusion"] for r in all_res if r["variant"] == v], axis=0)
        ax.imshow(cm, cmap="Blues")
        for (i, j), val in np.ndenumerate(cm):
            ax.text(j, i, int(val), ha="center", va="center", fontsize=8)
        ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
        ax.set_yticks(range(len(classes)), classes)
        ax.set_title(f"{v} (Summe ueber Seeds)")
        ax.set_xlabel("erkannt")
        ax.set_ylabel("echt")
    fig.tight_layout()
    fig.savefig(out / "konfusion.png", dpi=120)


# ================================================================== Datenmenge / Verlauf
def audio_seconds(ds, mask):
    """Dauer der (verschiedenen) Aufnahme hinter den Fenstern in s; beide Mikros zaehlen einmal."""
    step = float(ds["step_s"]) if "step_s" in ds else 0.5
    keys = set(zip(ds["rec"][mask].tolist(), ds["start"][mask].tolist()))
    return len(keys) * step


def append_history(cmd, variant, ds, rs, run_name, extra=""):
    """Eine Zeile pro Lauf in runs/verlauf.csv: so sieht man, wie das Ergebnis mit den Daten waechst."""
    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS / "verlauf.csv"
    classes = [str(c) for c in ds["classes"]]
    tr_mask = ds["split"] == 0
    min_cls = min(audio_seconds(ds, tr_mask & (ds["y"] == k)) for k in range(len(classes))) / 60
    acc = np.array([r["test"]["accuracy"] for r in rs])
    f1 = np.array([r["test"]["f1_macro"] for r in rs])
    n10 = np.array([r["noisy"]["10"]["accuracy"] for r in rs]) if all("10" in r["noisy"] for r in rs) else None
    head = "zeit;befehl;variante;train_fenster;min_audio_pro_klasse_min;test_fenster;accuracy;acc_std;f1;acc_10db;lauf;info\n"
    line = ";".join([
        time.strftime("%Y-%m-%d %H:%M"), cmd, variant, str(rs[0]["n_train"]), f"{min_cls:.1f}",
        str(int(np.sum(ds["split"] == 2))), f"{acc.mean():.3f}", f"{acc.std():.3f}", f"{f1.mean():.3f}",
        f"{n10.mean():.3f}" if n10 is not None else "", run_name, extra,
    ]) + "\n"
    new = not path.exists()
    with path.open("a", encoding="utf-8") as fh:
        if new:
            fh.write(head)
        fh.write(line)


def cmd_daten(a):
    """Uebersicht: wie viel ist pro Klasse aufgenommen?"""
    raw = Path(a.data) / "raw"
    metas = sorted(raw.glob("*/*.json"))
    if not metas:
        sys.exit(f"Keine Aufnahmen in {raw}")
    per = {}
    for mp in metas:
        m = json.loads(mp.read_text(encoding="utf-8"))
        with wave.open(str(mp.with_suffix(".wav")), "rb") as w:
            sec = w.getnframes() / w.getframerate()
        e = per.setdefault(m["label"], {"files": 0, "sec": 0.0, "last": ""})
        e["files"] += 1
        e["sec"] += sec
        e["last"] = max(e["last"], mp.stem.split("_", 1)[-1])
    print(f"{'Klasse':<16}{'Dateien':>8}{'Minuten':>9}   letzte Aufnahme")
    for lab, e in sorted(per.items()):
        print(f"{lab:<16}{e['files']:>8}{e['sec'] / 60:>9.1f}   {e['last']}")
    tot = sum(e["sec"] for e in per.values()) / 60
    print(f"{'Summe':<16}{sum(e['files'] for e in per.values()):>8}{tot:>9.1f}")
    print("\nNeue Aufnahmen kommen einfach dazu (robustear record ...), danach: "
          "python robustear_ml.py dataset && python robustear_ml.py lernkurve")


def nested_subsets(ds, sizes, seed):
    """Fuer jede Groesse eine Trainingsmaske mit hoechstens `size` Fenstern pro Klasse.

    Gezogen werden ganze 20-s-Bloecke (nicht einzelne Fenster), in zufaelliger, aber fuer
    alle Groessen gleicher Reihenfolge -> die kleinen Mengen sind in den grossen enthalten.
    So entspricht "80 Fenster" wirklich "ich haette nur so viel aufgenommen".
    """
    block = int((float(ds["block_s"]) if "block_s" in ds else 20.0) * ap.SR)
    tr = ds["split"] == 0
    rng = np.random.default_rng(1000 + seed)
    masks = {s: np.zeros(len(tr), dtype=bool) for s in sizes}
    for k in np.unique(ds["y"][tr]):
        idx = np.where(tr & (ds["y"] == k))[0]
        blk = ds["rec"][idx].astype(np.int64) * 1_000_000 + ds["start"][idx] // block
        ub = rng.permutation(np.unique(blk))
        rank = {b: i for i, b in enumerate(ub)}
        order = idx[np.argsort([rank[b] for b in blk], kind="stable")]
        for s in sizes:
            masks[s][order[:s]] = True
    return masks


def cmd_lernkurve(a):
    """Gleiches Modell mit wachsender Trainingsmenge; Testmenge bleibt immer dieselbe."""
    ds = load_dataset(a.data)
    classes = [str(c) for c in ds["classes"]]
    tr = ds["split"] == 0
    per_cls = [int(np.sum(tr & (ds["y"] == k))) for k in range(len(classes))]
    max_n = max(per_cls)
    if a.sizes:
        sizes = sorted({min(s, max_n) for s in a.sizes} | {max_n})
    else:
        sizes, s = [], a.start
        while s < max_n:
            sizes.append(s)
            s *= 2
        sizes.append(max_n)

    out = RUNS / f"lernkurve_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"Trainingsfenster pro Klasse verfuegbar: " + ", ".join(f"{c} {n}" for c, n in zip(classes, per_cls)))
    print(f"Stufen (Fenster pro Klasse): {sizes}   Testfenster (fest): {int(np.sum(ds['split'] == 2))}")
    print(f"Varianten {a.variants}, {a.seeds} Seed(s) -> {len(sizes) * len(a.variants) * a.seeds} Modelle\n")

    all_res = []
    masks_by_seed = {s: nested_subsets(ds, sizes, s) for s in range(a.seeds)}
    for v in a.variants:
        print(f"=== Variante '{v}'")
        profile = make_profile(ds, classes) if v == "stark" else None
        feats = compute_features(ds["X"], v, profile)
        for size in sizes:
            for s in range(a.seeds):
                m = masks_by_seed[s][size]
                r = train_variant(ds, v, s, a.epochs, a.data, out / v / f"n{size}_s{s}", feats=feats,
                                  profile=profile, verbose=0, train_mask=m, export=False)
                r["size"] = size
                r["audio_min_per_class"] = min(audio_seconds(ds, m & (ds["y"] == k))
                                               for k in range(len(classes))) / 60
                all_res.append(r)
                print(f"  {size:>5} Fenster/Klasse (~{r['audio_min_per_class']:.1f} min) seed {s}: "
                      f"Acc {r['test']['accuracy']:.3f}  F1 {r['test']['f1_macro']:.3f}  "
                      f"Acc@10dB {r['noisy']['10']['accuracy']:.3f}")
            rs = [r for r in all_res if r["variant"] == v and r["size"] == size]
            append_history("lernkurve", v, ds, rs, out.name, extra=f"stufe={size}")
        (out / "results.json").write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")

    write_lernkurve(all_res, sizes, a.variants, out, ds, a.plateau)
    print(f"\nErgebnisse: {out / 'summary.md'}  (Diagramm: lernkurve.png)")
    print(f"Verlauf ueber alle Laeufe: {RUNS / 'verlauf.csv'}")


def write_lernkurve(all_res, sizes, variants, out, ds, plateau):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def stat(v, size, key):
        vals = np.array([key(r) for r in all_res if r["variant"] == v and r["size"] == size])
        return vals.mean(), vals.std()

    acc = lambda r: r["test"]["accuracy"]
    f1 = lambda r: r["test"]["f1_macro"]
    n10 = lambda r: r["noisy"]["10"]["accuracy"]
    minutes = {s: np.mean([r["audio_min_per_class"] for r in all_res if r["size"] == s]) for s in sizes}

    lines = ["# RobustEar – Lernkurve (wie viele Daten braucht es?)", "",
             f"Testfenster (fest, fuer alle Stufen gleich): {int(np.sum(ds['split'] == 2))}  ",
             f"Seeds pro Stufe: {len({r['seed'] for r in all_res})}. Die kleineren Trainingsmengen sind in den "
             "groesseren enthalten (ganze 20-s-Bloecke).", ""]
    hdr = "| Fenster/Klasse | ~min Audio/Klasse | " + " | ".join(f"{v}: Acc / F1 / Acc@10dB" for v in variants) + " |"
    lines += [hdr, "|---|---|" + "---|" * len(variants)]
    for s in sizes:
        cells = []
        for v in variants:
            (am, asd), (fm, _), (nm, _) = stat(v, s, acc), stat(v, s, f1), stat(v, s, n10)
            cells.append(f"{am:.3f} ± {asd:.3f} / {fm:.3f} / {nm:.3f}")
        lines.append(f"| {s} | {minutes[s]:.1f} | " + " | ".join(cells) + " |")

    lines += ["", "## Wie viel reicht?", ""]
    for v in variants:
        means = [stat(v, s, acc)[0] for s in sizes]
        best = max(means)
        enough = next(s for s, m in zip(sizes, means) if m >= best - plateau)
        rising = len(means) >= 2 and means[-1] > max(means[:-1]) + plateau
        txt = (f"- **{v}**: beste Accuracy {best:.3f}. Innerhalb {plateau * 100:.0f} Prozentpunkten davon ab "
               f"**{enough} Fenstern/Klasse (~{minutes[enough]:.1f} min Audio pro Klasse)**.")
        if rising:
            txt += " Die Kurve steigt am Ende noch deutlich -> mehr Aufnahmen lohnen sich."
        else:
            txt += " Die Kurve ist am Ende flach -> mehr Daten derselben Art bringen wenig."
        lines.append(txt)
    lines += ["", "![Lernkurve](lernkurve.png)"]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines[5:-1]).replace("±", "+/-"))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (key, title) in zip(axes, ((acc, "Accuracy (sauber)"), (f1, "F1 macro (sauber)"),
                                       (n10, "Accuracy bei SNR 10 dB"))):
        for v in variants:
            m = np.array([stat(v, s, key) for s in sizes])
            ax.errorbar(sizes, m[:, 0], yerr=m[:, 1], marker="o", capsize=3, label=v)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes, [f"{s}\n~{minutes[s]:.1f} min" for s in sizes], fontsize=8)
        ax.set_xlabel("Trainingsfenster pro Klasse (~Minuten Audio)")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.set_title(title)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out / "lernkurve.png", dpi=120)


# ================================================================== main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(DATA), help="Datenordner (Standard: <repo>/data)")
    sub = p.add_subparsers(dest="cmd", required=True)

    pd = sub.add_parser("dataset", help="Fenster schneiden + Train/Val/Test aufteilen")
    pd.add_argument("--step-s", type=float, default=0.5, help="Fensterschritt in s")
    pd.add_argument("--block-s", type=float, default=20.0, help="Blocklaenge fuer die Aufteilung in s")
    pd.add_argument("--val", type=float, default=0.15)
    pd.add_argument("--test", type=float, default=0.15)
    pd.add_argument("--activity-db", type=float, default=10.0,
                    help="Geraeusch-Fenster muessen so viele dB ueber dem Hintergrund liegen")
    pd.add_argument("--seed", type=int, default=0)
    pd.set_defaults(func=cmd_dataset)

    pt = sub.add_parser("train", help="eine Variante trainieren")
    pt.add_argument("--variant", choices=ap.VARIANTS, required=True)
    pt.add_argument("--seed", type=int, default=0)
    pt.add_argument("--epochs", type=int, default=40)
    pt.set_defaults(func=cmd_train)

    pc = sub.add_parser("compare", help="alle Varianten vergleichen")
    pc.add_argument("--variants", nargs="+", choices=ap.VARIANTS, default=list(ap.VARIANTS))
    pc.add_argument("--seeds", type=int, default=3)
    pc.add_argument("--epochs", type=int, default=40)
    pc.set_defaults(func=cmd_compare)

    pdn = sub.add_parser("daten", help="wie viel ist pro Klasse aufgenommen?")
    pdn.set_defaults(func=cmd_daten)

    pl = sub.add_parser("lernkurve", help="Modelle mit wachsender Datenmenge trainieren")
    pl.add_argument("--variants", nargs="+", choices=ap.VARIANTS, default=list(ap.VARIANTS))
    pl.add_argument("--sizes", nargs="+", type=int, help="Fenster pro Klasse, z. B. 40 80 160 (Standard: verdoppeln)")
    pl.add_argument("--start", type=int, default=40, help="kleinste Stufe beim Verdoppeln")
    pl.add_argument("--seeds", type=int, default=2)
    pl.add_argument("--epochs", type=int, default=40)
    pl.add_argument("--plateau", type=float, default=0.02, help="'gut genug' = so nah am besten Ergebnis")
    pl.set_defaults(func=cmd_lernkurve)

    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
