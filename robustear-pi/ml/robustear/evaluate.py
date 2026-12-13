"""Vergleich aller trainierten Modelle auf denselben Testdaten.

    python -m robustear.evaluate              # auf dem Raspberry Pi ausfuehren (Latenz!)

Misst je Modell:
  - Accuracy und Macro-F1 auf den Test-Aufnahmen (split.json)
  - Robustheit: Accuracy/F1 mit beigemischten Stoergeraeuschen bei 20/10/5/0 dB SNR
    (Stoergeraeusche aus data/noise/*.wav, sonst rosa Rauschen)
  - Latenz je Fenster (Filter + Merkmale + Inferenz) mit derselben Laufzeit wie live
Ausgabe: results/eval.json, results/eval.md und MQTT robustear/ml/eval (-> InfluxDB/Grafana)
"""
import argparse
import json
import os
import time

import numpy as np

from . import config as C
from . import dataset as D
from . import runtime

SNRS = [None, 20, 10, 5, 0]


def snr_tag(s):
    return "clean" if s is None else f"{s:02d}dB"


def metrics(y_true, y_pred, n):
    cm = np.zeros((n, n), int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    acc = float(np.trace(cm) / max(cm.sum(), 1))
    f1s = []
    for k in range(n):
        tp, fp, fn = cm[k, k], cm[:, k].sum() - cm[k, k], cm[k, :].sum() - cm[k, k]
        if tp + fp + fn == 0:
            continue
        f1s.append(2 * tp / (2 * tp + fp + fn))
    return acc, float(np.mean(f1s)) if f1s else 0.0, cm


def evaluate_model(model, windows, labels, noise, seed=0):
    # Labels des Modells auf die des Datensatzes abbilden
    if model.labels != labels:
        raise SystemExit(f"Modell '{model.name}' hat andere Klassen {model.labels} als der Datensatz {labels}. "
                         "Bitte neu trainieren.")
    n = len(labels)
    y_true = [y for _, y, _ in windows]
    res = {"model": model.name, "filter": model.filter, "n_test": len(windows), "snr": {}}
    for s in SNRS:
        rng = np.random.default_rng(seed)
        preds, lat = [], []
        for w, _, _ in windows:
            x = w if s is None else D.mix_noise(w, noise, s, rng)
            p, t = model.predict(x)
            preds.append(int(np.argmax(p)))
            lat.append(t["total_ms"])
        acc, f1, cm = metrics(y_true, preds, n)
        res["snr"][snr_tag(s)] = {"accuracy": acc, "f1": f1}
        if s is None:
            res.update(accuracy=acc, f1=f1, confusion=cm.tolist(),
                       latency_ms=float(np.median(lat)), latency_p95_ms=float(np.percentile(lat, 95)))
    # Robustheit als eine Zahl: mittlere Accuracy ueber alle verrauschten Stufen
    res["robustness"] = float(np.mean([v["accuracy"] for k, v in res["snr"].items() if k != "clean"]))
    return res


def to_markdown(results, labels, noise_src):
    lines = ["# RobustEar - Modellvergleich", "",
             f"Klassen: {', '.join(labels)}  ", f"Stoergeraeusche: {noise_src}  ",
             f"Datum: {time.strftime('%Y-%m-%d %H:%M')}", "",
             "| Modell | Accuracy | Macro-F1 | Robustheit (Acc. Mittel 20..0 dB) | Latenz Median [ms] | p95 [ms] |",
             "|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {C.MODEL_LABELS.get(r['model'], r['model'])} | {r['accuracy']:.3f} | {r['f1']:.3f} | "
                     f"{r['robustness']:.3f} | {r['latency_ms']:.1f} | {r['latency_p95_ms']:.1f} |")
    lines += ["", "## Accuracy bei Stoergeraeuschen", "",
              "| Modell | " + " | ".join(snr_tag(s) for s in SNRS) + " |",
              "|---" * (len(SNRS) + 1) + "|"]
    for r in results:
        lines.append(f"| {r['model']} | " + " | ".join(f"{r['snr'][snr_tag(s)]['accuracy']:.3f}" for s in SNRS) + " |")
    for r in results:
        lines += ["", f"### Konfusionsmatrix {r['model']} (Zeile = wahr, Spalte = erkannt)", "",
                  "| | " + " | ".join(labels) + " |", "|---" * (len(labels) + 1) + "|"]
        for lab, row in zip(labels, r["confusion"]):
            lines.append(f"| **{lab}** | " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def publish(results):
    try:
        from . import mqtt_util
        cl = mqtt_util.make_client(f"robustear-eval-{os.getpid()}")
        mqtt_util.connect(cl, retries=2)
        slim = [{k: r[k] for k in ("model", "filter", "n_test", "accuracy", "f1", "robustness",
                                    "latency_ms", "latency_p95_ms", "snr")} for r in results]
        cl.publish(C.T_ML_EVAL, json.dumps(slim), qos=1, retain=True).wait_for_publish(5)
        cl.loop_stop()
        cl.disconnect()
        print("Ergebnisse an MQTT gesendet -> Grafana")
    except Exception as e:  # noqa: BLE001
        print(f"(MQTT nicht erreichbar, Ergebnisse nur als Datei: {e})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=C.DATA_DIR)
    ap.add_argument("--models", default=C.MODELS_DIR)
    ap.add_argument("--results", default=C.RESULTS_DIR)
    ap.add_argument("--no-publish", action="store_true")
    a = ap.parse_args()

    split = D.make_split(a.data)
    labels = split["labels"]
    if not split["test"]:
        raise SystemExit("Keine Testdaten - mindestens 3 Aufnahmen pro Klasse noetig.")
    windows = D.windows_for(split["test"], labels, a.data)
    noise, noise_src = D.load_noise(a.data)
    print(f"Testfenster: {len(windows)} (aus {len(split['test'])} Aufnahmen x Kanaele), Stoergeraeusche: {noise_src}")

    results = []
    for name in runtime.available_models(a.models):
        m = runtime.load_model(name, a.models)
        for w, _, _ in windows[:5]:                       # Aufwaermen (erste Aufrufe sind langsamer)
            m.predict(w)
        print(f"- {name} ...", end=" ", flush=True)
        r = evaluate_model(m, windows, labels, noise)
        results.append(r)
        print(f"Acc {r['accuracy']:.3f}  F1 {r['f1']:.3f}  Robust {r['robustness']:.3f}  {r['latency_ms']:.1f} ms")
    if not results:
        raise SystemExit("Keine Modelle in models/ gefunden. Zuerst trainieren.")

    os.makedirs(a.results, exist_ok=True)
    with open(os.path.join(a.results, "eval.json"), "w", encoding="utf-8") as f:
        json.dump({"labels": labels, "noise": noise_src, "results": results}, f, indent=1)
    md = to_markdown(results, labels, noise_src)
    with open(os.path.join(a.results, "eval.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print("\n" + md.split("\n## ")[0])
    print(f"Gespeichert: {a.results}/eval.json, eval.md")
    if not a.no_publish:
        publish(results)


if __name__ == "__main__":
    main()
