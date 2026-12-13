"""Laedt die TFLite-Modelle (models/<name>.tflite + models/<name>.json) und klassifiziert Fenster.

Jedes Modell hat eine Meta-Datei, z.B.
  {"name": "light", "filter": "light", "input": "mel", "labels": [...], "sr": 16000}
input = "mel"  -> Log-Mel-Spektrogramm (eigene CNN, Varianten raw/light/strong)
input = "wave" -> Wellenform 16000 Samples (Transfer Learning mit YAMNet)
"""
import json
import os
import time

import numpy as np

from . import config as C
from . import dsp


def _interpreter_class():
    try:
        from ai_edge_litert.interpreter import Interpreter
        return Interpreter
    except ImportError:
        pass
    try:
        from tflite_runtime.interpreter import Interpreter
        return Interpreter
    except ImportError:
        pass
    import tensorflow as tf  # noqa: E402  (Trainings-Container)
    return tf.lite.Interpreter


class Model:
    def __init__(self, tflite_path: str):
        self.path = tflite_path
        self.mtime = os.path.getmtime(tflite_path)
        with open(os.path.splitext(tflite_path)[0] + ".json", encoding="utf-8") as f:
            self.meta = json.load(f)
        self.name = self.meta["name"]
        self.labels = self.meta["labels"]
        self.filter = self.meta.get("filter", self.name)
        self.input_kind = self.meta.get("input", "mel")
        self.interp = _interpreter_class()(model_path=tflite_path, num_threads=2)
        self.interp.allocate_tensors()
        self._in = self.interp.get_input_details()[0]
        self._out = self.interp.get_output_details()[0]

    def features(self, x16k: np.ndarray) -> np.ndarray:
        """ungefiltertes 16-kHz-Fenster -> Modelleingang (ohne Batch-Achse)."""
        y = dsp.preprocess(x16k, self.filter)
        if self.input_kind == "mel":
            return dsp.logmel(y)[..., None]
        return y.astype(np.float32)

    def run(self, feat: np.ndarray) -> np.ndarray:
        x = feat.reshape(self._in["shape"]).astype(self._in["dtype"])
        self.interp.set_tensor(self._in["index"], x)
        self.interp.invoke()
        return self.interp.get_tensor(self._out["index"]).reshape(-1).astype(np.float32)

    def predict(self, x16k: np.ndarray):
        """-> (Wahrscheinlichkeiten, {'filter_ms','infer_ms','total_ms'})"""
        t0 = time.perf_counter()
        feat = self.features(x16k)
        t1 = time.perf_counter()
        probs = self.run(feat)
        t2 = time.perf_counter()
        return probs, {
            "prep_ms": (t1 - t0) * 1000,
            "infer_ms": (t2 - t1) * 1000,
            "total_ms": (t2 - t0) * 1000,
        }


def available_models(models_dir: str = C.MODELS_DIR):
    out = {}
    for name in C.MODELS:
        p = os.path.join(models_dir, name + ".tflite")
        if os.path.exists(p) and os.path.exists(os.path.join(models_dir, name + ".json")):
            out[name] = p
    return out


def load_model(name: str, models_dir: str = C.MODELS_DIR):
    p = available_models(models_dir).get(name)
    return Model(p) if p else None
