"""Penghubung ML + aturan: satu fungsi dipakai aplikasi dan evaluasi."""
from pathlib import Path

import json
import warnings

import joblib
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning

from src.rules import AMBANG_AKTIF, ATURAN, bangun_fakta, forward_chaining

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "model_qos.joblib"
_cache = {}


def _latih_ulang():
    """Cadangan bila berkas model tidak cocok dengan versi scikit-learn di komputer ini."""
    from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier

    from src.features import FEATURES, LABELS, build_windows

    hasil = json.loads((MODEL_PATH.parents[1] / "reports" / "hasil_evaluasi.json").read_text())
    nama = hasil["model_terpilih"]
    params = hasil[nama]["params"]
    w = build_windows()
    kls = ExtraTreesClassifier if nama == "Extra Trees" else GradientBoostingClassifier
    kw = {"n_jobs": -1, "class_weight": "balanced"} if nama == "Extra Trees" else {}
    model = kls(random_state=42, **kw, **params).fit(w[FEATURES], w["label"])
    return {"model": model, "features": FEATURES, "labels": LABELS, "nama": nama}


def muat_model():
    if "m" not in _cache:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", InconsistentVersionWarning)
                _cache["m"] = joblib.load(MODEL_PATH)
        except Exception:
            _cache["m"] = _latih_ulang()
    return _cache["m"]


def analisis(fitur: dict, aturan=ATURAN, ambang: float = AMBANG_AKTIF) -> dict:
    """fitur: dict berisi semua nama kolom FEATURES. Mengembalikan prediksi ML + hasil penalaran."""
    b = muat_model()
    X = pd.DataFrame([{k: fitur[k] for k in b["features"]}])
    p = b["model"].predict_proba(X)[0]
    proba = {b["labels"][int(c)]: float(v) for c, v in zip(b["model"].classes_, p)}
    kelas = max(proba, key=proba.get)
    hasil = forward_chaining(bangun_fakta(fitur, proba), aturan=aturan, ambang=ambang)
    return {"kelas": kelas, "proba": proba, "hasil": hasil, "model": b["nama"]}
