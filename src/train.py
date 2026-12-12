"""Latih dan bandingkan Extra Trees vs Gradient Boosting pada jendela QoS.

Skema evaluasi (anti-kebocoran, karena jendela saling tumpang tindih):
  * Hold-out kronologis: 80% jendela awal = latih, 20% akhir = uji, dengan jarak (purge)
    sebesar WINDOW/STRIDE jendela di antaranya.
  * Validasi silang 5-fold BLOK WAKTU (bukan acak) pada data latih, dengan purge yang sama.
  * Ablasi: CV acak (stratified) sebagai pembanding untuk menunjukkan efek kebocoran.
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score)
from sklearn.model_selection import ParameterGrid, StratifiedKFold

from src.features import FEATURES, LABELS, LABELS_LAP, STRIDE, WINDOW, WINDOW_CSV, build_windows

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
SEED = 42
PURGE = WINDOW // STRIDE  # 10 jendela: jendela di dekat batas yang berbagi paket dibuang
CLASSES = [1, 2, 3]

MODELS = {
    "Extra Trees": (
        lambda **p: ExtraTreesClassifier(random_state=SEED, n_jobs=-1, class_weight="balanced", **p),
        {"n_estimators": [200, 500], "max_depth": [None, 8], "min_samples_leaf": [1, 3]},
    ),
    "Gradient Boosting": (
        lambda **p: GradientBoostingClassifier(random_state=SEED, **p),
        {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1], "max_depth": [2, 3]},
    ),
}


def blocked_folds(n, k=5, purge=PURGE):
    """Lipatan blok kontigu; data latih dibuang `purge` jendela di kedua sisi blok uji."""
    edges = np.linspace(0, n, k + 1).astype(int)
    for a, b in zip(edges[:-1], edges[1:]):
        test = np.arange(a, b)
        train = np.r_[0:max(0, a - purge), min(n, b + purge):n].astype(int)
        yield train, test


def metrics(y, p):
    return {
        "akurasi": accuracy_score(y, p),
        "presisi_macro": precision_score(y, p, average="macro", zero_division=0),
        "recall_macro": recall_score(y, p, average="macro", zero_division=0),
        "f1_macro": f1_score(y, p, average="macro", zero_division=0),
    }


def cv_scores(make, params, X, y, folds):
    out = []
    for tr, te in folds:
        m = make(**params).fit(X.iloc[tr], y.iloc[tr])
        out.append(metrics(y.iloc[te], m.predict(X.iloc[te])))
    return pd.DataFrame(out)


def main(skema="etsi"):
    col, lab = ("label", LABELS) if skema == "etsi" else ("label_laporan", LABELS_LAP)
    FIG.mkdir(parents=True, exist_ok=True)
    w = build_windows()
    w.to_csv(WINDOW_CSV, index=False)
    n = len(w)
    cut = int(n * 0.8)
    tr_idx = np.arange(0, cut - PURGE)
    te_idx = np.arange(cut, n)
    Xtr, ytr = w.loc[tr_idx, FEATURES], w.loc[tr_idx, col]
    Xte, yte = w.loc[te_idx, FEATURES], w.loc[te_idx, col]
    print(f"latih={len(tr_idx)} uji={len(te_idx)} purge={PURGE}")
    print("distribusi latih:", ytr.value_counts().sort_index().to_dict(),
          "uji:", yte.value_counts().sort_index().to_dict())

    folds = list(blocked_folds(len(Xtr)))
    result, best_models, tuning = {}, {}, {}

    # baseline
    dm = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
    result["Baseline (mayoritas)"] = {"cv_f1_macro_mean": float("nan"), "test": metrics(yte, dm.predict(Xte))}

    for name, (make, grid) in MODELS.items():
        rows = []
        for params in ParameterGrid(grid):
            s = cv_scores(make, params, Xtr, ytr, folds)
            rows.append({**params, "f1_mean": s.f1_macro.mean(), "f1_std": s.f1_macro.std()})
        tun = pd.DataFrame(rows).sort_values("f1_mean", ascending=False).reset_index(drop=True)
        tuning[name] = tun
        best = {k: (None if pd.isna(v) else (int(v) if k in ("n_estimators", "max_depth", "min_samples_leaf") else v))
                for k, v in tun.drop(columns=["f1_mean", "f1_std"]).iloc[0].to_dict().items()}
        best = {k: v for k, v in best.items() if not (k == "max_depth" and v is None and name == "Gradient Boosting")}
        cvs = cv_scores(make, best, Xtr, ytr, folds)
        # ablasi: CV acak (bocor)
        skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
        rnd = cv_scores(make, best, Xtr, ytr, list(skf.split(Xtr, ytr)))
        model = make(**best).fit(Xtr, ytr)
        pred = model.predict(Xte)
        best_models[name] = (model, pred)
        result[name] = {
            "params": best,
            "cv_blok": {k: [round(cvs[k].mean(), 4), round(cvs[k].std(), 4)] for k in cvs.columns},
            "cv_acak_f1_macro": [round(rnd.f1_macro.mean(), 4), round(rnd.f1_macro.std(), 4)],
            "test": metrics(yte, pred),
            "confusion_matrix": confusion_matrix(yte, pred, labels=CLASSES).tolist(),
            "report": classification_report(yte, pred, labels=CLASSES,
                                            target_names=[lab[c] for c in CLASSES],
                                            output_dict=True, zero_division=0),
        }
        print(f"\n== {name} {best}\n CV-blok F1 {cvs.f1_macro.mean():.3f}±{cvs.f1_macro.std():.3f} | "
              f"CV-acak F1 {rnd.f1_macro.mean():.3f} | uji {result[name]['test']}")

    if skema != "etsi":  # analisis sensitivitas: hanya simpan angka
        (ROOT / "reports" / f"hasil_evaluasi_{skema}.json").write_text(json.dumps(result, indent=2, default=float))
        return
    # ------- model akhir untuk aplikasi: dilatih ulang pada seluruh data (latih+uji) -------
    # pemilihan berdasarkan CV blok pada data latih (bukan data uji, agar uji tetap jujur)
    chosen = max(MODELS, key=lambda k: result[k]["cv_blok"]["f1_macro"][0])
    make = MODELS[chosen][0]
    final = make(**result[chosen]["params"]).fit(w[FEATURES], w[col])
    joblib.dump({"model": final, "features": FEATURES, "labels": lab, "nama": chosen},
                ROOT / "models" / "model_qos.joblib")
    result["model_terpilih"] = chosen
    print("\nmodel terpilih untuk aplikasi:", chosen)

    # ------- grafik -------
    pal = {"Extra Trees": "#1b6ca8", "Gradient Boosting": "#d9822b"}
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
    for ax, name in zip(axes, MODELS):
        cm = confusion_matrix(yte, best_models[name][1], labels=CLASSES)
        ConfusionMatrixDisplay(cm, display_labels=[lab[c] for c in CLASSES]).plot(
            ax=ax, colorbar=False, cmap="Blues", values_format="d")
        ax.set_title(name, fontsize=10); ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
    fig.tight_layout(); fig.savefig(FIG / "confusion_matrix.png", dpi=200); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharex=True)
    for ax, name in zip(axes, MODELS):
        model, pred = best_models[name]
        pi = permutation_importance(model, Xte, yte, n_repeats=20, random_state=SEED,
                                    scoring="f1_macro", n_jobs=-1)
        s = pd.Series(pi.importances_mean, index=FEATURES).sort_values()
        ax.barh(s.index, s.values, color=pal[name]); ax.set_title(name, fontsize=10)
        ax.tick_params(labelsize=7); ax.set_xlabel("Penurunan F1-macro", fontsize=8)
        result[name]["permutation_importance"] = {k: round(float(v), 4) for k, v in s.items()}
    fig.tight_layout(); fig.savefig(FIG / "feature_importance.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 2.6))
    colors = {1: "#c0392b", 2: "#e0a526", 3: "#2e8b57"}
    ax.scatter(w["t_awal_s"], w[col], c=w[col].map(colors), s=6)
    ax.axvline(w.loc[cut, "t_awal_s"], ls="--", c="grey"); ax.text(w.loc[cut, "t_awal_s"], 3.12, " uji", fontsize=8, color="grey")
    ax.set_yticks(CLASSES); ax.set_yticklabels([lab[c] for c in CLASSES])
    ax.set_xlabel("Waktu tangkapan (s)"); ax.set_title("Label kualitas per jendela 100 paket", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "label_timeline.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.2, 3))
    names = list(MODELS)
    x = np.arange(len(names))
    ax.bar(x - 0.18, [result[m]["cv_blok"]["f1_macro"][0] for m in names], 0.36, label="CV blok waktu", color="#1b6ca8")
    ax.bar(x + 0.18, [result[m]["cv_acak_f1_macro"][0] for m in names], 0.36, label="CV acak (bocor)", color="#b8c4d0")
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8); ax.set_ylabel("F1-macro"); ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "cv_vs_acak.png", dpi=200); plt.close(fig)

    for name, t in tuning.items():
        t.to_csv(ROOT / "reports" / f"tuning_{name.replace(' ', '_').lower()}.csv", index=False)
    (ROOT / "reports" / "hasil_evaluasi.json").write_text(json.dumps(result, indent=2, default=float))


if __name__ == "__main__":
    main("etsi")
    main("laporan")
