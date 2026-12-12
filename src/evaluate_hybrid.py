"""Ringkasan kerja gabungan ML + aturan pada seluruh jendela (untuk bagian hasil paper)."""
import json
from pathlib import Path

import pandas as pd

from src.features import FEATURES, WINDOW_CSV
from src.pipeline import analisis

ROOT = Path(__file__).resolve().parents[1]


def main():
    w = pd.read_csv(WINDOW_CSV)
    baris = []
    for _, r in w.iterrows():
        a = analisis({**{k: r[k] for k in FEATURES}, "segmen_hilang": r["segmen_hilang"]})
        h = a["hasil"]
        baris.append({
            "aktual": r["kelas"], "prediksi": a["kelas"],
            "n_rek": len(h.rekomendasi),
            "top_rek": h.rekomendasi[0][0] if h.rekomendasi else "",
            "top_cf": h.rekomendasi[0][1] if h.rekomendasi else 0.0,
        })
    d = pd.DataFrame(baris)
    ringkas = {
        "n_jendela": len(d),
        "aturan_menyala_per_kelas_prediksi": d.groupby("prediksi").apply(lambda g: round((g.n_rek > 0).mean(), 3)).to_dict(),
        "rata_cf_rekomendasi_teratas": d[d.n_rek > 0].groupby("prediksi").top_cf.mean().round(3).to_dict(),
        "rekomendasi_teratas": d[d.n_rek > 0].groupby(["prediksi", "top_rek"]).size().rename("n").reset_index().to_dict("records"),
    }
    (ROOT / "reports" / "hasil_hybrid.json").write_text(json.dumps(ringkas, indent=2, ensure_ascii=False))
    print(json.dumps(ringkas, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
