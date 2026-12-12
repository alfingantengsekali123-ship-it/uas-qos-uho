"""Pra-pemrosesan data QoS: jendela paket, pelabelan TIPHON, dan ekstraksi fitur.

Data mentah: hasil praktikum jaringan (tangkapan paket), kolom Time/Delay/Jitter.
- Delay  = selisih waktu kedatangan antarpaket berurutan (inter-arrival), dalam detik.
- Jitter = |Delay_i - Delay_{i-1}|, dalam detik.

Label kualitas (TIPHON/ETSI TR 101 329) dihitung dari NILAI TERBURUK (max) delay dan
jitter dalam satu jendela. Fitur model SENGAJA tidak memuat max / persentil tinggi
supaya model tidak sekadar menyalin aturan pelabelan.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "Praktikum_Jaringan_QoS.xlsx"
WINDOW_CSV = ROOT / "data" / "jendela_qos.csv"

WINDOW = 100  # paket per jendela
STRIDE = 10   # geser 10 paket -> jendela saling tumpang tindih (ditangani lewat purged CV)

LABELS = {1: "Buruk", 2: "Sedang", 3: "Baik"}
LABELS_LAP = {1: "Buruk", 2: "Baik", 3: "Sangat Baik"}  # skema tabel 4.8 laporan praktikum (pembanding)

# Segmen TCP hilang (filter tcp.analysis.lost_segment pada Wireshark), nomor paket = kolom "No."
# Sumber: Tabel 4.5 laporan praktikum (7 dari 14.071 paket = 0,05%).
LOSS_NO = [1056, 1296, 1432, 5223, 8829, 8830, 9403]

FEATURES = [
    "delay_mean_ms", "delay_std_ms", "delay_median_ms", "delay_p75_ms",
    "jitter_mean_ms", "jitter_std_ms", "jitter_median_ms", "jitter_p75_ms",
    "laju_paket_pps", "durasi_s", "rasio_burst", "cv_delay",
]


def load_raw() -> pd.DataFrame:
    df = pd.read_excel(RAW, sheet_name=0)
    df.columns = [str(c).strip() for c in df.columns]
    d = df[["No.", "Time", "Delay", "Jitter"]].dropna().reset_index(drop=True)
    d["Delay"] = d["Delay"].clip(lower=0)  # ada selisih -1e-7 akibat pembulatan
    return d


def tiphon_delay(ms):
    """TIPHON delay: <150 sangat bagus(4), 150-300 bagus(3), 300-450 sedang(2), >450 buruk(1)."""
    return np.select([ms < 150, ms < 300, ms < 450], [4, 3, 2], 1)


def tiphon_jitter(ms):
    """TIPHON jitter: 0 sangat bagus(4), 0-75 bagus(3), 75-125 sedang(2), 125-225 buruk(1)."""
    return np.select([ms <= 0, ms < 75, ms < 125], [4, 3, 2], 1)


def tiphon_loss(pct):
    """TIPHON packet loss: 0% sangat bagus(4), <=3% bagus(3), <=15% sedang(2), >15% buruk(1)."""
    return np.select([pct <= 0, pct <= 3, pct <= 15], [4, 3, 2], 1)


def label_laporan(delay_mean_ms, jitter_mean_ms, loss_pct):
    """Skema pembanding: tabel 4.8 laporan praktikum (delay <50/50-150/>150; jitter <10/10-30/>30;
    loss <1/1-3/>3), nilai RATA-RATA jendela, kelas terburuk. 3=Sangat Baik, 2=Baik, 1=Buruk."""
    lv = lambda x, a, b: np.select([x < a, x < b], [3, 2], 1)  # noqa: E731
    return np.minimum.reduce([lv(delay_mean_ms, 50, 150), lv(jitter_mean_ms, 10, 30), lv(loss_pct, 1, 3)])


def label_from_max(delay_max_ms, jitter_max_ms, loss_pct=0.0):
    """Kelas terburuk antara indeks delay dan indeks jitter, dipetakan ke 3 kelas.

    Indeks 4 (sangat bagus) dilipat ke 3 (Baik) karena jitter tepat 0 ms tidak pernah
    terjadi pada data nyata; jadi kelas akhir: 1 Buruk, 2 Sedang, 3 Baik.
    """
    idx = np.minimum(np.minimum(tiphon_delay(delay_max_ms), tiphon_jitter(jitter_max_ms)), tiphon_loss(loss_pct))
    return np.minimum(idx, 3)


def window_features(delay_s, jitter_s, time_s) -> dict:
    """Fitur satu jendela (tanpa max / persentil >= 90)."""
    dm, jm = np.asarray(delay_s) * 1000, np.asarray(jitter_s) * 1000
    dur = float(time_s[-1] - time_s[0])
    return {
        "delay_mean_ms": dm.mean(), "delay_std_ms": dm.std(ddof=0),
        "delay_median_ms": np.median(dm), "delay_p75_ms": np.percentile(dm, 75),
        "jitter_mean_ms": jm.mean(), "jitter_std_ms": jm.std(ddof=0),
        "jitter_median_ms": np.median(jm), "jitter_p75_ms": np.percentile(jm, 75),
        "laju_paket_pps": len(dm) / dur if dur > 0 else np.nan,
        "durasi_s": dur,
        "rasio_burst": float((dm < 1.0).mean()),          # porsi paket datang <1 ms setelah paket sebelumnya
        "cv_delay": dm.std(ddof=0) / dm.mean() if dm.mean() > 0 else 0.0,
    }


def build_windows(window: int = WINDOW, stride: int = STRIDE) -> pd.DataFrame:
    d = load_raw()
    t, de, ji = d["Time"].to_numpy(), d["Delay"].to_numpy(), d["Jitter"].to_numpy()
    hilang = d["No."].isin(LOSS_NO).to_numpy()
    rows = []
    for k, i in enumerate(range(0, len(d) - window + 1, stride)):
        sl = slice(i, i + window)
        f = window_features(de[sl], ji[sl], t[sl])
        f["delay_max_ms"] = de[sl].max() * 1000     # hanya untuk pelabelan & analisis
        f["jitter_max_ms"] = ji[sl].max() * 1000
        f["segmen_hilang"] = int(hilang[sl].sum())        # tidak jadi fitur model; dipakai label & aturan
        f["t_awal_s"] = t[i]
        f["idx"] = k
        rows.append(f)
    w = pd.DataFrame(rows)
    loss_pct = w["segmen_hilang"].to_numpy() / window * 100
    w["label"] = label_from_max(w["delay_max_ms"].to_numpy(), w["jitter_max_ms"].to_numpy(), loss_pct)
    w["kelas"] = w["label"].map(LABELS)
    w["label_laporan"] = label_laporan(w["delay_mean_ms"].to_numpy(), w["jitter_mean_ms"].to_numpy(), loss_pct)
    w["kelas_laporan"] = w["label_laporan"].map(LABELS_LAP)
    return w


if __name__ == "__main__":
    w = build_windows()
    w.to_csv(WINDOW_CSV, index=False)
    print(w.shape)
    print(w["kelas"].value_counts())
    print(w[FEATURES].describe().T[["mean", "min", "max"]])
