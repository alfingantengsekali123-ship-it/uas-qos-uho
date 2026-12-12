"""Aplikasi demo: klasifikasi kualitas jaringan kampus UHO (ML) + penalaran FC-CF."""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import FEATURES, WINDOW, WINDOW_CSV, label_from_max, window_features  # noqa: E402
from src.pipeline import analisis  # noqa: E402
from src.rules import ATURAN, TEKS_KESIMPULAN  # noqa: E402

st.set_page_config(page_title="QoS Jaringan Kampus UHO", layout="wide")
st.title("Klasifikasi Kualitas Jaringan Kampus UHO")
st.caption("Extra Trees / Gradient Boosting + Forward Chaining dan Certainty Factor · standar penilaian TIPHON (delay & jitter)")

WARNA = {"Baik": "🟢", "Sedang": "🟡", "Buruk": "🔴"}

# ---------------- sidebar: parameter aturan (dapat diubah langsung) ----------------
with st.sidebar:
    st.header("Parameter aturan")
    ambang = st.slider("Ambang aktif aturan (CF anteseden minimum)", 0.0, 0.9, 0.20, 0.05)
    with st.expander("CF pakar tiap aturan"):
        aturan = [replace(r, cf_pakar=st.slider(f"{r.kode}", 0.0, 1.0, float(r.cf_pakar), 0.05, help=r.teks)) for r in ATURAN]
    st.markdown("---")
    st.caption("Label: kelas terburuk dari indeks TIPHON delay dan jitter (nilai maksimum) pada jendela 100 paket.")


def tampil_hasil(fitur: dict):
    a = analisis(fitur, aturan=aturan, ambang=ambang)
    h = a["hasil"]
    c1, c2 = st.columns([1, 2])
    with c1:
        st.metric(f"Prediksi ML ({a['model']})", f"{WARNA[a['kelas']]} {a['kelas']}")
        {"Baik": st.success, "Sedang": st.warning, "Buruk": st.error}[a["kelas"]](
            f"Kualitas jaringan: {a['kelas']} (keyakinan model {a['proba'][a['kelas']]:.0%})")
        st.bar_chart(pd.Series(a["proba"]).rename("Probabilitas"))
    with c2:
        st.subheader("Rekomendasi (hasil forward chaining + CF)")
        if h.rekomendasi:
            for teks, cf in h.rekomendasi:
                st.write(f"**{teks}**  \nTingkat keyakinan (CF): `{cf:.2f}`")
                st.progress(min(1.0, cf))
        else:
            st.info("Tidak ada aturan yang menyala pada ambang saat ini.")
    with st.expander("Jejak penalaran (aturan yang menyala)"):
        teks = {r.kode: r.teks for r in aturan}
        if h.jejak:
            st.dataframe(pd.DataFrame(h.jejak, columns=["Putaran", "Aturan", "CF anteseden", "CF hasil"])
                         .assign(Isi=lambda d: d["Aturan"].map(teks)), hide_index=True)
        st.write("Fakta masukan (CF):", {k: round(v, 2) for k, v in h.fakta.items() if k not in TEKS_KESIMPULAN})
    return a


tab1, tab2, tab3 = st.tabs(["Input fitur jendela", "Unggah data tangkapan paket", "Tentang & etika"])

with tab1:
    st.write("Pilih contoh jendela dari data praktikum lalu ubah nilainya, atau isi sendiri sebagai masukan baru.")
    w = pd.read_csv(WINDOW_CSV)
    contoh = st.radio("Contoh awal (median jendela per kelas)", ["Baik", "Sedang", "Buruk", "(rata-rata semua jendela)"], index=1, horizontal=True)
    dasar = w[FEATURES].median() if contoh.startswith("(") else w[w.kelas == contoh][FEATURES].median()
    batas = {"laju_paket_pps": (1.0, 120000.0), "durasi_s": (0.001, 5.0), "rasio_burst": (0.0, 1.0), "cv_delay": (0.0, 10.0)}
    cols = st.columns(4)
    fitur = {}
    for i, k in enumerate(FEATURES):
        lo, hi = batas.get(k, (0.0, 100.0))
        fitur[k] = cols[i % 4].number_input(k, min_value=lo, max_value=hi, value=float(np.clip(dasar[k], lo, hi)),
                                            format="%.4f" if hi <= 10 else "%.3f", key=f"f_{k}_{contoh}")
    fitur["segmen_hilang"] = st.number_input("segmen_hilang (jumlah segmen TCP hilang di jendela; tidak masuk model, dipakai aturan)", 0, 20, 0)
    tampil_hasil(fitur)

with tab2:
    st.write("Unggah CSV/XLSX hasil tangkapan (Wireshark) dengan kolom waktu (`Time`/`Waktu_s`); `Dataset_QoS_UHO.xlsx` juga bisa (lembar Data_Mentah). Delay dan jitter dihitung otomatis.")
    up = st.file_uploader("Berkas data", type=["csv", "xlsx"])
    if up:
        if up.name.endswith("xlsx"):
            xl = pd.ExcelFile(up)
            raw = xl.parse("Data_Mentah" if "Data_Mentah" in xl.sheet_names else xl.sheet_names[0])
        else:
            raw = pd.read_csv(up)
        tcol = next((c for c in raw.columns if any(x in str(c).lower() for x in ("time", "waktu"))), None)
        if tcol is None:
            st.error("Kolom waktu tidak ditemukan.")
        else:
            t = pd.to_numeric(raw[tcol], errors="coerce").dropna().to_numpy()
            t = np.sort(t)
            delay = np.clip(np.diff(t), 0, None)
            jitter = np.abs(np.diff(delay))
            delay, t2 = delay[1:], t[2:]
            n_w = st.slider("Ukuran jendela (paket)", 50, 300, WINDOW, 10)
            if len(delay) < n_w:
                st.error("Data lebih pendek dari ukuran jendela.")
            else:
                baris = []
                for i in range(0, len(delay) - n_w + 1, n_w):
                    sl = slice(i, i + n_w)
                    f = window_features(delay[sl], jitter[sl], t2[sl]); f["awal_s"] = t2[i]; f["segmen_hilang"] = 0
                    f["label_tiphon"] = ["", "Buruk", "Sedang", "Baik"][int(label_from_max(delay[sl].max() * 1000, jitter[sl].max() * 1000))]
                    baris.append(f)
                hasil = pd.DataFrame(baris)
                from src.pipeline import muat_model
                m = muat_model()
                hasil["prediksi"] = [m["labels"][int(c)] for c in m["model"].predict(hasil[FEATURES])]
                st.dataframe(hasil[["awal_s", "label_tiphon", "prediksi", "jitter_std_ms", "delay_std_ms", "laju_paket_pps"]].round(3))
                st.bar_chart(hasil["prediksi"].value_counts())
                i = st.number_input("Analisis jendela ke-", 0, len(hasil) - 1, 0)
                tampil_hasil({k: float(hasil.loc[i, k]) for k in FEATURES})

with tab3:
    st.markdown("""
**Data** — Praktikum Jaringan Komputer, Ruangan IT 2, Jumat 6 November 2026, SSID Dosen-Tendik_UHO_2024, satu laptop penangkap
(Wireshark, interface Wi-Fi), trafik latar dari pengguna lain; 14.064 paket selama ±121 detik. Throughput rata-rata 553 Kbps,
packet loss 0,05% (7 segmen TCP hilang).

**Keterbatasan** — Satu sesi, satu lokasi, satu perangkat. Delay = selisih kedatangan antarpaket (bukan delay satu arah).
Throughput per jendela tidak tersedia pada berkas ini. Packet loss hanya 7 kejadian: dipakai pada label dan aturan, bukan fitur model.
Label diturunkan dari aturan TIPHON, jadi model mempelajari pola statistik yang berkaitan dengan label itu, bukan label ahli independen.

**Privasi** — Hanya stempel waktu paket yang dipakai; tidak ada alamat IP, isi paket, atau identitas pengguna (sesuai UU No. 27/2022 PDP).

**Risiko salah prediksi** — Salah menilai *Buruk* sebagai *Baik* dapat menunda penanganan gangguan; salah menilai *Baik* sebagai *Buruk*
memicu pemeriksaan yang tidak perlu. Rekomendasi bersifat saran untuk administrator jaringan, keputusan akhir tetap pada manusia.

**SDGs** — SDG 4 (pendidikan berkualitas: daring/hybrid learning yang stabil), SDG 9 (infrastruktur dan inovasi), SDG 10 (mengurangi kesenjangan akses digital di Sulawesi Tenggara).
""")
