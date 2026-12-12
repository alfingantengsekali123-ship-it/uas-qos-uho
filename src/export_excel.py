"""Ekspor seluruh data yang diperlukan ke satu berkas Excel (data/Dataset_QoS_UHO.xlsx)."""
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from src.features import FEATURES, LOSS_NO, ROOT, STRIDE, WINDOW, build_windows, load_raw

OUT = ROOT / "data" / "Dataset_QoS_UHO.xlsx"


def main():
    raw = load_raw()
    w = build_windows()
    n, cut, purge = len(w), int(len(w) * 0.8), WINDOW // STRIDE

    mentah = pd.DataFrame({
        "No_Paket": raw["No."], "Waktu_s": raw["Time"], "Delay_ms": raw["Delay"] * 1000,
        "Jitter_ms": raw["Jitter"] * 1000, "Segmen_Hilang": raw["No."].isin(LOSS_NO).astype(int),
    })
    jendela = w[["idx", "t_awal_s"] + FEATURES + ["delay_max_ms", "jitter_max_ms", "segmen_hilang", "label", "kelas",
                                                   "label_laporan", "kelas_laporan"]].copy()
    jendela.insert(2, "pembagian", ["latih" if i < cut - purge else "dibuang (purge)" if i < cut else "uji" for i in range(n)])
    jendela = jendela.rename(columns={"idx": "id_jendela", "label": "label_etsi", "kelas": "kelas_etsi (target utama)",
                                      "label_laporan": "label_tabel4_8", "kelas_laporan": "kelas_tabel4_8 (pembanding)"})
    hilang = pd.DataFrame({
        "No_Paket": [1056, 1296, 1432, 5223, 8829, 8830, 9403],
        "Waktu_s": [4.6513, 6.2528, 7.7330, 64.1739, 88.3483, 88.3483, 91.1107],
        "Sumber": ["14.102.231.202", "14.102.231.202", "14.102.231.202", "8.8.8.8", "142.251.151.4", "142.251.151.4", "142.251.151.4"],
        "Protokol": ["TCP", "TCP", "TCP", "TLSv1.2", "TLSv1.2", "TLSv1.2", "TCP"],
        "Panjang_byte": [1346, 1346, 1346, 93, 1448, 1448, 60],
    })
    kriteria = pd.DataFrame([
        ["ETSI TIPHON (label utama)", "Delay (maks jendela)", "<150 ms = 4 | 150-300 = 3 | 300-450 = 2 | >450 = 1"],
        ["ETSI TIPHON (label utama)", "Jitter (maks jendela)", "0 ms = 4 | 0-75 = 3 | 75-125 = 2 | >125 = 1"],
        ["ETSI TIPHON (label utama)", "Packet loss (per jendela)", "0% = 4 | <=3% = 3 | <=15% = 2 | >15% = 1"],
        ["ETSI TIPHON (label utama)", "Kelas akhir", "min(indeks delay, jitter, loss), indeks 4 dilipat ke 3 -> 3 Baik, 2 Sedang, 1 Buruk"],
        ["Tabel 4.8 laporan (pembanding)", "Delay (rata-rata jendela)", "<50 ms Sangat Baik | 50-150 Baik | >150 Buruk"],
        ["Tabel 4.8 laporan (pembanding)", "Jitter (rata-rata jendela)", "<10 ms Sangat Baik | 10-30 Baik | >30 Buruk"],
        ["Tabel 4.8 laporan (pembanding)", "Packet loss", "<1% Sangat Baik | 1-3% Baik | >3% Buruk"],
    ], columns=["Skema", "Parameter", "Ambang"])
    meta = pd.DataFrame([
        ["Judul proyek", "Klasifikasi Kualitas Jaringan Internet Kampus UHO Berbasis QoS (Extra Trees, Gradient Boosting, FC-CF)"],
        ["Sumber data", "Data primer: diukur sendiri oleh penulis (Muhammad Alfin, E1E125086) pada praktikum Jaringan Komputer; dokumentasi: laporan praktikum 11 Nov 2026"],
        ["Lokasi", "Ruangan IT 2, Universitas Halu Oleo"],
        ["Waktu pengambilan", "Jumat 6 November 2026, sesi 09.00-11.30 WITA; capture +-2 menit"],
        ["Jaringan", "SSID Dosen-Tendik_UHO_2024; gateway 10.210.1.1; trafik latar dari pengguna lain"],
        ["Alat", "Wireshark (interface Wi-Fi), satu laptop penangkap"],
        ["Jumlah paket / durasi", "14.064 paket / 121,150 detik"],
        ["Delay", "Selisih waktu kedatangan antarpaket berurutan (bukan delay satu arah)"],
        ["Jitter", "|Delay_i - Delay_(i-1)|"],
        ["Jendela", f"{WINDOW} paket, geser {STRIDE} paket -> {n} jendela; pembagian kronologis 80/20 dengan purge {purge} jendela"],
        ["Fitur model", ", ".join(FEATURES)],
        ["Tidak jadi fitur", "delay_max_ms, jitter_max_ms, segmen_hilang (dipakai untuk label/aturan agar tidak bocor)"],
        ["Privasi", "Hanya stempel waktu; tanpa IP/isi paket pada data olahan"],
        ["Lembar", "Ringkasan_QoS | Data_Mentah | Dataset_Jendela | Segmen_Hilang | Kriteria_Label"],
    ], columns=["Hal", "Keterangan"])

    ringkas = pd.DataFrame({
        "Parameter": ["Jumlah baris data (delay)", "Waktu paket terakhir berdelay (s)", "Delay rata-rata (ms)", "Jitter rata-rata (ms)",
                      "Jitter maksimum (ms)", "Delay maksimum (ms)", "Segmen hilang (paket)", "Packet loss (%) dari 14.071 paket",
                      "Throughput rata-rata (laporan, Kbps)", "Throughput maksimum (laporan, Kbps)"],
        "Nilai": ["=COUNT(Data_Mentah!C2:C14063)", "=MAX(Data_Mentah!B2:B14063)", "=AVERAGE(Data_Mentah!C2:C14063)",
                  "=AVERAGE(Data_Mentah!D2:D14063)", "=MAX(Data_Mentah!D2:D14063)", "=MAX(Data_Mentah!C2:C14063)",
                  "=COUNTA(Segmen_Hilang!A2:A8)", "=B8/14071*100", 553, 2556],
        "Catatan": ["Paket pertama tidak punya delay; 14.062 baris terisi", "Total capture menurut laporan: 121,150 s (14.064 paket)", "Laporan: 8,614 ms", "Laporan: 12,857 ms",
                    "Laporan: 372,830 ms", "", "Tabel 4.5 laporan", "Laporan: 0,05%", "Dari laporan (tidak dapat dihitung ulang dari berkas ini)", "Dari laporan"],
    })

    with pd.ExcelWriter(OUT, engine="openpyxl") as xw:
        meta.to_excel(xw, "Metadata", index=False)
        ringkas.to_excel(xw, "Ringkasan_QoS", index=False)
        mentah.to_excel(xw, "Data_Mentah", index=False)
        jendela.to_excel(xw, "Dataset_Jendela", index=False)
        hilang.to_excel(xw, "Segmen_Hilang", index=False)
        kriteria.to_excel(xw, "Kriteria_Label", index=False)

    wb = load_workbook(OUT)
    for ws in wb:
        for c in ws[1]:
            c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="1B6CA8")
            c.alignment = Alignment(wrap_text=True, vertical="center")
        ws.freeze_panes = "A2"
        for i, col in enumerate(ws.columns, 1):
            m = max(len(str(c.value)) if c.value is not None else 0 for c in list(col)[:200])
            ws.column_dimensions[get_column_letter(i)].width = min(max(12, m + 2), 70)
    wb["Metadata"].column_dimensions["B"].width = 110
    for r in wb["Metadata"].iter_rows(min_row=2):
        r[1].alignment = Alignment(wrap_text=True, vertical="top")
    for name, cols in {"Data_Mentah": "BCD", "Dataset_Jendela": ""}.items():
        for L in cols:
            for c in wb[name][L][1:]:
                c.number_format = "0.0000"
    ws = wb["Ringkasan_QoS"]
    for r in range(2, 9):
        ws.cell(r, 2).number_format = "#,##0.0000" if r in (3, 4, 5, 6) else "#,##0"
    ws["B9"].number_format = "0.000"
    wb.save(OUT)
    print("ok", OUT)


if __name__ == "__main__":
    main()
