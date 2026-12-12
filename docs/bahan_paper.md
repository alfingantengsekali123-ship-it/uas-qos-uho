# Bahan paper (angka berasal langsung dari `reports/hasil_evaluasi.json` dan `hasil_hybrid.json`)

## Data (metode)
- Praktikum Jaringan Komputer, Ruangan IT 2, Jumat 6 Nov 2026 (sesi 09.00–11.30 WITA), SSID Dosen-Tendik_UHO_2024, Wireshark pada interface Wi-Fi satu laptop (10.210.2.37), gateway 10.210.1.1, trafik latar dari pengguna lain; capture ±2 menit.
- Ringkasan dari laporan praktikum: throughput rata-rata 553 Kbps (maks 2.556 Kbps), delay rata-rata 8,614 ms, jitter rata-rata 12,857 ms (maks 372,830 ms), packet loss 0,05% (7 segmen TCP hilang dari 14.071 paket; 3 pada detik 4–8, 4 pada detik 64–91, bertepatan dengan lonjakan trafik).
- Data primer: diambil sendiri oleh penulis pada praktikum Jaringan Komputer; rujuk laporan praktikum (Alfin, 2026) sebagai dokumentasi pengambilan data (lihat `data/SUMBER_DATA.md`).
- Keterbatasan: satu sesi/lokasi/perangkat; "delay" = selisih kedatangan antarpaket; throughput per jendela tidak tersedia; 7 kejadian loss terlalu sedikit untuk jadi fitur (dipakai di label dan aturan; 60 jendela memuat ≥1 segmen hilang, tetap kelas Baik karena 1% < 3%).

## Data dan pelabelan
- 14.064 paket, ±121,15 detik; rata-rata delay antarpaket 8,61 ms; rata-rata jitter 12,86 ms; jitter maksimum 372,8 ms.
- Per paket: 99,5% delay masuk kelas TIPHON "sangat bagus" dan 92% jitter "bagus" → pelabelan per paket tidak informatif (satu kelas dominan).
- Jendela 100 paket, stride 10 → 1.397 jendela. Label = kelas terburuk dari indeks TIPHON (ETSI TR 101 329) untuk max delay, max jitter, dan persentase segmen hilang per jendela (loss tidak mengubah distribusi): Buruk 538, Sedang 584, Baik 275.
- Pelabelan berdasar rata-rata jendela menghasilkan satu kelas saja → alasan memakai nilai terburuk (worst-case), yang juga sesuai kebutuhan aplikasi realtime.
- Kelas pada data uji kronologis: Buruk 159, Sedang 89, Baik 32 (latih: 373 / 495 / 239) → ada pergeseran distribusi.

## Hasil model (hold-out kronologis, 280 jendela uji; latih 1.107 setelah purge 10)
| Model | Hiperparameter terpilih | CV blok F1-macro | Uji: akurasi | presisi | recall | F1-macro |
|---|---|---|---|---|---|---|
| Baseline mayoritas | – | – | 0,318 | 0,106 | 0,333 | 0,161 |
| Extra Trees | 200 pohon, tanpa batas kedalaman, min_leaf 1 | 0,795 ± 0,161 | 0,854 | 0,858 | 0,846 | 0,843 |
| Gradient Boosting | 200 pohon, lr 0,05, depth 2 | 0,847 ± 0,093 | 0,814 | 0,806 | 0,806 | 0,798 |

- Confusion matrix uji (baris aktual Buruk/Sedang/Baik): ET [[131,28,0],[3,83,3],[0,7,25]]; GB [[126,33,0],[5,78,6],[0,8,24]].
- Kesalahan hampir seluruhnya antar-kelas bersebelahan (Buruk↔Sedang, Sedang↔Baik); tidak ada Baik↔Buruk.
- Ablasi kebocoran: CV acak memberi F1 ≈ 0,94 (ET 0,943; GB 0,941), jauh di atas CV blok waktu (0,795 / 0,847) → validasi acak pada jendela tumpang tindih menggelembungkan hasil.
- Fitur terpenting (permutation importance): jitter_std_ms paling dominan pada kedua model.
- Pemilihan model untuk aplikasi memakai CV blok pada data latih (bukan data uji): Gradient Boosting. Pada uji, Extra Trees sedikit lebih baik; kedua hasil dilaporkan dan perbedaan dibahas (CV blok bervariasi antarlipatan karena kondisi jaringan tidak stasioner).

## Analisis sensitivitas: skema label tabel 4.8 laporan praktikum
- Tabel 4.8 (delay <50/50–150/>150 ms; jitter <10/10–30/>30 ms; loss <1/1–3/>3%) pada rata-rata jendela menghasilkan 80 Buruk, 706 Baik, 611 Sangat Baik; pada data uji kronologis hanya 2 kelas (116 Baik, 164 Sangat Baik).
- Hasil uji hampir sempurna (Extra Trees F1 0,989; Gradient Boosting F1 1,000), karena label ditentukan oleh rata-rata delay/jitter yang juga tersedia sebagai fitur (delay_mean, jitter_mean) → label melingkar. Ini menjadi alasan memilih skema worst-case ETSI dan membuang max/persentil tinggi dari fitur. Laporkan sebagai temuan, jangan sebagai kinerja model.
- Ambang tabel 4.8 berbeda dari TIPHON ETSI; sumbernya perlu disebut bila dipakai.

## Komponen AI klasik
- 14 aturan IF-THEN (R1–R14; R13–R14 memakai segmen hilang), dua tingkat inferensi (fakta kondisi → fakta turunan seperti kongesti/trafik bursty → rekomendasi) dengan CF pakar 0,60–0,90.
- Bukti dari ML: probabilitas kelas menjadi CF fakta ml_buruk/ml_sedang/ml_baik.
- Rumus: CF anteseden = min; CF hasil = CF pakar × CF anteseden; gabungan CF1 + CF2(1−CF1). Diuji dengan contoh slide (0,56 dan 0,54 → 0,80).
- Cakupan pada 1.397 jendela: aturan menyala pada 100% jendela prediksi Buruk, 76,3% Baik, 77,0% Sedang. Ini cakupan, bukan akurasi (model akhir dilatih di seluruh data).

## Etika, privasi, SDGs (poin untuk subbagian)
- Hanya stempel waktu paket; tanpa IP/isi paket (UU 27/2022 PDP). Risiko salah prediksi: FN (Buruk dinilai Baik) menunda penanganan; FP memicu pemeriksaan sia-sia. Mitigasi: keputusan akhir di admin, tampilkan probabilitas dan CF, pantau pergeseran data.
- SDGs 4, 9, 10.

## Hal yang masih harus Anda isi/lakukan
- Cari ≥20 rujukan (≥5 jurnal 5 tahun terakhir, APA): TIPHON/ETSI TR 101 329, ITU-T G.1010/Y.1541, Extra Trees (Geurts et al., 2006), Gradient Boosting (Friedman, 2001), certainty factor (Shortliffe & Buchanan, 1975), purged/blocked CV pada deret waktu, QoS jaringan kampus.
- Kondisi pengambilan data yang belum tercatat (aplikasi apa yang dijalankan saat capture, jumlah pengguna di ruangan), agar bagian metode akurat.
