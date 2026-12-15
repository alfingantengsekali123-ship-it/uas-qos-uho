# Klasifikasi Kualitas Jaringan Internet Kampus UHO Berbasis QoS

**Pengembangan Model Klasifikasi Kualitas Jaringan Internet Kampus UHO Berbasis (QoS) Menggunakan Extra Trees, Gradient Boosting, dan Forward Chaining–Certainty Factor**
Proyek Final (UAS) Kecerdasan Buatan EEA63032 · Teknik Informatika · Universitas Halu Oleo

## Lima komponen sistem
| # | Komponen | Berkas |
|---|----------|--------|
| 1 | Analisis masalah (QoS kampus, pengguna = admin jaringan) | `docs/bahan_paper.md` |
| 2 | ML: Extra Trees vs Gradient Boosting, CV blok waktu, confusion matrix, P/R/F1 | `src/train.py` |
| 3 | AI klasik: 14 aturan IF-THEN, forward chaining + certainty factor, terhubung ke keluaran ML | `src/rules.py` |
| 4 | Etika, privasi, SDGs | tab "Tentang & etika" pada aplikasi, `docs/bahan_paper.md` |
| 5 | Aplikasi Streamlit | `app/app.py` |

## Data
`data/Praktikum_Jaringan_QoS.xlsx` — hasil praktikum Jaringan Komputer (Wireshark, Ruangan IT 2, 6 Nov 2026, SSID Dosen-Tendik_UHO_2024; 14.064 paket, ±121 detik): waktu, delay (selisih kedatangan antarpaket), jitter.
Packet loss (7 segmen TCP hilang, 0,05%) dan metadata lengkap ada di `data/SUMBER_DATA.md`. Hanya stempel waktu yang dipakai; tidak ada IP atau isi paket.

## Metode singkat
1. Data dipotong menjadi jendela 100 paket (geser 10 paket) → 1.397 jendela.
2. Label TIPHON (delay, jitter, packet loss) dari nilai **maksimum** delay/jitter dan jumlah segmen hilang dalam jendela → kelas Baik / Sedang / Buruk.
3. Fitur model tidak memuat max/persentil tinggi (mengurangi kebocoran label); lihat `src/features.py`.
4. Evaluasi: hold-out kronologis 80/20 + CV 5-fold blok waktu dengan purge 10 jendela; CV acak ditampilkan hanya sebagai ablasi kebocoran.
5. Probabilitas model menjadi bukti (CF) bagi aturan forward chaining yang menghasilkan rekomendasi tindakan.

## Menjalankan
```bash
pip install -r requirements.txt
python -m src.train            # latih (juga analisis sensitivitas skema label laporan), evaluasi, simpan model + grafik di reports/
python -m src.evaluate_hybrid  # ringkasan ML + aturan
python -m pytest -q tests      # uji mesin aturan
streamlit run app/app.py       # demo (jika 'streamlit' tidak dikenali: python -m streamlit run app/app.py)
```

## Demo Streamlit di Google Colab (alternatif)
Unggah `uas-qos-uho.zip` ke Colab, lalu jalankan:
```python
!unzip -q -o uas-qos-uho.zip && pip -q install streamlit
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cf && chmod +x cf
import subprocess, time
subprocess.Popen(["streamlit","run","uas-qos-uho/app/app.py","--server.headless","true","--server.port","8501"])
time.sleep(5); subprocess.Popen("./cf tunnel --url http://localhost:8501 > cf.log 2>&1", shell=True); time.sleep(8)
!grep -o 'https://[-a-z0-9]*\.trycloudflare\.com' cf.log | head -1
```

## Keterbatasan (jujur)
- Satu sesi tangkapan; kondisi jaringan di luar sesi ini belum teruji.
- Throughput per jendela tidak tersedia (berkas tanpa ukuran paket); packet loss hanya 7 kejadian sehingga dipakai di label dan aturan, bukan fitur.
- Satu lokasi (Ruangan IT 2), satu perangkat penangkap, satu sesi.
- Label berasal dari aturan TIPHON, bukan penilaian ahli independen.
- Distribusi kelas di data uji (kronologis) berbeda dari data latih → ada pergeseran data.

## Pernyataan penggunaan AI
Saya yang bertanda tangan di bawah ini:

Nama: Muhammad Alfin  
NIM: E1E125086  
Program Studi: Teknik Informatika  
Fakultas: Teknik  
Universitas: Universitas Halu Oleo  

Dengan ini menyatakan bahwa dalam proses penyusunan tugas/paper/penelitian yang berjudul:

**"Pengembangan Model Klasifikasi Kualitas Jaringan Internet Kampus UHO
Berbasis Quality of Service (QoS) Menggunakan Extra Trees, Gradient
Boosting, dan Forward Chaining–Certainty Factor"**

Saya menggunakan teknologi Artificial Intelligence (AI) sebagai alat bantu dalam proses pengerjaan, antara lain untuk:

1. Membantu mencari ide dan referensi awal terkait topik yang dibahas.
2. Membantu memahami konsep dan materi yang berkaitan dengan penelitian.
3. Membantu memperbaiki tata bahasa, struktur kalimat, dan penyusunan tulisan.
4. Membantu memberikan saran dalam proses pengolahan dan analisis data.
5. Membantu menyusun serta mengevaluasi hasil pekerjaan.

Saya menyatakan bahwa penggunaan AI dilakukan secara bertanggung jawab dan tidak dimaksudkan untuk menggantikan pemikiran, analisis, maupun tanggung jawab akademik saya sebagai penulis.

Seluruh isi, hasil analisis, interpretasi, dan kesimpulan dalam tugas ini telah saya periksa dan menjadi tanggung jawab saya sepenuhnya. Saya juga memastikan bahwa penggunaan AI tidak dimaksudkan untuk melakukan plagiarisme, memanipulasi data, atau menyajikan informasi yang tidak dapat dipertanggungjawabkan.

Demikian surat pernyataan ini saya buat dengan sebenar-benarnya agar dapat digunakan sebagaimana mestinya.

Kendari, 2026

Yang membuat pernyataan,



**Muhammad Alfin**  
NIM. E1E125086