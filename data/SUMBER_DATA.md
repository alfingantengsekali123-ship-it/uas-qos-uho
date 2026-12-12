# Sumber dan metadata data

Berkas: `Praktikum_Jaringan_QoS.xlsx` (diekspor dari `Praktikum_Jaringan_QoS.pcapng`, Wireshark).
Sumber: **data primer** hasil pengukuran sendiri oleh penulis (Muhammad Alfin, NIM E1E125086, Kelas C, Teknik Informatika UHO)
pada praktikum Jaringan Komputer; didokumentasikan dalam laporan "Pengukuran QoS Jaringan Wi-Fi Kampus Menggunakan Wireshark"
(11 November 2026). Di paper: sebut sebagai data primer dan rujuk laporan praktikum tersebut sebagai dokumentasi pengambilan data.

| Hal | Isi |
|---|---|
| Lokasi / waktu | Ruangan IT 2, Jumat 6 November 2026, sesi praktikum 09.00–11.30 WITA; capture ±2 menit |
| Jaringan | SSID Dosen-Tendik_UHO_2024; gateway 10.210.1.1; satu laptop penangkap (client 10.210.2.37); pengguna lain memberi trafik latar (browsing, streaming) |
| Isi | 14.064 paket, 121,150 detik: Time, Delay (selisih kedatangan antarpaket), Jitter (|selisih delay|) |
| Ringkasan QoS dari laporan | Throughput rata-rata 553 Kbps (maks 2.556 Kbps); delay rata-rata 8,614 ms; jitter rata-rata 12,857 ms (maks 372,830 ms); packet loss 0,05% (7 dari 14.071) |
| Segmen hilang | Paket No. 1056, 1296, 1432, 5223, 8829, 8830, 9403 (filter `tcp.analysis.lost_segment`; bisa juga paket yang tidak tertangkap Wireshark) |
| Privasi | Hanya stempel waktu yang diolah; tanpa IP/isi paket pada berkas yang dipakai model |
