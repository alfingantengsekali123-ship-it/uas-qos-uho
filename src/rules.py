"""Penalaran berbasis aturan: forward chaining + certainty factor (CF).

Alur kerja bersama model ML:
  fitur jendela  --(fungsi keanggotaan)-->  fakta kondisi jaringan + CF
  probabilitas model ML ------------------>  fakta ml_buruk / ml_sedang / ml_baik + CF
  aturan IF-THEN dijalankan berulang sampai tidak ada fakta baru -> rekomendasi tindakan + CF

Rumus CF (sesuai materi Pertemuan 10):
  CF anteseden (konjungsi) = min(CF premis)
  CF hasil satu aturan      = CF_pakar x CF anteseden
  CF gabungan dua aturan yang menyimpulkan fakta sama: CF1 + CF2 x (1 - CF1)
"""
from dataclasses import dataclass, field

AMBANG_AKTIF = 0.20  # aturan hanya menyala bila CF anteseden >= ambang ini


def ramp(x: float, lo: float, hi: float) -> float:
    """Keanggotaan linear 0 (x<=lo) sampai 1 (x>=hi)."""
    if hi == lo:
        return float(x >= hi)
    return float(min(1.0, max(0.0, (x - lo) / (hi - lo))))


def gabung_cf(cf1: float, cf2: float) -> float:
    return cf1 + cf2 * (1 - cf1)


@dataclass(frozen=True)
class Aturan:
    kode: str
    jika: tuple          # nama-nama fakta premis (konjungsi)
    maka: str            # fakta kesimpulan
    cf_pakar: float
    teks: str


ATURAN = [
    Aturan("R1", ("jitter_tinggi", "delay_tinggi"), "kongesti", 0.85,
           "JIKA jitter tinggi DAN variasi delay tinggi MAKA terjadi kongesti"),
    Aturan("R2", ("jitter_tinggi", "burst_tinggi"), "trafik_bursty", 0.80,
           "JIKA jitter tinggi DAN paket datang berkelompok MAKA trafik bursty"),
    Aturan("R3", ("delay_tinggi", "laju_rendah"), "antrean_panjang", 0.75,
           "JIKA variasi delay tinggi DAN laju paket rendah MAKA antrean/penyempitan di jalur"),
    Aturan("R4", ("gap_lebar", "laju_rendah"), "aliran_tersendat", 0.70,
           "JIKA jeda antarpaket lebar DAN laju paket rendah MAKA aliran tersendat"),
    Aturan("R5", ("kongesti", "ml_buruk"), "rek_prioritas_qos", 0.90,
           "JIKA kongesti DAN model menilai Buruk MAKA terapkan prioritas QoS (mis. DSCP/queueing) untuk trafik realtime"),
    Aturan("R6", ("antrean_panjang", "ml_buruk"), "rek_cek_bandwidth", 0.80,
           "JIKA antrean panjang DAN model menilai Buruk MAKA periksa bandwidth uplink dan pembatasan kuota"),
    Aturan("R7", ("aliran_tersendat", "jitter_tinggi"), "rek_cek_link_fisik", 0.75,
           "JIKA aliran tersendat DAN jitter tinggi MAKA periksa kualitas link/AP, interferensi, dan kabel"),
    Aturan("R8", ("trafik_bursty", "ml_buruk"), "rek_traffic_shaping", 0.80,
           "JIKA trafik bursty DAN model menilai Buruk MAKA terapkan traffic shaping/pembatasan per pengguna"),
    Aturan("R9", ("jitter_tinggi", "ml_sedang"), "rek_pantau_buffer", 0.70,
           "JIKA jitter tinggi DAN model menilai Sedang MAKA pantau berkala dan perbesar jitter buffer aplikasi realtime"),
    Aturan("R10", ("trafik_bursty", "ml_sedang"), "rek_pantau_beban", 0.65,
           "JIKA trafik bursty DAN model menilai Sedang MAKA pantau jam sibuk dan siapkan penjadwalan trafik"),
    Aturan("R11", ("ml_baik", "jitter_rendah", "delay_rendah"), "status_aman", 0.90,
           "JIKA model menilai Baik DAN jitter rendah DAN variasi delay rendah MAKA kualitas aman, tanpa tindakan"),
    Aturan("R12", ("ml_baik", "laju_tinggi"), "baik_saat_beban_tinggi", 0.80,
           "JIKA model menilai Baik DAN laju paket tinggi MAKA jaringan baik walau beban tinggi"),
    Aturan("R13", ("loss_ada", "jitter_tinggi"), "rek_cek_retransmisi", 0.75,
           "JIKA ada segmen TCP hilang DAN jitter tinggi MAKA periksa retransmisi, kuat sinyal (RSSI), dan kanal Wi-Fi"),
    Aturan("R14", ("loss_ada", "ml_baik"), "rek_pantau_loss", 0.60,
           "JIKA ada segmen TCP hilang DAN model menilai Baik MAKA kehilangan bersifat sporadis, cukup dipantau"),
]

TEKS_KESIMPULAN = {
    "rek_prioritas_qos": "Terapkan prioritas QoS (DSCP/queueing) untuk trafik realtime",
    "rek_cek_bandwidth": "Periksa bandwidth uplink dan pembatasan kuota",
    "rek_cek_link_fisik": "Periksa link fisik/AP, interferensi, dan kabel",
    "rek_traffic_shaping": "Terapkan traffic shaping / pembatasan per pengguna",
    "rek_pantau_buffer": "Pantau berkala dan perbesar jitter buffer aplikasi realtime",
    "rek_pantau_beban": "Pantau jam sibuk dan siapkan penjadwalan trafik",
    "rek_cek_retransmisi": "Periksa retransmisi TCP, kuat sinyal (RSSI), dan kanal Wi-Fi",
    "rek_pantau_loss": "Segmen hilang sporadis, cukup dipantau",
    "status_aman": "Kualitas aman, tidak perlu tindakan",
    "baik_saat_beban_tinggi": "Jaringan tetap baik walau beban tinggi",
}


def bangun_fakta(f: dict, proba: dict) -> dict:
    """Ubah fitur jendela dan probabilitas ML menjadi fakta bernilai CF (0..1).

    Ambang rampa disetel dari sebaran fitur pada data (median per kelas: jitter_std
    Baik 4,7 / Sedang 21,9 / Buruk 32,9 ms; laju paket Baik ~1.700 / Buruk ~90 pps).
    """
    return {
        "jitter_tinggi": ramp(f["jitter_std_ms"], 15, 35),
        "jitter_rendah": 1 - ramp(f["jitter_std_ms"], 5, 15),
        "delay_tinggi": ramp(f["delay_std_ms"], 12, 30),
        "delay_rendah": 1 - ramp(f["delay_std_ms"], 4, 12),
        "burst_tinggi": ramp(f["rasio_burst"], 0.6, 0.9),
        "gap_lebar": ramp(f["delay_mean_ms"], 5, 15),
        "laju_rendah": 1 - ramp(f["laju_paket_pps"], 100, 400),
        "laju_tinggi": ramp(f["laju_paket_pps"], 400, 1500),
        "loss_ada": ramp(f.get("segmen_hilang", 0), 0, 2),   # 1 segmen hilang -> 0,5 ; >=2 -> 1
        "ml_buruk": float(proba.get("Buruk", 0.0)),
        "ml_sedang": float(proba.get("Sedang", 0.0)),
        "ml_baik": float(proba.get("Baik", 0.0)),
    }


@dataclass
class Hasil:
    fakta: dict
    jejak: list = field(default_factory=list)   # (putaran, kode aturan, CF anteseden, CF hasil)
    rekomendasi: list = field(default_factory=list)  # (teks, CF) terurut turun


def forward_chaining(fakta_awal: dict, aturan=ATURAN, ambang=AMBANG_AKTIF, maks_putaran=10) -> Hasil:
    fakta = {k: v for k, v in fakta_awal.items()}
    dasar = set(fakta_awal)                  # fakta masukan tidak ditimpa
    sumbangan = {}                           # fakta turunan -> {kode aturan: CF hasil}
    jejak = []
    for putaran in range(1, maks_putaran + 1):
        berubah = False
        for r in aturan:
            if not all(p in fakta for p in r.jika):
                continue
            cf_ant = min(fakta[p] for p in r.jika)
            if cf_ant < ambang:
                continue
            cf_hasil = r.cf_pakar * cf_ant
            if sumbangan.setdefault(r.maka, {}).get(r.kode) == cf_hasil:
                continue
            sumbangan[r.maka][r.kode] = cf_hasil
            cf = 0.0
            for v in sumbangan[r.maka].values():
                cf = gabung_cf(cf, v)
            if r.maka not in dasar and abs(fakta.get(r.maka, 0.0) - cf) > 1e-12:
                fakta[r.maka] = cf
                berubah = True
            jejak.append((putaran, r.kode, round(cf_ant, 3), round(cf_hasil, 3)))
        if not berubah:
            break
    rek = sorted(((TEKS_KESIMPULAN[k], round(fakta[k], 3)) for k in TEKS_KESIMPULAN if k in fakta and k not in dasar),
                 key=lambda x: -x[1])
    return Hasil(fakta=fakta, jejak=jejak, rekomendasi=rek)
