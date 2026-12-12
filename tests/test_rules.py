import math
from src.rules import ATURAN, forward_chaining, gabung_cf, ramp


def test_contoh_slide_cf_gabungan():
    cf1, cf2 = 0.8 * 0.7, 0.6 * 0.9           # 0,56 dan 0,54 (Pertemuan 10, nilam)
    assert math.isclose(cf1, 0.56) and math.isclose(cf2, 0.54)
    assert math.isclose(gabung_cf(cf1, cf2), 0.7976, abs_tol=1e-4)


def test_minimal_8_aturan():
    assert len(ATURAN) >= 8


def test_rantai_dua_tingkat():
    # kongesti (turunan R1) harus dipakai R5 pada putaran berikutnya
    fakta = {"jitter_tinggi": 1.0, "delay_tinggi": 1.0, "ml_buruk": 0.9}
    h = forward_chaining(fakta)
    kode = [j[1] for j in h.jejak]
    assert "R1" in kode and "R5" in kode
    assert math.isclose(h.fakta["kongesti"], 0.85)
    assert math.isclose(h.fakta["rek_prioritas_qos"], 0.90 * 0.85)   # min(0,85; 0,9) x 0,9
    assert h.rekomendasi[0][0].startswith("Terapkan prioritas QoS")


def test_ambang_dan_baik():
    h = forward_chaining({"ml_baik": 0.95, "jitter_rendah": 0.9, "delay_rendah": 0.8, "laju_tinggi": 0.1})
    assert "status_aman" in h.fakta and "baik_saat_beban_tinggi" not in h.fakta


def test_ramp():
    assert ramp(5, 10, 20) == 0 and ramp(25, 10, 20) == 1 and math.isclose(ramp(15, 10, 20), 0.5)


def test_aturan_packet_loss():
    h = forward_chaining({"loss_ada": 1.0, "jitter_tinggi": 0.8, "ml_buruk": 0.7})
    assert "R13" in [j[1] for j in h.jejak]
    assert h.rekomendasi[0][0].startswith("Periksa retransmisi")
