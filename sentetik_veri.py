"""Gerçekçi SAHTE anket verisi üretir (benchmark'ı gerçek anketten önce denemek için).

Neyi taklit ediyor?
  - Kareler sekanslardan (videolardan) gelir; aynı sekansın kareleri birbirine benzer.
  - Sahne türleri farklıdır: gözetim, yangın, bina, otonom. Her birinin gürültüsü,
    dinamik aralığı, sıcak nesnesi ve düz alanları farklı dağılır.
  - Her yöntemin çıktı metrikleri (entropi, gürültü, satürasyon...) sahneye göre
    fiziksel olarak makul biçimde değişir. Örn: düz alan ve gürültü artınca HE/CLAHE
    gürültüyü büyütür; sıcak nesne varsa linear'ın entropisi düşer.
  - İnsanlar bu metriklere bakarak seçim yapar (GİZLİ KURAL), ama:
      * metriklerin yakalamadığı bir sekans "zevki" vardır (kimse tam açıklayamaz),
      * insanlar kararsızdır ve kendi aralarında anlaşamaz (Dirichlet-multinomial dağılımı),
      * her kareye farklı sayıda kişi oy verir.
    Bu yüzden bazı kareler net, bazıları yakın/berabere çıkar — gerçek ankette olduğu gibi.

Çıktılar:
  veri/sentetik_oylar.csv      frame_id, seq_id, sahne, <yöntem> oy sayıları
  veri/sentetik_metrikler.csv  frame_id, <yöntem>__<metrik>
  veri/gizli_kural.json        insanların "gerçek" kuralı (sadece simülasyonda bilinir)

Kullanım:
  python sentetik_veri.py                          # varsayılan: 80 sekans x 10 kare
  python sentetik_veri.py --sekans 120 --kare 12 --oy_min 15 --oy_max 35
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

YONTEMLER = ["clahe", "gamma", "he", "linear", "percentile"]
METRIKLER = ["entropy", "rms_contrast", "noise_ratio", "saturation_pct", "spearman", "mean_brightness"]
SAHNELER = {  # sahne: (olasılık, gürültü, dinamik aralık/gürültü, sıcak nesne olasılığı, düz alan)
    "gozetim": (0.40, 1.0, 1.8, 0.30, 0.45),
    "yangin":  (0.15, 0.8, 2.4, 1.00, 0.30),
    "bina":    (0.25, 0.7, 1.4, 0.05, 0.25),
    "otonom":  (0.20, 1.2, 1.9, 0.35, 0.40),
}

# İnsanların gizli kuralı: standartlaştırılmış metriklerin ağırlıkları (+ sahneye özel ekler)
GIZLI_KURAL = {
    "agirlik": {"rms_contrast": 0.6, "noise_ratio": -0.9, "saturation_pct": -0.7,
                "spearman": 0.5, "entropy": 0.3, "parlaklik_sapma": -0.6},
    "yangin_saturasyon_ek": -0.8,   # yangında patlayan ateş daha çok rahatsız eder
    "bina_kontrast_ek": 0.5,        # binada zayıf ısı izlerini görmek için kontrast daha değerli
    "sekans_zevki_std": 0.35,       # metriklerin açıklayamadığı, sekansa özgü tercih
    "kare_zevki_std": 0.20,         # kareye özgü açıklanamayan tercih
    "sicaklik": 1.5,                # insanların kararsızlığı (yüksek = oylar daha dağınık)
    "kare_oynakligi": 15.0,         # Dirichlet yoğunluğu (düşük = karenin gerçek tercihi kuraldan daha çok sapar)
}


def sahne_parametreleri(rng, sahne):
    _, gur, snr, sicak_p, duz = SAHNELER[sahne]
    return {
        "snr": rng.normal(snr, 0.35),                 # log10(dinamik aralık / gürültü)
        "sicak": rng.random() < sicak_p,
        "sicak_buyukluk": rng.uniform(0.3, 1.0),
        "duz": np.clip(rng.normal(duz, 0.15), 0.02, 0.95),
        "gurultu": gur * rng.lognormal(0, 0.3),
        "detay": rng.uniform(0.2, 1.0),
    }


def kare_metrikleri(rng, p):
    """Bir karenin 5 yöntem çıktısı için metrikler. Sahneye göre fiziksel olarak makul ilişkiler."""
    snr, duz, gur, det = p["snr"], p["duz"], p["gurultu"], p["detay"]
    sicak = p["sicak"] * p["sicak_buyukluk"]
    n = lambda s=1.0: rng.normal(0, s)  # noqa: E731  küçük ölçüm gürültüsü
    m = {}
    # linear: sıcak nesne aralığı yutarsa soluk ve karanlık olur
    m["linear"] = dict(entropy=5.6 + 0.6 * snr - 2.0 * sicak + n(0.2), rms_contrast=18 + 10 * snr - 12 * sicak + n(2),
                       noise_ratio=1.0 + n(0.02), saturation_pct=0.05 + n(0.02) ** 2, spearman=0.995 + n(0.002),
                       mean_brightness=95 - 50 * sicak + n(6))
    # percentile: uçları kırpar → sıcak nesneyi patlatır (satürasyon) ama sahne canlanır
    m["percentile"] = dict(entropy=6.6 + 0.3 * snr + n(0.15), rms_contrast=40 + 8 * snr + 6 * det + n(3),
                           noise_ratio=1.3 + 0.4 * gur + 0.3 * sicak + n(0.1), saturation_pct=2.0 + 6 * sicak + n(0.3),
                           spearman=0.975 - 0.02 * sicak + n(0.005), mean_brightness=118 + n(6))
    # gamma: koyu tonları açar, gürültü biraz artar
    m["gamma"] = dict(entropy=6.3 + 0.4 * snr - 0.8 * sicak + n(0.2), rms_contrast=30 + 7 * snr - 6 * sicak + n(3),
                      noise_ratio=1.2 + 0.3 * gur + n(0.08), saturation_pct=0.05 + n(0.02) ** 2,
                      spearman=0.993 + n(0.003), mean_brightness=140 - 25 * sicak + n(7))
    # HE: entropi hep çok yüksek, ama düz alan + gürültü varsa gürültüyü patlatır
    m["he"] = dict(entropy=7.85 + n(0.05), rms_contrast=72 + n(3), noise_ratio=2.0 + 6 * duz * gur + 2.5 / snr + n(0.4),
                   saturation_pct=0.4 + n(0.1) ** 2, spearman=0.985 + n(0.005), mean_brightness=127 + n(3))
    # CLAHE: lokal kontrast iyi, ama düz alanlarda gürültü ve halo, sıralamayı bozar
    m["clahe"] = dict(entropy=7.4 + 0.1 * det + n(0.1), rms_contrast=55 + 12 * det + n(4),
                      noise_ratio=1.6 + 3.5 * duz * gur + 1.2 / snr + n(0.3), saturation_pct=0.3 + n(0.1) ** 2,
                      spearman=0.93 - 0.08 * duz + 0.02 * det + n(0.01), mean_brightness=122 + n(5))
    for y in m:  # fiziksel sınırlar
        m[y]["entropy"] = float(np.clip(m[y]["entropy"], 2, 8))
        m[y]["noise_ratio"] = float(max(m[y]["noise_ratio"], 0.9))
        m[y]["saturation_pct"] = float(max(m[y]["saturation_pct"], 0))
        m[y]["spearman"] = float(np.clip(m[y]["spearman"], 0.5, 1))
        m[y]["mean_brightness"] = float(np.clip(m[y]["mean_brightness"], 20, 235))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sekans", type=int, default=80)
    ap.add_argument("--kare", type=int, default=10, help="sekans başına kare")
    ap.add_argument("--oy_min", type=int, default=12)
    ap.add_argument("--oy_max", type=int, default=30)
    ap.add_argument("--tohum", type=int, default=42)
    ap.add_argument("--cikti", type=Path, default=Path("veri"))
    a = ap.parse_args()
    rng = np.random.default_rng(a.tohum)
    a.cikti.mkdir(exist_ok=True)

    sahne_adlari = list(SAHNELER)
    sahne_olas = [SAHNELER[s][0] for s in sahne_adlari]

    # 1) Sekanslar ve kareler → metrikler
    kareler = []
    for s in range(a.sekans):
        sahne = rng.choice(sahne_adlari, p=sahne_olas)
        p = sahne_parametreleri(rng, sahne)
        zevk = rng.normal(0, GIZLI_KURAL["sekans_zevki_std"], len(YONTEMLER))
        for k in range(a.kare):
            # ardışık kareler benzer: parametreler sadece biraz kayar
            p = {**p, "snr": p["snr"] + rng.normal(0, 0.05), "duz": float(np.clip(p["duz"] + rng.normal(0, 0.02), 0.02, 0.95)),
                 "gurultu": p["gurultu"] * rng.lognormal(0, 0.05)}
            kareler.append({"frame_id": f"s{s:03d}_k{k:02d}", "seq_id": f"s{s:03d}", "sahne": sahne,
                            "metrik": kare_metrikleri(rng, p), "zevk": zevk})

    met = pd.DataFrame([{"frame_id": k["frame_id"],
                         **{f"{y}__{m}": k["metrik"][y][m] for y in YONTEMLER for m in METRIKLER}} for k in kareler])

    # 2) Gizli kural → her karede yöntemlerin "gerçek" beğenilme olasılığı
    def z(sutunlar):
        v = met[sutunlar].to_numpy()
        return (v - v.mean()) / (v.std() + 1e-9)

    ozellik = {m: z([f"{y}__{m}" for y in YONTEMLER]) for m in METRIKLER if m != "mean_brightness"}
    ozellik["noise_ratio"] = z([f"{y}__noise_ratio" for y in YONTEMLER]).clip(-2, 4)
    parl = np.abs(met[[f"{y}__mean_brightness" for y in YONTEMLER]].to_numpy() - 125)
    ozellik["parlaklik_sapma"] = (parl - parl.mean()) / parl.std()

    sahne = np.array([k["sahne"] for k in kareler])
    u = sum(GIZLI_KURAL["agirlik"][m] * ozellik[m] for m in GIZLI_KURAL["agirlik"])
    u += (sahne == "yangin")[:, None] * GIZLI_KURAL["yangin_saturasyon_ek"] * ozellik["saturation_pct"]
    u += (sahne == "bina")[:, None] * GIZLI_KURAL["bina_kontrast_ek"] * ozellik["rms_contrast"]
    u += np.stack([k["zevk"] for k in kareler])
    u += rng.normal(0, GIZLI_KURAL["kare_zevki_std"], u.shape)
    olas = np.exp((u - u.max(1, keepdims=True)) / GIZLI_KURAL["sicaklik"])
    olas /= olas.sum(1, keepdims=True)

    # 3) Oylar: insanlar anlaşamaz (Dirichlet) + her kareye farklı sayıda kişi oy verir
    satirlar = []
    for i, k in enumerate(kareler):
        p_kare = rng.dirichlet(GIZLI_KURAL["kare_oynakligi"] * olas[i] + 1e-3)
        n_oy = rng.integers(a.oy_min, a.oy_max + 1)
        oy = rng.multinomial(n_oy, p_kare)
        satirlar.append({"frame_id": k["frame_id"], "seq_id": k["seq_id"], "sahne": k["sahne"],
                         **dict(zip(YONTEMLER, oy))})
    oylar = pd.DataFrame(satirlar)

    oylar.to_csv(a.cikti / "sentetik_oylar.csv", index=False)
    met.round(4).to_csv(a.cikti / "sentetik_metrikler.csv", index=False)
    (a.cikti / "gizli_kural.json").write_text(json.dumps(GIZLI_KURAL, indent=2, ensure_ascii=False), encoding="utf-8")

    toplam = oylar[YONTEMLER].sum(axis=1)
    kazanan = oylar[YONTEMLER].idxmax(axis=1)
    print(f"{len(oylar)} kare, {oylar.seq_id.nunique()} sekans, {int(toplam.sum())} oy "
          f"(kare başına {toplam.min()}–{toplam.max()})")
    print("Sahne dağılımı:", {str(k): int(v) for k, v in oylar.sahne.value_counts().items()})
    print("Kazanan dağılımı:", kazanan.value_counts().to_dict())
    print(f"Dosyalar: {a.cikti.resolve()}")


if __name__ == "__main__":
    main()
