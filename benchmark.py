"""Benchmark çalıştırıcı. Bütün parçaları birleştirir.

Akış:
  1. Oyları ve metrikleri oku                       (veri.py)
  2. Sekansları k kata böl                          (bolme.py)
  3. Her katta: rakipleri ve modelleri eğitimde kur,
     test karelerinde tahmin al                     (rakipler.py, ornek_model.py)
  4. Her tahmini aynı ölçütlerle değerlendir        (metrikler.py)
  5. İnsan tutarlılığını hesapla (tavan)            (tutarlilik.py)
  6. Özet, boşluk kapatma, istatistik testi, sahne kırılımı, grafikler

Kullanım:
  python benchmark.py
  python benchmark.py --oylar veri/sentetik_oylar.csv --metrikler veri/sentetik_metrikler.csv --kat 5
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import rakipler as R
from bolme import sekans_bazli_katlar
from grafikler import hepsini_ciz
from metrikler import degerlendir
from ornek_model import OrnekModel, RegresyonModeli
from tutarlilik import tutarlilik_tablosu
from veri import oylari_oku

INSAN = "İnsan tutarlılığı"
# Benchmark'a girecek modeller. Kendi modelinizi buraya ekleyin.
MODELLER = [OrnekModel, RegresyonModeli]
# Ölçüt → yön (+1: yüksek iyi, -1: düşük iyi)
OLCUT_YON = {"top1": 1, "top2": 1, "memnuniyet": 1, "kayip_oy": -1, "yuzde_hatasi": -1}
# Dağılım tahmini yapmayan adaylar: yüzde hatası onlar için anlamsız
DAGILIM_YOK = ("Metriğe göre",)


def adaylari_calistir(egitim, test, metrik, yontemler, rastgele_tekrar=20):
    """Bir kattaki bütün adayların test tahminlerini döndürür: {ad: [tahmin tablosu, ...]}"""
    adaylar = {
        "Rastgele": [R.rastgele(test, yontemler, tohum=t) for t in range(rastgele_tekrar)],
        "Hep en popüler": [R.en_populer(egitim, test, yontemler)],
        "Ortalama dağılım": [R.ortalama_dagilim(egitim, test, yontemler)],
        "Metriğe göre (entropi)": [R.metrige_gore(metrik, test, yontemler, "entropy")],
        "Metriğe göre (kontrast)": [R.metrige_gore(metrik, test, yontemler, "rms_contrast")],
    }
    for M in MODELLER:
        m = M().fit(egitim, metrik, yontemler)
        adaylar[m.ad] = [m.tahmin(test)]
    return adaylar


def _gruplar(sonuc):
    yield "tümü", sonuc
    for t, g in sonuc.groupby("tur"):
        yield t, g


def ozet_tablosu(sonuc):
    satirlar = []
    for grup, s in _gruplar(sonuc):
        for aday, g in s.groupby("aday", sort=False):
            satirlar.append({"aday": aday, "grup": grup, "kare": g.frame_id.nunique(),
                             "top1_%": 100 * g.top1.mean(), "top2_%": 100 * g.top2.mean(),
                             "memnuniyet_%": g.memnuniyet.mean(), "kayip_oy": g.kayip_oy.mean(),
                             "yuzde_hatasi": g.yuzde_hatasi.mean()})
    return pd.DataFrame(satirlar).round(1)


def bosluk_kapatma(sonuc, model_adlari):
    """Boşluk kapatma oranı.

    top1, memnuniyet, kayıp oy:
        (model − en iyi rakip) / (insan tavanı − en iyi rakip) × 100
        %0 = en iyi rakip kadar, %100 = insan tavanına ulaştı.
    yüzde hatası:
        İnsan grupları küçük ve gürültülü olduğu için burada güvenilir bir tavan yok.
        Bunun yerine "rakibe göre hata ne kadar azaldı": (1 − model/rakip) × 100.
    """
    rakip_adlari = [a for a in sonuc.aday.unique() if a not in model_adlari + [INSAN]]
    satirlar = []
    for grup, s in _gruplar(sonuc):
        ort = s.groupby("aday")[["top1", "memnuniyet", "kayip_oy", "yuzde_hatasi"]].mean()
        ort["top1"] *= 100
        for olcut in ["top1", "memnuniyet", "kayip_oy", "yuzde_hatasi"]:
            yon = OLCUT_YON[olcut]
            r = ort.loc[rakip_adlari, olcut].dropna()
            en_iyi = (r * yon).idxmax()
            rakip = r[en_iyi]
            for m in model_adlari:
                mv = ort.loc[m, olcut]
                if olcut == "yuzde_hatasi":
                    tavan, oran = np.nan, 100 * (1 - mv / rakip)
                else:
                    tavan = ort.loc[INSAN, olcut]
                    payda = (tavan - rakip) * yon
                    oran = 100 * (mv - rakip) * yon / payda if payda > 0 else np.nan
                satirlar.append({"model": m, "grup": grup, "ölçüt": olcut, "en_iyi_rakip": en_iyi,
                                 "rakip": round(rakip, 1), "model_deger": round(mv, 1),
                                 "tavan": round(tavan, 1) if tavan == tavan else np.nan,
                                 "kapatma_%": round(oran, 1)})
    return pd.DataFrame(satirlar)


def anlamlilik(sonuc, model_ad):
    """Model ile her ölçütün EN GÜÇLÜ rakibi arasında, sekans bazında eşleştirilmiş Wilcoxon testi."""
    rakip_sonuc = sonuc[~sonuc.aday.isin([M.ad for M in MODELLER] + [INSAN])]
    satirlar = []
    for olcut in ["top1", "memnuniyet", "kayip_oy", "yuzde_hatasi"]:
        yon = OLCUT_YON[olcut]
        ort = (rakip_sonuc.groupby("aday")[olcut].mean() * yon).dropna()
        en_guclu = ort.idxmax()
        seq = lambda a: sonuc[sonuc.aday == a].groupby("seq_id")[olcut].mean()  # noqa: E731
        m, r = seq(model_ad), seq(en_guclu)
        fark = (m - r.loc[m.index])
        p = wilcoxon(fark).pvalue if (fark != 0).any() else 1.0
        k = 100 if olcut == "top1" else 1
        satirlar.append({"model": model_ad, "ölçüt": olcut, "en güçlü rakip": en_guclu,
                         "model_değer": round(m.mean() * k, 1), "rakip_değer": round(r.mean() * k, 1),
                         "p_değeri": "<0.0001" if p < 1e-4 else f"{p:.4f}",
                         "sonuç": ("model anlamlı biçimde iyi" if fark.mean() * yon > 0 else "model anlamlı biçimde kötü")
                         if p < 0.05 else "anlamlı fark yok"})
    return pd.DataFrame(satirlar)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oylar", default="veri/sentetik_oylar.csv")
    ap.add_argument("--metrikler", default="veri/sentetik_metrikler.csv")
    ap.add_argument("--kat", type=int, default=5)
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--cikti", type=Path, default=Path("sonuclar"))
    a = ap.parse_args()
    a.cikti.mkdir(exist_ok=True)

    oy, yontemler = oylari_oku(a.oylar)
    ham = pd.read_csv(a.oylar)
    metrik = pd.read_csv(a.metrikler)
    print(f"{len(oy)} kare, {oy.seq_id.nunique()} sekans, {int(oy.toplam_oy.sum())} oy, yöntemler: {yontemler}")

    # --- 2-4: katlar boyunca adayları değerlendir
    parcalar, model_adlari = [], [M.ad for M in MODELLER]
    for kat, egitim, test in sekans_bazli_katlar(oy, a.kat, a.tohum):
        for ad, tahminler in adaylari_calistir(egitim, test, metrik, yontemler).items():
            for t in tahminler:  # rastgele için birden fazla tahmin → hepsi eklenir, ortalamada birleşir
                s = degerlendir(test, yontemler, t)
                if ad.startswith(DAGILIM_YOK):
                    s["yuzde_hatasi"] = np.nan
                s["aday"], s["kat"] = ad, kat
                s["seq_id"] = test.seq_id.to_numpy()
                if "sahne" in test:
                    s["sahne"] = test.sahne.to_numpy()
                parcalar.append(s)
        print(f"  kat {kat}: {len(egitim)} eğitim / {len(test)} test karesi tamam")

    # --- 5: insan tutarlılığı (tavan)
    print("  insan tutarlılığı hesaplanıyor...")
    tut = tutarlilik_tablosu(ham, yontemler, oy)
    tut["aday"], tut["seq_id"] = INSAN, oy.seq_id.to_numpy()
    if "sahne" in oy:
        tut["sahne"] = oy.sahne.to_numpy()
    sonuc = pd.concat(parcalar + [tut], ignore_index=True)

    # --- 6: raporlar
    ozet = ozet_tablosu(sonuc)
    bosluk = bosluk_kapatma(sonuc, model_adlari)
    testler = pd.concat([anlamlilik(sonuc, m) for m in model_adlari], ignore_index=True)
    sonuc.to_csv(a.cikti / "kare_sonuclari.csv", index=False)
    ozet.to_csv(a.cikti / "ozet.csv", index=False)
    bosluk.to_csv(a.cikti / "bosluk_kapatma.csv", index=False)
    testler.to_csv(a.cikti / "anlamlilik.csv", index=False)
    grafikler = hepsini_ciz(sonuc, bosluk, model_adlari, yontemler, a.cikti / "grafikler")

    pd.set_option("display.width", 220)
    print("\n=== ÖZET (tüm kareler) ===")
    print(ozet[ozet.grup == "tümü"].drop(columns="grup").to_string(index=False))
    print("\n=== NET ve YAKIN kareler ===")
    print(ozet[ozet.grup != "tümü"].sort_values(["grup", "aday"]).to_string(index=False))
    print("\n=== BOŞLUK KAPATMA (tüm kareler) ===")
    print("  top1/memnuniyet/kayıp oy: %0 = en iyi rakip, %100 = insan tavanı")
    print("  yüzde hatası: en iyi rakibe göre hatanın yüzde kaç azaldığı")
    print(bosluk[bosluk.grup == "tümü"].drop(columns="grup").to_string(index=False))
    print("\n=== Modeller, her ölçütün en güçlü rakibine karşı (sekans bazlı Wilcoxon) ===")
    print(testler.to_string(index=False))
    if "sahne" in sonuc:
        print("\n=== Sahneye göre memnuniyet % ===")
        sec = model_adlari + ["Hep en popüler", "Metriğe göre (entropi)", INSAN]
        kir = sonuc[sonuc.aday.isin(sec)].pivot_table(index="sahne", columns="aday", values="memnuniyet")
        print(kir[sec].round(1).to_string())
    print(f"\nGrafikler ({len(grafikler)}): {', '.join(grafikler)}")
    print(f"Dosyalar: {a.cikti.resolve()}")


if __name__ == "__main__":
    main()
