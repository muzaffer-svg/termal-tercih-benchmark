"""Adım 3 denemesi: örnek model ile rakipleri aynı ölçütlerle karşılaştırır.

UYARI: Örnekte sadece 4 kare var, bu yüzden eğitim ve test AYNI kareler.
Bu, rakiplere haksız avantaj sağlar (test oylarını görmüş olurlar).
Doğru ayrımı Adım 5'te sekans bazlı bölme ile yapacağız.
"""
import pandas as pd

import rakipler as R
from metrikler import degerlendir
from veri import oylari_oku

oy, yontemler = oylari_oku("veri/ornek_oylar.csv")
metrik = pd.read_csv("veri/ornek_metrikler.csv")
egitim, test = oy, oy  # sadece bu örnek için!

adaylar = {
    "Rastgele": R.rastgele(test, yontemler),
    "Hep en popüler": R.en_populer(egitim, test, yontemler),
    "Ortalama dağılım": R.ortalama_dagilim(egitim, test, yontemler),
    "Metriğe göre (entropi)": R.metrige_gore(metrik, test, yontemler, "entropy"),
    "Örnek model": pd.read_csv("veri/ornek_tahmin.csv"),
}

satirlar = []
for ad, tahmin in adaylar.items():
    s = degerlendir(test, yontemler, tahmin)
    satirlar.append({"aday": ad,
                     "seçimleri": " ".join(s.model_secimi),
                     "top1_%": 100 * s.top1.mean(), "top2_%": 100 * s.top2.mean(),
                     "memnuniyet_%": s.memnuniyet.mean(), "kayip_oy": s.kayip_oy.mean()})
print("Gerçek kazananlar:", " ".join(test.kazanan))
print(pd.DataFrame(satirlar).round(1).to_string(index=False))
