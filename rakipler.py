"""Adım 3: Rakipler (çıtalar).

Her rakip, modelle AYNI formatta bir tahmin tablosu üretir:
    frame_id, <yöntem1>, <yöntem2>, ...   ← her yönteme bir puan
Böylece hepsi metrikler.degerlendir() ile aynı şekilde ölçülür.

Önemli: "eğitim" gerektiren rakipler (en popüler, ortalama dağılım) SADECE eğitim
karelerine bakar, test karelerinin oylarını görmez. Yoksa haksız avantaj elde ederler.
"""
import numpy as np
import pandas as pd


def _tablo(frame_ids, yontemler, puan_matrisi):
    t = pd.DataFrame(puan_matrisi, columns=yontemler)
    t.insert(0, "frame_id", list(frame_ids))
    return t


def rastgele(test_oy, yontemler, tohum=0):
    """Her kareye rastgele puan → rastgele seçim. En dip nokta."""
    rng = np.random.default_rng(tohum)
    return _tablo(test_oy.frame_id, yontemler, rng.random((len(test_oy), len(yontemler))))


def en_populer(egitim_oy, test_oy, yontemler):
    """Eğitimde en çok KAZANAN yöntem her kareye önerilir.

    Puan = eğitimde kaç kez kazandığı → sıralama da popülerliğe göre olur.
    """
    kazanma = egitim_oy["kazanan"].value_counts().reindex(yontemler, fill_value=0)
    puan = np.tile(kazanma.to_numpy(float), (len(test_oy), 1))
    return _tablo(test_oy.frame_id, yontemler, puan)


def ortalama_dagilim(egitim_oy, test_oy, yontemler):
    """Her kare için eğitimdeki ORTALAMA oy yüzdeleri tahmin edilir.

    En popülerden farkı: kazanma sayısına değil, ortalama yüzdeye bakar.
    Hiç kazanmayan ama hep %30 alan bir yöntem burada yükselir.
    """
    ort = egitim_oy[[f"%{y}" for y in yontemler]].mean().to_numpy()
    return _tablo(test_oy.frame_id, yontemler, np.tile(ort, (len(test_oy), 1)))


def metrige_gore(metrik_tablosu, test_oy, yontemler, metrik="entropy"):
    """Bugünkü otomatik yaklaşım: seçilen metriği en yüksek olan çıktıyı öner.

    Eğitim gerektirmez; insan oylarına hiç bakmaz.
    """
    m = metrik_tablosu.set_index("frame_id").loc[test_oy.frame_id]
    puan = m[[f"{y}__{metrik}" for y in yontemler]].to_numpy()
    return _tablo(test_oy.frame_id, yontemler, puan)
