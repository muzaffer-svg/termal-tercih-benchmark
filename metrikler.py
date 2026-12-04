"""Adım 2: Modelin tahminini gerçek oylarla karşılaştıran ölçütler.

Modelin tahmini: her kare için her yönteme bir PUAN (olasılık da olabilir).
Puanı en yüksek yöntem = modelin seçimi; puan sırası = modelin sıralaması.
"""
import numpy as np
import pandas as pd

from veri import oylari_oku


def kazananlar(yuzdeler: dict) -> set:
    """En yüksek yüzdeyi alan yöntem(ler). Eşitlikte hepsi kazanan sayılır."""
    en_yuksek = max(yuzdeler.values())
    return {y for y, p in yuzdeler.items() if p == en_yuksek}


def puanlari_yuzdeye_cevir(puanlar: dict) -> dict:
    """Modelin puanlarını toplamı 100 olan bir dağılıma çevirir.

    Lojistik regresyon zaten olasılık verir (toplam 1). Regresyon gibi modeller ise
    negatif değer veya toplamı 1 olmayan puanlar üretebilir: negatifler 0'a çekilip
    toplam 100'e ölçeklenir.
    """
    p = {y: max(float(v), 0.0) for y, v in puanlar.items()}
    toplam = sum(p.values())
    if toplam <= 0:
        return {y: 100 / len(p) for y in p}
    return {y: 100 * v / toplam for y, v in p.items()}


def kare_olcutleri(yuzdeler: dict, puanlar: dict) -> dict:
    """Tek bir kare için ölçütler."""
    sira = sorted(puanlar, key=puanlar.get, reverse=True)  # modelin sıralaması
    secim = sira[0]
    kaz = kazananlar(yuzdeler)
    tahmin_yuzde = puanlari_yuzdeye_cevir(puanlar)
    return {
        "model_secimi": secim,
        "top1": int(secim in kaz),
        "top2": int(any(y in kaz for y in sira[:2])),
        "memnuniyet": yuzdeler[secim],                       # seçimin oy yüzdesi
        "kayip_oy": max(yuzdeler.values()) - yuzdeler[secim],  # kazananın gerisinde kalan puan
        # Yüzde hatası: tahmin edilen ve gerçek oy yüzdeleri arasındaki ortalama mutlak fark (puan)
        "yuzde_hatasi": float(np.mean([abs(tahmin_yuzde[y] - yuzdeler[y]) for y in yuzdeler])),
        **{f"tahmin_%{y}": tahmin_yuzde[y] for y in yuzdeler},
    }


def degerlendir(oy_tablosu: pd.DataFrame, yontemler: list, tahmin: pd.DataFrame) -> pd.DataFrame:
    """Bütün kareler için ölçütleri hesaplar (kare başına bir satır)."""
    tahmin = tahmin.set_index("frame_id")
    satirlar = []
    for _, r in oy_tablosu.iterrows():
        yuzdeler = {y: r[f"%{y}"] for y in yontemler}
        puanlar = tahmin.loc[r["frame_id"], yontemler].to_dict()
        s = {"frame_id": r["frame_id"], "tur": r["tur"], "kazanan": r["kazanan"]}
        s.update(kare_olcutleri(yuzdeler, puanlar))
        s.update({f"gercek_%{y}": yuzdeler[y] for y in yontemler})
        satirlar.append(s)
    return pd.DataFrame(satirlar)


def ozet(kare_sonuclari: pd.DataFrame) -> pd.DataFrame:
    """Ortalamalar: tüm kareler, net kareler, yakın kareler."""
    gruplar = {"tümü": kare_sonuclari,
               "net": kare_sonuclari[kare_sonuclari.tur == "net"],
               "yakın": kare_sonuclari[kare_sonuclari.tur == "yakın"]}
    satirlar = []
    for ad, g in gruplar.items():
        if len(g) == 0:
            continue
        satirlar.append({"grup": ad, "kare": len(g),
                         "top1_%": 100 * g.top1.mean(), "top2_%": 100 * g.top2.mean(),
                         "memnuniyet_%": g.memnuniyet.mean(), "kayip_oy": g.kayip_oy.mean(),
                         "yuzde_hatasi": g.yuzde_hatasi.mean()})
    return pd.DataFrame(satirlar).round(1)


if __name__ == "__main__":
    oy, yontemler = oylari_oku("veri/ornek_oylar.csv")
    tahmin = pd.read_csv("veri/ornek_tahmin.csv")
    sonuc = degerlendir(oy, yontemler, tahmin)
    print("Kare bazında:\n", sonuc.to_string(index=False))
    print("\nÖzet:\n", ozet(sonuc).to_string(index=False))
