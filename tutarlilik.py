"""Adım 4: İnsan tutarlılığı (tavan).

Fikir: Aynı kareye oy veren iki bağımsız insan grubu (A ve B) düşün.
  A grubunun kazananını bir "tahmin" gibi kullan, B grubunun oylarıyla ölç.
  Yani: "Bir grup insan, başka bir grup insanın seçimini ne kadar iyi tahmin eder?"
Bunu çok kez tekrarlayıp ortalama alırız (bölme rastgele olduğu için).

Model insanlardan öğrendiğine göre, bu sayı modelden beklenebilecek gerçekçi üst sınırdır.
"""
import numpy as np
import pandas as pd




def kare_tutarliligi(oy_sayilari: dict, tekrar=500, tohum=0) -> dict:
    rng = np.random.default_rng(tohum)
    yontemler = list(oy_sayilari)
    sayi = np.array([oy_sayilari[y] for y in yontemler])
    n = sayi.sum()
    oran = sayi / n
    yari = n // 2

    # İki BAĞIMSIZ insan grubu: her biri, gözlenen oranlarla yari kişilik bir ankete katılıyor.
    # (Aynı oyları ikiye bölmek yanlış olur: A'da fazla olan yöntem B'de mecburen az kalır.)
    # Hız için 'tekrar' kadar denemeyi tek seferde üretiyoruz: (tekrar, yöntem) matrisleri.
    A = rng.multinomial(yari, oran, size=tekrar).astype(float)
    B = 100 * rng.multinomial(yari, oran, size=tekrar) / yari
    A_yuzde = 100 * A / yari                    # A grubunun oy yüzdeleri (yüzde hatası için)
    A += rng.random(A.shape) * 1e-3              # A'da eşitlik varsa rastgele biri seçilsin
    sira = np.argsort(-A, axis=1)               # A grubunun sıralaması = "tahmin"
    secim, ikinci = sira[:, 0], sira[:, 1]
    satir = np.arange(tekrar)
    b_max = B.max(axis=1)
    kazanan_mi = B == b_max[:, None]            # B'nin kazananları (eşitlik dahil)
    return {"top1": kazanan_mi[satir, secim].mean(),
            "top2": (kazanan_mi[satir, secim] | kazanan_mi[satir, ikinci]).mean(),
            "memnuniyet": B[satir, secim].mean(),
            "kayip_oy": (b_max - B[satir, secim]).mean(),
            "yuzde_hatasi": np.abs(A_yuzde - B).mean()}


def tutarlilik_tablosu(ham_oy: pd.DataFrame, yontemler: list, oy_tablosu: pd.DataFrame) -> pd.DataFrame:
    satirlar = []
    for (_, h), (_, o) in zip(ham_oy.iterrows(), oy_tablosu.iterrows()):
        s = {"frame_id": h["frame_id"], "tur": o["tur"], "kazanan": o["kazanan"]}
        s.update(kare_tutarliligi({y: int(h[y]) for y in yontemler}))
        satirlar.append(s)
    return pd.DataFrame(satirlar)


if __name__ == "__main__":
    from veri import oylari_oku

    ham = pd.read_csv("veri/ornek_oylar.csv")
    oy, yontemler = oylari_oku("veri/ornek_oylar.csv")
    t = tutarlilik_tablosu(ham, yontemler, oy)
    t["top1"] *= 100
    t["top2"] *= 100
    print("Kare bazında insan tutarlılığı (500 tekrar ortalaması):")
    print(t.round(1).to_string(index=False))
    print("\nOrtalama:", t[["top1", "top2", "memnuniyet", "kayip_oy", "yuzde_hatasi"]].mean().round(1).to_dict())
