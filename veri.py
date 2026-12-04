"""Adım 1: Anket oylarını okuyup her kare için yüzde, kazanan ve fark hesaplar.

Girdi CSV formatı (her satır bir kare):
    frame_id, seq_id, <yöntem1>, <yöntem2>, ...    ← hücrelerde OY SAYISI
"""
import numpy as np
import pandas as pd

YAKIN_ESIGI = 10  # kazanan ile ikinci arasındaki fark bu kadar puandan azsa "yakın" kare


def oylari_oku(yol):
    df = pd.read_csv(yol)
    # Yöntem sütunları = sayısal sütunlar. Diğer metin sütunları (ör. "sahne") bilgi olarak taşınır.
    yontemler = [c for c in df.columns
                 if c not in ("frame_id", "seq_id") and pd.api.types.is_numeric_dtype(df[c])]
    ek_bilgi = [c for c in df.columns if c not in yontemler and c not in ("frame_id", "seq_id")]

    oylar = df[yontemler]
    toplam = oylar.sum(axis=1)
    yuzde = oylar.div(toplam, axis=0) * 100

    # Her satırda yüzdeleri büyükten küçüğe sırala → 1. ve 2. sıradaki değerler
    sirali = np.sort(yuzde.to_numpy(), axis=1)[:, ::-1]
    birinci, ikinci = sirali[:, 0], sirali[:, 1]

    sonuc = df[["frame_id", "seq_id"] + ek_bilgi].copy()
    sonuc["toplam_oy"] = toplam
    for y in yontemler:
        sonuc[f"%{y}"] = yuzde[y].round(1)
    sonuc["kazanan"] = yuzde.idxmax(axis=1)
    sonuc["kazanan_%"] = birinci.round(1)
    sonuc["fark"] = (birinci - ikinci).round(1)
    sonuc["tur"] = sonuc["fark"].apply(lambda f: "yakın" if f < YAKIN_ESIGI else "net")
    sonuc["berabere"] = sonuc["fark"] == 0  # birden fazla kazanan var
    return sonuc, yontemler


if __name__ == "__main__":
    tablo, yontemler = oylari_oku("veri/ornek_oylar.csv")
    print("Yöntemler:", yontemler)
    print(tablo.to_string(index=False))
