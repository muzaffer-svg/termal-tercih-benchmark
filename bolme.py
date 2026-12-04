"""Adım 5a: Sekans bazlı k-katlı bölme.

Neden sekans bazlı? Aynı videonun ardışık kareleri neredeyse aynıdır. Kareleri rastgele
bölersek, model testteki kareyi eğitimdeki "ikiziyle" ezberlemiş olur ve sonuç şişer.
Bu yüzden bir sekansın BÜTÜN kareleri ya eğitimde ya testte olur.

k-katlı: Sekanslar k gruba ayrılır. Her turda bir grup test, kalanlar eğitim olur.
Sonunda her kare tam bir kez test edilmiş olur → bütün veriyi test için kullanırız.
"""
import numpy as np


def sekans_bazli_katlar(oy_tablosu, k=5, tohum=0):
    sekanslar = np.array(sorted(oy_tablosu["seq_id"].unique()))
    rng = np.random.default_rng(tohum)
    rng.shuffle(sekanslar)
    for kat_no, test_seq in enumerate(np.array_split(sekanslar, k)):
        test_mi = oy_tablosu["seq_id"].isin(test_seq)
        egitim, test = oy_tablosu[~test_mi], oy_tablosu[test_mi]
        # Güvenlik kontrolü: hiçbir sekans iki tarafta birden olmamalı
        assert not set(egitim.seq_id) & set(test.seq_id), "Sekans sızıntısı!"
        yield kat_no, egitim.reset_index(drop=True), test.reset_index(drop=True)


if __name__ == "__main__":
    from veri import oylari_oku

    oy, _ = oylari_oku("veri/sentetik_oylar.csv")
    for kat, eg, te in sekans_bazli_katlar(oy):
        print(f"Kat {kat}: eğitim {len(eg)} kare / {eg.seq_id.nunique()} sekans   "
              f"test {len(te)} kare / {te.seq_id.nunique()} sekans")
