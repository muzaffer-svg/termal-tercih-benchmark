"""Benchmark'ı denemek için YER TUTUCU model.

Bu, asıl modeliniz değil. Benchmark'ın bir modeli nasıl ölçtüğünü göstermek için var.
Kendi modelinizi yazarken aynı iki fonksiyonu sağlamanız yeterli:
    fit(egitim_oy, metrik_tablosu, yontemler)  → modeli eğitir
    tahmin(test_oy)                            → frame_id + yöntem başına puan tablosu

Bu örnek: lojistik regresyon, YUMUŞAK ETİKET ile.
  Girdi: 5 yöntemin bütün çıktı metrikleri (tek satırda, standartlaştırılmış)
  Hedef: oy yüzdeleri. Her kare 5 kez kopyalanır (her yöntem için bir kopya),
         kopyanın ağırlığı = o yöntemin oy oranı. Böylece model sadece kazananı değil,
         bütün dağılımı öğrenir.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


class OrnekModel:
    ad = "Örnek model (lojistik regresyon, yumuşak etiket)"

    def fit(self, egitim_oy, metrik_tablosu, yontemler):
        self.yontemler = yontemler
        self.metrik = metrik_tablosu.set_index("frame_id")
        self.sutunlar = [c for c in self.metrik.columns if c.split("__")[0] in yontemler]

        X = self.metrik.loc[egitim_oy.frame_id, self.sutunlar].to_numpy()
        self.olcek = StandardScaler().fit(X)
        X = self.olcek.transform(X)

        oran = egitim_oy[[f"%{y}" for y in yontemler]].to_numpy() / 100   # (kare, yöntem)
        M = len(yontemler)
        X_kopya = np.repeat(X, M, axis=0)                  # her kare M kez
        y_kopya = np.tile(np.arange(M), len(X))            # 0,1,2,3,4,0,1,2,...
        agirlik = oran.reshape(-1)                         # her kopyanın ağırlığı = oy oranı
        secili = agirlik > 0
        self.model = LogisticRegression(C=0.5, max_iter=2000)
        self.model.fit(X_kopya[secili], y_kopya[secili], sample_weight=agirlik[secili])
        return self

    def tahmin(self, test_oy):
        X = self.olcek.transform(self.metrik.loc[test_oy.frame_id, self.sutunlar].to_numpy())
        olas = np.zeros((len(X), len(self.yontemler)))
        olas[:, self.model.classes_] = self.model.predict_proba(X)
        t = pd.DataFrame(olas, columns=self.yontemler)
        t.insert(0, "frame_id", test_oy.frame_id.to_numpy())
        return t


class RegresyonModeli:
    """İkinci YER TUTUCU model: (doğrusal) regresyon ile her yöntemin oy yüzdesini ayrı ayrı tahmin eder.

    Lojistik regresyondan farkı: çıktılar bir olasılık dağılımı değil, 5 ayrı sayıdır.
    (Hedefler her karede toplam 100 olduğu için doğrusal regresyonun tahminlerinin toplamı da
    100 çıkar; ama tek tek yüzdeler NEGATİF olabilir — sentetik veride tahminlerin ~%5'i.)
    Benchmark bunları değerlendirirken negatifleri 0'a çeker ve toplamı 100'e ölçekler
    (metrikler.puanlari_yuzdeye_cevir).
    Ridge = düzenlileştirilmiş doğrusal regresyon (aşırı öğrenmeyi azaltır).
    """
    ad = "Örnek model 2 (regresyon)"

    def fit(self, egitim_oy, metrik_tablosu, yontemler):
        from sklearn.linear_model import Ridge

        self.yontemler = yontemler
        self.metrik = metrik_tablosu.set_index("frame_id")
        self.sutunlar = [c for c in self.metrik.columns if c.split("__")[0] in yontemler]
        X = self.metrik.loc[egitim_oy.frame_id, self.sutunlar].to_numpy()
        self.olcek = StandardScaler().fit(X)
        Y = egitim_oy[[f"%{y}" for y in yontemler]].to_numpy()   # hedef: 5 yüzde birden
        self.model = Ridge(alpha=10.0).fit(self.olcek.transform(X), Y)
        return self

    def tahmin(self, test_oy):
        X = self.olcek.transform(self.metrik.loc[test_oy.frame_id, self.sutunlar].to_numpy())
        t = pd.DataFrame(self.model.predict(X), columns=self.yontemler)
        t.insert(0, "frame_id", test_oy.frame_id.to_numpy())
        return t
