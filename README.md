# oy_benchmark — Oy yüzdeleriyle tercih modeli benchmark'ı

*AYBU Bilgisayar Mühendisliği bitirme projesi: Termal ve Düşük Görünürlüklü Görüntüler İçin Öğrenme Tabanlı Görüntü İyileştirme*

16-bit ham termal kareler 5 farklı yöntemle (linear, percentile, gamma, HE, CLAHE) 8-bit'e dönüştürülür
ve ankette insanlara gösterilir. Model, insanların hangi yöntemi seçeceğini **yalnızca görüntüye bakarak**
tahmin etmeyi öğrenir.

Bu depo, bir modelin tahminlerini **gerçek oylarla**, **basit rakiplerle** ve **insan tutarlılığıyla**
karşılaştıran değerlendirme düzeneğidir (benchmark). Gerçek anket verisi henüz toplanmadığı için
düzenek, gerçekçi bir **sentetik anketle** test edilmiştir.

## Örnek sonuçlar (sentetik veri)

> Bu sonuçlar gerçek bulgu değildir; düzeneğin doğru çalıştığını gösterir. Modeller yer tutucudur.

**Adayların karşılaştırması:** rastgele < basit rakipler < modeller < insan tutarlılığı

![Adaylar](docs/ornek_grafikler/01_adaylar.png)

**Boşluk kapatma:** model, en iyi basit rakip (%0) ile insan tutarlılığı (%100) arasında nerede?

![Boşluk kapatma](docs/ornek_grafikler/02_bosluk_kapatma.png)

**Sahne kırılımı:** basit kurallar bir sahnede iyi, diğerinde zayıf; modeller daha tutarlı

![Sahne](docs/ornek_grafikler/03_sahne.png)

Diğer grafikler (net/yakın kareler, karışıklık matrisi, seçim dağılımı, hata dağılımı, yüzde tahmini):
[`docs/ornek_grafikler/`](docs/ornek_grafikler/)

## Kurulum

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Çalıştırma (sırasıyla)

```bash
python sentetik_veri.py      # 1) Sahte anket üret: 80 sekans x 10 kare, kare başına 12–30 oy
python bolme.py              # 2) (isteğe bağlı) Sekans bazlı bölmeyi gör
python benchmark.py          # 3) Benchmark'ı çalıştır → sonuclar/ klasörü
```

Daha büyük veri: `python sentetik_veri.py --sekans 150 --kare 12 --oy_min 15 --oy_max 35`

Gerçek anket geldiğinde: `python benchmark.py --oylar veri/anket_oylar.csv --metrikler veri/anket_metrikler.csv`

## Dosyalar ve adımlar

| Adım | Dosya | Ne yapar |
|---|---|---|
| 1 | `veri.py` | Oy sayılarından yüzde, kazanan, fark ve net/yakın etiketini hesaplar |
| 2 | `metrikler.py` | Top-1, top-2, memnuniyet, kayıp oy (eşitlikte bütün kazananlar doğru sayılır) |
| 3 | `rakipler.py` | Rastgele, hep en popüler, ortalama dağılım, metriğe göre seçim |
| 4 | `tutarlilik.py` | İnsan tutarlılığı: iki bağımsız insan grubunun birbirini tahmin etmesi (tavan) |
| 5 | `bolme.py` | Sekans bazlı k-katlı bölme (aynı video hem eğitimde hem testte olamaz) |
| 5 | `benchmark.py` | Hepsini birleştirir: katlar, değerlendirme, özet, boşluk kapatma, Wilcoxon testi, sahne kırılımı |
| 6 | `grafikler.py` | 8 grafik (`sonuclar/grafikler/`) |
| — | `sentetik_veri.py` | Gerçekçi sahte anket (gizli kural + insan kararsızlığı) |
| — | `ornek_model.py` | İki YER TUTUCU model: lojistik regresyon (yumuşak etiket) ve regresyon. Kendi modellerinizle değiştirin |
| — | `adim3_karsilastir.py` | Adım 3'ün 4 karelik küçük örneği |

## Veri formatı

**Oylar** (`*_oylar.csv`), her satır bir kare:
```
frame_id,seq_id,sahne,clahe,gamma,he,linear,percentile
s000_k00,s000,bina,2,9,6,0,2
```
Yöntem sütunlarında **oy sayısı** vardır. `sahne` gibi metin sütunları isteğe bağlıdır (sadece raporda kırılım için).

**Metrikler** (`*_metrikler.csv`), her satır bir kare, her yöntem için `<yöntem>__<metrik>`:
```
frame_id,clahe__entropy,clahe__rms_contrast,...,percentile__mean_brightness
```

## Kendi modelinizi eklemek

`ornek_model.py`'deki gibi iki fonksiyonu olan bir sınıf yazın:

```python
class BenimModelim:
    ad = "Benim modelim"
    def fit(self, egitim_oy, metrik_tablosu, yontemler): ...   # eğitim
    def tahmin(self, test_oy): ...   # frame_id + yöntem başına puan tablosu döndürür
```

Sonra `benchmark.py` en üstündeki listeye ekleyin:

```python
MODELLER = [OrnekModel, RegresyonModeli, BenimModelim]
```

Benchmark listedeki her modeli aynı katlarda eğitir, aynı ölçütlerle değerlendirir ve grafiklerde yan yana gösterir.

## Ölçütler

| Ölçüt | Ne ölçer | İyi yön |
|---|---|---|
| Top-1 / Top-2 | Kazanan, modelin ilk (ilk iki) tahmininde mi | ↑ |
| Memnuniyet | Modelin seçtiği yöntemin oy yüzdesi | ↑ |
| Kayıp oy | Kazananın yüzdesi − seçimin yüzdesi | ↓ |
| Yüzde hatası | Tahmin edilen ile gerçek oy yüzdeleri arasındaki ortalama fark (puan) | ↓ |
| Boşluk kapatma | (model − en iyi rakip) / (insan tavanı − en iyi rakip). Yüzde hatası için: rakibe göre hata azalması | ↑ |

## Çıktılar (`sonuclar/`)

`ozet.csv`, `bosluk_kapatma.csv`, `anlamlilik.csv`, `kare_sonuclari.csv` ve `grafikler/` altında:
01 adaylar · 02 boşluk kapatma · 03 sahne · 04 net/yakın · 05 karışıklık matrisi · 06 seçim dağılımı · 07 kayıp oy dağılımı · 08 yüzde tahmini

## Not

Özellikler, rakipler ve ölçütler proje ilerledikçe değişebilir ve yenileri eklenebilir.
Sentetik verideki sonuçlar gerçek bulgu değildir; sadece düzeneğin doğru çalıştığını gösterir.
