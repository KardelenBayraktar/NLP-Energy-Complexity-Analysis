# transformer-cost-analysis (CSE303)

Experimental analysis of time, memory, energy and performance of Transformer models for sentiment classification.

## Kolay yol (Windows)

Python 3.11, 3.12 veya 3.13 kurulu olsun. Önce `1_kur_ve_dene.bat`, sonra `2_tam_deney.bat` dosyasına çift tıkla.

## Elle kurulum (Windows)

```
python -m venv venv
venv\Scripts\activate
```

1. https://pytorch.org/get-started/locally/ sayfasından Windows + Pip + CUDA seç,
   verdiği `pip3 install torch ...` komutunu çalıştır.
2. `pip install -r requirements.txt`

## Çalıştırma

```
python run_experiments.py --check     # "gpu" alanında kartın adı görünmeli
python run_experiments.py --quick     # deneme; ilk seferde veri ve modeller iner
python run_experiments.py             # tam deney: 140 koşum
python analyze.py results\<klasör adı>
```

- Yarıda kesilirse aynı komutu tekrar yaz, kaldığı yerden devam eder.
- `CUDA out of memory` alırsan `--batch-size 8` ile baştan başlat. Dört model de aynı
  ayarla koşmalı; farklı ayarlar ayrı klasöre yazılır.
- Deney sırasında bilgisayarı başka işte kullanma, prize takılı olsun, uyku modunu kapat.

## Deney tasarımı (makalenin Methodology bölümü için)

- Modeller: distilbert-base-uncased, bert-base-uncased, roberta-base, albert-base-v2
- Boyut deneyi: 1000, 5000, 10000, 25000 eğitim örneği, 256 token
- Uzunluk deneyi: 64, 128, 256, 512 token, 5000 eğitim örneği
- Alt kümeler dengeli ve iç içe (veri seed'i 42); test: resmî IMDB test kümesinden sabit 5000 örnek
- Çapraz alan testi: 256 tokenlık modeller 5000 Yelp yorumunda da değerlendirilir
- 5 tekrar (eğitim seed'i 0-4), 2 epoch, batch 16, AdamW lr 2e-5, fp16
- Her girdi hedef uzunluğa kadar doldurulur (padding), maliyet bu sabit uzunluğa aittir
- Tokenizasyon ve model yükleme süre ve enerji ölçümüne dahil değil
- Hub GPU çekirdekleri kapalı (USE_HUB_KERNELS=NO); tüm modeller standart PyTorch ile çalışır

## Ölçümlerin sınırları (makalede belirt)

- Windows'ta CodeCarbon CPU gücünü çoğu zaman tahmin eder, doğrudan ölçmez.
  `gpu_energy_nvml_j` sütunu GPU gücünün ayrıca örneklenmiş halidir.
- Birkaç saniyelik aşamalarda enerji ölçümünün belirsizliği yüksektir.
- Peak RAM, sürecin toplam belleğidir (kütüphaneler ve yüklenmiş veri dahil).
- Peak VRAM, PyTorch'un tensörlere ayırdığı en yüksek bellektir.
