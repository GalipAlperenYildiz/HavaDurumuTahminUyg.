# Sprint Planı - Weather Classification Project

Bu dokümantasyon, FWID (5 sınıf) hava durumu sınıflandırma projesinin sprint bazlı geliştirme planını içerir.

## Sprint 0 — Hazırlık ve Proje İskeleti ✅ TAMAMLANDI

**Amaç:** Ortam ve repo hazır, veri doğrulandı, baseline koşmaya hazır.

**Tamamlanan Görevler:**
- ✅ Repo yapısı oluşturuldu (`src/`, `configs/`, `models/`, `reports/`, `data/`)
- ✅ Python ortam kurulumu (`requirements.txt`)
- ✅ PyTorch + torchvision (Mac M3 için MPS destekli)
- ✅ Veri doğrulama scripti (`src/data_utils.py`)
- ✅ Stratified train/val/test split (70/15/15)
- ✅ Baseline train scripti (`src/train.py`)
- ✅ Inference scripti (`src/infer.py`)
- ✅ Metrik sistemi (`src/metrics.py`)
- ✅ README ve dokümantasyon

**Definition of Done:**
- ✅ `python3 -m src.train --config configs/baseline.yaml` çalışıyor
- ✅ Veri split'i sabitlenmiş (seed=42 + split dosyası)
- ✅ README'de kurulum + çalıştırma var

---

## Sprint 1 — Baseline Model ve İlk Metrikler (2 hafta)

**Amaç:** Hızlı, güvenilir bir baseline kur; metrik altyapısı otursun.

**Yapılacaklar:**
- [ ] Baseline model eğitimi (ResNet18 / EfficientNet-B0)
- [ ] Input pipeline testi (resize 224×224, augmentation)
- [ ] Eğitim döngüsü çalıştırma
- [ ] Değerlendirme metrikleri:
  - [ ] Accuracy
  - [ ] Macro F1
  - [ ] Confusion matrix
  - [ ] Class bazlı precision/recall
- [ ] Hata analizi:
  - [ ] Yanlış sınıflanan örnekleri kaydet (50 örnek)
  - [ ] En çok karışan sınıf çiftlerini belirle

**Çıktılar:**
- Baseline model checkpoint
- `reports/baseline_metrics.json` + confusion matrix görseli
- "En çok karışan sınıf çiftleri" notu

**DoD:**
- Test setinde rapor üretimi otomatik
- Tek komutla eğitim + değerlendirme

**Komutlar:**
```bash
# Eğitim
python3 -m src.train --config configs/baseline.yaml

# Hata analizi
python3 -m src.error_analysis --checkpoint models/best_model.pth
```

---

## Sprint 2 — Model İyileştirme ve Sağlamlaştırma (2 hafta)

**Amaç:** Doğruluğu artır, genelleme gücünü yükselt, eğitim kararlı olsun.

**Yapılacaklar:**
- [ ] Hiperparametre taraması (küçük grid):
  - [ ] lr (1e-4, 3e-4, 1e-3)
  - [ ] optimizer (AdamW)
  - [ ] weight decay
- [ ] Daha iyi augmentation:
  - [ ] RandomRotation (küçük açı)
  - [ ] RandAugment / TrivialAugment (kontrollü)
- [ ] Class imbalance kontrol:
  - [ ] Weighted loss gerekirse
- [ ] Regularization:
  - [ ] Label smoothing
  - [ ] Dropout (model destekliyorsa)
- [ ] Performans:
  - [ ] Mixed precision (Mac'te destek durumuna göre)
  - [ ] Dataloader iyileştirme
- [ ] Model seçimi:
  - [ ] EfficientNet-B0 vs ResNet34 karşılaştırma

**Çıktılar:**
- "Best model" + karşılaştırma tablosu
- Overfitting/underfitting grafikleri
- En iyi konfigürasyon dosyası

**DoD:**
- Baseline'a göre belirgin iyileşme (örn. +2–5 puan) veya aynı doğrulukta daha stabil/az hata
- Reproducible sonuç: aynı seed ile benzer metrik

---

## Sprint 3 — Ürünleştirme: Inference, Paketleme, Servis (2 hafta)

**Amaç:** Modeli bir geliştiricinin/ürünün kullanacağı hale getir.

**Yapılacaklar:**
- [ ] Inference script iyileştirme:
  - [ ] `infer.py --image path` → sınıf + olasılıklar ✅ (mevcut)
  - [ ] `infer.py --folder dir` → CSV çıktı ✅ (mevcut)
- [ ] Model export:
  - [ ] TorchScript
  - [ ] ONNX (mümkünse)
- [ ] Basit API (opsiyonel):
  - [ ] FastAPI: `/predict` (image upload)
- [ ] Performans ölçümü:
  - [ ] Tek görüntü latency
  - [ ] Batch inference süresi
- [ ] Hata dayanıklılığı:
  - [ ] Bozuk dosya, farklı format, çok büyük görsel durumları

**Çıktılar:**
- `dist/` veya release paketi
- Örnek kullanım + Postman/curl örnekleri
- CPU/MPS modunda çalışma dokümantasyonu

**DoD:**
- Yeni biri README ile 10 dakikada çalıştırabiliyor
- Inference çıktısı tutarlı ve loglanıyor

---

## Sprint 4 — Kalite, İzleme ve Dokümantasyon (1–2 hafta)

**Amaç:** Sürdürülebilirlik + kalite standardı.

**Yapılacaklar:**
- [ ] Testler:
  - [ ] Unit test (dataset loader, preprocess)
  - [ ] Smoke test (1 batch train, 1 inference)
- [ ] Model kartı (Model Card):
  - [ ] Amaç, sınıflar, veri seti, metrikler
  - [ ] Sınırlılıklar (sis vs bulut karışması vb.)
- [ ] Data leakage kontrolü:
  - [ ] Aynı/benzer görseller split'te tekrar ediyor mu
- [ ] Versiyonlama:
  - [ ] Model sürümü, config sürümü
- [ ] Basit monitoring önerisi (prod için):
  - [ ] Input drift, confidence dağılımı

**Çıktılar:**
- Final rapor + model card
- CI (opsiyonel) + otomatik test

**DoD:**
- Proje "handover-ready": doküman + çalışır komutlar + model dosyaları

---

## Geliştiriciye Verilecek Net Görev Listesi

1. ✅ **Sprint 0**: repo + ortam + FWID split + dry-run
2. ⏳ **Sprint 1**: baseline (ResNet18/EffNetB0) + metrik raporu + hata analizi
3. ⏳ **Sprint 2**: iyileştirme (augment, hp, AdamW, label smoothing) + en iyi model seçimi
4. ⏳ **Sprint 3**: inference script + export + (ops.) FastAPI servis
5. ⏳ **Sprint 4**: testler + model card + final rapor + sürümleme

---

## Notlar

- Dataset sınıfları: 0=cloudy, 1=sunny, 2=foggy, 3=rainy, 4=snowy
- Veri split seed=42 ile sabitlenmiştir (reproducible)
- Mac M3 için MPS otomatik kullanılır
- Baseline config: `configs/baseline.yaml`

