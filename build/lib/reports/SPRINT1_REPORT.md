# Sprint 1 - Baseline Model Raporu

## 📊 Genel Sonuçlar

**Test Seti Performansı:**
- **Accuracy**: 68.73%
- **Macro F1**: 69.03%
- **Macro Precision**: 70.51%
- **Macro Recall**: 68.60%

## 📈 Sınıf Bazlı Performans

| Sınıf | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| **cloudy** | 0.55 | 0.51 | 0.53 | 150 |
| **sunny** | 0.70 | 0.88 | 0.78 | 150 |
| **foggy** | 0.58 | 0.56 | 0.57 | 150 |
| **rainy** | 0.81 | 0.81 | 0.81 | 150 |
| **snowy** | 0.89 | 0.67 | 0.76 | 94 |

### Gözlemler:
- ✅ **En iyi performans**: `rainy` (F1: 0.81) ve `sunny` (F1: 0.78)
- ⚠️ **En zayıf performans**: `cloudy` (F1: 0.53) ve `foggy` (F1: 0.57)
- 📊 `snowy` sınıfında precision yüksek (0.89) ama recall düşük (0.67) - bazı snowy görselleri kaçırılıyor

## 🔍 En Çok Karışan Sınıf Çiftleri

1. **foggy → cloudy**: 37 örnek
2. **cloudy → sunny**: 32 örnek
3. **cloudy → foggy**: 28 örnek
4. **snowy → cloudy**: 15 örnek
5. **foggy → sunny**: 14 örnek
6. **rainy → foggy**: 14 örnek

### Analiz:
- **Foggy ve Cloudy** arasında yüksek karışma var (toplam 65 örnek)
- Bu iki sınıf görsel olarak benzer olabilir (bulutlu hava koşulları)
- **Cloudy** sınıfı genel olarak zayıf performans gösteriyor

## 📉 Eğitim Geçmişi

### Train Metrikleri:
- Epoch 1: Loss 1.23, Acc 51.82%
- Epoch 2: Loss 1.03, Acc 60.20%
- Epoch 3: Loss 0.93, Acc 64.41%
- Epoch 4: Loss 0.90, Acc 66.23%
- Epoch 5: Loss 0.82, Acc 69.17%

### Validation Metrikleri:
- Epoch 1: Loss 1.36, Acc 42.86%
- Epoch 2: Loss 0.91, Acc 62.91%
- Epoch 3: Loss 1.08, Acc 58.44%
- Epoch 4: Loss 0.80, Acc 69.84%
- Epoch 5: Loss 0.81, Acc 69.41%

### Gözlemler:
- ✅ Eğitim loss düzenli olarak azalıyor
- ✅ Train ve validation accuracy artıyor
- ⚠️ Epoch 3'te validation loss artışı var (overfitting riski)
- ✅ Son epoch'ta validation accuracy 69.41% (test accuracy ile uyumlu)

## 🎯 Model Konfigürasyonu

- **Model**: ResNet18 (pretrained=False)
- **Batch Size**: 32
- **Learning Rate**: 0.001
- **Optimizer**: AdamW
- **Epochs**: 5
- **Device**: MPS (Mac M3)
- **Augmentation**: Horizontal flip, random crop, color jitter

## 📁 Oluşturulan Dosyalar

- ✅ `models/best_model.pth` - En iyi model checkpoint
- ✅ `reports/test_metrics.json` - Detaylı metrikler
- ✅ `reports/confusion_matrix.png` - Confusion matrix görseli
- ✅ `reports/training_history.json` - Eğitim geçmişi
- ✅ `reports/error_analysis/` - Yanlış sınıflanan örnekler (131 örnek)

## 🔧 İyileştirme Önerileri (Sprint 2)

1. **Pretrained weights kullan**: SSL sorunu çözülürse ImageNet pretrained weights ile başla
2. **Augmentation artır**: Random rotation, RandAugment ekle
3. **Hiperparametre optimizasyonu**: Learning rate, weight decay ayarla
4. **Model değiştir**: EfficientNet-B0 veya ResNet34 dene
5. **Class imbalance**: Snowy sınıfı için weighted loss düşün
6. **Regularization**: Label smoothing, dropout ekle
7. **Epoch sayısı**: 5'ten 10'a çıkar (early stopping ile)

## ✅ Sprint 1 Tamamlandı

- [x] Baseline model eğitildi
- [x] Test setinde değerlendirme yapıldı
- [x] Metrikler kaydedildi
- [x] Confusion matrix oluşturuldu
- [x] Hata analizi yapıldı
- [x] En çok karışan sınıf çiftleri belirlendi

## 📊 Sonraki Adımlar (Sprint 2)

1. Hiperparametre taraması
2. Gelişmiş augmentation
3. Model karşılaştırması (ResNet18 vs EfficientNet-B0)
4. Regularization teknikleri
5. Performans optimizasyonu

