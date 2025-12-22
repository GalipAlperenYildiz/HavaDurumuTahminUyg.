# Performans İyileştirme Stratejileri

## 📊 Mevcut Durum
- **Accuracy**: 68.73%
- **Macro F1**: 69.03%
- **En zayıf sınıflar**: cloudy (F1: 0.53), foggy (F1: 0.57)

## 🎯 İyileştirme Stratejileri

### 1. Pretrained Weights Kullanımı ⭐ (En Önemli)
**Beklenen iyileşme**: +5-10% accuracy

**Sorun**: SSL sertifika hatası
**Çözüm**: 
```bash
# Manuel indirme scripti çalıştır
python3 -m src.download_weights

# Veya config'de pretrained: true yap (SSL çözülürse)
```

**Neden önemli**: ImageNet'te önceden eğitilmiş ağırlıklar, görsel özellik çıkarımını çok iyileştirir.

### 2. Gelişmiş Augmentation
**Beklenen iyileşme**: +2-5% accuracy

**Uygulanan**:
- ✅ Random rotation (15 derece)
- ✅ RandAugment / TrivialAugment
- ✅ Artırılmış color jitter

**Neden önemli**: Model daha genelleştirilebilir hale gelir, overfitting azalır.

### 3. Hiperparametre Optimizasyonu
**Beklenen iyileşme**: +2-4% accuracy

**Değişiklikler**:
- Learning rate: 0.001 → 0.0003 (daha yavaş, daha iyi convergence)
- Epochs: 5 → 15 (daha fazla eğitim)
- Early stopping patience: 5 → 7

**Test edilecek**:
- Learning rates: [0.0001, 0.0003, 0.001]
- Weight decay: [0.001, 0.01, 0.1]

### 4. Label Smoothing
**Beklenen iyileşme**: +1-3% accuracy

**Uygulandı**: 0.1 label smoothing
**Neden önemli**: Model daha güvenilir tahminler yapar, overfitting azalır.

### 5. Model Değişikliği
**Beklenen iyileşme**: +3-7% accuracy

**Seçenekler**:
- EfficientNet-B0: Daha verimli, genelde daha iyi performans
- ResNet34: Daha derin, daha fazla parametre

### 6. Class Imbalance Düzeltme
**Sorun**: Snowy sınıfı daha az örnek (94 vs 150)
**Çözüm**: Weighted loss kullan

### 7. Ensemble Yöntemleri
**Beklenen iyileşme**: +2-5% accuracy

Birden fazla modeli birleştir (ileride)

## 📈 Uygulama Sırası

### Aşama 1: Hızlı İyileştirmeler (Şimdi)
1. ✅ Gelişmiş augmentation eklendi
2. ✅ Label smoothing eklendi
3. ✅ Epoch sayısı artırıldı
4. ✅ Learning rate optimize edildi

### Aşama 2: Pretrained Weights (Öncelikli)
1. SSL sorunu çöz
2. Pretrained=True ile eğit
3. Beklenen: +5-10% accuracy

### Aşama 3: Model Karşılaştırması
1. EfficientNet-B0 dene
2. ResNet34 dene
3. En iyisini seç

### Aşama 4: Fine-tuning
1. Hiperparametre grid search
2. Weighted loss (class imbalance için)
3. Learning rate scheduling iyileştir

## 🚀 Hızlı Başlangıç

```bash
# İyileştirilmiş config ile eğit
python3 -m src.train --config configs/improved.yaml

# Sonuçları karşılaştır
# Baseline: 68.73% accuracy
# Improved: Beklenen 72-75% accuracy
```

## 📊 Beklenen Sonuçlar

| Strateji | Beklenen İyileşme | Toplam Accuracy |
|----------|-------------------|-----------------|
| Baseline | - | 68.73% |
| + Augmentation | +2-3% | ~71% |
| + Label Smoothing | +1-2% | ~72% |
| + Pretrained | +5-8% | ~77-80% |
| + EfficientNet-B0 | +3-5% | ~80-85% |
| + Fine-tuning | +2-3% | ~82-88% |

## ⚠️ Notlar

- Her iyileştirme ayrı ayrı test edilmeli
- Overfitting'e dikkat (validation loss artarsa dur)
- Eğitim süresi artacak (15 epoch)
- En önemli: Pretrained weights kullanımı

