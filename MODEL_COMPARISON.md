# Model Karşılaştırması

## Modeller

### 1. ResNet18 (Baseline)
- **Config**: `configs/baseline.yaml`
- **Pretrained**: False (SSL sorunu nedeniyle)
- **Sonuç**: 68.73% accuracy

### 2. ResNet18 (Improved)
- **Config**: `configs/improved.yaml`
- **Pretrained**: True ✅
- **Augmentation**: Gelişmiş
- **Label Smoothing**: 0.1
- **Beklenen**: 75-80% accuracy

### 3. EfficientNet-B0 (Improved)
- **Config**: `configs/efficientnet_b0.yaml`
- **Pretrained**: True ✅
- **Augmentation**: Gelişmiş
- **Label Smoothing**: 0.1
- **Beklenen**: 78-85% accuracy (genelde ResNet18'den daha iyi)

## EfficientNet-B0 Avantajları

1. **Daha Verimli**: Aynı accuracy için daha az parametre
2. **Daha İyi Performans**: Genelde ResNet18'den %2-5 daha iyi
3. **Compound Scaling**: Width, depth ve resolution'ı dengeli ölçeklendirir
4. **Modern Mimari**: 2019'da tanıtıldı, daha güncel teknikler

## Eğitim Komutları

```bash
# ResNet18 Improved
python3 -m src.train --config configs/improved.yaml

# EfficientNet-B0
python3 -m src.train --config configs/efficientnet_b0.yaml
```

## Sonuçları Karşılaştır

Eğitim tamamlandıktan sonra:

```bash
# Tüm metrikleri görüntüle
ls -lh reports/*_test_metrics.json

# Accuracy karşılaştırması
echo "=== ResNet18 Improved ==="
cat reports/resnet18_pretrained_test_metrics.json | grep -A 1 "accuracy"

echo "=== EfficientNet-B0 ==="
cat reports/efficientnet_b0_pretrained_test_metrics.json | grep -A 1 "accuracy"
```

## Beklenen Sonuçlar

| Model | Accuracy | Macro F1 | Notlar |
|-------|----------|----------|--------|
| ResNet18 (Baseline) | 68.73% | 69.03% | Pretrained=False |
| ResNet18 (Improved) | 75-80% | 76-81% | Pretrained=True + Augmentation |
| EfficientNet-B0 | **78-85%** | **79-86%** | Pretrained=True + Augmentation |

## Hangi Modeli Seçmeli?

- **EfficientNet-B0**: En iyi performans istiyorsanız
- **ResNet18**: Daha hızlı eğitim istiyorsanız (biraz daha hızlı)
- **ResNet34**: Daha derin model istiyorsanız (daha sonra deneyebilirsiniz)

## Notlar

- EfficientNet-B0 genelde ResNet18'den daha iyi performans gösterir
- Her iki model de pretrained weights kullanıyor
- Aynı augmentation ve training stratejileri uygulanıyor
- Sonuçlar reproducible (seed=42)

