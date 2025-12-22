# Eğitim Durumunu Kontrol Etme Rehberi

## ⏱️ Tahmini Eğitim Süresi

Mevcut ayarlar:
- **Epoch sayısı**: 5
- **Train görselleri**: 3234 (batch size 32 = ~101 batch/epoch)
- **Val görselleri**: 693 (batch size 32 = ~22 batch/epoch)
- **Model**: ResNet18 (pretrained=False)
- **Device**: MPS (Mac M3)

**Tahmini süre**: Her epoch için yaklaşık 2-4 dakika
- **Toplam**: 5 epoch × 2-4 dakika = **10-20 dakika**

## ✅ Eğitimin Tamamlandığını Anlama Yöntemleri

### 1. Otomatik Kontrol Scripti (ÖNERİLEN)

```bash
cd weather-classification
./check_training.sh
```

Bu script şunları kontrol eder:
- ✅ Eğitim process'i çalışıyor mu?
- ✅ Model dosyası oluşturulmuş mu?
- ✅ Raporlar hazır mı?
- ✅ Test metrikleri var mı?

### 2. Manuel Kontrol Yöntemleri

#### A) Process Kontrolü
```bash
# Eğitim hala çalışıyorsa process görünür
ps aux | grep "src.train" | grep -v grep

# Eğitim tamamlandıysa hiçbir şey görünmez
```

#### B) Reports Klasörü Kontrolü
```bash
# Eğitim tamamlandığında şu dosyalar oluşur:
ls -lh reports/

# Olması gereken dosyalar:
# - test_metrics.json          (test metrikleri)
# - confusion_matrix.png        (confusion matrix görseli)
# - training_history.json       (eğitim geçmişi)
```

#### C) Model Dosyası Timestamp
```bash
# Model dosyasının son güncellenme zamanını kontrol et
ls -lh models/best_model.pth
stat -f "%Sm" models/best_model.pth  # Mac
```

#### D) Test Metrikleri Kontrolü
```bash
# Eğitim tamamlandıysa bu komut çalışır:
cat reports/test_metrics.json

# Eğer dosya yoksa eğitim henüz tamamlanmamıştır
```

## 🔍 Gerçek Zamanlı İzleme

### Sürekli Kontrol (Her 30 saniyede bir)
```bash
watch -n 30 './check_training.sh'
```

### Veya basit bir döngü:
```bash
while true; do
    clear
    echo "=== $(date) ==="
    ./check_training.sh
    sleep 30
done
```

## 📊 Eğitim Tamamlandığında Yapılacaklar

1. **Metrikleri İncele**:
   ```bash
   cat reports/test_metrics.json | python3 -m json.tool
   ```

2. **Confusion Matrix'i Görüntüle**:
   ```bash
   open reports/confusion_matrix.png  # Mac
   ```

3. **Hata Analizi Yap**:
   ```bash
   python3 -m src.error_analysis --checkpoint models/best_model.pth
   ```

4. **Inference Test Et**:
   ```bash
   python3 -m src.infer --image path/to/test_image.jpg
   ```

## ⚠️ Sorun Giderme

### Eğitim çok uzun sürüyorsa:
- Batch size'ı artırın (32 → 64)
- Epoch sayısını azaltın (5 → 3)
- num_workers'ı kontrol edin

### Process görünmüyorsa ama raporlar yoksa:
- Eğitim hata verip sonlanmış olabilir
- Terminal çıktısını kontrol edin
- Log dosyalarına bakın

### Model dosyası var ama raporlar yoksa:
- Test değerlendirmesi sırasında hata olmuş olabilir
- Script'i tekrar çalıştırın veya hataları kontrol edin

## 📝 Notlar

- Eğitim arka planda çalışıyorsa, terminal kapatılsa bile devam eder
- Process'i durdurmak için: `pkill -f "src.train"`
- Eğitimi yeniden başlatmak için: `python3 -m src.train --config configs/baseline.yaml`

