# Sorun Giderme Rehberi

## Web Arayüzü Yanlış Tahmin Yapıyor

### ✅ Düzeltilen Sorunlar

1. **Class Names Hardcoded**: 
   - Sorun: `class_names` sabit kodlanmıştı
   - Çözüm: Artık config'den dinamik olarak yükleniyor

2. **Model Yükleme**:
   - Sorun: Class names config'den alınmıyordu
   - Çözüm: `load_model()` fonksiyonu güncellendi

### 🔍 Kontrol Listesi

Eğer hala yanlış tahmin yapıyorsa:

1. **Model Dosyasını Kontrol Et**
   ```bash
   ls -lh models/best_efficientnet_b0_pretrained.pth
   ```

2. **Config'i Kontrol Et**
   ```bash
   python3 -c "
   import torch
   checkpoint = torch.load('models/best_efficientnet_b0_pretrained.pth', map_location='cpu', weights_only=False)
   print('Classes:', checkpoint['config']['data']['classes'])
   "
   ```

3. **Preprocessing'i Test Et**
   - Görsel formatı doğru mu? (RGB)
   - Resize doğru mu? (224x224)
   - Normalization değerleri doğru mu?

4. **Model Performansını Kontrol Et**
   - Test setinde accuracy: 86.31%
   - Bazı görseller yanlış tahmin edilebilir (normal)

### 🧪 Test Etme

```bash
# Inference script ile test et
python3 -m src.infer --image path/to/test_image.jpg --checkpoint models/best_efficientnet_b0_pretrained.pth

# Web arayüzünde test et
# http://localhost:7860
```

### ⚠️ Olası Sorunlar

1. **Görsel Formatı**
   - RGBA yerine RGB kullanılmalı
   - Transparency (alpha channel) sorun yaratabilir

2. **Görsel Boyutu**
   - Çok küçük görseller sorun yaratabilir
   - Çok büyük görseller otomatik resize edilir

3. **Model Eğitimi**
   - Model %86.31 accuracy ile eğitildi
   - %13.69 görsel yanlış tahmin edilebilir (normal)

4. **Preprocessing Farkları**
   - Eğitim sırasında augmentation kullanıldı
   - Inference'da augmentation yok (doğru)

### 🔧 Debug Modu

Web arayüzünde debug bilgileri console'da görünecek:
- Prediction index
- Confidence score
- Tüm sınıfların olasılıkları

### 📊 Beklenen Performans

- **Accuracy**: 86.31%
- **En İyi Sınıflar**: Rainy (93%), Snowy (92%)
- **En Zayıf Sınıflar**: Cloudy (79%), Foggy (83%)

### 💡 İyileştirme Önerileri

1. **Daha Fazla Eğitim**: Epoch sayısını artır
2. **Data Augmentation**: Daha fazla augmentation
3. **Model Ensemble**: Birden fazla model birleştir
4. **Fine-tuning**: Belirli sınıflar için fine-tuning

### 🆘 Hala Sorun Varsa

1. Terminal'de hata mesajlarını kontrol et
2. Model dosyasının doğru yüklendiğini kontrol et
3. Görsel formatını kontrol et
4. Test setindeki bir görseli deneyin (bilinen sonuç)

