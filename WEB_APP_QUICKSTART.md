# Web Arayüzü - Hızlı Başlangıç

## 🚀 3 Adımda Başlat

### 1. Gradio Yükle
```bash
pip install gradio
```

### 2. Web Arayüzünü Başlat
```bash
# Otomatik script ile
./start_web_app.sh

# Veya manuel
python3 -m src.web_app
```

### 3. Tarayıcıda Aç
Arayüz otomatik olarak açılacak: **http://localhost:7860**

## ✨ Özellikler

- 🎨 **Modern Tasarım**: Gradient renkler, emoji ikonlar
- 📊 **Görsel Grafikler**: Olasılık dağılımı bar chart
- 🖼️ **Örnek Görseller**: Her sınıf için örnekler
- ⚡ **Gerçek Zamanlı**: Otomatik tahmin
- 📱 **Responsive**: Mobil uyumlu

## 📸 Kullanım

1. **Görsel Yükle**: Drag & drop veya tıklayarak seç
2. **Otomatik Tahmin**: Görsel yüklenince otomatik tahmin yapılır
3. **Sonuçları Gör**: 
   - Tahmin edilen sınıf (emoji ile)
   - Güven skoru
   - Tüm sınıfların olasılıkları
   - Görsel grafik

## 🎯 Örnek Senaryolar

### Senaryo 1: Tek Görsel Test
1. Görsel yükle
2. Sonuçları gör
3. Farklı görsel dene

### Senaryo 2: Örnek Görseller
1. Alt kısımdaki örnek görsellere tıkla
2. Her sınıfı test et
3. Sonuçları karşılaştır

### Senaryo 3: Batch Test
1. Birden fazla görseli sırayla test et
2. Sonuçları not al
3. Model performansını değerlendir

## 🎨 Arayüz Özellikleri

### Renk Kodlaması
- ☁️ Cloudy: Mavi-gri
- ☀️ Sunny: Altın sarısı
- 🌫️ Foggy: Açık gri
- 🌧️ Rainy: Kraliyet mavisi
- ❄️ Snowy: Beyaz

### Görselleştirme
- Bar chart ile olasılık dağılımı
- En yüksek olasılık vurgulanır
- Progress bar'lar
- Emoji ikonlar

## 🔧 Gelişmiş

### Port Değiştir
```bash
python3 -m src.web_app --port 8080
```

### Public URL (Paylaş)
```bash
python3 -m src.web_app --share
```

### Custom Model
```python
# web_app.py içinde checkpoint_path değiştir
checkpoint_path = "models/your_model.pth"
```

## 📊 Ekran Görüntüsü Bölümleri

1. **Header**: Başlık ve model bilgisi
2. **Input**: Görsel yükleme alanı
3. **Output**: Sonuçlar ve grafikler
4. **Examples**: Örnek görseller (otomatik)
5. **Footer**: Model bilgileri

## ⚠️ Sorun Giderme

### Port Kullanımda
```bash
python3 -m src.web_app --port 7861
```

### Model Bulunamadı
```bash
# Model dosyasını kontrol et
ls -lh models/best_efficientnet_b0_pretrained.pth

# Modeli eğit
python3 -m src.train --config configs/efficientnet_b0.yaml
```

### Gradio Hatası
```bash
pip install --upgrade gradio
```

## 🎉 Hazır!

Web arayüzü kullanıma hazır. Farklı görselleri test edebilir, model performansını görsel olarak değerlendirebilirsiniz!

