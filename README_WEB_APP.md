# Web Arayüzü - Weather Classification

Modern, interaktif web arayüzü ile hava durumu sınıflandırma modelini test edin.

## 🚀 Hızlı Başlangıç

### 1. Bağımlılıkları Yükle

```bash
pip install gradio
```

### 2. Web Arayüzünü Başlat

```bash
python3 -m src.web_app
```

Arayüz otomatik olarak tarayıcıda açılacak: `http://localhost:7860`

## ✨ Özellikler

### 🎨 Modern Tasarım
- Gradient renkler ve modern UI
- Responsive tasarım
- Sınıf bazlı renk kodlaması
- Emoji ikonlar

### 📊 Görselleştirme
- Olasılık dağılım grafiği
- Detaylı sonuç gösterimi
- Yüklenen görsel önizleme
- Progress bar'lar

### 🖼️ Örnek Görseller
- Her sınıf için örnek görseller
- Tek tıkla test etme
- Hızlı deneme imkanı

### ⚡ Gerçek Zamanlı
- Otomatik tahmin (görsel yüklenince)
- Hızlı sonuç gösterimi
- Anlık güncelleme

## 📱 Kullanım

### Temel Kullanım

1. **Görsel Yükle**
   - "Görsel Seçin" alanına tıklayın
   - Bilgisayarınızdan bir görsel seçin
   - Veya sürükle-bırak yapın

2. **Tahmin Et**
   - "Tahmin Et" butonuna tıklayın
   - Veya görsel yüklenince otomatik tahmin yapılır

3. **Sonuçları Görüntüle**
   - Tahmin edilen sınıf
   - Güven skoru
   - Tüm sınıfların olasılıkları
   - Görsel grafik

### Örnek Görseller

Arayüzün altında örnek görseller bulunur:
- Her sınıf için 2 örnek
- Tek tıkla test edebilirsiniz
- Farklı hava durumlarını deneyin

## 🎯 Özellikler Detayı

### Tahmin Sonuçları

1. **Yüklenen Görsel**
   - Orijinal görsel önizlemesi
   - Yüksek kalite gösterim

2. **Olasılık Dağılımı**
   - Bar chart ile görselleştirme
   - En yüksek olasılık vurgulanır
   - Tüm sınıflar gösterilir

3. **Detaylı Sonuçlar**
   - Tahmin edilen sınıf (emoji ile)
   - Güven skoru (yüzde)
   - Tüm sınıfların olasılıkları
   - Progress bar'lar

### Sınıf Renkleri

- ☁️ **Cloudy**: Mavi-gri (#8B9DC3)
- ☀️ **Sunny**: Altın sarısı (#FFD700)
- 🌫️ **Foggy**: Açık gri (#D3D3D3)
- 🌧️ **Rainy**: Kraliyet mavisi (#4169E1)
- ❄️ **Snowy**: Beyaz (#FFFFFF)

## 🔧 Gelişmiş Kullanım

### Port Değiştirme

```bash
# Farklı port kullan
python3 -m src.web_app --port 8080
```

### Public URL (Share)

```python
# web_app.py içinde
demo.launch(share=True)  # Public URL oluşturur
```

### Custom Theme

```python
# web_app.py içinde theme değiştir
demo = gr.Blocks(theme=gr.themes.Monochrome())
```

## 📊 Ekran Görüntüleri

Arayüz şu bölümlerden oluşur:

1. **Header**: Başlık ve model bilgisi
2. **Input Section**: Görsel yükleme alanı
3. **Output Section**: Sonuçlar ve grafikler
4. **Examples**: Örnek görseller
5. **Footer**: Model bilgileri

## ⚠️ Notlar

1. **Model Yükleme**: İlk başlatmada model yüklenir (birkaç saniye)
2. **Görsel Formatı**: JPG, PNG, JPEG desteklenir
3. **Görsel Boyutu**: Otomatik resize edilir (224x224)
4. **Performance**: MPS/GPU kullanılırsa daha hızlı

## 🐛 Sorun Giderme

### Port Zaten Kullanılıyor

```bash
# Farklı port kullan
python3 -m src.web_app --port 7861
```

### Model Yüklenmiyor

```bash
# Model dosyasını kontrol et
ls -lh models/best_efficientnet_b0_pretrained.pth
```

### Gradio Yüklenmiyor

```bash
pip install --upgrade gradio
```

## 🎨 Özelleştirme

Arayüzü özelleştirmek için `src/web_app.py` dosyasını düzenleyin:

- Renkler: `class_colors` dictionary
- Emojiler: `class_emojis` dictionary
- CSS: `custom_css` string
- Layout: `create_interface()` fonksiyonu

## 📝 Örnek Kullanım Senaryoları

1. **Tek Görsel Test**
   - Görsel yükle → Otomatik tahmin → Sonuçları gör

2. **Karşılaştırma**
   - Farklı görselleri sırayla test et
   - Sonuçları karşılaştır

3. **Örnek Görseller**
   - Alt kısımdaki örnekleri kullan
   - Her sınıfı test et

## 🚀 Production Deployment

### Local Network

```bash
# Tüm ağdan erişilebilir yap
python3 -m src.web_app --server-name 0.0.0.0
```

### Docker (İleride)

```dockerfile
# Dockerfile örneği
FROM python:3.9
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
CMD ["python", "-m", "src.web_app"]
```

## 📞 Destek

Sorun yaşarsanız:
1. `README.md` dosyasını kontrol edin
2. Model dosyasının mevcut olduğundan emin olun
3. Bağımlılıkların yüklü olduğunu kontrol edin

