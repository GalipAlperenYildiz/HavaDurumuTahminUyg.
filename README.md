# Weather Classification Project

FWID (Five-class Weather Image Dataset) kullanarak hava durumu sınıflandırma projesi. Tek bir görüntüden hava durumu sınıfını (cloudy/sunny/foggy/rainy/snowy) tahmin eden PyTorch tabanlı derin öğrenme modeli.

## Proje Yapısı

```
weather-classification/
├── src/                    # Kaynak kod
│   ├── data_utils.py      # Veri doğrulama ve split
│   ├── dataset.py         # PyTorch Dataset
│   ├── models.py          # Model tanımları
│   ├── train.py           # Eğitim scripti
│   ├── infer.py           # Inference scripti
│   └── metrics.py         # Metrik hesaplama
├── configs/               # Konfigürasyon dosyaları
│   └── baseline.yaml
├── models/                # Eğitilmiş modeller
├── reports/               # Metrikler ve görseller
├── data/                  # Veri split dosyaları
└── requirements.txt       # Python bağımlılıkları
```

## Hızlı Başlangıç

```bash
# 1. Proje dizinine git
cd weather-classification

# 2. Setup scriptini çalıştır (otomatik kurulum)
./setup.sh

# veya manuel olarak:
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 -m src.data_utils

# 3. Modeli eğit
python3 -m src.train --config configs/baseline.yaml

# 4. Inference yap
python3 -m src.infer --image path/to/image.jpg

# 5. Web arayüzünü başlat (Modern UI)
pip install gradio
python3 -m src.web_app
# Arayüz http://localhost:7860 adresinde açılacak
```

## Kurulum

### 1. Sanal Ortam Oluşturma

```bash
# Conda kullanarak (önerilen)
conda create -n weather-classification python=3.9
conda activate weather-classification

# veya venv kullanarak
python3 -m venv venv
source venv/bin/activate  # Mac/Linux
# venv\Scripts\activate   # Windows
```

### 2. Bağımlılıkları Yükleme

```bash
cd weather-classification
pip install -r requirements.txt
```

### 3. Veri Hazırlama

Dataset zaten `Weather-Detection-Using-Images-master/Data/` klasöründe mevcut. Veri doğrulama ve split oluşturma:

```bash
python3 -m src.data_utils
```

Bu komut:
- Tüm görselleri doğrular
- Stratified train/val/test split oluşturur (70/15/15)
- `data/data_split.json` dosyasını kaydeder

## Kullanım

### Eğitim

Baseline modeli eğitmek için:

```bash
python3 -m src.train --config configs/baseline.yaml
```

Eğitim sırasında:
- En iyi model `models/best_model.pth` olarak kaydedilir
- Metrikler `reports/` klasörüne kaydedilir
- Early stopping ile overfitting önlenir

### Inference

#### Tek Görsel

```bash
python3 -m src.infer --image path/to/image.jpg --checkpoint models/best_model.pth
```

#### Klasör

```bash
python3 -m src.infer --folder path/to/folder --checkpoint models/best_model.pth --output predictions.csv
```

### Web Arayüzü (Modern UI) ⭐

Modern, interaktif web arayüzü ile görselleri test edin:

```bash
# Gradio yükle
pip install gradio

# Web arayüzünü başlat
python3 -m src.web_app

# Veya otomatik script ile
./start_web_app.sh
```

Arayüz otomatik olarak tarayıcıda açılacak: **http://localhost:7860**

**Özellikler:**
- 🎨 Modern, göze hitap eden tasarım
- 📊 Görsel olasılık grafikleri
- 🖼️ Örnek görseller
- ⚡ Gerçek zamanlı tahmin
- 📱 Responsive tasarım

Detaylı bilgi: `README_WEB_APP.md`

### Hata Analizi

Yanlış sınıflanan örnekleri analiz etmek için:

```bash
python3 -m src.error_analysis --checkpoint models/best_model.pth --num-samples 50
```

Bu komut:
- Test setindeki yanlış sınıflanan örnekleri bulur
- Her sınıf için en fazla 50 örneği `reports/error_analysis/` klasörüne kopyalar
- Özet JSON dosyası oluşturur

## Konfigürasyon

`configs/baseline.yaml` dosyasından eğitim parametrelerini düzenleyebilirsiniz:

- **Model**: `resnet18`, `resnet34`, `efficientnet_b0`
- **Batch size**: Varsayılan 32
- **Learning rate**: Varsayılan 0.001
- **Augmentation**: Horizontal flip, color jitter, random crop
- **Early stopping**: Patience ve min_delta ayarları

## Çıktılar

### Eğitim Sonrası

- `models/best_model.pth`: En iyi model checkpoint
- `reports/test_metrics.json`: Detaylı metrikler
- `reports/confusion_matrix.png`: Confusion matrix görseli
- `reports/training_history.json`: Eğitim geçmişi

### Metrikler

- Overall accuracy
- Macro F1, Precision, Recall
- Per-class metrics (precision, recall, F1, support)
- Most confused class pairs

## Sprint Planı

### Sprint 0 ✅
- [x] Proje yapısı oluşturuldu
- [x] Veri doğrulama ve split scripti
- [x] Baseline train scripti
- [x] Inference scripti
- [x] README ve dokümantasyon

### Sprint 1 (Sonraki)
- Baseline model eğitimi
- Metrik raporu
- Hata analizi

### Sprint 2 (Sonraki)
- Hiperparametre optimizasyonu
- Gelişmiş augmentation
- Model karşılaştırması

### Sprint 3 (Sonraki)
- Model export (ONNX/TorchScript)
- FastAPI servis (opsiyonel)
- Performans ölçümü

### Sprint 4 (Sonraki)
- Unit testler
- Model card
- Final rapor

## Sistem Gereksinimleri

- Python 3.9+
- PyTorch 2.0+ (MPS desteği için Mac M1/M2/M3)
- CUDA (opsiyonel, GPU için)

## Notlar

- Dataset sınıfları: 0=cloudy, 1=sunny, 2=foggy, 3=rainy, 4=snowy
- Mac M3 için MPS (Metal Performance Shaders) otomatik kullanılır
- Veri split'i seed=42 ile sabitlenmiştir (reproducible)

## Lisans

Bu proje eğitim amaçlıdır.

