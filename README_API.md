# Weather Classification API

FastAPI tabanlı REST API servisi.

## 🚀 Hızlı Başlangıç

### 1. Bağımlılıkları Yükle

```bash
pip install fastapi uvicorn python-multipart
```

### 2. API'yi Başlat

```bash
# Basit başlatma
python3 -m src.api

# Veya uvicorn ile
uvicorn src.api:app --host 0.0.0.0 --port 8000

# Development mode (auto-reload)
uvicorn src.api:app --reload --host 0.0.0.0 --port 8000
```

### 3. API'yi Test Et

```bash
# Health check
curl http://localhost:8000/health

# Model bilgisi
curl http://localhost:8000/info

# Prediction (image ile)
curl -X POST "http://localhost:8000/predict" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@path/to/image.jpg"
```

## 📡 API Endpoints

### GET `/`
API bilgisi ve endpoint listesi.

**Response:**
```json
{
  "message": "Weather Classification API",
  "version": "1.0.0",
  "endpoints": {
    "/predict": "POST - Upload image for classification",
    "/health": "GET - Health check",
    "/info": "GET - Model information"
  }
}
```

### GET `/health`
Health check endpoint.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true
}
```

### GET `/info`
Model bilgisi.

**Response:**
```json
{
  "model_path": "models/best_efficientnet_b0_pretrained.pth",
  "device": "mps",
  "classes": ["cloudy", "sunny", "foggy", "rainy", "snowy"],
  "num_classes": 5
}
```

### POST `/predict`
Image upload ve weather classification.

**Request:**
- Method: POST
- Content-Type: multipart/form-data
- Body: `file` (image file)

**Response:**
```json
{
  "predicted_class": "sunny",
  "confidence": 0.95,
  "probabilities": {
    "cloudy": 0.02,
    "sunny": 0.95,
    "foggy": 0.01,
    "rainy": 0.01,
    "snowy": 0.01
  },
  "image_size": [224, 224],
  "original_filename": "test.jpg"
}
```

## 🔧 Özellikler

### Hata Dayanıklılığı
- ✅ File type validation (jpg, png, jpeg, bmp, webp)
- ✅ File size limit (max 10MB)
- ✅ Image dimension validation (auto-resize if >5000px)
- ✅ Corrupted file detection
- ✅ Empty file detection

### Performans
- ✅ Model lazy loading (startup'ta yüklenir)
- ✅ GPU/MPS support
- ✅ Batch processing ready

## 📊 API Dokümantasyonu

API başlatıldıktan sonra:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## 🧪 Test

```bash
# Test scripti
./test_api.sh path/to/image.jpg

# Veya manuel
curl http://localhost:8000/health
```

## 📝 Python Örneği

```python
import requests

# API URL
url = "http://localhost:8000/predict"

# Image upload
with open("test_image.jpg", "rb") as f:
    files = {"file": f}
    response = requests.post(url, files=files)
    
result = response.json()
print(f"Predicted: {result['predicted_class']}")
print(f"Confidence: {result['confidence']:.2%}")
```

## ⚠️ Notlar

1. Model ilk başlatmada yüklenir (biraz zaman alabilir)
2. Maksimum dosya boyutu: 10MB
3. Desteklenen formatlar: jpg, jpeg, png, bmp, webp
4. Çok büyük görseller otomatik resize edilir

