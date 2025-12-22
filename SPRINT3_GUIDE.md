# Sprint 3 - Ürünleştirme Rehberi

## ✅ Tamamlanan Özellikler

### 1. Model Export ✅
- **TorchScript**: ✅ Başarılı
- **ONNX**: ⚠️ Opsiyonel (ek paket gerekli)

### 2. FastAPI Servis ✅
- REST API endpoint'leri
- Image upload ve prediction
- Health check ve model info

### 3. Performance Benchmark ✅
- Single image latency ölçümü
- Batch inference performansı
- Throughput hesaplama

## 🚀 Kullanım

### Model Export

```bash
# TorchScript export (başarılı)
python3 -m src.export_model --checkpoint models/best_efficientnet_b0_pretrained.pth

# ONNX export (opsiyonel, ek paket gerekli)
pip install onnx onnxruntime
python3 -m src.export_model --checkpoint models/best_efficientnet_b0_pretrained.pth --formats onnx
```

**Export edilen dosyalar:**
- `models/exported/efficientnet_b0_pretrained.torchscript` - TorchScript model
- `models/exported/efficientnet_b0_pretrained.onnx` - ONNX model (opsiyonel)

### FastAPI Servis

```bash
# API'yi başlat
python3 -m src.api

# Veya uvicorn ile
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

**API Endpoints:**
- `GET /` - API bilgisi
- `GET /health` - Health check
- `GET /info` - Model bilgisi
- `POST /predict` - Image upload ve prediction

**Örnek kullanım:**
```bash
# Health check
curl http://localhost:8000/health

# Model info
curl http://localhost:8000/info

# Prediction
curl -X POST "http://localhost:8000/predict" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@path/to/image.jpg"
```

**Python örneği:**
```python
import requests

url = "http://localhost:8000/predict"
files = {"file": open("image.jpg", "rb")}
response = requests.post(url, files=files)
print(response.json())
```

### Performance Benchmark

```bash
# Single image benchmark
python3 -m src.benchmark --checkpoint models/best_efficientnet_b0_pretrained.pth --single

# Batch benchmark
python3 -m src.benchmark --checkpoint models/best_efficientnet_b0_pretrained.pth --batch

# Her ikisi
python3 -m src.benchmark --checkpoint models/best_efficientnet_b0_pretrained.pth
```

**Çıktı:**
- Mean/median/min/max latency
- Throughput (images/sec)
- Batch size bazlı performans

## 📊 Beklenen Performans

### Single Image Inference
- **MPS (Mac M3)**: ~10-20 ms
- **CPU**: ~50-100 ms
- **CUDA (GPU)**: ~5-10 ms

### Batch Inference
- **Batch size 1**: ~10-20 ms/image
- **Batch size 8**: ~5-10 ms/image
- **Batch size 32**: ~3-5 ms/image

## 🔧 Geliştirme

### API'yi Geliştirme Ortamında Çalıştırma

```bash
# Development mode (auto-reload)
uvicorn src.api:app --reload --host 0.0.0.0 --port 8000
```

### API Dokümantasyonu

API başlatıldıktan sonra:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## 📁 Oluşturulan Dosyalar

- `src/export_model.py` - Model export scripti
- `src/api.py` - FastAPI servis
- `src/benchmark.py` - Performance benchmark
- `models/exported/` - Export edilmiş modeller

## ⚠️ Notlar

1. **ONNX Export**: Opsiyonel, ek paket gerekli (`pip install onnx onnxruntime`)
2. **API Dependencies**: FastAPI ve uvicorn gerekli (`pip install fastapi uvicorn python-multipart`)
3. **Model Loading**: API başlatıldığında model otomatik yüklenir
4. **Error Handling**: Bozuk dosya, format kontrolü yapılıyor

## 🎯 Sonraki Adımlar (Sprint 4)

1. Unit testler
2. Model card
3. Data leakage kontrolü
4. Versiyonlama
5. CI/CD (opsiyonel)

