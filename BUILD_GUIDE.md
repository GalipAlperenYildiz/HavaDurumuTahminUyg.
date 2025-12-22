# Build Rehberi

## 📦 Python Package Build

### 1. Paket Oluştur

```bash
# Otomatik build script
./build.sh

# Veya manuel
python3 setup.py sdist bdist_wheel
```

### 2. Paketi Yükle

```bash
# Local install
pip install dist/weather-classification-1.0.0.tar.gz

# Development mode
pip install -e .
```

### 3. Kullanım (Yüklendikten Sonra)

```bash
# Command line tools
weather-train --config configs/efficientnet_b0.yaml
weather-infer --image path/to/image.jpg
weather-api
weather-web
```

## 🐳 Docker Build

### 1. Docker Image Oluştur

```bash
docker build -t weather-classification:latest .
```

### 2. Docker Container Çalıştır

```bash
# Web app
docker run -p 7860:7860 \
  -v $(pwd)/models:/app/models \
  weather-classification:latest

# FastAPI
docker run -p 8000:8000 \
  -v $(pwd)/models:/app/models \
  weather-classification:latest \
  python -m src.api
```

### 3. Docker Compose (Önerilen)

```bash
# Start
docker-compose up -d

# Stop
docker-compose down

# Logs
docker-compose logs -f
```

## 📋 Build Dosyaları

### Oluşturulan Dosyalar

- `setup.py` - Setuptools configuration
- `pyproject.toml` - Modern Python project config
- `MANIFEST.in` - Package file inclusion rules
- `Dockerfile` - Docker image definition
- `docker-compose.yml` - Docker compose config
- `.dockerignore` - Docker ignore rules
- `build.sh` - Build script

### Build Çıktıları

- `dist/` - Distribution packages
  - `weather-classification-1.0.0.tar.gz` - Source distribution
  - `weather_classification-1.0.0-py3-none-any.whl` - Wheel package
- `build/` - Build artifacts
- `*.egg-info/` - Package metadata

## 🚀 Deployment Seçenekleri

### 1. Local Installation

```bash
pip install dist/weather-classification-1.0.0.tar.gz
```

### 2. Docker

```bash
docker build -t weather-classification .
docker run -p 7860:7860 weather-classification
```

### 3. Docker Compose

```bash
docker-compose up
```

### 4. Cloud Deployment

- **Heroku**: `Procfile` ekle
- **AWS**: ECS, Lambda, SageMaker
- **GCP**: Cloud Run, AI Platform
- **Azure**: Container Instances, ML

## 📝 Notlar

1. **Model Dosyaları**: Docker'da volume olarak mount edilmeli
2. **Config Dosyaları**: Configs klasörü dahil edilmeli
3. **Dependencies**: `requirements.txt` güncel olmalı
4. **Ports**: 7860 (Gradio), 8000 (FastAPI)

## 🔧 Troubleshooting

### Build Hatası

```bash
# Clean and rebuild
rm -rf build/ dist/ *.egg-info/
python3 setup.py sdist bdist_wheel
```

### Docker Build Hatası

```bash
# No cache build
docker build --no-cache -t weather-classification .
```

### Import Hatası

```bash
# Development install
pip install -e .
```

## ✅ Build Checklist

- [ ] `setup.py` doğru yapılandırıldı
- [ ] `requirements.txt` güncel
- [ ] `MANIFEST.in` doğru dosyaları içeriyor
- [ ] Dockerfile çalışıyor
- [ ] docker-compose.yml test edildi
- [ ] Package install edilebiliyor
- [ ] Command line tools çalışıyor

