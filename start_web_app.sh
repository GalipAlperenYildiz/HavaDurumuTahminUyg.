#!/bin/bash
# Web arayüzünü başlatmak için script

echo "🌤️  Hava Durumu Sınıflandırma Web Arayüzü"
echo "=========================================="
echo ""

# Check if gradio is installed
if ! python3 -c "import gradio" 2>/dev/null; then
    echo "📦 Gradio yükleniyor..."
    pip install gradio
fi

# Check if model exists
if [ ! -f "models/best_efficientnet_b0_pretrained.pth" ]; then
    echo "⚠️  Uyarı: Model dosyası bulunamadı!"
    echo "   models/best_efficientnet_b0_pretrained.pth"
    echo ""
    echo "   Modeli eğitmek için:"
    echo "   python3 -m src.train --config configs/efficientnet_b0.yaml"
    echo ""
    read -p "Devam etmek istiyor musunuz? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

echo "🚀 Web arayüzü başlatılıyor..."
echo ""

# Start web app
python3 -m src.web_app --port 7860

