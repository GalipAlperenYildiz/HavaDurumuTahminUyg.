#!/bin/bash
# Eğitim durumunu kontrol etmek için script

echo "=== Eğitim Durumu Kontrolü ==="
echo ""

# 1. Process kontrolü
if ps aux | grep "src.train" | grep -v grep > /dev/null; then
    echo "✅ Eğitim HALA ÇALIŞIYOR"
    ps aux | grep "src.train" | grep -v grep | head -1
else
    echo "❌ Eğitim process'i bulunamadı (tamamlanmış olabilir)"
fi

echo ""
echo "=== Model Dosyası ==="
if [ -f "models/best_model.pth" ]; then
    ls -lh models/best_model.pth
    echo "Oluşturulma zamanı: $(stat -f "%Sm" models/best_model.pth)"
else
    echo "❌ Model dosyası bulunamadı"
fi

echo ""
echo "=== Reports Klasörü ==="
if [ -d "reports" ] && [ "$(ls -A reports)" ]; then
    echo "✅ Raporlar oluşturulmuş:"
    ls -lh reports/
    
    if [ -f "reports/test_metrics.json" ]; then
        echo ""
        echo "=== Test Metrikleri (Özet) ==="
        python3 -c "import json; data=json.load(open('reports/test_metrics.json')); print(f\"Accuracy: {data['overall']['accuracy']:.4f}\"); print(f\"Macro F1: {data['overall']['macro_f1']:.4f}\")" 2>/dev/null || echo "Metrikler okunamadı"
    fi
else
    echo "⏳ Raporlar henüz oluşturulmadı (eğitim devam ediyor)"
fi

echo ""
echo "=== Son Kontrol Zamanı ==="
date

