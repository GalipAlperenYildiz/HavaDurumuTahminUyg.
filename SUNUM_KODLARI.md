# 💻 Sunum İçin Önerilen Kod Örnekleri

Bu dokümantasyon, okul sunumunda gösterebileceğiniz önemli kod parçalarını içermektedir. Her kod parçası için açıklama ve sunum notları eklenmiştir.

---

## 📋 İçindekiler

1. [Model Yükleme - Transfer Learning](#1-model-yükleme---transfer-learning)
2. [Dataset ve Augmentation](#2-dataset-ve-augmentation)
3. [Eğitim Döngüsü](#3-eğitim-döngüsü)
4. [Inference - Tahmin Yapma](#4-inference---tahmin-yapma)
5. [Web Arayüzü - Tahmin Fonksiyonu](#5-web-arayüzü---tahmin-fonksiyonu)

---

## 1. Model Yükleme - Transfer Learning

### Kod: `src/models.py`

**Gösterilecek Kısım:**
```python
def get_model(model_name: str, num_classes: int = 5, pretrained: bool = True) -> nn.Module:
    """Get a model by name."""
    if model_name == "efficientnet_b0":
        if pretrained:
            # ImageNet'te önceden eğitilmiş ağırlıkları yükle
            model = models.efficientnet_b0(
                weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1
            )
        else:
            model = models.efficientnet_b0(weights=None)
        
        # Son katmanı 5 sınıf için özelleştir
        num_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(num_features, num_classes)
    
    return model
```

**Sunum Notları:**
- ✅ **Transfer Learning**: ImageNet pretrained weights kullanımı
- ✅ **Fine-tuning**: Son katmanı 5 sınıf için değiştirme
- ✅ **Kısa ve anlaşılır**: Transfer learning konseptini gösterir
- ⏱️ **Süre**: 1-2 dakika

**Anlatım:**
> "EfficientNet-B0 modelini ImageNet'te önceden eğitilmiş ağırlıklarla yüklüyoruz. Son katmanı 5 sınıf (cloudy, sunny, foggy, rainy, snowy) için özelleştiriyoruz. Bu sayede %17.58 daha iyi sonuç elde ettik."

---

## 2. Dataset ve Augmentation

### Kod: `src/dataset.py`

**Gösterilecek Kısım:**
```python
def _get_transforms(self, aug_config: Optional[dict]) -> transforms.Compose:
    """Get image transforms"""
    transform_list = []
    
    if self.augment and aug_config:
        # Random rotation
        if aug_config.get("random_rotation"):
            transform_list.append(transforms.RandomRotation(
                degrees=aug_config["random_rotation"]  # 15 derece
            ))
        
        # Random horizontal flip
        if aug_config.get("horizontal_flip", 0) > 0:
            transform_list.append(transforms.RandomHorizontalFlip(
                p=aug_config["horizontal_flip"]  # 0.5 probability
            ))
        
        # RandAugment - Otomatik augmentation
        if aug_config.get("rand_augment", False):
            transform_list.append(RandAugment(num_ops=2, magnitude=9))
    
    # Normalize (ImageNet standartları)
    transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406], 
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    return transforms.Compose(transform_list)
```

**Sunum Notları:**
- ✅ **Augmentation Teknikleri**: Rotation, flip, RandAugment
- ✅ **Normalization**: ImageNet standartları
- ✅ **Overfitting Önleme**: Augmentation'ın amacı
- ⏱️ **Süre**: 2 dakika

**Anlatım:**
> "Eğitim sırasında görsellere augmentation uyguluyoruz: rotasyon, yatay çevirme ve RandAugment. Bu teknikler dataset'i genişletir ve overfitting'i önler. Son olarak ImageNet standartlarına göre normalize ediyoruz."

---

## 3. Eğitim Döngüsü

### Kod: `src/train.py`

**Gösterilecek Kısım - Training Loop:**
```python
def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # İstatistikler
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    epoch_acc = 100 * correct / total
    return epoch_loss, epoch_acc
```

**Sunum Notları:**
- ✅ **Forward Pass**: Model tahmin yapar
- ✅ **Loss Calculation**: Hata hesaplanır
- ✅ **Backward Pass**: Gradyanlar hesaplanır
- ✅ **Optimizer Step**: Ağırlıklar güncellenir
- ⏱️ **Süre**: 2-3 dakika

**Anlatım:**
> "Eğitim döngüsünde her batch için: önce forward pass ile tahmin yapıyoruz, loss'u hesaplıyoruz, backward pass ile gradyanları hesaplıyoruz ve optimizer ile ağırlıkları güncelliyoruz. Bu işlem her epoch'ta tekrarlanır."

**Ek Olarak Gösterilebilir - Main Training Function:**
```python
# Model, optimizer, scheduler oluşturma
model = get_model(config['model']['name'], num_classes=5, pretrained=True)
optimizer = optim.AdamW(model.parameters(), lr=0.0003)
scheduler = CosineAnnealingLR(optimizer, T_max=config['training']['num_epochs'])

# Early stopping
best_val_acc = 0.0
patience_counter = 0

for epoch in range(num_epochs):
    # Eğitim
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
    
    # Doğrulama
    val_loss, val_acc, _, _ = validate(model, val_loader, criterion, device)
    
    # Learning rate scheduler
    scheduler.step()
    
    # Early stopping kontrolü
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), 'best_model.pth')
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print("Early stopping!")
            break
```

**Sunum Notları:**
- ✅ **Early Stopping**: Overfitting önleme
- ✅ **Learning Rate Scheduler**: Cosine annealing
- ✅ **Model Kaydetme**: En iyi modeli kaydetme
- ⏱️ **Süre**: 1-2 dakika (opsiyonel)

---

## 4. Inference - Tahmin Yapma

### Kod: `src/infer.py`

**Gösterilecek Kısım:**
```python
def predict_single_image(model, image_path: str, device, class_names):
    """Predict class for a single image"""
    # Görseli ön işleme
    image_tensor = preprocess_image(image_path)
    image_tensor = image_tensor.to(device)
    
    # Tahmin
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
    
    predicted_class = class_names[predicted.item()]
    confidence_score = confidence.item()
    
    return predicted_class, confidence_score
```

**Preprocess Fonksiyonu:**
```python
def preprocess_image(image_path, image_size=(224, 224)):
    """Preprocess a single image"""
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406], 
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0)  # Batch dimension ekle
    
    return image_tensor
```

**Sunum Notları:**
- ✅ **Preprocessing**: Görsel hazırlama
- ✅ **Inference**: Model tahmin yapıyor
- ✅ **Softmax**: Olasılık dağılımı
- ✅ **torch.no_grad()**: Gradyan hesaplaması yok (inference için)
- ⏱️ **Süre**: 2 dakika

**Anlatım:**
> "Tahmin için: görseli 224x224 boyutuna resize ediyoruz, normalize ediyoruz, model'e veriyoruz. Softmax ile olasılıkları hesaplıyoruz ve en yüksek olasılıklı sınıfı tahmin olarak döndürüyoruz. `torch.no_grad()` ile gradyan hesaplamasını kapatıyoruz çünkü sadece inference yapıyoruz."

---

## 5. Web Arayüzü - Tahmin Fonksiyonu

### Kod: `src/web_app.py`

**Gösterilecek Kısım:**
```python
def predict(image):
    """Görselden hava durumu tahmin et"""
    if image is None:
        return None, None, "Lütfen bir görsel yükleyin"
    
    try:
        # Model yükle (ilk çağrıda)
        model, device = load_model()
        
        # Preprocess
        image_tensor, original_image = preprocess_image(image)
        image_tensor = image_tensor.to(device)
        
        # Predict
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        predicted_class = class_names[predicted.item()]
        confidence_score = confidence.item()
        
        # Tüm sınıfların olasılıklarını al
        probs = probabilities[0].cpu().numpy()
        prob_dict = {
            class_names[i]: float(probs[i]) 
            for i in range(len(class_names))
        }
        
        # Görselleştirme oluştur
        fig = create_probability_chart(prob_dict, predicted_class, confidence_score)
        
        return original_image, fig, result_text
    
    except Exception as e:
        return None, None, f"❌ Hata: {str(e)}"
```

**Gradio Interface:**
```python
def create_interface():
    with gr.Blocks() as demo:
        gr.Markdown("# 🌤️ Hava Durumu Sınıflandırma")
        
        with gr.Row():
            with gr.Column():
                image_input = gr.Image(label="Görsel Seçin", type="pil")
                predict_btn = gr.Button("Tahmin Et", variant="primary")
            
            with gr.Column():
                output_image = gr.Image(label="Yüklenen Görsel")
                output_chart = gr.Plot(label="Olasılık Dağılımı")
                output_text = gr.Markdown(label="Sonuçlar")
        
        predict_btn.click(
            fn=predict,
            inputs=image_input,
            outputs=[output_image, output_chart, output_text]
        )
    
    return demo

demo = create_interface()
demo.launch(server_name="0.0.0.0", server_port=7860)
```

**Sunum Notları:**
- ✅ **Kullanıcı Dostu**: Gradio ile kolay UI
- ✅ **Görselleştirme**: Olasılık grafikleri
- ✅ **Gerçek Zamanlı**: Anında tahmin
- ⏱️ **Süre**: 2 dakika + demo

**Anlatım:**
> "Web arayüzünde kullanıcı görsel yüklediğinde, model tahmin yapıyor ve sonuçları görselleştiriyoruz. Gradio ile modern bir arayüz oluşturduk. Tüm sınıfların olasılıklarını gösteriyoruz."

---

## 📊 Sunum Sırası Önerisi

### Önerilen Kod Gösterim Sırası:

1. **Model Yükleme (2 dk)** ⭐ ÖNEMLİ
   - Transfer learning konseptini gösterir
   - EfficientNet-B0 seçimini açıklar

2. **Augmentation (2 dk)** ⭐ ÖNEMLİ
   - Overfitting önleme stratejisini gösterir
   - Görsel işleme tekniklerini açıklar

3. **Training Loop (3 dk)** ⭐ ÇOK ÖNEMLİ
   - Deep learning temellerini gösterir
   - Forward/backward pass açıklaması

4. **Inference (2 dk)** ⭐ ÖNEMLİ
   - Model kullanımını gösterir
   - Production kullanımını açıklar

5. **Web App (2 dk + demo)** ⭐ GÖRSEL
   - Uygulama örneği
   - Canlı demo

**Toplam Süre**: ~11-13 dakika

---

## 💡 Sunum İpuçları

### Kod Gösterirken:

1. **Sade Görünüm**
   - Gereksiz satırları kaldır
   - Sadece önemli kısımları göster
   - Kod temiz ve okunabilir olsun

2. **Syntax Highlighting**
   - PowerPoint'te code block kullan
   - Renkli syntax highlighting
   - Font size yeterince büyük olsun

3. **Adım Adım Açıklama**
   - Her satırı hızlıca açıkla
   - Çok detaya girmeyin
   - Ana konsepti vurgula

4. **Görsel Destek**
   - Kod yanında diyagram
   - Flow chart gösterebilirsiniz
   - Örnek çıktılar gösterin

### PowerPoint Slayt Hazırlama:

**Slayt 1: Model Yükleme**
- Kod + Açıklama
- Transfer learning diyagramı (opsiyonel)

**Slayt 2: Augmentation**
- Kod + Örnek görseller (before/after)
- Augmentation teknikleri listesi

**Slayt 3: Training Loop**
- Kod + Flow diagram
- Forward/backward pass görseli

**Slayt 4: Inference**
- Kod + Örnek çıktı
- Preprocessing pipeline

**Slayt 5: Web App**
- Kod + Ekran görüntüsü
- Canlı demo

---

## 🎯 Hangi Kodları Atlayabilirsiniz?

### Göstermenize Gerek Olmayanlar:

❌ **Config YAML dosyaları**: Çok uzun ve detaylı
❌ **Error handling**: Gereksiz karmaşıklık
❌ **File I/O**: Önemsiz detaylar
❌ **Import statements**: Sadece gerektiğinde
❌ **Comment'ler**: Gereksiz açıklamalar

### Yerine Gösterilecekler:

✅ **YAML config özeti**: Sadece önemli parametreler
✅ **Ana fonksiyonlar**: Core logic
✅ **Kısa ve öz**: 10-20 satır kod
✅ **Temiz kod**: Okunabilir ve anlaşılır

---

## 📝 Kod Örnekleri - Kısa Versiyonlar

### 1. Model Yükleme (Kısa)

```python
# EfficientNet-B0 Transfer Learning
model = models.efficientnet_b0(
    weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1
)
model.classifier[1] = nn.Linear(num_features, 5)  # 5 sınıf
```

**Açıklama**: "Pretrained EfficientNet-B0 yükleyip son katmanı 5 sınıf için özelleştirdik."

---

### 2. Training Loop (Kısa)

```python
for images, labels in train_loader:
    outputs = model(images)
    loss = criterion(outputs, labels)
    
    loss.backward()  # Gradyan hesapla
    optimizer.step()  # Ağırlıkları güncelle
```

**Açıklama**: "Her batch için forward pass, loss hesaplama, backward pass ve optimizer step."

---

### 3. Inference (Kısa)

```python
with torch.no_grad():
    outputs = model(image_tensor)
    probabilities = torch.softmax(outputs, dim=1)
    predicted = torch.argmax(probabilities)
```

**Açıklama**: "Görseli model'e verip, softmax ile olasılıkları hesaplayıp en yüksek olasılıklı sınıfı seçiyoruz."

---

## ✅ Kontrol Listesi

Sunum öncesi:

- [ ] Kodları PowerPoint'e kopyaladım
- [ ] Syntax highlighting uyguladım
- [ ] Font size yeterince büyük (18pt+)
- [ ] Her kod için açıklama hazırladım
- [ ] Görsel destekler hazırladım (opsiyonel)
- [ ] Canlı demo için web app hazır

---

## 🎓 Sonuç

Sunumda göstereceğiniz kodlar:

1. ✅ **Model Yükleme** - Transfer learning
2. ✅ **Augmentation** - Overfitting önleme
3. ✅ **Training Loop** - Eğitim süreci
4. ✅ **Inference** - Tahmin yapma
5. ✅ **Web App** - Uygulama örneği

**Önemli**: Kodları kısa tutun, ana konsepti vurgulayın, detaya girmeyin. Öğrenciler ve hocalar için anlaşılır olmalı.

**İyi Sunumlar! 🎉**

