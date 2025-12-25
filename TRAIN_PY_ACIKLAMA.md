# 📚 train.py Kod Açıklamaları

Bu dokümantasyon, `src/train.py` dosyasındaki tüm kodların ne işe yaradığını ve neden kullandığımızı detaylıca açıklar.

---

## 📋 İçindekiler

1. [Import'lar ve Bağımlılıklar](#1-importlar-ve-bağımlılıklar)
2. [train_epoch Fonksiyonu](#2-train_epoch-fonksiyonu)
3. [validate Fonksiyonu](#3-validate-fonksiyonu)
4. [train Fonksiyonu - Ana Eğitim](#4-train-fonksiyonu---ana-eğitim)
5. [Main Fonksiyonu](#5-main-fonksiyonu)

---

## 1. Import'lar ve Bağımlılıklar

### Kod (Satır 1-21)

```python
import argparse
import json
import yaml
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import numpy as np
```

**Ne İşe Yarar:**
- `argparse`: Komut satırından parametre almak için
- `json`: Metrikleri JSON formatında kaydetmek için
- `yaml`: Config dosyasını okumak için
- `Path`: Dosya yollarını yönetmek için
- `torch`: PyTorch kütüphanesi (derin öğrenme)
- `torch.nn`: Neural network modülleri
- `torch.optim`: Optimizer'lar (AdamW, SGD vb.)
- `CosineAnnealingLR`: Learning rate scheduler
- `tqdm`: İlerleme çubuğu göstermek için
- `numpy`: Sayısal hesaplamalar için

**Neden Kullanıyoruz:**
- Modern deep learning için standart kütüphaneler
- PyTorch, esnek ve hızlı bir framework
- Config dosyası ile parametreleri dışarıda tutmak için YAML
- Kullanıcı dostu arayüz için tqdm

---

## 2. train_epoch Fonksiyonu

### Kod (Satır 24-59)

```python
def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc="Training")
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        pbar.set_postfix({
            'loss': f'{running_loss / len(pbar):.4f}',
            'acc': f'{100 * correct / total:.2f}%'
        })
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc
```

### Detaylı Açıklama

#### `model.train()` (Satır 26)
**Ne İşe Yarar:** Modeli eğitim moduna alır.
**Neden:** 
- Dropout ve BatchNorm gibi katmanlar eğitim modunda farklı davranır
- Eğitim sırasında gradyan hesaplaması aktif olur
- Model parametreleri güncellenir

#### `running_loss`, `correct`, `total` (Satır 27-29)
**Ne İşe Yarar:** İstatistikleri toplamak için değişkenler.
**Neden:**
- Her batch'teki loss'u toplayıp ortalama almak için
- Doğru tahmin sayısını takip etmek için
- Toplam örnek sayısını tutmak için

#### `tqdm(train_loader)` (Satır 31)
**Ne İşe Yarar:** İlerleme çubuğu gösterir.
**Neden:**
- Eğitimin ne kadar sürdüğünü görmek için
- Loss ve accuracy'yi gerçek zamanlı görmek için
- Kullanıcı dostu arayüz için

#### `images.to(device)`, `labels.to(device)` (Satır 33-34)
**Ne İşe Yarar:** Verileri GPU'ya taşır.
**Neden:**
- GPU'da işlem yapmak CPU'dan 10-100x daha hızlıdır
- Büyük modeller ve veri setleri için zorunludur
- Model ve veri aynı cihazda olmalıdır

#### `optimizer.zero_grad()` (Satır 37)
**Ne İşe Yarar:** Önceki gradyanları sıfırlar.
**Neden:**
- PyTorch gradyanları biriktirir (accumulate)
- Her batch'te sıfırlamazsak, önceki gradyanlar eklenir
- Bu yanlış ağırlık güncellemelerine yol açar

#### `outputs = model(images)` (Satır 38)
**Ne İşe Yarar:** Forward pass - model tahmin yapar.
**Neden:**
- Model görselleri alıp sınıf olasılıklarını üretir
- Bu tahminler loss hesaplaması için kullanılır

#### `loss = criterion(outputs, labels)` (Satır 39)
**Ne İşe Yarar:** Tahmin ile gerçek değer arasındaki hatayı hesaplar.
**Neden:**
- Modelin ne kadar yanlış olduğunu ölçer
- Bu hata, modelin öğrenmesi için kullanılır
- CrossEntropyLoss, sınıflandırma için standart loss fonksiyonudur

#### `loss.backward()` (Satır 42)
**Ne İşe Yarar:** Backward pass - gradyanları hesaplar.
**Neden:**
- Her parametrenin loss'a ne kadar katkı yaptığını bulur
- Chain rule ile tüm katmanlarda gradyanları hesaplar
- Bu gradyanlar, ağırlıkların nasıl güncelleneceğini belirler

#### `optimizer.step()` (Satır 43)
**Ne İşe Yarar:** Ağırlıkları günceller.
**Neden:**
- Hesaplanan gradyanları kullanarak model parametrelerini günceller
- Learning rate ile çarparak küçük adımlar atar
- Bu sayede model zamanla daha iyi tahmin yapar

#### `torch.max(outputs.data, 1)` (Satır 47)
**Ne İşe Yarar:** En yüksek olasılıklı sınıfı bulur.
**Neden:**
- Model 5 sınıf için olasılık üretir (ör: [0.1, 0.7, 0.05, 0.1, 0.05])
- En yüksek olasılıklı sınıf tahmin olarak seçilir
- Accuracy hesaplamak için gerçek etiketle karşılaştırılır

#### `correct += (predicted == labels).sum().item()` (Satır 49)
**Ne İşe Yarar:** Doğru tahmin sayısını artırır.
**Neden:**
- Epoch sonunda accuracy hesaplamak için
- Modelin performansını takip etmek için

#### `pbar.set_postfix()` (Satır 51-54)
**Ne İşe Yarar:** İlerleme çubuğunda loss ve accuracy gösterir.
**Neden:**
- Gerçek zamanlı performans takibi
- Eğitimin düzgün gidip gitmediğini görmek için

#### Return (Satır 56-59)
**Ne İşe Yarar:** Epoch'un ortalama loss ve accuracy'sini döndürür.
**Neden:**
- Ana eğitim döngüsünde kullanılmak için
- Geçmiş kaydı için
- Early stopping kararları için

---

## 3. validate Fonksiyonu

### Kod (Satır 62-86)

```python
def validate(model, val_loader, criterion, device):
    """Validate the model"""
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Validating"):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    epoch_loss = running_loss / len(val_loader)
    epoch_acc = 100 * np.mean(np.array(all_preds) == np.array(all_labels))
    
    return epoch_loss, epoch_acc, all_preds, all_labels
```

### Detaylı Açıklama

#### `model.eval()` (Satır 64)
**Ne İşe Yarar:** Modeli değerlendirme moduna alır.
**Neden:**
- Dropout katmanları kapatılır (tüm nöronlar aktif)
- BatchNorm istatistikleri sabitlenir (eğitim ortalaması kullanılır)
- Model tutarlı tahminler yapar

#### `all_preds`, `all_labels` (Satır 66-67)
**Ne İşe Yarar:** Tüm tahminleri ve etiketleri saklar.
**Neden:**
- Confusion matrix oluşturmak için
- Detaylı metrik hesaplamak için
- Hata analizi yapmak için

#### `torch.no_grad()` (Satır 69)
**Ne İşe Yarar:** Gradyan hesaplamasını kapatır.
**Neden:**
- Validation sırasında ağırlık güncellemesi yapmıyoruz
- Bellek tasarrufu sağlar (gradyanlar saklanmaz)
- Hız kazandırır (%20-30 daha hızlı)

#### `predicted.cpu().numpy()` (Satır 80-81)
**Ne İşe Yarar:** Tensor'ları CPU'ya taşıyıp numpy array'e çevirir.
**Neden:**
- GPU'da tensor olarak tutmak gereksiz bellek kullanır
- Numpy array'ler metrik hesaplamaları için daha uygun
- CPU'da işlem yapmak daha verimli

#### `np.mean(np.array(all_preds) == np.array(all_labels))` (Satır 84)
**Ne İşe Yarar:** Accuracy hesaplar.
**Neden:**
- Tüm tahminlerin yüzde kaçının doğru olduğunu bulur
- Basit ve anlaşılır bir metrik
- Model performansını ölçmek için standart yöntem

**Neden Validation Yapıyoruz?**
- **Overfitting Kontrolü:** Model train setinde çok iyi ama yeni verilerde kötü olabilir
- **Model Seçimi:** En iyi modeli seçmek için validation accuracy kullanırız
- **Hyperparameter Tuning:** Farklı ayarları karşılaştırmak için
- **Early Stopping:** İyileşme durduğunda eğitimi durdurmak için

---

## 4. train Fonksiyonu - Ana Eğitim

### 4.1. Config Yükleme (Satır 92-93)

```python
with open(config_path, 'r') as f:
    config = yaml.safe_load(f)
```

**Ne İşe Yarar:** YAML config dosyasından tüm parametreleri okur.

**Neden:**
- ✅ **Esneklik:** Kod değiştirmeden farklı ayarlar deneyebiliriz
- ✅ **Organizasyon:** Tüm hyperparameter'lar tek yerde
- ✅ **Reproducibility:** Aynı config ile aynı sonuçları alırız
- ✅ **Kolay Deneme:** Farklı modeller, learning rate'ler vb. kolayca test edilir

**Örnek Config İçeriği:**
```yaml
model:
  name: "efficientnet_b0"
  pretrained: true
training:
  batch_size: 32
  learning_rate: 0.0003
  num_epochs: 10
```

---

### 4.2. Random Seed Ayarlama (Satır 96-100)

```python
seed = config.get('seed', 42)
torch.manual_seed(seed)
np.random.seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
```

**Ne İşe Yarar:** Rastgele sayı üreteçlerini sabitler.

**Neden:**
- ✅ **Reproducibility:** Aynı seed ile aynı sonuçları alırız
- ✅ **Karşılaştırma:** Farklı denemeleri adil şekilde karşılaştırabiliriz
- ✅ **Debugging:** Hataları tekrar üretmek için
- ✅ **Bilimsel Çalışma:** Sonuçların tekrarlanabilir olması önemlidir

**Neden 42?**
- Bilim kurgu referansı (Hitchhiker's Guide to the Galaxy)
- Standart bir değer, herkes kullanıyor
- Önemli olan seed'in sabit olması

---

### 4.3. Cihaz Seçimi (Satır 103-104)

```python
device = get_device(config.get('device', 'auto'))
print(f"Using device: {device}")
```

**Ne İşe Yarar:** CPU veya GPU seçer.

**Neden:**
- ✅ **Hız:** GPU, CPU'dan 10-100x daha hızlıdır
- ✅ **Büyük Modeller:** GPU olmadan modern modeller eğitilemez
- ✅ **Otomatik:** 'auto' ile sistem otomatik seçer (CUDA > MPS > CPU)
- ✅ **Esneklik:** İsteyen CPU'da da çalıştırabilir

**Cihaz Önceliği:**
1. CUDA (NVIDIA GPU)
2. MPS (Apple Silicon GPU)
3. CPU (Fallback)

---

### 4.4. Data Loader'ları Oluşturma (Satır 111-117)

```python
train_loader, val_loader, test_loader = get_data_loaders(
    split_file=str(split_file),
    batch_size=config['training']['batch_size'],
    image_size=tuple(config['data']['image_size']),
    num_workers=2,
    augmentation_config=config.get('augmentation', {}).get('train', {})
)
```

**Ne İşe Yarar:** Veriyi batch'ler halinde yükler ve augmentation uygular.

**Neden:**
- ✅ **Bellek Verimliliği:** Tüm veriyi belleğe yüklemez, batch batch işler
- ✅ **Hız:** Paralel veri yükleme (num_workers)
- ✅ **Augmentation:** Overfitting'i önler, model daha genel öğrenir
- ✅ **Ayrım:** Train/val/test ayrımı ile model performansını doğru ölçeriz

**Batch Size Neden Önemli?**
- Küçük batch (8-16): Daha iyi genelleme, daha yavaş
- Büyük batch (64-128): Daha hızlı, daha fazla bellek
- 32: Genellikle iyi bir denge

**Augmentation Neden Gerekli?**
- Dataset'i genişletir (rotation, flip, color jitter)
- Overfitting'i önler
- Model daha robust olur

---

### 4.5. Model Oluşturma (Satır 120-125)

```python
model = get_model(
    model_name=config['model']['name'],
    num_classes=config['model']['num_classes'],
    pretrained=config['model']['pretrained']
)
model = model.to(device)
```

**Ne İşe Yarar:** Modeli oluşturur ve GPU'ya taşır.

**Neden:**
- ✅ **Transfer Learning:** Pretrained ağırlıklar ile başlamak çok daha iyi sonuç verir
- ✅ **Esneklik:** Farklı modelleri kolayca deneyebiliriz (ResNet, EfficientNet vb.)
- ✅ **GPU:** Model GPU'da olmalı, aksi halde çok yavaş çalışır

**Pretrained Neden Önemli?**
- ImageNet'te önceden eğitilmiş ağırlıklar genel özellikler öğrenmiştir
- Sadece son katmanı değiştirip fine-tuning yaparız
- Sıfırdan eğitmekten çok daha hızlı ve başarılı

---

### 4.6. Loss Fonksiyonu (Satır 128-133)

```python
label_smoothing = config['training'].get('label_smoothing', 0.0)
if label_smoothing > 0:
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
else:
    criterion = nn.CrossEntropyLoss()
```

**Ne İşe Yarar:** Model hatasını ölçmek için loss fonksiyonunu tanımlar.

**Neden:**
- ✅ **CrossEntropyLoss:** Sınıflandırma için standart loss
- ✅ **Label Smoothing:** Overfitting'i önler, model daha genel öğrenir
- ✅ **Regularization:** Modelin çok kesin tahminler yapmasını engeller

**Label Smoothing Nasıl Çalışır?**
- Normal: [0, 0, 1, 0, 0] (kesin etiket)
- Smoothing: [0.02, 0.02, 0.92, 0.02, 0.02] (biraz belirsizlik)
- Model daha genel öğrenir, overfitting azalır

---

### 4.7. Optimizer (Satır 135-139)

```python
optimizer = optim.AdamW(
    model.parameters(),
    lr=config['training']['learning_rate'],
    weight_decay=config['training'].get('weight_decay', 0.01)
)
```

**Ne İşe Yarar:** Model ağırlıklarını güncellemek için optimizer tanımlar.

**Neden:**
- ✅ **AdamW:** Modern, hızlı ve etkili optimizer
- ✅ **Adaptive Learning Rate:** Her parametre için farklı learning rate
- ✅ **Momentum:** Geçmiş gradyanları hatırlar, daha stabil öğrenme
- ✅ **Weight Decay:** L2 regularization, overfitting'i önler

**AdamW vs SGD:**
- AdamW: Daha hızlı yakınsama, daha az hyperparameter tuning
- SGD: Daha yavaş ama bazen daha iyi sonuçlar (fine-tuning'de)

**Learning Rate Neden Önemli?**
- Çok yüksek: Model öğrenemez, loss artar
- Çok düşük: Çok yavaş öğrenir, zaman kaybı
- 0.001-0.0003: Genellikle iyi bir başlangıç

---

### 4.8. Learning Rate Scheduler (Satır 142-146)

```python
scheduler = None
if config['training'].get('scheduler') == 'cosine':
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=config['training']['num_epochs']
    )
```

**Ne İşe Yarar:** Learning rate'i zamanla azaltır.

**Neden:**
- ✅ **Başlangıç:** Yüksek LR ile hızlı öğrenme
- ✅ **Son:** Düşük LR ile ince ayar
- ✅ **Cosine:** Yumuşak geçiş, daha iyi sonuçlar

**Cosine Annealing Nasıl Çalışır?**
```
LR(t) = LR_min + (LR_max - LR_min) * (1 + cos(π * t / T_max)) / 2
```
- Başta yüksek, sonra düşük
- Cosine eğrisi şeklinde azalır
- Daha iyi yakınsama sağlar

**Neden Scheduler Kullanıyoruz?**
- Sabit LR ile model erken durur (plateau)
- Azalan LR ile daha iyi sonuçlar alırız
- Fine-tuning için önemlidir

---

### 4.9. Eğitim Döngüsü Hazırlığı (Satır 148-166)

```python
num_epochs = config['training']['num_epochs']
best_val_acc = 0.0
best_val_loss = float('inf')
patience = config['training'].get('early_stopping', {}).get('patience', 10)
patience_counter = 0
min_delta = config['training'].get('early_stopping', {}).get('min_delta', 0.001)

history = {
    'train_loss': [],
    'train_acc': [],
    'val_loss': [],
    'val_acc': []
}

model_dir = Path(config['output']['model_dir'])
model_dir.mkdir(parents=True, exist_ok=True)
```

**Ne İşe Yarar:** Eğitim için gerekli değişkenleri hazırlar.

**Neden:**
- ✅ **best_val_acc:** En iyi modeli takip etmek için
- ✅ **patience:** Early stopping için kaç epoch bekleyeceğiz
- ✅ **history:** Eğitim geçmişini kaydetmek için (grafik çizmek için)
- ✅ **model_dir:** Model dosyalarını kaydetmek için klasör oluşturur

**Early Stopping Neden Önemli?**
- Overfitting'i önler
- Zaman tasarrufu sağlar
- En iyi model zaten kaydedilmiştir

---

### 4.10. Ana Eğitim Döngüsü (Satır 168-218)

```python
for epoch in range(num_epochs):
    print(f"\nEpoch {epoch+1}/{num_epochs}")
    
    # Train
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
    
    # Validate
    val_loss, val_acc, val_preds, val_labels = validate(model, val_loader, criterion, device)
    
    # Update scheduler
    if scheduler:
        scheduler.step()
    
    # Save history
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)
    
    print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
    print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
    
    # Save best model
    is_best = val_acc > best_val_acc
    if is_best:
        best_val_acc = val_acc
        best_val_loss = val_loss
        patience_counter = 0
        
        # Save checkpoint
        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_acc': val_acc,
            'val_loss': val_loss,
            'config': config
        }
        torch.save(checkpoint, model_dir / checkpoint_name)
        print(f"Saved best model: {checkpoint_name} (Val Acc: {val_acc:.2f}%)")
    else:
        patience_counter += 1
    
    # Early stopping
    if patience_counter >= patience:
        print(f"Early stopping at epoch {epoch+1}")
        break
```

**Ne İşe Yarar:** Modeli epoch'lar boyunca eğitir.

**Neden Her Adım:**

#### Epoch Döngüsü
- **Neden:** Model tüm veriyi birden fazla kez görür
- Her epoch'ta model biraz daha iyi öğrenir
- Genellikle 5-20 epoch yeterlidir

#### Train → Validate
- **Neden:** Her epoch'ta hem eğitim hem de doğrulama yapılır
- Train loss düşerken val loss artıyorsa overfitting var
- En iyi modeli seçmek için validation kullanırız

#### Scheduler Step
- **Neden:** Her epoch sonunda learning rate güncellenir
- Zamanla LR azalır, model daha ince ayar yapar

#### History Kaydetme
- **Neden:** Eğitim grafiklerini çizmek için
- Loss ve accuracy trendlerini görmek için
- Raporlama için

#### En İyi Modeli Kaydetme
- **Neden:** Validation accuracy en yüksek olduğunda modeli kaydederiz
- Bu model, test setinde en iyi performansı gösterir
- Checkpoint içinde model, optimizer, config hepsi var (devam ettirmek için)

**Checkpoint İçeriği:**
- `model_state_dict`: Model ağırlıkları
- `optimizer_state_dict`: Optimizer durumu (devam ettirmek için)
- `val_acc`, `val_loss`: Performans metrikleri
- `config`: Hangi ayarlarla eğitildiği

**Early Stopping Mantığı:**
- `patience_counter`: Kaç epoch'tur iyileşme yok
- `patience`: Maksimum bekleme süresi (örn: 10 epoch)
- İyileşme durduğunda eğitimi durdur, zaman kaybetme

---

### 4.11. Test Seti Değerlendirmesi (Satır 220-252)

```python
# Final evaluation on test set
print("\n" + "="*50)
print("Evaluating on test set...")
test_loss, test_acc, test_preds, test_labels = validate(model, test_loader, criterion, device)
print(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%")

# Calculate detailed metrics
class_names = config['data']['classes']
metrics = calculate_metrics(test_labels, test_preds, class_names)

# Save metrics
report_dir = Path(config['output']['report_dir'])
report_dir.mkdir(parents=True, exist_ok=True)

model_name = config['model']['name']
pretrained_str = "pretrained" if config['model']['pretrained'] else "from_scratch"
report_prefix = f"{model_name}_{pretrained_str}"

with open(report_dir / f'{report_prefix}_test_metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)

# Save confusion matrix
save_confusion_matrix(
    test_labels, test_preds, class_names,
    save_path=report_dir / f'{report_prefix}_confusion_matrix.png'
)

# Save training history
with open(report_dir / f'{report_prefix}_training_history.json', 'w') as f:
    json.dump(history, f, indent=2)

print(f"\nResults saved to {report_dir}")
print("Training completed!")
```

**Ne İşe Yarar:** Eğitim bittikten sonra test setinde final değerlendirme yapar.

**Neden:**
- ✅ **Gerçek Performans:** Test seti hiç kullanılmadı, gerçek performansı gösterir
- ✅ **Metrikler:** Precision, recall, F1-score, confusion matrix
- ✅ **Raporlama:** Tüm sonuçları JSON ve görsel olarak kaydeder
- ✅ **Karşılaştırma:** Farklı modelleri karşılaştırmak için

**Neden Test Seti En Son?**
- Test seti "kutsal"dır, sadece final değerlendirme için kullanılır
- Eğitim ve validation sırasında hiç dokunulmaz
- Bu sayede gerçek dünya performansını tahmin ederiz

**Kaydedilen Dosyalar:**
- `*_test_metrics.json`: Detaylı metrikler (precision, recall, F1)
- `*_confusion_matrix.png`: Hangi sınıflar karıştırılıyor
- `*_training_history.json`: Loss ve accuracy geçmişi (grafik için)

---

## 5. Main Fonksiyonu

### Kod (Satır 255-261)

```python
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train weather classification model")
    parser.add_argument("--config", type=str, default="configs/baseline.yaml",
                        help="Path to config file")
    args = parser.parse_args()
    
    train(args.config)
```

**Ne İşe Yarar:** Script'i komut satırından çalıştırmak için.

**Neden:**
- ✅ **Esneklik:** Farklı config dosyaları ile çalıştırabiliriz
- ✅ **Kolay Kullanım:** `python -m src.train --config configs/improved.yaml`
- ✅ **Varsayılan:** Config belirtilmezse baseline.yaml kullanılır

**Kullanım Örnekleri:**
```bash
# Varsayılan config ile
python -m src.train

# Özel config ile
python -m src.train --config configs/efficientnet_b0.yaml

# Farklı modeller
python -m src.train --config configs/improved.yaml
```

---

## 📊 Özet: Neden Bu Kodlar?

### Temel Prensip: **Modern Deep Learning Best Practices**

1. **Config Dosyası** → Esneklik ve deneme kolaylığı
2. **Random Seed** → Tekrarlanabilirlik
3. **GPU Kullanımı** → Hız (10-100x)
4. **Data Loader** → Verimli veri işleme
5. **Transfer Learning** → Daha iyi sonuçlar, daha hızlı eğitim
6. **Loss Fonksiyonu** → Doğru hata ölçümü
7. **Optimizer** → Etkili ağırlık güncellemesi
8. **Scheduler** → Learning rate optimizasyonu
9. **Validation** → Overfitting kontrolü
10. **Early Stopping** → Zaman tasarrufu
11. **Model Kaydetme** → En iyi modeli saklama
12. **Test Değerlendirme** → Gerçek performans ölçümü
13. **Metrik Kaydetme** → Raporlama ve analiz

### 🎯 Sonuç

Bu kodlar, modern deep learning projelerinde **standart pratiklerdir**. Her bir adım, modelin daha iyi öğrenmesi, overfitting'in önlenmesi ve sonuçların tekrarlanabilir olması için tasarlanmıştır.

**Öğrenme Süreci:**
1. Forward pass → Model tahmin yapar
2. Loss hesaplama → Hata ölçülür
3. Backward pass → Gradyanlar hesaplanır
4. Optimizer step → Ağırlıklar güncellenir
5. Validation → Overfitting kontrolü
6. Early stopping → Zaman tasarrufu
7. Test → Gerçek performans

Bu döngü, model en iyi performansı gösterene kadar tekrarlanır! 🚀

