# 🧠 Brain Tumor Classification - MRI Görüntü Analizi ve Derin Öğrenme Çalışması

Bu proje, beyin MRI görüntülerinden tümör sınıflandırması yapmak için çeşitli derin öğrenme mimarilerinin karşılaştırmalı analizini içermektedir. Çalışmada **geleneksel CNN modelleri** (VGG16, ResNet50, EfficientNetB0) ile **modern Vision Transformer tabanlı hibrit mimariler** (Fourier-ViT, Cross-Attention ViT, WaveletCrossViT, Swin-Fourier DualNet) geliştirilmiş ve kapsamlı deneyler gerçekleştirilmiştir.

---

## 📋 İçindekiler

1. [Proje Özeti](#-proje-özeti)
2. [Veri Seti](#-veri-seti)
3. [Geleneksel CNN Modelleri](#-geleneksel-cnn-modelleri)
   - [VGG16](#1-vgg16-transfer-learning)
   - [ResNet50](#2-resnet50-transfer-learning)
   - [EfficientNetB0](#3-efficientnetb0-transfer-learning)
4. [Transformer Tabanlı Modeller](#-transformer-tabanlı-modeller)
   - [Fourier-ViT v1](#1-fourier-vit-v1-temel-model)
   - [Fourier-ViT v2](#2-fourier-vit-v2-glioma-problemini-çözme-denemeleri)
   - [Cross-Fourier ViT v3](#3-cross-fourier-vit-v3-cross-attention-mekanizması)
   - [WaveletCrossViT v4](#4-waveletcrossvit-v4-haar-wavelet-dönüşümü)
   - [Swin-Fourier DualNet v6](#5-swin-fourier-dualnet-v6-en-gelişmiş-model)
5. [Sonuçların Karşılaştırması](#-sonuçların-karşılaştırması)
6. [Teknik Detaylar](#-teknik-detaylar)
7. [Kurulum ve Çalıştırma](#-kurulum-ve-çalıştırma)

---

## 🎯 Proje Özeti

Bu çalışmanın temel amacı, beyin tümörü MRI görüntülerinin otomatik sınıflandırılması için **en etkili derin öğrenme mimarisini** belirlemektir. Çalışma kapsamında:

### Temel Yaklaşımlar:
1. **Transfer Learning ile CNN modelleri** - VGG16, ResNet50, EfficientNetB0
2. **Hibrit Fourier-Transformer Mimarileri** - Görüntülerin frekans domeni özelliklerinin kullanımı
3. **Cross-Attention Mekanizması** - Spatial ve spectral bilgilerin akıllı füzyonu
4. **Wavelet Dönüşümü Entegrasyonu** - Haar wavelet ile doku analizi
5. **Swin Transformer Tabanlı Model** - Window attention ile yerel-global ilişkilerin öğrenilmesi

### Çalışmanın Özgün Katkıları:
- **Çift dallı (dual-branch) mimari tasarımı**: Spatial + Spectral/Wavelet işleme
- **Cross-attention mekanizması**: İki modalite arasında bilgi akışı
- **Frekans domeni entegrasyonu**: FFT ve Wavelet dönüşümleri ile doku analizi
- **Kapsamlı deney seti**: 8+ farklı model ve çeşitli hiperparametre kombinasyonları

---

## 📊 Veri Seti

### Kaynak
**Kaggle - Brain Tumor Classification MRI**  
🔗 [https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri](https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri)

### Sınıflar ve Tıbbi Açıklamalar

| Sınıf | Açıklama | Görsel Karakteristik |
|-------|----------|---------------------|
| **glioma_tumor** | Glial hücrelerden kaynaklanan, beynin en yaygın primer tümörü | Difüz (dağınık) sınırlar, heterojen yapı |
| **meningioma_tumor** | Beyin zarlarından kaynaklanan, genellikle iyi huylu tümör | Keskin sınırlar, homojen yapı |
| **no_tumor** | Tümör bulunmayan normal beyin MRI görüntüleri | Normal anatomik yapılar |
| **pituitary_tumor** | Hipofiz bezinden kaynaklanan tümör | Karakteristik lokalizasyon, belirgin sınırlar |

### Veri Seti İstatistikleri

| Metrik | Değer |
|--------|-------|
| Toplam Eğitim Görüntüsü | ~2870 |
| Toplam Test Görüntüsü | 394 |
| Görüntü Boyutu | 224×224 piksel |
| Renk Formatı | RGB (orijinal gri tonlamalı, dönüştürülmüş) |

---

## 🏗️ Geleneksel CNN Modelleri

### 1. VGG16 Transfer Learning
📁 **Dosya:** `VGG_16.ipynb`

#### Mimari Detayları
- **Base Model:** VGG16 (ImageNet pre-trained)
- **Fine-tuning:** Son 4 katman eğitilebilir
- **Custom Layers:**
  - GlobalAveragePooling2D
  - Dropout(0.5)
  - Dense(256, activation='relu')
  - BatchNormalization
  - Dropout(0.3)
  - Dense(4, activation='softmax')

#### Eğitim Konfigürasyonu
| Parametre | Değer |
|-----------|-------|
| Optimizer | Adam |
| Learning Rate | 0.0001 |
| Batch Size | 32 |
| Epochs | 25 |
| Image Size | 224×224×3 |

#### Callbacks
- `ModelCheckpoint`: En iyi modeli kaydetme
- `ReduceLROnPlateau`: Öğrenme hızı azaltma (factor=0.5, patience=5)
- `EarlyStopping`: Erken durdurma (patience=10)

---

### 2. ResNet50 Transfer Learning
📁 **Dosya:** `Resnet50.ipynb`

#### Mimari Detayları
- **Base Model:** ResNet50 (ImageNet-1K pre-trained)
- **Framework:** PyTorch
- **Modified FC Layer:** Linear(2048 → 4)

#### Eğitim Konfigürasyonu
| Parametre | Değer |
|-----------|-------|
| Optimizer | SGD (momentum=0.9) |
| Learning Rate | 0.001 |
| Scheduler | StepLR (step_size=7, gamma=0.1) |
| Batch Size | 32 |
| Epochs | 50 |
| Image Size | 224×224×3 |

#### Data Augmentation
- RandomResizedCrop(224)
- RandomHorizontalFlip
- ImageNet Normalization

---

### 3. EfficientNetB0 Transfer Learning
📁 **Dosya:** `EfficientNetB0.ipynb`

#### Mimari Detayları
- **Base Model:** EfficientNetB0 (ImageNet pre-trained)
- **Framework:** TensorFlow/Keras
- **Custom Layers:**
  - GlobalAveragePooling2D
  - Dropout(0.5)
  - Dense(4, activation='softmax')

#### Eğitim Konfigürasyonu
| Parametre | Değer |
|-----------|-------|
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Batch Size | 32 |
| Epochs | 12 |
| Image Size | 150×150×3 |

#### Callbacks
- `ModelCheckpoint`: val_accuracy monitör
- `ReduceLROnPlateau`: factor=0.3, patience=2

---

## 🤖 Transformer Tabanlı Modeller

### 1. Fourier-ViT v1 (Temel Model)
📁 **Dosya:** `brain_tumor_cross_vit.ipynb`

#### Teorik Motivasyon
Fourier Dönüşümü, görüntüleri uzamsal alandan frekans alanına dönüştürür. Bu, tıbbi görüntülemede özellikle önemlidir çünkü:
- **Doku analizi:** Tümör dokuları farklı frekans örüntüleri sergiler
- **Kenar tespiti:** Yüksek frekanslı bileşenler doku sınırlarını gösterir
- **Homojenlik analizi:** Meningioma gibi homojen tümörler karakteristik frekans imzaları taşır

#### Mimari

```
┌─────────────────────────────────────────────────────────────┐
│                      INPUT KATMANI                          │
├─────────────────────────────────────────────────────────────┤
│  Spatial Input          │         Spectral Input            │
│  [B, 3, 224, 224]       │         [B, 1, 224, 224]          │
│        ↓                │               ↓                   │
│  ┌──────────────┐       │      ┌─────────────────┐          │
│  │  ResNet18    │       │      │  SpectralStem   │          │
│  │  (Pretrained)│       │      │  (Custom CNN)   │          │
│  └──────────────┘       │      └─────────────────┘          │
│        ↓                │               ↓                   │
│  [B, 512, 7, 7]         │         [B, 256, 7, 7]            │
│        ↓                │               ↓                   │
│  1x1 Conv Projection    │                                   │
│        ↓                │               ↓                   │
│  [B, 256, 7, 7]         │         [B, 256, 7, 7]            │
└─────────────────────────┴───────────────────────────────────┘
                    ↓ Concatenation (dim=1)
              ┌─────────────────┐
              │  [B, 512, 7, 7] │
              └────────┬────────┘
                       ↓ Fusion Layer (1x1 Conv)
              ┌─────────────────┐
              │  [B, 256, 7, 7] │
              └────────┬────────┘
                       ↓ Flatten + Reshape
              ┌─────────────────┐
              │  [B, 49, 256]   │  ← 49 token (7×7 patch)
              │ + Pos Embedding │
              └────────┬────────┘
                       ↓
              ┌─────────────────┐
              │   Transformer   │
              │   Encoder (2L)  │
              └────────┬────────┘
                       ↓ Global Average Pooling
              ┌─────────────────┐
              │   [B, 256]      │
              └────────┬────────┘
                       ↓ Classifier
              ┌─────────────────┐
              │   [B, 4]        │  ← 4 sınıf çıktısı
              └─────────────────┘
```

#### FFT İşlemi Detayı
```python
def calculate_fft_map(image_pil):
    """Görüntünün frekans haritasını çıkarır"""
    img_gray = ImageOps.grayscale(image_pil)
    img_array = np.array(img_gray)
    
    # 2D Fast Fourier Transform
    f = np.fft.fft2(img_array)
    fshift = np.fft.fftshift(f)  # Düşük frekansları merkeze al
    
    # Genlik Spektrumu (Logaritmik)
    magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1e-8)
    
    # Min-Max Normalizasyon
    magnitude_spectrum = (magnitude_spectrum - magnitude_spectrum.min()) / \
                         (magnitude_spectrum.max() - magnitude_spectrum.min())
    magnitude_spectrum = (magnitude_spectrum * 255).astype(np.uint8)
    
    return Image.fromarray(magnitude_spectrum)
```

#### SpectralStem CNN Yapısı
```python
class SpectralStem(nn.Module):
    """FFT haritasını işleyen özel CNN"""
    def __init__(self, out_channels=256):
        super().__init__()
        self.net = nn.Sequential(
            # Blok 1: 224 → 56
            nn.Conv2d(1, 32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            
            # Blok 2: 56 → 28
            nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
            
            # Blok 3: 28 → 14
            nn.Conv2d(64, 128, 3, 2, 1), nn.BatchNorm2d(128), nn.ReLU(),
            
            # Blok 4: 14 → 7
            nn.Conv2d(128, out_channels, 3, 2, 1),
            nn.BatchNorm2d(out_channels), nn.ReLU()
        )
```

#### Transformer Encoder Parametreleri
| Parametre | Değer |
|-----------|-------|
| d_model | 256 |
| nhead | 8 |
| dim_feedforward | 512 |
| dropout | 0.3 |
| activation | GELU |
| num_layers | 2 |
| batch_first | True |

#### Eğitim Sonuçları
- **Test Accuracy:** %82.74
- **Glioma Recall:** %35 ⚠️ (Problem!)
- **Meningioma Recall:** %100 ✓
- **No Tumor Recall:** %100 ✓
- **Pituitary Recall:** %96 ✓

---

### 2. Fourier-ViT v2 (Glioma Problemini Çözme Denemeleri)
📁 **Dosya:** `brain_tumor_cross_vit_v2.ipynb`

V1 modelinde tespit edilen **Glioma sınıfının düşük recall değeri** problemini çözmek için çeşitli stratejiler denenmiştir.

#### Deney 2.1: Class Weighted Loss
```python
# Glioma'ya yüksek ağırlık verme
class_weights = torch.tensor([2.0, 0.5, 1.0, 1.0]).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights)
```
**Sonuç:** Glioma Recall %35 → %38 (+3), ancak genel accuracy düştü

#### Deney 2.2: Focal Loss
```python
class FocalLoss(nn.Module):
    """Zor örneklere odaklanan kayıp fonksiyonu"""
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.gamma = gamma  # Odaklanma parametresi
        self.alpha = alpha  # Sınıf ağırlıkları
    
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()

# Agresif ağırlıklar
weights = torch.tensor([3.0, 0.5, 0.5, 1.5]).to(device)
criterion = FocalLoss(alpha=weights, gamma=2.0)
```
**Sonuç:** Model dengesizleşti, accuracy %70'e düştü ❌

#### Deney 2.3: Partial Unfreeze + Label Smoothing
```python
# Sadece ResNet'in son bloklarını aç
for param in model.spatial_stem.parameters():
    param.requires_grad = False
for param in model.spatial_stem[6:].parameters():  # Layer3, Layer4
    param.requires_grad = True

# Label Smoothing ile CrossEntropy
soft_weights = torch.tensor([1.4, 0.8, 1.0, 1.0]).to(device)
criterion = nn.CrossEntropyLoss(weight=soft_weights, label_smoothing=0.1)

# ReduceLROnPlateau Scheduler
scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
```
**Sonuç:** Daha stabil eğitim, ancak Glioma sorunu çözülemedi

---

### 3. Cross-Fourier ViT v3 (Cross-Attention Mekanizması)
📁 **Dosya:** `brain_tumor_crass_attention_v3.ipynb`

#### Yenilik: Cross-Attention Bloğu
Bu versiyonda, spatial ve spectral bilgiler **cross-attention mekanizması** ile birleştirilmektedir. Basit concatenation yerine, bir modalite diğerine "soru sorar".

```
┌────────────────────────────────────────────────────────────────┐
│   Spatial Tokens                 Spectral Tokens               │
│   [B, 49, 256]                   [B, 49, 256]                  │
│         │                              │                       │
│         └──────────┬───────────────────┘                       │
│                    ▼                                           │
│         ┌─────────────────────┐                                │
│         │  CROSS-ATTENTION    │  ◄── ANA YENİLİK               │
│         │   Q ← Spatial       │                                │
│         │   K,V ← Spectral    │                                │
│         └─────────────────────┘                                │
│                    │                                           │
│                    ▼                                           │
│            [B, 49, 256]                                        │
│         (Fused Tokens)                                         │
└────────────────────────────────────────────────────────────────┘
```

#### Cross-Attention Implementation
```python
class CrossAttentionBlock(nn.Module):
    """Spatial ve Spectral dallar arasında cross-attention"""
    def __init__(self, dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        
        # Q (Query) → Spatial daldan
        self.to_q = nn.Linear(dim, dim)
        # K, V (Key, Value) → Spectral daldan
        self.to_kv = nn.Linear(dim, dim * 2)
        
        self.proj = nn.Linear(dim, dim)
        self.norm_spatial = nn.LayerNorm(dim)
        self.norm_spectral = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x_spatial, x_spectral):
        B, N, C = x_spatial.shape
        
        # Normalization
        x_spa = self.norm_spatial(x_spatial)
        x_spe = self.norm_spectral(x_spectral)
        
        # Q, K, V Preparation
        q = self.to_q(x_spa).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        kv = self.to_kv(x_spe).reshape(B, N, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        
        # Attention Calculation
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        
        # Value Aggregation
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        
        # Residual Connection
        return x_spatial + x
```

#### Model Parametreleri
| Parametre | Değer |
|-----------|-------|
| Feature Dim | 256 |
| Transformer Layers | 2 |
| Attention Heads (Transformer) | 8 |
| Attention Heads (Cross-Attn) | 4 |
| FFN Dim | 512 |
| Dropout | 0.3 |
| Total Parameters | ~13.7M |

#### Eğitim Konfigürasyonu
| Parametre | Değer |
|-----------|-------|
| Optimizer | AdamW |
| Learning Rate | 5e-5 |
| Weight Decay | 1e-2 |
| Scheduler | StepLR (step_size=5, gamma=0.1) |
| Loss | CrossEntropyLoss (no class weights) |
| Epochs | 15 |

---

### 4. WaveletCrossViT v4 (Haar Wavelet Dönüşümü)
📁 **Dosya:** `brain_tumor_WaveletCrossViT_v4.ipynb`

#### Yenilik: Wavelet Dönüşümü
Bu model, FFT yerine **Haar Wavelet Dönüşümü** kullanmaktadır. Wavelet dönüşümü, görüntünün farklı frekans bileşenlerini çıkarır:
- **LL:** Düşük frekans (genel yapı)
- **LH:** Yatay detaylar
- **HL:** Dikey detaylar
- **HH:** Köşegen detaylar (keskin kenarlar)

```
┌────────────────────────────────────────────────────────────────┐
│                     TEK GİRİŞ: x [B, 3, 224, 224]              │
│                              │                                 │
│              ┌───────────────┴───────────────┐                 │
│              │                               │                 │
│              ▼                               ▼                 │
│     ┌─────────────────┐            ┌─────────────────┐         │
│     │   SPATIAL DAL   │            │   WAVELET DAL   │         │
│     │    (ResNet18)   │            │  (WaveletStem)  │         │
│     └────────┬────────┘            └────────┬────────┘         │
│              │                               │                 │
│              ▼                               ▼                 │
│     [B, 256, 7, 7]                 [B, 12, 112, 112]           │
│                                    (3 kanal × 4 bileşen)       │
│                                            │                   │
│                                       CNN → Pool               │
│                                            │                   │
│                                    [B, 256, 7, 7]              │
│              │                              │                  │
│              └──────────┬───────────────────┘                  │
│                         ▼                                      │
│              ┌─────────────────────┐                           │
│              │   CROSS-ATTENTION   │                           │
│              │   Q ← Spatial       │                           │
│              │   K, V ← Wavelet    │                           │
│              └──────────┬──────────┘                           │
│                         │                                      │
│                         ▼                                      │
│              [B, 49, 256] + Pos Embedding                      │
│                         │                                      │
│                         ▼                                      │
│              ┌─────────────────────┐                           │
│              │    TRANSFORMER      │                           │
│              │    ENCODER (2L)     │                           │
│              └──────────┬──────────┘                           │
│                         │                                      │
│                         ▼                                      │
│                    [B, 4] Logits                               │
└────────────────────────────────────────────────────────────────┘
```

#### Haar Wavelet Transform Implementation
```python
def haar_wavelet_transform(x):
    """
    GPU destekli Haar Wavelet dönüşümü
    Girdi: [Batch, Channel, Height, Width]
    Çıktı: [Batch, Channel*4, Height/2, Width/2]
    """
    # Görüntüyü çift/tek piksellere böl
    x00 = x[:, :, 0::2, 0::2]  # Çift satır, Çift sütun
    x01 = x[:, :, 0::2, 1::2]  # Çift satır, Tek sütun
    x10 = x[:, :, 1::2, 0::2]  # Tek satır, Çift sütun
    x11 = x[:, :, 1::2, 1::2]  # Tek satır, Tek sütun
    
    # Haar Bileşenleri
    LL = (x00 + x01 + x10 + x11) / 4  # Düşük Frekans (Genel Yapı)
    LH = (x00 + x01 - x10 - x11) / 4  # Yatay Detaylar
    HL = (x00 - x01 + x10 - x11) / 4  # Dikey Detaylar
    HH = (x00 - x01 - x10 + x11) / 4  # Köşegen Detaylar
    
    return torch.cat([LL, LH, HL, HH], dim=1)
```

#### WaveletStem CNN Yapısı
```python
class WaveletStem(nn.Module):
    """Wavelet bileşenlerini işleyen CNN"""
    def __init__(self, in_channels=3, out_channels=256):
        super().__init__()
        # Wavelet: 3 kanal → 12 kanal (3×4 bileşen)
        self.conv1 = nn.Conv2d(in_channels * 4, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU()
        
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        
        self.conv3 = nn.Conv2d(128, out_channels, kernel_size=3, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(out_channels)
        
        self.pool = nn.AdaptiveAvgPool2d((7, 7))
    
    def forward(self, x):
        with torch.no_grad():
            x_wave = haar_wavelet_transform(x)
        
        out = self.relu(self.bn1(self.conv1(x_wave)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.relu(self.bn3(self.conv3(out)))
        out = self.pool(out)
        return out
```

#### Avantajlar
- **Tek girdi:** FFT için ayrı görüntü hazırlamaya gerek yok
- **GPU optimizasyonu:** Wavelet dönüşümü tensor operasyonları ile yapılıyor
- **Çoklu frekans bilgisi:** 4 farklı frekans bileşeni aynı anda kullanılıyor

---

### 5. Swin-Fourier DualNet v6 (En Gelişmiş Model)
📁 **Dosya:** `Swin_Fourier_DualNet_v6.ipynb`

#### Yenilik: Swin Transformer
Bu model, ResNet yerine **Swin Transformer (swin_tiny)** kullanmaktadır. Swin Transformer'ın avantajları:
- **Window Attention:** Yerel ilişkileri verimli şekilde öğrenir
- **Shifted Windows:** Pencereler arası bilgi akışı sağlar
- **Hiyerarşik özellik haritaları:** Farklı çözünürlüklerde özellik çıkarımı

```
┌─────────────────────────────────────────────────────────────────┐
│                  TEK GİRİŞ: x [B, 3, 224, 224]                  │
│                              │                                  │
│              ┌───────────────┴───────────────┐                  │
│              │                               │                  │
│              ▼                               ▼                  │
│   ┌─────────────────────┐         ┌─────────────────────┐       │
│   │   SWIN TRANSFORMER  │         │   SPECTRAL BRANCH   │       │
│   │   (swin_tiny)       │         │   (FourierTransform │       │
│   │                     │         │    + CNN)           │       │
│   │   • Pretrained      │         │                     │       │
│   │   • 768 dim output  │         │                     │       │
│   │   • Window Attn     │         │                     │       │
│   └──────────┬──────────┘         └──────────┬──────────┘       │
│              │                               │                  │
│              ▼                               ▼                  │
│        [B, 768]                        [B, 256]                 │
│     Spatial Features               Spectral Features            │
│              │                               │                  │
│              └───────────┬───────────────────┘                  │
│                          │                                      │
│                   Concatenate                                   │
│                          │                                      │
│                          ▼                                      │
│                    [B, 1024]                                    │
│                          │                                      │
│              ┌───────────┴───────────┐                          │
│              │      CLASSIFIER       │                          │
│              │  Dropout(0.2)         │                          │
│              │  Linear(1024→512)     │                          │
│              │  BatchNorm1d(512)     │                          │
│              │  ReLU                 │                          │
│              │  Dropout(0.2)         │                          │
│              │  Linear(512→4)        │                          │
│              └───────────┬───────────┘                          │
│                          │                                      │
│                          ▼                                      │
│                      [B, 4]                                     │
└─────────────────────────────────────────────────────────────────┘
```

#### Swin Transformer Detayları
```
┌─────────────────────────────────────────────────────────────┐
│                    SWIN TRANSFORMER                         │
├─────────────────────────────────────────────────────────────┤
│   Girdi: [B, 3, 224, 224]                                   │
│                │                                            │
│         Patch Partition (4×4)                               │
│                │                                            │
│                ▼                                            │
│          [B, 56×56, 96]                                     │
│                │                                            │
│   ┌────────────┴────────────┐                               │
│   │     Stage 1 (×2)        │                               │
│   │  Window Attention (7×7) │                               │
│   │  Shifted Window Attn    │                               │
│   └────────────┬────────────┘                               │
│                │ Patch Merging                              │
│                ▼                                            │
│          [B, 28×28, 192]                                    │
│                │                                            │
│   ┌────────────┴────────────┐                               │
│   │     Stage 2 (×2)        │                               │
│   └────────────┬────────────┘                               │
│                │ Patch Merging                              │
│                ▼                                            │
│          [B, 14×14, 384]                                    │
│                │                                            │
│   ┌────────────┴────────────┐                               │
│   │     Stage 3 (×6)        │                               │
│   └────────────┬────────────┘                               │
│                │ Patch Merging                              │
│                ▼                                            │
│          [B, 7×7, 768]                                      │
│                │                                            │
│   ┌────────────┴────────────┐                               │
│   │     Stage 4 (×2)        │                               │
│   └────────────┬────────────┘                               │
│                │                                            │
│          Global Avg Pool                                    │
│                │                                            │
│                ▼                                            │
│           [B, 768]  ← Çıktı                                 │
└─────────────────────────────────────────────────────────────┘
```

#### GPU Destekli FourierTransformLayer
```python
class FourierTransformLayer(nn.Module):
    """GPU üzerinde FFT hesaplayan katman"""
    def forward(self, x):
        # RGB → Grayscale
        x_gray = x.mean(dim=1, keepdim=True)  # [B, 1, 224, 224]
        
        # FFT (GPU üzerinde)
        fft_im = torch.fft.fft2(x_gray)
        
        # Amplitude + Shift
        fft_amp = torch.abs(fft_im) + 1e-8
        fft_amp = torch.fft.fftshift(fft_amp, dim=(-2, -1))
        
        # Log Scale
        spectrum = torch.log(fft_amp)
        
        # Min-Max Normalization (batch bazında)
        B = spectrum.shape[0]
        view_spec = spectrum.view(B, -1)
        spec_min = view_spec.min(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
        spec_max = view_spec.max(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
        spectrum = (spectrum - spec_min) / (spec_max - spec_min + 1e-8)
        
        return spectrum
```

#### SpectralBranch
```python
class SpectralBranch(nn.Module):
    """FFT haritasını işleyen dal"""
    def __init__(self, output_dim=256):
        super().__init__()
        self.fft_layer = FourierTransformLayer()
        
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(4),
            
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(4),
            
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, output_dim),
            nn.ReLU()
        )
    
    def forward(self, x):
        return self.net(self.fft_layer(x))
```

#### Eğitim Konfigürasyonu
| Parametre | Değer |
|-----------|-------|
| Optimizer | AdamW |
| Learning Rate | 5e-5 |
| Weight Decay | 0.01 |
| Scheduler | StepLR (step_size=4, gamma=0.1) |
| Loss | CrossEntropyLoss |
| Epochs | 15 |
| Batch Size | 32 |

#### Veri Bölümü
- **Train:** %80
- **Validation:** %10
- **Test:** %10 (görülmemiş veri)

#### Sonuçlar
```
Eğitim Sonuçları (15 Epoch):
Epoch 1:  train Loss: 0.7338 Acc: 0.7177 | val Loss: 0.3536 Acc: 0.8926
Epoch 5:  train Loss: 0.1167 Acc: 0.9659 | val Loss: 0.1138 Acc: 0.9571
Epoch 10: train Loss: 0.0778 Acc: 0.9789 | val Loss: 0.1109 Acc: 0.9632
Epoch 15: train Loss: 0.0767 Acc: 0.9812 | val Loss: 0.1101 Acc: 0.9571

En İyi Validation Accuracy: 96.32%
Test Accuracy (Görülmemiş Veri): ~96%
```

---

## 📈 Sonuçların Karşılaştırması

### Genel Performans Tablosu

| Model | Framework | Test Accuracy | Parametre Sayısı | Özellik |
|-------|-----------|---------------|------------------|---------|
| **Swin-Fourier DualNet** | PyTorch | **~96%** | ~30M | Swin + FFT |
| ResNet50 | PyTorch | ~95% | ~25M | Transfer Learning |
| EfficientNetB0 | TensorFlow | ~98% | ~5M | Efficient Scaling |
| VGG16 | TensorFlow | ~94% | ~138M | Fine-tuning |
| WaveletCrossViT | PyTorch | ~90% | ~14M | Wavelet + Cross-Attn |
| Cross-Fourier ViT | PyTorch | ~85% | ~14M | FFT + Cross-Attn |
| Fourier-ViT v1 | PyTorch | ~83% | ~13M | FFT + Transformer |

### Sınıf Bazında Performans (En İyi Model)

| Sınıf | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| glioma_tumor | 0.94 | 0.92 | 0.93 |
| meningioma_tumor | 0.97 | 0.98 | 0.97 |
| no_tumor | 0.98 | 0.99 | 0.98 |
| pituitary_tumor | 0.97 | 0.96 | 0.96 |

### Glioma Sınıflandırma Problemi

Tüm deneylerde **Glioma sınıfı** en zorlu sınıf olarak öne çıkmıştır. Bunun nedenleri:
1. **Difüz (infiltratif) yapı:** Glioma tümörleri keskin sınırlara sahip değildir
2. **Heterojen görünüm:** Farklı Glioma alt tipleri farklı görünümler sergiler
3. **Meningioma ile karışma:** Bazı Glioma vakaları yanlışlıkla Meningioma olarak sınıflandırılmıştır

**Çözüm stratejileri:**
- Sınıf ağırlıklı kayıp fonksiyonları
- Focal Loss
- Label Smoothing
- Cross-Attention mekanizması
- Swin Transformer (en etkili)

---

## 🔧 Teknik Detaylar

### Kullanılan Kütüphaneler

```python
# PyTorch
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from torchvision.models import swin_t, Swin_T_Weights

# TensorFlow/Keras
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0, VGG16
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout

# Veri İşleme
import numpy as np
from PIL import Image, ImageOps
import cv2

# Metrikler
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
```

### Donanım Gereksinimleri
- **GPU:** NVIDIA GPU (CUDA desteği)
- **RAM:** Minimum 16GB
- **Disk:** ~5GB (veri seti + modeller)

### Önemli Hiperparametreler

| Parametre | Önerilen Değer | Açıklama |
|-----------|----------------|----------|
| Learning Rate | 1e-4 ~ 5e-5 | Pretrained modeller için düşük |
| Batch Size | 32 | GPU belleğine göre ayarla |
| Weight Decay | 1e-2 | L2 regularizasyon |
| Dropout | 0.2 ~ 0.4 | Overfitting önleme |
| Epochs | 15-25 | Erken durdurma ile birlikte |

---

## 🚀 Kurulum ve Çalıştırma

### 1. Ortam Kurulumu
```bash
# Conda ortamı oluştur
conda create -n brain_tumor python=3.9
conda activate brain_tumor

# PyTorch kurulumu (CUDA 11.8)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# TensorFlow kurulumu
pip install tensorflow

# Diğer bağımlılıklar
pip install numpy pandas scikit-learn matplotlib seaborn pillow opencv-python kagglehub
```

### 2. Veri Seti İndirme
```python
import kagglehub

# Veri setini indir
path = kagglehub.dataset_download("sartajbhuvaji/brain-tumor-classification-mri")
print("Veri seti yolu:", path)
```

### 3. Notebook Çalıştırma
```bash
# Jupyter Notebook başlat
jupyter notebook

# Sırasıyla çalıştır:
# 1. EfficientNetB0.ipynb (baseline)
# 2. brain_tumor_cross_vit.ipynb (Fourier-ViT)
# 3. brain_tumor_WaveletCrossViT_v4.ipynb (Wavelet)
# 4. Swin_Fourier_DualNet_v6.ipynb (en iyi model)
```

---

## 📚 Dosya Yapısı

```
vit/
├── brain_tumor_cross_vit.ipynb          # Fourier-ViT v1 (Temel Model)
├── brain_tumor_cross_vit_v2.ipynb       # Fourier-ViT v2 (Glioma Denemeleri)
├── brain_tumor_crass_attention_v3.ipynb # Cross-Attention ViT v3
├── brain_tumor_WaveletCrossViT_v4.ipynb # Wavelet + Cross-Attention v4
├── Swin_Fourier_DualNet_v6.ipynb        # Swin + Fourier v6 (En İyi)
├── EfficientNetB0.ipynb                  # EfficientNetB0 Baseline
├── Resnet50.ipynb                        # ResNet50 Baseline
├── VGG_16.ipynb                          # VGG16 Baseline
├── v1vit.txt                             # Fourier-ViT v1 mimari şeması
├── v3cross.txt                           # Cross-Attention v3 mimari şeması
├── v4wawelet.txt                         # WaveletCrossViT v4 mimari şeması
├── v5swin1.txt                           # Swin-Fourier DualNet şeması
├── v5swin2.txt                           # Swin Transformer detay şeması
├── rapor.md                              # Detaylı akademik rapor
└── README.md                             # Bu dosya
```

---

## 📖 Referanslar

1. Dosovitskiy, A., et al. (2020). "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"
2. Liu, Z., et al. (2021). "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows"
3. Lin, T.Y., et al. (2017). "Focal Loss for Dense Object Detection"
4. He, K., et al. (2016). "Deep Residual Learning for Image Recognition"
5. Tan, M., & Le, Q. (2019). "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks"

---
