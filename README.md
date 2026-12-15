# Entegre İHA Görüntü İşleme ve Haberleşme Sistemi (TEKNOFEST 2025)

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%2FCPU-EE4C2C?logo=pytorch&logoColor=white)
![YOLOv7](https://img.shields.io/badge/Detection-YOLOv7-00FFFF)
![ByteTrack](https://img.shields.io/badge/Tracking-ByteTrack-green)
![GStreamer](https://img.shields.io/badge/Stream-GStreamer%201.0-orange)

Bu proje, **TEKNOFEST Savaşan İHA** yarışması görevleri için geliştirilmiş çok modlu bir görüntü işleme, otonom hedef takip/kilitlenme ve sunucu haberleşme yazılımıdır. Sistem, çalışma anında terminal üzerinden iki görev modu arasında geçiş yapabilir:

* **Kamikaze Modu (`kamikaze`):** Işık koşullarına adaptif görüntü iyileştirme ve 5 farklı ön işleme hattıyla QR kod tespiti.
* **Uçak Tespit Modu (`ucaktespit`):** **YOLOv7** ile hedef tespiti, **ByteTrack** ile çoklu takip, ağırlıklı hedef skorlama, 5 aşamalı kilitlenme durum makinesi (FSM) ve REST API tabanlı telemetri/kilitlenme bildirimi.

---

## Temel Özellikler

* **Canlı Mod Geçişi:** Arka planda çalışan daemon thread (`command_listener`) sayesinde program durdurulmadan `kamikaze` ve `ucaktespit` modları arasında geçiş.
* **Adaptif QR Okuma:** Histogram analiziyle parlaklık/kontrast/gamma ayarı; ardından Adaptive Threshold, Otsu, CLAHE, Bilateral Filter ve Morfolojik işlemler üzerinden en yüksek güven skorlu QR sonucunun seçimi.
* **Gecikmeli Model Yükleme (Lazy Loading):** YOLOv7 modeli ve ByteTrack, yalnızca `ucaktespit` moduna ilk kez geçildiğinde belleğe yüklenir (3 aşamalı güvenli yükleme stratejisi ile).
* **Gelişmiş Kilitlenme Mantığı:** Kırmızı referans alanı (ROI) içinde boyut/en-boy doğrulaması, konum ve güven kararlılığı kontrolü, yaw hatasına göre skorlama ve 5 aşamalı FSM.
* **Esnek Video Kaynağı:** Yerel webcam (`cv2.VideoCapture`) veya UDP/RTP H.264 **GStreamer** video akışı desteği.
* **Bellek Yönetimi:** Her 60 karede bir aktif olmayan `track_id` geçmişlerini temizleyen `MemoryManager`.
* **TEKNOFEST REST API İstemcisi:** Oturum açma, sunucu saati sorgulama, 1 Hz telemetri gönderimi ve kilitlenme bitiş bildirimi.

---

## Genel Sistem Mimarisi

```mermaid
flowchart TD
    A["Başlat (main)"] --> B["Komut Dinleyici Thread<br/>(kamikaze / ucaktespit / q)"]
    A --> C["Video Kaynağı<br/>(Webcam 1280x720 / GStreamer UDP:5600)"]
    C --> D{"Aktif Mod?"}
    B -.->|"Mod / Çıkış"| D

    D -->|"kamikaze"| E["KamikazeQRSystem<br/>(Adaptif İyileştirme + 5'li QR)"]
    E --> F["Overlay Çizimi &<br/>QR Callback"]

    D -->|"ucaktespit"| G["1920x1080 Resize +<br/>YOLOv7 Çıkarım"]
    G --> H["ByteTrack Çoklu Takip"]
    H --> I["ROI Filtreleme &<br/>Ağırlıklı Hedef Skorlama"]
    I --> J["Kilitlenme FSM<br/>(5 Aşama)"]
    J --> K["TEKNOFEST REST API<br/>(Telemetri / Kilit Bilgisi)"]
    J --> L["640x480 Resize &<br/>Görselleştirme"]

    F --> M["cv2.imshow & Tuş Kontrolü<br/>(ESC/q: Çıkış, s: Ekran Görüntüsü)"]
    L --> M
    M -->|"running == True"| C
    M -->|"ESC / q"| N["Kaynakları Serbest Bırak"]
```

---

## Algoritma Akışları

### 1. Kamikaze (QR Kod Tespit) Hattı

Her kare önce histogram analizinden geçirilerek ortam ışık koşulu belirlenir, iyileştirilir ve 5 farklı ön işleme tekniğiyle `pyzbar` üzerinden taranır.

```mermaid
flowchart LR
    F["Ham Kare<br/>(BGR)"] --> H["Gri Tonlama &<br/>Histogram Analizi"]
    H --> C{"Işık Koşulu"}
    C -->|"Parlak<br/>(ort. > 180)"| P1["Parlaklık: -60<br/>Kontrast: 1.8 | Gamma: 0.7"]
    C -->|"Karanlık<br/>(ort. < 60)"| P2["Parlaklık: +40<br/>Kontrast: 2.2 | Gamma: 1.4"]
    C -->|"Normal"| P3["Parlaklık: 0<br/>Kontrast: 1.5 | Gamma: 1.0"]
    P1 --> M["5'li Ön İşleme & pyzbar<br/>(Adaptive, Otsu, CLAHE,<br/>Bilateral, Morphology)"]
    P2 --> M
    P3 --> M
    M --> S["Güven Skoru Hesabı<br/>(Kontrast + Kenar + Boyut)"]
    S --> R["En Yüksek Skorlu<br/>QR Sonucu"]
```

| Işık Koşulu | Tetikleme Kriteri | Parlaklık (`beta`) | Kontrast (`alpha`) | Gamma |
| :--- | :--- | :---: | :---: | :---: |
| `bright_condition` | `mean > 180` veya `bright_ratio > 0.6` | `-60` | `1.8` | `0.7` |
| `dark_condition` | `mean < 60` veya `dark_ratio > 0.7` | `+40` | `2.2` | `1.4` |
| `normal_condition` | Diğer tüm durumlar | `0` | `1.5` | `1.0` |

* **QR Güven Skoru:** $\min\left(1.0,\ \frac{(\text{kontrast}/50) + (\text{kenar yoğunluğu} \times 2) + (\min(w,h)/100)}{3}\right)$

---

### 2. Uçak Tespit, Hedef Skorlama ve Kilitlenme FSM

Giriş karesi `1920x1080` çözünürlüğe ölçeklendirilip YOLOv7 (`800x800` letterbox, `conf=0.40`, `iou=0.42`) ve ByteTrack'ten geçirilir. Ardından kırmızı referans alanı (yatayda orta **%50**, dikeyde orta **%80**) içinde kalan hedefler doğrulanır:

* **Geçerlilik Kriterleri:** Alan $\ge 10\text{ px}^2$, en-boy oranı $\le 6.0$, genişlik `20–320 px`, yükseklik `20–240 px`.
* **Kararlılık Kriterleri:** En az 5 ardışık kare; son 8 karede ortalama konum değişimi `< 50 px` (maks. `< 100 px`); güven penceresi (10 kare) ortalaması `>= 0.40` ve standart sapması `<= 0.30`.

#### Hedef Skorlama Ağırlıkları (`select_best_target`)

| Kriter | Ağırlık / Puan | Açıklama |
| :--- | :---: | :--- |
| Yaw Hatası (`H_FOV = 60°`) | `0.40` | Merkeze yakın hedeflere daha yüksek puan |
| Tespit Güveni (`confidence`) | `0.25` | Eşleşen YOLO tespitinin güven değeri |
| Konum Kararlılığı | `+0.20` | Hareket eşiği sağlanıyorsa bonus |
| Güven Kararlılığı | `+0.15` | Güven geçmişi kararlıysa bonus |
| Mevcut Hedef Sürekliliği | `+0.10` | Halihazırda takip edilen `track_id` için histerezis bonusu |

#### Kilitlenme Durum Makinesi (FSM)

```mermaid
stateDiagram-v2
    [*] --> SEARCHING
    SEARCHING --> ACQUIRING : Geçerli hedef tespit edildi
    ACQUIRING --> SEARCHING : Hedef kayboldu / ID değişti
    ACQUIRING --> LOCKED : Süre >= 4.0 sn ve kararlılık >= 5 kare
    LOCKED --> TRACKING : Kilit süresi >= 4.0 sn (Onaylandı)
    LOCKED --> RE_ACQUIRING : 15 kare kayıp (Kilit bilgisi gönder)
    TRACKING --> RE_ACQUIRING : 15 kare kayıp (Kilit bilgisi gönder)
    RE_ACQUIRING --> TRACKING : Aynı hedef geri yakalandı
    RE_ACQUIRING --> ACQUIRING : Yeni hedef yakalandı
    RE_ACQUIRING --> SEARCHING : Toplam 45 kare kayıp (Sıfırla)
```

---

## Gereksinimler ve Kurulum

### 1. Sistem Bağımlılıkları (Ubuntu / Debian tabanlı Linux)

```bash
sudo apt update
sudo apt install -y libzbar0 python3-gi gir1.2-gstreamer-1.0 \
  gstreamer1.0-plugins-base gstreamer1.0-plugins-good \
  gstreamer1.0-plugins-bad gstreamer1.0-libav
```

### 2. Python Kütüphaneleri

```bash
pip install torch opencv-python numpy requests pyzbar
```

### 3. Harici Modüller ve Ağırlık Dosyası

Bu kod, **YOLOv7** ve **ByteTrack** depolarının yardımcı modüllerini (`utils.datasets`, `utils.general`, `yolox.tracker.byte_tracker`) ile eğitilmiş bir `.pt` ağırlık dosyasını kullanır. Çalıştırmadan önce kod içindeki şu yolları kendi ortamına göre güncelle:

```python
sys.path.append('/path/to/ByteTrack')
sys.path.append('/path/to/yolov7')
WEIGHTS_PATH = '/path/to/models/best2.pt'
```

---

## Önemli Yapılandırma Parametreleri

| Sabit | Varsayılan Değer | Açıklama |
| :--- | :--- | :--- |
| `mode` | `"kamikaze"` | Programın başlangıç modu |
| `USE_GSTREAMER` | `False` | `True` yapıldığında UDP port `5600` H.264 akışı kullanılır |
| `INPUT_SIZE_USER` | `800` | YOLOv7 giriş boyutu (32'nin katına yuvarlanır) |
| `CONF_THRES` / `IOU_THRES` | `0.4` / `0.42` | YOLO güven ve NMS IoU eşikleri |
| `TRACKER_MAX_AGE` | `25` | ByteTrack kayıp hedef tampon süresi (kare) |
| `MIN_CONTINUOUS_DETECTION` | `4.0` | `ACQUIRING -> LOCKED` geçiş süresi (sn) |
| `SERVER_URL` | `http://127.0.0.25:5000` | Yarışma hakem sunucusu adresi |
| `TAKIM_NUMARASI` | `1` | Takım kimlik numarası |

---

## Kullanım ve Kontroller

```bash
python3 main.py
```
*(Dosya adını kendi script adına göre değiştir.)*

* **Terminal Komutları (çalışırken):**
  * `kamikaze` → QR kod okuma moduna geçer.
  * `ucaktespit` → Uçak tespit ve kilitlenme moduna geçer.
  * `q` → Programı sonlandırır.
* **OpenCV Pencere Kısayolları:**
  * `s` → O anki görüntüyü `screenshot_<timestamp>.jpg` olarak kaydeder.
  * `ESC` veya `q` → Programı sonlandırır.

---

## TEKNOFEST API Uç Noktaları

| Metot | Uç Nokta | Görev |
| :---: | :--- | :--- |
| `POST` | `/api/giris` | Kullanıcı adı ve şifre ile oturum açma |
| `GET` | `/api/sunucusaati` | Hakem sunucusu saat bilgisini alma |
| `POST` | `/api/telemetri_gonder` | 1 Hz periyotla İHA telemetrisi ve kilit hedef kutusu gönderme |
| `POST` | `/api/kilitlenme_bilgisi` | Hedef kilitlenmesi sonlandığında bitiş zamanını bildirme |

---

## Bilinen Notlar / Sınırlamalar

* Sunucu kimlik bilgileri (`takimkadi`, `takimsifresi`), IP adresi ve GPS/telemetri değerleri (`iha_enlem`, `iha_boylam` vb.) test amaçlı varsayılan (dummy) değerlerdir; gerçek uçuş öncesinde uçuş kontrolcüsünden (MAVLink vb.) beslenmelidir.
* Kilitlenme sayacında kare süresi sabit `1.0 / 30.0` sn kabul edilmiştir; düşük FPS altında gerçek zamanlı takip için dinamik `dt` ölçümü önerilir.
* Dosya `kamikaze` modunda başladığında kamera tek seferde başlatılır; çalışma anında webcam ile GStreamer arasında geçiş yapılacaksa video kaynağının yeniden açılması gerekir.
