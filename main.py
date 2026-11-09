#!/usr/bin/env python3
import sys
import time
import threading
import traceback
import torch
import cv2
import numpy as np
from collections import deque
import math
import requests
import json
from datetime import datetime
import gi

# QR kod okuma için gerekli kütüphaneler
from pyzbar import pyzbar
from dataclasses import dataclass
from typing import Optional, Tuple, List

# GStreamer için gi modülünü yükle
gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib

# Proje içi modüllere erişebilmek için çalışma zamanında yol ekliyoruz.
sys.path.append('/home/anil/ByteTrack')
sys.path.append('/home/anil/yolov7')

# YOLOv7 yardımcıları
from utils.datasets import letterbox
from utils.general import non_max_suppression, scale_coords
from yolox.tracker.byte_tracker import BYTETracker

# OpenCV optimizasyonları
cv2.setUseOptimized(True)
cv2.setNumThreads(20)

# ==================== GLOBAL DEĞİŞKENLER ====================
# Sistem modu
mode = "kamikaze"  # başlangıç modu
running = True

# ==================== QR KOD SINIFLAR ====================

@dataclass
class QRResult:
    data: str
    confidence: float
    bbox: List[Tuple[int, int]]
    frame_id: int
    timestamp: float

class AdaptiveImageProcessor:
    def __init__(self):
        self.brightness_history = deque(maxlen=10)
        self.optimal_params = {'brightness': 0, 'contrast': 1.0, 'gamma': 1.0}
        
    def analyze_brightness(self, image):
        """Görüntünün parlaklık seviyesini analiz et"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        # Histogram analizi
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        
        # Parlaklık metrikleri
        mean_brightness = np.mean(gray)
        std_brightness = np.std(gray)
        
        # Histogram dağılım analizi
        dark_pixels = np.sum(hist[0:85])  # Karanlık pikseller
        bright_pixels = np.sum(hist[170:256])  # Parlak pikseller
        mid_pixels = np.sum(hist[85:170])  # Orta ton pikseller
        
        total_pixels = gray.shape[0] * gray.shape[1]
        
        brightness_info = {
            'mean': mean_brightness,
            'std': std_brightness,
            'dark_ratio': dark_pixels / total_pixels,
            'bright_ratio': bright_pixels / total_pixels,
            'mid_ratio': mid_pixels / total_pixels
        }
        
        self.brightness_history.append(brightness_info)
        return brightness_info
    
    def calculate_optimal_params(self, brightness_info):
        """Parlaklık bilgisine göre optimal parametreleri hesapla"""
        mean_val = brightness_info['mean']
        bright_ratio = brightness_info['bright_ratio']
        dark_ratio = brightness_info['dark_ratio']
        
        # Çok parlak koşullar (güneşli hava)
        if mean_val > 180 or bright_ratio > 0.6:
            return {
                'brightness': -60,
                'contrast': 1.8,
                'gamma': 0.7,
                'method': 'bright_condition'
            }
        
        # Çok karanlık koşullar (kapalı hava)
        elif mean_val < 60 or dark_ratio > 0.7:
            return {
                'brightness': 40,
                'contrast': 2.2,
                'gamma': 1.4,
                'method': 'dark_condition'
            }
        
        # Orta koşullar
        else:
            return {
                'brightness': 0,
                'contrast': 1.5,
                'gamma': 1.0,
                'method': 'normal_condition'
            }
    
    def apply_gamma_correction(self, image, gamma):
        """Gamma düzeltmesi uygula"""
        invGamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        return cv2.LUT(image, table)
    
    def enhance_image(self, image):
        """Görüntüyü koşullara göre iyileştir"""
        brightness_info = self.analyze_brightness(image)
        params = self.calculate_optimal_params(brightness_info)
        
        # Temel ayarlamalar
        enhanced = cv2.convertScaleAbs(image, alpha=params['contrast'], beta=params['brightness'])
        
        # Gamma düzeltmesi
        if params['gamma'] != 1.0:
            enhanced = self.apply_gamma_correction(enhanced, params['gamma'])
        
        return enhanced, params['method']

class MultiMethodQRDetector:
    def __init__(self):
        self.detection_history = deque(maxlen=5)
        
    def preprocess_for_qr(self, image, method='adaptive'):
        """QR okuma için görüntü ön işleme"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        if method == 'adaptive':
            # Adaptif threshold - değişken ışık için ideal
            processed = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY, 15, 8
            )
            
        elif method == 'otsu':
            # Otsu threshold - bimodal histogramlar için
            _, processed = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
        elif method == 'clahe':
            # CLAHE - kontrast sınırlı adaptif histogram eşitleme
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
            processed = clahe.apply(gray)
            
        elif method == 'bilateral':
            # Bilateral filter - gürültü azaltırken kenarları korur
            processed = cv2.bilateralFilter(gray, 9, 75, 75)
            
        else:  # 'morphology'
            # Morfolojik işlemler
            kernel = np.ones((2,2), np.uint8)
            processed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
            processed = cv2.morphologyEx(processed, cv2.MORPH_OPEN, kernel)
        
        return processed
    
    def detect_qr_multi_method(self, image):
        """Çoklu yöntemle QR kodu tespit et"""
        methods = ['adaptive', 'otsu', 'clahe', 'bilateral', 'morphology']
        results = []
        
        for method in methods:
            try:
                processed = self.preprocess_for_qr(image, method)
                qr_codes = pyzbar.decode(processed)
                
                if qr_codes:
                    for qr in qr_codes:
                        # Güvenilirlik skoru hesapla
                        confidence = self.calculate_confidence(qr, processed)
                        
                        result = QRResult(
                            data=qr.data.decode('utf-8'),
                            confidence=confidence,
                            bbox=[(point.x, point.y) for point in qr.polygon],
                            frame_id=0,
                            timestamp=time.time()
                        )
                        results.append((result, method))
                        
            except Exception as e:
                continue
        
        return results
    
    def calculate_confidence(self, qr_code, processed_image):
        """QR kod güvenilirlik skoru hesapla"""
        # QR kodun etrafındaki bölgeyi al
        if qr_code.rect:
            x, y, w, h = qr_code.rect
            roi = processed_image[y:y+h, x:x+w]
            
            if roi.size > 0:
                # Kontrast analizi
                contrast = np.std(roi)
                
                # Kenar yoğunluğu
                edges = cv2.Canny(roi, 30, 150)
                edge_density = np.sum(edges > 0) / edges.size
                
                # Boyut faktörü
                size_factor = min(w, h) / 100.0
                
                # Genel güvenilirlik skoru
                confidence = (contrast / 50.0 + edge_density * 2 + size_factor) / 3.0
                return min(confidence, 1.0)
        
        return 0.5
    
    def get_best_detection(self, results):
        """En iyi tespit sonucunu seç"""
        if not results:
            return None
        
        # Güvenilirlik skoruna göre sırala
        sorted_results = sorted(results, key=lambda x: x[0].confidence, reverse=True)
        return sorted_results[0]

class KamikazeQRSystem:
    def __init__(self, camera_id=0):
        self.camera_id = camera_id
        self.cap = None
        self.processor = AdaptiveImageProcessor()
        self.detector = MultiMethodQRDetector()
        self.detection_callback = None
        self.frame_count = 0
        
        # Performans metrikleri
        self.fps_counter = deque(maxlen=30)
        self.detection_stats = {'total_frames': 0, 'successful_detections': 0}
    
    def process_frame(self, frame):
        """Frame işleme ana fonksiyonu"""
        start_time = time.time()
        
        # Adaptif görüntü iyileştirme
        enhanced_frame, condition = self.processor.enhance_image(frame)
        
        # QR kodu tespit et
        detection_results = self.detector.detect_qr_multi_method(enhanced_frame)
        
        # En iyi sonucu seç
        best_result = self.detector.get_best_detection(detection_results)
        
        # Performans metrikleri
        process_time = time.time() - start_time
        self.fps_counter.append(1.0 / max(process_time, 0.001))
        self.detection_stats['total_frames'] += 1
        
        if best_result:
            self.detection_stats['successful_detections'] += 1
            qr_result, method = best_result
            qr_result.frame_id = self.frame_count
            
            # Callback çağır
            if self.detection_callback:
                self.detection_callback(qr_result, enhanced_frame, condition, method)
        
        return enhanced_frame, best_result, condition
    
    def draw_overlay(self, frame, qr_result=None, condition="normal", stats=True):
        """Görüntü üzerine bilgi çiz"""
        overlay = frame.copy()
        
        # QR kodu varsa çerçeve çiz
        if qr_result:
            qr_data, method = qr_result
            points = np.array(qr_data.bbox, dtype=np.int32)
            cv2.polylines(overlay, [points], True, (0, 255, 0), 3)
            
            # QR verisi ve güven skoru
            cv2.putText(overlay, f"QR: {qr_data.data}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(overlay, f"Confidence: {qr_data.confidence:.2f}", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(overlay, f"Method: {method}", (10, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Sistem durumu
        if stats:
            # FPS
            current_fps = np.mean(self.fps_counter) if self.fps_counter else 0
            cv2.putText(overlay, f"FPS: {current_fps:.1f}", (10, frame.shape[0]-90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Işık koşulu
            color = (0, 255, 255) if condition == "bright_condition" else (255, 255, 0) if condition == "dark_condition" else (255, 255, 255)
            cv2.putText(overlay, f"Condition: {condition}", (10, frame.shape[0]-60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Başarı oranı
            success_rate = (self.detection_stats['successful_detections'] / 
                          max(self.detection_stats['total_frames'], 1)) * 100
            cv2.putText(overlay, f"Success: {success_rate:.1f}%", (10, frame.shape[0]-30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return overlay

# ==================== UCAK TESPIT SINIFLAR ====================

# Yapılandırma sabitleri
WEIGHTS_PATH = '/home/anil/Desktop/Yutpa4/models/best2.pt'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# GStreamer ayarları
USE_GSTREAMER = False
CAMERA_PIPELINE = (
    "udpsrc port=5600 buffer-size=2097152 ! "
    "application/x-rtp,media=video,encoding-name=H264,payload=96 ! "
    "rtph264depay ! h264parse ! "
    "decodebin ! "
    "videoconvert ! "
    "video/x-raw,format=BGR ! "
    "appsink name=sink sync=false max-buffers=3 drop=true"
)
VIDEO_FILE = 'iha4.mp4'

INPUT_SIZE_USER = 800
CONF_THRES = 0.4
IOU_THRES = 0.42

# ByteTrack parametreleri
TRACKER_MAX_AGE = 25
TRACKER_IOU_THRESHOLD = 0.5

# Gelişmiş kilitlenme parametreleri
MIN_STABILITY_FRAMES = 5
MAX_POSITION_MOVEMENT = 50
MIN_CONTINUOUS_DETECTION = 4.0
MIN_TARGET_AREA = 10
MAX_ASPECT_RATIO = 6.0
CONFIDENCE_WINDOW_SIZE = 10
MIN_AVG_CONFIDENCE = 0.4
MAX_CONFIDENCE_STD = 0.3

# TEKNOFEST 2025 Haberleşme Ayarları
SERVER_URL = "http://127.0.0.25:5000"
TAKIM_NUMARASI = 1
KULLANICI_ADI = "takimkadi"
SIFRE = "takimsifresi"

# Kilitlenme aşamaları
class LockingStages:
    SEARCHING = 0
    ACQUIRING = 1
    LOCKED = 2
    TRACKING = 3
    RE_ACQUIRING = 4

# TEKNOFEST 2025 Haberleşme Sınıfı
class TeknofestCommunication:
    def __init__(self, server_url, takim_numarasi, kullanici_adi, sifre):
        self.server_url = server_url
        self.takim_numarasi = takim_numarasi
        self.kullanici_adi = kullanici_adi
        self.sifre = sifre
        self.session = requests.Session()
        self.logged_in = False
        self.server_time_offset = 0
        self.last_telemetry_time = 0
        self.telemetry_interval = 1.0
        self.other_teams_data = []
        
        # GPS verisi için dummy değerler
        self.iha_enlem = 41.508775
        self.iha_boylam = 36.118335
        self.iha_irtifa = 38
        self.iha_dikilme = 0
        self.iha_yonelme = 0
        self.iha_yatis = 0
        self.iha_hiz = 0
        self.iha_batarya = 100
        self.iha_otonom = 1
    
    def login(self):
        """Sunucuya giriş yap"""
        try:
            login_data = {
                "kadi": self.kullanici_adi,
                "sifre": self.sifre
            }
            
            response = self.session.post(
                f"{self.server_url}/api/giris",
                json=login_data,
                timeout=5
            )
            
            if response.status_code == 200:
                self.logged_in = True
                print(f"✅ Başarıyla giriş yapıldı. Takım numarası: {response.text}")
                return True
            else:
                print(f"❌ Giriş başarısız: {response.status_code}")
                return False
                
        except Exception as e:
            print(f"❌ Giriş hatası: {e}")
            return False
    
    def get_server_time(self):
        """Sunucu saatini al"""
        try:
            response = self.session.get(f"{self.server_url}/api/sunucusaati", timeout=5)
            if response.status_code == 200:
                return response.json()
            return None
        except Exception as e:
            print(f"⚠️ Sunucu saati alınırken hata: {e}")
            return None
    
    def get_current_gps_time(self):
        """GPS saati formatında şu anki zaman"""
        now = datetime.utcnow()
        return {
            "saat": now.hour,
            "dakika": now.minute,
            "saniye": now.second,
            "milisaniye": now.microsecond // 1000
        }
    
    def send_telemetry(self, kilitlenme_durumu, hedef_bilgisi=None):
        """Telemetri verisi gönder"""
        if not self.logged_in:
            return None
            
        current_time = time.time()
        if current_time - self.last_telemetry_time < self.telemetry_interval:
            return None
            
        try:
            if kilitlenme_durumu and hedef_bilgisi:
                iha_kilitlenme = 1
                hedef_merkez_X = int(hedef_bilgisi.get('merkez_x', 0))
                hedef_merkez_Y = int(hedef_bilgisi.get('merkez_y', 0))
                hedef_genislik = int(hedef_bilgisi.get('genislik', 0))
                hedef_yukseklik = int(hedef_bilgisi.get('yukseklik', 0))
            else:
                iha_kilitlenme = 0
                hedef_merkez_X = 0
                hedef_merkez_Y = 0
                hedef_genislik = 0
                hedef_yukseklik = 0
            
            telemetry_data = {
                "takim_numarasi": self.takim_numarasi,
                "iha_enlem": self.iha_enlem,
                "iha_boylam": self.iha_boylam,
                "iha_irtifa": self.iha_irtifa,
                "iha_dikilme": self.iha_dikilme,
                "iha_yonelme": self.iha_yonelme,
                "iha_yatis": self.iha_yatis,
                "iha_hiz": self.iha_hiz,
                "iha_batarya": self.iha_batarya,
                "iha_otonom": self.iha_otonom,
                "iha_kilitlenme": iha_kilitlenme,
                "hedef_merkez_X": hedef_merkez_X,
                "hedef_merkez_Y": hedef_merkez_Y,
                "hedef_genislik": hedef_genislik,
                "hedef_yukseklik": hedef_yukseklik,
                "gps_saati": self.get_current_gps_time()
            }
            
            response = self.session.post(
                f"{self.server_url}/api/telemetri_gonder",
                json=telemetry_data,
                timeout=5
            )
            
            self.last_telemetry_time = current_time
            
            if response.status_code == 200:
                response_data = response.json()
                self.other_teams_data = response_data.get('konumBilgileri', [])
                return response_data
            else:
                print(f"⚠️ Telemetri gönderim hatası: {response.status_code}")
                return None
                
        except Exception as e:
            print(f"⚠️ Telemetri gönderim hatası: {e}")
            return None
    
    def send_lock_info(self, lock_end_time, is_autonomous=True):
        """Kilitlenme bilgisi gönder"""
        if not self.logged_in:
            return False
            
        try:
            lock_data = {
                "kilitlenmeBitisZamani": {
                    "saat": lock_end_time.hour,
                    "dakika": lock_end_time.minute,
                    "saniye": lock_end_time.second,
                    "milisaniye": lock_end_time.microsecond // 1000
                },
                "otonom_kilitlenme": 1 if is_autonomous else 0
            }
            
            response = self.session.post(
                f"{self.server_url}/api/kilitlenme_bilgisi",
                json=lock_data,
                timeout=5
            )
            
            if response.status_code == 200:
                print("✅ Kilitlenme bilgisi başarıyla gönderildi")
                return True
            else:
                print(f"❌ Kilitlenme bilgisi gönderim hatası: {response.status_code}")
                return False
                
        except Exception as e:
            print(f"❌ Kilitlenme bilgisi gönderim hatası: {e}")
            return False

# GStreamer Video Okuma Sınıfı
class GStreamerVideoCapture:
    def __init__(self, pipeline_str):
        self.pipeline_str = pipeline_str
        self.pipeline = None
        self.appsink = None
        self.is_opened = False
        
    def open(self):
        """GStreamer pipeline'ını başlat"""
        try:
            Gst.init(None)
            self.pipeline = Gst.parse_launch(self.pipeline_str)
            self.appsink = self.pipeline.get_by_name("sink")
            
            if not self.appsink:
                print("HATA: appsink bulunamadı!")
                return False
            
            ret = self.pipeline.set_state(Gst.State.PLAYING)
            if ret == Gst.StateChangeReturn.FAILURE:
                print("HATA: Pipeline başlatılamadı!")
                return False
            
            self.is_opened = True
            print("✅ GStreamer pipeline başarıyla başlatıldı")
            return True
            
        except Exception as e:
            print(f"❌ GStreamer başlatma hatası: {e}")
            return False
    
    def read(self, timeout_ns=500000000):
        """Frame oku"""
        if not self.is_opened or not self.appsink:
            return False, None
        
        try:
            sample = self.appsink.emit("try-pull-sample", timeout_ns)
            if not sample:
                return False, None
            
            buf = sample.get_buffer()
            caps = sample.get_caps()
            
            structure = caps.get_structure(0)
            width = structure.get_value('width')
            height = structure.get_value('height')
            
            success, mapinfo = buf.map(Gst.MapFlags.READ)
            if not success:
                return False, None
            
            frame_data = np.frombuffer(mapinfo.data, dtype=np.uint8)
            frame = frame_data.reshape((height, width, 3))
            
            buf.unmap(mapinfo)
            frame = frame.copy()
            
            return True, frame
            
        except Exception as e:
            print(f"❌ Frame okuma hatası: {e}")
            return False, None
    
    def release(self):
        """Pipeline'ı kapat"""
        if self.pipeline:
            self.pipeline.set_state(Gst.State.NULL)
            self.pipeline = None
        self.is_opened = False

# Gelişmiş confidence analiz sınıfı
class ConfidenceAnalyzer:
    def __init__(self, window_size=CONFIDENCE_WINDOW_SIZE):
        self.confidence_history = deque(maxlen=window_size)
        self.window_size = window_size
    
    def add_confidence(self, conf):
        self.confidence_history.append(conf)
    
    def is_confidence_stable(self, min_avg=MIN_AVG_CONFIDENCE, std_threshold=MAX_CONFIDENCE_STD):
        if len(self.confidence_history) < 5:
            return False
        
        conf_array = np.array(self.confidence_history)
        avg_conf = np.mean(conf_array)
        std_conf = np.std(conf_array)
        
        return avg_conf >= min_avg and std_conf <= std_threshold
    
    def get_trend(self):
        if len(self.confidence_history) < 3:
            return "unknown"
        
        recent = list(self.confidence_history)[-3:]
        if recent[-1] > recent[0]:
            return "increasing"
        elif recent[-1] < recent[0]:
            return "decreasing"
        else:
            return "stable"

# Gelişmiş kilitlenme sistemi
class AdvancedLockingSystem:
    def __init__(self, communication_system):
        self.stage = LockingStages.SEARCHING
        self.current_target = None
        self.lock_timer = 0.0
        self.acquire_timer = 0.0
        self.stability_counter = 0
        self.target_position_history = {}
        self.confidence_analyzers = {}
        self.lost_frames = 0
        self.lock_confirmed = False
        self.total_locks = 0
        self.lock_start_time = None
        self.lock_end_time = None
        self.communication = communication_system
        self.last_lock_sent = False
        
    def update_position_history(self, track_id, center_pos):
        """Hedef pozisyon geçmişini güncelle"""
        if track_id not in self.target_position_history:
            self.target_position_history[track_id] = deque(maxlen=15)
        
        self.target_position_history[track_id].append(center_pos)
    
    def update_confidence_history(self, track_id, confidence):
        """Hedef confidence geçmişini güncelle"""
        if track_id not in self.confidence_analyzers:
            self.confidence_analyzers[track_id] = ConfidenceAnalyzer()
        
        self.confidence_analyzers[track_id].add_confidence(confidence)
    
    def check_position_stability(self, track_id, threshold=MAX_POSITION_MOVEMENT):
        """Pozisyon kararliliği kontrol et"""
        if track_id not in self.target_position_history:
            return False
        
        positions = list(self.target_position_history[track_id])
        if len(positions) < MIN_STABILITY_FRAMES:
            return False
        
        movements = []
        for i in range(max(0, len(positions) - 8), len(positions) - 1):
            if i + 1 < len(positions):
                dx = positions[i+1][0] - positions[i][0]
                dy = positions[i+1][1] - positions[i][1]
                movements.append(np.sqrt(dx**2 + dy**2))
        
        if not movements:
            return False
        
        avg_movement = np.mean(movements)
        max_movement = max(movements) if movements else 0
        
        return avg_movement < threshold and max_movement < threshold * 2
    
    def check_confidence_stability(self, track_id):
        """Confidence kararlılığını kontrol et"""
        if track_id not in self.confidence_analyzers:
            return False
        
        return self.confidence_analyzers[track_id].is_confidence_stable()
    
    def validate_target_characteristics(self, bbox, confidence):
        """Hedef özelliklerini doğrula"""
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        area = width * height
        aspect_ratio = max(width, height) / max(min(width, height), 1)
        
        if area < MIN_TARGET_AREA:
            return False, "Çok küçük alan"
        
        if aspect_ratio > MAX_ASPECT_RATIO:
            return False, "Uygun olmayan en-boy oranı"
        
        if width < 20 or height < 20:
            return False, "Çok küçük boyut"
        
        if width > 320 or height > 240:
            return False, "Çok büyük boyut"
        
        return True, "Geçerli hedef"
    
    def get_current_target_info(self):
        """Mevcut hedef bilgilerini TEKNOFEST formatında döndür"""
        if not self.current_target or self.stage not in [LockingStages.LOCKED, LockingStages.TRACKING]:
            return None
            
        track_id = self.current_target.track_id
        if track_id in self.target_position_history:
            positions = list(self.target_position_history[track_id])
            if positions:
                last_pos = positions[-1]
                
                tlwh = self.current_target.tlwh
                x1, y1, w, h = map(int, tlwh)
                
                return {
                    'merkez_x': last_pos[0],
                    'merkez_y': last_pos[1],
                    'genislik': w,
                    'yukseklik': h
                }
        
        return None
    
    def update_locking_state(self, targets_in_area, best_target, frame_time, start_time):
        """Kilitlenme durumunu güncelle"""
        status_message = ""
        
        if self.stage == LockingStages.SEARCHING:
            if best_target:
                self.stage = LockingStages.ACQUIRING
                self.current_target = best_target
                self.acquire_timer = 0.0
                self.stability_counter = 0
                self.lock_start_time = datetime.utcnow()
                status_message = f"[ACQUIRING] Hedef ID {best_target.track_id} doğrulanıyor..."
        
        elif self.stage == LockingStages.ACQUIRING:
            self.acquire_timer += frame_time
            
            if not best_target or (self.current_target and 
                                   best_target.track_id != self.current_target.track_id):
                self.stage = LockingStages.SEARCHING
                self.current_target = None
                self.lock_start_time = None
                status_message = "[SEARCH] Hedef kayboldu, yeniden aranıyor..."
            else:
                track_id = self.current_target.track_id
                position_stable = self.check_position_stability(track_id)
                confidence_stable = self.check_confidence_stability(track_id)
                
                if position_stable and confidence_stable:
                    self.stability_counter += 1
                else:
                    self.stability_counter = 0
                
                if (self.acquire_timer >= MIN_CONTINUOUS_DETECTION and 
                    self.stability_counter >= MIN_STABILITY_FRAMES):
                    self.stage = LockingStages.LOCKED
                    self.lock_timer = 0.0
                    self.lock_confirmed = False
                    self.total_locks += 1
                    self.last_lock_sent = False
                    status_message = f"🔒 [LOCKED] Hedef ID {track_id} başarıyla kilitlendi!"
                else:
                    remaining_time = max(0, MIN_CONTINUOUS_DETECTION - self.acquire_timer)
                    remaining_frames = max(0, MIN_STABILITY_FRAMES - self.stability_counter)
                    status_message = (f"[ACQUIRING] Süre: {remaining_time:.1f}s, "
                                    f"Kararlılık: {remaining_frames} frame")
        
        elif self.stage == LockingStages.LOCKED or self.stage == LockingStages.TRACKING:
            self.lock_timer += frame_time
            
            if self.lock_timer >= 4.0 and not self.lock_confirmed:
                self.lock_confirmed = True
                elapsed_time = time.time() - start_time
                ms = int((elapsed_time * 1000) % 1000)
                s = int(elapsed_time) % 60
                m = int(elapsed_time // 60) % 60
                h = int(elapsed_time // 3600)
                kronometre = f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"
                status_message = f"✅ [CONFIRMED] Kilitlenme onaylandı! Zaman: {kronometre}"
                self.stage = LockingStages.TRACKING
            
            if not best_target or (self.current_target and 
                                   best_target.track_id != self.current_target.track_id):
                self.lost_frames += 1
                if self.lost_frames >= 15:
                    if not self.last_lock_sent:
                        self.lock_end_time = datetime.utcnow()
                        self.communication.send_lock_info(self.lock_end_time, is_autonomous=True)
                        self.last_lock_sent = True
                        print(f"📡 [TEKNOFEST] Kilitlenme bilgisi gönderildi: {self.lock_timer:.1f}s")
                    
                    self.stage = LockingStages.RE_ACQUIRING
                    status_message = f"🔍 [RE_ACQUIRING] Hedef kayboldu, yeniden aranıyor..."
            else:
                self.lost_frames = 0
                if self.stage == LockingStages.LOCKED:
                    status_message = f"🔒 [LOCKED] Süre: {self.lock_timer:.1f}s"
                else:
                    status_message = f"📍 [TRACKING] Aktif takip - {self.lock_timer:.1f}s"
        
        elif self.stage == LockingStages.RE_ACQUIRING:
            if best_target and (not self.current_target or 
                              best_target.track_id == self.current_target.track_id):
                self.stage = LockingStages.TRACKING
                self.lost_frames = 0
                self.last_lock_sent = False
                status_message = f"✅ [TRACKING] Hedef yeniden yakalandı!"
            elif best_target:
                self.stage = LockingStages.ACQUIRING
                self.current_target = best_target
                self.acquire_timer = 0.0
                self.lock_timer = 0.0
                self.lock_confirmed = False
                self.lock_start_time = datetime.utcnow()
                self.last_lock_sent = False
                status_message = f"🆕 [ACQUIRING] Yeni hedef ID {best_target.track_id}"
            else:
                self.lost_frames += 1
                if self.lost_frames >= 45:
                    self.stage = LockingStages.SEARCHING
                    self.current_target = None
                    self.lock_timer = 0.0
                    self.lock_confirmed = False
                    self.lock_start_time = None
                    self.lock_end_time = None
                    self.last_lock_sent = False
                    status_message = "🔍 [SEARCH] Hedef tamamen kayboldu, baştan aranıyor..."
        
        return status_message

# Memory yönetimi sınıfı
class MemoryManager:
    def __init__(self, max_history=100):
        self.max_history = max_history
    
    def cleanup_old_data(self, locking_system):
        """Eski verileri temizle"""
        if locking_system.current_target:
            active_id = locking_system.current_target.track_id
            
            to_remove = []
            for track_id in locking_system.target_position_history:
                if track_id != active_id:
                    to_remove.append(track_id)
            
            for track_id in to_remove:
                if len(locking_system.target_position_history) > 5:
                    del locking_system.target_position_history[track_id]
                    if track_id in locking_system.confidence_analyzers:
                        del locking_system.confidence_analyzers[track_id]

# ByteTrack durumu kontrol fonksiyonu
def check_bytetrack_status(online_targets):
    """ByteTrack'in düzgün çalışıp çalışmadığını kontrol et"""
    if not online_targets:
        return False, "Takip edilen hedef yok"
    
    track_ids = [t.track_id for t in online_targets]
    if len(set(track_ids)) != len(track_ids):
        return False, "Duplikat hedef ID'leri tespit edildi"
    
    for target in online_targets:
        tlwh = target.tlwh
        if any(v < 0 for v in tlwh):
            return False, "Negatif koordinat değerleri"
        
        if tlwh[2] <= 0 or tlwh[3] <= 0:
            return False, "Geçersiz hedef boyutları"
    
    return True, f"{len(online_targets)} hedef aktif olarak takip ediliyor"

# Args sınıfı
class Args:
    pass

def calc_yaw_pitch(cx, cy, frame_width, frame_height, H_FOV_DEG, V_FOV_DEG, cam_yaw_offset=0.0, cam_pitch_offset=0.0):
    """Hedef merkezinin yaw ve pitch açılarını hesaplar"""
    center_x = frame_width / 2
    center_y = frame_height / 2

    dx = (cx - center_x) / center_x
    dy = (cy - center_y) / center_y

    yaw = dx * (H_FOV_DEG / 2) + cam_yaw_offset
    pitch = -dy * (V_FOV_DEG / 2) + cam_pitch_offset

    return yaw, pitch

def is_in_target_area(cx, cy, vx1, vy1, vx2, vy2):
    """Hedefin kırmızı kutu içinde olup olmadığını kontrol eder"""
    return vx1 <= cx <= vx2 and vy1 <= cy <= vy2

def calculate_yaw_error(cx, cy, frame_width, frame_height, H_FOV_DEG=60.0):
    """Hedef merkez için yaw hatasını hesaplar"""
    center_x = frame_width / 2
    dx = (cx - center_x) / center_x
    yaw_error = abs(dx * (H_FOV_DEG / 2))
    return yaw_error

def select_best_target(online_targets, frame_width, frame_height, vx1, vy1, vx2, vy2, dets, 
                      locking_system, H_FOV=60.0):
    """Gelişmiş hedef seçimi"""
    targets_in_area = []
    
    for t in online_targets:
        tlwh = t.tlwh
        tid = t.track_id
        x1, y1, w, h = map(int, tlwh)
        x2, y2 = x1 + w, y1 + h
        cx, cy = x1 + w // 2, y1 + h // 2
        
        if is_in_target_area(cx, cy, vx1, vy1, vx2, vy2):
            confidence = 0.0
            for det in dets:
                dx1, dy1, dx2, dy2, dconf = det
                if abs(cx - (dx1 + dx2)/2) < 20 and abs(cy - (dy1 + dy2)/2) < 20:
                    confidence = dconf
                    break
            
            is_valid, validation_msg = locking_system.validate_target_characteristics(
                (x1, y1, x2, y2), confidence
            )
            
            if not is_valid:
                continue
            
            locking_system.update_position_history(tid, (cx, cy))
            locking_system.update_confidence_history(tid, confidence)
            
            yaw_error = calculate_yaw_error(cx, cy, frame_width, frame_height, H_FOV)
            
            targets_in_area.append({
                'target': t,
                'center': (cx, cy),
                'yaw_error': yaw_error,
                'confidence': confidence,
                'track_id': tid,
                'bbox': (x1, y1, x2, y2),
                'validation_msg': validation_msg,
                'position_stable': locking_system.check_position_stability(tid),
                'confidence_stable': locking_system.check_confidence_stability(tid)
            })
    
    if not targets_in_area:
        return None, []
    
    def target_score(target_info):
        score = 0.0
        
        yaw_score = max(0, 1.0 - (target_info['yaw_error'] / 30.0))
        score += yaw_score * 0.4
        
        conf_score = min(1.0, target_info['confidence'])
        score += conf_score * 0.25
        
        if target_info['position_stable']:
            score += 0.2
        
        if target_info['confidence_stable']:
            score += 0.15
        
        if (locking_system.current_target and 
            target_info['track_id'] == locking_system.current_target.track_id):
            score += 0.1
        
        return score
    
    best_target_info = max(targets_in_area, key=target_score)
    
    return best_target_info['target'], targets_in_area

def draw_status(frame, detections, H_FOV=60.0, V_FOV=45.0):
    """Frame üzerine uçak durumu çizer"""
    if len(detections) > 0:
        for x1, y1, x2, y2, track_id in detections:
            x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))

            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            yaw, pitch = calc_yaw_pitch(
                cx, cy, frame.shape[1], frame.shape[0], H_FOV, V_FOV
            )

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

    return frame

def load_model(weights_path, device):
    """YOLOv7 modelini güvenli bir şekilde yüklemek için çok aşamalı strateji."""
    try:
        from models.experimental import attempt_load
        print("attempt_load bulundu, yükleniyor...")
        m = attempt_load(weights_path, map_location=device)
        print("Model yüklendi (attempt_load).")
        return m
    except Exception as e:
        print("attempt_load başarısız:", e)

    try:
        print("torch.load weights_only=True deneme...")
        chk = torch.load(weights_path, map_location=device, weights_only=True)
        if isinstance(chk, dict) and 'model' in chk:
            m = chk['model']
        else:
            m = chk
        print("weights_only=True ile yüklendi.")
        return m
    except Exception as e:
        print("weights_only=True başarısız:", e)

    try:
        print("Son çare: torch.load weights_only=False...")
        chk = torch.load(weights_path, map_location=device, weights_only=False)
        if isinstance(chk, dict) and 'model' in chk:
            m = chk['model']
        else:
            m = chk
        print("weights_only=False ile yüklendi.")
        return m
    except Exception as e:
        print("weights_only=False başarısız:", e)
        traceback.print_exc()
        raise RuntimeError("Model yüklenemedi.") from e

# ==================== ALGORITMA FONKSİYONLARI ====================

def qr_detector(frame, qr_system):
    """QR algoritması"""
    # QR frame işleme
    enhanced_frame, qr_result, condition = qr_system.process_frame(frame)
    
    # Overlay çiz
    display_frame = qr_system.draw_overlay(enhanced_frame, qr_result, condition)
    
    return display_frame

def airplane_detector(frame, model, tracker, locking_system, communication, memory_manager, 
                     frame_count, start_time):
    """Uçak algoritması"""
    try:
        # Frame'i işleme çözünürlüğüne büyüt
        PROCESS_WIDTH = 1920
        PROCESS_HEIGHT = 1080
        process_frame = cv2.resize(frame, (PROCESS_WIDTH, PROCESS_HEIGHT))
        
        # YOLO ön işleme
        stride = 32
        INPUT_SIZE = ((INPUT_SIZE_USER + stride - 1) // stride) * stride
        
        img = letterbox(process_frame, (INPUT_SIZE, INPUT_SIZE), stride=stride, auto=True)[0]
        img = img[:, :, ::-1].transpose(2, 0, 1)
        img = np.ascontiguousarray(img)
        img_tensor = torch.from_numpy(img).to(DEVICE).float() / 255.0
        if img_tensor.ndimension() == 3:
            img_tensor = img_tensor.unsqueeze(0)
        
        # Çıkarım
        with torch.no_grad():
            preds = model(img_tensor)
            if isinstance(preds, (list, tuple)):
                pred = preds[0]
            else:
                pred = preds
            
            outputs = non_max_suppression(pred, CONF_THRES, IOU_THRES)[0]
        
        # Koordinat ölçekleme
        if outputs is not None and len(outputs):
            outputs[:, :4] = scale_coords(img_tensor.shape[2:], outputs[:, :4], process_frame.shape).round()
            
            dets = []
            for *xyxy, conf, cls in outputs.cpu().numpy():
                x1, y1, x2, y2 = map(int, xyxy)
                dets.append([x1, y1, x2, y2, float(conf)])
            dets = np.array(dets)
        else:
            dets = np.empty((0, 5))
        
        # ByteTrack takip
        try:
            online_targets = tracker.update(dets, [process_frame.shape[0], process_frame.shape[1]],
                                           [process_frame.shape[0], process_frame.shape[1]])
        except Exception as e:
            print(f"❌ tracker.update hatası: {e}")
            online_targets = []
        
        # Görsel referans alanı
        x_margin = int(PROCESS_WIDTH * 0.25)
        y_margin = int(PROCESS_HEIGHT * 0.10)
        vx1, vy1 = x_margin, y_margin
        vx2, vy2 = PROCESS_WIDTH - x_margin, PROCESS_HEIGHT - y_margin
        
        # Gelişmiş hedef seçimi
        best_target, targets_in_area = select_best_target(
            online_targets, PROCESS_WIDTH, PROCESS_HEIGHT, vx1, vy1, vx2, vy2, dets, 
            locking_system
        )
        
        # Kilitlenme sistemi güncelleme
        frame_time = 1.0 / 30.0
        status_message = locking_system.update_locking_state(targets_in_area, best_target, frame_time, start_time)
        
        # Konsol mesajı yazdır
        if status_message:
            print(f"Frame {frame_count}: {status_message}")
        
        # TEKNOFEST telemetri gönderimi
        is_locked = locking_system.stage in [LockingStages.LOCKED, LockingStages.TRACKING]
        target_info = locking_system.get_current_target_info() if is_locked else None
        
        if communication.logged_in:
            telemetry_response = communication.send_telemetry(is_locked, target_info)
            if telemetry_response:
                other_teams = communication.other_teams_data
                if frame_count % 300 == 0 and other_teams:
                    print(f"📡 Diğer takım sayısı: {len(other_teams)}")
        
        # Memory yönetimi
        if frame_count % 60 == 0:
            memory_manager.cleanup_old_data(locking_system)
        
        # Görselleştirme için frame'i video çözünürlüğüne çevir
        VIDEO_WIDTH = 640
        VIDEO_HEIGHT = 480
        scale_x = VIDEO_WIDTH / PROCESS_WIDTH
        scale_y = VIDEO_HEIGHT / PROCESS_HEIGHT
        
        display_frame = cv2.resize(process_frame, (VIDEO_WIDTH, VIDEO_HEIGHT))
        
        # Koordinatları video çözünürlüğüne dönüştür
        video_vx1 = int(vx1 * scale_x)
        video_vy1 = int(vy1 * scale_y)
        video_vx2 = int(vx2 * scale_x)
        video_vy2 = int(vy2 * scale_y)
        
        # Kırmızı referans dikdörtgeni çiz
        cv2.rectangle(display_frame, (video_vx1, video_vy1), (video_vx2, video_vy2), (0, 0, 255), 2)
        
        # Kırmızı kutu dışındaki hedefleri gri kutuyla göster
        for t in online_targets:
            tlwh = t.tlwh
            tid = t.track_id
            x1, y1, w, h = map(int, tlwh)
            cx, cy = x1 + w // 2, y1 + h // 2
            
            video_x1 = int(x1 * scale_x)
            video_y1 = int(y1 * scale_y)
            video_x2 = int((x1 + w) * scale_x)
            video_y2 = int((y1 + h) * scale_y)
            
            if not is_in_target_area(cx, cy, vx1, vy1, vx2, vy2):
                cv2.rectangle(display_frame, (video_x1, video_y1), (video_x2, video_y2), (120, 120, 120), 1)
        
        # Kırmızı kutu içindeki hedefleri göster
        detections_for_display = []
        current_target_id = locking_system.current_target.track_id if locking_system.current_target else None
        
        for target_info in targets_in_area:
            t = target_info['target']
            x1, y1, x2, y2 = target_info['bbox']
            tid = target_info['track_id']
            
            video_x1 = int(x1 * scale_x)
            video_y1 = int(y1 * scale_y)
            video_x2 = int(x2 * scale_x)
            video_y2 = int(y2 * scale_y)
            
            if tid == current_target_id:
                detections_for_display.append((video_x1, video_y1, video_x2, video_y2, tid))
        
        # draw_status fonksiyonunu çağır
        display_frame = draw_status(display_frame, detections_for_display)
        
        # TEKNOFEST haberleşme durumu
        connection_status = "BAGLIDIR" if communication.logged_in else "BAGLI DEGIL"
        connection_color = (0, 255, 0) if communication.logged_in else (0, 0, 255)
        
        return display_frame
        
    except Exception as e:
        cv2.putText(frame, f"Ucak Tespit - Hata: {str(e)[:30]}", (50, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return frame

# ==================== KOMUT DİNLEYİCİSİ ====================

def command_listener():
    """Komut dinleyici thread"""
    global mode, running
    while running:
        try:
            cmd = input("Komut gir (kamikaze / ucaktespit / q): ").strip().lower()
            if cmd == "kamikaze":
                mode = "kamikaze"
                print("[INFO] Mode: Kamikaze (QR)")
            elif cmd == "ucaktespit":
                mode = "ucaktespit"
                print("[INFO] Mode: Uçak Tespit")
            elif cmd == "q":
                running = False
                print("[INFO] Çıkış yapılıyor...")
        except EOFError:
            break
        except Exception as e:
            print(f"Komut işleme hatası: {e}")

# ==================== QR CALLBACK ====================

def qr_detection_callback(qr_result, frame, condition, method):
    """QR tespit edildiğinde çağrılacak fonksiyon"""
    print(f"QR Tespit Edildi!")
    print(f"  Veri: {qr_result.data}")
    print(f"  Güven: {qr_result.confidence:.3f}")
    print(f"  Yöntem: {method}")
    print(f"  Koşul: {condition}")
    print(f"  Zaman: {time.strftime('%H:%M:%S', time.localtime(qr_result.timestamp))}")
    print("-" * 50)

# ==================== ANA PROGRAM ====================

def main():
    """Ana fonksiyon"""
    global running, mode
    
    print("🚁 Entegre İHA Sistemi Başlatılıyor...")
    print("📋 Modlar:")
    print("   - kamikaze: QR kod okuma sistemi")
    print("   - ucaktespit: Uçak tespit ve takip sistemi")
    print("🎮 Kontroller:")
    print("   - ESC: Çıkış")
    print("   - s: Ekran görüntüsü")
    print("   - Terminal'den komut: kamikaze / ucaktespit / q")
    
    # Sistem bileşenleri
    qr_system = None
    model = None
    tracker = None
    locking_system = None
    communication = None
    memory_manager = None
    
    # Kamera başlatma
    cap = None
    
    try:
        # Komut dinleyici thread başlat
        t = threading.Thread(target=command_listener, daemon=True)
        t.start()
        
        print("[INFO] Başlangıç modu: Kamikaze (QR)")
        
        # QR sistemi başlat
        qr_system = KamikazeQRSystem(camera_id=0)
        qr_system.detection_callback = qr_detection_callback
        
        # Sayaçlar
        frame_count = 0
        start_time = time.time()
        prev_time = time.time()
        
        while running:
            # Kamera kontrolü ve başlatma
            if cap is None:
                if mode == "ucaktespit" and USE_GSTREAMER:
                    print("📹 GStreamer kamera başlatılıyor...")
                    cap = GStreamerVideoCapture(CAMERA_PIPELINE)
                    if not cap.open():
                        print("❌ GStreamer başlatılamadı, web kamerası moduna geçiliyor...")
                        cap = cv2.VideoCapture(0)
                        USE_GSTREAMER = False
                else:
                    print("📹 Web kamerası başlatılıyor...")
                    cap = cv2.VideoCapture(0)
                    
                # Kamera ayarları
                if not USE_GSTREAMER:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                    if mode == "kamikaze":
                        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
                        cap.set(cv2.CAP_PROP_EXPOSURE, -6)
            
            # Uçak tespit sistemi başlatma
            if mode == "ucaktespit" and model is None:
                print("🤖 Uçak tespit modeli yükleniyor...")
                model = load_model(WEIGHTS_PATH, DEVICE)
                
                if isinstance(model, dict):
                    raise RuntimeError("Yalnızca state_dict yüklendi, model objesi bekleniyor.")
                
                model = model.float().to(DEVICE)
                model.eval()
                
                # ByteTracker başlat
                args = Args()
                args.track_thresh = CONF_THRES
                args.track_buffer = TRACKER_MAX_AGE
                args.match_thresh = TRACKER_IOU_THRESHOLD
                args.mot20 = False
                
                tracker = BYTETracker(args, frame_rate=25)
                
                # TEKNOFEST haberleşme
                communication = TeknofestCommunication(SERVER_URL, TAKIM_NUMARASI, KULLANICI_ADI, SIFRE)
                if not communication.login():
                    print("⚠️ UYARI: Sunucuya giriş yapılamadı. Offline modda çalışılıyor.")
                
                locking_system = AdvancedLockingSystem(communication)
                memory_manager = MemoryManager()
                
                print("✅ Uçak tespit sistemi hazır")
            
            # Frame oku
            if USE_GSTREAMER and mode == "ucaktespit":
                ret, frame = cap.read()
            else:
                ret, frame = cap.read()
            
            if not ret:
                if USE_GSTREAMER:
                    print("❌ Frame alınamadı, yeniden deneniyor...")
                    continue
                else:
                    print("📹 Kamera bağlantısı kesildi")
                    break
            
            frame_count += 1
            
            # Algoritma seçimi
            if mode == "kamikaze":
                display_frame = qr_detector(frame, qr_system)
            elif mode == "ucaktespit":
                display_frame = airplane_detector(frame, model, tracker, locking_system, communication, memory_manager, frame_count, start_time)
            else:
                display_frame = frame
            
            # Görüntüyü ekrana yansıtma
            cv2.imshow("TEKNOFEST IHA Sistemi", display_frame)
            
            # Tuş kontrolleri
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord('q'):  # ESC veya 'q' tuşu ile çıkış
                running = False
                break
            elif key == ord('s'):  # 's' tuşu ile ekran görüntüsü alma
                cv2.imwrite(f"screenshot_{int(time.time())}.jpg", display_frame)
                print("📸 Ekran görüntüsü kaydedildi.")

    except KeyboardInterrupt:
        print("\n[INFO] Program kullanıcı tarafından durduruldu (Ctrl+C).")
    except Exception as e:
        print(f"\n[ERROR] Sistem çalışırken beklenmeyen bir hata oluştu: {e}")
        traceback.print_exc()
    finally:
        print("[INFO] Sistem kapatılıyor, kaynaklar serbest bırakılıyor...")
        running = False
        
        # Kamera kaynaklarını güvenli şekilde serbest bırak
        if cap is not None:
            if mode == "ucaktespit" and USE_GSTREAMER and hasattr(cap, 'release'):
                cap.release()
            else:
                cap.release()
                
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()