# INFERENCE_ENGINE MAS Facility Platform - Proje Durum Raporu

> Arşivlenmiş durum raporudur. Eski düz paket yapısını anlatır ve güncel proje
> durumu olarak değerlendirilmemelidir.

Bu rapor, projedeki bileşenlerin anlık durumunu, tamamen bitmiş ve aktif olarak çalışan kısımları ile henüz geliştirilme/test aşamasında olan kısımlarını özetlemektedir.

## ✅ Tamamlanmış ve Çalışan Modüller

### 1. MAS Çekirdek Orkestrasyonu (`mas_launch.py`)
* Çoklu süreç (multi-process) mimarisi aktif. Alt sistemleri (Adversarial Simulator, Inference Engine, Semantic Governor) eş zamanlı olarak başarıyla ayağa kaldırıyor.
* IPC (Inter-Process Communication) veri yapıları ve kuyruk mekanizmaları düzgün çalışıyor.

### 2. Semantic Governor (`semantic_governor/`)
* **Tamamen Aktif.** Semantic mantıksal işlemler, Knowledge Graph güncellemeleri ve `powerbi_feed.csv` raporlarının üretimi sorunsuz çalışıyor. 
* Local LLM (Ollama) entegrasyonunda daha önce olan `--n-events` sınırı 100'e takılma durumu script üzerinden istenildiği gibi genişletilebilir durumda.

### 3. Agent Karar Motoru & CrewAI (`defender_agent/agents_core.py`)
* **Tamamen Aktif.** SENTINEL, CURATOR, OPTIMIZER ve DIRECTOR ajanları tanımlanmış durumda. 
* CrewAI 3 katmanlı LLM fallback mekanizması çalışıyor. Sizin sisteminize uygun olan `"qwen2.5:1.5b"` LLM ayarı sisteme entegre edildi ve 404 hatası giderildi.
* PyTorch CUDA / CPU tespiti yapılıyor, anomali skorları üzerinden dinamik Z-Skoru hesaplamaları ve aciliyet belirleme mantığı (Fire Emergency Protocol) kurulmuş durumda.

### 4. Masaüstü Arayüzü - Facility OS (`defender_agent/app/`)
Masaüstü uygulaması (CustomTkinter) büyük ölçüde tamamlanmış ve modüler panellere ayrılmış durumda:
* **IFC Panel (`ifc_panel.py`):** Sürükle-bırak ile `.ifc` dosyalarını alabiliyor, arka planda (UI'ı kilitlemeden) `pyvista` ile 3D görselleştirme (rendering) yapabiliyor. Tesis ve odalar arası grafik çıkartılıyor.
* **ACPS_V5 Panel (`acps_v5_panel.py`):** Ajan (CrewAI) konsolu tasarımı tamamlanmış, eksik `out_semantic_governor` hatası giderilmiş ve ACPS_V5 görev kontrol paneli bağlanmış durumda.
* **Arka Plan Süreçleri (`threads.py`):** 
  * `SensorMonitorThread`: Simüle edilmiş veya gerçek sensör verilerini SQLite veri tabanına işliyor.
  * `MQTTBridgeThread`: Dış dünyadan MQTT mesajlarını dinleme altyapısı hazır (`paho-mqtt` yoksa sistemi çökertmiyor, uyarı veriyor).
  * `MaintenanceWatchdog`: Olası hataları (anomali skoru artışlarını) izleyip bakım biletlerini (maintenance tickets) otomatik oluşturuyor.

---

## 🚧 Geliştirilme Aşamasında / Yarım Olan Modüller

### 1. Mas Orchestrator (`mas_orchestrator/`)
* README dosyasında belirtildiği üzere burası şu anda bir Ar-Ge/Araştırma modülü (`Optional orchestrator research modules`). Otonom sistemlerin daha karmaşık karar süreçleri için rezerv edilmiş, ancak temel akış (mas_launch) şu an bu klasöre bağımlı değil.

### 2. Adversarial Simulator (`adversarial_simulator/`)
* STPA-based saldırı vektörleri (`stpa_engine.py`) ve False Data Injection Attack (`fdia_engine.py`) mantığı kurulmuş ancak şu an çoğunlukla *mocker* (test verisi üreten) olarak kullanılıyor. Gerçek dünya cihazlarına bağlı kapalı döngü (closed-loop) otonom kırmızı takım (red-team) testleri henüz tam bağlanmamış veya iyileştirmeye açık.

### 3. Model Eğitimi (Legacy Path)
* `defender_agent/main.py` içerisindeki `--mode train` (modeli baştan eğitme) seçenekleri mevcut ancak eski yapıdan kalma. Sistem şu an daha çok hazır modelleri (Inference) kullanıp CrewAI üzerinden iş süreçlerini işletmeye odaklanmış durumda. 

### 4. Sensör ve IoT (Donanım) Canlı Bağlantıları
* Arayüzdeki MQTT altyapısı şu an `localhost:1883` üzerinden dinleme yapıyor ve kodlar içinde "Simulated" veriler yoğunlukta kullanılıyor (Örn: `threads.py` içindeki rastgele sensör sürüklenmeleri). Gerçek cihazlar (örn. Bosch BME680 sensörleri vb.) bağlandığında yaşanacak edge-case durumları için prodüksiyon testleri gerekecek.

---

## 🚀 Sonraki Adım Önerisi
Gördüğüm kadarıyla yazılım mimarisi, AI ajanları ve masaüstü arayüzü birbirine tam olarak bağlanmış, **bütünleşik çalışan bir sistemimiz var**. Önceki seanslardan kalan iki küçük hatayı (Arayüz değişkeni ve LLM model adı) da temizlediğimiz için sistem teste hazır durumda. 

Dilerseniz `Manual Mission` tetikleyerek ajanların performansını deneyebilir veya projede eksik gördüğünüz spesifik bir panel/fonksiyon varsa hemen geliştirmeye başlayabiliriz. Nasıl ilerleyelim?
