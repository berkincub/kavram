# Kavram

![Kavram](desktop/src/brand.svg)

**Review IFC building models and replay fault-detection time series locally.**

[Türkçe](#türkçe) · [English](#english)

Kavram is a Windows-first desktop prototype for replaying building fault
scenarios against IFC models. It is a research tool, not a certified building
management system, and it does not connect to or control physical equipment.

## Türkçe

### İlk 10 dakika

Lisans koşulları uyarınca kurulum dosyasını çalıştırmak için de önceden yazılı
izin gerekir; indirme tek başına kullanım izni vermez.

Windows kullanıcısı [Releases](https://github.com/berkincub/kavram/releases/latest)
bölümünden Kavram Windows `.exe` kurulum dosyasını indirir. Kurulum bitince
masaüstündeki **Kavram** uygulamasını açar; Python ortamı veya kaynak kod
gerekmez.

1. **Proje seçin:** Hazır sentetik örneği açın veya kendi IFC modelinizi
   (`.ifc`) ve zaman serisi veri setinizi (`.csv`) yükleyin. Brick semantik
   dosyası (`.ttl`) isteğe bağlıdır. Demo için dosya gerekmez.
2. **Eşleştirin:** IFC modeli 3B görünümde açılır. `Suggest matches` sensör ve
   ekipman eşleştirmeleri önerir; eşleştirmeleri listeden düzenleyebilirsiniz.
3. **Veri setini işleyin:** `Process dataset` kayıtları ilk satırdan
   son satıra işler ve tamamlandığında durur. Hız seçilebilir; fiziksel
   aktüasyon yapılmaz.
4. **Bulguları inceleyin:** Sonuç ekranı anomali sinyali bulunan satırları, oranı,
   izlenen sensör sayısını ve zaman aralığını verir. Etiketli doğruluk verisi
   yoksa yanlış alarm oranı; doğrulanmış karşı-olgusal model yoksa enerji
   tasarrufu tahmin edilmez.

Dosyalar ve son projeler bu bilgisayarda kalır; uygulama buluta yükleme yapmaz.
IFC dosyaları en fazla 100 MB, CSV dosyaları 200 MB, TTL dosyaları 10 MB olabilir.
CSV başlıklarında `timestamp`, `time`, `date` veya `datetime` sütunu ve en az
bir sayısal sensör sütunu bulunmalıdır. İşleme sınırı 1.000.000 sensör
okumasıdır.

### Yerel anlatıcı (isteğe bağlı)

Sonuç ekranındaki anlatıcı düğmesi yalnızca yerel Ollama kurulumuna istek
gönderir. Ollama ve Qwen modelini ayrıca kurup indirmeniz gerekir:

```bash
ollama pull qwen2.5:7b
```

Model indirimi Kavram kurulumuna dahil değildir. Anlatıcı kullanılamazsa temel
simülasyon ve sonuçlar çalışmaya devam eder.

### Geliştirici kurulumu

Masaüstü uygulamasını yerel geliştirme modunda çalıştırmak için Node.js 20.11+,
Rust ve Windows'ta WebView2 gerekir:

```bash
cd desktop
npm ci
npm run tauri dev
```

Ön yüz testleri ve üretim derlemesi:

```bash
npm test
npm run build
```

Python araştırma modülleri Python 3.10+ ile ayrıca kullanılabilir. Tam Python
bağımlılık kurulumu PyTorch içerdiğinden büyüktür:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest -q
```

### Güvenlik ve kapsam

Kavram sertifikalı bir BMS veya arıza teşhis sistemi değildir; gerçek tesis
kontrolünde kullanmayın. Masaüstü uygulamasındaki anomali sinyalleri istatistiksel
aykırı değer taramasıdır, arıza teşhisi veya müdahale değildir. Qwen özeti yerel
ve isteğe bağlıdır. Eski Python araştırma modülleri masaüstü uygulamasından
ayrıdır; bazıları MQTT ve deneysel kontrol kodu içerir ve gerçek tesislerde
kullanılmamalıdır.

### Lisans

Kavram'ın birinci taraf kaynak kodu ve belgeleri **All rights reserved**
koşulundadır. Kaynağın görüntülenmesi dışında kullanım, kopyalama, değiştirme
ve dağıtım için önceden yazılı izin gerekir. Ticari kullanım ayrı bir yazılı
lisans gerektirir. Ayrıntılar için [`LICENSE`](LICENSE) ve
[`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md) dosyalarına bakın.

Depodaki LBNL/ORNL veri kümeleri ve üçüncü taraf bağımlılıkları bu lisansın
kapsamında değildir; kendi hak sahiplerinin koşulları geçerlidir. Veri
kullanım koşullarını dağıtım veya ticari kullanımdan önce doğrulayın.

## English

### Your first 10 minutes

The proprietary license also requires prior written permission to run the
installer; downloading it does not grant permission to use the application.

On Windows, download the Kavram Windows `.exe` installer from
[Releases](https://github.com/berkincub/kavram/releases/latest). Install and
open the **Kavram** desktop app. No Python environment or source checkout is
needed.

1. **Select a project:** Open the synthetic sample, or load your own IFC
   model (`.ifc`) and time-series dataset (`.csv`). A Brick semantics file
   (`.ttl`) is optional. The demo needs no files.
2. **Map equipment:** The IFC model opens in the interactive 3D view. `Suggest
   matches` proposes sensor-to-equipment mappings; edit mappings as needed.
3. **Process the dataset:** `Process dataset` processes records from
   first row to last and stops at completion. Playback speed is configurable;
   physical equipment is not actuated.
4. **Review results:** The results summary reports rows with anomaly signals, their
   rate, monitored sensor count, and the observed time span. False-alarm rate
   requires labeled ground truth; energy savings requires a validated
   counterfactual, so neither is guessed.

Files and recent projects stay on this computer; the app does not upload them.
IFC files are limited to 100 MB, CSV to 200 MB, and TTL to 10 MB. A CSV needs a
`timestamp`, `time`, `date`, or `datetime` column and at least one numeric
sensor column. The replay is limited to 1,000,000 sensor readings.

### Optional local narrator

The results-screen narrator sends requests only to a local Ollama installation.
Install Ollama and download Qwen separately if you choose to use it:

```bash
ollama pull qwen2.5:7b
```

The model download is not bundled with Kavram. Dataset processing and results
work without the local summary.

### Developer setup

Local desktop development requires Node.js 20.11+, Rust, and WebView2 on Windows:

```bash
cd desktop
npm ci
npm run tauri dev
```

Run frontend tests and the production asset build:

```bash
npm test
npm run build
```

The separate Python research modules support Python 3.10+. The full Python
dependency set includes PyTorch and can be large:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest -q
```

### Safety and scope

Kavram is not a certified building management or fault-diagnosis system; do not
use it to control live facilities. The built-in sample uses synthetic
time-series data. User-data anomaly signals are statistical outlier screening,
not diagnosis or intervention. The optional Qwen summary runs through a local
Ollama installation. The legacy Python research modules are not part of the
desktop application; some contain MQTT and experimental control code and must
not be used with live equipment.

### License

Kavram's first-party source code and documentation are **All rights reserved**.
Viewing the source does not grant rights to use, copy, modify, or distribute it.
Prior written permission is required for those activities; commercial use
requires a separate written license. See [`LICENSE`](LICENSE) and
[`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md).

The LBNL/ORNL datasets and third-party dependencies in this repository are not
covered by this notice. Their respective rights holders' terms apply. Verify
dataset terms before redistribution or commercial use.
