# Kavram

![Kavram](desktop/src/brand.svg)

**Bring a building model and its fault data into one local simulation.**

[Türkçe](#türkçe) · [English](#english)

Kavram is a Windows-first desktop prototype for replaying building fault
scenarios against IFC models. It is a research tool, not a certified building
management system, and it does not connect to or control physical equipment.

## Türkçe

### İlk 10 dakika

Windows kullanıcısı [Releases](https://github.com/berkincub/kavram/releases/latest)
bölümünden Kavram Windows `.exe` kurulum dosyasını indirir. Kurulum bitince
masaüstündeki **Kavram** uygulamasını açar; Python ortamı veya kaynak kod
gerekmez.

1. **Arena seçin:** Hazır sentetik demo binasını açın veya kendi IFC modelinizi
   (`.ifc`) ve zaman serisi veri setinizi (`.csv`) yükleyin. Brick semantik
   dosyası (`.ttl`) isteğe bağlıdır. Demo için dosya gerekmez.
2. **Eşleştirin:** IFC modeli 3B görünümde açılır. `Suggest matches` otomatik
   eşleştirme önerir; eşleşmeleri listeden elle değiştirebilirsiniz.
3. **Oynatın:** `Start finite simulation` veri setini baştan sona işler. Akış
   son satırda durur; döngüye girmez. Hız seçilebilir ve fiziksel aktüasyon
   yapılmaz.
4. **Sonuçları görün:** Sonuç ekranı anomali sinyali bulunan satırları, oranı,
   izlenen sensör sayısını ve zaman aralığını verir. Etiketli doğruluk verisi
   yoksa yanlış alarm oranı; doğrulanmış karşı-olgusal model yoksa enerji
   tasarrufu tahmin edilmez.

Dosyalar ve son projeler bu bilgisayarda kalır; uygulama buluta yükleme yapmaz.
IFC dosyaları en fazla 50 MB, CSV dosyaları 20 MB, TTL dosyaları 10 MB olabilir.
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

Masaüstü uygulamasını yerel geliştirme modunda çalıştırmak için Node.js 20+,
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

Kavram bir BMS değildir; gerçek tesis kontrolüne bağlamayın. Yerel demo
sentetik zaman serisi kullanır. Kullanıcı verilerindeki anomali sinyalleri
istatistiksel aykırı değer taramasıdır, arıza teşhisi veya müdahale değildir.
Qwen anlatımı yerel ve isteğe bağlıdır. Eski Python araştırma modülleri masaüstü
simülatöründen ayrıdır.

## English

### Your first 10 minutes

On Windows, download the Kavram Windows `.exe` installer from
[Releases](https://github.com/berkincub/kavram/releases/latest). Install and
open the **Kavram** desktop app. No Python environment or source checkout is
needed.

1. **Choose an arena:** Open the synthetic demo building, or load your own IFC
   model (`.ifc`) and time-series dataset (`.csv`). A Brick semantics file
   (`.ttl`) is optional. The demo needs no files.
2. **Map equipment:** The IFC model opens in the interactive 3D view. `Suggest
   matches` proposes sensor-to-equipment mappings; edit them manually if needed.
3. **Run the replay:** `Start finite simulation` processes the dataset from
   first row to last. It stops at the end, never loops, and does not actuate
   physical equipment.
4. **Review results:** The scorecard reports rows with anomaly signals, their
   rate, monitored sensor count, and the observed time span. False-alarm rate
   requires labeled ground truth; energy savings requires a validated
   counterfactual, so neither is guessed.

Files and recent projects stay on this computer; the app does not upload them.
IFC files are limited to 50 MB, CSV to 20 MB, and TTL to 10 MB. A CSV needs a
`timestamp`, `time`, `date`, or `datetime` column and at least one numeric
sensor column. The replay is limited to 1,000,000 sensor readings.

### Optional local narrator

The results-screen narrator sends requests only to a local Ollama installation.
Install Ollama and download Qwen separately if you choose to use it:

```bash
ollama pull qwen2.5:7b
```

The model download is not bundled with Kavram. The simulator and scorecard work
without the narrator.

### Developer setup

Local desktop development requires Node.js 20+, Rust, and WebView2 on Windows:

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

Kavram is not a building management system; do not connect it to live facility
controls. The built-in demo uses synthetic time-series data. User-data anomaly
signals are statistical outlier screening, not fault diagnosis or intervention.
Qwen narration is local and optional. The legacy Python research modules are
separate from the desktop simulator.
