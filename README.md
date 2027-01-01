# Kavram

**A simulation-first framework for facility monitoring, anomaly analysis, and
cyber-physical safety research.**

[Türkçe](#türkçe) · [English](#english)

Kavram combines sensor simulation and replay, anomaly detection, building
topology analysis, and an optional web dashboard. It is a research prototype:
it is **not** a certified building-management system and is not ready to
control live facilities.

## Türkçe

### Kavram nedir?

Kavram; tesis sensör verilerini simüle etmek veya yeniden oynatmak, anomali
analizi yapmak, IFC modellerinden mekânsal topoloji çıkarmak ve sonuçları
raporlamak için geliştirilmiş çok bileşenli bir araştırma prototipidir.

> **Güvenlik notu:** Kavram saha kullanımına hazır veya sertifikalı bir BMS
> değildir. Varsayılan olarak `SAFE_MODE=true` ile gözlem modunda çalışır.
> Gerçek bina kontrol sistemlerine bağlamayın.

### Öne çıkanlar

- Sensör simülasyonu ve CSV telemetri yeniden oynatımı
- BiRNN/GCN tabanlı anomali analizi ve doğrulama araçları
- IFC tabanlı mekânsal topoloji hazırlama araçları
- İsteğe bağlı FastAPI/PULSE web paneli ve yerel Ollama raporlaması
- Python 3.10 ve 3.11 için GitHub Actions test ve lint akışı

### Hızlı başlangıç

Python 3.10 veya üzeri gerekir. Tam kurulum PyTorch ve PyTorch Geometric
bağımlılıklarını içerdiğinden indirme boyutu ve kurulum süresi yüksek olabilir.

```bash
git clone https://github.com/berkincub/kavram.git
cd kavram
python -m venv .venv
```

Ortamı etkinleştirin:

```bash
# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Ardından Kavram'ı kurup yerel ayar dosyasını oluşturun:

```bash
python -m pip install --upgrade pip
python -m pip install -e .
cp .env.example .env
```

Windows'ta `.env.example` dosyasını `.env` adıyla kopyalayın. Web panelindeki
yazma işlemlerini kullanacaksanız `.env` içindeki `API_BEARER_TOKEN` değerine
güçlü ve gizli bir token girin. `.env` dosyasını veya token'ı Git'e eklemeyin.
`SAFE_MODE=true` ayarını koruyun.

Token üretmek için Python'da şu komutu çalıştırabilirsiniz:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

### Çalıştırma

Tüm sistemi ve web panelini başlatmak için:

```bash
python scripts/run_mas.py --web
```

Bu başlatıcı web servisini tüm ağ arayüzlerinde (`0.0.0.0:8000`) açar; güvenilir
olmayan ağlardan erişime açmayın. Yalnızca yerel kullanım için alttaki
`127.0.0.1` adresini kullanan tek-servis komutunu tercih edin.

Simülatörü de başlatmak için:

```bash
python scripts/run_mas.py --web --run-mocker
```

Web servisini tek başına başlatmak için:

```bash
uvicorn kavram.web.server:app --host 127.0.0.1 --port 8000
```

Diğer başlatıcı seçeneklerini görmek için `python scripts/run_mas.py --help`
komutunu kullanın. IFC araçları `python scripts/build_adjacency.py` ve
`python scripts/visualize_topology.py` komutlarıyla ayrıca çalıştırılabilir.

### Yapılandırma ve testler

- `.env.example`: güvenli varsayılanlar ve isteğe bağlı entegrasyon ayarları
- `FRONTEND_HOST`: web API'sine erişebilecek virgülle ayrılmış origin listesi
- `API_BEARER_TOKEN`: korumalı web işlemleri için operatör token'ı
- `SAFE_MODE`: fiziksel eylemleri varsayılan olarak engeller
- `MQTT_USERNAME`, `MQTT_PASSWORD`, `MQTT_TLS_ENABLED`: MQTT bağlantı ayarları

Geliştirme test bağımlılıkları:

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

CI ayrıca kaynakları derler ve kritik Ruff kontrollerini çalıştırır. IFC
bağımlılığı gerektiğinde `python -m pip install -e ".[bim]"` ile yüklenebilir.
Notion ve Power BI entegrasyonları isteğe bağlıdır.

### Proje yapısı

```text
src/kavram/
├── core/          Ortak yapılandırma ve mesaj tipleri
├── defender/      Sensör verisi, modeller ve tesis ajanları
├── governor/      Anlamsal analiz ve raporlama
├── inference/     Anomali çıkarımı ve mitigasyon sınırları
├── integrations/  BIM ve diğer entegrasyonlar
├── simulator/     Senaryo simülasyonu ve telemetri oynatımı
└── web/           FastAPI servisi ve statik panel

scripts/           Başlatma ve topoloji araçları
tests/             Hafif test ve duman testleri
data/              Girdi veri kümeleri
configs/           Kullanıcı yapılandırmaları
```

Üretilen veri kümeleri ve çalışma çıktıları yerel kalır; gerçek tesis verisi
ve saha sensörleri bu depoda bulunmayabilir.

## English

### What is Kavram?

Kavram is a multi-component research prototype for simulating or replaying
facility sensor data, analyzing anomalies, extracting spatial topology from
IFC models, and reporting results.

> **Safety notice:** Kavram is not a field-ready or certified building
> management system. It starts in observe-only mode with `SAFE_MODE=true`.
> Do not connect it to live building control systems.

### Highlights

- Sensor simulation and CSV telemetry replay
- BiRNN/GCN-based anomaly analysis and validation tools
- IFC-based spatial topology preparation
- Optional FastAPI/PULSE dashboard and local Ollama reporting
- GitHub Actions tests and lint checks for Python 3.10 and 3.11

### Quick start

Python 3.10 or newer is required. The full installation includes PyTorch and
PyTorch Geometric, so dependency downloads and installation can take time.

```bash
git clone https://github.com/berkincub/kavram.git
cd kavram
python -m venv .venv
```

Activate the environment:

```bash
# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install Kavram and create your local environment file:

```bash
python -m pip install --upgrade pip
python -m pip install -e .
cp .env.example .env
```

On Windows, copy `.env.example` to `.env` manually. To use write operations in
the web dashboard, set a strong, private token as `API_BEARER_TOKEN` in `.env`.
Never commit the `.env` file or its token. Keep `SAFE_MODE=true`.

Generate a token with:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

### Run

Start the system and web dashboard:

```bash
python scripts/run_mas.py --web
```

This launcher binds the web service to all network interfaces
(`0.0.0.0:8000`); do not expose it to untrusted networks. For local-only access,
use the standalone command below, which binds to `127.0.0.1`.

Start the simulator as well:

```bash
python scripts/run_mas.py --web --run-mocker
```

To run only the web service:

```bash
uvicorn kavram.web.server:app --host 127.0.0.1 --port 8000
```

Run `python scripts/run_mas.py --help` to see other launcher options. IFC
utilities can be run separately with `python scripts/build_adjacency.py` and
`python scripts/visualize_topology.py`.

### Configuration and tests

- `.env.example`: safe defaults and optional integration settings
- `FRONTEND_HOST`: comma-separated origins allowed to access the web API
- `API_BEARER_TOKEN`: operator token for protected web actions
- `SAFE_MODE`: blocks physical actions by default
- `MQTT_USERNAME`, `MQTT_PASSWORD`, `MQTT_TLS_ENABLED`: MQTT connection settings

Install the development test dependency and run the tests:

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

CI also compiles the sources and runs critical Ruff checks. Install the optional
IFC dependency with `python -m pip install -e ".[bim]"` when needed. Notion and
Power BI integrations are optional.

### Project layout

```text
src/kavram/
├── core/          Shared configuration and message types
├── defender/      Sensor data, models, and facility agents
├── governor/      Semantic analysis and reporting
├── inference/     Anomaly inference and mitigation boundaries
├── integrations/  BIM and other integrations
├── simulator/     Scenario simulation and telemetry replay
└── web/           FastAPI service and static dashboard

scripts/           Launcher and topology utilities
tests/             Lightweight unit and smoke tests
data/              Input datasets
configs/           User-managed configuration
```

Generated datasets and runtime outputs stay local; real facility data and
field sensors may not be included in this repository.
