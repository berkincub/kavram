# Kavram V6 Mimari ve Uygulama Planı

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `src/kavram/` paketini modüler, yan etkisiz, test edilebilir ve CPU üzerinde Ollama/MQTT/GPU gerektirmeden doğrulanabilir bir V6 siber-fiziksel tesis savunma mimarisine taşımak.

**Architecture:** Mevcut `src/kavram/` çekirdeği (`core`, `inference`, `governor`, `defender`, `simulator`, `web`) korunup sağlamlaştırılır; `inference/level5_cps` ve `inference/elite_cps` modülleri onarılıp opsiyonel adaptörlerle bağlanır; boş `src/kavram/orchestrator/` dizini `archive/v5-legacy:backup_archive/mas_orchestrator/` prototiplerinin modern, güvenli (`pickle` yerine JSON/SQLite), `asyncio` tabanlı sürümleriyle doldurulur. Her faz, `tests/` altında CPU'da çalışan ve dış servisleri mock'layan `pytest` birim testleriyle TDD döngüsünde teslim edilir.

**Tech Stack:** Python `>=3.10` (doğrulanan ortam: `3.12.16`), `torch>=2.6,<2.10` (CPU), `torch-geometric==2.8.1`, `fastapi`, `httpx`, `uvicorn`, `sse-starlette`, `numpy`, `scipy`, `pandas`, `scikit-learn`, `networkx`, `paho-mqtt`, `python-dotenv`, `pytest>=7.0.0`. Opsiyonel gruplar: `[bim]` (`ifcopenshell`), `[cps]` (`pyzmq`, `filterpy`), `[gui]` (`customtkinter`).

**Spec / Context:** Bu plan, `main` (`c706ce4`) ve `origin/archive/v5-legacy` (`c7d74c9`) dallarının doğrudan incelenmesi sonucu oluşturulmuştur. Tüm geliştirmeler `feat/v6-architecture` branch'inde yürütülür; `main` branch'ine kesinlikle dokunulmaz.

---

## Global Constraints

- **Branch izolasyonu:** Tüm değişiklikler `feat/v6-architecture` branch'inde yapılır; `main` değişmeden kalır. `.agent/` dizini `.gitignore` altındadır ve commit edilmez.
- **Python & PyTorch uyumu:** `requires-python = ">=3.10"` ve `torch>=2.6,<2.10` (gerekçe: `torch==2.16.0+cpu`, `torch.jit.script` API'sini kaldırdığı için `torch-geometric==2.8.1` import aşamasında çökmektedir).
- **Test çalışma koşulu:** `tests/` altındaki tüm birim ve duman testleri CPU üzerinde, Ollama (`localhost:11434`), MQTT broker (`localhost:1883`), ZeroMQ, GPU veya `.ifc` dosyası gerektirmeden `pytest` ile geçmelidir.
- **Sözleşme geriye uyumluluğu:** `kavram.core.protocol` içindeki `AlertPacket` ve `SemanticReport` veri sınıflarının mevcut varsayılan alanları ve Spinal Cord Reflex alanları (`mitigation_triggered`, `mitigation_action`, `reflex_latency_ms`, `reflex_mitigation_triggered`, `reflex_action_taken`, `reflex_description`) korunur.
- **Değişmez güvenlik kuralları (Invariants):** `physics_locked=True` olan `AlertPacket` / `Severity` değerleri hiçbir kalibrasyon veya ajan adımıyla düşürülemez; Knowledge Graph'ta `entity_type` değeri `"space"` veya `"device"` olan düğümler silinemez.
- **Güvenli serileştirme & gizlilik:** Yeni kodda `pickle` / `nx.read_gpickle` kullanılmaz (JSON veya SQLite kullanılır). Hiçbir gizli anahtar/token koda veya teste gömülmez.
- **Harici bağımlılık dayanıklılığı:** Opsiyonel paketler (`ifcopenshell`, `zmq`, `filterpy`, `customtkinter`, `win32api`) çekirdek modül import'larını kırmamalıdır (lazy import + açık `ImportError` mesajı veya fallback).

---

## Review Focus

Spec'in doğrudan söylemediği ancak kullanıcıyı/sistemi en çok etkileyecek 5 girdi sınıfı ve hata modu:

1. **PyTorch/PyG sürüm uyumsuzluğu:** `pip install -e ".[dev]"` yeni bir ortamda `torch>=2.16` çekerse `torch_geometric` import'ta çöker → Task 1'de `pyproject.toml` üst sınırı (`<2.10`) ve `tests/test_environment_imports.py` ile sabitlenir.
2. **Import anında dosya sistemi yan etkileri:** `kavram.core.config` ve `kavram.defender.backend.db` import edilir edilmez çalışma dizininde `outputs/`, `logs/` ve `facility.db` oluşturuyor → Task 2'de env override (`KAVRAM_OUTPUT_DIR`, `KAVRAM_DB_PATH`) ve `tmp_path` test fixture'ı ile izole edilir.
3. **Bozuk/aşırı sensör verileri (`NaN`, `Inf`, boş dizi, boyut uyuşmazlığı):** `level5_cps`/`elite_cps`/`engine.py` matematiksel çekirdekleri `NaN`/`Inf` aldığında kovaryans veya Lyapunov enerjisi sessizce patlayabilir → Task 3, Task 5 ve Task 6 testlerinde doğrulanır.
4. **Çevrimdışı Ollama / MQTT / CMMS:** Yerel Ollama, MQTT broker veya CMMS API erişilemez olduğunda web endpoint'leri ve governor asılı kalmadan/çökmeden deterministik fallback dönmelidir → Task 12, Task 14 ve Task 15'te mock'lu hata yolu testleri eklenir.
5. **Paylaşılan bellek ve async kuyruk sızıntıları:** `SharedMemoryArray` istisna anında `unlink()` çağırmazsa `/dev/shm` sızıntısı, `AsyncEventHorizonLite` sınırlandırılmazsa bellek şişmesi oluşur → Task 6 ve Task 8'de istisna ve taşma (backpressure/DLQ) testleri eklenir.

---

## Beyin Fırtınası Özeti (`brainstorming`)

- **Niyet ve Neden:** `kavram` `src/` düzenine taşınmış durumda ancak `tests/` boş, `orchestrator/` boş, `level5_cps/`/`elite_cps/` bağlanmamış ve bazı import'lar kırık. V6 geliştirmesine güvenle başlamak için önce test edilebilir bir temel ve net bir yol haritası gerekiyor.
- **Hedefler:**
  - Mevcut `src/kavram/` işlevlerini bozmadan tüm alt sistemlere CPU-only `pytest` kapsamı kazandırmak.
  - `archive/v5-legacy` altındaki işe yarar mimari parçaları (`backup_archive/mas_orchestrator/`, stres topolojisi kavramları) modern `src/kavram/` yapısına güvenli şekilde kazandırmak.
  - `level5_cps/` ve `elite_cps/` içindeki kırık import ve eksik bağımlılık sorunlarını giderip opsiyonel olarak `inference/engine.py`'ye bağlamak.
  - `facility_agent.py` içindeki `TODO` entegrasyon noktalarını tamamlamak ve çıktı dizinlerini merkezileştirmek.
- **Hedef Dışı (Non-Goals):**
  - Canlı Ollama model eğitimi/ince ayarı veya GPU/CUDA optimizasyonu.
  - Eski CustomTkinter masaüstü arayüzünün yeniden geliştirilmesi (web komut merkezi PULSE önceliklidir).
  - Mevcut `data/raw/` veri setlerinin yeniden paketlenmesi veya commit edilmesi.
- **Anti-Hedefler (Anti-Goals):**
  - Çalışan `src/kavram/` dosyalarının `archive/v5-legacy:patch_v6_staging/` içindeki **daha eski** kopyalarla ezilmesi.
  - Birim testlerinin ağ, MQTT broker, Ollama veya `.ifc` dosyasına bağımlı hâle gelmesi.

### Değerlendirilen Yaklaşımlar

| Yaklaşım | Özet | Artıları | Eksileri | Karar |
|---|---|---|---|---|
| **A. Sıfırdan V6 Yeniden Yazımı** | `src/kavram/` altındaki tüm modülleri baştan yazmak | Tamamen temiz tasarım | Mevcut çalışan refleks/governor/web kodunu ve süreyi çöpe atar, regresyon riski yüksek | Elendi |
| **B. `patch_v6_staging/` Doğrudan Kopyalama** | `archive/v5-legacy:patch_v6_staging/` dosyalarını `src/kavram/` içine aktarmak | Hızlı görünür | **Denetim sonucu geçersiz:** `src/kavram/` zaten 61 dosyada birebir aynı, 16 dosyada ise daha güncel | Elendi |
| **C. Seçici V6 Entegrasyonu + TDD Fazları** | Mevcut `src/kavram/` temel alınır; `level5_cps`/`elite_cps` onarılır; `backup_archive/mas_orchestrator/` modernize edilerek `orchestrator/` doldurulur; her faz `pytest` ile kilitlenir | Sıfır regresyon, düşük risk, yüksek test kapsamı, her faz bağımsız PR/commit olabilir | Faz sayısı biraz fazla (6 faz / 17 küçük görev) | **Önerilen** |

---

## `archive/v5-legacy` Denetim Bulguları

`origin/archive/v5-legacy` (`c7d74c9`) branch'i `src/kavram/` ile programatik olarak karşılaştırıldı:

1. **`patch_v6_staging/` (77 Python dosyası):**
   - **61 dosya birebir aynı** (tüm `level5_cps/`, `elite_cps/`, `cross_discipline/`, `defender/models/`, `simulator/fdia_engine.py`, `stpa_engine.py`, vb.).
   - **16 dosya farklı — ve `src/kavram/` daha güncel:**
     - `src/kavram/core/protocol.py` (206L vs 197L): Spinal Cord Reflex Mitigation alanları eklenmiş (`mitigation_triggered`, `mitigation_action`, `reflex_latency_ms`, `reflex_*`).
     - `src/kavram/inference/engine.py` (884L vs 800L), `mitigator.py` (265L vs 191L), `alert_schema.py` (332L vs 304L), `governor/governor.py` (739L vs 652L), `governor/report_schema.py` (255L vs 232L), `defender/validator_process.py` (352L vs 310L), `simulator/mocker_process.py` (417L vs 402L), `defender/training/train.py` (244L vs 223L) vb. → **Üzerine yazılmamalı, temel olarak korunmalıdır.**
   - **4 kök dosya** (`build_adjacency.py`, `visualize_topology.py`, `mas_launch.py`, `requirements_mas.txt`) hâlihazırda `scripts/` ve `pyproject.toml` içine taşınmış durumdadır.
2. **`backup_archive/mas_orchestrator/` → `src/kavram/orchestrator/` (şu an boş):**
   - `event_bus.py` (`AsyncEventHorizonLite`): Sınırlı `asyncio.Queue` + DLQ tabanlı harici broker gerektirmeyen olay veri yolu. → **Task 8'de modernizasyonla dahil edilir.**
   - `orchestrator_mitigator.py` (`PredictiveZeroLatencyMitigator`): Kalman filtresi + EMA tabanlı öngörülü müdahale motoru. → **Task 9'da `mitigator.py` ile uyumlu hâle getirilerek dahil edilir.**
   - `akashic_memory.py` (`AkashicRecordsLite`): Ağır FAISS yerine `networkx` + hafif depolama. → **Task 10'da güvensiz `gpickle` kaldırılıp JSON/SQLite ve `space`/`device` silinemezlik korumasıyla dahil edilir.**
   - `swarm.py` (`AutonomicMapekLoop`): Saf `asyncio` MAPE-K otonom kontrol döngüsü ve Mahalanobis mesafe analizi. → **Task 11'de dahil edilir.**
3. **`backup_archive/implementation_plan.md` & `run_stress_test.py`:**
   - 5 propagation topolojisi (`LINEAR`, `DIVERGENT`, `CONVERGENT`, `CYCLIC`, `SKIP_HOP`), Lyapunov adım sınırı (`MAX_PROPAGATION_STEPS=10`), Granger gecikme kontrolleri ve 14'lü istatistiksel denetim konsepti. → **Task 17'de deterministik CPU test/benchmark aracına dönüştürülür.**
4. **Mevcut `src/kavram/` Teknik Borçları:**
   - `src/kavram/inference/elite_cps/zmq_loop.py`: Kırık import'lar (`from safety import ...`, `from anomaly import ...`) ve `pyproject.toml`'da olmayan `zmq` bağımlılığı.
   - `src/kavram/inference/level5_cps/ukf_estimator.py`: `pyproject.toml`'da olmayan `filterpy` bağımlılığı.
   - `level5_cps/` ve `elite_cps/` paketleri kod tabanında hiçbir yerden çağrılmıyor.
   - `src/kavram/defender/agents/facility_agent.py`: 3 adet `# TODO` (CMMS API POST/GET ve Alert Webhook POST).
   - `src/kavram/defender/outputs/` ve `src/kavram/outputs/`: Çıktı yolları modül içi klasörlere dağılmış durumda.
   - `tests/` dizini tamamen boş (yalnızca `.gitkeep`).

---

## Hedef Dosya Haritası (File Structure)

### Oluşturulacak Dosyalar
- `tests/conftest.py` — Paylaşılan CPU/tmp_path/DB/mock HTTP/mock MQTT fixture'ları.
- `tests/test_environment_imports.py` — Temel paket ve opsiyonel bağımlılık duman testleri.
- `tests/core/test_config_and_protocol.py` — `config.py` env override, `protocol.py` şema ve `physics_locked` testleri.
- `tests/inference/test_engine_helpers.py` — Laplacian, topoloji tespiti, heuristik skor, `NodeWindowBuffer`, refleks gecikme testleri.
- `tests/inference/test_mitigator.py` — `PhysicalMitigator` cooldown, koruma ve aksiyon testleri.
- `tests/inference/test_elite_cps.py` — `MahalanobisShermanMorrison`, `ContinualLearningEWC`, `CyberPhysicalSafetyFilter`, `DynamicFacilityGAT`, `ZeroMQOrchestrator` (mock'lu) testleri.
- `tests/inference/test_level5_cps.py` — `SparseMahalanobisShermanMorrison`, `PhysicsInformedEdgeGNN`, `RegimeAwareMJLS`, `SharedMemoryArray`, `ReducedOrderUKF` (fallback/mock'lu) testleri.
- `src/kavram/orchestrator/event_bus.py` — `AsyncEventHorizon` (bounded async pub/sub + DLQ).
- `src/kavram/orchestrator/predictive_mitigator.py` — `PredictiveZeroLatencyMitigator` (Kalman + EMA).
- `src/kavram/orchestrator/memory.py` — `AkashicMemoryStore` (JSON/SQLite graf + silinemezlik koruması).
- `src/kavram/orchestrator/mape_k.py` — `AutonomicMapekLoop` (Monitor/Analyze/Plan/Execute/Knowledge).
- `tests/orchestrator/test_orchestrator.py` — Faz 3'ün tüm orkestrasyon birim testleri.
- `tests/governor/test_governor_offline.py` — LLM parser, batching, topoloji çıkarımı ve çevrimdışı Ollama fallback testleri.
- `tests/simulator/test_simulator_and_validator.py` — `StorytellerEngine`, `fdia_engine`, `stpa_engine`, `ValidationSuite` deterministik testleri.
- `tests/defender/test_facility_agent.py` — CMMS/webhook HTTP mock testleri.
- `tests/web/test_server.py` — FastAPI endpoint ve fallback testleri.
- `tests/test_smoke_e2e_cpu.py` — Sentetik sensör → inference → mitigator → governor fallback → DB/API uçtan uca CPU testi.
- `tests/test_propagation_topologies.py` — 5 topoloji ve Lyapunov adım sınırı doğrulama testleri.

### Güncellenecek Dosyalar
- `pyproject.toml` — `torch>=2.6,<2.10` pini; opsiyonel `[cps]` (`pyzmq>=25.0`, `filterpy>=1.4.5`) ve `[gui]` (`customtkinter`) grupları; `[tool.pytest.ini_options]` ayarları (`asyncio` gerekirse veya `anyio`).
- `src/kavram/core/config.py` — Import-time `mkdir` yan etkisini `ensure_runtime_dirs()` fonksiyonuna taşıma ve `KAVRAM_OUTPUT_DIR` / `KAVRAM_LOGS_DIR` desteği.
- `src/kavram/defender/backend/db.py` — `KAVRAM_DB_PATH` env override ve `reset_connection()` test yardımcısı.
- `src/kavram/inference/elite_cps/zmq_loop.py` — Göreceli import onarımı ve lazy `zmq` import.
- `src/kavram/inference/level5_cps/ukf_estimator.py` — Opsiyonel `filterpy` lazy import + net hata mesajı veya hafif NumPy fallback.
- `src/kavram/inference/level5_cps/ipc_shm.py` — `__exit__` ve hata durumlarında güvenli `close()` + `unlink()`.
- `src/kavram/inference/engine.py` — Opsiyonel CPS güvenlik filtresi/rejim kancası (`enable_cps_safety: bool = False` varsayılan).
- `src/kavram/defender/agents/facility_agent.py` — 3 `TODO` (CMMS POST/GET, alert webhook POST) implementasyonu (`httpx`, timeout, env guard).
- `src/kavram/orchestrator/__init__.py` — V6 orkestratör public export'ları.
- `src/kavram/web/server.py` — Test edilebilir DB/Ollama/MQTT bağımlılık sarmalayıcıları ve temiz hata yanıtları.

---

## Faz 0 — Temel Sağlamlaştırma, Bağımlılık Sabitleme ve Test Altyapısı

### Task 1: Bağımlılık Sabitleme ve Test Altyapısı (`pyproject.toml`, `tests/conftest.py`)

**Files:**
- Modify: `pyproject.toml`
- Create: `tests/conftest.py`
- Test: `tests/test_environment_imports.py`

**Interfaces:**
- Produces: Pytest fixture'ları `isolated_env(tmp_path, monkeypatch)`, `temp_db_path(tmp_path, monkeypatch)`, `sample_alert_packet()`, `sample_sensor_readings()`.

- [ ] **Step 1: Failing test yaz (`tests/test_environment_imports.py`)**
  - `test_torch_has_jit_script()` → `assert hasattr(torch.jit, "script")`
  - `test_core_packages_importable()` → `torch_geometric`, `fastapi`, `uvicorn`, `pandas`, `scipy`, `sklearn`, `networkx`, `paho.mqtt.client`, `kavram.core.config`, `kavram.core.protocol`, `kavram.inference.engine`, `kavram.governor.governor`, `kavram.web.server` import edilir.
- [ ] **Step 2: `pyproject.toml` bağımlılıklarını güncelle**
  - `torch>=2.0.0` → `torch>=2.6.0,<2.10.0`.
  - `customtkinter` çekirdek bağımlılıktan opsiyonel `[gui]` grubuna alınır (eski GUI kaldırıldı; `requirements_mas.txt` ile tutarlılık).
  - Opsiyonel `[cps] = ["pyzmq>=25.0.0", "filterpy>=1.4.5"]` grubu eklenir.
  - `loguru` gerçekten kullanılmıyorsa eklenmez (`rg` denetiminde 0 kullanım bulundu).
- [ ] **Step 3: `tests/conftest.py` fixture'larını oluştur**
  - `tmp_path` üzerinde izole `KAVRAM_OUTPUT_DIR`, `KAVRAM_LOGS_DIR`, `KAVRAM_DB_PATH` ayarlayan ve her test sonunda DB bağlantısını sıfırlayan fixture'lar.
  - `NOTION_ENABLED=false`, `POWERBI_LIVE_ENABLED=false`, `USE_CUDA=false`, `OPENAI_API_KEY=""` varsayılanları.
- [ ] **Step 4: Testleri çalıştır**
  - Run: `pytest tests/test_environment_imports.py -v`
  - Expected: `PASS` (CPU, dış servis yok).
- [ ] **Step 5: Commit**
  - `git add pyproject.toml tests/conftest.py tests/test_environment_imports.py`
  - `git commit -m "chore(v6): pin torch<2.10, add optional extras, and scaffold pytest fixtures"`

### Task 2: Yan Etkisiz Konfigürasyon ve IPC Sözleşmeleri

**Files:**
- Modify: `src/kavram/core/config.py`
- Modify: `src/kavram/defender/backend/db.py`
- Test: `tests/core/test_config_and_protocol.py`

**Interfaces:**
- Produces:
  - `kavram.core.config.ensure_runtime_dirs(output_dir: Path | None = None, logs_dir: Path | None = None) -> tuple[Path, Path]`
  - `kavram.core.config.get_runtime_paths() -> dict[str, Path]` (env: `KAVRAM_OUTPUT_DIR`, `KAVRAM_LOGS_DIR`)
  - `kavram.defender.backend.db.get_db_path() -> Path` (env: `KAVRAM_DB_PATH`)
  - `kavram.defender.backend.db.reset_connection() -> None`

- [ ] **Step 1: Failing test yaz (`tests/core/test_config_and_protocol.py`)**
  - `test_config_env_override_uses_tmp_dir(tmp_path, monkeypatch)` → `get_runtime_paths()["outputs"] == tmp_path / "out"`
  - `test_db_env_override_and_schema_init(temp_db_path)` → `spaces`, `space_edges`, `maintenance_tickets` tabloları oluşur.
  - `test_alert_packet_defaults_preserve_reflex_fields()` → `mitigation_triggered is False`, `physics_locked is False`, `reflex_latency_ms is None`.
  - `test_semantic_report_backward_compatible_defaults()` → `reflex_mitigation_triggered is False`, `propagation_topology == "LINEAR"`.
- [ ] **Step 2: Testi çalıştırıp fail olduğunu doğrula**
  - Run: `pytest tests/core/test_config_and_protocol.py -v`
  - Expected: `FAIL` (`get_runtime_paths` / `reset_connection` tanımlı değil).
- [ ] **Step 3: Minimal implementasyon (`config.py`, `db.py`)**
  - Import anındaki `d.mkdir(...)` yan etkisini `ensure_runtime_dirs()` içine taşı; geriye dönük uyumluluk için `OUTPUTS_DIR`, `LOGS_DIR`, `SESSION_OUTPUTS_DIR` sabitlerini koru (env varsa onu kullan).
  - `db.py` içinde `get_db_path()` ve thread-local bağlantıyı kapatan `reset_connection()` ekle.
- [ ] **Step 4: Testi çalıştırıp pass olduğunu doğrula**
  - Run: `pytest tests/core/test_config_and_protocol.py -v`
  - Expected: `PASS`.
- [ ] **Step 5: Commit**

---

## Faz 1 — Çekirdek Çıkarım Motoru ve Müdahale Testleri

### Task 3: `inference/engine.py` Saf Yardımcı Fonksiyonlar & CPU Testleri

**Files:**
- Modify: (gerekirse yalnızca test edilebilirlik için minimal düzenleme) `src/kavram/inference/engine.py`
- Test: `tests/inference/test_engine_helpers.py`

**Interfaces:**
- Consumes: `kavram.core.protocol.AlertPacket`, `Severity`, `ThreatVector`
- Verifies: `_build_normalized_laplacian(n_nodes, edges)`, `_detect_propagation_topology(...)`, `_build_lag_context_seq(buffer_arr, lag_steps)`, `_heuristic_score(readings)`, `NodeWindowBuffer`, `record_reflex_latency(delta_t_ms, force_flush)`.

- [ ] **Step 1: Testleri yaz (`tests/inference/test_engine_helpers.py`)**
  - `test_build_normalized_laplacian_shape_and_symmetry()` → `(n, n)` simetrik matris, izole düğümlerde `NaN` yok.
  - `test_heuristic_score_nominal_vs_extreme()` → nominal okuma düşük, aşırı sıcaklık/CO2/titreşim yüksek skor (`[0.0, 1.0]`).
  - `test_heuristic_score_handles_nan_inf_inputs()` → çökme yok, sonlu değer döner.
  - `test_node_window_buffer_sliding_and_lag_seq()` → pencere boyutu dolunca doğru `(seq_len, n_features)` şekli.
  - `test_detect_propagation_topology_linear_and_cyclic()` → zincir ve döngü grafikleri beklenen topoloji etiketini üretir.
  - `test_record_reflex_latency_stats()` → `min`/`mean`/`max` veya dönen 3-tuple tutarlı.
- [ ] **Step 2: Testleri çalıştır**
  - Run: `pytest tests/inference/test_engine_helpers.py -v`
  - Eğer `NaN`/`Inf` veya izole düğüm hatası yakalanırsa `engine.py` içinde minimal düzeltme yap.
- [ ] **Step 3: Tekrar çalıştır ve `PASS` doğrula.**
- [ ] **Step 4: Commit.**

### Task 4: `inference/mitigator.py` (`PhysicalMitigator`) & Güvenlik İnvaryantları

**Files:**
- Modify: (yalnızca gerekirse) `src/kavram/inference/mitigator.py`
- Test: `tests/inference/test_mitigator.py`

**Interfaces:**
- Consumes: `PhysicalMitigator`, `AlertPacket`, `Severity`
- Produces: Doğrulanmış cooldown, `auto_mitigate=False` bastırma, `physics_locked=True` koruma ve refleks gecikme ölçüm kontratı.

- [ ] **Step 1: Testleri yaz (`tests/inference/test_mitigator.py`)**
  - `test_mitigator_respects_cooldown_window()` → aynı düğüme cooldown süresi içinde ikinci tetikleme engellenir.
  - `test_mitigator_disabled_when_auto_mitigate_false()` → fiziksel aksiyon tetiklenmez.
  - `test_mitigator_does_not_downgrade_physics_locked_severity()` → `physics_locked=True` korunur.
  - `test_mitigator_critical_alert_records_reflex_latency()` → `reflex_latency_ms >= 0.0`.
- [ ] **Step 2: Testleri çalıştır, gerekirse minimal düzeltme yap ve `PASS` doğrula.**
- [ ] **Step 3: Commit.**

---

## Faz 2 — `elite_cps` ve `level5_cps` Onarımı & Opsiyonel Entegrasyon

### Task 5: `elite_cps` Import Onarımı ve CPU Testleri

**Files:**
- Modify: `src/kavram/inference/elite_cps/zmq_loop.py`
- Test: `tests/inference/test_elite_cps.py`

**Interfaces:**
- Produces:
  - `kavram.inference.elite_cps.zmq_loop.ZeroMQOrchestrator` (lazy `zmq` import ile paket `pyzmq` kurulu olmasa da modül import'u ve yardımcı fonksiyonlar test edilebilir).
  - `MahalanobisShermanMorrison`, `ContinualLearningEWC`, `CyberPhysicalSafetyFilter`, `DynamicFacilityGAT`.

- [ ] **Step 1: Failing test yaz (`tests/inference/test_elite_cps.py`)**
  - `test_elite_zmq_loop_imports_without_pyzmq()` → `zmq_loop` göreceli import hatası vermeden yüklenir (ve `zmq` yoksa `ZeroMQOrchestrator()` açıklayıcı `ImportError` verir).
  - `test_mahalanobis_sherman_morrison_detects_outlier_and_stabilizes()` → normal akış düşük, büyük sapma yüksek mesafe; çok adımlı güncelleme sonunda `NaN` yok.
  - `test_ewc_compute_fisher_and_loss_cpu()` → küçük `nn.Linear` modeli üzerinde `ewc_loss()` başlangıçta `~0.0`, ağırlık değişince `>0.0`.
  - `test_safety_filter_kalman_and_lyapunov_shock()` → ani şokta Lyapunov enerjisi yükselir ve güvenli dönüş sözlüğü üretilir.
  - `test_dynamic_facility_gat_forward_shape_cpu()` → `(N, in_ch)` → `(N, out_ch * heads)` / beklenen şekil.
- [ ] **Step 2: Testi çalıştırıp fail olduğunu doğrula (`zmq_loop.py` kırık import).**
- [ ] **Step 3: `src/kavram/inference/elite_cps/zmq_loop.py` dosyasını düzelt**
  - `from safety import ...` → `from .safety import ...`
  - `from anomaly import ...` → `from .anomaly import ...`
  - `import zmq` / `import zmq.asyncio` satırlarını `__init__` / `run_loop` içinde lazy yükle.
- [ ] **Step 4: Testleri çalıştır ve `PASS` doğrula.**
- [ ] **Step 5: Commit.**

### Task 6: `level5_cps` Dayanıklılık Onarımı (`ukf_estimator.py`, `ipc_shm.py`) ve Testler

**Files:**
- Modify: `src/kavram/inference/level5_cps/ukf_estimator.py`
- Modify: `src/kavram/inference/level5_cps/ipc_shm.py`
- Test: `tests/inference/test_level5_cps.py`

**Interfaces:**
- Produces:
  - `ReducedOrderUKF` (`filterpy` yoksa açıklayıcı `ImportError` veya hafif NumPy fallback; modül import'u çökmez).
  - `SharedMemoryArray` (context manager çıkışı ve hata durumlarında sızıntısız `close()`/`unlink()`).

- [ ] **Step 1: Failing test yaz (`tests/inference/test_level5_cps.py`)**
  - `test_ukf_estimator_module_import_safe_without_filterpy()` → `import kavram.inference.level5_cps.ukf_estimator` çökmez.
  - `test_sparse_mahalanobis_distance_and_finite_output()` → nominal ve outlier girdi; `NaN`/`Inf` yok.
  - `test_regime_aware_mjls_viterbi_returns_valid_regime()` → dönen rejim `0 <= r < n_regimes`, histerezis ani titreşimi azaltır.
  - `test_pi_gnn_forward_float32_cpu()` → `PhysicsInformedEdgeGNN` çıktısı `torch.float32` ve `(N, hidden_dim)`.
  - `test_shared_memory_array_cleans_up_on_exception()` → `with` bloğu içinde istisna fırlasa bile aynı isimde yeni segment tekrar oluşturulabilir (sızıntı yok).
- [ ] **Step 2: `ukf_estimator.py` ve `ipc_shm.py` güncellemelerini yap.**
- [ ] **Step 3: Testleri çalıştır ve `PASS` doğrula.**
- [ ] **Step 4: Commit.**

### Task 7: `engine.py` Opsiyonel CPS Güvenlik Kancası

**Files:**
- Modify: `src/kavram/core/config.py` (`InferenceEngineConfig.enable_cps_safety: bool = False`, `enable_regime_mjls: bool = False`)
- Modify: `src/kavram/inference/engine.py`
- Test: `tests/inference/test_engine_cps_hook.py`

**Interfaces:**
- Consumes: `CyberPhysicalSafetyFilter`, `RegimeAwareMJLS`
- Produces: Varsayılanı kapalı, geriye tam uyumlu CPS zenginleştirme kancası (`enrich_with_cps_context(readings, safety_filter=None, regime_detector=None) -> dict`).

- [ ] **Step 1: Failing test yaz (`tests/inference/test_engine_cps_hook.py`)**
  - `test_cps_hook_noop_when_disabled()` → varsayılan config'de çıktı değişmez.
  - `test_cps_hook_attaches_lyapunov_and_regime_when_enabled()` → `lyapunov_energy` ve `regime_id` alanları eklenir.
- [ ] **Step 2: Testi çalıştırıp fail olduğunu doğrula.**
- [ ] **Step 3: Minimal implementasyon.**
- [ ] **Step 4: Testi çalıştır ve `PASS` doğrula.**
- [ ] **Step 5: Commit.**

---

## Faz 3 — V6 Orkestrasyon Katmanı (`src/kavram/orchestrator/`)

> `origin/archive/v5-legacy:backup_archive/mas_orchestrator/` altındaki 4 prototipin modern, güvenli (`pickle` yok), tip imzalı ve testli V6 uygulamaları.

### Task 8: `AsyncEventHorizon` (`orchestrator/event_bus.py`)

**Files:**
- Create: `src/kavram/orchestrator/event_bus.py`
- Test: `tests/orchestrator/test_orchestrator.py` (kısım 1)

**Interfaces:**
- Produces:
  - `class AsyncEventHorizon`: `__init__(self, max_size: int = 1000)`
  - `async def publish(self, channel: str, payload: dict[str, Any]) -> None`
  - `async def consume(self) -> dict[str, Any]`
  - `def dlq_size(self) -> int`
  - `def qsize(self) -> int`
  - `async def push_dlq(self, event: dict[str, Any], error: str) -> None`

- [ ] **Step 1: Failing test yaz** (`test_event_bus_fifo_and_backpressure_evicts_oldest`, `test_event_bus_dlq_records_failures`).
- [ ] **Step 2: Testi çalıştırıp fail olduğunu doğrula.**
- [ ] **Step 3: `event_bus.py` implementasyonu** (`asyncio.Queue`, JSON serileştirme doğrulaması, `max_size` aşımında en eski olay düşürülerek RAM korunur).
- [ ] **Step 4: Testleri çalıştır ve `PASS` doğrula (`anyio` / `asyncio.run`).**
- [ ] **Step 5: Commit.**

### Task 9: `PredictiveZeroLatencyMitigator` (`orchestrator/predictive_mitigator.py`)

**Files:**
- Create: `src/kavram/orchestrator/predictive_mitigator.py`
- Test: `tests/orchestrator/test_orchestrator.py` (kısım 2)

**Interfaces:**
- Produces:
  - `class PredictiveZeroLatencyMitigator`: `__init__(self, window_size: int = 15, preemption_threshold: float = 0.85, process_noise: float = 1e-5, measurement_noise: float = 0.01)`
  - `def update(self, node_id: str, score: float) -> tuple[float, bool]` → `(predicted_score, should_preempt)`

- [ ] **Step 1: Failing test yaz** (`test_predictive_mitigator_stable_signal_no_preempt`, `test_predictive_mitigator_rising_trend_triggers_preempt`, `test_predictive_mitigator_handles_nan_score`).
- [ ] **Step 2: Testi çalıştırıp fail olduğunu doğrula.**
- [ ] **Step 3: `predictive_mitigator.py` implementasyonu** (1B Kalman filtresi + EMA trend öngörüsü; düğüm başına izole durum).
- [ ] **Step 4: Testleri çalıştır ve `PASS` doğrula.**
- [ ] **Step 5: Commit.**

### Task 10: `AkashicMemoryStore` (`orchestrator/memory.py`)

**Files:**
- Create: `src/kavram/orchestrator/memory.py`
- Test: `tests/orchestrator/test_orchestrator.py` (kısım 3)

**Interfaces:**
- Produces:
  - `class AkashicMemoryStore`: `__init__(self, storage_path: Path)` (JSON node-link serileştirme; `gpickle`/`pickle` **yasak**)
  - `def upsert_entity(self, entity_id: str, entity_type: str, attributes: dict[str, Any]) -> None`
  - `def delete_entity(self, entity_id: str) -> bool` (`entity_type in {"space", "device"}` ise `False` döner, silmez)
  - `def query_similar(self, query: str, top_k: int = 5) -> list[dict[str, Any]]` (Jaccard / kelime örtüşmesi)
  - `def save(self) -> None` / `def load(self) -> None`

- [ ] **Step 1: Failing test yaz** (`test_memory_persists_as_json_roundtrip`, `test_memory_protects_space_and_device_entities`, `test_memory_jaccard_query_ranks_relevant_first`).
- [ ] **Step 2: Testi çalıştırıp fail olduğunu doğrula.**
- [ ] **Step 3: `memory.py` implementasyonu.**
- [ ] **Step 4: Testleri çalıştır ve `PASS` doğrula.**
- [ ] **Step 5: Commit.**

### Task 11: `AutonomicMapekLoop` (`orchestrator/mape_k.py`) ve Package Export

**Files:**
- Create: `src/kavram/orchestrator/mape_k.py`
- Modify: `src/kavram/orchestrator/__init__.py`
- Test: `tests/orchestrator/test_orchestrator.py` (kısım 4)

**Interfaces:**
- Consumes: `AsyncEventHorizon`, `PredictiveZeroLatencyMitigator`, `AkashicMemoryStore`
- Produces: `class AutonomicMapekLoop` ve `async def step(self, sensor_event: dict[str, Any]) -> dict[str, Any]`.

- [ ] **Step 1: Failing test yaz** (`test_mapek_nominal_event_no_mitigation`, `test_mapek_high_mahalanobis_triggers_plan_and_records_memory`, `test_mapek_respects_physics_locked_flag`).
- [ ] **Step 2: Testi çalıştırıp fail olduğunu doğrula.**
- [ ] **Step 3: `mape_k.py` ve `orchestrator/__init__.py` implementasyonu.**
- [ ] **Step 4: Testleri çalıştır ve `PASS` doğrula.**
- [ ] **Step 5: Commit.**

---

## Faz 4 — Semantic Governor, Simülatör, Validator ve Agent Entegrasyonları

### Task 12: `governor/governor.py` Çevrimdışı Ayrıştırma ve Fallback Testleri

**Files:**
- Modify: (yalnızca test edilebilirlik / bug fix gerekirse) `src/kavram/governor/governor.py`
- Test: `tests/governor/test_governor_offline.py`

**Interfaces:**
- Verifies: `_parse_llm_response`, `_deduplicate_batch`, `_extract_batch_topology`, `_build_batch_prompt`, `_parse_actions`, `_parse_propagation`, `_counterfactual_from_narrative`, `_parse_confidence`, `_parse_policy`, `check_ollama_health` (mock'lu).

- [ ] **Step 1: Testleri yaz (`tests/governor/test_governor_offline.py`)**
  - `test_deduplicate_batch_collapses_same_node_keeps_highest_severity()`
  - `test_extract_batch_topology_returns_valid_taxonomy()`
  - `test_parse_llm_response_handles_valid_json_markdown_fence_and_garbage()`
  - `test_parse_confidence_clamps_to_unit_interval()`
  - `test_check_ollama_health_offline_returns_false_without_raising(monkeypatch)`
- [ ] **Step 2: Testleri çalıştır, gerekirse minimal bug fix yap ve `PASS` doğrula.**
- [ ] **Step 3: Commit.**

### Task 13: Simülatör (`simulator/`) ve Validator (`defender/validator_process.py`) Testleri

**Files:**
- Test: `tests/simulator/test_simulator_and_validator.py`

**Interfaces:**
- Verifies: `StorytellerEngine`, `fdia_engine`, `stpa_engine`, `ValidationSuite` (MQTT/Ollama olmadan, deterministik seed ile).

- [ ] **Step 1: Testleri yaz (`tests/simulator/test_simulator_and_validator.py`)**
  - `test_stpa_scenarios_have_required_fields()`
  - `test_fdia_attack_injection_modifies_target_channel()`
  - `test_storyteller_engine_generates_batch_without_mqtt()`
  - `test_validation_suite_evaluates_nominal_and_anomaly_packets()`
- [ ] **Step 2: Testleri çalıştır ve `PASS` doğrula.**
- [ ] **Step 3: Commit.**

### Task 14: `defender/agents/facility_agent.py` CMMS & Webhook TODO Tamamlama

**Files:**
- Modify: `src/kavram/defender/agents/facility_agent.py`
- Test: `tests/defender/test_facility_agent.py`

**Interfaces:**
- Replaces the 3 `# TODO` stubs (`CMMS POST`, `ALERT_WEBHOOK POST`, `CMMS GET`) with `httpx` calls using `CMMS_API_URL`, `ALERT_WEBHOOK`, explicit timeout (`5.0s`), and structured offline fallback dict (`{"status": "offline_fallback", ...}`).

- [ ] **Step 1: Failing test yaz (`tests/defender/test_facility_agent.py`)**
  - Mock transport (`httpx.MockTransport` veya `monkeypatch`) ile başarılı 200 yanıtı, HTTP 500 hatası ve `ConnectError` çevrimdışı fallback senaryoları.
- [ ] **Step 2: Testi çalıştırıp fail olduğunu doğrula.**
- [ ] **Step 3: `facility_agent.py` içindeki 3 `TODO` gövdesini implemente et.**
- [ ] **Step 4: Testleri çalıştır ve `PASS` doğrula.**
- [ ] **Step 5: Commit.**

---

## Faz 5 — Web API (`PULSE`), Merkezi Çıktılar ve Uçtan Uca CPU Doğrulaması

### Task 15: `web/server.py` Endpoint ve Hata Yolu Testleri

**Files:**
- Modify: (yalnızca gerekirse temiz fallback / env DB yolu uyumu) `src/kavram/web/server.py`
- Test: `tests/web/test_server.py`

**Interfaces:**
- Verifies routes: `GET /`, `GET /api/health`, `GET /api/spaces`, `GET /api/edges`, `GET /api/tickets`, `POST /api/tickets/{ticket_ref}/action`, `GET /api/audit_logs`, `POST/GET/DELETE /api/inject`, `GET /api/lockout`, `POST /api/chat` (Ollama mock'lu ve offline), `POST /api/manual_inject` (MQTT `publish.single` mock'lu).

- [ ] **Step 1: Testleri yaz (`tests/web/test_server.py`)**
  - `temp_db_path` fixture ile izole SQLite kullan; `TestClient(app)` ile tüm temel uç noktaları doğrula.
  - `POST /api/chat` hem mock Ollama 200 hem `ConnectError` durumunda kontrollü yanıt dönsün.
  - `POST /api/manual_inject` mock MQTT ile `facility/manual_inject` topic'ine publish etsin ve broker yokken 503/uyarı JSON'u dönsün.
- [ ] **Step 2: Testleri çalıştır, gerekirse minimal düzeltme yap ve `PASS` doğrula.**
- [ ] **Step 3: Commit.**

### Task 16: Uçtan Uca CPU Duman Testi (`tests/test_smoke_e2e_cpu.py`)

**Files:**
- Create: `tests/test_smoke_e2e_cpu.py`

**Interfaces:**
- Consumes: `core.protocol`, `inference.engine` helper'ları, `inference.mitigator.PhysicalMitigator`, `orchestrator.AutonomicMapekLoop`, `governor` parser/fallback, `web.server`.

- [ ] **Step 1: Uçtan uca CPU senaryosu yaz (`tests/test_smoke_e2e_cpu.py`)**
  - Sentetik sensör penceresi üret → heuristik / CPU model skoru hesapla → `AlertPacket` oluştur → `PhysicalMitigator` ve `AutonomicMapekLoop` üzerinden geçir → `SemanticReport` üret (Ollama kapalı fallback) → geçici SQLite DB ve `GET /api/health` + `GET /api/audit_logs` ile doğrula.
- [ ] **Step 2: Testi çalıştır ve `PASS` doğrula.**
- [ ] **Step 3: Commit.**

### Task 17: Topoloji Yayılım ve Lyapunov Kararlılık Testleri (`backup_archive/run_stress_test.py` konsepti)

**Files:**
- Create: `tests/test_propagation_topologies.py`

**Interfaces:**
- Covers the 5 STPA propagation topologies from `archive/v5-legacy:backup_archive/implementation_plan.md`: `LINEAR`, `DIVERGENT`, `CONVERGENT`, `CYCLIC` (`MAX_PROPAGATION_STEPS=10` Lyapunov sınırı), `SKIP_HOP`.

- [ ] **Step 1: Deterministik seed'li hızlı CPU testini yaz (`tests/test_propagation_topologies.py`)**
  - 5 topoloji sınıfının tamamının tanındığını ve `CYCLIC` yayılımın `MAX_PROPAGATION_STEPS=10` sınırında güvenle kesildiğini doğrula.
- [ ] **Step 2: Tüm test paketini çalıştır**
  - Run: `pytest -v`
  - Expected: Tüm testler `PASS`, harici servis (Ollama/MQTT/GPU) gerekmeden `< 30s`.
- [ ] **Step 3: Commit.**

---

## Self-Review

1. **Spec / İstek kapsamı:**
   - `archive/v5-legacy:patch_v6_staging/` ve `backup_archive/` denetlendi; eski kopyalarla üzerine yazma önlendi, işe yarar parçalar (`mas_orchestrator/`, stres testi topoloji konsepti) Task 8–11 ve Task 17'ye bağlandı. ✓
   - Her fazda CPU-only, Ollama/MQTT gerektirmeyen mock'lu `pytest` birim testleri zorunlu tutuldu (Task 1–17). ✓
   - `main` branch'ine dokunulmadı; tüm iş `feat/v6-architecture` üzerinde. ✓
2. **Step scan:** Her task kendi `Files`, `Interfaces` ve test/doğrulama adımlarına sahip; belirsiz "TBD" veya gereksiz tam kod dökümü yok. ✓
3. **Tip ve isim tutarlılığı:** `AlertPacket`, `SemanticReport`, `PhysicalMitigator`, `ZeroMQOrchestrator`, `ReducedOrderUKF`, `SharedMemoryArray`, `AsyncEventHorizon`, `PredictiveZeroLatencyMitigator`, `AkashicMemoryStore`, `AutonomicMapekLoop` isimleri tüm görevlerde tutarlı. ✓
4. **Review Focus:** 5 kritik risk (`torch<2.10` pini, import-time yan etkileri, `NaN`/`Inf` girdileri, çevrimdışı dış servisler, `SharedMemory`/queue sızıntıları) ilgili görevlere test olarak bağlandı. ✓
5. **Orantı:** Plan, kod dökümü değil uygulanabilir karar ve arayüz sözleşmesi olarak kompakt tutuldu. ✓

---

## Onay ve Yürütme Seçimi

Plan tamamlandı ve `docs/V6_PLAN.md` dosyasına kaydedildi. Lütfen planı inceleyin.

1. **Kapsam ve öncelikler istediğiniz gibi mi?** (Değiştirmek istediğiniz faz/task veya eklemek istediğiniz bir V6 özelliği varsa belirtin.)
2. **Onayladığınızda hangi yürütme yöntemini tercih edersiniz?**
   - **Subagent-driven:** Her görev için taze bir subagent kodlar, ayrı bir inceleyici kontrol eder; en titiz yöntemdir.
   - **Native:** Tüm görevleri bu oturumda sırayla ben uygularım; en hızlı ve en ekonomik yöntemdir.
   - *Önerim:* **Native** — çünkü ilk fazlarda görevler birbirinin arayüzüne (`conftest.py`, `config.py`, `orchestrator/`) sıkı bağlı ve küçük kapsamlı; tek bağlamda TDD ile hızlı ilerlemek verimli olur.
