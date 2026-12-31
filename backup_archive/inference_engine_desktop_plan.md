# INFERENCE_ENGINE Facility OS — Desktop Application Implementation Plan

> **Goal**: Transform the existing BiRNN-GCN + CrewAI web stack into a standalone Windows `.exe` built with **CustomTkinter** (dark-themed, industrial, premium design).

---

## Architecture Overview

```mermaid
graph TD
    A[main_app.py - Entry Point] --> B[App Shell - CTk Window]
    B --> C[Sidebar Navigation]
    B --> D[Main Content Area]
    C --> C1[IFC Import Tab]
    C --> C2[Live Sensors Tab]
    C --> C3[Maintenance Logs Tab]
    C --> C4[InferenceEngine Mission Control Tab]
    D --> D1[IFC 3D Viewer Panel - pyvista embedded]
    D --> D2[Sensor HUD Grid]
    D --> D3[Maintenance Ticket Board]
    D --> D4[Agent Console]
    
    E[Background Threads] --> E1[SensorMonitorThread]
    E --> E2[MQTTBridgeThread]
    E --> E3[MaintenanceWatchdog]
    
    F[Database Layer] --> F1[SQLite - facility.db]
    F1 --> F2[spaces table]
    F1 --> F3[sensor_readings table]
    F1 --> F4[maintenance_tickets table]
    F1 --> F5[mqtt_mappings table]
```

---

## File Structure (New)

```
birnn_gcn_facility/
├── app/                          ← NEW: Desktop app package
│   ├── __init__.py
│   ├── main_app.py               ← CTk App shell + entry point
│   ├── theme.py                  ← Color tokens, fonts, CTk theme
│   ├── db.py                     ← SQLite schema + helpers
│   ├── threads.py                ← Background worker threads
│   ├── pdf_report.py             ← PDF generation (reportlab)
│   └── panels/
│       ├── __init__.py
│       ├── ifc_panel.py          ← IFC drag-drop + 3D viewer
│       ├── sensor_panel.py       ← Live sensor HUD + MQTT config
│       ├── maintenance_panel.py  ← Maintenance ticket board
│       └── acps_v5_panel.py       ← Agent console + mission control
├── assets/
│   ├── acps_v5_logo.png
│   └── acps_v5_icon.ico
├── agents_core.py                ← (existing, unchanged)
├── config.py                     ← (existing, unchanged)
├── tools.py                      ← (existing, unchanged)
├── data/                         ← (existing)
├── models/                       ← (existing)
├── outputs/                      ← (existing)
├── requirements_desktop.txt      ← NEW: desktop-specific deps
├── setup.py                      ← NEW: PyInstaller spec
└── build.bat                     ← NEW: one-click build script
```

---

## Implementation Phases

### Phase 1 — Foundation & Theme
- [ ] Create `app/theme.py` — dark industrial color palette, custom CTk theme JSON
- [ ] Create `app/db.py` — SQLite schema (spaces, sensor_readings, maintenance_tickets, mqtt_mappings)
- [ ] Create `app/main_app.py` — CTk App shell with 4-tab sidebar, status bar, Ollama indicator

### Phase 2 — IFC Import Panel (`app/panels/ifc_panel.py`)
- [ ] Drag-and-drop `.ifc` file zone (using `tkinterdnd2`)
- [ ] On drop → run `BIMExtractor` in background thread → populate `spaces` table in SQLite
- [ ] 3D IFC viewer using `pyvista` + `pyvistaqt` → embed via `tk.Frame` bridge OR render to image panel
- [ ] Spatial tree browser (CTkScrollableFrame listing all IfcSpaces)

### Phase 3 — Live Sensor HUD (`app/panels/sensor_panel.py`)
- [ ] MQTT configuration widget: broker IP, port, topic → room mapping
- [ ] Live "Status Card" grid for each discovered room (color-coded by anomaly score)
- [ ] Click a room card → triggers Curator agent to show 1-hop neighborhood
- [ ] Embedded matplotlib chart for real-time sensor waveform

### Phase 4 — Maintenance Tracker (`app/panels/maintenance_panel.py`)
- [ ] Ticket table (CTkScrollableFrame) with columns: ID, Room, Severity, Status, Created
- [ ] Background `MaintenanceWatchdog` thread that polls sensor readings every 30s
- [ ] "Critical Failure" detection → auto-creates ticket via Optimizer agent
- [ ] PDF export of tickets using `reportlab` (Manufacturer API Bridge simulation)

### Phase 5 — InferenceEngine Mission Control (`app/panels/acps_v5_panel.py`)
- [ ] Agent console: real-time log stream from `run_inference_engine_crew()` thought_callback
- [ ] Node selector: dropdown of top anomaly nodes + "Run Mission" button
- [ ] Per-agent output panels: SENTINEL / CURATOR / OPTIMIZER / DIRECTOR
- [ ] Ollama connectivity status indicator (live ping every 10s)

### Phase 6 — Background Threads (`app/threads.py`)
- [ ] `SensorMonitorThread` — reads from CSV/MQTT, writes to DB, emits signals
- [ ] `MQTTBridgeThread` — paho-mqtt subscriber with topic→room mapper
- [ ] `MaintenanceWatchdog` — watches DB for anomaly score spikes

### Phase 7 — Distribution
- [ ] `requirements_desktop.txt`
- [ ] `setup.py` / `inference_engine.spec` for PyInstaller
- [ ] `build.bat` — one-click build to `dist/INFERENCE_ENGINE_FacilityOS/`

---

## Key Technology Decisions

| Component | Technology | Reason |
|-----------|-----------|--------|
| GUI Framework | **CustomTkinter** | Pure Python, dark theme, no Qt license issues |
| 3D Viewer | **pyvista** (offscreen → PIL image) | Lightweight, no Qt dependency conflict |
| Drag & Drop | **tkinterdnd2** | Native Windows DnD for CTk |
| Database | **SQLite** (built-in) | No server, fully offline |
| MQTT | **paho-mqtt** | Lightweight, Bosch BME680 compatible |
| PDF Reports | **reportlab** | Professional PDF output |
| Charts | **matplotlib** (embedded) | Native Tk backend |
| Packaging | **PyInstaller** | Single-folder Windows EXE |

---

## Color Palette (Industrial Dark HUD)

```python
BG_PRIMARY   = "#0A0E14"  # near-black
BG_SECONDARY = "#111827"  # dark navy
BG_PANEL     = "#1A2332"  # card backgrounds
ACCENT_BLUE  = "#00D4FF"  # INFERENCE_ENGINE cyan
ACCENT_RED   = "#FF2D55"  # alerts
ACCENT_GREEN = "#00FF9C"  # nominal
ACCENT_GOLD  = "#FFB800"  # warnings
TEXT_PRIMARY = "#E2E8F0"  # main text
TEXT_DIM     = "#64748B"  # muted
BORDER       = "#1E3A5F"  # subtle borders
```

---

## Critical Constraints
- All file I/O uses `os.path.join(BASE_DIR, ...)` where `BASE_DIR = Path(__file__).parent.parent`
- No localhost servers (Ollama exception — it's a local process, not a service we run)
- All background work in daemon threads — never block the UI thread
- App must start in < 3 seconds even without Ollama running (graceful degradation)
