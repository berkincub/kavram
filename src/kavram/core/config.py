"""
kavram.core.config — Master MAS Configuration
================================================
Single source of truth for all tuneable parameters across all
four processes. Override via environment variables or .env file.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from datetime import datetime

ROOT_DIR     = Path(__file__).resolve().parent.parent
OUTPUTS_DIR  = Path(os.getenv("KAVRAM_OUTPUT_DIR", str(ROOT_DIR / "outputs")))
LOGS_DIR     = Path(os.getenv("KAVRAM_LOGS_DIR", str(ROOT_DIR / "logs")))
MODELS_DIR   = ROOT_DIR / "defender" / "models" / "checkpoints"

SESSION_OUTPUTS_DIR = OUTPUTS_DIR / "ACPS_V5" / datetime.now().strftime("%d.%m.%Y")


def get_runtime_paths() -> dict[str, Path]:
    """Return runtime output/log paths, honoring environment overrides."""
    out_dir = Path(os.getenv("KAVRAM_OUTPUT_DIR", str(OUTPUTS_DIR)))
    logs_dir = Path(os.getenv("KAVRAM_LOGS_DIR", str(LOGS_DIR)))
    session_dir = out_dir / "ACPS_V5" / datetime.now().strftime("%d.%m.%Y")
    return {
        "outputs": out_dir,
        "logs": logs_dir,
        "session_outputs": session_dir,
        "models": MODELS_DIR,
    }


def ensure_runtime_dirs(
    output_dir: Path | None = None,
    logs_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Create runtime output and log directories on demand."""
    paths = get_runtime_paths()
    out = output_dir or paths["outputs"]
    logs = logs_dir or paths["logs"]
    out.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    return out, logs


@dataclass
class InferenceEngineConfig:
    """INFERENCE_ENGINE — The Defender"""
    # BiRNN/GCN inference
    anomaly_threshold:   float = 0.40   # Score above this → AlertPacket emitted
    critical_threshold:  float = 0.80
    inference_interval:  float = 2.0    # Seconds between full graph inferences
    device:              str   = "cuda" if os.getenv("USE_CUDA", "").lower() in ("true", "1", "yes", "on") else "cpu"
    model_checkpoint:    Path  = MODELS_DIR / "best_model.pt"

    # Mitigation
    auto_mitigate:       bool  = True   # Enable autonomous physical mitigation (Spinal Reflex active)
    mitigation_cooldown: float = 30.0   # Seconds before re-triggering same node (optimized for fast multi-zone recovery)
    benchmark_mode:      bool  = False  # When True, bypasses _entropy_penalty in SeverityAssigner
    sim_mode:            bool  = True   # Enable simulation/testing mode (subscribes to facility/sim/sensors/#)
    active_ifc:          str   = "NBU_MedicalClinic_Arch_LOD500.ifc" # Selected ARCH LOD500 IFC file
    active_hvac_ifc:     str   = "NBU_MedicalClinic_MEP_LOD500.ifc"  # Selected MEP/HVAC LOD500 IFC file
    active_con_ifc:      str   = ""                                     # Selected CON IFC file
    multi_dept_bim_enabled: bool = True                                 # Enable multi-department BIM takeoff & topology
    sensor_source:       str   = "mocker" # "mocker" (STPA simulation) or "replay" (CSV replay)
    active_telemetry:    str   = ""     # Selected CSV file name (e.g. "powerbi_feed.csv"). Empty -> name-matched or first .csv in inputs/telemetry/

    # Optional V6 CPS safety & regime hooks (disabled by default for backward compatibility)
    enable_cps_safety:   bool  = False
    enable_regime_mjls:  bool  = False

    # IPC
    alert_queue_maxsize: int   = 500    # Drop oldest if SEMANTIC_GOVERNOR is overwhelmed


@dataclass
class AdversarialSimulatorConfig:
    """ADVERSARIAL_SIMULATOR — The Storyteller"""
    mqtt_broker:     str  = "127.0.0.1"
    mqtt_port:       int  = 1883
    publish_interval: float = 1.0       # Seconds between sensor batches

    # STPA scenario timing
    scenario_duration:  float = 30.0    # Seconds a scenario runs
    cooldown_duration:  float = 15.0    # Seconds between scenarios

    # Causal story depth (Pearl's Ladder of Causation levels)
    causal_depth:       int   = 3       # 1=Association, 2=Intervention, 3=Counterfactual

    # Nodes and zones
    node_count:         int   = 20
    zones:              list  = field(default_factory=lambda: [
        "Level_1", "Level_2", "Level_3", "Basement", "Roof"
    ])


@dataclass
class SemanticGovernorConfig:
    """SEMANTIC_GOVERNOR — The Governor"""
    ollama_base_url:  str   = "http://localhost:11434"
    ollama_model:     str   = "qwen2.5:1.5b"
    litellm_model:    str   = "ollama/qwen2.5:1.5b"

    # Semantic batching
    batch_window_sec:  float = 10.0     # Collect alerts for N seconds before LLM call
    max_batch_size:    int   = 20       # Maximum alerts per batch
    llm_timeout:       int   = 120      # Seconds before Ollama call times out
    llm_temperature:   float = 0.35

    # Ontology / Knowledge Graph
    kg_max_entities:   int   = 200      # Maximum KG nodes before pruning old ones

    # Causal inference
    counterfactual_threshold: float = 0.60  # Only compute Pearl for scores > this

    # Power BI output
    powerbi_csv_path:  Path  = SESSION_OUTPUTS_DIR / "ACPS_2.1.1._Results.csv"
    powerbi_flush_interval: float = 60.0   # Seconds between CSV flushes


@dataclass
class NotionConfig:
    """Outsource — Notion Integration"""
    enabled:      bool = os.getenv("NOTION_ENABLED", "False").lower() in ("true", "1", "yes")
    token:        str  = os.getenv("NOTION_TOKEN", "")
    database_id:  str  = os.getenv("NOTION_DATABASE_ID", "")
    log_level:    str  = "INFO"


@dataclass
class AppConfig:
    """APP — The Cockpit"""
    window_title: str   = "INFERENCE_ENGINE Facility OS — MAS v2"
    geometry:     str   = "1400x900"
    fps_target:   int   = 30           # Async UI refresh target

    # IPC poll interval
    queue_poll_ms: int  = 250          # milliseconds


@dataclass
class PowerBIConfig:
    """Outsource — Power BI Live Streaming"""
    enabled:    bool = os.getenv("POWERBI_LIVE_ENABLED", "False").lower() in ("true", "1", "yes")
    stream_url: str  = os.getenv("POWERBI_STREAM_URL", "")

    # Process spawning
    spawn_method: str = "spawn"   # "spawn" | "fork" — use spawn on Windows

    debug: bool = os.getenv("DEBUG", "").lower() in ("true", "1", "yes", "on")
    seed:  int  = 42


@dataclass
class MASConfig:
    """Master config — aggregates all sub-configs."""
    acps_v5: InferenceEngineConfig = field(default_factory=InferenceEngineConfig)
    mocker: AdversarialSimulatorConfig = field(default_factory=AdversarialSimulatorConfig)
    friday: SemanticGovernorConfig = field(default_factory=SemanticGovernorConfig)
    notion: NotionConfig           = field(default_factory=NotionConfig)
    powerbi_live: PowerBIConfig    = field(default_factory=PowerBIConfig)
    app:    AppConfig              = field(default_factory=AppConfig)


# Singleton
mas_cfg = MASConfig()
