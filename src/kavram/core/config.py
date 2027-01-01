"""
kavram.core.config — Master MAS Configuration
================================================
Single source of truth for all tuneable parameters across all
four processes. Override via environment variables or .env file.
"""

from __future__ import annotations

import os
import logging
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from datetime import datetime

logger = logging.getLogger(__name__)

ROOT_DIR     = Path(__file__).resolve().parent.parent
DATA_DIR     = Path(os.getenv("KAVRAM_DATA_DIR", ROOT_DIR))
OUTPUTS_DIR  = Path(os.getenv("KAVRAM_OUTPUTS_DIR", DATA_DIR / "outputs"))
LOGS_DIR     = Path(os.getenv("KAVRAM_LOGS_DIR", DATA_DIR / "logs"))
MODELS_DIR   = Path(os.getenv(
    "KAVRAM_MODELS_DIR",
    ROOT_DIR / "defender" / "models" / "checkpoints",
))

SESSION_OUTPUTS_DIR = Path(os.getenv(
    "KAVRAM_SESSION_OUTPUTS_DIR",
    OUTPUTS_DIR / "ACPS_V5" / datetime.now().strftime("%d.%m.%Y"),
))

for d in [OUTPUTS_DIR, SESSION_OUTPUTS_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


@dataclass
class InferenceEngineConfig:
    """Inference engine settings."""
    # BiRNN/GCN inference
    anomaly_threshold:   float = 0.40   # Score above this → AlertPacket emitted
    critical_threshold:  float = 0.80
    inference_interval:  float = 2.0    # Seconds between full graph inferences
    device:              str   = "cuda" if os.getenv("USE_CUDA", "").lower() in ("true", "1", "yes", "on") else "cpu"
    model_checkpoint:    Path  = MODELS_DIR / "best_model.pt"

    # Mitigation
    auto_mitigate:       bool  = True   # Allow automatic mitigation requests; safe-mode checks still apply.
    mitigation_cooldown: float = 30.0   # Minimum interval between requests for one node.
    benchmark_mode:      bool  = False  # When True, bypasses _entropy_penalty in SeverityAssigner
    sim_mode:            bool  = True   # Enable simulation/testing mode (subscribes to facility/sim/sensors/#)
    active_ifc:          str   = "NBU_MedicalClinic_Arch_LOD500.ifc" # Selected ARCH LOD500 IFC file
    active_hvac_ifc:     str   = "NBU_MedicalClinic_MEP_LOD500.ifc"  # Selected MEP/HVAC LOD500 IFC file
    active_con_ifc:      str   = ""                                     # Selected CON IFC file
    multi_dept_bim_enabled: bool = True                                 # Enable multi-department BIM takeoff & topology
    sensor_source:       str   = "mocker" # "mocker" (STPA simulation) or "replay" (CSV replay)
    active_telemetry:    str   = ""     # Selected CSV file name (e.g. "powerbi_feed.csv"). Empty -> name-matched or first .csv in inputs/telemetry/

    # IPC
    alert_queue_maxsize: int   = 500    # Drop oldest if SEMANTIC_GOVERNOR is overwhelmed


@dataclass
class AdversarialSimulatorConfig:
    """Settings for the STPA scenario simulator."""
    mqtt_broker:     str  = "127.0.0.1"
    mqtt_port:       int  = int(os.getenv("KAVRAM_MQTT_PORT", "1883"))
    publish_interval: float = 1.0       # Seconds between sensor batches

    # STPA scenario timing
    scenario_duration:  float = 30.0    # Seconds a scenario runs
    cooldown_duration:  float = 15.0    # Seconds between scenarios

    # Causal inference depth.
    causal_depth:       int   = 3       # 1=Association, 2=Intervention, 3=Counterfactual

    # Nodes and zones
    node_count:         int   = 20
    zones:              list  = field(default_factory=lambda: [
        "Level_1", "Level_2", "Level_3", "Basement", "Roof"
    ])


@dataclass
class SemanticGovernorConfig:
    """Semantic analysis settings."""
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
    """Notion integration settings."""
    enabled:      bool = os.getenv("NOTION_ENABLED", "False").lower() in ("true", "1", "yes")
    token:        str  = os.getenv("NOTION_TOKEN", "")
    database_id:  str  = os.getenv("NOTION_DATABASE_ID", "")
    log_level:    str  = "INFO"


@dataclass
class AppConfig:
    """Application settings."""
    api_bearer_token: str = os.getenv("API_BEARER_TOKEN", "")
    safe_mode: bool = os.getenv("SAFE_MODE", "true").lower() in ("true", "1", "yes", "on")
    mqtt_username: str = os.getenv("MQTT_USERNAME", "")
    mqtt_password: str = os.getenv("MQTT_PASSWORD", "")
    mqtt_tls_enabled: bool = os.getenv("MQTT_TLS_ENABLED", "false").lower() in ("true", "1", "yes", "on")
    allow_insecure_local_mqtt: bool = os.getenv("ALLOW_INSECURE_LOCAL_MQTT", "false").lower() in ("true", "1", "yes", "on")
    frontend_hosts: list[str] = field(default_factory=lambda: [
        origin.strip()
        for origin in os.getenv(
            "FRONTEND_HOST",
            "http://127.0.0.1:8000,http://localhost:8000",
        ).split(",")
        if origin.strip()
    ])
    window_title: str   = "Kavram Research Services"
    geometry:     str   = "1400x900"
    fps_target:   int   = 30           # Async UI refresh target

    # IPC poll interval
    queue_poll_ms: int  = 250          # milliseconds

    def __post_init__(self) -> None:
        if "*" in self.frontend_hosts:
            raise ValueError("FRONTEND_HOST must not include '*' when CORS credentials are enabled")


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


def mqtt_actuation_allowed(broker_host: str | None = None) -> bool:
    """Fail closed for remote unauthenticated MQTT actuation, except explicit loopback opt-in."""
    host = (broker_host or mas_cfg.mocker.mqtt_broker).strip().lower()
    loopback_hosts = {"localhost", "127.0.0.1", "::1"}
    if host in loopback_hosts:
        return True

    if mas_cfg.app.allow_insecure_local_mqtt:
        logger.warning(
            "DEV-ONLY: insecure MQTT actuation opt-in is enabled for remote broker %s",
            host,
        )
        return True

    if not mas_cfg.app.mqtt_username or not mas_cfg.app.mqtt_password:
        logger.warning(
            "MQTT actuation blocked: broker %s is non-loopback and MQTT credentials are unset",
            host,
        )
        return False

    return True
