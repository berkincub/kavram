"""
config.py — Central configuration for BiRNN-GCN Facility Management System
All tuneable parameters live here. Override via .env or CLI args.
"""
from dataclasses import dataclass, field
from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT_DIR   = Path(__file__).parent
PROJECT_ROOT = ROOT_DIR.parent
DATA_DIR   = ROOT_DIR / "data" / "raw"
GRAPH_DIR  = ROOT_DIR / "data" / "graphs"
MODEL_DIR  = ROOT_DIR / "models" / "checkpoints"
IFC_FILE   = PROJECT_ROOT / "inputs" / "ifc" / "NBU_MedicalClinic_Arch_LOD500.ifc"

for d in [DATA_DIR, GRAPH_DIR, MODEL_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ── Layer 1: BIM Extraction ────────────────────────────────────────────────────
@dataclass
class BIMConfig:
    ifc_path: str = str(IFC_FILE)

    # Which IFC relationship types become EDGES
    spatial_relations: list = field(default_factory=lambda: [
        "IfcRelContainedInSpatialStructure",
        "IfcRelAggregates",
        "IfcRelConnectsElements",
        "IfcRelSpaceBoundary",
    ])

    # Node feature keys to extract from PropertySets
    node_feature_keys: list = field(default_factory=lambda: [
        "Name", "ObjectType", "GlobalId",
        "LoadBearing", "IsExternal",          # structural props
        "ThermalTransmittance", "FireRating",  # facility-relevant props
    ])

    # Drop geometry — keep only topology + semantics
    skip_geometry: bool = True


# ── Layer 2: GCN ──────────────────────────────────────────────────────────────
@dataclass
class GCNConfig:
    in_channels:  int   = 64    # node feature dim after encoding
    hidden_channels: int = 128
    out_channels: int   = 64    # embedding dim fed into BiRNN
    num_layers:   int   = 3
    dropout:      float = 0.2
    conv_type:    str   = "GCNConv"  # GCNConv | GATConv | ChebConv


# ── Layer 3: BiRNN ─────────────────────────────────────────────────────────────
@dataclass
class BiRNNConfig:
    input_size:   int   = 64    # = GCNConfig.out_channels
    hidden_size:  int   = 128
    num_layers:   int   = 2
    dropout:      float = 0.2
    bidirectional: bool = True
    rnn_type:     str   = "GRU"  # GRU | LSTM

    # Sensor sliding window
    seq_len:      int   = 24    # 24 time-steps (e.g. hours)
    pred_horizon: int   = 6     # predict 6 steps ahead
    
    # Model Calibration
    temperature:  float = 2.0   # To soften anomaly logits
    focal_gamma:  float = 2.0   # To penalize false positives during training


# ── Layer 4: Agent ─────────────────────────────────────────────────────────────
@dataclass
class AgentConfig:
    llm_model:       str   = "gpt-4o-mini"   # swap freely
    llm_temperature: float = 0.1
    anomaly_threshold: float = 0.60           # score above → trigger alert (raised from 0.40)
    max_agent_iterations: int = 10

    # Tool endpoints (fill from env or service registry)
    cmms_api_url: str = os.getenv("CMMS_API_URL", "http://localhost:8080/cmms")
    alert_webhook: str = os.getenv("ALERT_WEBHOOK", "http://localhost:8080/alert")


# ── Master config ──────────────────────────────────────────────────────────────
@dataclass
class Config:
    bim:   BIMConfig   = field(default_factory=BIMConfig)
    gcn:   GCNConfig   = field(default_factory=GCNConfig)
    birnn: BiRNNConfig = field(default_factory=BiRNNConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)

    device: str = "cuda" if os.getenv("USE_CUDA", "").lower() in ("true", "1", "yes", "on") else "cpu"
    seed:   int = 42
    debug:  bool = os.getenv("DEBUG", "").lower() in ("true", "1", "yes", "on")


cfg = Config()
