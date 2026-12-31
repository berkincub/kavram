"""
main.py — BiRNN-GCN Facility Management System
Entry point — wires all four layers together.

Run modes:
    python main.py --mode mock      # synthetic data, no IFC needed
    python main.py --mode ifc       # real IFC file (set path in config.py)
    python main.py --mode train     # training loop skeleton
"""
import sys
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

import argparse
import torch
from loguru import logger

from config import cfg
from data.bim_extractor import BIMExtractor
from data.sensor_simulator import SensorSimulator
from models.hybrid import FacilityHybridModel
from agents.facility_agent import run_agent
from utils import reporter


def run_inference(mode: str = "mock"):
    logger.info(f"=== Facility Management BiRNN-GCN | mode={mode} ===")

    # ── Layer 1: BIM → Graph ───────────────────────────────────────────────────
    extractor = BIMExtractor(cfg.bim)

    if mode == "mock":
        graph_data = extractor.load_mock(num_nodes=270, num_edges=1840)
    else:
        graph_data = extractor.load()   # reads cfg.bim.ifc_path

    node_ids = getattr(graph_data, "node_ids", [str(i) for i in range(graph_data.num_nodes)])
    logger.info(f"Graph loaded: {graph_data.num_nodes} nodes, {graph_data.num_edges} edges")

    # ── Layer 2 + 3: Hybrid Model ──────────────────────────────────────────────
    model = FacilityHybridModel(cfg, sensor_dim=8)
    logger.info(f"Model parameters: {model.count_parameters():,}")

    sim = SensorSimulator(
        num_nodes=graph_data.num_nodes,
        seq_len=cfg.birnn.seq_len,
        seed=cfg.seed,
    )
    # Inject spike anomalies into first 5 nodes for demonstration
    sensor_seq = sim.inject_anomalies(
        node_indices=list(range(5)),
        anomaly_type="spike",
    )

    output = model.infer(graph_data, sensor_seq, device=cfg.device)

    logger.info(f"Predictions shape:    {output['predictions'].shape}")
    logger.info(f"Anomaly scores shape: {output['anomaly_scores'].shape}")
    logger.info(f"Max anomaly score:    {output['anomaly_scores'].max().item():.4f}")

    # ── Layer 4: Agent ─────────────────────────────────────────────────────────
    # NOTE: agent requires OPENAI_API_KEY (or swap to Ollama/Anthropic).
    #       Comment out if running without LLM access.
    final_state = None
    try:
        final_state = run_agent(output, node_ids, cfg.agent)
        logger.info(f"Agent finished. Flagged nodes: {final_state['flagged_nodes']}")
    except Exception as e:
        logger.warning(f"Agent skipped (LLM not configured): {e}")
        logger.info("Model outputs available — connect an LLM to activate agent.")

    # ── Layer 5: Report ────────────────────────────────────────────────────────
    csv_path = reporter.save(output, node_ids, final_state)
    logger.info(f"Results saved → {csv_path}")

    return output


def run_training():
    """Skeleton training loop — fill in dataset + loss."""
    from torch.optim import AdamW

    graph_data = BIMExtractor(cfg.bim).load_mock()
    model      = FacilityHybridModel(cfg, sensor_dim=8).to(cfg.device)
    optimizer  = AdamW(model.parameters(), lr=1e-3)
    mse_loss_fn = torch.nn.MSELoss()

    def focal_loss_fn(preds, targets, alpha=0.25, gamma=2.0):
        bce = torch.nn.functional.binary_cross_entropy(preds, targets, reduction='none')
        p_t = preds * targets + (1 - preds) * (1 - targets)
        loss = alpha * (1 - p_t) ** gamma * bce
        return loss.mean()

    model.train()
    for epoch in range(10):
        _sim = SensorSimulator(
            num_nodes=graph_data.num_nodes,
            seq_len=cfg.birnn.seq_len,
            seed=cfg.seed + epoch,
        )
        sensor_seq = _sim.generate()
        sensor_seq = sensor_seq.to(cfg.device)
        graph_data = graph_data.to(cfg.device)

        optimizer.zero_grad()
        out = model(graph_data, sensor_seq)

        # TODO: replace random target with real sensor labels
        target_preds = torch.randn_like(out["predictions"])
        target_anom  = torch.randint(0, 2, out["anomaly_scores"].shape, dtype=torch.float32).to(cfg.device)
        
        loss_pred = mse_loss_fn(out["predictions"], target_preds)
        loss_anom = focal_loss_fn(out["anomaly_scores"], target_anom, gamma=cfg.birnn.focal_gamma)
        loss = loss_pred + loss_anom
        
        loss.backward()
        optimizer.step()

        logger.info(f"Epoch {epoch+1:02d} | loss={loss.item():.4f}")

    torch.save(model.state_dict(), cfg.MODEL_DIR / "hybrid_model.pt")
    logger.success("Training complete — model saved.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["mock", "ifc", "train"], default="mock")
    args = parser.parse_args()

    if args.mode == "train":
        run_training()
    else:
        run_inference(mode=args.mode)
