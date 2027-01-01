"""Entry point for legacy BiRNN-GCN facility research inference."""
import sys
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

import argparse
from loguru import logger

from config import cfg
from data.bim_extractor import BIMExtractor
from data.sensor_simulator import SensorSimulator
from models.hybrid import FacilityHybridModel
from agents.facility_agent import run_agent
from utils import reporter


def run_inference(mode: str = "mock"):
    logger.info(f"=== Facility Management BiRNN-GCN | mode={mode} ===")

    # Build the BIM graph.
    extractor = BIMExtractor(cfg.bim)

    if mode == "mock":
        graph_data = extractor.load_mock(num_nodes=270, num_edges=1840)
    else:
        graph_data = extractor.load()   # reads cfg.bim.ifc_path

    node_ids = getattr(graph_data, "node_ids", [str(i) for i in range(graph_data.num_nodes)])
    logger.info(f"Graph loaded: {graph_data.num_nodes} nodes, {graph_data.num_edges} edges")

    # Run model inference.
    model = FacilityHybridModel(cfg, sensor_dim=8)
    logger.info(f"Model parameters: {model.count_parameters():,}")

    sim = SensorSimulator(
        num_nodes=graph_data.num_nodes,
        seq_len=cfg.birnn.seq_len,
        seed=cfg.seed,
    )
    # Add synthetic anomalies to the sample input.
    sensor_seq = sim.inject_anomalies(
        node_indices=list(range(5)),
        anomaly_type="spike",
    )

    output = model.infer(graph_data, sensor_seq, device=cfg.device)

    logger.info(f"Predictions shape:    {output['predictions'].shape}")
    logger.info(f"Anomaly scores shape: {output['anomaly_scores'].shape}")
    logger.info(f"Max anomaly score:    {output['anomaly_scores'].max().item():.4f}")

    # Run the optional agent workflow.
    final_state = None
    try:
        final_state = run_agent(output, node_ids, cfg.agent)
        logger.info(f"Agent finished. Flagged nodes: {final_state['flagged_nodes']}")
    except Exception as e:
        logger.warning(f"Agent skipped (LLM not configured): {e}")
        logger.info("Model outputs available — connect an LLM to activate agent.")

    # Generate a report.
    csv_path = reporter.save(output, node_ids, final_state)
    logger.info(f"Results saved → {csv_path}")

    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["mock", "ifc", "train"], default="mock")
    args = parser.parse_args()

    if args.mode == "train":
        parser.error("Training is unavailable because no validated labeled dataset is configured.")
    else:
        run_inference(mode=args.mode)
