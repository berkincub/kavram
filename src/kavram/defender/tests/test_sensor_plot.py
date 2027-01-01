"""
tests/test_sensor_plot.py — Sensor Simulator Visual Test
=========================================================
Generates 3 nodes (seq_len=24) with one distinct anomaly each, then plots
all 8 sensor channels side-by-side and saves to outputs/sensor_test.png.

Run:
    python tests/test_sensor_plot.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")          # headless — no display needed
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import sys

# Allow running from project root or from tests/
sys.path.insert(0, str(Path(__file__).parent.parent))

from kavram.defender.data.sensor_simulator import SensorSimulator, CHANNEL_SPECS

# ── Config ─────────────────────────────────────────────────────────────────────
OUTPUT_DIR  = Path(__file__).parent.parent / "outputs"
OUTPUT_FILE = OUTPUT_DIR / "sensor_test.png"

NODE_LABELS = [
    "Node 0 — Spike anomaly",
    "Node 1 — Drift anomaly",
    "Node 2 — Flatline anomaly",
]
ANOMALY_TYPES = ["spike", "drift", "flatline"]

# Colour palette per node (normal line, anomaly highlight)
NODE_COLOURS = ["#4FC3F7", "#81C784", "#FFB74D"]   # sky-blue, green, amber
BASELINE_ALPHA = 0.35
ANOMALY_ALPHA  = 0.90

CHANNEL_NAMES = [spec[1].replace("_", " ").title() for spec in CHANNEL_SPECS]
NUM_CHANNELS   = len(CHANNEL_NAMES)   # 8
NUM_NODES      = 3
SEQ_LEN        = 24


def _make_figure(data: np.ndarray, baseline: np.ndarray):
    """
    Build a (8 rows × 3 cols) figure.

    Parameters
    ----------
    data     : [3, 24, 8] – anomaly-injected signals
    baseline : [3, 24, 8] – clean reference signals (NO anomalies)
    """
    fig = plt.figure(figsize=(18, 22), facecolor="#0F1117")
    fig.suptitle(
        "Sensor Simulator — Anomaly Injection Test\n"
        "3 Nodes × 8 Channels × 24 Time-steps",
        fontsize=16,
        fontweight="bold",
        color="white",
        y=0.995,
    )

    gs = gridspec.GridSpec(
        NUM_CHANNELS, NUM_NODES,
        figure=fig,
        hspace=0.55,
        wspace=0.30,
        left=0.06, right=0.97,
        top=0.96, bottom=0.04,
    )

    t = np.arange(SEQ_LEN)

    for ch_idx in range(NUM_CHANNELS):
        for node_idx in range(NUM_NODES):
            ax = fig.add_subplot(gs[ch_idx, node_idx])
            ax.set_facecolor("#1A1D27")
            for spine in ax.spines.values():
                spine.set_edgecolor("#2E3148")

            colour = NODE_COLOURS[node_idx]

            # Dashed baseline (clean signal)
            ax.plot(
                t, baseline[node_idx, :, ch_idx],
                color=colour, alpha=BASELINE_ALPHA,
                linewidth=1.2, linestyle="--",
                label="baseline",
            )
            # Solid anomalous signal
            ax.plot(
                t, data[node_idx, :, ch_idx],
                color=colour, alpha=ANOMALY_ALPHA,
                linewidth=1.8,
                label="anomaly",
            )

            # Shade the difference to make the anomaly pop
            ax.fill_between(
                t,
                baseline[node_idx, :, ch_idx],
                data[node_idx, :, ch_idx],
                color=colour, alpha=0.12,
            )

            # Column header (node label) on the first channel row only
            if ch_idx == 0:
                ax.set_title(
                    NODE_LABELS[node_idx],
                    fontsize=9, fontweight="bold",
                    color=colour, pad=6,
                )

            # Channel label on the left-most column only
            if node_idx == 0:
                ax.set_ylabel(
                    CHANNEL_NAMES[ch_idx],
                    fontsize=8, color="#A0A8C0",
                    labelpad=4,
                )

            # X-axis tick labels only on the bottom row
            if ch_idx == NUM_CHANNELS - 1:
                ax.set_xlabel("Hour", fontsize=7, color="#607080")
                ax.tick_params(axis="x", colors="#607080", labelsize=7)
            else:
                ax.tick_params(axis="x", labelbottom=False, length=0)

            ax.tick_params(axis="y", colors="#607080", labelsize=7)
            ax.xaxis.set_major_locator(plt.MultipleLocator(6))
            ax.grid(color="#2E3148", linewidth=0.5, linestyle=":")

    # Global legend (dashed = baseline, solid = anomaly)
    legend_handles = [
        plt.Line2D([0], [0], color="white", alpha=BASELINE_ALPHA,
                   linewidth=1.4, linestyle="--", label="Baseline (clean)"),
        plt.Line2D([0], [0], color="white", alpha=ANOMALY_ALPHA,
                   linewidth=1.8, label="Anomalous signal"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=2,
        fontsize=9,
        framealpha=0.15,
        labelcolor="white",
        facecolor="#1A1D27",
        edgecolor="#2E3148",
        bbox_to_anchor=(0.5, 0.005),
    )

    return fig


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. Generate clean baseline (no anomalies) ──────────────────────────
    sim_clean = SensorSimulator(num_nodes=NUM_NODES, seq_len=SEQ_LEN, seed=42)
    baseline  = sim_clean.generate().numpy()          # [3, 24, 8]

    # ── 2. Generate one anomaly per node ───────────────────────────────────
    sim = SensorSimulator(num_nodes=NUM_NODES, seq_len=SEQ_LEN, seed=42)

    # Each inject_anomaly call produces a fresh tensor; we build the combined
    # array by stitching the relevant row from each call.
    combined = baseline.copy()
    for node_idx, anomaly_type in enumerate(ANOMALY_TYPES):
        result = sim.inject_anomalies(
            node_indices=[node_idx],
            anomaly_type=anomaly_type,
        ).numpy()                                     # [3, 24, 8]
        combined[node_idx] = result[node_idx]

    # ── 3. Plot ────────────────────────────────────────────────────────────
    fig = _make_figure(combined, baseline)
    fig.savefig(OUTPUT_FILE, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    print(f"[OK] Figure saved → {OUTPUT_FILE.resolve()}")

    # ── 4. Quick shape / sanity assertions ────────────────────────────────
    assert baseline.shape  == (NUM_NODES, SEQ_LEN, 8), "Baseline shape mismatch"
    assert combined.shape  == (NUM_NODES, SEQ_LEN, 8), "Combined shape mismatch"

    # Spike / drift / flatline should differ from baseline on their node
    assert not np.allclose(combined[0], baseline[0], atol=1e-3), \
        "Node 0 spike: no deviation from baseline detected"
    assert not np.allclose(combined[1], baseline[1], atol=1e-3), \
        "Node 1 drift: no deviation from baseline detected"
    assert not np.allclose(combined[2], baseline[2], atol=1e-3), \
        "Node 2 flatline: no deviation from baseline detected"

    # Flatline: at least one channel should have near-zero variance from mid-point
    flatline_data = combined[2, SEQ_LEN // 3:, :]
    channel_vars  = flatline_data.var(axis=0)
    assert channel_vars.min() < 1e-4, \
        f"Node 2 flatline: expected at least one frozen channel; vars={channel_vars}"

    print("[OK] All assertions passed.")


if __name__ == "__main__":
    main()
