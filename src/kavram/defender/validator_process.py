"""
defender_agent/validator_process.py — Validation Suite Process
=============================================================
Consumes alert packets and telemetry from validation_q. Runs 12 validation
metrics (Shapiro-Wilk normal distribution check, Binomial Bias, Shannon Entropy, etc.)
and flushes validation statistics to the dated output folder.
"""
from __future__ import annotations

import json
import math
import multiprocessing
import sys
import time
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kavram.core.config import SESSION_OUTPUTS_DIR, mas_cfg
from kavram.core.protocol import AlertPacket

class ValidationSuite:
    def __init__(self):
        # Rolling histories for statistical tests (node_id -> history)
        self.score_history = defaultdict(lambda: deque(maxlen=20))
        self.value_history = defaultdict(lambda: defaultdict(lambda: deque(maxlen=20)))
        self.arrival_history = defaultdict(lambda: deque(maxlen=50))
        self.mitigation_log = {}  # node_id -> timestamp of mitigation
        
        # Aggregated stats
        self.processed_packets = 0
        self.blocked_hallucinations = 0
        self.blocked_false_shepherds = 0
        self.failed_mitigations = 0
        self.total_entropy_log = []
        self.range_violations = 0
        self.flatline_violations = 0
        self.jitter_violations = 0
        
        # Sensor bounds for ranges check
        self.bounds = {
            "temperature": (-10.0, 75.0),
            "humidity": (5.0, 95.0),
            "CO2": (200.0, 3000.0),
            "energy_consumption": (0.0, 50.0),
            "vibration": (0.0, 2.0),
            "pressure": (90.0, 115.0),
            "air_quality_index": (0.0, 500.0),
            "occupancy": (0.0, 1.0),
        }

        # Benchmark-excluded constant channels and their known nominal values
        self.benchmark_excluded_constants = {
            "CO2": 450.0,
            "vibration": 0.01,
            "air_quality_index": 70.0,
            "occupancy": 0.0,
        }

    def validate_packet(self, packet: AlertPacket) -> dict:
        node_id = packet.node_id
        score = packet.anomaly_score
        snapshot = packet.sensor_snapshot
        
        # Append histories
        self.score_history[node_id].append(score)
        self.arrival_history[node_id].append(time.time())
        for ch, val in snapshot.items():
            if isinstance(val, (int, float)):
                self.value_history[node_id][ch].append(float(val))
                
        self.processed_packets += 1
        
        # ── Metric 1: Shapiro-Wilk Normal Distribution Filter ──────────────────
        shapiro_ok = True
        scores = list(self.score_history[node_id])
        if len(scores) >= 10:
            try:
                # If scores are too uniform (e.g. all same), shapiro raises warning or error
                if len(set(scores)) > 1:
                    _, p_val = stats.shapiro(scores)
                    if p_val > 0.05:
                        # Distribution is normal (meaning evenly spread noise, likely a hallucination spike)
                        shapiro_ok = False
                        self.blocked_hallucinations += 1
            except Exception:
                import sys
                import traceback
                sys.stderr.write("\033[91m")
                traceback.print_exc()
                sys.stderr.write("\033[0m")
                
        # ── Metric 2: Binomial Bias Blocker (False Shepherd Prevention) ────────
        binomial_ok = True
        active_count = len([n for n, hist in self.score_history.items() if len(hist) > 0 and hist[-1] > 0.40])
        n_total = 130  # Max active GCN nodes
        p_false_alarm = 0.01  # Expected baseline false alarm rate
        if active_count > 1:
            try:
                # Probability of having >= active_count active nodes by pure chance
                res = stats.binomtest(active_count, n_total, p_false_alarm, alternative='greater')
                if res.pvalue > 0.05:
                    binomial_ok = False
                    self.blocked_false_shepherds += 1
            except Exception:
                import sys
                import traceback
                sys.stderr.write("\033[91m")
                traceback.print_exc()
                sys.stderr.write("\033[0m")

        # ── Metric 3: Shannon Entropy Alert Fatigue Tracker ────────────────────
        shannon_entropy = 0.0
        latest_scores = [hist[-1] for hist in self.score_history.values() if len(hist) > 0]
        if latest_scores:
            s_sum = sum(latest_scores)
            if s_sum > 0:
                probs = [s / s_sum for s in latest_scores if s > 0]
                shannon_entropy = -sum(p * math.log2(p) for p in probs)
                self.total_entropy_log.append(shannon_entropy)

        # ── Metric 4: Sensor Range Bounds Check ────────────────────────────────
        range_ok = True
        is_bench_source = snapshot.get("_source") == "LBNL_REPLAY"
        for ch, (min_b, max_b) in self.bounds.items():
            if ch == "pressure" and is_bench_source:
                min_b, max_b = -10.0, 20.0
            val = snapshot.get(ch)
            if val is not None:
                try:
                    f_val = float(val)
                    if f_val < min_b or f_val > max_b:
                        range_ok = False
                        self.range_violations += 1
                except ValueError:
                    import sys
                    import traceback
                    sys.stderr.write("\033[91m")
                    traceback.print_exc()
                    sys.stderr.write("\033[0m")

        # ── Metric 5: Timestamp Temporal Validity Check ────────────────────────
        time_ok = True
        # Verify packet timestamp is not in the future
        try:
            p_time = datetime.fromisoformat(packet.timestamp)
            if (p_time - datetime.now()).total_seconds() > 300: # 5 minutes future limit
                time_ok = False
        except Exception:
            time_ok = False

        # ── Metric 6: Sensor Flatline Detection ────────────────────────────────
        flatline_ok = True
        is_lbnl_replay = (
            getattr(packet, "_source", None) == "LBNL_REPLAY"
            or snapshot.get("_source") == "LBNL_REPLAY"
        )
        for ch, hist in self.value_history[node_id].items():
            if is_lbnl_replay and ch in self.benchmark_excluded_constants:
                # Skip flatline detection for nominal constant-fill channels
                if hist and abs(hist[-1] - self.benchmark_excluded_constants[ch]) < 1e-4:
                    continue
            if len(hist) >= 15:
                # If sensor value stays exactly the same for 15 steps
                if len(set(list(hist)[-15:])) == 1:
                    flatline_ok = False
                    self.flatline_violations += 1
                    break

        # ── Metric 7: Sudden Value Spike Detection (Z-Score Deviation) ────────
        spike_ok = True
        for ch, hist in self.value_history[node_id].items():
            if len(hist) >= 10:
                vals = list(hist)[:-1]
                latest = hist[-1]
                mu, sigma = np.mean(vals), np.std(vals)
                if sigma > 0.001:
                    z = abs((latest - mu) / sigma)
                    if z > 5.0:  # Spike threshold
                        spike_ok = False

        # ── Metric 8: Missing Value Rate Tracker ────────────────────────────────
        missing_rate_ok = True
        # If too many values are exactly 0.0 or nominal-equivalent indicating dropouts
        zero_count = sum(1 for ch in self.bounds if snapshot.get(ch) == 0.0)
        if zero_count >= 4:
            missing_rate_ok = False

        # ── Metric 9: Kalman Innovation Outlier Check ──────────────────────────
        innovation_ok = True
        # Simply check if the anomaly score changed by more than 0.5 in a single step
        if len(scores) >= 2:
            if abs(scores[-1] - scores[-2]) > 0.5:
                innovation_ok = False

        # ── Metric 10: Drift Divergence Check ──────────────────────────────────
        drift_ok = True
        for ch, hist in self.value_history[node_id].items():
            if len(hist) >= 20 and ch in self.bounds:
                vals = list(hist)
                # Compute difference between start and end of rolling window
                if abs(vals[-1] - vals[0]) > (self.bounds[ch][1] - self.bounds[ch][0]) * 0.3:
                    drift_ok = False

        # ── Metric 11: MQTT Telemetry Jitter Check ─────────────────────────────
        jitter_ok = True
        arrs = list(self.arrival_history[node_id])
        if len(arrs) >= 10:
            diffs = np.diff(arrs)
            jitter = float(np.std(diffs))
            if jitter > 2.0:  # Jitter threshold of 2 seconds variance
                jitter_ok = False
                self.jitter_violations += 1

        # ── Metric 12: Mitigation Validation (Loop Closure) ───────────────────
        mitigation_validated = True
        if node_id in self.mitigation_log:
            mitig_info = self.mitigation_log[node_id]
            triggered_at = mitig_info["triggered_at"]
            curr_score = self.score_history[node_id][-1]
            
            if time.time() - triggered_at > 60.0:
                if curr_score < 0.40:
                    mitigation_validated = True
                else:
                    mitigation_validated = False
                    self.failed_mitigations += 1
                del self.mitigation_log[node_id]
            elif curr_score < 0.40:
                mitigation_validated = True
                del self.mitigation_log[node_id]
            else:
                mitigation_validated = True

        if getattr(packet, "mitigation_triggered", False) and node_id not in self.mitigation_log:
            self.mitigation_log[node_id] = {
                "triggered_at": time.time(),
                "score_at_trigger": score,
            }

        return {
            "node_id":                 node_id,
            "shapiro_ok":              shapiro_ok,
            "binomial_ok":             binomial_ok,
            "shannon_entropy":         shannon_entropy,
            "range_ok":                range_ok,
            "time_ok":                 time_ok,
            "flatline_ok":             flatline_ok,
            "spike_ok":                spike_ok,
            "missing_rate_ok":         missing_rate_ok,
            "innovation_ok":           innovation_ok,
            "drift_ok":                drift_ok,
            "jitter_ok":               jitter_ok,
            "mitigation_validated":    mitigation_validated,
            "timestamp":               datetime.now().isoformat()
        }

    def write_report(self) -> None:
        report_data = {
            "summary": {
                "timestamp":                datetime.now().isoformat(),
                "processed_packets":        self.processed_packets,
                "blocked_hallucinations":   self.blocked_hallucinations,
                "blocked_false_shepherds":  self.blocked_false_shepherds,
                "failed_mitigations":       self.failed_mitigations,
                "range_violations":         self.range_violations,
                "flatline_violations":      self.flatline_violations,
                "jitter_violations":        self.jitter_violations,
                "average_shannon_entropy":  float(np.mean(self.total_entropy_log)) if self.total_entropy_log else 0.0
            }
        }
        
        # Save JSON
        json_path = SESSION_OUTPUTS_DIR / "validation_report.json"
        try:
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(report_data, f, indent=2)
        except Exception as e:
            print(f"[VALIDATOR] Failed to write JSON report: {e}")
            
        # Save Markdown Report
        md_path = SESSION_OUTPUTS_DIR / "validation_report.md"
        try:
            md_content = f"""# ACPS v5 Validation Suite Report
Generated: {datetime.now().strftime('%d.%m.%Y %H:%M:%S')}

## Summary Statistics
*   **Total Processed Telemetry Packets:** {self.processed_packets}
*   **Blocked Hallucination Spikes (Shapiro-Wilk):** {self.blocked_hallucinations}
*   **Blocked False Shepherd Alerts (Binomial):** {self.blocked_false_shepherds}
*   **Failed Autonomous Mitigations (Loop Closure):** {self.failed_mitigations}
*   **Range Out-of-Bounds Detections:** {self.range_violations}
*   **Sensor Flatline Hardware Errors:** {self.flatline_violations}
*   **Network Packet Arrival Jitter Warnings:** {self.jitter_violations}
*   **Mean Information Entropy (Shannon):** {report_data['summary']['average_shannon_entropy']:.4f} bits

---
*Autonomous Cyber-Physical Systems (ACPS) Validation Engine*
"""
            with open(md_path, "w", encoding="utf-8") as f:
                f.write(md_content)
        except Exception as e:
            print(f"[VALIDATOR] Failed to write Markdown report: {e}")


def run_validation_process(validation_queue: multiprocessing.Queue, stop_event: multiprocessing.Event = None) -> None:
    print("[VALIDATOR] Validator process starting...")
    suite = ValidationSuite()
    last_report_time = time.time()
    
    try:
        while True:
            if stop_event and stop_event.is_set():
                break
                
            try:
                # Read alert packets from validation queue
                packet = validation_queue.get(timeout=1.0)
                if isinstance(packet, AlertPacket):
                    suite.validate_packet(packet)
            except Exception as e:
                # Queue empty timeout is normal control flow
                if e.__class__.__name__ == 'Empty':
                    pass
                else:
                    import sys
                    import traceback
                    sys.stderr.write("\033[91m")
                    traceback.print_exc()
                    sys.stderr.write("\033[0m")
                
            # Periodically write report every 10 seconds
            if time.time() - last_report_time > 10.0:
                suite.write_report()
                last_report_time = time.time()
                
    except KeyboardInterrupt:
        print("[VALIDATOR] Shutdown requested via keyboard.")
    finally:
        suite.write_report()
        print("[VALIDATOR] Validator process stopped.")

if __name__ == "__main__":
    # Test runner
    q = multiprocessing.Queue()
    run_validation_process(q)
