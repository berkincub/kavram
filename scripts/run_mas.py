"""
mas_launch.py — INFERENCE_ENGINE Multi-Agent System Orchestrator
=======================================================
Spawns and supervises all four CPU-isolated processes:

  Process 1: APP     — CustomTkinter GUI (Cockpit)
  Process 2: INFERENCE_ENGINE  — BiRNN+GCN Defender (inference engine)
  Process 3: SEMANTIC_GOVERNOR  — Semantic Governor (LLM + KG)
  Process 4: ADVERSARIAL_SIMULATOR  — STPA Storyteller (adversarial simulator)

Inter-Process Communication:
  friday_queue  → INFERENCE_ENGINE emits AlertPacket, SEMANTIC_GOVERNOR reads
  app_queue     → INFERENCE_ENGINE & SEMANTIC_GOVERNOR emit, APP reads
  stop_event    → Broadcast shutdown signal to all processes

Usage:
    python mas_launch.py [--no-mocker] [--no-friday] [--debug]

The GUI process is always started last (it owns the mainloop).
"""
from __future__ import annotations

import sys
import io
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

import argparse
import multiprocessing as mp
import os
import time
from pathlib import Path

ROOT = Path(__file__).parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kavram.core.tts_utils import _speak_tts


class MonitoredQueue:
    def __init__(self, queue):
        self._queue = queue
        self.put_count = mp.Value('i', 0)
        self.get_count = mp.Value('i', 0)

    def put(self, obj, *args, **kwargs):
        res = self._queue.put(obj, *args, **kwargs)
        with self.put_count.get_lock():
            self.put_count.value += 1
        return res

    def put_nowait(self, obj):
        res = self._queue.put_nowait(obj)
        with self.put_count.get_lock():
            self.put_count.value += 1
        return res

    def get(self, *args, **kwargs):
        res = self._queue.get(*args, **kwargs)
        with self.get_count.get_lock():
            self.get_count.value += 1
        return res

    def get_nowait(self):
        res = self._queue.get_nowait()
        with self.get_count.get_lock():
            self.get_count.value += 1
        return res

    def __getattr__(self, name):
        if name == '_queue':
            raise AttributeError("_queue not initialized")
        d = self.__dict__
        if '_queue' in d:
            return getattr(d['_queue'], name)
        raise AttributeError(name)


def _diagnostic_heartbeat(friday_q: MonitoredQueue, app_q: MonitoredQueue, stop_evt: mp.Event) -> None:
    """Background thread to monitor queue sizes, throughput, and detect deadlocks."""
    import threading
    import sys

    def _loop():
        last_friday_size = 0
        last_app_size = 0
        
        last_friday_put = 0
        last_friday_get = 0
        last_app_put = 0
        last_app_get = 0
        
        friday_stuck_ticks = 0
        app_stuck_ticks = 0
        
        while not stop_evt.is_set():
            try:
                # 1. Get current sizes
                try:
                    friday_size = friday_q.qsize()
                except NotImplementedError:
                    friday_size = -1
                except Exception:
                    friday_size = -2
                    
                try:
                    app_size = app_q.qsize()
                except NotImplementedError:
                    app_size = -1
                except Exception:
                    app_size = -2
                
                # 2. Get transaction counters
                cur_friday_put = friday_q.put_count.value
                cur_friday_get = friday_q.get_count.value
                cur_app_put = app_q.put_count.value
                cur_app_get = app_q.get_count.value
                
                # Calculate deltas (throughput in the last 3 seconds)
                friday_in = cur_friday_put - last_friday_put
                friday_out = cur_friday_get - last_friday_get
                app_in = cur_app_put - last_app_put
                app_out = cur_app_get - last_app_get
                
                # 3. Check for potential deadlock/stuck states
                if friday_size > 0 and friday_size == last_friday_size and friday_out == 0:
                    friday_stuck_ticks += 1
                else:
                    friday_stuck_ticks = 0
                    
                if app_size > 0 and app_size == last_app_size and app_out == 0:
                    app_stuck_ticks += 1
                else:
                    app_stuck_ticks = 0
                    
                # Update history
                last_friday_size = friday_size
                last_app_size = app_size
                last_friday_put = cur_friday_put
                last_friday_get = cur_friday_get
                last_app_put = cur_app_put
                last_app_get = cur_app_get
                
                deadlock_warnings = []
                
                # Auto-drain app_q if no UI consumer is attached and queue approaches capacity (>4000)
                if app_size >= 4000:
                    for _ in range(2500):
                        try:
                            app_q.get_nowait()
                        except Exception:
                            break
                    try:
                        app_size = app_q.qsize()
                    except Exception:
                        app_size = 0
                
                # Queue full warnings
                if friday_size >= 1000:
                    deadlock_warnings.append("⚠️ [DEADLOCK ALERT] friday_q is FULL (1000/1000). Inference Engine may hang on put()!")
                if app_size >= 5000:
                    deadlock_warnings.append("⚠️ [DEADLOCK ALERT] app_q is FULL (5000/5000). UI threads may hang on put()!")
                    
                # Stuck warnings (potential deadlocks)
                # if friday_stuck_ticks >= 5: # 15 seconds
                #     deadlock_warnings.append(f"⚠️ [DEADLOCK ALERT] friday_q is STUCK (size={friday_size}, zero gets for 15s). Semantic Governor consumer may be deadlocked!")
                # if app_stuck_ticks >= 5:
                #     deadlock_warnings.append(f"⚠️ [DEADLOCK ALERT] app_q is STUCK (size={app_size}, zero gets for 15s). App consumer may be deadlocked!")
                
                # 4. Print logs to terminal
                # print(f"[TANI] Kuyruk Durumu (3s periyot):\n"
                #       f"  - friday_q: Boyut={friday_size if friday_size >= 0 else 'N/A'}/1000 | Gelen={friday_in} | Giden={friday_out} | TopGelen={cur_friday_put} | TopGiden={cur_friday_get}\n"
                #       f"  - app_q:    Boyut={app_size if app_size >= 0 else 'N/A'}/5000 | Gelen={app_in} | Giden={app_out} | TopGelen={cur_app_put} | TopGiden={cur_app_get}")
                      
                if deadlock_warnings:
                    sys.stderr.write("\033[91m" + "\n".join(deadlock_warnings) + "\033[0m\n")
                    
            except Exception as e:
                print(f"[DIAGNOSTIC] Error in monitor loop: {e}")
                
            time.sleep(3.0)
            
    t = threading.Thread(target=_loop, daemon=True, name="MAS-Diagnostics")
    t.start()
    print("[MAS] 📊 Tani kuyrugu monitoru aktif (3s araliklar)")


# ── Pre-flight banner ─────────────────────────────────────────────────────────

BANNER = r"""
+--------------------------------------------------------------+
|   ACPS_V5  FACILITY  OS  -  MAS  v2.0                        |
|   Multi-Agent System Orchestrator                            |
+--------------------------------------------------------------+
|  INFERENCE_ENGINE  (Defender)    - BiRNN+GCN Inference Process |
|  ADVERSARIAL_SIMULATOR  (Storyteller) - STPA Adversarial Simulator |
|  SEMANTIC_GOVERNOR  (Governor)    - Semantic Sovereign + Power BI |
|  APP     (Cockpit)     - Async GUI (zero-lag observability)  |
+--------------------------------------------------------------+
"""


# ── Process target functions ──────────────────────────────────────────────────

def _acps_v5_target(friday_q, app_q, val_q, cmd_q, stop_evt, benchmark_mode=False):
    """Wrapper to isolate INFERENCE_ENGINE imports inside its own process."""
    from kavram.inference.engine import run_inference_engine
    run_inference_engine(
        friday_queue=friday_q, 
        app_queue=app_q, 
        validation_queue=val_q,
        command_queue=cmd_q,
        stop_event=stop_evt,
        benchmark_mode=benchmark_mode,
    )


def _friday_target(friday_q, app_q, cmd_q, stop_evt):
    """Wrapper to isolate SEMANTIC_GOVERNOR imports inside its own process."""
    from kavram.governor.governor import run_semantic_governor
    run_semantic_governor(
        friday_queue=friday_q, 
        app_queue=app_q, 
        command_queue=cmd_q,
        stop_event=stop_evt
    )


def _mocker_target(stop_evt):
    """Wrapper to isolate ADVERSARIAL_SIMULATOR imports inside its own process."""
    from kavram.simulator.mocker_process import run_adversarial_simulator
    run_adversarial_simulator(stop_event=stop_evt)


def _validator_target(val_q, stop_evt):
    """Wrapper to isolate VALIDATOR_PROCESS imports inside its own process."""
    from kavram.defender.validator_process import run_validation_process
    run_validation_process(validation_queue=val_q, stop_event=stop_evt)


def _headless_target(stop_evt):
    """Wrapper to run the headless core engine."""
    from kavram.defender.backend.headless_engine import run_headless_engine
    run_headless_engine(stop_evt)


def _web_target(stop_evt):
    """Wrapper to isolate and run the PULSE FastAPI backend."""
    import uvicorn
    import sys
    from pathlib import Path
    
    # Ensure web_app is in path
    ROOT = Path(__file__).parent
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
        
    print("[MAS] 🌐 Starting PULSE Web Command Center on http://localhost:8000")
    # Running uvicorn directly
    uvicorn.run("web_app.server:app", host="0.0.0.0", port=8000, log_level="warning")


def _bootstrap_app_sys_path():
    """Ensure defender_agent is importable from the processes."""
    bt = str(ROOT / "defender_agent")
    if bt not in sys.path:
        sys.path.insert(0, bt)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))


# ── Process supervisor ────────────────────────────────────────────────────────

class ProcessSupervisor:
    """
    Monitors child processes and restarts them on unexpected exit.
    Implements a simple exponential backoff for restarts.
    """

    def __init__(self, name: str, target, args: tuple, auto_restart: bool = True):
        self.name         = name
        self._target      = target
        self._args        = args
        self._auto_restart = auto_restart
        self._process: mp.Process | None = None
        self._restart_count = 0
        self._last_start    = 0.0

    def start(self) -> None:
        self._process = mp.Process(
            target=self._target,
            args=self._args,
            name=self.name,
            daemon=False,
        )
        self._process.start()
        self._last_start = time.time()
        print(f"[MAS] ✅ {self.name} started (PID {self._process.pid})")

    def is_alive(self) -> bool:
        return self._process is not None and self._process.is_alive()

    def check_and_restart(self) -> bool:
        """Returns True if a restart was performed."""
        if self.is_alive() or not self._auto_restart:
            return False
        
        # Check if it's a clean shutdown
        if self._process and self._process.exitcode == 0:
            return False

        exit_code = self._process.exitcode if self._process else -1
        backoff = min(30, 2 ** self._restart_count)
        print(
            f"[MAS] ⚠️  {self.name} exited (code={exit_code}). "
            f"Restarting in {backoff}s (attempt {self._restart_count + 1})..."
        )
        time.sleep(backoff)
        self._restart_count += 1
        self.start()
        return True

    def stop(self) -> None:
        if self._process and self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=5)
            if self._process.is_alive():
                self._process.kill()
            print(f"[MAS] 🛑 {self.name} stopped")


# ── Main orchestrator ─────────────────────────────────────────────────────────

def main(args: argparse.Namespace) -> None:
    print(BANNER)
    print(f"[MAS] Python {sys.version}")
    print(f"[MAS] Root: {ROOT}")
    print(f"[MAS] Spawn method: {mp.get_start_method()}\n")

    # ── Shared IPC primitives ─────────────────────────────────────────────────
    # friday_queue: INFERENCE_ENGINE → SEMANTIC_GOVERNOR (AlertPackets, high frequency)
    friday_q = MonitoredQueue(mp.Queue(maxsize=1000))
    # app_queue: Agents → APP (sensor updates + reports + heartbeats)
    app_q    = MonitoredQueue(mp.Queue(maxsize=5000))
    # validation_queue: INFERENCE_ENGINE → VALIDATOR (for asynchronous checks)
    validation_q = mp.Queue(maxsize=5000)
    # command_queue: APP → Agents
    cmd_q    = mp.Queue(maxsize=100)
    # Broadcast stop event
    stop_evt = mp.Event()

    # ── Pre-flight dynamic GCN topology compilation ───────────────────────────
    try:
        print("[MAS] 🛠️  Pre-flight: Compiling dynamic GCN topology matrix...")
        from build_adjacency import build_gcn_topology
        build_gcn_topology()
        
        print("[MAS] 📊 Pre-flight: Generating spatial graph visualization and reports...")
        from visualize_topology import generate_topology_visuals
        generate_topology_visuals()
        
        # Interactive calibration loop
        from kavram.core.config import SESSION_OUTPUTS_DIR, mas_cfg
        import numpy as np
        
        adj_path = SESSION_OUTPUTS_DIR / "adjacency_matrix.npy"
        nodes_path = SESSION_OUTPUTS_DIR / "mapped_nodes.json"
        
        if adj_path.exists() and nodes_path.exists():
            import json
            import random
            with open(nodes_path, "r", encoding="utf-8") as f:
                node_ids = json.load(f)
            A_orig = np.load(str(adj_path))
            N = len(node_ids)
            E = int((np.sum(A_orig > 0.0) - N) // 2)
            
            # Find active edges from A_orig (excluding self-loops)
            all_edges = []
            for i in range(N):
                for j in range(i+1, N):
                    if A_orig[i, j] > 0.0:
                        all_edges.append((i, j))
            
            while True:
                print("\n[MAS] 🧠 Starting baseline spectral calibration...")
                raw_eigenvalues = []
                
                # Simulate 500 steps of eigenvalue checks
                for step in range(1, 501):
                    # Simulate random active subgraph (2 to 8 nodes)
                    n_sub = random.randint(2, min(8, N))
                    active_indices = random.sample(range(N), n_sub)
                    active_set = set(active_indices)
                    
                    # Compile edges between active nodes
                    sub_edges = []
                    idx_map = {old: new for new, old in enumerate(active_indices)}
                    for u, v in all_edges:
                        if u in active_set and v in active_set:
                            sub_edges.append((idx_map[u], idx_map[v]))
                            
                    # Calculate Normalized Laplacian
                    A_sub = np.zeros((n_sub, n_sub), dtype=np.float32)
                    for src, dst in sub_edges:
                        A_sub[src, dst] = 1.0
                        A_sub[dst, src] = 1.0
                    degree = A_sub.sum(axis=1)
                    d_inv_sqrt = np.where(degree > 0, 1.0 / np.sqrt(degree), 0.0)
                    D_inv = np.diag(d_inv_sqrt)
                    L_sub = np.eye(n_sub, dtype=np.float32) - D_inv @ A_sub @ D_inv
                    
                    try:
                        eigvals = np.linalg.eigvalsh(L_sub)
                        non_trivial = [float(ev) for ev in eigvals if 0.0 < ev < 2.0]
                        raw_eigenvalues.extend(non_trivial)
                    except Exception:
                        pass
                        
                    # Progress bar rendering
                    p = int((step / 500) * 100)
                    bar = "█" * (p // 5) + "░" * (20 - (p // 5))
                    sys.stdout.write(f"\r[MAS] 🧠 Learning Baseline: [{bar}] {p}% ({step}/500 steps)")
                    sys.stdout.flush()
                    time.sleep(0.005)
                
                sys.stdout.write("\n")
                _speak_tts("Calibration complete. Ready for approval.")
                
                # Compute threshold
                p95 = float(np.percentile(raw_eigenvalues, 95)) if raw_eigenvalues else 1.5
                p95 = max(0.01, p95)
                
                # Load model summary metadata
                summary_path = SESSION_OUTPUTS_DIR / "model_summary.json"
                sum_data = {}
                if summary_path.exists():
                    try:
                        with open(summary_path, "r", encoding="utf-8") as sf:
                            sum_data = json.load(sf)
                    except Exception:
                        pass
                
                print("\n===================================================")
                print("🔍 BİNA TOPOLOJİ VE ÖĞRENME (LEARNING) ÖZETİ")
                print("===================================================")
                print(f"* Bina Adı (IfcBuilding)       : {sum_data.get('building_name', 'Bilinmeyen Bina')}")
                print(f"* Standart (Schema Version)    : {sum_data.get('schema_version', 'N/A')}")
                print(f"* Toplam Kat Sayısı (Storeys)  : {sum_data.get('total_storeys', 0)}")
                print(f"* Toplam Duvar Sayısı (Walls)  : {sum_data.get('total_walls', 0)}")
                print(f"* Toplam Kapı Sayısı (Doors)    : {sum_data.get('total_doors', 0)}")
                print(f"* Toplam Oda Sayısı (Spaces)   : {sum_data.get('total_spaces', N)}")
                print(f"* Fiziksel Komşuluk Sayısı (E) : {sum_data.get('total_edges', E)}")
                print(f"* Hesaplanan Spektral Eşik     : {p95:.4f}")
                print("===================================================")
                
                if getattr(args, "yes", False) or not sys.stdin.isatty():
                    choice = "Y"
                    print("\n[MAS] 🎯 Auto-approving calibration profile (non-interactive / --yes).")
                else:
                    choice = input("\nDo you approve these topology metrics and calibration profile?\n(Y: Approve & Spawn Mocker | N: Recalibrate | Q: Quit): ").strip().upper()
                
                if choice in ("Y", "YES"):
                    # Save files
                    calib_file = SESSION_OUTPUTS_DIR / "laplacian_calibrated.txt"
                    raw_file = SESSION_OUTPUTS_DIR / "laplacian_eigenvalues.txt"
                    
                    with open(calib_file, "w") as cf:
                        cf.write(f"{p95}\n")
                    with open(raw_file, "w") as rf:
                        for ev in raw_eigenvalues:
                            rf.write(f"{ev}\n")
                            
                    print(f"[MAS] 🎯 Calibration profile saved to {calib_file.name}")
                    if getattr(args, "benchmark_mode", False):
                        args.run_mocker = False
                        print("[MAS] ℹ️ Benchmark mode active: ADVERSARIAL_SIMULATOR (Mocker) is decoupled/disabled for clean replay.")
                    else:
                        print("[MAS] 🚀 Automatically activating consolidated mode (Spawning Mocker inside tree)...")
                        args.run_mocker = True
                    break
                elif choice in ("Q", "QUIT", "EXIT"):
                    print("[MAS] Shutdown initiated by user.")
                    sys.exit(0)
        else:
            print("[MAS] ⚠️ GCN topology files not found. Skipping interactive calibration.")
            
    except Exception as e:
        print(f"[MAS] ⚠️  Pre-flight GCN topology compilation failed: {e}")

    # ── Pre-flight Multi-Department BIM Metraj Report ────────────────────────
    try:
        report_cached = (ROOT / "outputs" / "METRAJ_RAPORU.md").exists()
        if getattr(mas_cfg.acps_v5, "multi_dept_bim_enabled", True) and not getattr(args, "benchmark_mode", False) and not report_cached:
            print("[MAS] 🏢 Pre-flight Multi-Department BIM Takeoff Engine running...")
            from kavram.integrations.cross_discipline.run_metraj_report import run_metraj_analysis
            run_metraj_analysis(output_dir=ROOT / "outputs")
        else:
            print("[MAS] 🏢 Multi-Department BIM Takeoff: Using existing report cache (Skipping heavy IFC extraction).")
    except Exception as e:
        print(f"[MAS] ⚠️ Multi-Department BIM Takeoff step warning: {e}")

    # ── Build supervisors ─────────────────────────────────────────────────────
    supervisors: list[ProcessSupervisor] = []

    if args.run_mocker:
        supervisors.append(ProcessSupervisor(
            name="ADVERSARIAL_SIMULATOR",
            target=_mocker_target,
            args=(stop_evt,),
            auto_restart=True,
        ))
    else:
        print("[MAS] ℹ️  Adversarial Simulator (Mocker) is DECOUPLED (Scenario 1).")
        print("[MAS] ℹ️  To run it independently, open a new terminal and run:")
        print("[MAS]    venv\\Scripts\\python.exe -m adversarial_simulator.mocker_process\n")

    supervisors.append(ProcessSupervisor(
        name="INFERENCE_ENGINE",
        target=_acps_v5_target,
        args=(friday_q, app_q, validation_q, cmd_q, stop_evt, getattr(args, "benchmark_mode", False)),
        auto_restart=True,
    ))

    supervisors.append(ProcessSupervisor(
        name="VALIDATOR_PROCESS",
        target=_validator_target,
        args=(validation_q, stop_evt),
        auto_restart=True,
    ))

    if not args.no_friday:
        supervisors.append(ProcessSupervisor(
            name="SEMANTIC_GOVERNOR",
            target=_friday_target,
            args=(friday_q, app_q, cmd_q, stop_evt),
            auto_restart=True,
        ))

    if args.web:
        supervisors.append(ProcessSupervisor(
            name="PULSE_WEB_SERVER",
            target=_web_target,
            args=(stop_evt,),
            auto_restart=True,
        ))

    # ── Start background processes ────────────────────────────────────────────
    for sv in supervisors:
        sv.start()
        time.sleep(0.5)

    # ── START HEARTBEAT MONITOR (CRITICAL FIX) ────────────────────────────────
    _supervisor_heartbeat(supervisors, stop_evt)

    # ── START DIAGNOSTIC MONITOR ──────────────────────────────────────────────
    _diagnostic_heartbeat(friday_q, app_q, stop_evt)

    print(f"\n[MAS] All background processes started. Launching Headless Core...\n")

    # ── Headless Core (runs in main process) ────────────
    try:
        _bootstrap_app_sys_path()
        from kavram.defender.backend.headless_engine import run_headless_engine
        run_headless_engine(stop_event=stop_evt)

    except KeyboardInterrupt:
        print("\n[MAS] Ctrl+C received — initiating shutdown...")
    finally:
        print("[MAS] Broadcasting stop signal to all processes...")
        stop_evt.set()
        for sv in supervisors:
            sv.stop()
        print("[MAS] All processes terminated. Goodbye.")


# ── Supervisor heartbeat loop ─────────────────────────────────────────────────

def _supervisor_heartbeat(supervisors: list, stop_evt: mp.Event) -> None:
    """Background thread that monitors and restarts crashed processes."""
    import threading
    def _loop():
        while not stop_evt.is_set():
            restarted = False
            for sv in supervisors:
                if sv.check_and_restart():
                    restarted = True
            
            # If we restarted something, check again sooner, otherwise wait
            time.sleep(1.0 if restarted else 5.0)

    t = threading.Thread(target=_loop, daemon=True, name="MAS-Supervisor")
    t.start()
    print("[MAS] 💓 Supervisor heartbeat active")


# ── CLI entry ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Windows requires spawn (not fork)
    mp.set_start_method("spawn", force=True)

    parser = argparse.ArgumentParser(
        description="INFERENCE_ENGINE Facility OS — Multi-Agent System Launcher"
    )
    parser.add_argument("--run-mocker", action="store_true",
                        help="Launch the ADVERSARIAL_SIMULATOR inside the process tree (Scenario 2)")
    parser.add_argument("--no-friday", action="store_true",
                        help="Do not start the SEMANTIC_GOVERNOR semantic governor")
    parser.add_argument("--web", action="store_true",
                        help="Start the PULSE Web Command Center (FastAPI)")
    parser.add_argument("--benchmark-mode", action="store_true",
                        help="Bypass entropy penalty and severity suppression for pure benchmark validation")
    parser.add_argument("-y", "--yes", action="store_true",
                        help="Auto-approve calibration prompt without interactive input")
    parser.add_argument("--debug", action="store_true",
                        help="Enable verbose debug output")
    args = parser.parse_args()

    if args.debug:
        os.environ["DEBUG"] = "1"

    main(args)
