"""
elite_cps/zmq_loop.py — ZeroMQ IPC & Process Isolation
======================================================
Strict separation of Async I/O from Matrix math.
- ZMQ handles millions of MQTT/sensor messages in the asyncio event loop.
- ProcessPoolExecutor executes PyTorch and Mahalanobis math without blocking the GIL.
"""
import asyncio
import json
import logging
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from .safety import CyberPhysicalSafetyFilter
from .anomaly import MahalanobisShermanMorrison

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [ZMQ_IPC] - %(message)s')

# Global ML singletons for the worker process
_mahalanobis = None
_safety_filter = None

def worker_init(n_dims: int):
    """Initializes heavy math objects locally in the worker process (avoiding Pickling)."""
    global _mahalanobis, _safety_filter
    _mahalanobis = MahalanobisShermanMorrison(n_dims=n_dims)
    _safety_filter = CyberPhysicalSafetyFilter(state_dim=n_dims)

def heavy_math_task(raw_data: list) -> dict:
    """Executed entirely outside the asyncio event loop."""
    vec = np.array(raw_data, dtype=np.float64)
    
    # 1. Update Mahalanobis using Sherman-Morrison O(N^2)
    m_dist = _mahalanobis.update_and_distance(vec)
    
    # 2. Kalman + Lyapunov Safety Check
    safety_state = _safety_filter.step(vec)
    
    return {
        "mahalanobis": m_dist,
        "safety_action": safety_state["action"],
        "reason": safety_state["reason"]
    }


class ZeroMQOrchestrator:
    def __init__(self, bind_addr: str = "tcp://127.0.0.1:5555"):
        try:
            import zmq
            import zmq.asyncio
        except ImportError as exc:
            raise ImportError(
                "pyzmq is required for ZeroMQOrchestrator. Install with: pip install -e '.[cps]'"
            ) from exc

        self.context = zmq.asyncio.Context()
        self.socket_sub = self.context.socket(zmq.SUB)
        self.socket_sub.bind(bind_addr)
        self.socket_sub.setsockopt_string(zmq.SUBSCRIBE, "")
        
        self.socket_pub = self.context.socket(zmq.PUB)
        self.socket_pub.bind("tcp://127.0.0.1:5556")  # Output channel
        
        # Max Workers = CPU Cores
        self.executor = ProcessPoolExecutor(max_workers=4, initializer=worker_init, initargs=(3,))
        
    async def run_loop(self):
        logging.info("ZeroMQ Edge Loop Started. Waiting for sensor payloads...")
        loop = asyncio.get_running_loop()
        
        while True:
            # 1. Non-blocking Async I/O (Microsecond latency)
            msg = await self.socket_sub.recv_string()
            
            try:
                payload = json.loads(msg)
                # Assume payload contains a vector: {"vector": [22.5, 0.01, 410.0]}
                vec = payload.get("vector")
                if not vec:
                    continue
                
                # 2. Offload heavy math to Process Pool (Bypass GIL completely)
                result = await loop.run_in_executor(self.executor, heavy_math_task, vec)
                
                # 3. Publish Decision
                if result["safety_action"] == "HITL_REQUIRED":
                    logging.warning(f"🚨 HITL ZMQ PUB: {result['reason']}")
                    await self.socket_pub.send_string(json.dumps({"topic": "HITL", "data": result}))
                elif result["safety_action"] == "AUTONOMOUS_MITIGATION":
                    logging.critical(f"⚡ MITIGATION ZMQ PUB: {result['reason']}")
                    await self.socket_pub.send_string(json.dumps({"topic": "ACTION", "data": result}))
                    
            except Exception as e:
                logging.error(f"ZMQ Payload Error: {e}")

if __name__ == "__main__":
    orchestrator = ZeroMQOrchestrator()
    try:
        asyncio.run(orchestrator.run_loop())
    except KeyboardInterrupt:
        orchestrator.executor.shutdown(wait=True)
        logging.info("Shutting down ZMQ.")
