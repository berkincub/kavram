"""
level5_cps/ipc_shm.py — Zero-Copy IPC (Edge Optimized)
======================================================
Strictly enforces float32 data types and flattened arrays 
to ensure the 5000-node matrix stays well under the 8GB RAM 
limit of the target Edge Hardware (i7 10th Gen).
"""
import numpy as np
from multiprocessing import shared_memory
import atexit
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [SHM_MANAGER] - %(message)s')

class SharedMemoryArray:
    def __init__(self, name: str, shape: tuple, dtype: np.dtype = np.float32, create: bool = True):
        self.name = name
        self.shape = shape
        # FORCE FLOAT32 to halve memory footprint
        self.dtype = np.dtype(np.float32) if dtype in (np.float64, np.float32) else np.dtype(dtype)
        self.create = create
        self.size = int(np.prod(self.shape) * self.dtype.itemsize)
        self.shm = None
        self.array = None

    def __enter__(self):
        try:
            if self.create:
                self.shm = shared_memory.SharedMemory(create=True, size=self.size, name=self.name)
            else:
                self.shm = shared_memory.SharedMemory(name=self.name)
                
            self.array = np.ndarray(self.shape, dtype=self.dtype, buffer=self.shm.buf)
            atexit.register(self.cleanup)
            return self.array
            
        except FileExistsError:
            logging.error(f"ZOMBIE MEMORY: '{self.name}'. Forcing cleanup.")
            self.shm = shared_memory.SharedMemory(name=self.name)
            self.cleanup()
            raise RuntimeError("Zombie memory cleared. Restart process.")

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cleanup()
        return False

    def cleanup(self):
        if self.shm is not None:
            try:
                self.shm.close()
                if self.create:
                    self.shm.unlink()
            except FileNotFoundError:
                pass 
            finally:
                self.shm = None
                self.array = None
                atexit.unregister(self.cleanup)

if __name__ == "__main__":
    shape = (5000, 10) # 50,000 floats
    with SharedMemoryArray(name="cps_edge_tensor", shape=shape) as shm_array:
        shm_array[:] = 0.0
        print(f"Edge SHM Allocated: {shm_array.nbytes / 1024 / 1024:.2f} MB (Float32)")
