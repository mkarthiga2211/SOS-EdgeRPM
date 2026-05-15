from dataclasses import dataclass
import numpy as np
from pathlib import Path
from typing import List
import h5py
from loguru import logger
from joblib import Parallel, delayed
 
@dataclass(frozen=True)
class Trace:
    """
    Standard channel trace schema for SOS-EdgeRPM.
    
    Attributes:
        t: Time vector (seconds)
        bw_mbps: Bandwidth (Mbps)
        latency_ms: One-way latency (ms)
        jitter_ms: Packet delay variation (ms)
        pdr: Packet Delivery Ratio (0..1)
        snr_db: Signal-to-Noise Ratio (dB)
    """
    t: np.ndarray
    bw_mbps: np.ndarray
    latency_ms: np.ndarray
    jitter_ms: np.ndarray
    pdr: np.ndarray
    snr_db: float
 
def simulate_all(out_path: Path, duration_s: float = 1200,
                 snr_grid_db: List[int] = [5, 10, 15, 20], seed: int = 42):
    """
    Generates channel traces for all wireless tiers and saves to HDF5.
    """
    from .nr5g import NR5G_CDLC
    from .wifi6 import WiFi6_TGax
    from .lora import LoRa_OkumuraHata
    
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    simulators = {
        "nr5g": NR5G_CDLC(),
        "wifi6": WiFi6_TGax(),
        "lora": LoRa_OkumuraHata()
    }
    
    logger.info(f"Starting channel simulations for {list(simulators.keys())}")
    
    with h5py.File(out_path, 'w') as f:
        for name, sim in simulators.items():
            group = f.create_group(name)
            
            def run_sim(snr):
                return sim.trace(duration_s, snr, seed)
            
            traces = Parallel(n_jobs=-1)(delayed(run_sim)(snr) for snr in snr_grid_db)
            
            for i, trace in enumerate(traces):
                subgroup = group.create_group(f"snr_{snr_grid_db[i]}")
                subgroup.create_dataset('t', data=trace.t.astype(np.float32))
                subgroup.create_dataset('bw_mbps', data=trace.bw_mbps.astype(np.float32))
                subgroup.create_dataset('latency_ms', data=trace.latency_ms.astype(np.float32))
                subgroup.create_dataset('jitter_ms', data=trace.jitter_ms.astype(np.float32))
                subgroup.create_dataset('pdr', data=trace.pdr.astype(np.float32))
                subgroup.attrs['snr_db'] = trace.snr_db
                subgroup.attrs['seed'] = seed
                
    logger.success(f"Channel traces saved to {out_path}")
 
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="SOS-EdgeRPM Channel Simulator")
    parser.add_argument("--duration", type=float, default=1200)
    parser.add_argument("--out", type=str, default="data/interim/channel_traces.h5")
    args = parser.parse_args()
    
    simulate_all(Path(args.out), duration_s=args.duration)
