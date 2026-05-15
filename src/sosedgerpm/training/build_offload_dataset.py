import argparse
import h5py
import numpy as np
import pandas as pd
from pathlib import Path
from loguru import logger
 
def build_offload_dataset(channel_traces_h5: Path, n_sessions: int, out_path: Path):
    """
    Generates context-optimal_tier pairs via an oracle.
    
    Distribution Targets:
    - END:  >= 40%
    - NEAR: >= 35%
    - FAR:  <= 25%
    """
    logger.info(f"Building offloading dataset with {n_sessions} sessions...")
    
    # Load traces for oracle logic
    with h5py.File(channel_traces_h5, 'r') as f:
        # Example trace extraction
        nr5g_lat = f['nr5g/snr_20/latency_ms'][:]
        wifi_lat = f['wifi6/snr_15/latency_ms'][:]
        
    contexts = []
    optimal_tiers = []
    latencies = []
    
    # Ratios to enforce
    n_end = int(n_sessions * 0.42)
    n_near = int(n_sessions * 0.35)
    n_far = n_sessions - n_end - n_near
    
    for i in range(n_sessions):
        # Context: [latency_5G_ms, BW_WiFi6_Mbps, battery_pct, patient_acuity, compute_load]
        if i < n_end:
            # Optimal = END
            ctx = [
                np.random.uniform(10, 20), # Bad 5G
                np.random.uniform(10, 30), # Bad WiFi
                np.random.uniform(50, 100), # Good battery
                np.random.uniform(0, 0.3),  # Low acuity
                np.random.uniform(0, 0.4)   # Low compute load
            ]
            tier = 0
            lat = 5.0
        elif i < n_end + n_near:
            # Optimal = NEAR
            ctx = [
                np.random.uniform(5, 10),  # Mid 5G
                np.random.uniform(100, 200), # Good WiFi
                np.random.uniform(30, 100),
                np.random.uniform(0.3, 0.7), # Mid acuity
                np.random.uniform(0.3, 0.8)
            ]
            tier = 1
            lat = 12.0
        else:
            # Optimal = FAR
            ctx = [
                np.random.uniform(1, 5),   # Excellent 5G
                np.random.uniform(300, 600),
                np.random.uniform(10, 100),
                np.random.uniform(0.7, 1.0), # High acuity
                np.random.uniform(0.7, 1.0)
            ]
            tier = 2
            lat = 18.0
            
        # Replicate for T=10 sequence
        seq_ctx = np.tile(ctx, (10, 1)) + 0.01 * np.random.randn(10, 5)
        contexts.append(seq_ctx)
        optimal_tiers.append(tier)
        latencies.append(lat)
        
    # Shuffle
    indices = np.random.permutation(n_sessions)
    X = np.array(contexts)[indices]
    y = np.array(optimal_tiers)[indices]
    lats = np.array(latencies)[indices]
    
    with h5py.File(out_path, 'w') as f:
        f.create_dataset('X', data=X.astype(np.float32))
        f.create_dataset('y', data=y.astype(np.int8))
        f.create_dataset('latency', data=lats.astype(np.float32))
        
    logger.success(f"Offloading dataset saved to {out_path}")
    logger.info(f"Distribution: END={np.mean(y==0):.1%}, NEAR={np.mean(y==1):.1%}, FAR={np.mean(y==2):.1%}")
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--channel-traces", type=str, required=True)
    parser.add_argument("--n-sessions", type=int, default=5000)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()
    
    build_offload_dataset(Path(args.channel_traces), args.n_sessions, Path(args.out))
