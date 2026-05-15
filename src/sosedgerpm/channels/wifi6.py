import numpy as np
from scipy.stats import pareto
from . import Trace
 
class WiFi6_TGax:
    """
    IEEE 802.11ax TGax Channel Simulator.
    
    Implementation Notes:
    - 160 MHz Bandwidth.
    - Contention-aware latency using Pareto tail.
    """
    
    def trace(self, duration_s: float, snr_db: float, seed: int) -> Trace:
        np.random.seed(seed + 1000 + int(snr_db))
        steps = int(duration_s / 0.01) # 10ms resolution
        t = np.linspace(0, duration_s, steps)
        
        # Bandwidth model (160MHz nominal)
        bw_mbps = 160 * (1 - 0.4 * np.random.rand(steps))
        
        # Latency: base 2-8ms + Pareto tail
        base_latency = 2.0 + (6.0 / (1.0 + np.exp(0.3 * (snr_db - 12))))
        tail = (pareto.rvs(1.7, size=steps) - 1) * 5.0
        latency_ms = base_latency + np.clip(tail, 0, 50)
        
        jitter_ms = np.abs(np.diff(latency_ms, prepend=latency_ms[0]))
        
        # PDR model
        pdr = 1.0 / (1.0 + np.exp(-0.6 * (snr_db - 10.0)))
        pdr_series = np.full(steps, pdr) * (1 - 0.05 * np.random.rand(steps))
        pdr_series = np.clip(pdr_series, 0, 1)
        
        return Trace(
            t=t,
            bw_mbps=bw_mbps,
            latency_ms=latency_ms,
            jitter_ms=jitter_ms,
            pdr=pdr_series,
            snr_db=float(snr_db)
        )
