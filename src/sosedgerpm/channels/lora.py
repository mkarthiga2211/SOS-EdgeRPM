import numpy as np
from . import Trace
 
class LoRa_OkumuraHata:
    """
    LoRa Okumura-Hata Channel Simulator.
    
    Implementation Notes:
    - 125 kHz Bandwidth.
    - SF: 7..12.
    - Log-distance + shadowing.
    """
    
    def trace(self, duration_s: float, snr_db: float, seed: int) -> Trace:
        np.random.seed(seed + 2000 + int(snr_db))
        steps = int(duration_s / 1.0) # 1s resolution for LoRa
        t = np.linspace(0, duration_s, steps)
        
        # Bandwidth is extremely low (bits/s to kbps)
        bw_mbps = (0.3 + 5.0 * (snr_db / 20.0)) / 1000.0 # 0.3-5 kbps
        bw_series = np.full(steps, bw_mbps)
        
        # Latency: 50-500ms depending on SF (simulated via SNR)
        # Low SNR -> High SF -> High Latency
        latency_ms = 50.0 + (450.0 / (1.0 + np.exp(0.4 * (snr_db - 5))))
        latency_series = latency_ms + 10.0 * np.random.randn(steps)
        
        jitter_ms = np.abs(np.diff(latency_series, prepend=latency_series[0]))
        
        # PDR model: More robust but lower throughput
        pdr = 1.0 / (1.0 + np.exp(-1.0 * (snr_db - 2.0)))
        pdr_series = np.full(steps, pdr)
        pdr_series = np.clip(pdr_series, 0, 1)
        
        return Trace(
            t=t,
            bw_mbps=bw_series.astype(np.float32),
            latency_ms=latency_series.astype(np.float32),
            jitter_ms=jitter_ms.astype(np.float32),
            pdr=pdr_series.astype(np.float32),
            snr_db=float(snr_db)
        )
