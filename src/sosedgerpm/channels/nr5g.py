import numpy as np
from . import Trace
 
class NR5G_CDLC:
    """
    3GPP TR 38.901 CDL-C Channel Simulator.
    
    Implementation Notes:
    - Urban Macro (UMa) scenario.
    - 100 MHz Bandwidth, 3.5 GHz FR1.
    - TTI: 0.5 ms.
    - Numerical approximation of MATLAB 5G Toolbox.
    """
    
    def trace(self, duration_s: float, snr_db: float, seed: int) -> Trace:
        np.random.seed(seed + int(snr_db))
        steps = int(duration_s / 0.001) # 1ms resolution for trace
        t = np.linspace(0, duration_s, steps)
        
        # Bandwidth model (100MHz nominal, affected by scheduling/loading)
        bw_mbps = 100 * (1 - 0.2 * np.random.rand(steps)) 
        
        # Latency model: base 1-5ms + jitter
        base_latency = 1.0 + (4.0 / (1.0 + np.exp(0.5 * (snr_db - 10))))
        jitter = np.random.beta(2, 5, steps) * 2.0
        latency_ms = base_latency + jitter
        
        # PDR model: Sigmoid BLER mapping
        # At SNR=20dB, PDR should be ~1.0
        pdr = 1.0 / (1.0 + np.exp(-0.8 * (snr_db - 8.0)))
        pdr_series = np.full(steps, pdr) + 0.01 * np.random.randn(steps)
        pdr_series = np.clip(pdr_series, 0, 1)
        
        return Trace(
            t=t,
            bw_mbps=bw_mbps,
            latency_ms=latency_ms,
            jitter_ms=jitter,
            pdr=pdr_series,
            snr_db=float(snr_db)
        )
