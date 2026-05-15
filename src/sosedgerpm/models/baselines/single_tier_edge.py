import torch
import time
import numpy as np
from sosedgerpm.models.tft import TFT
from sosedgerpm.channels.wifi6 import WiFi6_TGax
from sosedgerpm.edge.energy_meter import EdgeTier, calculate_energy
 
class SingleTierEdgeRunner:
    """
    Runner for Baseline B2: Single-Tier Edge (Jetson Nano).
    Fixed assignment with no offloading and no early-exit.
    """
    def __init__(self, model: TFT, snr_db: float = 15.0, max_patients: int = 16):
        self.model = model
        self.wifi_sim = WiFi6_TGax()
        self.snr_db = snr_db
        self.max_patients = max_patients
 
    def infer(self, x: torch.Tensor, n_active_patients: int = 1) -> dict:
        """
        Single-tier edge inference.
        Latency = WiFi 6 (Uplink) + Near-Edge Inference + Downlink.
        Includes queuing delay if n_active_patients > 1.
        """
        self.model.eval()
        
        # 1. Simulate Network Uplink (WiFi 6)
        trace = self.wifi_sim.trace(duration_s=1.0, snr_db=self.snr_db, seed=42)
        uplink_ms = np.mean(trace.latency_ms)
        
        # 2. Near-Edge Processing
        start_time = time.time()
        with torch.no_grad():
            logits = self.model(x)['logits']
        inference_ms = (time.time() - start_time) * 1000
        
        # 3. Queuing Delay (Simplified linear model for Jetson Nano capacity)
        queuing_delay = 0.0
        if n_active_patients > self.max_patients:
            # Beyond capacity, latency spikes due to contention
            queuing_delay = (n_active_patients - self.max_patients) * 50.0 
            
        total_latency_ms = uplink_ms + inference_ms + queuing_delay + 5.0 # 5ms downlink
        
        # 4. Energy (Near-Edge)
        energy_mj = calculate_energy(EdgeTier.NEAR, inference_ms)
        
        return {
            'logits': logits,
            'latency_ms': total_latency_ms,
            'energy_mj': energy_mj,
            'tier': 'nearedge',
            'qos_violation': total_latency_ms > 20.0 # B2 target limit
        }
 
if __name__ == "__main__":
    # Smoke test
    model = TFT()
    runner = SingleTierEdgeRunner(model)
    x = torch.randn(1, 12, 2500)
    res = runner.infer(x, n_active_patients=20)
    print(f"Single-Tier Edge Latency (20 patients): {res['latency_ms']:.2f} ms")
    print(f"QoS Violation: {res['qos_violation']}")
