import torch
import time
import numpy as np
from sosedgerpm.models.tft import TFT
from sosedgerpm.channels.wifi6 import WiFi6_TGax
 
class CloudTFTRunner:
    """
    Runner for Baseline B1: Cloud-Only TFT.
    Simulates high-latency round-trips with no edge hierarchy.
    """
    def __init__(self, model: TFT, snr_db: float = 15.0):
        self.model = model
        self.wifi_sim = WiFi6_TGax()
        self.snr_db = snr_db
        self.fixed_rtt_ms = 100.0 # Standard cloud round-trip delay
 
    def infer(self, x: torch.Tensor) -> dict:
        """
        Full cloud-only inference cycle.
        E2E Latency = Uplink (WiFi) + Cloud RTT + Inference + Downlink.
        """
        self.model.eval()
        
        # 1. Simulate Network Uplink (WiFi 6)
        trace = self.wifi_sim.trace(duration_s=1.0, snr_db=self.snr_db, seed=42)
        uplink_ms = np.mean(trace.latency_ms)
        
        # 2. Cloud-side Processing
        start_time = time.time()
        with torch.no_grad():
            logits = self.model(x)['logits']
        inference_ms = (time.time() - start_time) * 1000
        
        # 3. Total E2E Latency
        # RTT includes the physical cloud distance
        total_latency_ms = uplink_ms + self.fixed_rtt_ms + inference_ms + 10.0 # 10ms downlink
        
        return {
            'logits': logits,
            'latency_ms': total_latency_ms,
            'tier': 'cloud'
        }
 
if __name__ == "__main__":
    # Smoke test
    model = TFT()
    runner = CloudTFTRunner(model)
    x = torch.randn(1, 12, 2500)
    res = runner.infer(x)
    print(f"Cloud-TFT Latency: {res['latency_ms']:.2f} ms")
