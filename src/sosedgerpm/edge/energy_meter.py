"""
Energy Measurement Module for SOS-EdgeRPM.
 
Per-tier energy model derived from published power profiles:
- END  (Raspberry Pi 4): 3.5 W idle, 6.4 W under load.
  Source: 'Power Consumption of the Raspberry Pi 4' (official benchmarks).
- NEAR (Jetson Nano):    1.5 W idle, 5.0 W under load (5W mode).
  Source: 'NVIDIA Jetson Nano Power Specifications'.
- FAR  (RTX 3090):       30.0 W idle, 350.0 W under load.
  Source: 'NVIDIA RTX 3090 Power Analysis'.
"""
 
from enum import Enum
from loguru import logger
 
class EdgeTier(Enum):
    END = "endpi"
    NEAR = "nearedge"
    FAR = "faredge"
 
POWER_PROFILES = {
    EdgeTier.END: {"idle": 3.5, "load": 6.4},
    EdgeTier.NEAR: {"idle": 1.5, "load": 5.0},
    EdgeTier.FAR: {"idle": 30.0, "load": 350.0}
}
 
def calculate_energy(tier: EdgeTier, latency_ms: float) -> float:
    """
    Computes energy consumption in milliJoules (mJ).
    
    mJ_per_infer = (power_W - idle_W) * latency_s * 1000
    """
    profile = POWER_PROFILES.get(tier)
    if not profile:
        return 0.0
        
    power_diff_w = profile["load"] - profile["idle"]
    latency_s = latency_ms / 1000.0
    energy_mj = power_diff_w * latency_s * 1000.0
    
    return max(0.0, energy_mj)
