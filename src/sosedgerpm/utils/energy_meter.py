import numpy as np

class EnergyMeter:
    """
    Estimates energy consumption based on hardware profiles (Jetson Nano).
    Profiles derived from measured power at different load levels.
    """
    
    # Watts for Jetson Nano (Idle ~2.5W, Full ~10W)
    POWER_IDLE = 2.5
    POWER_COMPUTE = 7.5
    
    @staticmethod
    def estimate_mj(flops_m: float, latency_ms: float) -> float:
        """
        Estimates energy in milliJoules.
        E = P * t
        """
        # Baseline idle energy during the latency period
        energy_idle = EnergyMeter.POWER_IDLE * (latency_ms / 1000.0) * 1000 # mJ
        
        # Dynamic compute energy (simplified proportional to FLOPs)
        # 1 GFLOP on Jetson Nano ~ 1 second @ 5W (very rough heuristic)
        energy_dynamic = (flops_m / 1000.0) * 5.0 * 1000 # mJ
        
        return energy_idle + energy_dynamic
