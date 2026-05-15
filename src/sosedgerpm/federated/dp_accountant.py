from opacus.accountants import RDPAccountant
import matplotlib.pyplot as plt
from pathlib import Path
 
class DPAccountant:
    """
    Wraps Opacus RDPAccountant to centralise privacy tracking.
    """
    def __init__(self):
        self.accountant = RDPAccountant()
        self.history = []
 
    def step(self, noise_multiplier: float, sample_rate: float, steps: int):
        self.accountant.step(noise_multiplier=noise_multiplier, sample_rate=sample_rate, steps=steps)
        eps = self.accountant.get_epsilon(delta=1e-5)
        self.history.append(eps)
        return eps
 
    def plot_privacy_budget(self, out_path: Path):
        plt.figure(figsize=(8, 5))
        plt.plot(self.history, marker='o', linestyle='-', color='teal')
        plt.title("DP Privacy Budget Consumption (ε)")
        plt.xlabel("Communication Round")
        plt.ylabel("Epsilon (ε)")
        plt.grid(True, alpha=0.3)
        plt.savefig(out_path)
        plt.close()
