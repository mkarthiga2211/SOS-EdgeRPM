import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

def draw_fl_sequence():
    plt.style.use('reports/figures/style/style.mplstyle')
    # Use two subplots: top for sequence, bottom for privacy budget
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10), gridspec_kw={'height_ratios': [1, 1]})

    # --- TOP: Sequence Diagram (Simplified) ---
    ax1.set_xlim(0, 100)
    ax1.set_ylim(0, 100)
    ax1.axis('off')

    # Swimlanes
    ax1.axvline(20, color='0.8', linestyle='--', linewidth=1)
    ax1.axvline(80, color='0.8', linestyle='--', linewidth=1)
    ax1.text(20, 95, "Edge Clients", ha='center', fontweight='bold')
    ax1.text(80, 95, "Global Server", ha='center', fontweight='bold')

    # Sequence Arrows
    def seq_arrow(y, x1, x2, text):
        arrow = plt.annotate('', xy=(x2, y), xytext=(x1, y),
                             arrowprops=dict(arrowstyle='->', color='0.3', lw=1.5))
        ax1.text((x1+x2)/2, y+2, text, ha='center', fontsize=9)

    seq_arrow(80, 80, 20, "1. Broadcast Global Model")
    seq_arrow(60, 20, 20, "2. Local Training (EWC)")
    seq_arrow(45, 20, 20, "3. Clipping & Noise")
    seq_arrow(30, 20, 80, "4. Push Noisy Gradients")
    seq_arrow(15, 80, 80, "5. Adaptive FedProx Agg")

    ax1.set_title("FedEdgeCare Communication Sequence", pad=20)

    # --- BOTTOM: Privacy Budget Plot ---
    rounds = np.arange(1, 101)
    
    # Synthetic budget curves matching work-plan expectations
    eps_ours = 1.2 * (1 - np.exp(-0.03 * rounds))
    eps_fedavg = 3.5 * (rounds / 100)**0.5
    eps_dp_fedavg = 3.0 * np.ones_like(rounds) # Fixed budget
    eps_no_dp = np.zeros_like(rounds)

    ax2.plot(rounds, eps_ours, label='SOS-EdgeRPM (Adaptive)', linewidth=2, color='teal')
    ax2.plot(rounds, eps_fedavg, label='McMahan 2017 FedAvg', linestyle='--', color='orange')
    ax2.plot(rounds, eps_dp_fedavg, label='Abadi 2016 DP-FedAvg', linestyle=':', color='red')
    ax2.plot(rounds, eps_no_dp, label='FedProx-NoDP', linestyle='-.', color='gray')

    ax2.set_xlabel("Communication Rounds")
    ax2.set_ylabel("Privacy Budget ($\epsilon$) at $\delta=10^{-5}$")
    ax2.set_title("Privacy Budget Consumption per Strategy")
    ax2.legend()
    ax2.set_ylim(-0.1, 4.0)

    plt.tight_layout()
    out_dir = Path("reports/figures")
    plt.savefig(out_dir / "fig03_fl_sequence.pdf")
    plt.savefig(out_dir / "fig03_fl_sequence.png")
    plt.close()

if __name__ == "__main__":
    draw_fl_sequence()
