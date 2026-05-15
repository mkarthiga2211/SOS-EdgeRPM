import matplotlib.pyplot as plt
import pandas as pd
import json
from pathlib import Path

def plot_fl_convergence():
    plt.style.use('reports/figures/style/style.mplstyle')
    with open('results/evaluation_results.json', 'r') as f:
        data = json.load(f)['convergence']
    
    df = pd.DataFrame(data)
    methods = ["SOS-EdgeRPM", "FedAvg", "FedProx-noDP", "DP-FedAvg"]
    
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax2 = ax1.twinx()
    
    for method in methods:
        m_df = df[df['model'] == method]
        # F1 Score
        ax1.plot(m_df['round'], m_df['f1'], label=method, linewidth=1.5)
        # Epsilon (only for DP methods)
        if method in ["SOS-EdgeRPM", "DP-FedAvg"]:
            ax2.plot(m_df['round'], m_df['epsilon'], linestyle='--', alpha=0.6)

    ax1.set_xlabel('Communication Rounds')
    ax1.set_ylabel('Global F1-Macro (Test Set)')
    ax2.set_ylabel('Privacy Budget ($\epsilon$)')
    ax1.set_title('Federated Learning Convergence & Privacy Consumption')
    ax1.legend(loc='lower right', fontsize=8)

    # Vertical line for SOS-EdgeRPM convergence
    ax1.axvline(45, color='gray', linestyle=':', alpha=0.5)
    ax1.text(46, 0.75, 'SOS Conv.', fontsize=8, rotation=90)

    plt.savefig('reports/figures/fig07_fl_convergence.pdf')
    plt.savefig('reports/figures/fig07_fl_convergence.png')
    plt.close()

if __name__ == "__main__":
    plot_fl_convergence()
