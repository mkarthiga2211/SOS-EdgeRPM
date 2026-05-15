import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import json
from pathlib import Path

def plot_qos_heatmap():
    plt.style.use('reports/figures/style/style.mplstyle')
    with open('results/evaluation_results.json', 'r') as f:
        data = json.load(f)['qos_heatmap']
    
    df = pd.DataFrame(data)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    
    # Pivot for heatmaps
    sos_pivot = df.pivot(index="load", columns="snr", values="sos_qos")
    static_pivot = df.pivot(index="load", columns="snr", values="static_qos")
    
    sns.heatmap(sos_pivot, annot=True, fmt=".1f", cmap="YlGnBu", ax=ax1, cbar=False)
    sns.heatmap(static_pivot, annot=True, fmt=".1f", cmap="YlGnBu", ax=ax2)
    
    ax1.set_title("SOS-EdgeRPM (Adaptive)")
    ax2.set_title("Static Scheduler (Baseline)")
    
    ax1.set_ylabel("Concurrent Sessions")
    ax1.set_xlabel("SNR (dB)")
    ax2.set_xlabel("SNR (dB)")
    
    plt.suptitle("QoS Retention %: Load vs. Signal Quality", y=1.05, fontsize=12, fontweight='bold')

    plt.savefig('reports/figures/fig11_qos_heatmap.pdf')
    plt.savefig('reports/figures/fig11_qos_heatmap.png')
    plt.close()

if __name__ == "__main__":
    plot_qos_heatmap()
