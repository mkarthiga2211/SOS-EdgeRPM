import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import json
from pathlib import Path

def plot_pdr_snr():
    plt.style.use('reports/figures/style/style.mplstyle')
    with open('results/evaluation_results.json', 'r') as f:
        data = json.load(f)['pdr_snr']
    
    df = pd.DataFrame(data)
    tiers = ["5G NR", "Wi-Fi 6", "LoRa"]
    snrs = sorted(df['snr'].unique())
    
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(snrs))
    width = 0.25
    
    for i, tier in enumerate(tiers):
        t_df = df[df['tier'] == tier]
        pdrs = [t_df[t_df['snr'] == snr]['pdr'].values[0] * 100 for snr in snrs]
        ax.bar(x + (i - 1) * width, pdrs, width, label=tier, edgecolor='0.3')

    # Annotate SOS-EdgeRPM dynamic picks
    # 5dB -> LoRa, 10dB -> WiFi, 20dB -> 5G
    ax.annotate('LoRa Selected', xy=(0, 40), xytext=(0, 60),
                arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=5))
    ax.annotate('5G Selected', xy=(3, 95), xytext=(3, 75),
                arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=5))

    ax.set_ylabel('Packet Delivery Ratio (%)')
    ax.set_xlabel('Signal-to-Noise Ratio (dB)')
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s} dB" for s in snrs])
    ax.set_ylim(0, 115)
    ax.legend(loc='upper left', fontsize=8)
    ax.set_title('Channel Robustness & Adaptive Interface Selection')

    plt.savefig('reports/figures/fig06_pdr_snr.pdf')
    plt.savefig('reports/figures/fig06_pdr_snr.png')
    plt.close()

if __name__ == "__main__":
    plot_pdr_snr()
