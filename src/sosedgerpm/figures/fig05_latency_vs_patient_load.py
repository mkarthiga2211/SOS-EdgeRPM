import matplotlib.pyplot as plt
import pandas as pd
import json
from pathlib import Path

def plot_latency_load():
    plt.style.use('reports/figures/style/style.mplstyle')
    with open('results/evaluation_results.json', 'r') as f:
        data = json.load(f)['load_scaling']
    
    df = pd.DataFrame(data)
    methods = ["SOS-EdgeRPM", "Cloud-Only TFT", "Single-Tier Edge", "BiLSTM-Edge"]
    
    fig, ax = plt.subplots(figsize=(7, 4))
    
    for method in methods:
        m_df = df[df['model'] == method]
        ax.plot(m_df['load'], m_df['latency'], marker='o', label=method, linewidth=1.5)
        
    # Threshold
    ax.axhline(20, color='red', linestyle='--', linewidth=1, label='Clinical Threshold (20ms)')
    
    # Shade SOS-EdgeRPM advantage
    sos_df = df[df['model'] == "SOS-EdgeRPM"]
    ax.fill_between(sos_df['load'], sos_df['latency'], 20, where=(sos_df['latency'] < 20),
                    color='green', alpha=0.1, label='Feasible RPM Zone')

    ax.set_xlabel('Concurrent Patient Sessions')
    ax.set_ylabel('E2E Inference Latency (ms)')
    ax.set_title('Latency Scaling under Concurrent Load')
    ax.set_xscale('log', base=2)
    ax.set_xticks([1, 8, 16, 32, 64])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.legend(fontsize=8)

    plt.savefig('reports/figures/fig05_latency_load.pdf')
    plt.savefig('reports/figures/fig05_latency_load.png')
    plt.close()

if __name__ == "__main__":
    plot_latency_load()
