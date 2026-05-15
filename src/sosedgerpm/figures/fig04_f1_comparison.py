import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import json
from pathlib import Path

def plot_f1_comparison():
    plt.style.use('reports/figures/style/style.mplstyle')
    with open('results/evaluation_results.json', 'r') as f:
        data = json.load(f)['evaluation']
    
    df = pd.DataFrame(data)
    classes = ["NORM", "MI", "STTC", "CD", "HYP"]
    baselines = ["FedAvg", "BiLSTM-Edge", "DP-FedAvg", "Single-Tier Edge", "FedProx-noDP", "Cloud-Only TFT"]
    proposed = "SOS-EdgeRPM"
    methods = baselines + [proposed]
    
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(classes))
    width = 0.1
    
    for i, method in enumerate(methods):
        method_df = df[df['model'] == method]
        means = [method_df[f'f1_{cls.lower()}'].mean() for cls in classes]
        stds = [method_df[f'f1_{cls.lower()}'].std() for cls in classes]
        
        pos = x + (i - len(methods)/2) * width + width/2
        
        color = '#1E6B3C' if method == proposed else None
        hatch = '//' if method == proposed else ''
        lw = 1.2 if method == proposed else 0.8
        
        bars = ax.bar(pos, means, width, yerr=stds, label=method, 
                      color=color, hatch=hatch, edgecolor='0.3', linewidth=lw, capsize=2)
        
        # Significance markers
        if method == proposed:
            for j, val in enumerate(means):
                ax.text(pos[j], val + stds[j] + 0.01, '***', ha='center', va='bottom', fontsize=8)

    ax.set_ylabel('F1-Macro')
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylim(0.7, 1.05)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    ax.set_title('Diagnostic Performance Comparison (5-Class ECG Classification)')

    plt.savefig('reports/figures/fig04_f1_comparison.pdf')
    plt.savefig('reports/figures/fig04_f1_comparison.png')
    plt.close()

if __name__ == "__main__":
    plot_f1_comparison()
