import matplotlib.pyplot as plt
import pandas as pd
import json
from pathlib import Path

def plot_efficiency_tradeoff():
    plt.style.use('reports/figures/style/style.mplstyle')
    with open('results/evaluation_results.json', 'r') as f:
        data = json.load(f)['evaluation']
    
    df = pd.DataFrame(data)
    summary = df.groupby('model').mean(numeric_only=True).reset_index()
    
    fig, ax = plt.subplots(figsize=(7, 4))
    
    # Bubble size based on model size (MB)
    sizes = summary['size_mb'] * 5 
    
    scatter = ax.scatter(summary['latency_mean'], summary['f1_macro'], 
                         s=sizes, alpha=0.6, edgecolors='0.3')
    
    # Annotate
    for _, row in summary.iterrows():
        ax.text(row['latency_mean'], row['f1_macro'] + 0.005, row['model'], 
                ha='center', fontsize=8)

    # Tier annotations for SOS-EdgeRPM
    sos = summary[summary['model'] == "SOS-EdgeRPM"]
    ax.annotate('Near-Edge Tier', xy=(sos['latency_mean'], sos['f1_macro']), 
                xytext=(sos['latency_mean'] - 20, sos['f1_macro'] - 0.05),
                arrowprops=dict(arrowstyle='->'))

    ax.set_xlabel('End-to-End Inference Latency (ms)')
    ax.set_ylabel('F1-Macro Score')
    ax.set_title('Computational Efficiency vs. Diagnostic Accuracy')
    ax.set_ylim(0.8, 1.0)
    ax.set_xlim(0, 150)
    
    # Legend for bubble size
    for size in [10, 50, 100]:
        ax.scatter([], [], s=size*5, c='gray', alpha=0.3, label=f'{size} MB')
    ax.legend(title='Model Size', fontsize=8, loc='lower right')

    plt.savefig('reports/figures/fig09_efficiency_tradeoff.pdf')
    plt.savefig('reports/figures/fig09_efficiency_tradeoff.png')
    plt.close()

if __name__ == "__main__":
    plot_efficiency_tradeoff()
