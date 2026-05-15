import matplotlib.pyplot as plt
import pandas as pd
import json
import numpy as np
from pathlib import Path

def plot_privacy_utility():
    plt.style.use('reports/figures/style/style.mplstyle')
    with open('results/evaluation_results.json', 'r') as f:
        data = json.load(f)['evaluation']
    
    df = pd.DataFrame(data)
    # Filter for methods with epsilon > 0
    df = df[df['epsilon'] >= 0]
    # Unique models mean across seeds
    summary = df.groupby('model').mean(numeric_only=True).reset_index()
    
    fig, ax = plt.subplots(figsize=(7, 4))
    
    # Scatter plot
    scatter = ax.scatter(summary['epsilon'], summary['f1_macro'], 
                         c=summary['mia_acc'], cmap='Reds', s=100, 
                         edgecolors='0.3', alpha=0.8)
    
    # Highlight SOS-EdgeRPM
    sos = summary[summary['model'] == "SOS-EdgeRPM"]
    ax.scatter(sos['epsilon'], sos['f1_macro'], marker='*', s=300, color='gold', edgecolors='black', label='SOS-EdgeRPM (Ours)')
    
    # Annotate models
    for _, row in summary.iterrows():
        ax.text(row['epsilon'] + 0.1, row['f1_macro'], row['model'], fontsize=8)

    # Pareto frontier polyline
    summary = summary.sort_values('epsilon')
    ax.plot(summary['epsilon'], summary['f1_macro'], 'k--', alpha=0.3)

    ax.set_xlabel('Privacy Budget ($\epsilon$) - Log Scale')
    ax.set_ylabel('F1-Macro Score')
    ax.set_xscale('symlog', linthresh=0.1)
    ax.set_title('Privacy-Utility Pareto Frontier')
    
    cbar = plt.colorbar(scatter)
    cbar.set_label('MIA Attack Accuracy')
    ax.legend(loc='lower right', fontsize=8)

    plt.savefig('reports/figures/fig08_privacy_utility.pdf')
    plt.savefig('reports/figures/fig08_privacy_utility.png')
    plt.close()

if __name__ == "__main__":
    plot_privacy_utility()
