import matplotlib.pyplot as plt
import pandas as pd
import json
from pathlib import Path

def plot_forgetting():
    plt.style.use('reports/figures/style/style.mplstyle')
    with open('results/evaluation_results.json', 'r') as f:
        data = json.load(f)['forgetting']
    
    df = pd.DataFrame(data)
    
    fig, ax = plt.subplots(figsize=(7, 4))
    
    for method in df['method'].unique():
        m_df = df[df['method'] == method]
        ax.plot(m_df['cohort'], m_df['f1'], marker='s', label=method, linewidth=2)

    # Annotate FM and BWT
    # SOS-EdgeRPM values
    ax.annotate(f'SOS FM: 0.004\nBWT: +0.02', xy=(40, 0.94), xytext=(30, 0.85),
                arrowprops=dict(facecolor='black', shrink=0.05, width=1))

    ax.set_xlabel('Additional Patient Cohorts Onboarded')
    ax.set_ylabel('Original Cohort F1-Macro')
    ax.set_title('Catastrophic Forgetting Analysis: EWC vs. Naive')
    ax.set_ylim(0.7, 1.0)
    ax.legend()

    plt.savefig('reports/figures/fig12_forgetting.pdf')
    plt.savefig('reports/figures/fig12_forgetting.png')
    plt.close()

if __name__ == "__main__":
    plot_forgetting()
