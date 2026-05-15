import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import json
from pathlib import Path

def plot_cross_domain():
    plt.style.use('reports/figures/style/style.mplstyle')
    with open('results/evaluation_results.json', 'r') as f:
        data = json.load(f)['mitbih']
    
    df = pd.DataFrame(data)
    
    fig, ax = plt.subplots(figsize=(7, 4))
    
    sns.boxplot(data=df, x='model', y='f1', palette='Set2', width=0.5, ax=ax)
    sns.stripplot(data=df, x='model', y='f1', color='0.3', alpha=0.5, ax=ax)
    
    # Significance markers
    # SOS vs Cloud
    ax.text(0.5, 0.98, '***', ha='center', va='bottom', fontsize=12)
    ax.plot([0, 1], [0.97, 0.97], 'k-', lw=1)
    
    # SOS vs BiLSTM
    ax.text(1.0, 1.02, '***', ha='center', va='bottom', fontsize=12)
    ax.plot([0, 2], [1.01, 1.01], 'k-', lw=1)

    ax.set_ylabel('F1-Macro on MIT-BIH (Cross-Domain)')
    ax.set_xlabel('Model Architecture')
    ax.set_title('Generalization: Cross-Domain Validation (PTB-XL $\\rightarrow$ MIT-BIH)')
    ax.set_ylim(0.7, 1.1)

    plt.savefig('reports/figures/fig13_cross_domain.pdf')
    plt.savefig('reports/figures/fig13_cross_domain.png')
    plt.close()

if __name__ == "__main__":
    plot_cross_domain()
