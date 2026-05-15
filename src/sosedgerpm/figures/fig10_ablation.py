import matplotlib.pyplot as plt
import pandas as pd
import json
from pathlib import Path

def plot_ablation():
    plt.style.use('reports/figures/style/style.mplstyle')
    with open('results/evaluation_results.json', 'r') as f:
        data = json.load(f)['ablation']
    
    df = pd.DataFrame(data)
    
    fig, ax = plt.subplots(figsize=(7, 4))
    
    # Calculate gains
    df['gain'] = df['f1'].diff().fillna(df['f1'].iloc[0])
    
    # Waterfall cumulative
    bottom = df['f1'].shift(1).fillna(0)
    
    colors = ['#B0BEC5', '#90CAF9', '#64B5F6', '#42A5F5', '#1E88E5']
    bars = ax.bar(df['component'], df['gain'], bottom=bottom, color=colors, edgecolor='0.3')
    
    # Annotate totals
    for i, row in df.iterrows():
        ax.text(i, row['f1'] + 0.005, f"{row['f1']*100:.1f}%", ha='center', fontweight='bold')

    ax.set_ylabel('F1-Macro Score')
    ax.set_title('Ablation Study: Component-wise Performance Gain')
    ax.set_ylim(0.8, 1.05)
    plt.xticks(rotation=15, ha='right')

    plt.savefig('reports/figures/fig10_ablation.pdf')
    plt.savefig('reports/figures/fig10_ablation.png')
    plt.close()

if __name__ == "__main__":
    plot_ablation()
