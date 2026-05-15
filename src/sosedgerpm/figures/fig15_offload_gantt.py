import matplotlib.pyplot as plt
import pandas as pd
import json
from pathlib import Path

def plot_offload_gantt():
    plt.style.use('reports/figures/style/style.mplstyle')
    trace_path = Path("results/runs/scenario8patients/trace.json")
    if not trace_path.exists():
        print("Trace not found. Run scenario_8patients.py first.")
        return
        
    with open(trace_path, 'r') as f:
        data = json.load(f)
    
    df = pd.DataFrame(data)
    patients = sorted(df['patient'].unique(), reverse=True)
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    colors = {"END": "#FFE0B2", "NEAR": "#C8E6C9", "FAR": "#BBDEFB"}
    
    for i, p in enumerate(patients):
        p_df = df[df['patient'] == p]
        for _, row in p_df.iterrows():
            ax.barh(p, 0.5, left=row['time'], color=colors[row['tier']], edgecolor='none')

    # Annotate SNR Drop
    ax.axvline(10, color='red', linestyle='--', alpha=0.5)
    ax.text(10.2, 7.5, "SNR Drop Detected", color='red', fontsize=8, fontweight='bold')

    ax.set_xlabel("Simulation Time (s)")
    ax.set_title("SOS-EdgeRPM: Dynamic Multi-Patient Offloading Gantt Chart")
    
    # Legend
    patches = [plt.Rectangle((0,0),1,1, color=c) for c in colors.values()]
    ax.legend(patches, colors.keys(), loc='lower right', fontsize=8, title="Tier Assignment")

    plt.savefig('reports/figures/fig15_offload_gantt.pdf')
    plt.savefig('reports/figures/fig15_offload_gantt.png')
    plt.close()

if __name__ == "__main__":
    plot_offload_gantt()
