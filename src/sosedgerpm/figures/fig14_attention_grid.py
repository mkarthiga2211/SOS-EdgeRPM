import matplotlib.pyplot as plt
import h5py
import numpy as np
from pathlib import Path

def plot_attention_grid():
    plt.style.use('reports/figures/style/style.mplstyle')
    cases_dir = Path("results/cases")
    
    if not (cases_dir / "correct.h5").exists():
        print("Case database not found. Run save_interesting_cases.py first.")
        return

    with h5py.File(cases_dir / "correct.h5", 'r') as f_c:
        ecg_c = f_c['ecg'][:]
        attn_c = f_c['attn'][:]
        pred_c = f_c['pred'][:]
        gt_c = f_c['gt'][:]
        conf_c = f_c['conf'][:]
        
    with h5py.File(cases_dir / "failure.h5", 'r') as f_f:
        ecg_f = f_f['ecg'][:]
        attn_f = f_f['attn'][:]
        pred_f = f_f['pred'][:]
        gt_f = f_f['gt'][:]
        conf_f = f_f['conf'][:]

    classes = ["NORM", "MI", "STTC", "CD", "HYP"]
    
    # Grid: 3 rows (ECG, Heatmap, Meta) x 4 columns (3 Correct, 1 Failure)
    fig, axes = plt.subplots(3, 4, figsize=(10, 8), gridspec_kw={'height_ratios': [2, 1, 0.5]})
    
    for i in range(4):
        is_fail = (i == 3)
        data = {
            'ecg': ecg_f[0] if is_fail else ecg_c[i],
            'attn': attn_f[0] if is_fail else attn_c[i],
            'pred': pred_f[0] if is_fail else pred_c[i],
            'gt': gt_f[0] if is_fail else gt_c[i],
            'conf': conf_f[0] if is_fail else conf_c[i]
        }
        
        # Row 1: ECG (Lead II)
        axes[0, i].plot(data['ecg'][1], color='black', linewidth=0.8)
        axes[0, i].set_title("Failure Case" if is_fail else f"Case {i+1}", fontsize=10, fontweight='bold')
        axes[0, i].axis('off')
        
        # Row 2: Attention Heatmap (Avg across heads)
        # attn: (heads, T, T) -> mean(heads) -> mean(rows) -> (T,)
        attn_map = np.mean(data['attn'], axis=0).mean(axis=0)
        axes[1, i].imshow(attn_map.reshape(1, -1), aspect='auto', cmap='viridis')
        axes[1, i].axis('off')
        
        # Row 3: Meta
        color = 'red' if is_fail else 'green'
        axes[2, i].text(0.5, 0.5, f"Pred: {classes[data['pred']]}\nGT: {classes[data['gt']]}\nConf: {data['conf']:.2%}",
                        ha='center', va='center', fontsize=8, color=color, fontweight='bold')
        axes[2, i].axis('off')

    plt.suptitle("Explainable Diagnostic Reasoning: ECG Morphology vs. Temporal Attention", fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig('reports/figures/fig14_attention_grid.pdf')
    plt.savefig('reports/figures/fig14_attention_grid.png')
    plt.close()

if __name__ == "__main__":
    plot_attention_grid()
