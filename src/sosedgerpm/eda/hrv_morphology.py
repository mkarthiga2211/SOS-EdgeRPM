import argparse
import h5py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sosedgerpm.utils.viz import set_ieee_style
 
def load_feature_dataframe(feature_path: Path, meta_path: Path):
    with h5py.File(feature_path, 'r') as f:
        # Load time domain (SDNN, RMSSD, pNN50, RR_Mean, RR_Std)
        time_data = f['time_domain'][:]
        time_df = pd.DataFrame(time_data, columns=['hrv_sdnn', 'hrv_rmssd', 'hrv_pnn50', 'rr_mean', 'rr_std'])
        
        # Load freq domain (VLF, LF, HF, LF_HF)
        freq_data = f['freq_domain'][:]
        freq_df = pd.DataFrame(freq_data, columns=['vlf', 'lf', 'hf', 'lf_hf'])
        
        # Load morphology (P_Amp, T_Amp, ST_Dev)
        morph_data = f['morphological'][:]
        morph_df = pd.DataFrame(morph_data, columns=['p_amp', 't_amp', 'st_deviation'])
        
    # Load meta for labels
    meta = pd.read_parquet(meta_path)
    
    # Try to find source_idx to align meta with features
    # Assuming features align with ptbxl_preprocessed.h5
    signals_path = Path("data/interim/ptbxl_preprocessed.h5")
    if signals_path.exists():
        with h5py.File(signals_path, 'r') as f:
            if 'source_idx' in f:
                source_idx = f['source_idx'][:]
                meta = meta.iloc[source_idx].reset_index(drop=True)
 
    # Combine
    df = pd.concat([time_df, freq_df, morph_df], axis=1)
    
    if len(df) != len(meta):
        # Fallback slicing
        meta = meta.iloc[:len(df)]
        
    df['superclass'] = meta['superclass'].values
    return df
 
def plot_hrv_violins(df: pd.DataFrame, out_dir: Path):
    metrics = ['sdnn', 'rmssd', 'pnn50']
    available = [m for m in metrics if m in df.columns]
    
    if not available: return
    
    fig, axes = plt.subplots(1, len(available), figsize=(12, 5), sharey=False)
    if len(available) == 1: axes = [axes]
    
    for i, m in enumerate(available):
        sns.violinplot(data=df, x='superclass', y=m, palette='viridis', ax=axes[i], 
                       order=['NORM', 'MI', 'STTC', 'CD', 'HYP'])
        axes[i].set_title(m.upper())
        axes[i].set_xlabel("")
        sns.despine(ax=axes[i])
        
    plt.tight_layout()
    for ext in ['pdf', 'png']:
        plt.savefig(out_dir / f"eda_hrv_violins.{ext}", dpi=300, bbox_inches='tight')
    plt.close()
 
def plot_lfhf_box(df: pd.DataFrame, out_dir: Path):
    if 'lf_hf_ratio' not in df.columns: return
    
    plt.figure(figsize=(7, 5))
    sns.boxplot(data=df, x='superclass', y='lf_hf_ratio', palette='viridis',
                order=['NORM', 'MI', 'STTC', 'CD', 'HYP'])
    plt.title("LF/HF Ratio across Superclasses")
    plt.yscale('log') # LF/HF is often log-distributed
    sns.despine()
    
    for ext in ['pdf', 'png']:
        plt.savefig(out_dir / f"eda_lfhf_box.{ext}", dpi=300, bbox_inches='tight')
    plt.close()
 
def plot_morphology_scatter(df: pd.DataFrame, out_dir: Path):
    # Proxy morphological features
    x_feat, y_feat = 'st_deviation', 't_amplitude'
    if x_feat not in df.columns or y_feat not in df.columns: return
    
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df, x=x_feat, y=y_feat, hue='superclass', palette='viridis', 
                    alpha=0.4, s=20, edgecolor=None)
    plt.title("Morphological Feature Interaction")
    sns.despine()
    
    for ext in ['pdf', 'png']:
        plt.savefig(out_dir / f"eda_morphology_scatter.{ext}", dpi=300, bbox_inches='tight')
    plt.close()
 
def plot_feature_heatmap(df: pd.DataFrame, out_dir: Path):
    # Only numeric features
    numeric_df = df.select_dtypes(include=[np.number])
    # Replace inf with NaN and drop rows with NaNs
    numeric_df = numeric_df.replace([np.inf, -np.inf], np.nan).dropna()
    
    # Drop columns with zero variance (prevents NaN in correlation)
    numeric_df = numeric_df.loc[:, (numeric_df != numeric_df.iloc[0]).any()]
    
    if numeric_df.empty or numeric_df.shape[1] < 2:
        logger.warning("Insufficient finite features for heatmap.")
        return
        
    corr = numeric_df.corr()
    
    plt.figure(figsize=(10, 8))
    sns.clustermap(corr, cmap='RdBu_r', center=0, annot=False, figsize=(10, 10))
    plt.title("Clustered Feature Correlation Heatmap", y=1.05)
    
    for ext in ['pdf', 'png']:
        plt.savefig(out_dir / f"eda_feature_corr_heatmap.{ext}", dpi=300, bbox_inches='tight')
    plt.close()
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=str, required=True)
    parser.add_argument("--meta", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()
    
    set_ieee_style()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    df = load_feature_dataframe(Path(args.features), Path(args.meta))
    
    plot_hrv_violins(df, out_dir)
    plot_lfhf_box(df, out_dir)
    plot_morphology_scatter(df, out_dir)
    plot_feature_heatmap(df, out_dir)
    
    print(f"HRV and Morphology EDA saved to {out_dir}")
