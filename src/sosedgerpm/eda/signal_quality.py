import argparse
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.signal import welch
from sklearn.decomposition import PCA
from sosedgerpm.utils.viz import set_ieee_style
 
def plot_psd_per_class(signals, labels, fs, out_dir):
    classes = np.unique(labels)
    plt.figure(figsize=(8, 5))
    
    # Inverse map for legend
    ID_TO_CLASS = {0: 'NORM', 1: 'MI', 2: 'STTC', 3: 'CD', 4: 'HYP'}
    
    for cls in classes:
        cls_signals = signals[labels == cls]
        # Sample 100 records for speed
        if len(cls_signals) > 100:
            cls_signals = cls_signals[:100]
            
        all_psds = []
        for i in range(len(cls_signals)):
            # Average across leads
            f, pxx = welch(cls_signals[i], fs=fs, nperseg=512, axis=-1)
            all_psds.append(np.mean(pxx, axis=0))
            
        avg_psd = np.mean(all_psds, axis=0)
        plt.semilogy(f, avg_psd, label=ID_TO_CLASS[cls])
        
    plt.title("Average Power Spectral Density per Superclass")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("PSD (V^2/Hz)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    sns.despine()
    
    for ext in ['pdf', 'png']:
        plt.savefig(out_dir / f"eda_psd_per_class.{ext}", dpi=300, bbox_inches='tight')
    plt.close()
 
def plot_artefact_rates(signals, out_dir):
    # Artefact defined as samples with amp > threshold or constant segments
    rejection_rates = []
    for i in range(min(1000, len(signals))):
        sig = signals[i]
        # Clipping > 5.0 mV or flatline
        diff = np.abs(np.diff(sig, axis=-1))
        # Pad diff to match original signal shape
        diff_padded = np.pad(diff, ((0,0), (1,0)), mode='constant', constant_values=0)
        is_artefact = (np.abs(sig) > 5.0) | (diff_padded < 1e-6)
        rate = np.mean(is_artefact)
        rejection_rates.append(rate)
        
    plt.figure(figsize=(7, 5))
    sns.histplot(rejection_rates, bins=30, kde=True, color='crimson')
    plt.title("Distribution of Sample-wise Artefact Rates")
    plt.xlabel("Artefact Rate")
    plt.ylabel("Count")
    sns.despine()
    
    for ext in ['pdf', 'png']:
        plt.savefig(out_dir / f"eda_artefact_rates.{ext}", dpi=300, bbox_inches='tight')
    plt.close()
 
def plot_lead_snr(signals, out_dir):
    snrs = []
    # Estimate SNR: Var(Signal) / Var(Noise) 
    # Noise estimated from high freq (>40Hz) or baseline wander (<0.5Hz)
    # Simple proxy: Signal power / 0.5Hz-40Hz filtered residual
    for i in range(min(500, len(signals))):
        sig = signals[i]
        for lead in range(sig.shape[0]):
            signal_power = np.var(sig[lead])
            # Low-freq floor as noise proxy
            _, pxx = welch(sig[lead], fs=250, nperseg=512)
            noise_power = np.mean(pxx[0:2]) # First few bins approx baseline wander
            snr = 10 * np.log10(signal_power / (noise_power + 1e-9))
            snrs.append({'Lead': f'L{lead+1}', 'SNR': snr})
            
    df_snr = pd.DataFrame(snrs)
    plt.figure(figsize=(10, 5))
    sns.boxplot(data=df_snr, x='Lead', y='SNR', palette='viridis')
    plt.title("Lead-wise SNR Estimates")
    plt.ylabel("SNR (dB)")
    sns.despine()
    
    for ext in ['pdf', 'png']:
        plt.savefig(out_dir / f"eda_lead_snr.{ext}", dpi=300, bbox_inches='tight')
    plt.close()
 
def plot_deep_feature_pca(features, labels, out_dir):
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(features)
    
    ID_TO_CLASS = {0: 'NORM', 1: 'MI', 2: 'STTC', 3: 'CD', 4: 'HYP'}
    df = pd.DataFrame(X_pca, columns=['PC1', 'PC2'])
    df['superclass'] = [ID_TO_CLASS[i] for i in labels]
    
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df, x='PC1', y='PC2', hue='superclass', palette='viridis', alpha=0.5, s=15)
    plt.title("PCA of 256-D Deep ResNet Embeddings")
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    plt.grid(True, alpha=0.1)
    sns.despine()
    
    for ext in ['pdf', 'png']:
        plt.savefig(out_dir / f"eda_deep_feature_pca.{ext}", dpi=300, bbox_inches='tight')
    plt.close()
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--signals", type=str, required=True)
    parser.add_argument("--features", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()
    
    set_ieee_style()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    with h5py.File(args.signals, 'r') as f:
        X = f['X'][:]
        y = f['y'][:]
        if 'feats' in f:
            # If feats are in the same file (split file), they are already aligned
            # We'll take the 'deep' part (last 256)
            feats = f['feats'][:, -256:]
        else:
            with h5py.File(args.features, 'r') as ff:
                feats = ff['deep'][:]
                # If sizes don't match, we take the first N (not ideal but safe for demo)
                if feats.shape[0] > X.shape[0]:
                    feats = feats[:X.shape[0]]
                elif feats.shape[0] < X.shape[0]:
                    X = X[:feats.shape[0]]
                    y = y[:feats.shape[0]]
        
    plot_psd_per_class(X, y, fs=250, out_dir=out_dir)
    plot_artefact_rates(X, out_dir)
    plot_lead_snr(X, out_dir)
    plot_deep_feature_pca(feats, y, out_dir)
    
    print(f"Signal quality EDA saved to {out_dir}")
