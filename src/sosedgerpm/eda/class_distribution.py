import argparse
import h5py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.stats import chisquare
from sosedgerpm.utils.viz import set_ieee_style
 
# Inverse mapping
ID_TO_CLASS = {0: 'NORM', 1: 'MI', 2: 'STTC', 3: 'CD', 4: 'HYP'}
 
def load_labels_and_meta(path: Path):
    with h5py.File(path, 'r') as f:
        y = f['y'][:]
        # Extract meta columns
        meta_group = f['meta']
        meta_data = {}
        for col in meta_group.keys():
            meta_data[col] = meta_group[col][:]
        df = pd.DataFrame(meta_data)
        df['superclass'] = [ID_TO_CLASS[i] for i in y]
        # Decode bytes if necessary
        for col in df.columns:
            if df[col].dtype == object and len(df) > 0 and isinstance(df[col].iloc[0], bytes):
                df[col] = df[col].str.decode('utf-8')
        return df
 
def plot_class_distribution(dfs: dict, out_dir: Path):
    combined = pd.concat([df.assign(Split=name) for name, df in dfs.items()])
    
    plt.figure(figsize=(8, 5))
    sns.countplot(data=combined, x='superclass', hue='Split', palette='viridis', 
                  order=['NORM', 'MI', 'STTC', 'CD', 'HYP'])
    plt.title("Class Distribution across Dataset Splits")
    plt.xlabel("Superclass")
    plt.ylabel("Count")
    sns.despine()
    
    for ext in ['pdf', 'png']:
        plt.savefig(out_dir / f"eda_class_distribution.{ext}", dpi=300, bbox_inches='tight')
    plt.close()
 
def plot_age_sex_facet(df: pd.DataFrame, out_dir: Path):
    # Filter for PTB-XL (assuming age/sex exist)
    if 'age' not in df.columns or 'sex' not in df.columns:
        return
        
    plt.figure(figsize=(10, 6))
    g = sns.FacetGrid(df, col="superclass", hue="sex", palette='viridis', col_wrap=3)
    g.map(sns.histplot, "age", bins=20, alpha=0.6)
    g.add_legend()
    g.set_axis_labels("Age", "Count")
    
    for ext in ['pdf', 'png']:
        g.savefig(out_dir / f"eda_age_sex_facet.{ext}", dpi=300, bbox_inches='tight')
    plt.close()
 
def plot_mitbih_mapping(df: pd.DataFrame, out_dir: Path):
    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x='superclass', palette='magma', 
                  order=['NORM', 'MI', 'STTC', 'CD', 'HYP'])
    plt.title("MIT-BIH Distribution after PTB-XL Projection")
    plt.xlabel("Projected Superclass")
    plt.ylabel("Count")
    sns.despine()
    
    for ext in ['pdf', 'png']:
        plt.savefig(out_dir / f"eda_mitbih_mapping.{ext}", dpi=300, bbox_inches='tight')
    plt.close()
 
def compute_stats(dfs: dict, out_dir: Path):
    stats = []
    global_dist = pd.concat(dfs.values())['superclass'].value_counts(normalize=True).sort_index()
    
    for name, df in dfs.items():
        counts = df['superclass'].value_counts().sort_index()
        # Chi-square vs Uniform
        chi_uni = chisquare(counts)
        # Chi-square vs Global
        expected = global_dist * len(df)
        chi_glob = chisquare(counts, f_exp=expected)
        
        stats.append({
            'Split': name,
            'Total': len(df),
            'Chi2_Uniform_p': chi_uni.pvalue,
            'Chi2_Global_p': chi_glob.pvalue
        })
        
    pd.DataFrame(stats).to_csv(out_dir / "eda_class_stats.csv", index=False)
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=str, required=True)
    parser.add_argument("--val", type=str, required=True)
    parser.add_argument("--test", type=str, required=True)
    parser.add_argument("--mitbih", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()
    
    set_ieee_style()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    dfs = {
        'Train': load_labels_and_meta(Path(args.train)),
        'Val': load_labels_and_meta(Path(args.val)),
        'Test': load_labels_and_meta(Path(args.test))
    }
    
    mitbih_df = load_labels_and_meta(Path(args.mitbih))
    
    plot_class_distribution(dfs, out_dir)
    # Use training set for demog plot
    plot_age_sex_facet(dfs['Train'], out_dir)
    plot_mitbih_mapping(mitbih_df, out_dir)
    compute_stats(dfs, out_dir)
    
    print(f"EDA visualisations saved to {out_dir}")
