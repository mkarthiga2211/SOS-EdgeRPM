import pandas as pd
from pathlib import Path
from typing import Dict, Any, List

def generate_performance_table(results_df: pd.DataFrame, stats_df: pd.DataFrame, out_path: Path):
    """
    Generates Table 1: Performance Comparison (F1, AUC, Latency, Energy).
    """
    models = results_df['model'].unique()
    
    latex = [
        "\\begin{table}[h]",
        "\\centering",
        "\\caption{Performance comparison across different offloading strategies.}",
        "\\label{tab:performance}",
        "\\begin{tabular}{l|ccc|c}",
        "\\hline",
        "Model & F1-Macro & AUC-ROC & Latency (ms) & Energy (mJ) \\\\",
        "\\hline"
    ]
    
    for model in models:
        row = results_df[results_df['model'] == model].iloc[0]
        
        # Check significance vs SOS-EdgeRPM for baselines
        # (This would be more complex in a real implementation, simplified here)
        sig_marker = ""
        if model != "SOS-EdgeRPM" and not stats_df.empty and 'model' in stats_df.columns:
            comp = stats_df[(stats_df['model'] == model) & (stats_df['metric'] == 'f1_macro')]
            if not comp.empty:
                sig_marker = comp.iloc[0]['sig']
        
        # Formatting
        name = f"\\textbf{{{model}}}" if model == "SOS-EdgeRPM" else model
        f1 = f"{row['f1_macro_mean']:.3f} $\\pm$ {row['f1_macro_std']:.3f}{sig_marker}"
        auc = f"{row['auc_roc_mean']:.3f}"
        lat = f"{row['latency_mean_mean']:.1f}"
        eng = f"{row['energy_mj_mean']:.1f}"
        
        latex.append(f"{name} & {f1} & {auc} & {lat} & {eng} \\\\")
        
    latex.extend([
        "\\hline",
        "\\end{tabular}",
        "\\end{table}"
    ])
    
    with open(out_path, 'w') as f:
        f.write("\n".join(latex))

def generate_privacy_table(results_df: pd.DataFrame, out_path: Path):
    """
    Generates Table 2: Privacy-Utility Tradeoff ($\epsilon$ vs MIA).
    """
    # Filter only DP-enabled models
    dp_models = results_df[results_df['epsilon'] > 0]
    
    latex = [
        "\\begin{table}[h]",
        "\\centering",
        "\\caption{Privacy-utility tradeoff analysis.}",
        "\\label{tab:privacy}",
        "\\begin{tabular}{l|cc|c}",
        "\\hline",
        "Model & Target $\\epsilon$ & Final $\\epsilon$ & MIA Accuracy (\%) \\\\",
        "\\hline"
    ]
    
    for _, row in dp_models.iterrows():
        name = f"\\textbf{{{row['model']}}}" if row['model'] == "SOS-EdgeRPM" else row['model']
        latex.append(f"{name} & {row['target_epsilon']:.1f} & {row['epsilon']:.2f} & {row['mia_acc']*100:.1f}\\% \\\\")
        
    latex.extend([
        "\\hline",
        "\\end{tabular}",
        "\\end{table}"
    ])
    
    with open(out_path, 'w') as f:
        f.write("\n".join(latex))
