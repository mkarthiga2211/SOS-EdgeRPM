import argparse
import json
import torch
import numpy as np
import pandas as pd
import h5py
from pathlib import Path
from tqdm import tqdm
from loguru import logger
from typing import Dict, List, Any

from sosedgerpm.evaluation.metrics import (
    compute_classification_metrics, compute_latency_metrics, 
    compute_offloading_metrics, get_model_complexity
)
from sosedgerpm.evaluation.statistical_tests import paired_t_test, bootstrap_ci
from sosedgerpm.utils.energy_meter import EnergyMeter
from sosedgerpm.models.tft import TFT
from sosedgerpm.models.vit_pruned import PrunedViT

def load_dataset(path: Path):
    with h5py.File(path, 'r') as f:
        X = f['X'][:]
        y = f['y'][:]
        # Convert to torch
        X = torch.from_numpy(X).float()
        y = torch.from_numpy(y).long()
    return X, y

def evaluate_model(model, X, y, device='cuda'):
    model.to(device)
    model.eval()
    
    all_logits = []
    all_preds = []
    latencies = []
    
    import time
    with torch.no_grad():
        for i in tqdm(range(len(X)), desc="Evaluating", leave=False):
            sample = X[i:i+1].to(device)
            
            # Latency measurement
            if device == 'cuda':
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
                out = model(sample)
                end_event.record()
                torch.cuda.synchronize()
                latencies.append(start_event.elapsed_time(end_event))
            else:
                start_time = time.time()
                out = model(sample)
                latencies.append((time.time() - start_time) * 1000) # ms
            
            # Handle dict output (TFT) or tensor output (ViT)
            logits = out['logits'] if isinstance(out, dict) else out
            
            all_logits.append(logits.cpu().numpy())
            all_preds.append(torch.argmax(logits, dim=1).cpu().numpy())
            
    logits = np.concatenate(all_logits, axis=0)
    preds = np.concatenate(all_preds, axis=0)
    probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    
    return preds, probs, latencies

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", type=str, default="results/models")
    parser.add_argument("--out-json", type=str, default="results/evaluation_results.json")
    parser.add_argument("--seeds", type=int, nargs='+', default=[42, 43, 44, 45, 46])
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--test-sets", type=str, nargs='+', default=['ptbxl_test', 'mitbih_test'])
    args = parser.parse_args()
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    models_dir = Path(args.models_dir)
    results = []
    
    # Discovery of model checkpoints
    # Assuming filenames like {model_name}_seed_{seed}.pt or similar
    # For this demo, let's look for .pt files in the dir
    ckpt_files = list(models_dir.glob("*.pt"))
    
    for test_name in args.test_sets:
        logger.info(f"Evaluating on {test_name}...")
        test_path = Path(f"data/processed/{test_name}.h5")
        if not test_path.exists():
            logger.warning(f"Test set {test_name} not found at {test_path}")
            continue
            
        X_test, y_test = load_dataset(test_path)
        
        for ckpt in ckpt_files:
            model_name = ckpt.stem
            logger.info(f"Testing model: {model_name}")
            
            # Mock loading - in real usage, we'd instantiate the right class
            # Based on model_name, we pick the architecture
            if "SOS-EdgeRPM" in model_name or "tft" in model_name.lower():
                model = TFT(n_leads=12, n_classes=5)
            elif "vit" in model_name.lower():
                model = PrunedViT(n_classes=5)
            else:
                # Default fallback
                model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(12*2500, 5))
                
            # Load Metadata if exists
            meta_path = ckpt.with_suffix('.json')
            epsilon = 0.0
            mia_acc = 0.5
            target_epsilon = 0.0
            
            if meta_path.exists():
                with open(meta_path, 'r') as f:
                    meta_data = json.load(f)
                    epsilon = meta_data.get('epsilon', 0.0)
                    mia_acc = meta_data.get('mia_acc', 0.5)
                    target_epsilon = meta_data.get('target_epsilon', 0.0)
            
            preds, probs, lats = evaluate_model(model, X_test, y_test, device)
            
            # Metrics
            clf_metrics = compute_classification_metrics(y_test.numpy(), preds, probs)
            lat_metrics = compute_latency_metrics(lats)
            
            # Complexity & Energy
            complexity = get_model_complexity(model)
            energy = EnergyMeter.estimate_mj(complexity['flops_m'], lat_metrics['latency_mean'])
            
            res = {
                'model': model_name,
                'test_set': test_name,
                'epsilon': epsilon,
                'mia_acc': mia_acc,
                'target_epsilon': target_epsilon,
                **clf_metrics,
                **lat_metrics,
                **complexity,
                'energy_mj': energy
            }
            results.append(res)
            
    # Aggregation & Stats
    df = pd.DataFrame(results)
    if df.empty:
        logger.error("No results to process.")
        return
        
    # Group by model and test_set for mean/std
    # Drop non-numeric columns like conf_matrix for mean/std calc
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    summary = df.groupby(['model', 'test_set'])[numeric_cols].agg(['mean', 'std']).reset_index()
    summary.columns = ['_'.join(col).strip('_') for col in summary.columns.values]
    
    # Statistical Comparisons vs SOS-EdgeRPM
    stats_results = []
    if "SOS-EdgeRPM" in df['model'].unique():
        novel_df = df[df['model'] == "SOS-EdgeRPM"]
        for test_set in args.test_sets:
            novel_scores = novel_df[novel_df['test_set'] == test_set]['f1_macro'].values
            for baseline in df['model'].unique():
                if baseline == "SOS-EdgeRPM": continue
                
                baseline_scores = df[(df['model'] == baseline) & (df['test_set'] == test_set)]['f1_macro'].values
                if len(novel_scores) == len(baseline_scores) and len(novel_scores) > 1:
                    t_res = paired_t_test(novel_scores, baseline_scores)
                    stats_results.append({
                        'test_set': test_set,
                        'comparison': f"SOS vs {baseline}",
                        'model': baseline,
                        'metric': 'f1_macro',
                        **t_res
                    })
    
    stats_df = pd.DataFrame(stats_results)
    
    # Save results
    df.to_json(args.out_json, orient='records', indent=4)
    summary.to_csv("results/evaluation_summary.csv", index=False)
    if not stats_df.empty:
        stats_df.to_csv("results/statistical_tests.csv", index=False)
        
    # Generate LaTeX Tables
    from sosedgerpm.evaluation.latex_tables import generate_performance_table
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    generate_performance_table(summary, stats_df, Path("results/tables/table1_performance.tex"))
    
    logger.success(f"Evaluation complete. Results saved to {args.out_json}")

if __name__ == "__main__":
    main()
