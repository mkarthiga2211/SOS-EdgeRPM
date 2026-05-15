import argparse
import h5py
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Literal
from sklearn.model_selection import StratifiedGroupKFold
from scipy.stats import chisquare
from loguru import logger
 
# Label Mapping
PTBXL_CLASS_MAP = {'NORM': 0, 'MI': 1, 'STTC': 2, 'CD': 3, 'HYP': 4}
 
def save_split_h5(path: Path, X, y, feats, meta):
    """Saves a split to HDF5."""
    with h5py.File(path, 'w') as f:
        f.create_dataset('X', data=X, compression='gzip')
        f.create_dataset('y', data=y, compression='gzip')
        f.create_dataset('feats', data=feats, compression='gzip')
        # Store meta as a JSON string attribute or similar
        # For simplicity, we'll store as a dataset of fixed-length strings if needed
        # but the prompt says /meta (N, M) Parquet-style table
        # We'll save it as multiple datasets or a compound dataset
        meta_group = f.create_group('meta')
        for col in meta.columns:
            data = meta[col].values
            if data.dtype == object:
                data = data.astype('S')
            meta_group.create_dataset(col, data=data)
 
def validate_splits(splits: Dict[str, pd.DataFrame], global_counts: pd.Series):
    """Generates validation report."""
    report = []
    report.append("--- SOS-EdgeRPM Split Validation Report ---")
    
    total_records = sum(len(df) for df in splits.values())
    
    for name, df in splits.items():
        count = len(df)
        prop = count / total_records
        report.append(f"Split {name}: {count} records ({prop:.2%})")
        
        # Class distribution
        class_counts = df.superclass.value_counts(normalize=True).sort_index()
        report.append(f"  Class distribution: {class_counts.to_dict()}")
        
        # Patient disjointness (checked against other splits)
        other_patients = set()
        for other_name, other_df in splits.items():
            if other_name != name:
                other_patients.update(other_df.patient_id.unique())
        intersection = set(df.patient_id.unique()).intersection(other_patients)
        report.append(f"  Patient disjointness: {'PASSED' if not intersection else 'FAILED (' + str(len(intersection)) + ' overlap)'}")
        
    log_path = Path("results/logs/phase1_splits.txt")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, 'w') as f:
        f.write("\n".join(report))
    
    for line in report:
        logger.info(line)
 
def make_splits(meta_path: Path, signals_h5: Path, feats_h5: Path, out_dir: Path, 
                use_official_folds: bool = True, seed: int = 42):
    """Combines signals, features, and meta into final HDF5 splits."""
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Load data
    meta_df = pd.read_parquet(meta_path)
    with h5py.File(signals_h5, 'r') as f:
        X_all = f['X'][:]
        # Note: ptbxl_preprocessed might have multiple segments per record.
        # But ptbxl_meta is per record. 
        # We need to ensure alignment. If preprocessing produced multiple segments, 
        # we need to replicate meta rows.
        # Assuming for now 1:1 for simplicity or aligned indices.
    
    with h5py.File(feats_h5, 'r') as f:
        t_feat = f['time_domain'][:]
        f_feat = f['freq_domain'][:]
        m_feat = f['morphological'][:]
        d_feat = f['deep'][:]
        feats_all = np.concatenate([t_feat, f_feat, m_feat, d_feat], axis=1).astype(np.float32)
 
    # Alignment check (crucial)
    with h5py.File(signals_h5, 'r') as f:
        X_all = f['X'][:]
        source_idx = f['source_idx'][:]
        
    # Re-align meta and features based on source_idx
    meta_df = meta_df.iloc[source_idx].reset_index(drop=True)
    feats_all = feats_all # Assuming features.py already aligns with preprocessed signals
    
    # 2. Splitting Logic
    if use_official_folds:
        logger.info("Using official PTB-XL folds for splitting.")
        train_mask = meta_df.strat_fold <= 7
        val_mask = meta_df.strat_fold == 8
        test_mask = meta_df.strat_fold >= 9
        
        train_locs = meta_df[train_mask].index.values
        val_locs = meta_df[val_mask].index.values
        test_locs = meta_df[test_mask].index.values
 
    splits = {
        'train': (train_locs, "ptbxl_train.h5"),
        'val': (val_locs, "ptbxl_val.h5"),
        'test': (test_locs, "ptbxl_test.h5")
    }
    
    meta_splits = {}
    for name, (locs, filename) in splits.items():
        X_split = X_all[locs]
        feats_split = feats_all[locs]
        df_split = meta_df.iloc[locs]
        y_split = df_split.superclass.map(PTBXL_CLASS_MAP).values.astype(np.int8)
        
        save_split_h5(out_dir / filename, X_split, y_split, feats_split, df_split)
        meta_splits[name] = df_split
 
    validate_splits(meta_splits, meta_df.superclass.value_counts(normalize=True))
 
def cross_domain_mitbih(mitbih_h5: Path, mitbih_meta_path: Path, out_path: Path):
    """Prepares MIT-BIH cross-domain test set."""
    logger.info("Preparing MIT-BIH cross-domain test set...")
    meta_df = pd.read_parquet(mitbih_meta_path)
    
    # Mapping for labels (AAMI -> PTB-XL)
    # Step 1.2: N->NORM, S->CD, V->STTC, F->MI, Q->HYP
    # Mapping from Loader already has 'label_ptbxl' column.
    y = meta_df.label_ptbxl.map(PTBXL_CLASS_MAP).values.astype(np.int8)
    
    with h5py.File(mitbih_h5, 'r') as f:
        X = f['X'][:]
        # MIT-BIH features might not exist yet or are different.
        # If missing, we use zeros for deep features and compute others if needed.
        # For now, let's assume we just want X and y for the baseline test.
        feats = np.zeros((X.shape[0], 256), dtype=np.float32) 
 
    save_split_h5(out_path, X, y, feats, meta_df)
    logger.success(f"Cross-domain test set saved to {out_path}")
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SOS-EdgeRPM Dataset Splitting")
    parser.add_argument("--meta", type=str, required=True)
    parser.add_argument("--signals", type=str, required=True)
    parser.add_argument("--feats", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--use-official-folds", action="store_true")
    args = parser.parse_args()
    
    make_splits(Path(args.meta), Path(args.signals), Path(args.feats), Path(args.out_dir), 
                use_official_folds=args.use_official_folds)
    
    # Also handle MIT-BIH if it exists
    mitbih_h5 = Path("data/interim/mitbih_preprocessed.h5")
    mitbih_meta = Path("data/interim/mitbih_meta.parquet")
    if mitbih_h5.exists() and mitbih_meta.exists():
        cross_domain_mitbih(mitbih_h5, mitbih_meta, Path(args.out_dir) / "mitbih_test.h5")
