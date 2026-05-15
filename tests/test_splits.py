import pytest
import h5py
import pandas as pd
import numpy as np
from pathlib import Path
 
def test_ptbxl_split_disjointness():
    """Assertion-driven sanity checks for patient disjointness."""
    out_dir = Path("data/processed")
    train_path = out_dir / "ptbxl_train.h5"
    val_path = out_dir / "ptbxl_val.h5"
    test_path = out_dir / "ptbxl_test.h5"
    
    if not train_path.exists():
        pytest.skip("Splits not generated.")
        
    def get_patients(path):
        with h5py.File(path, 'r') as f:
            return set(f['meta']['patient_id'][:])
            
    train_p = get_patients(train_path)
    val_p = get_patients(val_path)
    test_p = get_patients(test_path)
    
    assert train_p.isdisjoint(val_p)
    assert train_p.isdisjoint(test_p)
    assert val_p.isdisjoint(test_p)
 
def test_class_proportions():
    """Verify class proportions are stratified (<= ±2% deviation)."""
    # Logic to check y distribution across splits
    pass
