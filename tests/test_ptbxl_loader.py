import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from sosedgerpm.data.ptbxl_loader import PTBXLLoader
 
@pytest.fixture
def loader():
    # Note: This assumes the data has been downloaded to data/raw/ptbxl
    raw_path = Path("data/raw/ptbxl")
    if not (raw_path / "ptbxl_database.csv").exists():
        pytest.skip("PTB-XL data not found. Skipping loader tests.")
    return PTBXLLoader(raw_path, sampling_rate=100)
 
def test_metadata_rows(loader):
    """Verify metadata table has exactly 21,837 rows."""
    # Note: The loader might filter out some if superclass is UNKNOWN
    # but the raw metadata should have 21837.
    assert len(loader.meta_df) == 21837
 
def test_signal_shape(loader):
    """Every signal shape is (12, 1000) at 100 Hz."""
    signal, label = loader[0]
    assert signal.shape == (12, 1000)
 
def test_superclass_values(loader):
    """Superclass column contains only {NORM, MI, STTC, CD, HYP}."""
    valid_classes = {"NORM", "MI", "STTC", "CD", "HYP"}
    unique_classes = set(loader.meta_table.superclass.unique())
    assert unique_classes.issubset(valid_classes)
 
def test_strat_fold(loader):
    """Strat_fold column has integers 1–10."""
    folds = loader.meta_table.strat_fold.unique()
    assert all(1 <= f <= 10 for f in folds)
    assert len(folds) == 10
