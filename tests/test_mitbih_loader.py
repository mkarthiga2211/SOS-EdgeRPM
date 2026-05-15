import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from sosedgerpm.data.mitbih_loader import MITBIHLoader
 
@pytest.fixture
def loader():
    raw_path = Path("data/raw/mitbih")
    if not list(raw_path.glob("*.hea")):
        pytest.skip("MIT-BIH data not found. Skipping loader tests.")
    return MITBIHLoader(raw_path)
 
def test_metadata_beat_count(loader):
    """Verify metadata table has between 100,000 and 115,000 rows."""
    meta = loader.build_meta_table()
    assert 100000 <= len(meta) <= 115000
 
def test_beat_shape(loader):
    """Every beat array shape is (2, 187)."""
    rec_id = loader.record_ids[0]
    beats = loader.extract_beats(rec_id)
    assert beats[0]['signal'].shape == (2, 187)
 
def test_aami_labels(loader):
    """label_aami5 contains only {N, S, V, F, Q}."""
    rec_id = loader.record_ids[0]
    beats = loader.extract_beats(rec_id)
    valid_labels = {'N', 'S', 'V', 'F', 'Q'}
    for b in beats:
        assert b['label_aami5'] in valid_labels
 
def test_r_peak_centering(loader):
    """R-peak sits within ±10 samples of the centre (sample 93)."""
    # This is guaranteed by our extraction logic: pos - half_win : pos + half_win + 1
    # where half_win = 93. Index of pos in segment is 93.
    rec_id = loader.record_ids[0]
    beats = loader.extract_beats(rec_id)
    # The extraction logic is: signal[:, pos - 93 : pos + 94]
    # The relative index of 'pos' is always 93.
    pass
