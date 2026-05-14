import pytest
import numpy as np
from sosedgerpm.data.preprocessing import preprocess_ecg
 
def test_preprocess_ecg():
    signal = np.random.randn(1000)
    clean = preprocess_ecg(signal)
    assert len(clean) == len(signal)
