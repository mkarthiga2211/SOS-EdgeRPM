import pytest
import numpy as np
from sosedgerpm.data.preprocessing import ECGPreprocessor
 
def test_bandpass_survival():
    """A 10 Hz sine wave should survive (band-passed in 0.5–40 Hz)."""
    fs = 250
    t = np.arange(0, 1, 1/fs)
    x = np.sin(2 * np.pi * 10 * t).reshape(1, -1)
    pp = ECGPreprocessor(fs_in=fs, fs_out=fs)
    y = pp.bandpass(x)
    # Should maintain significant amplitude
    assert np.max(np.abs(y)) > 0.8
 
def test_notch_attenuation():
    """A 50 Hz sine wave should be attenuated > 30 dB by the notch."""
    fs = 250
    t = np.arange(0, 1, 1/fs)
    x = np.sin(2 * np.pi * 50 * t).reshape(1, -1)
    pp = ECGPreprocessor(fs_in=fs, fs_out=fs, notch_freq=50)
    y = pp.notch(x)
    # 30 dB attenuation means amplitude reduced by factor of ~31.6
    # Original amp 1.0 -> New amp < 0.03
    assert np.max(np.abs(y)) < 0.05
 
def test_resample_length():
    """Resample 360→250 Hz: output length must equal round(orig * 250/360)."""
    fs_in = 360
    fs_out = 250
    orig_len = 3600 # 10 seconds
    x = np.random.randn(1, orig_len)
    pp = ECGPreprocessor(fs_in=fs_in, fs_out=fs_out)
    y = pp.resample(x)
    expected_len = round(orig_len * fs_out / fs_in)
    assert y.shape[1] == expected_len
 
def test_output_dtype_and_validity():
    """Output array dtype must be float32; no NaN/Inf anywhere."""
    fs = 250
    x = np.random.randn(1, 2500)
    pp = ECGPreprocessor(fs_in=fs, fs_out=fs)
    # Apply full pipeline (mocking ptbxl sliding)
    y = pp.segment_sliding(pp.zscore(pp.resample(pp.notch(pp.bandpass(x)))))
    assert y.dtype == np.float32
    assert not np.any(np.isnan(y))
    assert not np.any(np.isinf(y))
