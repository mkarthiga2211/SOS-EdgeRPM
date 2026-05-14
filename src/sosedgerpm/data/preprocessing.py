import neurokit2 as nk
import numpy as np
 
def preprocess_ecg(signal: np.ndarray, sampling_rate: int = 500):
    """Applies bandpass, notch, and z-score normalization."""
    # Example using neurokit2
    clean_signal = nk.ecg_clean(signal, sampling_rate=sampling_rate, method="neurokit")
    return clean_signal
