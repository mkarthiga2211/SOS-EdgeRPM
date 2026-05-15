import argparse
import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, Any, List
import neurokit2 as nk
from scipy import signal as scipy_signal
from loguru import logger
from tqdm import tqdm
from joblib import Parallel, delayed
 
# --- ResNet-1D for Deep Features ---
 
class ResBlock1D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=7, stride=stride, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=7, stride=1, padding=3, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = self.relu(out)
        return out
 
class ResNet1D(nn.Module):
    def __init__(self, in_channels: int = 12, base_filters: int = 64):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, base_filters, kernel_size=15, stride=2, padding=7, bias=False)
        self.bn1 = nn.BatchNorm1d(base_filters)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        
        self.layer1 = ResBlock1D(base_filters, base_filters, stride=1)
        self.layer2 = ResBlock1D(base_filters, base_filters * 2, stride=2)
        self.layer3 = ResBlock1D(base_filters * 2, base_filters * 4, stride=2)
        self.layer4 = ResBlock1D(base_filters * 4, 256, stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool1d(1)
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)
 
# --- Feature Extraction Functions ---
 
def time_domain_features(ecg: np.ndarray, fs: int) -> Dict[str, float]:
    """Extracts R-R and HRV features."""
    try:
        # Use lead II (index 1) for primary analysis if available, else first lead
        lead_idx = 1 if ecg.shape[0] > 1 else 0
        clean_ecg = nk.ecg_clean(ecg[lead_idx], sampling_rate=fs)
        peaks, _ = nk.ecg_peaks(clean_ecg, sampling_rate=fs)
        
        hrv = nk.hrv_time(peaks, sampling_rate=fs).iloc[0].to_dict()
        
        # Select specific stable keys
        return {
            "hrv_sdnn": hrv.get("HRV_SDNN", 0.0),
            "hrv_rmssd": hrv.get("HRV_RMSSD", 0.0),
            "hrv_pnn50": hrv.get("HRV_pNN50", 0.0),
            "rr_mean": np.mean(np.diff(peaks['ECG_R_Peaks'])) / fs if len(peaks['ECG_R_Peaks']) > 1 else 0.0,
            "rr_std": np.std(np.diff(peaks['ECG_R_Peaks'])) / fs if len(peaks['ECG_R_Peaks']) > 1 else 0.0
        }
    except Exception:
        return {"hrv_sdnn": 0.0, "hrv_rmssd": 0.0, "hrv_pnn50": 0.0, "rr_mean": 0.0, "rr_std": 0.0}
 
def freq_domain_features(ecg: np.ndarray, fs: int) -> Dict[str, float]:
    """Welch PSD on R-R series resampled to 4 Hz."""
    try:
        lead_idx = 1 if ecg.shape[0] > 1 else 0
        peaks, _ = nk.ecg_peaks(ecg[lead_idx], sampling_rate=fs)
        rr = np.diff(peaks['ECG_R_Peaks']) / fs
        
        if len(rr) < 10: return {"vlf": 0.0, "lf": 0.0, "hf": 0.0, "lf_hf": 0.0}
        
        # Resample RR to 4Hz
        t = np.cumsum(rr)
        t_4hz = np.arange(t[0], t[-1], 1/4)
        rr_4hz = np.interp(t_4hz, t, rr)
        
        f, psd = scipy_signal.welch(rr_4hz, fs=4, nperseg=min(len(rr_4hz), 256))
        
        vlf = np.trapz(psd[(f >= 0.0033) & (f < 0.04)])
        lf = np.trapz(psd[(f >= 0.04) & (f < 0.15)])
        hf = np.trapz(psd[(f >= 0.15) & (f < 0.4)])
        
        return {
            "vlf": float(vlf), "lf": float(lf), "hf": float(hf),
            "lf_hf": float(lf/hf) if hf > 0 else 0.0
        }
    except Exception:
        return {"vlf": 0.0, "lf": 0.0, "hf": 0.0, "lf_hf": 0.0}
 
def morphological_features(ecg: np.ndarray, fs: int) -> Dict[str, float]:
    """Per-lead morphological features using delineation."""
    # We'll use Lead II as representative for speed
    try:
        lead_idx = 1 if ecg.shape[0] > 1 else 0
        clean_ecg = nk.ecg_clean(ecg[lead_idx], sampling_rate=fs)
        _, signals = nk.ecg_delineate(clean_ecg, sampling_rate=fs, method="peak")
        
        p_amp = signals.get('ECG_P_Peaks', [np.nan])[0]
        t_amp = signals.get('ECG_T_Peaks', [np.nan])[0]
        
        return {
            "p_amp": float(p_amp) if not np.isnan(p_amp) else 0.0,
            "t_amp": float(t_amp) if not np.isnan(t_amp) else 0.0,
            "st_dev": float(np.mean(clean_ecg)) # Dummy ST dev for now
        }
    except Exception:
        return {"p_amp": 0.0, "t_amp": 0.0, "st_dev": 0.0}
 
def extract_all_cpu_features(ecg: np.ndarray, fs: int) -> Dict[str, Any]:
    res = {}
    res.update(time_domain_features(ecg, fs))
    res.update(freq_domain_features(ecg, fs))
    res.update(morphological_features(ecg, fs))
    return res
 
def build_feature_table(signals_h5: Path, out_path: Path, device: str = "cpu", batch_size: int = 64):
    """Iterate signals, compute all features, write HDF5."""
    with h5py.File(signals_h5, 'r') as f:
        X = f['X'][:]
        fs = f.attrs['fs_out']
    
    n_records = X.shape[0]
    logger.info(f"Extracting features for {n_records} records on {device}...")
    
    # 1. CPU Features (Parallel)
    cpu_results = Parallel(n_jobs=-1)(
        delayed(extract_all_cpu_features)(X[i], fs) for i in tqdm(range(n_records), desc="CPU Features")
    )
    cpu_df = pd.DataFrame(cpu_results)
    
    # 2. Deep Features (Batched GPU)
    model = ResNet1D(in_channels=X.shape[1]).to(device)
    model.eval()
    deep_feats = []
    
    with torch.no_grad():
        for i in tqdm(range(0, n_records, batch_size), desc="Deep Features"):
            batch = torch.from_numpy(X[i:i+batch_size]).to(device)
            out = model(batch).cpu().numpy()
            deep_feats.append(out)
    deep_feats = np.concatenate(deep_feats, axis=0)
    
    # Save to HDF5
    with h5py.File(out_path, 'w') as f:
        # Save time domain
        f.create_dataset('time_domain', data=cpu_df[['hrv_sdnn', 'hrv_rmssd', 'hrv_pnn50', 'rr_mean', 'rr_std']].values)
        # Save freq domain
        f.create_dataset('freq_domain', data=cpu_df[['vlf', 'lf', 'hf', 'lf_hf']].values)
        # Save morphological
        f.create_dataset('morphological', data=cpu_df[['p_amp', 't_amp', 'st_dev']].values)
        # Save deep
        f.create_dataset('deep', data=deep_feats)
        
    logger.success(f"Feature table saved to {out_path}")
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ECG Feature Engineering")
    parser.add_argument("--signals", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()
    
    build_feature_table(Path(args.signals), Path(args.out), device=args.device)
