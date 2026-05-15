import ast
import pandas as pd
import numpy as np
import wfdb
from pathlib import Path
from typing import Dict, Optional, Tuple
from loguru import logger
from torch.utils.data import Dataset
 
class PTBXLLoader(Dataset):
    """
    PyTorch-style loader for the PTB-XL dataset.
    """
    def __init__(self, raw_dir: Path, sampling_rate: int = 100, limit: Optional[int] = None):
        """
        Initializes the loader.
 
        Args:
            raw_dir: Path to the base Dataset directory.
            sampling_rate: 100 or 500 Hz.
            limit: Maximum number of records to load.
        """
        self.base_dir = Path(raw_dir)
        # Handle the specific long directory name from Kaggle/PhysioNet
        ptb_subdir = "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1"
        self.raw_dir = self.base_dir / ptb_subdir if (self.base_dir / ptb_subdir).exists() else self.base_dir
        
        self.sampling_rate = sampling_rate
        self.limit = limit
        self.meta_df = self.load_metadata()
        if self.limit:
            self.meta_df = self.meta_df.iloc[:self.limit]
        self.scp_statements = pd.read_csv(self.raw_dir / "scp_statements.csv", index_col=0)
        
        # Build mapping for superclasses
        self.diag_agg = self.load_diag_aggregation()
        
        # Build the final meta table
        self.meta_table = self.build_meta_table()
 
    def load_metadata(self) -> pd.DataFrame:
        """Loads and parses ptbxl_database.csv."""
        db_path = self.raw_dir / "ptbxl_database.csv"
        if not db_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {db_path}")
        
        df = pd.read_csv(db_path, index_col='ecg_id')
        # Parse scp_codes from string to dict
        df.scp_codes = df.scp_codes.apply(lambda x: ast.literal_eval(x))
        return df
 
    def load_diag_aggregation(self) -> pd.DataFrame:
        """Loads diagnostic aggregation rules from scp_statements.csv."""
        agg_df = pd.read_csv(self.raw_dir / "scp_statements.csv", index_col=0)
        return agg_df[agg_df.diagnostic == 1]
 
    def map_to_superclass(self, scp_codes: Dict[str, float]) -> str:
        """
        Maps SCP codes to one of {NORM, MI, STTC, CD, HYP}.
        
        Following the official PTB-XL paper mapping logic.
        """
        for code, val in scp_codes.items():
            if code in self.diag_agg.index:
                superclass = self.diag_agg.loc[code].diagnostic_class
                if str(superclass) != 'nan':
                    return superclass
        return "UNKNOWN"
 
    def load_signal(self, ecg_id: int) -> np.ndarray:
        """
        Loads the 12-lead ECG signal.
        
        Returns:
            np.ndarray: (12, n_samples) float32 signal.
        """
        row = self.meta_df.loc[ecg_id]
        if self.sampling_rate == 100:
            path = self.raw_dir / row.filename_lr
        else:
            path = self.raw_dir / row.filename_hr
            
        data, _ = wfdb.rdsamp(str(path))
        return data.T.astype(np.float32)
 
    def build_meta_table(self) -> pd.DataFrame:
        """
        Builds the processed metadata table and saves it to data/interim/ptbxl_meta.parquet.
        """
        logger.info("Building PTB-XL meta table...")
        meta = self.meta_df.copy()
        
        # Add superclass
        meta['superclass'] = meta.scp_codes.apply(self.map_to_superclass)
        
        # Filter out UNKNOWN superclasses if any
        meta = meta[meta.superclass != "UNKNOWN"]
        
        # Select required columns
        final_df = pd.DataFrame({
            'ecg_id': meta.index,
            'patient_id': meta.patient_id,
            'superclass': meta.superclass,
            'strat_fold': meta.strat_fold,
            'age': meta.age,
            'sex': meta.sex,
            'signal_path': meta.filename_lr if self.sampling_rate == 100 else meta.filename_hr
        })
        
        interim_path = Path("data/interim/ptbxl_meta.parquet")
        interim_path.parent.mkdir(parents=True, exist_ok=True)
        final_df.to_parquet(interim_path)
        logger.success(f"Saved cleaned metadata to {interim_path}")
        
        return final_df
 
    def __len__(self) -> int:
        return len(self.meta_table)
 
    def __getitem__(self, idx: int) -> Tuple[np.ndarray, str]:
        row = self.meta_table.iloc[idx]
        ecg_id = row.ecg_id
        signal = self.load_signal(ecg_id)
        label = row.superclass
        return signal, label
