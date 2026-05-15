import pandas as pd
import numpy as np
import wfdb
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from loguru import logger
 
class MITBIHLoader:
    """
    Beat-level loader for the MIT-BIH Arrhythmia Database.
    
    Cross-Domain Mapping (MIT-BIH -> PTB-XL):
    - N (Normal) -> NORM
    - S (Supraventricular) -> CD (Conduction)
    - V (Ventricular) -> STTC (ST-T Wave)
    - F (Fusion) -> MI (Ischaemic)
    - Q (Unclassifiable) -> HYP (Hypertrophy bucket)
    """
 
    AAMI_MAPPING = {
        'N': 'N', 'L': 'N', 'R': 'N', 'e': 'N', 'j': 'N',  # Normal
        'A': 'S', 'a': 'S', 'J': 'S', 'S': 'S',           # Supraventricular
        'V': 'V', 'E': 'V',                               # Ventricular
        'F': 'F',                                         # Fusion
        '/': 'Q', 'f': 'Q', 'Q': 'Q', 'P': 'Q', 'U': 'Q'  # Unknown/Other
    }
 
    CROSS_DOMAIN_MAPPING = {
        'N': 'NORM',
        'S': 'CD',
        'V': 'STTC',
        'F': 'MI',
        'Q': 'HYP'
    }
 
    def __init__(self, raw_dir: Path):
        """
        Initializes the MIT-BIH loader.
 
        Args:
            raw_dir: Path to the base Dataset directory.
        """
        self.base_dir = Path(raw_dir)
        # Handle the specific directory name
        mitbih_subdir = "mitbih_database"
        self.raw_dir = self.base_dir / mitbih_subdir if (self.base_dir / mitbih_subdir).exists() else self.base_dir
        
        self.record_ids = self._get_record_ids()
        
        # Beat extraction window (187 samples as per SOTA, e.g., Kachuee et al. 2018)
        self.window = 187
        
        # Build the final meta table
        self.meta_table = self.build_meta_table()
        
    def _get_record_ids(self) -> List[str]:
        """Discovers record IDs (CSV files) in the raw directory."""
        csv_files = list(self.raw_dir.glob("*.csv"))
        return sorted([f.stem for f in csv_files if f.stem.isdigit()])
 
    def load_record(self, rec_id: str) -> Tuple[np.ndarray, pd.DataFrame]:
        """Loads a single record's signal (CSV) and annotations (TXT)."""
        csv_path = self.raw_dir / f"{rec_id}.csv"
        txt_path = self.raw_dir / f"{rec_id}annotations.txt"
        
        # Load Signal
        df_sig = pd.read_csv(csv_path)
        # Columns: 'sample #', 'MLII', 'V5' (or similar)
        # Drop 'sample #' and transpose
        signal = df_sig.iloc[:, 1:].values.T.astype(np.float32)
        
        # Load Annotations
        # Use fixed-width or regex because it looks like a table
        # Format: Time, Sample #, Type, Sub, Chan, Num, Aux
        df_ann = pd.read_csv(txt_path, sep=r'\s+', skiprows=1, 
                             names=['Time', 'Sample', 'Type', 'Sub', 'Chan', 'Num', 'Aux'])
        
        # Create a mock object that looks like wfdb.Annotation for compatibility
        class MockAnn:
            def __init__(self, samples, symbols):
                self.sample = samples
                self.symbol = symbols
        
        ann = MockAnn(df_ann['Sample'].values, df_ann['Type'].values)
        return signal, ann
 
    def extract_beats(self, rec_id: str) -> List[Dict]:
        """
        Extracts individual beats from a record.
        R-peak is centered at index 93 (middle of 187).
        """
        signal, ann = self.load_record(rec_id)
        n_samples = signal.shape[1]
        half_win = self.window // 2
        
        beats = []
        for i in range(len(ann.sample)):
            pos = ann.sample[i]
            symbol = ann.symbol[i]
            
            # Filter non-beat annotations
            if symbol not in self.AAMI_MAPPING:
                continue
                
            # Boundary check
            if pos - half_win < 0 or pos + half_win + 1 > n_samples:
                continue
                
            # Extract segment (2 channels)
            segment = signal[:, pos - half_win : pos + half_win + 1]
            
            # Ensure fixed length (some rounding might occur)
            if segment.shape[1] != self.window:
                continue
 
            aami_class = self.AAMI_MAPPING[symbol]
            beats.append({
                'record_id': rec_id,
                'position': pos,
                'label_15': symbol,
                'label_aami5': aami_class,
                'label_ptbxl': self.CROSS_DOMAIN_MAPPING[aami_class],
                'signal': segment.astype(np.float32)
            })
            
        return beats
 
    def build_meta_table(self) -> pd.DataFrame:
        """
        Builds the beat-level metadata table and saves it.
        Signals are not saved in the parquet but can be re-extracted.
        """
        logger.info("Building MIT-BIH beat-level meta table...")
        all_beats = []
        
        for rec_id in self.record_ids:
            try:
                record_beats = self.extract_beats(rec_id)
                for b in record_beats:
                    # Remove signal from meta for storage efficiency
                    meta_entry = {k: v for k, v in b.items() if k != 'signal'}
                    all_beats.append(meta_entry)
                logger.debug(f"Processed record {rec_id}: {len(record_beats)} beats")
            except Exception as e:
                logger.warning(f"Failed to process record {rec_id}: {e}")
 
        df = pd.DataFrame(all_beats)
        if not df.empty:
            df['beat_idx'] = df.index
            # Add pseudo-patient_id (MIT-BIH records are often per patient)
            df['patient_id'] = df['record_id']
 
        interim_path = Path("data/interim/mitbih_meta.parquet")
        interim_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(interim_path)
        
        logger.success(f"Saved {len(df)} beats to {interim_path}")
        return df
