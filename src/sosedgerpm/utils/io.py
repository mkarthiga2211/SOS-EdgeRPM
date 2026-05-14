import h5py
import numpy as np
from pathlib import Path
from typing import Any, Dict
 
def write_hdf5(path: Path, data: Dict[str, Any]) -> None:
    """Writes a dictionary of numpy arrays to an HDF5 file."""
    with h5py.File(path, 'w') as f:
        for key, val in data.items():
            f.create_dataset(key, data=val)
 
def read_hdf5(path: Path) -> Dict[str, np.ndarray]:
    """Reads an HDF5 file into a dictionary of numpy arrays."""
    data = {}
    with h5py.File(path, 'r') as f:
        for key in f.keys():
            data[key] = f[key][()]
    return data
