# SOS-EdgeRPM: Sense–Orchestrate–Secure edge-computing framework for clinical RPM
 
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/release/python-3100/)
[![PyTorch 2.1](https://img.shields.io/badge/PyTorch-2.1-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
 
## Abstract
SOS-EdgeRPM is a novel, wireless-native, privacy-compliant, and latency-optimised Remote Patient Monitoring (RPM) framework. It integrates Temporal Fusion Transformers (TFT) for predictive orchestration, Differential Privacy (DP) with FedProx for secure collaborative learning, and pruned Vision Transformers (ViT) for efficient edge inference over heterogeneous wireless networks (5G, WiFi-6, LoRa).
 
## Quickstart
```bash
conda env create -f environment.yml
conda activate sos-edgerpm
python reproduce_all.py --phase 1
```
 
## Citation
```bibtex
@article{sosedgerpm2026,
  title={SOS-EdgeRPM: Sense–Orchestrate–Secure edge-computing framework for clinical Remote Patient Monitoring over heterogeneous wireless networks},
  author={Tharsanee, et al.},
  journal={TBD},
  year={2026}
}
```
 
## Reproducibility
All experiments are conducted with a fixed random seed of `42` to ensure consistent results across different runs and environments. The project uses a Conda environment for dependency management.
 
## External Dependencies
*   **MATLAB R2023b + 5G Toolbox**: Required for high-fidelity 5G channel simulations.
*   **Python Fallback**: If MATLAB is unavailable, the framework utilizes `src/sosedgerpm/channels/nr5g.py`, which implements the TR 38.901 CDL-C model numerically using NumPy and SciPy.
