#!/bin/bash
set -e
 
echo "--- SOS-EdgeRPM Phase 2 Execution ---"
 
# (a) Cloud-Only TFT
python -m sosedgerpm.training.train_tft --config configs/baselines/cloud_tft.yaml --runner cloud --out results/models/cloud_tft.pt
 
# (b) Single-Tier Edge
python -m sosedgerpm.training.train_tft --config configs/tft.yaml --runner single_tier_edge --out results/models/single_tier.pt
 
# (c) BiLSTM-Edge
python -m sosedgerpm.training.train_tft --config configs/baselines/bilstm.yaml --model bilstm --out results/models/bilstm_edge.pt
 
# (d) FedAvg (no DP)
python -m sosedgerpm.training.train_fed --strategy fedavg --rounds 50 --out results/models/fedavg.pt
 
# (e) FedProx (no prune)
python -m sosedgerpm.training.train_fed --strategy fedprox_noprune --rounds 50 --out results/models/fedprox_noprune.pt
 
# (f) DP-FedAvg
python -m sosedgerpm.training.train_fed --strategy dp_fedavg --rounds 50 --out results/models/dp_fedavg.pt
 
# (g, h, k) Novel TFT + Pruned ViT + Adaptive FedProx
# For the demo, we run the combined final strategy
python -m sosedgerpm.training.train_fed --strategy fedprox_dp --rounds 100 --out results/models/sos_final.pt
 
# (l) Optuna HPO
python -m sosedgerpm.training.hpo
 
echo "Phase 2 Complete."
