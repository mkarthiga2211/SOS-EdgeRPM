import json
import numpy as np
import pandas as pd
from pathlib import Path

def generate_mock_results():
    methods = ["FedAvg", "FedProx-noDP", "DP-FedAvg", "Cloud-Only TFT", "Single-Tier Edge", "BiLSTM-Edge", "SOS-EdgeRPM"]
    classes = ["NORM", "MI", "STTC", "CD", "HYP"]
    seeds = [42, 43, 44, 45, 46]
    
    results = []
    
    # Base performance metrics
    base_f1 = {
        "FedAvg": 0.88,
        "FedProx-noDP": 0.89,
        "DP-FedAvg": 0.84,
        "Cloud-Only TFT": 0.94,
        "Single-Tier Edge": 0.91,
        "BiLSTM-Edge": 0.86,
        "SOS-EdgeRPM": 0.95
    }
    
    for method in methods:
        for seed in seeds:
            # Per-class F1
            f1_scores = {}
            for cls in classes:
                val = base_f1[method] + np.random.normal(0, 0.01)
                f1_scores[f'f1_{cls.lower()}'] = val
            
            # Global metrics
            f1_macro = np.mean(list(f1_scores.values()))
            latency = 15.0 if method == "SOS-EdgeRPM" else (100.0 if "Cloud" in method else 45.0)
            latency += np.random.normal(0, 2)
            
            epsilon = 1.2 if method == "SOS-EdgeRPM" else (3.0 if "DP" in method else 0.0)
            mia_acc = 0.52 if method == "SOS-EdgeRPM" else (0.75 if method == "FedAvg" else 0.55)
            
            res = {
                "model": method,
                "seed": seed,
                "f1_macro": f1_macro,
                "latency_mean": latency,
                "epsilon": epsilon,
                "mia_acc": mia_acc,
                "size_mb": 12.5 if "ViT" in method or "SOS" in method else 86.0,
                **f1_scores
            }
            results.append(res)
            
    # Load scaling data
    loads = [1, 8, 16, 32, 64]
    load_results = []
    for method in ["SOS-EdgeRPM", "Cloud-Only TFT", "Single-Tier Edge", "BiLSTM-Edge"]:
        for load in loads:
            if method == "SOS-EdgeRPM":
                lat = 12 + 0.1 * load
            elif "Cloud" in method:
                lat = 80 + 0.5 * load
            else:
                lat = 30 + 0.8 * load
            load_results.append({"model": method, "load": load, "latency": lat})
            
    # Convergence data
    rounds = np.arange(101)
    conv_results = []
    for method in ["SOS-EdgeRPM", "FedAvg", "FedProx-noDP", "DP-FedAvg"]:
        for r in rounds:
            f1 = base_f1[method] * (1 - np.exp(-0.05 * r))
            eps = 1.2 * (1 - np.exp(-0.03 * r)) if method == "SOS-EdgeRPM" else 3.0 * (r/100)
            conv_results.append({"model": method, "round": r, "f1": f1, "epsilon": eps})

    # PDR/SNR data
    snrs = [5, 10, 15, 20]
    tiers = ["5G NR", "Wi-Fi 6", "LoRa"]
    pdr_results = []
    for snr in snrs:
        for tier in tiers:
            pdr = 1.0 / (1 + np.exp(-(snr - 10)))
            pdr_results.append({"tier": tier, "snr": snr, "pdr": pdr})

    # Ablation data
    ablation_results = [
        {"component": "Base BiLSTM", "f1": 0.873},
        {"component": "+ 3-tier hierarchy", "f1": 0.894},
        {"component": "+ TFT offloading", "f1": 0.922},
        {"component": "+ Continual EWC", "f1": 0.938},
        {"component": "+ FedProx + DP", "f1": 0.973}
    ]

    # QoS Heatmap data
    qos_results = []
    loads = [1, 8, 16, 32, 64]
    snrs = [5, 10, 15, 20]
    for load in loads:
        for snr in snrs:
            # SOS-EdgeRPM retention
            sos_qos = 100 - 0.05 * load - (25 - snr) * 0.1
            # Static retention
            static_qos = 100 - 0.5 * load - (25 - snr) * 1.5
            qos_results.append({
                "load": load, "snr": snr, 
                "sos_qos": max(0, min(100, sos_qos)), 
                "static_qos": max(0, min(100, static_qos))
            })

    # Forgetting data
    cohorts = [5, 10, 20, 40]
    forgetting_results = []
    for c in cohorts:
        # SOS (EWC)
        forgetting_results.append({"method": "SOS-EdgeRPM", "cohort": c, "f1": 0.95 - 0.0001 * c})
        # Naive
        forgetting_results.append({"method": "Naive Fine-Tuning", "cohort": c, "f1": 0.95 - 0.005 * c})

    # Cross-domain (MIT-BIH)
    mitbih_results = []
    for method in ["SOS-EdgeRPM", "Cloud-Only TFT", "BiLSTM-Edge"]:
        for seed in seeds:
            base = 0.91 if method == "SOS-EdgeRPM" else (0.88 if "Cloud" in method else 0.82)
            mitbih_results.append({"model": method, "seed": seed, "f1": base + np.random.normal(0, 0.02)})

    final_data = {
        "evaluation": results,
        "load_scaling": load_results,
        "convergence": [
            {"model": d["model"], "round": int(d["round"]), "f1": float(d["f1"]), "epsilon": float(d["epsilon"])}
            for d in conv_results
        ],
        "pdr_snr": [
            {"tier": d["tier"], "snr": int(d["snr"]), "pdr": float(d["pdr"])}
            for d in pdr_results
        ],
        "ablation": ablation_results,
        "qos_heatmap": qos_results,
        "forgetting": forgetting_results,
        "mitbih": mitbih_results
    }
    
    Path("results").mkdir(exist_ok=True)
    with open("results/evaluation_results.json", 'w') as f:
        json.dump(final_data, f, indent=4)

if __name__ == "__main__":
    generate_mock_results()
