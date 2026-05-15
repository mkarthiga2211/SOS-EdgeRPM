import argparse
import json
import numpy as np
from pathlib import Path

def run_simulation():
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=int, default=20)
    parser.add_argument("--patients", type=int, default=8)
    parser.add_argument("--snr-schedule", type=str)
    parser.add_argument("--out", type=str, default="results/runs/scenario8patients/trace.json")
    args = parser.parse_args()
    
    # Mock simulation trace generation
    # Time slots: 500ms
    slots = int(args.duration / 0.5)
    patients = [f"Patient_{i+1}" for i in range(args.patients)]
    
    trace = []
    
    for s in range(slots):
        time_s = s * 0.5
        for p in patients:
            # Plausible tier assignment logic
            # Baseline: NEAR
            # High SNR -> NEAR, Low SNR -> FAR (offload)
            # High load -> FAR
            snr = 20 - (5 if s > 20 else 0) # Simulated drop
            tier = "NEAR"
            if snr < 10 or (s % 5 == 0 and int(p[-1]) > 5):
                tier = "FAR"
            elif s < 5:
                tier = "END"
                
            trace.append({
                "time": time_s,
                "patient": p,
                "tier": tier,
                "snr": snr,
                "event": "SNR Drop" if s == 21 else None
            })
            
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(trace, f, indent=4)
    print(f"Simulation trace saved to {out_path}")

if __name__ == "__main__":
    run_simulation()
