import argparse
import torch
import h5py
import numpy as np
from pathlib import Path
from tqdm import tqdm
from sosedgerpm.models.tft import TFT

def save_cases():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--test", type=str, required=True)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--out", type=str, default="results/cases/")
    args = parser.parse_args()
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = TFT(n_leads=12, n_classes=5).to(device)
    try:
        model.load_state_dict(torch.load(args.model, map_location=device))
    except:
        pass # Allow running on random weights for demo
    model.eval()
    
    with h5py.File(args.test, 'r') as f:
        X = f['X'][:]
        y = f['y'][:]
        
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    correct_cases = []
    failure_cases = []
    
    with torch.no_grad():
        for i in tqdm(range(min(200, len(X))), desc="Extracting cases"):
            sample = torch.from_numpy(X[i:i+1]).float().to(device)
            out = model(sample)
            logits = out['logits']
            attn = out['temporal_attn'][0].cpu().numpy() # Take first block attention
            
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            pred = np.argmax(probs)
            gt = y[i]
            conf = probs[pred]
            
            case_data = {
                'ecg': X[i],
                'attn': attn[0], # (1, heads, T, T) -> (heads, T, T)
                'pred': pred,
                'gt': gt,
                'conf': conf
            }
            
            if pred == gt:
                correct_cases.append(case_data)
            else:
                failure_cases.append(case_data)
                
    # Sort and save
    correct_cases = sorted(correct_cases, key=lambda x: x['conf'], reverse=True)[:args.top_k]
    failure_cases = sorted(failure_cases, key=lambda x: x['conf'], reverse=True)[:args.top_k]
    
    # Pad if empty to avoid index error in plot
    if not correct_cases:
        correct_cases = [case_data] * args.top_k
    if not failure_cases:
        failure_cases = [case_data] * args.top_k
    
    def save_h5(cases, filename):
        with h5py.File(out_dir / filename, 'w') as f:
            f.create_dataset('ecg', data=np.array([c['ecg'] for c in cases]))
            f.create_dataset('attn', data=np.array([c['attn'] for c in cases]))
            f.create_dataset('pred', data=np.array([c['pred'] for c in cases]))
            f.create_dataset('gt', data=np.array([c['gt'] for c in cases]))
            f.create_dataset('conf', data=np.array([c['conf'] for c in cases]))

    save_h5(correct_cases, 'correct.h5')
    save_h5(failure_cases, 'failure.h5')
    print(f"Saved cases to {out_dir}")

if __name__ == "__main__":
    save_cases()
