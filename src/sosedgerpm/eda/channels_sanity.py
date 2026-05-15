import argparse
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sosedgerpm.utils.viz import set_ieee_style
 
def plot_latency_cdf(traces: dict, out_dir: Path):
    plt.figure(figsize=(7, 5))
    colors = {'nr5g': 'crimson', 'wifi6': 'teal', 'lora': 'darkorange'}
    
    for name, data in traces.items():
        # Flatten all latency values across traces for this channel
        latencies = np.sort(data['latency'])
        cdf = np.arange(1, len(latencies) + 1) / len(latencies)
        plt.plot(latencies, cdf, label=name.upper(), color=colors.get(name, 'black'), lw=2)
        
    plt.title("Latency Cumulative Distribution Function (CDF)")
    plt.xlabel("One-way Latency (ms)")
    plt.ylabel("Probability")
    plt.xscale('log') # LoRa and 5G have vastly different scales
    plt.legend()
    plt.grid(True, alpha=0.3, which='both')
    sns.despine()
    
    for ext in ['pdf', 'png']:
        plt.savefig(out_dir / f"eda_latency_cdf.{ext}", dpi=300, bbox_inches='tight')
    plt.close()
 
def plot_pdr_snr(pdr_snr_data: list, out_dir: Path):
    df = pd.DataFrame(pdr_snr_data)
    plt.figure(figsize=(7, 5))
    sns.lineplot(data=df, x='SNR', y='PDR', hue='Channel', marker='o', palette='viridis')
    plt.title("Packet Delivery Ratio (PDR) vs SNR")
    plt.xlabel("SNR (dB)")
    plt.ylabel("PDR (0-1)")
    plt.ylim(-0.05, 1.05)
    plt.grid(True, alpha=0.3)
    sns.despine()
    
    for ext in ['pdf', 'png']:
        plt.savefig(out_dir / f"eda_pdr_vs_snr.{ext}", dpi=300, bbox_inches='tight')
    plt.close()
 
def plot_jitter_hist(traces: dict, out_dir: Path):
    plt.figure(figsize=(7, 5))
    for name, data in traces.items():
        sns.kdeplot(data['jitter'], label=name.upper(), fill=True, alpha=0.3)
        
    plt.title("Jitter Distribution per Channel")
    plt.xlabel("Jitter (ms)")
    plt.ylabel("Density")
    plt.legend()
    sns.despine()
    
    for ext in ['pdf', 'png']:
        plt.savefig(out_dir / f"eda_jitter_hist.{ext}", dpi=300, bbox_inches='tight')
    plt.close()
 
def plot_channel_timeseries(traces_ts: dict, out_dir: Path):
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    colors = {'nr5g': 'crimson', 'wifi6': 'teal', 'lora': 'darkorange'}
    
    for i, (name, data) in enumerate(traces_ts.items()):
        t = data['t']
        lat = data['latency']
        # Filter for first 10s
        mask = t <= 10.0
        axes[i].plot(t[mask], lat[mask], color=colors.get(name, 'black'), lw=1)
        axes[i].set_ylabel(f"{name.upper()}\nLat (ms)")
        axes[i].grid(True, alpha=0.2)
        sns.despine(ax=axes[i])
        
    axes[2].set_xlabel("Time (s)")
    plt.suptitle("10-Second Connectivity Trace Snippet")
    plt.tight_layout()
    
    for ext in ['pdf', 'png']:
        plt.savefig(out_dir / f"eda_channel_timeseries.{ext}", dpi=300, bbox_inches='tight')
    plt.close()
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()
    
    set_ieee_style()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    channel_agg = {} # For CDF/Jitter
    pdr_snr_list = []
    timeseries = {}
    
    with h5py.File(args.traces, 'r') as f:
        for ch in ['nr5g', 'wifi6', 'lora']:
            if ch not in f: continue
            
            group = f[ch]
            # In Phase 1.4, we saved multiple traces if seeds were used.
            # Assuming multiple traces per group
            all_lats = []
            all_jitters = []
            
            # If the group has subgroups (seeds), iterate.
            # Otherwise, just read the datasets directly if it's a single trace.
            if 'latency_ms' in group:
                all_lats.extend(group['latency_ms'][:])
                all_jitters.extend(group['jitter_ms'][:])
                pdr_snr_list.append({
                    'Channel': ch.upper(),
                    'SNR': group.attrs.get('snr_db', 0.0) if 'snr_db' not in group else group['snr_db'][()],
                    'PDR': np.mean(group['pdr'][:])
                })
                timeseries[ch] = {'t': group['t'][:], 'latency': group['latency_ms'][:]}
            else:
                # Iterate through subgroups (seeds)
                for seed_key in group.keys():
                    sub = group[seed_key]
                    all_lats.extend(sub['latency_ms'][:])
                    all_jitters.extend(sub['jitter_ms'][:])
                    # Read from attrs
                    snr_val = sub.attrs.get('snr_db', 0.0)
                    pdr_snr_list.append({
                        'Channel': ch.upper(),
                        'SNR': snr_val,
                        'PDR': np.mean(sub['pdr'][:])
                    })
                    if ch not in timeseries:
                        timeseries[ch] = {'t': sub['t'][:], 'latency': sub['latency_ms'][:]}
            
            channel_agg[ch] = {'latency': np.array(all_lats), 'jitter': np.array(all_jitters)}
            
    plot_latency_cdf(channel_agg, out_dir)
    plot_pdr_snr(pdr_snr_list, out_dir)
    plot_jitter_hist(channel_agg, out_dir)
    plot_channel_timeseries(timeseries, out_dir)
    
    print(f"Channel sanity EDA saved to {out_dir}")
