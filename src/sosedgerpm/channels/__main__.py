from . import simulate_all
import argparse
from pathlib import Path
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SOS-EdgeRPM Channel Simulator")
    parser.add_argument("--duration", type=float, default=1200)
    parser.add_argument("--out", type=str, default="data/interim/channel_traces.h5")
    args = parser.parse_args()
    
    simulate_all(Path(args.out), duration_s=args.duration)
