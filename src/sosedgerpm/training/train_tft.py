import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import h5py
import yaml
import wandb
import pandas as pd
import time
from pathlib import Path
from loguru import logger
from sosedgerpm.models.tft import TFT
from sosedgerpm.utils.seed import seed_everything
from tqdm import tqdm
 
def train_tft(config_path: Path, runner_type: str, out_path: Path, seed: int = 42, use_wandb: bool = True):
    seed_everything(seed)
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if use_wandb:
        wandb.init(project="sos-edgerpm", tags=["phase2", runner_type], config=config)
    
    # Load Processed Data
    train_path = Path("data/processed/ptbxl_train.h5")
    val_path = Path("data/processed/ptbxl_val.h5")
    
    def load_data(path):
        with h5py.File(path, 'r') as f:
            return torch.from_numpy(f['X'][:]).float(), torch.from_numpy(f['y'][:]).long()
            
    X_train, y_train = load_data(train_path)
    X_val, y_val = load_data(val_path)
        
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=config['training']['batch_size'], shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=config['training']['batch_size'])
    
    if config['model'].get('type') == 'bilstm':
        from sosedgerpm.models.baselines.bilstm_edge import BiLSTMEdge
        model = BiLSTMEdge().to(device)
    else:
        model = TFT(**config['model']).to(device)
        
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config['training']['lr']), 
                                  weight_decay=float(config['training']['weight_decay']))
    criterion = nn.CrossEntropyLoss(label_smoothing=config['training']['label_smoothing'])
    
    best_f1 = 0.0
    history = []
 
    for epoch in range(config['training']['epochs']):
        model.train()
        total_loss = 0
        for batch_x, batch_y in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            out = model(batch_x)
            loss = criterion(out['logits'], batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        # Validation
        model.eval()
        val_correct = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                out = model(batch_x)
                val_correct += (out['logits'].argmax(1) == batch_y).sum().item()
        
        val_acc = val_correct / len(y_val)
        logger.info(f"Epoch {epoch+1} Loss: {total_loss/len(train_loader):.4f} Val Acc: {val_acc:.4f}")
        
        if use_wandb:
            wandb.log({"train_loss": total_loss/len(train_loader), "val_acc": val_acc, "epoch": epoch+1})
            
        history.append({"epoch": epoch+1, "train_loss": total_loss/len(train_loader), "val_acc": val_acc})
        
        if val_acc > best_f1:
            best_f1 = val_acc
            out_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), out_path)
 
    # Save curves
    run_id = wandb.run.id if use_wandb else f"run_{int(time.time())}"
    log_dir = Path(f"results/logs/{run_id}")
    log_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(log_dir / "curves.csv", index=False)
    
    if use_wandb: wandb.finish()
    logger.success(f"Best model saved to {out_path}")
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--runner", type=str, choices=["edgerpm", "cloud", "single_tier_edge"], default="cloud")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb", type=bool, default=True)
    args = parser.parse_args()
    
    train_tft(Path(args.config), args.runner, Path(args.out))
