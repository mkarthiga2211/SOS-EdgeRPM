import argparse
import torch
import flwr as fl
from pathlib import Path
from sosedgerpm.models.vit_pruned import PrunedViT
from sosedgerpm.federated.client import SOSClient
from torch.utils.data import DataLoader, TensorDataset
import h5py
from loguru import logger
 
def train_fed(strategy_name: str, rounds: int, num_clients: int, out_path: Path):
    """
    Spawns Flower simulation for federated training.
    """
    logger.info(f"Starting federated simulation: strategy={strategy_name}, rounds={rounds}")
    
    # Load data
    train_path = Path("data/processed/ptbxl_train.h5")
    with h5py.File(train_path, 'r') as f:
        X_all = torch.from_numpy(f['X'][:]).float()
        y_all = torch.from_numpy(f['y'][:]).long()
        
    # Partition data among clients (simplified)
    client_data = []
    chunk_size = len(X_all) // num_clients
    for i in range(num_clients):
        X_i = X_all[i*chunk_size : (i+1)*chunk_size]
        y_i = y_all[i*chunk_size : (i+1)*chunk_size]
        client_data.append((X_i, y_i))
 
    def client_fn(cid: str) -> SOSClient:
        model = PrunedViT()
        X_i, y_i = client_data[int(cid)]
        train_loader = DataLoader(TensorDataset(X_i, y_i), batch_size=32, shuffle=True)
        # Use same data for val in simulation for simplicity
        return SOSClient(model, train_loader, train_loader)
 
    if strategy_name == "fedavg":
        strategy = fl.server.strategy.FedAvg(min_fit_clients=num_clients, min_available_clients=num_clients)
    elif strategy_name == "fedprox_dp":
        from sosedgerpm.federated.server import AdaptiveFedProxStrategy
        strategy = AdaptiveFedProxStrategy(min_fit_clients=num_clients, min_available_clients=num_clients)
    elif strategy_name == "fedprox_noprune":
        from sosedgerpm.models.baselines.fedprox_noprune import FullViT
        # Override client_fn for full ViT
        def client_fn_full(cid: str):
            model = FullViT()
            X_i, y_i = client_data[int(cid)]
            train_loader = DataLoader(TensorDataset(X_i, y_i), batch_size=32, shuffle=True)
            return SOSClient(model, train_loader, train_loader, target_epsilon=1e9)
        strategy = fl.server.strategy.FedProx(min_fit_clients=num_clients, min_available_clients=num_clients, proximal_mu=0.01)
        client_fn = client_fn_full
    elif strategy_name == "dp_fedavg":
        from sosedgerpm.models.baselines.dp_fedavg import get_mobilenet_v3
        def client_fn_dp(cid: str):
            model = get_mobilenet_v3()
            X_i, y_i = client_data[int(cid)]
            train_loader = DataLoader(TensorDataset(X_i, y_i), batch_size=32, shuffle=True)
            return SOSClient(model, train_loader, train_loader)
        strategy = fl.server.strategy.FedAvg(min_fit_clients=num_clients, min_available_clients=num_clients)
        client_fn = client_fn_dp
 
    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=num_clients,
        config=fl.server.ServerConfig(num_rounds=rounds),
        strategy=strategy,
    )
    
    # Save best (the final one in simulation)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # torch.save(model.state_dict(), out_path) # Need to extract from strategy
    logger.success(f"Federated training complete.")
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", type=str, required=True)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()
    
    train_fed(args.strategy, args.rounds, args.clients, Path(args.out))
