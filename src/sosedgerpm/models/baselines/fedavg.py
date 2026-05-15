import torch
import flwr as fl
import numpy as np
from typing import Dict, List, Tuple
from sosedgerpm.federated.client import SOSClient
 
class FedAvgClient(SOSClient):
    """
    Baseline B3: Standard FedAvg Client (McMahan 2017).
    No Proximal term (mu=0), No Differential Privacy (noise=0).
    """
    def __init__(self, model, train_loader, val_loader):
        super().__init__(
            model=model, 
            train_loader=train_loader, 
            val_loader=val_loader,
            mu=0.0,             # FedProx term disabled
            target_epsilon=1e9  # Effectively no DP
        )
 
    def fit(self, parameters: List[np.ndarray], config: Dict[str, str]) -> Tuple[List[np.ndarray], int, Dict]:
        # Force DP noise to 0 regardless of server config
        config["noise_multiplier"] = 0.0
        # Call super fit which handles standard FL logic
        return super().fit(parameters, config)
 
def serve_fedavg(num_rounds: int = 100, num_clients: int = 10):
    """
    Starts a vanilla FedAvg server.
    """
    strategy = fl.server.strategy.FedAvg(
        min_fit_clients=num_clients,
        min_available_clients=num_clients,
    )
    fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
    )
 
if __name__ == "__main__":
    serve_fedavg()
