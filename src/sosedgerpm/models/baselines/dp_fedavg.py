import torch
import flwr as fl
import timm
from typing import Dict, List, Tuple
from sosedgerpm.federated.client import SOSClient
 
class DPFedAvgClient(SOSClient):
    """
    Baseline B6: DP-FedAvg (Abadi 2016).
    Uses MobileNetV3-Small and FIXED noise multiplier.
    """
    def __init__(self, model, train_loader, val_loader, noise_multiplier: float = 1.3):
        super().__init__(
            model=model, 
            train_loader=train_loader, 
            val_loader=val_loader,
            mu=0.0,             # No FedProx
            target_epsilon=3.0  # Looser epsilon target
        )
        self.noise_multiplier = noise_multiplier
 
    def fit(self, parameters: List[np.ndarray], config: Dict[str, str]) -> Tuple[List[np.ndarray], int, Dict]:
        # Force FIXED noise regardless of server adaptation
        config["noise_multiplier"] = self.noise_multiplier
        return super().fit(parameters, config)
 
def get_mobilenet_v3():
    """Returns MobileNetV3-Small adapted for 1-channel ECG images."""
    model = timm.create_model('mobilenetv3_small_100', num_classes=5, in_chans=1)
    return model
 
def serve_dp_fedavg(num_rounds: int = 100, num_clients: int = 10):
    """
    Starts a DP-FedAvg server with fixed noise.
    """
    # Standard FedAvg strategy (no adaptation)
    strategy = fl.server.strategy.FedAvg(
        min_fit_clients=num_clients,
        min_available_clients=num_clients,
        on_fit_config_fn=lambda r: {"noise_multiplier": 1.3, "local_epochs": 2}
    )
    fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
    )
 
if __name__ == "__main__":
    serve_dp_fedavg()
