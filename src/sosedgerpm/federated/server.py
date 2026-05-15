import flwr as fl
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from flwr.common import (
    FitRes,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.client_proxy import ClientProxy
from loguru import logger
 
class AdaptiveFedProxStrategy(fl.server.strategy.FedProx):
    """
    Adaptive FedProx Strategy with Differential Privacy noise control.
    """
    def __init__(self, 
                 *args, 
                 initial_noise: float = 1.1,
                 reduction_factor: float = 0.9,
                 plateau_window: int = 3,
                 plateau_threshold: float = 0.001,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.current_noise = initial_noise
        self.reduction_factor = reduction_factor
        self.plateau_window = plateau_window
        self.plateau_threshold = plateau_threshold
        self.history_f1 = []
 
    def configure_fit(self, server_round: int, parameters: Parameters, client_manager: fl.server.client_manager.ClientManager):
        config = {
            "noise_multiplier": self.current_noise,
            "local_epochs": 2
        }
        fit_ins = fl.common.FitIns(parameters, config)
        clients = client_manager.sample(num_clients=self.min_fit_clients, min_num_clients=self.min_fit_clients)
        return [(client, fit_ins) for client in clients]
 
    def aggregate_fit(self, server_round: int, results: List[Tuple[ClientProxy, FitRes]], failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]]):
        # 1. Aggregate using standard FedProx weighting
        aggregated_parameters, metrics = super().aggregate_fit(server_round, results, failures)
        
        if aggregated_parameters is not None:
            # 2. Check for plateau to adapt noise
            # (In a real scenario, we'd extract the actual F1 from metrics or global evaluation)
            current_f1 = metrics.get("f1", 0.0) if metrics else 0.0
            self.history_f1.append(current_f1)
            
            if len(self.history_f1) >= self.plateau_window:
                recent = self.history_f1[-self.plateau_window:]
                delta = max(recent) - min(recent)
                if delta < self.plateau_threshold:
                    self.current_noise *= self.reduction_factor
                    logger.info(f"F1 plateau detected. Reducing noise to {self.current_noise:.4f}")
                    
        return aggregated_parameters, metrics
 
def serve(num_rounds: int = 100, num_clients: int = 10):
    strategy = AdaptiveFedProxStrategy(
        proximal_mu=0.01,
        min_fit_clients=num_clients,
        min_available_clients=num_clients,
        initial_noise=1.1
    )
    fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
    )
