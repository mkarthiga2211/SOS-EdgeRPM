import torch
import flwr as fl
import numpy as np
from collections import OrderedDict
from opacus import PrivacyEngine
from torch.utils.data import DataLoader
from typing import Dict, List, Tuple, Optional
from loguru import logger
 
class SOSClient(fl.client.NumPyClient):
    """
    SOS-EdgeRPM Federated Client with FedProx + Differential Privacy.
    """
    def __init__(self, 
                 model: torch.nn.Module, 
                 train_loader: DataLoader, 
                 val_loader: DataLoader,
                 mu: float = 0.01,
                 max_grad_norm: float = 1.0,
                 target_epsilon: float = 1.2,
                 target_delta: float = 1e-5):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.mu = mu
        self.max_grad_norm = max_grad_norm
        self.target_epsilon = target_epsilon
        self.target_delta = target_delta
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        self.privacy_engine = PrivacyEngine()
 
    def get_parameters(self, config: Dict[str, str]) -> List[np.ndarray]:
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]
 
    def set_parameters(self, parameters: List[np.ndarray]):
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        self.model.load_state_dict(state_dict, strict=True)
 
    def fit(self, parameters: List[np.ndarray], config: Dict[str, str]) -> Tuple[List[np.ndarray], int, Dict]:
        self.set_parameters(parameters)
        global_params = [torch.tensor(p).to(self.device) for p in parameters]
        
        # Prepare for DP
        epochs = int(config.get("local_epochs", 1))
        noise_multiplier = float(config.get("noise_multiplier", 1.1))
        
        # Opacus 1.x setup
        self.model.train()
        model, optimizer, train_loader = self.privacy_engine.make_private(
            module=self.model,
            optimizer=self.optimizer,
            data_loader=self.train_loader,
            noise_multiplier=noise_multiplier,
            max_grad_norm=self.max_grad_norm,
        )
        
        for epoch in range(epochs):
            for x, y in train_loader:
                x, y = x.to(self.device), y.to(self.device)
                optimizer.zero_grad()
                output = model(x)
                
                # Standard Cross Entropy
                loss = torch.nn.functional.cross_entropy(output, y)
                
                # FedProx Proximal Term: (mu/2) * ||W - W_global||^2
                prox_term = 0.0
                for local_p, global_p in zip(model.parameters(), global_params):
                    prox_term += (local_p - global_p).pow(2).sum()
                loss += (self.mu / 2) * prox_term
                
                loss.backward()
                optimizer.step()
                
        eps = self.privacy_engine.get_epsilon(self.target_delta)
        logger.info(f"Client fit complete. Epsilon: {eps:.2f}")
        
        return self.get_parameters(config={}), len(self.train_loader.dataset), {"eps": eps}
 
    def evaluate(self, parameters: List[np.ndarray], config: Dict[str, str]) -> Tuple[float, int, Dict]:
        self.set_parameters(parameters)
        self.model.eval()
        loss = 0.0
        correct = 0
        with torch.no_grad():
            for x, y in self.val_loader:
                x, y = x.to(self.device), y.to(self.device)
                output = self.model(x)
                loss += torch.nn.functional.cross_entropy(output, y, reduction="sum").item()
                correct += (output.argmax(1) == y).type(torch.float).sum().item()
        
        accuracy = correct / len(self.val_loader.dataset)
        return loss / len(self.val_loader.dataset), len(self.val_loader.dataset), {"accuracy": accuracy}
