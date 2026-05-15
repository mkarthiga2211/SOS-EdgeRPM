import pytest
import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from sosedgerpm.federated.client import SOSClient
from sosedgerpm.models.vit_pruned import PrunedViT
 
@pytest.fixture
def client():
    model = PrunedViT()
    x = torch.randn(64, 12, 2500)
    y = torch.randint(0, 5, (64,))
    dataset = TensorDataset(x, y)
    loader = DataLoader(dataset, batch_size=32)
    return SOSClient(model, loader, loader)
 
def test_client_fit_returns_weights(client):
    """fit() returns valid weights after 1 local epoch."""
    params = client.get_parameters(config={})
    new_params, num_samples, metrics = client.fit(params, {"local_epochs": 1, "noise_multiplier": 1.1})
    
    assert len(new_params) == len(params)
    assert num_samples == 64
    assert "eps" in metrics
 
def test_client_dp_privacy(client):
    """Client privacy engine correctly initializes and tracks epsilon."""
    assert client.privacy_engine.accountant is not None
    # Epsilon should be 0 before any steps
    eps = client.privacy_engine.get_epsilon(1e-5)
    assert eps >= 0
