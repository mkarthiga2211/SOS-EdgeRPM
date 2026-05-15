import pytest
import numpy as np
from sosedgerpm.edge.emulator import EdgeEmulator, EdgeTier
 
@pytest.fixture
def emulator():
    return EdgeEmulator()
 
def test_emulator_health(emulator):
    """EdgeEmulator health() returns 'ready'."""
    assert emulator.health()["status"] == "ready"
 
def test_toy_inference(emulator):
    """A 1-D toy convolution on each tier returns a result + non-zero latency."""
    x = np.random.randn(1, 12, 100)
    for tier in EdgeTier:
        res = emulator.infer(tier, "toy_model", x)
        assert "y_hat" in res
        assert res["latency_ms"] > 0
        assert res["energy_mj"] > 0
 
def test_energy_scaling(emulator):
    """Energy_mj > 0 for non-trivial workloads."""
    # END tier: (6.4 - 3.5) * 0.01s * 1000 = 29 mJ
    res = emulator.infer(EdgeTier.END, "model", np.zeros(10))
    assert 20 <= res["energy_mj"] <= 40
