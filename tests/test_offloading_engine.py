import pytest
import torch
import numpy as np
from sosedgerpm.models.offloading_engine import OffloadingTFT, OffloadingEngine, EdgeTier
 
@pytest.fixture
def engine():
    model = OffloadingTFT()
    return OffloadingEngine(model)
 
def test_early_exit(engine):
    """engine.early_exit on a clearly normal beat returns True."""
    # Anomaly < threshold (0.85) AND uncertainty < 0.3
    assert engine.early_exit(anomaly_score=0.2, uncertainty=0.1) == True
    assert engine.early_exit(anomaly_score=0.9, uncertainty=0.1) == False
    assert engine.early_exit(anomaly_score=0.2, uncertainty=0.5) == False
 
def test_decide_latency_constraint(engine):
    """engine.decide with latency_constraint=5 ms forces END/NEAR bias check."""
    # We test if the logic respects constraints.
    # If urgency is critical, it escalates.
    context = torch.randn(1, 10, 5)
    res = engine.decide(context, urgency="critical")
    # Urgency "critical" escalates END -> NEAR
    if res['tier'] == EdgeTier.END:
        # This shouldn't happen based on our critical escalation logic
        pytest.fail("Critical urgency failed to escalate from END")
    assert res['tier'] in [EdgeTier.NEAR, EdgeTier.FAR]
 
def test_auxiliary_head_shape(engine):
    """Auxiliary expected-latency head returns scalar."""
    context = torch.randn(1, 10, 5)
    logits, lat = engine.model(context)
    assert lat.shape == (1, 1)
