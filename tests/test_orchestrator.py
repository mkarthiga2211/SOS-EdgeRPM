import pytest
import torch
import time
from sosedgerpm.models.orchestrator import Orchestrator, TransformerScheduler, EWCRegulariser, QoSContract
 
@pytest.fixture
def orchestrator():
    scheduler = TransformerScheduler()
    ewc = EWCRegulariser(lambd=5000)
    # Mock model
    model = torch.nn.Linear(10, 5)
    return Orchestrator(scheduler, ewc, model)
 
def test_reschedule_allocation_sum(orchestrator):
    """Allocation matrix rows sum to 1 ± 1e-4 each."""
    # Register 10 sessions
    for i in range(10):
        contract = QoSContract(max_latency_ms=20, min_accuracy=0.95, priority_class=1)
        orchestrator.register(f"patient_{i}", contract)
        
    resources = {"bw_5g": 100.0}
    allocation = orchestrator.reschedule(resources)
    
    assert allocation.shape == (10, 3)
    row_sums = allocation.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-4)
 
def test_orchestrator_latency(orchestrator):
    """reschedule for 64 sessions: latency < 5 ms."""
    for i in range(64):
        contract = QoSContract(max_latency_ms=20, min_accuracy=0.95, priority_class=1)
        orchestrator.register(f"patient_{i}", contract)
        
    resources = {"bw_5g": 100.0}
    
    # Warmup
    _ = orchestrator.reschedule(resources)
    
    start = time.time()
    for _ in range(100):
        _ = orchestrator.reschedule(resources)
    avg_latency = (time.time() - start) / 100 * 1000
    
    print(f"Average Reschedule Latency: {avg_latency:.2f} ms")
    assert avg_latency < 5.0
 
def test_ewc_penalty_non_zero(orchestrator):
    """EWC penalty is non-zero after consolidation."""
    # Mock parameters and fisher
    model = orchestrator.tft_model
    orchestrator.ewc.params = {name: p.data.clone() + 0.1 for name, p in model.named_parameters()}
    orchestrator.ewc.fisher = {name: torch.ones_like(p) for name, p in model.named_parameters()}
    
    penalty = orchestrator.ewc.penalty(model)
    assert penalty > 0
