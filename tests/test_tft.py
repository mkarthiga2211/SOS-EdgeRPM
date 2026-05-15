import pytest
import torch
import time
from sosedgerpm.models.tft import TFT
 
def test_tft_forward_shape():
    """Forward pass: shape sanity for B=4."""
    model = TFT(n_leads=12, seq_len=100, d_model=256)
    x = torch.randn(4, 12, 2500)
    out = model(x)
    
    assert out['logits'].shape == (4, 5)
    assert out['uncertainty'].shape == (4,)
    assert len(out['temporal_attn']) == 3
    assert out['temporal_attn'][0].shape == (4, 100, 100)
 
def test_tft_backward_flow():
    """Backward pass: gradient flows to all parameters."""
    model = TFT()
    x = torch.randn(2, 12, 2500)
    out = model(x)
    loss = out['logits'].sum()
    loss.backward()
    
    for name, param in model.named_parameters():
        assert param.grad is not None, f"No gradient for {name}"
 
def test_tft_parameter_count():
    """Parameter count: 5–9 M (well under 12 M ViT target)."""
    model = TFT()
    total_params = sum(p.numel() for p in model.parameters())
    # 256^2 * ~10-20 modules + Conv paths
    # Expected around 6-8M
    assert 5_000_000 <= total_params <= 9_000_000
    print(f"TFT Parameter Count: {total_params / 1e6:.2f} M")
 
def test_tft_inference_latency():
    """Inference: ≤ 25 ms on RTX 3090 for B=1."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TFT().to(device)
    model.eval()
    x = torch.randn(1, 12, 2500).to(device)
    
    # Warmup
    for _ in range(10):
        _ = model(x)
        
    start = time.time()
    for _ in range(100):
        _ = model(x)
    avg_latency = (time.time() - start) / 100 * 1000
    
    logger_msg = f"Average Latency ({device}): {avg_latency:.2f} ms"
    print(logger_msg)
    
    # On CPU it might be higher, but we target 25ms on GPU
    if device == "cuda":
        assert avg_latency <= 25.0
