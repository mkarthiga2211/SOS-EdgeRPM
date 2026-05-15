import torch
import onnx
import onnxruntime
import numpy as np
from pathlib import Path
from sosedgerpm.models.vit_pruned import PrunedViT
 
def export_onnx(model_path: Path, out_path: Path):
    model = PrunedViT()
    # In a real scenario, load state_dict here
    model.eval()
    
    dummy_input = torch.randn(1, 12, 2500)
    
    torch.onnx.export(
        model, 
        dummy_input, 
        out_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
    )
    
    # Verify parity
    ort_sess = onnxruntime.InferenceSession(str(out_path))
    ort_out = ort_sess.run(None, {'input': dummy_input.numpy()})[0]
    with torch.no_grad():
        torch_out = model(dummy_input).numpy()
    
    np.testing.assert_allclose(torch_out, ort_out, rat=1e-3, atol=1e-3)
    print(f"ONNX export successful and verified at {out_path}")
 
if __name__ == "__main__":
    out_dir = Path("results/models")
    out_dir.mkdir(parents=True, exist_ok=True)
    export_onnx(None, out_dir / "pruned_vit.onnx")
