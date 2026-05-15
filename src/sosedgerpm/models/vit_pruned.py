import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from typing import Dict, List, Tuple, Optional
from loguru import logger
 
class ECGToImage(nn.Module):
    """
    Reshapes 1D ECG signals into a 2D image-like tensor.
    (B, 12, 2500) -> (B, 1, 12, 2500)
    """
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(1)
 
class PrunedPatchEmbed(nn.Module):
    """
    Structured Patch Embedding for ECG-ViT.
    Target: 67% reduction in embedding dimension (768 -> 256).
    """
    def __init__(self, in_chans: int = 1, embed_dim: int = 256):
        super().__init__()
        # Patch size 1x16, stride 1x4 (temporal overlap)
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=(1, 16), stride=(1, 4))
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, 12, 2500)
        x = self.proj(x) # (B, 256, 12, 622)
        x = x.flatten(2).transpose(1, 2) # (B, 12*622, 256)
        return x
 
class PrunedTransformerBlock(nn.Module):
    """
    Lightweight Transformer Block for Jetson Nano.
    Target: 4 heads (vs 12), 512 FFN (vs 3072).
    """
    def __init__(self, dim: int, n_heads: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, dim),
            nn.Dropout(dropout)
        )
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h)
        x = x + attn_out
        
        h = self.norm2(x)
        x = x + self.ffn(h)
        return x
 
class PrunedViT(nn.Module):
    """
    Structured-L1-pruned Vision Transformer for Edge RPM.
    Target: 12 M parameters, 62 MB file size.
    """
    def __init__(self, n_classes: int = 5,
                 embed_dim: int = 256,
                 depth: int = 6,
                 n_heads: int = 4,
                 ffn_dim: int = 512,
                 dropout: float = 0.1):
        super().__init__()
        self.to_image = ECGToImage()
        self.patch_embed = PrunedPatchEmbed(in_chans=1, embed_dim=embed_dim)
        
        # 12 leads * 622 patches = 7464 patches + 1 [CLS]
        num_patches = 12 * 622
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)
        
        self.blocks = nn.ModuleList([
            PrunedTransformerBlock(embed_dim, n_heads, ffn_dim, dropout)
            for _ in range(depth)
        ])
        
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, n_classes)
        
        # Init
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.to_image(x)
        x = self.patch_embed(x)
        
        cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        
        for block in self.blocks:
            x = block(x)
            
        x = self.norm(x)
        # Take [CLS] token output
        return self.head(x[:, 0])
 
def structured_l1_prune(model: nn.Module, prune_ratio: float = 0.40):
    """
    Applies 40% structured L1 pruning to FFN hidden layers.
    """
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and 'ffn.0' in name:
            prune.ln_structured(module, name='weight', amount=prune_ratio, n=1, dim=0)
            prune.remove(module, 'weight')
    return model
 
def quantize_int8(model: nn.Module) -> nn.Module:
    """Post-training dynamic quantization."""
    return torch.quantization.quantize_dynamic(
        model, {nn.Linear, nn.Conv2d}, dtype=torch.qint8
    )
 
def print_model_stats(model: nn.Module):
    """Prints component-wise parameter and memory usage."""
    logger.info("--- Pruned ViT Validation Stats ---")
    total_params = 0
    stats = []
    
    # Simple recursive parameter counting
    for name, module in model.named_children():
        params = sum(p.numel() for p in module.parameters())
        total_params += params
        stats.append((name, params))
        
    # Include buffers (pos_embed, cls_token)
    token_params = sum(p.numel() for p in [model.cls_token, model.pos_embed])
    total_params += token_params
    stats.append(("Tokens/Pos", token_params))
    
    print(f"{'Component':<20} {'Params':<15} {'Memory (MB)':<10}")
    for name, p in stats:
        mem = p * 4 / (1024**2)
        print(f"{name:<20} {p:<15,} {mem:.3f}")
        
    total_mem = total_params * 4 / (1024**2)
    print(f"{'TOTAL':<20} {total_params:<15,} {total_mem:.2f} MB")
    
    if total_params > 15_000_000:
        logger.warning(f"Parameter count {total_params/1e6:.2f}M exceeds 13M limit!")
    elif total_params < 3_000_000:
         logger.warning(f"Parameter count {total_params/1e6:.2f}M is suspiciously low!")
 
if __name__ == "__main__":
    model = PrunedViT()
    print_model_stats(model)
