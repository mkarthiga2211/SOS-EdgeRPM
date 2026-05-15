import torch
import torch.nn as nn
from typing import Dict, List, Tuple
from sosedgerpm.models.vit_pruned import PrunedTransformerBlock, ECGToImage, PrunedPatchEmbed, print_model_stats
from sosedgerpm.federated.client import SOSClient
 
class FullViT(nn.Module):
    """
    Standard ViT-Base Baseline (B4).
    12 blocks, 12 heads, 768-D embedding, 3072 FFN dim.
    Reference: 'An Image is Worth 16x16 Words' (Dosovitskiy et al. 2020).
    """
    def __init__(self, n_classes: int = 5,
                 embed_dim: int = 768,
                 depth: int = 12,
                 n_heads: int = 12,
                 ffn_dim: int = 3072,
                 dropout: float = 0.1):
        super().__init__()
        self.to_image = ECGToImage()
        # Patch size 1x16, stride 1x16 (no overlap for standard ViT)
        self.patch_embed = nn.Conv2d(1, embed_dim, kernel_size=(1, 16), stride=(1, 16))
        
        # 12 leads * (2500/16) patches = 12 * 156 = 1872 patches + 1 [CLS]
        num_patches = 12 * 156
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
        x = x.flatten(2).transpose(1, 2)
        
        cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        
        for block in self.blocks:
            x = block(x)
            
        x = self.norm(x)
        return self.head(x[:, 0])
 
class FedProxNoPruneClient(SOSClient):
    """
    Baseline B4: Full ViT Client with FedProx.
    mu=0.01, No Differential Privacy.
    """
    def __init__(self, model, train_loader, val_loader):
        super().__init__(
            model=model, 
            train_loader=train_loader, 
            val_loader=val_loader,
            mu=0.01,
            target_epsilon=1e9 # No DP
        )
 
    def fit(self, parameters: List[np.ndarray], config: Dict[str, str]) -> Tuple[List[np.ndarray], int, Dict]:
        config["noise_multiplier"] = 0.0 # Force DP noise to 0
        return super().fit(parameters, config)
 
if __name__ == "__main__":
    model = FullViT()
    print_model_stats(model)
