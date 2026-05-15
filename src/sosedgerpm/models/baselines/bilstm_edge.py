import torch
import torch.nn as nn
import torch.nn.functional as F
 
class AttentionPool(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)
 
    def forward(self, x):
        # x: (B, T, H)
        weights = F.softmax(self.attn(x), dim=1) # (B, T, 1)
        return torch.sum(x * weights, dim=1)
 
class BiLSTMEdge(nn.Module):
    """
    Baseline B5: BiLSTM sequence model for ECG.
    Demonstrates transformer superiority over recurrent architectures.
    """
    def __init__(self, in_channels: int = 12, n_classes: int = 5):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(4)
        )
        
        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2
        )
        
        self.pool = AttentionPool(256) # 128 * 2 for bidirectional
        self.classifier = nn.Linear(256, n_classes)
 
    def forward(self, x):
        # x: (B, 12, 2500)
        h = self.conv(x) # (B, 64, 625)
        h = h.transpose(1, 2) # (B, 625, 64)
        
        h_lstm, _ = self.lstm(h) # (B, 625, 256)
        
        pooled = self.pool(h_lstm)
        logits = self.classifier(pooled)
        
        return {'logits': logits}
 
if __name__ == "__main__":
    model = BiLSTMEdge()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"BiLSTM Parameter Count: {total_params / 1e6:.2f} M")
    x = torch.randn(1, 12, 2500)
    out = model(x)
    print(f"Output shape: {out['logits'].shape}")
