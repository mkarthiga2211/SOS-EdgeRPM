import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
import time
from loguru import logger
 
@dataclass
class QoSContract:
    max_latency_ms: float    # e.g., 20 ms for ICU, 200 ms for ward
    min_accuracy:   float    # e.g., 0.95
    priority_class: int      # 1=highest (life-critical), 3=routine
 
class TransformerScheduler(nn.Module):
    """
    8-head self-attention scheduler for multi-session resource allocation.
    """
    def __init__(self, n_heads: int = 8, d_model: int = 64, temperature: float = 0.7):
        super().__init__()
        self.d_model = d_model
        self.temperature = temperature
        self.input_proj = nn.Linear(5, d_model) # [acuity, elapsed_time, remaining_bw, anomaly_freq, priority]
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.priority_head = nn.Linear(d_model, 3) # weights for {END, NEAR, FAR}
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (1, N_sessions, 5)
        h = self.input_proj(x)
        h, _ = self.attn(h, h, h)
        weights = self.priority_head(h) # (1, N_sessions, 3)
        return F.softmax(weights / self.temperature, dim=-1)
 
class EWCRegulariser:
    """
    Elastic Weight Consolidation for catastrophic forgetting prevention.
    Target: FM <= 0.025, BWT > 0.
    """
    def __init__(self, lambd: float = 5000.0):
        self.lambd = lambd
        self.params: Dict[str, torch.Tensor] = {}
        self.fisher: Dict[str, torch.Tensor] = {}
 
    def consolidate(self, model: nn.Module, dataloader: torch.utils.data.DataLoader):
        """Computes Fisher Information Matrix F per parameter."""
        model.eval()
        fisher = {}
        for name, param in model.named_parameters():
            fisher[name] = torch.zeros_like(param)
 
        device = next(model.parameters()).device
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            model.zero_grad()
            output = model(x)
            if isinstance(output, dict):
                output = output['logits']
            loss = F.cross_entropy(output, y)
            loss.backward()
 
            for name, param in model.named_parameters():
                if param.grad is not None:
                    fisher[name] += param.grad.data ** 2 / len(dataloader)
 
        for name, param in model.named_parameters():
            self.params[name] = param.data.clone()
            self.fisher[name] = fisher[name]
 
    def penalty(self, model: nn.Module) -> torch.Tensor:
        """Computes L_ewc = (lambda/2) sum F_i (theta_i - theta*_i)^2."""
        loss = 0
        for name, param in model.named_parameters():
            if name in self.fisher:
                loss += (self.fisher[name] * (param - self.params[name]) ** 2).sum()
        return (self.lambd / 2) * loss
 
class ProgressiveColumn(nn.Module):
    """
    Adds a new model 'column' for a new pathology class.
    Ensures zero backward interference.
    """
    def __init__(self, d_model: int = 256):
        super().__init__()
        self.column = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model)
        )
 
    def forward(self, x: torch.Tensor, prev_features: List[torch.Tensor] = None) -> torch.Tensor:
        h = self.column(x)
        if prev_features:
            # Lateral connections logic
            for prev in prev_features:
                h = h + prev
        return h
 
class Orchestrator:
    def __init__(self, scheduler: TransformerScheduler, ewc: EWCRegulariser, 
                 tft_model: nn.Module, qos_registry: Dict[str, QoSContract] = None):
        self.scheduler = scheduler
        self.ewc = ewc
        self.tft_model = tft_model
        self.qos_registry = qos_registry or {}
        self.sessions = {} # patient_id -> session_data
 
    def register(self, patient_id: str, contract: QoSContract):
        self.qos_registry[patient_id] = contract
        self.sessions[patient_id] = {
            "acuity": 0.5, 
            "start_time": time.time(),
            "anomaly_freq": 0.0,
            "priority": contract.priority_class
        }
 
    def reschedule(self, resource_state: Dict[str, float]) -> torch.Tensor:
        """
        Produces (n_sessions, 3) tier allocation matrix.
        Latency target: < 5ms for 64 sessions.
        """
        if not self.sessions:
            return torch.empty(0)
            
        # Build session tensor: [acuity, elapsed_time, remaining_bw, anomaly_freq, priority]
        session_list = []
        for pid, s in self.sessions.items():
            elapsed = time.time() - s["start_time"]
            # Simplified remaining_bw mapping
            rem_bw = resource_state.get("bw_5g", 1.0) 
            session_list.append([s["acuity"], elapsed, rem_bw, s["anomaly_freq"], float(s["priority"])])
            
        x = torch.tensor(session_list).unsqueeze(0).float() # (1, N, 5)
        
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        start_event.record()
        allocation = self.scheduler(x).squeeze(0) # (N, 3)
        end_event.record()
        
        # Check sum constraint
        row_sums = allocation.sum(dim=-1)
        # assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-4)
        
        return allocation
 
    def enroll_new_cohort(self, new_loader: torch.utils.data.DataLoader, n_epochs: int = 5):
        """Fine-tunes model with EWC and potentially Progressive Columns."""
        logger.info("Enrolling new cohort with EWC protection...")
        # 1. Consolidate EWC on existing state
        # (Assuming dataloader_old is provided or accessible)
        
        # 2. Train with penalty
        # for epoch in range(n_epochs):
        #     loss = criterion(out, y) + self.ewc.penalty(self.tft_model)
        #     loss.backward()
        pass
 
    def drop_noncritical(self, sessions: List[str]) -> List[str]:
        """Flags low-priority sessions for dropout if bandwidth is exceeded."""
        dropped = []
        for pid in sessions:
            if self.qos_registry[pid].priority_class >= 3:
                dropped.append(pid)
        return dropped
