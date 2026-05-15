import numpy as np
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, roc_auc_score, confusion_matrix
from typing import Dict, Any, List

def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray = None) -> Dict[str, float]:
    """
    Computes standard classification metrics.
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'f1_macro': f1_score(y_true, y_pred, average='macro'),
        'f1_weighted': f1_score(y_true, y_pred, average='weighted'),
        'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0),
        'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0)
    }
    
    if y_prob is not None:
        try:
            metrics['auc_roc'] = roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro')
        except ValueError:
            metrics['auc_roc'] = 0.0
            
    # Confusion matrix
    metrics['conf_matrix'] = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3, 4]).tolist()
    
    return metrics

def compute_latency_metrics(latencies: List[float]) -> Dict[str, float]:
    """
    Computes latency statistics.
    """
    if not latencies:
        return {}
        
    lats = np.array(latencies)
    return {
        'latency_mean': np.mean(lats),
        'latency_std': np.std(lats),
        'latency_p50': np.percentile(lats, 50),
        'latency_p95': np.percentile(lats, 95),
        'latency_p99': np.percentile(lats, 99)
    }

def compute_offloading_metrics(n_total: int, n_offloaded: int) -> Dict[str, float]:
    """
    Computes offloading efficiency.
    """
    return {
        'tx_reduction': 1.0 - (n_offloaded / n_total) if n_total > 0 else 0.0,
        'offloading_rate': n_offloaded / n_total if n_total > 0 else 0.0
    }

def compute_cl_metrics(accuracies_over_time: List[float]) -> Dict[str, float]:
    """
    Computes Continual Learning metrics: Forgetting Measure and Backward Transfer.
    """
    if len(accuracies_over_time) < 2:
        return {'forgetting_measure': 0.0, 'bwt': 0.0}
        
    # Forgetting: max drop from peak performance
    peak = np.max(accuracies_over_time[:-1])
    forgetting = peak - accuracies_over_time[-1]
    
    # BWT: average change after learning new tasks
    # Simplified for session-based enrollment
    bwt = accuracies_over_time[-1] - accuracies_over_time[0]
    
    return {
        'forgetting_measure': max(0.0, forgetting),
        'bwt': bwt
    }

def get_model_complexity(model, input_size=(1, 12, 2500)):
    """
    Computes FLOPs and Parameter count.
    """
    from fvcore.nn import FlopCountAnalysis, parameter_count
    import torch
    
    device = next(model.parameters()).device
    inputs = torch.randn(input_size).to(device)
    
    flops = FlopCountAnalysis(model, inputs).total()
    params = parameter_count(model)['']
    
    return {
        'flops_m': flops / 1e6,
        'params_m': params / 1e6,
        'size_mb': params * 4 / (1024 * 1024) # Assuming float32
    }
