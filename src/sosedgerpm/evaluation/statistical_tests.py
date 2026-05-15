import numpy as np
from scipy import stats
from typing import Dict, List, Tuple, Any

def cohens_d(x, y):
    """Computes Cohen's d effect size."""
    nx = len(x)
    ny = len(y)
    dof = nx + ny - 2
    return (np.mean(x) - np.mean(y)) / np.sqrt(((nx-1)*np.std(x, ddof=1)**2 + (ny-1)*np.std(y, ddof=1)**2) / dof)

def paired_t_test(scores_novel: List[float], scores_baseline: List[float]) -> Dict[str, Any]:
    """
    Performs paired t-test and computes effect size.
    """
    t_stat, p_val = stats.ttest_rel(scores_novel, scores_baseline)
    d = cohens_d(scores_novel, scores_baseline)
    
    sig = 'ns'
    if p_val < 0.001: sig = '***'
    elif p_val < 0.01: sig = '**'
    elif p_val < 0.05: sig = '*'
    
    return {
        't': float(t_stat),
        'p': float(p_val),
        'd': float(d),
        'sig': sig
    }

def bootstrap_ci(scores: List[float], n_iter: int = 1000, alpha: float = 0.05) -> Tuple[float, float]:
    """
    Computes 95% Bootstrap Confidence Interval.
    """
    if len(scores) < 2:
        return (np.mean(scores), np.mean(scores))
        
    means = []
    for _ in range(n_iter):
        sample = np.random.choice(scores, size=len(scores), replace=True)
        means.append(np.mean(sample))
        
    lower = np.percentile(means, (alpha / 2) * 100)
    upper = np.percentile(means, (1 - alpha / 2) * 100)
    
    return float(lower), float(upper)

def bonferroni_correction(p_values: List[float], n_comparisons: int) -> List[float]:
    """
    Applies Bonferroni correction.
    """
    return [min(1.0, p * n_comparisons) for p in p_values]
