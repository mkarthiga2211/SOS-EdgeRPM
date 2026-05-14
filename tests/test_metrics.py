import numpy as np
from sosedgerpm.evaluation.metrics import calculate_metrics
 
def test_calculate_metrics():
    y_true = [0, 1, 0, 1]
    y_pred = [0, 1, 0, 0]
    y_prob = np.array([[0.8, 0.2], [0.1, 0.9], [0.7, 0.3], [0.6, 0.4]])
    metrics = calculate_metrics(y_true, y_pred, y_prob)
    assert "f1_macro" in metrics
    assert "auc" in metrics
