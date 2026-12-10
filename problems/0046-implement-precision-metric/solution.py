import torch

def precision(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    """
    Calculates the precision metric for binary classification.
    
    Precision is defined as the ratio of true positives to the sum of 
    true positives and false positives.
    
    Args:
        y_true: True binary labels (1D tensor)
        y_pred: Predicted binary labels (1D tensor)
    
    Returns:
        Precision value as a scalar tensor
    """
    # Your implementation here
    tp = (y_pred * y_true).sum()
    tp_fp = y_pred.sum()
    if tp_fp == 0:
        return 0
    return tp/tp_fp
