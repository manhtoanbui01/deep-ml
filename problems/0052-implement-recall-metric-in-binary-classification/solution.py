import torch

def recall(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    """
    Calculate the recall metric for binary classification.
    
    Args:
        y_true: Tensor of true binary labels (0 or 1)
        y_pred: Tensor of predicted binary labels (0 or 1)
    
    Returns:
        Recall value as a float
    """
    # Your code here
    tp = (y_pred * y_true).sum().item()
    fn = ((1-y_pred) * y_true).sum().item()
    if tp+fn == 0:
        return 0
    return tp/(tp+fn)