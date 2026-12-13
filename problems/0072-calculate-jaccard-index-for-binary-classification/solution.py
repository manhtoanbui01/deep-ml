import torch

def jaccard_index(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    """
    Calculate the Jaccard Index for binary classification.

    Args:
        y_true: Binary tensor of true labels.
        y_pred: Binary tensor of predicted labels.

    Returns:
        Jaccard Index as a float rounded to 3 decimal places.
    """
    # Write your code here
    return torch.round((y_true & y_pred).sum() / (y_true | y_pred).sum(), decimals=3).item()
