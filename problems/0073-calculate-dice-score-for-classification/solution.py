import torch

def dice_score(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    """
    Calculate the Dice Score (Sørensen-Dice coefficient) for binary classification.

    Args:
        y_true: Binary tensor of true labels.
        y_pred: Binary tensor of predicted labels.

    Returns:
        Dice Score as a float rounded to 3 decimal places.
    """
    # Write your code here
    if y_pred.sum() + y_true.sum() == 0:
        return 0.0
    res = (2 * (y_pred * y_true).sum() / (y_pred.sum() + y_true.sum())).item()
    return round(res, 3)