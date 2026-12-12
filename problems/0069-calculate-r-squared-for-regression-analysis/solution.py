import torch

def r_squared(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    """
    Calculate the R-squared (R²) coefficient of determination using PyTorch.

    Args:
        y_true (torch.Tensor): Tensor of true values
        y_pred (torch.Tensor): Tensor of predicted values

    Returns:
        float: R-squared value rounded to 3 decimal places
    """
    mean_true = torch.mean(y_true)
    R_squared = 1 - ((y_true - y_pred) ** 2).sum() / ((y_true - mean_true) ** 2).sum()
    return torch.round(R_squared, decimals=3).item()