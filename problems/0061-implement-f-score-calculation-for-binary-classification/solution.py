import torch

def f_score(y_true: torch.Tensor, y_pred: torch.Tensor, beta: float) -> float:
    """
    Calculate F-Score for a binary classification task.

    :param y_true: torch.Tensor of true labels (binary)
    :param y_pred: torch.Tensor of predicted labels (binary)
    :param beta: The weight of precision in the harmonic mean
    :return: F-Score rounded to three decimal places
    """
    tp = (y_pred * y_true).sum()
    tp_fp = y_pred.sum()
    fn = (y_true * (1 - y_pred)).sum()
    P = tp/tp_fp
    R = tp/(tp+fn)
    return ((1+beta**2)*P*R/(beta**2*P+R)).item()