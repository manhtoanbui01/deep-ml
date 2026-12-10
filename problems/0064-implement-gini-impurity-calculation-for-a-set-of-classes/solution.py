import torch

def gini_impurity(y: torch.Tensor) -> float:
    """
    Calculate Gini Impurity for a tensor of class labels.

    :param y: 1D Tensor of class labels (integer type)
    :return: Gini Impurity rounded to three decimal places
    """
    num_classes = y.max().item() + 1
    gini = 1
    for class_ in range(num_classes):
        p_i = ((y == class_).sum() / y.shape[0]).item()
        gini -= p_i ** 2
    return round(gini, 3)