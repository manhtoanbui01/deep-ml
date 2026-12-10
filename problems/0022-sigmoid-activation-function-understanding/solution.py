import torch

def sigmoid(z: float) -> float:
    """
    Compute the sigmoid activation function.
    Input:
      - z: float or torch scalar tensor
    Returns:
      - sigmoid(z) as Python float rounded to 4 decimals.
    """
    # Your implementation here
    z = torch.as_tensor(z)
    sigmoid = (1 / (1 + torch.exp(-z))).item()
    return round(sigmoid, 4)
