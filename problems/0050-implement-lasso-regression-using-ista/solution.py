import torch

def soft_threshold(w: torch.Tensor, threshold: float) -> torch.Tensor:
    """Apply soft-thresholding operator element-wise.
    
    S(w, λ) = sign(w) * max(|w| - λ, 0)
    
    Args:
        w: Input tensor
        threshold: Threshold value λ
    
    Returns:
        Soft-thresholded tensor where:
        - Values with |w| > λ are shrunk toward zero by λ
        - Values with |w| ≤ λ become exactly zero
    """
    # Your code here
    w_sign = torch.sign(w)
    s = w_sign * torch.clamp(w.abs() - threshold, min=0)
    return s

def l1_regularization_gradient_descent(X: torch.Tensor, y: torch.Tensor, alpha: float = 0.1, learning_rate: float = 0.01, max_iter: int = 1000, tol: float = 1e-4) -> tuple:
    """
    Implement Lasso Regression using ISTA (Iterative Shrinkage-Thresholding Algorithm).
    
    ISTA alternates between:
    1. Gradient step on MSE loss: w_temp = w - lr * gradient_mse
    2. Proximal step (soft-thresholding): w_new = soft_threshold(w_temp, lr * alpha)
    
    Args:
        X: Feature matrix tensor of shape (n_samples, n_features)
        y: Target vector tensor of shape (n_samples,)
        alpha: L1 regularization strength
        learning_rate: Step size for gradient descent
        max_iter: Maximum iterations
        tol: Convergence tolerance on weight change
    
    Returns:
        tuple: (weights, bias) as torch.Tensors
    
    Note: The bias term is NOT regularized.
    """
    n_samples, n_features = X.shape
    weights = torch.zeros(n_features, dtype=torch.float32)
    bias = torch.tensor(0.0, dtype=torch.float32)
    
    # Your code here
    for iteration in range(max_iter):
        old_weights = weights.clone()
        w_grad = (X @ weights + bias - y) @ X / n_samples
        bias_grad = (X @ weights + bias - y).mean()
        weights -= learning_rate * w_grad
        bias -= learning_rate * bias_grad
        weights = soft_threshold(weights, learning_rate * alpha)
        weight_change_l2_norm = ((old_weights - weights) ** 2).sum().sqrt().item()
        if weight_change_l2_norm < tol:
            return weights, bias

    return weights, bias
    