import torch

def linear_regression_gradient_descent(X, y, alpha, iterations) -> torch.Tensor:
    """
    Perform linear regression using gradient descent with PyTorch autograd.

    Args:
        X: Feature matrix (m, n) - can be tensor or array-like
        y: Target vector (m,) - can be tensor or array-like  
        alpha: Learning rate
        iterations: Number of gradient descent iterations
    
    Returns:
        Learned weights as a 1D tensor of shape (n,)
    """
    X_t = torch.as_tensor(X, dtype=torch.float32)
    y_t = torch.as_tensor(y, dtype=torch.float32).reshape(-1, 1)
    m, n = X_t.shape
    theta = torch.zeros((n, 1))

    for _ in range(iterations):
        theta_grad = ((theta.T@X_t.T@X_t - y_t.T@X_t)/m).T
        theta -= alpha * theta_grad

    
    # Your code here: use autograd to compute gradients
    # for _ in range(iterations):
    #     # loss = ((X @ theta - y_t) ** 2) / (2 * m)
    #     grad = 1/m * (X_t.T@X_t@theta-X_t.T@y_t)
    #     theta -= alpha * grad


    return theta.flatten()