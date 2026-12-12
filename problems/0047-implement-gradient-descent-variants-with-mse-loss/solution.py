import torch

def gradient_descent(X: torch.Tensor, y: torch.Tensor, weights: torch.Tensor, 
                    learning_rate: float, n_epochs: int, 
                    batch_size: int = 1, method: str = 'batch') -> torch.Tensor:
    """
    Implements three variants of gradient descent: Batch, Stochastic, and Mini-Batch.
    Uses Mean Squared Error (MSE) as the loss function.
    
    Args:
        X: Feature matrix of shape (m, n)
        y: Target values of shape (m,)
        weights: Initial weights of shape (n,)
        learning_rate: Step size for gradient descent
        n_epochs: Number of complete passes through the dataset
        batch_size: Size of batches for mini-batch gradient descent (default: 1)
        method: Type of gradient descent ('batch', 'stochastic', or 'mini_batch')
    
    Returns:
        Optimized weights as a tensor
    """
    # Your implementation here
    if weights is None:
        weights = torch.zeros(X.shape[1])
    for epoch in range(n_epochs):
        if method == "batch":
            w_grad = 2 * (weights@X.T - y) @ X / X.shape[0]
            weights -= w_grad * learning_rate
        elif method == "mini_batch":
            for mini_batch in range(X.shape[0] // batch_size):
                X_mini_batch = X[mini_batch * batch_size: (mini_batch+1)*batch_size]
                y_mini_batch = y[mini_batch * batch_size: (mini_batch+1)*batch_size]
                w_grad = 2 * (weights@X_mini_batch.T - y_mini_batch) @ X_mini_batch / batch_size
                weights -= w_grad * learning_rate
        else:
            for i in range(X.shape[0]):
                X_stochastic, y_stochastic = X[i:i+1], y[i:i+1]
                w_grad = 2 * (weights@X_stochastic.T - y_stochastic) @ X_stochastic
                weights -= w_grad * learning_rate
    return weights




