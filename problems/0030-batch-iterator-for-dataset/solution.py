import torch
from torch.utils.data import TensorDataset, DataLoader

def batch_iterator(X, y=None, batch_size=64):
    """
    Batch iterator for a dataset represented as PyTorch tensors.

    Args:
        X: Tensor of shape (n_samples, n_features)
        y: Optional Tensor of shape (n_samples,)
        batch_size: Number of samples per batch

    Returns:
        List of Tensor batches (or [X_batch, y_batch] pairs if y is provided)
    """
    # Hint: Use DataLoader with shuffle=False to preserve sample order.
    output = []
    num_batches = X.shape[0] // batch_size
    for i in range(num_batches):
        batch_X = X[i*batch_size: (i+1)*batch_size]
        if y is None:
            output.append(batch_X)
        else:
            batch_y = y[i*batch_size: (i+1)*batch_size]
            output.append([batch_X, batch_y])
    if X.shape[0] % batch_size != 0:
        batch_X = X[num_batches*batch_size:]
        if y is None:
            output.append(batch_X)
        else:
            batch_y = y[num_batches*batch_size:]
            output.append([batch_X, batch_y])
    return output