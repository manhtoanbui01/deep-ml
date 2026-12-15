import torch

def pca(data, k) -> torch.Tensor:
    """
    Perform PCA on `data`, returning the top `k` principal components as a tensor.
    Input: Tensor or convertible of shape (n_samples, n_features).
    Returns: a torch.Tensor of shape (n_features, k), with floats rounded to 4 decimals.
    Note: If an eigenvector's first non-zero value is negative, flip its sign.
    """
    # Your implementation here
    data = torch.as_tensor(data)
    n_samples, n_features = data.shape
    mean = data.mean(dim=0)
    std = data.std(dim=0)
    x_c = (data - mean) / std
    cov = (x_c.T @ x_c) / (n_samples - 1)

    eigenvalues, eigenvectors = torch.linalg.eigh(cov)
    indices = torch.argsort(eigenvalues, descending=True)[:k]

    eigenvectors = eigenvectors[:, indices]
    for column in range(eigenvectors.shape[1]):
        for row in range(eigenvectors.shape[0]):
            if eigenvectors[row][column].abs() > 1e-10:
                if eigenvectors[row][column] < 0:
                    eigenvectors[:, column] *= -1
                break
    return eigenvectors


