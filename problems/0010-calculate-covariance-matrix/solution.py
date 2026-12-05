import torch

def calculate_covariance_matrix(vectors) -> torch.Tensor:
    """
    Calculate the covariance matrix for given feature vectors using PyTorch.
    Input: 2D array-like of shape (n_features, n_observations).
    Returns a tensor of shape (n_features, n_features).
    """
    v_t = torch.as_tensor(vectors, dtype=torch.float)
    # Your implementation here
    # return torch.cov(v_t)
    mean = v_t.mean(dim=1).reshape(-1, 1)
    num_samples = v_t.shape[1]
    cov_v = 0
    for i in range(num_samples):
        x = v_t[:, i].reshape(-1, 1)
        cov_v += (x - mean) @ (x - mean).T
    return cov_v / (num_samples - 1)

    




