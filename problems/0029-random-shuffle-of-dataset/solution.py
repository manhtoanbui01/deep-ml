import numpy as np

def shuffle_data(X, y, seed=None):
    # Your code here
    if seed is not None:
        np.random.seed(seed)
    idx = np.random.permutation(len(y))
    return X[idx], y[idx]