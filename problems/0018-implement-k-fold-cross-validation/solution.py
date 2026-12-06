import numpy as np
from typing import List, Tuple

def k_fold_cross_validation(n_samples: int, k: int = 5, shuffle: bool = True) -> List[Tuple[List[int], List[int]]]:
    """
    Return train/test index splits for k-fold cross-validation.
    
    Args:
        n_samples: Total number of samples in the dataset
        k: Number of folds
        shuffle: Whether to shuffle indices before splitting
    
    Returns:
        List of (train_indices, test_indices) tuples, where each is a list of ints
    """
    # Your implementation here
    remainder = n_samples % k
    num_elements_each_fold = [n_samples // k for _ in range(k)]
    num_elements_each_fold[: remainder] = [x+1 for x in num_elements_each_fold[: remainder]]
    output = []
    total_indices = [i for i in range(n_samples)]
    if shuffle:
        total_indices = np.random.permutation(total_indices).tolist()
    curr_index = 0
    for fold in range(k):
        test_indices = total_indices[curr_index: curr_index + num_elements_each_fold[fold]]
        curr_index += num_elements_each_fold[fold]
        train_indices = [train_index for train_index in total_indices if train_index not in test_indices]
        output.append((train_indices, test_indices))
    return output

    
    
