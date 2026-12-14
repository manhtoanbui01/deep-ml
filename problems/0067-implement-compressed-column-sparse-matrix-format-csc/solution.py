import torch

def compressed_col_sparse_matrix(dense_matrix: torch.Tensor):
    """
    Convert a dense matrix tensor into its Compressed Column Sparse (CSC) representation
    using PyTorch's built-in sparse CSC tensor support.

    :param dense_matrix: 2D torch.Tensor representing the dense matrix
    :return: Tuple of (values, row_indices, col_pointer) as torch.Tensors
    """
    vals = []
    row_indices = []
    column_pointer = [0,]
    num_non_zero = 0
    for j in range(dense_matrix.shape[1]):
        for i in range(dense_matrix.shape[0]):
            val = dense_matrix[i][j]
            if val != 0:
                vals.append(val)
                row_indices.append(i)
                num_non_zero += 1
        column_pointer.append(num_non_zero)
    return (torch.as_tensor(vals), torch.as_tensor(row_indices), torch.as_tensor(column_pointer))

