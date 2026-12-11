import torch

def compressed_row_sparse_matrix(dense_matrix) -> tuple:
    """
    Convert a dense matrix to its Compressed Row Sparse (CSR) representation
    using PyTorch's built-in sparse CSR tensor support.

    :param dense_matrix: 2D list representing a dense matrix
    :return: A tuple containing (values tensor, column indices tensor, row pointer tensor)
    """
    vals = []
    col_idx = []
    row_ptr = [0,]
    cum_num = 0
    shape = [len(dense_matrix), len(dense_matrix[0])]
    for i in range(shape[0]):
        for j in range(shape[1]):
            if dense_matrix[i][j] != 0:
                vals.append(dense_matrix[i][j])
                col_idx.append(j)
                cum_num += 1
        row_ptr.append(cum_num)
    return torch.as_tensor(vals), torch.as_tensor(col_idx), torch.as_tensor(row_ptr)
