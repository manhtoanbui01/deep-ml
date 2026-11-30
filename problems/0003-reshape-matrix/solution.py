import torch

def reshape_matrix(a, new_shape) -> torch.Tensor:
    """
    Reshape a 2D matrix `a` to shape `new_shape` using PyTorch.
    Inputs can be Python lists, NumPy arrays, or torch Tensors.
    Returns a tensor of shape `new_shape`, or an empty tensor (`torch.tensor([])`)
    if the number of elements does not match.
    """
    # Your implementation here
    a = torch.tensor(a)
    a_numel = a.numel()
    new_shape_numel = 1
    for i in range(len(new_shape)):
        new_shape_numel *= new_shape[i]
    if a_numel != new_shape_numel:
        return torch.tensor([])
    
    return a.reshape(new_shape)
