import torch

def solve_jacobi(A, b, n) -> torch.Tensor:
    """
    Solve Ax = b using the Jacobi iterative method for n iterations.
    A: (m,m) tensor; b: (m,) tensor; n: number of iterations.
    Returns a 1-D tensor of length m, rounded to 4 decimals.
    """
    A = (torch.as_tensor(A, dtype=torch.float))
    b = torch.as_tensor(b, dtype=torch.float)
    # Your implementation here
    x = torch.zeros_like(b, dtype=torch.float)
    d = torch.diagonal(A)
    D = torch.diag(d)
    R = A - D
    for iteration in range(n):
        x = (b - R@x) / d
    return torch.round(x, decimals=4)
