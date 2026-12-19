import torch

def svd_2x2_singular_values(A: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute SVD of a 2x2 matrix using one Jacobi rotation.
    
    Args:
        A: A 2x2 torch tensor
    
    Returns:
        Tuple (U, S, Vt) where A ≈ U @ diag(S) @ Vt
    """
    # Theory
    """
    A = USVt -> AtA = VStSVt = VS^2Vt -> AtAV = VS^2 -> AtA @ Vi = Si^2 Vi
    --> Vi is the eigenvector of AtA, and Si is the sqrt of eigenvalue of AtA
    After have S, V: A = USVt -> AV = US -> AVi = SiUi -> Ui = AVi / Si
    """
    # Your code here
    eigenvalues, eigenvectors = torch.linalg.eigh(A.T@A)
    indices = torch.argsort(eigenvalues, descending=True)
    eigenvalues = eigenvalues[indices]
    V = eigenvectors[:, indices]
    S = eigenvalues ** 0.5
    U = A @ V @ torch.diag(1/eigenvalues**0.5)
    return U, S, V.T
    