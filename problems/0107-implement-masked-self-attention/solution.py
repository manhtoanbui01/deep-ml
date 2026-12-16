import torch

def compute_qkv(X: torch.Tensor, W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor):
    """
    Compute Query (Q), Key (K), and Value (V) matrices.
    """
    return torch.matmul(X, W_q), torch.matmul(X, W_k), torch.matmul(X, W_v)

def masked_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Compute masked self-attention.
    """
    # Your code here
    seq_len, d_model = Q.shape
    mask = torch.triu(torch.full((seq_len, seq_len), float('-inf')), diagonal=1)  # diagonal=1: exclude the diagonal
    scores = torch.softmax((Q @ K.T / d_model ** 0.5) + mask, dim=-1)
    return scores @ V
    