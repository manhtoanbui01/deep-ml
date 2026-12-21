import torch

def sparse_window_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, window_size: int, scale_factor: float = None) -> torch.Tensor:
    """Computes sparse attention with a sliding window mask.
    
    Args:
        Q: Query matrix of shape (seq_len, d_k)
        K: Key matrix of shape (seq_len, d_k)
        V: Value matrix of shape (seq_len, d_v)
        window_size: The radius of the attention window
        scale_factor: Scaling factor for the dot product. If None, uses sqrt(d_k).
    
    Returns:
        Attention output of shape (seq_len, d_v)
    """
    if scale_factor == None:
        scale_factor = Q.shape[1] ** 0.5
    attn_outputs = []
    seq_len = Q.shape[0]
    for i in range(seq_len):
        q = Q[i, :]
        k = K[max(0, i-window_size): min(i+window_size, seq_len-1) + 1, :]
        v = V[max(0, i-window_size): min(i+window_size, seq_len-1) + 1, :]
        attn_output = torch.softmax(q @ k.T / scale_factor, dim=-1) @ v
        attn_outputs.append(attn_output)
    return torch.stack(attn_outputs, dim=0)