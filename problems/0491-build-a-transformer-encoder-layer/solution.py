import numpy as np
import torch
import torch.nn.functional as F

def transformer_encoder_layer(X: np.ndarray, weights: dict, num_heads: int, eps: float = 1e-5) -> np.ndarray:
    """
    Forward pass of a single Transformer Encoder Layer.

    Args:
        X: Input tensor of shape (batch_size, seq_len, d_model)
        weights: Dictionary containing all weight matrices and normalization parameters
        num_heads: Number of attention heads
        eps: Epsilon for layer normalization

    Returns:
        Output tensor of shape (batch_size, seq_len, d_model)
    """
    # Your code here
    X = torch.as_tensor(X)  # [bz, seq_len, d_model]
    W_q, W_k, W_v, W_o = weights['W_q'], weights['W_k'], weights['W_v'], weights['W_o']  # [d_model, d_model]
    W1, b1, W2, b2 = weights['W1'], weights['b1'], weights['W2'], weights['b2']  # [d_model, d_ff]
    gamma1, beta1, gamma2, beta2 = weights['gamma1'], weights['beta1'], weights['gamma2'], weights['beta2']  # (d_model,)

    ori_X = X.clone()

    # Build multi-head attention
    bz, seq_len, d_model = X.shape
    Q, K, V = X @ W_q, X @ W_k, X @ W_v  # [bz, seq_len, d_model]
    X = X.reshape(bz, seq_len, num_heads, d_model // num_heads).transpose(1,2)  # [bz, num_heads, seq_len, d_head]
    Q = Q.view(bz, seq_len, num_heads, d_model // num_heads).transpose(1,2)  # [bz, num_heads, seq_len, d_head]
    K = K.view(bz, seq_len, num_heads, d_model // num_heads).transpose(1,2)  # [bz, num_heads, seq_len, d_head]
    V = V.view(bz, seq_len, num_heads, d_model // num_heads).transpose(1,2)  # [bz, num_heads, seq_len, d_head]
    attn_scores = torch.softmax((Q @ K.transpose(-2,-1)) / (Q.shape[-1]), dim=-1)  # [bz, num_heads, seq_len, seq_len]
    attn_output = attn_scores @ V  # [bz, num_heads, seq_len, d_head]
    attn_output = attn_output.transpose(1,2).reshape(bz, seq_len, d_model) @ W_o + ori_X  # [bz, seq_len, d_model]

    mean = attn_output.mean(dim=-1, keepdim=True)
    var = attn_output.var(dim=-1, keepdim=True, unbiased=False)

    attn_output_norm = (attn_output - mean) / (var + eps) ** 0.5 * gamma1 + beta1 # [bz, seq_len, d_model]

    attn_output_norm_ori = attn_output_norm.clone()
    linear_1 = F.relu(attn_output_norm @ W1 + b1)
    linear_2 = linear_1 @ W2 + b2
    linear_2 = linear_2 + attn_output_norm_ori

    mean = linear_2.mean(dim=-1, keepdim=True)
    var = linear_2.var(dim=-1, keepdim=True, unbiased=False)

    linear_2_norm = (linear_2 - mean) / (var + eps) ** 0.5 * gamma2 + beta2 # [bz, seq_len, d_model]
    return linear_2_norm.detach().cpu().numpy()











    

