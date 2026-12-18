import torch
import torch.nn.functional as F

def transformer_block(x: torch.Tensor, W1: torch.Tensor, b1: torch.Tensor, W2: torch.Tensor, b2: torch.Tensor, gamma1: torch.Tensor, beta1: torch.Tensor, gamma2: torch.Tensor, beta2: torch.Tensor, mode: str, eps: float = 1e-5) -> torch.Tensor:
    """
    Apply a transformer block with two sublayers using either pre-norm or post-norm.

    Args:
        x: Input tensor of shape (seq_len, d_model)
        W1, b1: Weights and bias for first sublayer
        W2, b2: Weights and bias for second sublayer
        gamma1, beta1: LayerNorm scale and shift params for first normalization
        gamma2, beta2: LayerNorm scale and shift params for second normalization
        mode: 'pre_norm' or 'post_norm'
        eps: Epsilon for numerical stability

    Returns:
        Output tensor of shape (seq_len, d_model)
    """
    if mode == "pre_norm":
        mean_x = x.mean(dim=1, keepdim=True)
        var_x = x.var(dim=1, unbiased=False, keepdim=True)
        layer_norm_1 = gamma1 * (x - mean_x) / (var_x + eps) ** 0.5 + beta1
        h = x + (layer_norm_1 @ W1 + b1)
        mean_h = h.mean(dim=1, keepdim=True) 
        var_h = h.var(dim=1, unbiased=False, keepdim=True)
        layer_norm_2 = gamma2 * (h-mean_h) / (var_h+eps) ** 0.5 + beta2
        y = h + (layer_norm_2 @ W2 + b2)
    elif mode == "post_norm":
        x = x + x @ W1 + b1
        mean_x = x.mean(dim=1, keepdim=True)
        var_x = x.var(dim=1, unbiased=False, keepdim=True)
        h = gamma1 * (x - mean_x) / (var_x + eps) ** 0.5 + beta1
        h = h + h @ W2 + b2
        mean_h = h.mean(dim=1, keepdim=True) 
        var_h = h.var(dim=1, unbiased=False, keepdim=True)
        y = gamma2 * (h-mean_h) / (var_h+eps) ** 0.5 + beta2
    else:
        raise ValueError("mode must be pre_norm or post_norm")
    return y