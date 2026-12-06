import torch

def feature_scaling(data) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Standardize and Min-Max normalize input data using PyTorch.
    Input: Tensor or convertible of shape (m,n).
    Returns (standardized_data, normalized_data), both rounded to 4 decimals.
    """
    data_t = torch.as_tensor(data, dtype=torch.float)
    # Your implementation here
    mean_data_column, std_data_column = data_t.mean(dim=0, keepdim=True), data_t.std(dim=0, keepdim=True, correction=0)
    min_data_column, max_data_column = data_t.min(dim=0, keepdim=True).values, data_t.max(dim=0, keepdim=True).values

    standardization = (data_t - mean_data_column) / std_data_column
    minmax_normalization = (data_t - min_data_column) / (max_data_column - min_data_column)

    standardization = torch.round(standardization * 10**4) / 10**4
    minmax_normalization = torch.round(minmax_normalization * 10**4) / 10**4

    return standardization, minmax_normalization

