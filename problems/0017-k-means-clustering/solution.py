import torch

def k_means_clustering(points, k, initial_centroids, max_iterations) -> list[tuple[float, ...]]:
    """
    Perform k-means clustering on `points` into `k` clusters.
    points: tensor of shape (n_points, n_features)
    initial_centroids: tensor of shape (k, n_features)
    max_iterations: maximum number of iterations
    Returns a list of k centroids as tuples, rounded to 4 decimals.
    """
    # Convert to tensors
    points_t = torch.as_tensor(points, dtype=torch.float)  # (n_points, n_features) 
    centroids = torch.as_tensor(initial_centroids, dtype=torch.float)  # (k, n_features)
    # Your implementation here
    for iteration in range(max_iterations):
        diff = points_t.unsqueeze(1) - centroids.unsqueeze(0)  # (n_points, 1, n_features) - (1, k, n_features) = (n_points, k, n_features)
        distance = (diff * diff).sum(dim=2).sqrt()
        corres_groups = distance.min(dim=1).indices  # (n_points)
        for i in range(centroids.shape[0]):
            if i in corres_groups:
                points_cluster_i = torch.where(corres_groups == i)[0]
                centroids[i] = points_t[points_cluster_i].mean(dim=0)
    return centroids.tolist()




