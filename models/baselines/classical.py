from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


def _weighted_node_errors(observed: np.ndarray, reconstructed: np.ndarray, feature_weights):
    weights = np.asarray(feature_weights if feature_weights is not None else [1.0, 1.0, 1.0], dtype=np.float32)
    if weights.shape[0] != observed.shape[-1]:
        raise ValueError("Feature weights length must match number of features.")
    diff = (observed - reconstructed) ** 2
    weighted = diff * weights.reshape(1, 1, -1)
    return np.mean(weighted, axis=2)


def _derive_threshold(errors: np.ndarray, multiplier: float = 3.0):
    errors = np.asarray(errors, dtype=np.float32)
    mean = np.mean(errors, axis=0)
    std = np.std(errors, axis=0)
    adjusted_std = np.where(std == 0, 1e-6, std)
    return mean + multiplier * adjusted_std


def run_pca_detection(train_info, test_info, n_components=0.95, feature_weights=None):
    """Train a PCA model on normal data and compute reconstruction errors."""
    feature_weights = feature_weights if feature_weights is not None else [1.0, 1.0, 1.0]
    train_samples = np.asarray(train_info['samples'], dtype=np.float32)
    train_labels = train_info.get('labels')

    if train_labels is not None:
        normal_mask = np.all(train_labels == 0, axis=1)
    else:
        normal_mask = np.ones(train_samples.shape[0], dtype=bool)

    if not np.any(normal_mask):
        normal_mask = np.ones(train_samples.shape[0], dtype=bool)
        print("[PCA] Warning: no clean windows found; using all training samples.")

    normal_samples = train_samples[normal_mask]
    flat_normal = normal_samples.reshape(normal_samples.shape[0], -1)

    pca = PCA(n_components=n_components)
    pca.fit(flat_normal)

    train_flat = train_samples.reshape(train_samples.shape[0], -1)
    train_recon = pca.inverse_transform(pca.transform(train_flat)).reshape(train_samples.shape)
    train_errors = _weighted_node_errors(train_samples, train_recon, feature_weights)
    threshold = _derive_threshold(train_errors)

    test_samples = np.asarray(test_info['samples'], dtype=np.float32)
    test_flat = test_samples.reshape(test_samples.shape[0], -1)
    test_recon = pca.inverse_transform(pca.transform(test_flat)).reshape(test_samples.shape)
    test_errors = _weighted_node_errors(test_samples, test_recon, feature_weights)

    return {
        'model': pca,
        'threshold': threshold,
        'train_errors': train_errors,
        'test_errors': test_errors,
    }


def _compute_tensor_bases(samples: np.ndarray, rank_nodes: int, rank_features: int):
    samples = np.asarray(samples, dtype=np.float32)
    _, num_nodes, num_features = samples.shape
    centered = samples - np.mean(samples, axis=0, keepdims=True)

    mode1 = centered.transpose(1, 0, 2).reshape(num_nodes, -1)
    u_nodes, _, _ = np.linalg.svd(mode1, full_matrices=False)
    rank_nodes = max(1, min(rank_nodes, u_nodes.shape[1]))
    u_nodes = u_nodes[:, :rank_nodes]

    mode2 = centered.transpose(2, 0, 1).reshape(num_features, -1)
    u_features, _, _ = np.linalg.svd(mode2, full_matrices=False)
    rank_features = max(1, min(rank_features, u_features.shape[1]))
    u_features = u_features[:, :rank_features]

    return u_nodes, u_features


def _tensor_reconstruct(blocks: np.ndarray, u_nodes: np.ndarray, u_features: np.ndarray):
    recon = []
    for block in blocks:
        core = u_nodes.T @ block @ u_features
        recon.append(u_nodes @ core @ u_features.T)
    return np.stack(recon, axis=0)


def run_tensor_decomposition_detection(train_info, test_info, rank_nodes=16, rank_features=3, feature_weights=None):
    """Apply a simple Tucker-style tensor decomposition for anomaly detection."""
    feature_weights = feature_weights if feature_weights is not None else [1.0, 1.0, 1.0]
    train_samples = np.asarray(train_info['samples'], dtype=np.float32)
    train_labels = train_info.get('labels')

    if train_labels is not None:
        normal_mask = np.all(train_labels == 0, axis=1)
    else:
        normal_mask = np.ones(train_samples.shape[0], dtype=bool)

    if not np.any(normal_mask):
        normal_mask = np.ones(train_samples.shape[0], dtype=bool)
        print("[Tensor] Warning: no clean windows found; using all training samples.")

    normal_samples = train_samples[normal_mask]
    u_nodes, u_features = _compute_tensor_bases(normal_samples, rank_nodes, rank_features)

    train_recon = _tensor_reconstruct(train_samples, u_nodes, u_features)
    train_errors = _weighted_node_errors(train_samples, train_recon, feature_weights)
    threshold = _derive_threshold(train_errors)

    test_samples = np.asarray(test_info['samples'], dtype=np.float32)
    test_recon = _tensor_reconstruct(test_samples, u_nodes, u_features)
    test_errors = _weighted_node_errors(test_samples, test_recon, feature_weights)

    return {
        'u_nodes': u_nodes,
        'u_features': u_features,
        'threshold': threshold,
        'train_errors': train_errors,
        'test_errors': test_errors,
    }


def run_kmeans_detection(train_info, test_info, n_clusters=3, random_state=42):
    """Per-node KMeans baseline: cluster normal-window node feature vectors and use distance to nearest centroid as anomaly score."""
    train_samples = np.asarray(train_info['samples'], dtype=np.float32)
    train_labels = train_info.get('labels')
    if train_labels is not None:
        normal_mask = np.all(train_labels == 0, axis=1)
    else:
        normal_mask = np.ones(train_samples.shape[0], dtype=bool)

    normal_samples = train_samples[normal_mask] if np.any(normal_mask) else train_samples
    T_train, N, F = train_samples.shape

    kmeans_per_node = []
    train_errors = np.zeros((T_train, N), dtype=np.float32)
    for node in range(N):
        node_train = normal_samples[:, node, :]
        if node_train.shape[0] < 1:
            kmeans_per_node.append(None)
            train_errors[:, node] = 0.0
            continue

        k = min(n_clusters, max(1, node_train.shape[0]))
        km = KMeans(n_clusters=k, random_state=random_state).fit(node_train)
        preds = km.predict(train_samples[:, node, :])
        dists = np.linalg.norm(train_samples[:, node, :] - km.cluster_centers_[preds], axis=1)
        train_errors[:, node] = dists
        kmeans_per_node.append(km)

    test_samples = np.asarray(test_info['samples'], dtype=np.float32)
    T_test = test_samples.shape[0]
    test_errors = np.zeros((T_test, N), dtype=np.float32)
    for node in range(N):
        km = kmeans_per_node[node]
        if km is None:
            test_errors[:, node] = 0.0
            continue
        preds = km.predict(test_samples[:, node, :])
        dists = np.linalg.norm(test_samples[:, node, :] - km.cluster_centers_[preds], axis=1)
        test_errors[:, node] = dists

    threshold = _derive_threshold(train_errors)
    return {'model': kmeans_per_node, 'threshold': threshold, 'train_errors': train_errors, 'test_errors': test_errors}


def run_knn_detection(train_info, test_info, n_neighbors=5):
    """Per-node KNN baseline: fit NearestNeighbors on normal-window node features and use mean k-NN distance as anomaly score."""
    train_samples = np.asarray(train_info['samples'], dtype=np.float32)
    train_labels = train_info.get('labels')
    if train_labels is not None:
        normal_mask = np.all(train_labels == 0, axis=1)
    else:
        normal_mask = np.ones(train_samples.shape[0], dtype=bool)

    normal_samples = train_samples[normal_mask] if np.any(normal_mask) else train_samples
    T_train, N, F = train_samples.shape

    knn_per_node = []
    train_errors = np.zeros((T_train, N), dtype=np.float32)
    for node in range(N):
        node_train = normal_samples[:, node, :]
        if node_train.shape[0] < 1:
            knn_per_node.append(None)
            train_errors[:, node] = 0.0
            continue
        k = min(n_neighbors, node_train.shape[0])
        nbrs = NearestNeighbors(n_neighbors=k).fit(node_train)
        dists, _ = nbrs.kneighbors(train_samples[:, node, :])
        train_errors[:, node] = dists.mean(axis=1)
        knn_per_node.append(nbrs)

    test_samples = np.asarray(test_info['samples'], dtype=np.float32)
    T_test = test_samples.shape[0]
    test_errors = np.zeros((T_test, N), dtype=np.float32)
    for node in range(N):
        nbrs = knn_per_node[node]
        if nbrs is None:
            test_errors[:, node] = 0.0
            continue
        dists, _ = nbrs.kneighbors(test_samples[:, node, :])
        test_errors[:, node] = dists.mean(axis=1)

    threshold = _derive_threshold(train_errors)
    return {'model': knn_per_node, 'threshold': threshold, 'train_errors': train_errors, 'test_errors': test_errors}



def fit_and_score(model_id, train, observed, seed=42):
    """Fit a classical baseline on normal frames and score the observed frames."""
    estimators = {
        "pca": run_pca_detection,
        "tucker": run_tensor_decomposition_detection,
        "kmeans": run_kmeans_detection,
        "knn": run_knn_detection,
    }
    if model_id not in estimators:
        raise ValueError(f"Unknown classical baseline: {model_id}")
    options = {"random_state": seed} if model_id == "kmeans" else {}
    return estimators[model_id]({"samples": train}, {"samples": observed}, **options)
