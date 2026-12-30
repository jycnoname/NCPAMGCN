import numpy as np


def KNearestKnownNeighbors(idx, similarity_matrix, relation_matrix, K):
    similarities = similarity_matrix[idx].copy()
    similarities[idx] = -1

    if len(relation_matrix.shape) == 1:
        known_mask = (relation_matrix != 0)
    else:
        known_mask = np.any(relation_matrix != 0, axis=1)

    similarities[~known_mask] = -1
    neighbors = np.argsort(similarities)[-K:][::-1]
    neighbors = neighbors[similarities[neighbors] > 0]
    return neighbors


def WKNKN(Y, Sd, St, K, eta):
    n, m = Y.shape
    Yd = np.zeros((n, m))
    Yt = np.zeros((n, m))

    for d in range(n):
        neighbors = KNearestKnownNeighbors(d, Sd, Y, K)
        if len(neighbors) > 0:
            weights = np.array([eta ** i * Sd[d, neighbor] for i, neighbor in enumerate(neighbors)])
            Z_d = np.sum(weights)
            weighted_sum = np.zeros(m)
            for i, neighbor in enumerate(neighbors):
                weighted_sum += weights[i] * Y[neighbor, :]
            Yd[d, :] = weighted_sum / Z_d

    for t in range(m):
        neighbors = KNearestKnownNeighbors(t, St, Y.T, K)
        if len(neighbors) > 0:
            weights = np.array([eta ** j * St[t, neighbor] for j, neighbor in enumerate(neighbors)])
            Z_t = np.sum(weights)
            weighted_sum = np.zeros(n)
            for j, neighbor in enumerate(neighbors):
                weighted_sum += weights[j] * Y[:, neighbor]
            Yt[:, t] = weighted_sum / Z_t

    Y_dt = (Yd + Yt) / 2
    Y_filled = np.maximum(Y, Y_dt)
    return Y_filled
