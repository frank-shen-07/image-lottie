"""Quantise disparity, remove isolated labels and keep near-to-far ordering."""

import numpy as np


def kmeans_1d_dp(x, w, K):
    """Optimal K intervals of sorted points x with weights w.

    D_k(j) = min_i D_{k-1}(i) + cost(i, j), cost from prefix sums.
    Returns the list of interval end indices (exclusive) and the centres.
    """
    n = len(x)
    W = np.concatenate([[0.0], np.cumsum(w)])
    S = np.concatenate([[0.0], np.cumsum(w * x)])
    Q = np.concatenate([[0.0], np.cumsum(w * x * x)])

    def cost(i, j):  # i: array of starts, j: scalar end
        Wij = W[j] - W[i]
        Sij = S[j] - S[i]
        return Q[j] - Q[i] - Sij * Sij / np.maximum(Wij, 1e-12)

    D = np.full((K + 1, n + 1), np.inf)
    arg = np.zeros((K + 1, n + 1), int)
    D[0, 0] = 0.0
    for k in range(1, K + 1):
        for j in range(k, n + 1):
            i = np.arange(k - 1, j)
            vals = D[k - 1, i] + cost(i, j)
            b = int(np.argmin(vals))
            D[k, j], arg[k, j] = vals[b], i[b]
    ends, j = [], n
    for k in range(K, 0, -1):
        ends.append(j)
        j = arg[k, j]
    ends = ends[::-1]
    starts = [0] + ends[:-1]
    centres = [(S[e] - S[s]) / (W[e] - W[s]) for s, e in zip(starts, ends)]
    return ends, centres


def neighbours(a):
    """The 8 shifted copies of a (edge-padded)."""
    p = np.pad(a, 1, mode="edge")
    h, w = a.shape
    return [
        p[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
        for dy in (-1, 0, 1)
        for dx in (-1, 0, 1)
        if dy or dx
    ]


def despeckle(labels, K, passes=3):
    """Give a pixel with at most 1 same-label neighbours the most common
    label around it."""
    for _ in range(passes):
        nb = np.stack(neighbours(labels))
        same = (nb == labels).sum(0)
        counts = np.stack([(nb == k).sum(0) for k in range(K)])
        fix = same <= 1
        labels = np.where(fix, counts.argmax(0), labels)
    return labels


def make_layers(disp, K, bins=256):
    """Quantise disparity into K layers. Returns labels (0 = nearest) and
    each layer's disparity delta_k."""
    if K < 1:
        raise ValueError("layers must be positive")
    b = np.clip((disp * (bins - 1)).round().astype(int), 0, bins - 1)
    hist = np.bincount(b.ravel(), minlength=bins).astype(float)
    used = np.nonzero(hist)[0]
    K = min(K, len(used))
    ends, centres = kmeans_1d_dp(used / (bins - 1), hist[used], K)
    bin_to_cluster = np.zeros(bins, int)
    start = 0
    for c, e in enumerate(ends):
        bin_to_cluster[used[start:e]] = c
        start = e
    clusters = bin_to_cluster[b]  # 0 = farthest cluster
    # Re-label near-isolated pixels (speckle at depth edges). Kept light on
    # purpose: a pixel whose colour belongs to one object but whose label
    # belongs to another would travel with the wrong layer.
    clusters = despeckle(clusters, K)
    labels = (K - 1) - clusters  # 0 = nearest layer
    deltas = np.array(centres[::-1])  # deltas[0] = nearest
    # Despeckling can erase a whole mask. Remap the surviving indices
    # together with their disparities before selecting the subject.
    active = np.flatnonzero(np.bincount(labels.ravel(), minlength=K))
    if len(active) < K:
        labels = np.searchsorted(active, labels)
        deltas = deltas[active]
    return labels, deltas
