"""Depth layers for the camera move: quantise nearness, then bound and fill reveal bands.

Unchanged maths from the camera-only engine:

* :func:`make_layers` splits nearness into K layers with 1-D k-means, weighting each
  occupied histogram bin by its pixel count, and keeps labels dense, nearest first.
* :func:`build_layers` extends each layer under its nearer neighbours by exactly as far
  as they can move relative to it, and fills that band from the layer's own colours.
* :func:`smooth_fill` fills reveal bands and the holes moving parts leave.
"""

import math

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


def dilate(mask, r):
    """Square (chessboard) dilation by r pixels."""
    m = mask.copy()
    for _ in range(int(r)):
        m[1:, :] |= m[:-1, :].copy()
        m[:-1, :] |= m[1:, :].copy()
        m[:, 1:] |= m[:, :-1].copy()
        m[:, :-1] |= m[:, 1:].copy()
    return m


def erode(mask, r):
    return ~dilate(~mask, r)


def grow_labels(labels, known, steps):
    """Spread labels from the known pixels into the rest, one ring per
    step (ties go to the farther layer, i.e. the larger index)."""
    lab = np.where(known, labels, -1)
    for _ in range(int(steps)):
        cand = np.max(np.stack(neighbours(lab)), 0)
        new = (lab < 0) & (cand >= 0)
        if not new.any():
            break
        lab = np.where(new, cand, lab)
    return lab


def grow_nearer(labels, r):
    """Let each depth layer reach r pixels into the layers behind it. A depth map's edge
    often sits just inside an object, so the layer behind keeps the object's rim, and
    the rim stays behind as an outline when the object's layer moves. Growing the
    nearer layer gives it its own rim; label 0 is the nearest."""
    out = labels
    for _ in range(int(r)):
        out = np.minimum.reduce([out, *neighbours(out)])
    return out


def drop_slivers(labels, r):
    """Give every part of a depth layer thinner than 2r + 1 pixels to its neighbours.

    A depth map is soft at an object's outline, so quantising it can leave a thin layer
    tracing the outline between the object and what is behind it. Moving at its own
    speed, that sliver shows as ragged streaks. Each label's mask is opened (eroded,
    then dilated, by r); what the opening removes is regrown from the labels around it.
    Labels stay as they are (some may become empty)."""
    if r < 1:
        return labels
    thin = np.zeros(labels.shape, bool)
    for k in np.unique(labels):
        m = labels == k
        thin |= m & ~dilate(erode(m, r), r)
    if not thin.any() or thin.all():
        return labels
    grown = grow_labels(labels, ~thin, 4 * r + 4)
    return np.where(grown >= 0, grown, labels)


def box_blur(a, r):
    """Mean over a (2r+1)^2 window, edges clamped, via summed-area tables."""
    if r < 1:
        return a
    out = a
    for axis in (0, 1):
        p = np.concatenate([np.repeat(out.take([0], axis), r, axis), out,
                            np.repeat(out.take([-1], axis), r, axis)], axis)
        c = np.cumsum(p, axis=axis, dtype=np.float64)
        zero = np.zeros_like(c.take([0], axis))
        c = np.concatenate([zero, c], axis)
        n = out.shape[axis]
        out = (c.take(range(2 * r + 1, 2 * r + 1 + n), axis) - c.take(range(0, n), axis)) / (2 * r + 1)
    return out.astype(a.dtype)


def smooth_fill(rgb, known):
    """Push-pull fill with each level blurred as it is enlarged, so a large hole (where
    a moving part was) fills without visible blocks. Known pixels keep their colour."""
    levels = [(rgb * known[..., None], known.astype(np.float32))]
    while min(levels[-1][1].shape) > 1:
        c, a = levels[-1]
        hh, ww = (a.shape[0] + 1) // 2 * 2, (a.shape[1] + 1) // 2 * 2
        c = np.pad(c, ((0, hh - c.shape[0]), (0, ww - c.shape[1]), (0, 0)))
        a = np.pad(a, ((0, hh - a.shape[0]), (0, ww - a.shape[1])))
        levels.append((c.reshape(hh // 2, 2, ww // 2, 2, 3).sum((1, 3)),
                       a.reshape(hh // 2, 2, ww // 2, 2).sum((1, 3))))
    c, a = levels[-1]
    col = c / np.maximum(a, 1e-6)[..., None]
    for c, a in reversed(levels[:-1]):
        up = np.repeat(np.repeat(col, 2, 0), 2, 1)[: a.shape[0], : a.shape[1]]
        up = box_blur(box_blur(up, 1), 1)
        wgt = np.clip(a, 0, 1)[..., None]
        col = wgt * c / np.maximum(a, 1e-6)[..., None] + (1 - wgt) * up
    return np.where(known[..., None], rgb, col)


def similarity_bound(d, s, i, j, r_i):
    """w_ij = sup_t sup_{x in M_i} |T_j^{-1} T_i x - x| for T_k x = o + d_k + s_k (x - o):
    T_j^{-1} T_i x - x = (d_i - d_j)/s_j + (s_i/s_j - 1)(x - o)."""
    rel = np.linalg.norm(d[:, i] - d[:, j], axis=1) / s[:, j]
    return float(np.max(rel + np.abs(s[:, i] / s[:, j] - 1) * r_i))


def build_layers(rgb, labels, deltas, d, s, edge=0):
    h, w = labels.shape
    K = len(deltas)
    o = np.array([w / 2, h / 2])
    yy, xx = np.mgrid[0:h, 0:w]
    masks = [labels == k for k in range(K)]
    radius = [
        float(np.sqrt(((xx[m] - o[0]) ** 2 + (yy[m] - o[1]) ** 2).max())) if m.any() else 0.0
        for m in masks
    ]
    layers = []
    for j in range(K):
        band = np.zeros_like(masks[j])
        rmax = 0
        for i in range(j):  # nearer occluders
            wij = similarity_bound(d, s, i, j, radius[i])
            r = math.ceil(wij) + 1  # chessboard >= Euclidean band
            band |= masks[i] & ~erode(masks[i], r)
            rmax = max(rmax, r)
        if j < K - 1 and band.any():
            # Intermediate layer: keep only the band pixels whose nearest
            # visible neighbour (among layers j and behind) is layer j, so a
            # layer only grows where it actually meets the occluder.
            band &= grow_labels(labels, labels >= j, rmax) == j
        alpha = masks[j] | band
        colour = rgb.copy()
        if band.any() and masks[j].any():
            # fill from layer j, leaving out the strip next to nearer layers, whose
            # pixels often still carry the nearer object's colours
            nearer = np.zeros_like(band)
            for i in range(j):
                nearer |= masks[i]
            known = masks[j] & ~dilate(nearer, edge) if edge else masks[j]
            colour[band] = smooth_fill(rgb, known if known.any() else masks[j])[band]
        layers.append({"alpha": alpha, "rgb": colour, "band_px": int(band.sum())})
    # Exact version of the crop condition for axis-aligned similarities:
    # the moved plate rectangle must contain the canvas in every frame.
    dK, sK = d[:, K - 1], s[:, K - 1]
    left = dK[:, 0] + o[0] - sK * o[0]
    top = dK[:, 1] + o[1] - sK * o[1]
    right = dK[:, 0] + o[0] + sK * (w - o[0])
    bottom = dK[:, 1] + o[1] + sK * (h - o[1])
    m = max(0.0, left.max(), top.max(), (w - right).max(), (h - bottom).max())
    return layers, math.ceil(m - 1e-9), radius
