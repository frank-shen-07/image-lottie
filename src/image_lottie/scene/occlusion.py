"""Bound visible disocclusions, fill edge bands and compute the common crop."""

import math

import numpy as np

from .layers import neighbours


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


def push_pull_fill(rgb, known):
    """Fill unknown pixels smoothly from known ones (pyramid push-pull).
    A light stand-in for the harmonic or LaMa fill of App. A.3."""
    levels = [(rgb * known[..., None], known.astype(np.float32))]
    while min(levels[-1][1].shape) > 1:
        c, a = levels[-1]
        hh, ww = (a.shape[0] + 1) // 2 * 2, (a.shape[1] + 1) // 2 * 2
        c = np.pad(c, ((0, hh - c.shape[0]), (0, ww - c.shape[1]), (0, 0)))
        a = np.pad(a, ((0, hh - a.shape[0]), (0, ww - a.shape[1])))
        c = c.reshape(hh // 2, 2, ww // 2, 2, 3).sum((1, 3))
        a = a.reshape(hh // 2, 2, ww // 2, 2).sum((1, 3))
        levels.append((c, a))
    c, a = levels[-1]
    col = c / np.maximum(a, 1e-6)[..., None]
    for c, a in reversed(levels[:-1]):
        up = np.repeat(np.repeat(col, 2, 0), 2, 1)[: a.shape[0], : a.shape[1]]
        own = c / np.maximum(a, 1e-6)[..., None]
        wgt = np.clip(a, 0, 1)[..., None]
        col = wgt * own + (1 - wgt) * up
    return col


def similarity_bound(d, s, i, j, r_i):
    """w_ij = sup_t sup_{x in M_i} |T_j^{-1} T_i x - x| for T_k x = o + d_k + s_k (x - o):
    T_j^{-1} T_i x - x = (d_i - d_j)/s_j + (s_i/s_j - 1)(x - o)."""
    rel = np.linalg.norm(d[:, i] - d[:, j], axis=1) / s[:, j]
    return float(np.max(rel + np.abs(s[:, i] / s[:, j] - 1) * r_i))


def build_layers(rgb, labels, deltas, d, s):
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
            colour[band] = push_pull_fill(rgb, masks[j])[band]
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
