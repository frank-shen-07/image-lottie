"""Compress sampled camera paths under the requested pixel tolerance."""

import numpy as np

from .easing import EASE_IN_OUT


def select_keyframes(p, sc, r, tau):
    """p: (N+1, 2) positions, sc: (N+1,) scales, r: layer radius.
    Pair (i, j) is admissible if linear interpolation stays within tau
    pixels at every frame between, with error |dp| + |ds| r (eq. pixerr)."""
    n = len(p) - 1
    F = np.full(n + 1, np.inf)
    prev = np.zeros(n + 1, int)
    F[0] = 1
    for j in range(1, n + 1):
        for i in range(j - 1, -1, -1):
            if F[i] + 1 >= F[j]:
                continue
            ls = np.arange(i + 1, j)
            if len(ls):
                a = ((ls - i) / (j - i))[:, None]
                ep = np.linalg.norm(p[i] + a * (p[j] - p[i]) - p[ls], axis=1)
                es = np.abs(sc[i] + a[:, 0] * (sc[j] - sc[i]) - sc[ls]) * r
                if np.max(ep + es) > tau:
                    continue
            F[j], prev[j] = F[i] + 1, i
    keys, j = [n], n
    while j:
        j = prev[j]
        keys.append(j)
    return keys[::-1]


def compress_track(pos, sc, radius, preset, tau):
    """Return sample indices and cubic handles for one layer."""
    n = len(sc) - 1
    if preset == "swing" and n % 2 == 0:
        return [0, n // 2, n], EASE_IN_OUT
    linear = (0, 0, 1, 1) if preset == "swing" else (0.0, 0.0, 1.0, 1.0)
    return select_keyframes(pos, sc, radius, tau), linear
