"""Sample fronto-parallel transforms including the closing loop endpoint."""

import math

import numpy as np

from .easing import EASE_IN_OUT, bezier_ease


def layer_motion(motion, deltas, w, h):
    """Per frame n = 0..N and layer k: displacement d_k(n) (px) and scale
    s_k(n), so that layer pixel u is drawn at o + d + s (u - o)."""
    N, P, sig = motion["frames"], motion["parallax_px"], motion["subject_layer"]
    spread = max(deltas.max() - deltas.min(), 1e-6)
    K = len(deltas)
    d = np.zeros((N + 1, K, 2))
    s = np.ones((N + 1, K))
    if deltas.max() == deltas.min() or P == 0:
        return d, s
    t = np.arange(N + 1) / N
    if motion["preset"] in ("float", "swing"):
        # Cor. "Subject pinning": layer k moves by f rho (delta_sig - delta_k) c(t),
        # and f rho (delta_max - delta_min) = P fixes the amplitude.
        amp = P * (deltas[sig] - deltas) / spread  # signed px
        if motion["preset"] == "float":  # circle loop
            u = np.stack([np.cos(2 * np.pi * t), np.sin(2 * np.pi * t)], -1)
        else:  # eased pendulum
            e = np.array([bezier_ease(2 * x if x <= 0.5 else 2 - 2 * x, *EASE_IN_OUT) for x in t])
            u = np.stack([2 * e - 1, np.zeros_like(e)], -1)
        d = amp[None, :, None] * u[:, None, :]
    else:
        # push_in: dolly forward and back, f fixed: s_k = 1 / (1 - c_z delta_k)
        # (Thm "Fronto-parallel"). Choose c_max so the nearest and farthest
        # layers drift apart by at most P at the image corner.
        r = 0.5 * math.hypot(w, h)
        dmax, dmin = deltas.max(), deltas.min()
        lo, hi = 0.0, 0.95 / dmax
        for _ in range(60):
            c = (lo + hi) / 2
            if (1 / (1 - c * dmax) - 1 / (1 - c * dmin)) * r > P:
                hi = c
            else:
                lo = c
        e = np.array([bezier_ease(2 * x if x <= 0.5 else 2 - 2 * x, *EASE_IN_OUT) for x in t])
        cz = lo * e
        s = 1 / (1 - cz[:, None] * deltas[None, :])
    return d, s
