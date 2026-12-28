"""camera: depth parallax for the whole picture (target "all").

Nearness is split into depth layers (:func:`image_lottie.layers.make_layers`). The
biggest layer near the middle is the subject and stays still; the others move against
it in proportion to their depth difference ("subject pinning", lateral paths only), so
the nearest and farthest layers drift apart by at most ``parallax_px``.

* ``float``    an ellipse: across by +-1, up by 1 and back (in units of amplitude)
* ``swing``    side to side
* ``push_in``  a dolly forward and back: nearer layers grow faster,
               s_k = 1 / (1 - c(t) d_k), with c chosen so the nearest and farthest layers
               drift apart by at most ``parallax_px`` at the picture's corner

Every path is at rest at frame 0 and closes at frame N. Parts the request points at
keep one depth each, so they move as one piece and can carry their own moves too.
"""

import math

import numpy as np

from . import Choice, Move, Num, register

PATHS = ("float", "swing", "push_in")


@register
class Camera(Move):
    name = "camera"
    summary = ("3D depth parallax of the whole picture; parts you name keep one "
               "depth each, so point at the subject so it does not tear")
    params = {"path": Choice("float", PATHS, "float: drifting loop; swing: side to side; "
                                              "push_in: dolly forward and back"),
              "parallax_px": Num(None, 0, 400, "how far the nearest and farthest layers drift "
                                               "apart; null = 3% of the width", nullable=True, px=True),
              "layers": Num(5, 2, 8, "depth layers", integer=True)}
    on_parts = False
    layered = True

    def cap(self, p, width, height, notes, where):
        limit = 0.03 * width
        if p["parallax_px"] is None:
            p["parallax_px"] = round(limit, 1)
        elif p["parallax_px"] > limit:
            notes.append(f"{where}.parallax_px: {p['parallax_px']:g} -> {limit:.1f} "
                         "(at most 3% of the width)")
            p["parallax_px"] = round(limit, 1)
        return p

    def layer_motion(self, p, deltas, subject, width, height, n):
        """Offsets d (n+1, K, 2) px and scales s (n+1, K): layer pixel u is drawn at
        o + d + s (u - o), o the picture's centre."""
        k_count = len(deltas)
        d = np.zeros((n + 1, k_count, 2))
        s = np.ones((n + 1, k_count))
        spread = float(deltas.max() - deltas.min())
        parallax = p["parallax_px"]
        if spread <= 1e-6 or parallax <= 0:
            return d, s
        t = np.arange(n + 1) / n
        if p["path"] in ("float", "swing"):
            amp = parallax * (deltas[subject] - deltas) / spread  # signed px
            x = np.sin(2 * np.pi * t)
            y = (np.cos(2 * np.pi * t) - 1) / 2 if p["path"] == "float" else np.zeros_like(t)
            d = amp[None, :, None] * np.stack([x, y], -1)[:, None, :]
            d[0] = d[-1] = 0.0
            return d, s
        r = 0.5 * math.hypot(width, height)
        dmax, dmin = float(deltas.max()), float(deltas.min())
        lo, hi = 0.0, 0.95 / dmax
        for _ in range(60):
            c = (lo + hi) / 2
            lo, hi = (lo, c) if (1 / (1 - c * dmax) - 1 / (1 - c * dmin)) * r > parallax else (c, hi)
        cz = lo * (0.5 - 0.5 * np.cos(2 * np.pi * t))
        cz[0] = cz[-1] = 0.0
        return d, 1 / (1 - cz[:, None] * deltas[None, :])


def subject_layer(labels):
    """The biggest layer near the picture's middle (never the back plate or a sliver)."""
    h, w = labels.shape
    k_count = int(labels.max()) + 1
    yy, xx = np.mgrid[0:h, 0:w]
    centre = np.exp(-(((xx - w / 2) / (0.25 * w)) ** 2 + ((yy - h / 2) / (0.25 * h)) ** 2))
    scores = [centre[labels == k].mean() if k < k_count - 1 and (labels == k).mean() > 0.01 else -1
              for k in range(k_count)]
    return int(np.argmax(scores))
