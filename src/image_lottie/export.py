"""Write a layer plan as a Lottie document.

Only image layers (ty 2), null layers (ty 3), parenting and the five basic transform
properties (anchor, position, scale, rotation, opacity) are used, with linear
keyframes and embedded PNGs. No masks, mattes, effects, expressions or 3D, so
lottie-web, lottie-ios, lottie-android, rlottie and Skottie can all draw it.

Each sampled track is thinned to the fewest linear keyframes (greedily) that stay
within a tolerance of every sample: tau px for position, and for rotation and scale
the change that moves the layer's farthest pixel by tau px. Keyframes run from frame
0 to op (exclusive end), where every track is back at rest, so the loop closes.
"""

import base64
import io
import json
import math

import numpy as np
from PIL import Image

LINEAR = ({"x": [0], "y": [0]}, {"x": [1], "y": [1]})


def png_data_url(rgba):
    """An image array as an optimised PNG ``data:`` URL for a Lottie asset."""
    buf = io.BytesIO()
    Image.fromarray(rgba).save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def thin(values, tol):
    """Indices of keyframes so linear interpolation stays within tol of every sample."""
    v = np.asarray(values, float).reshape(len(values), -1)
    n = len(v) - 1
    keys, i = [0], 0
    while i < n:
        j = i + 1
        while j < n:
            k = j + 1
            a = ((np.arange(i + 1, k) - i) / (k - i))[:, None]
            if np.abs(v[i] + a * (v[k] - v[i]) - v[i + 1:k]).max() > tol:
                break
            j = k
        keys.append(j)
        i = j
    return keys


def track(values, tol, fmt):
    """A Lottie property from per-frame samples: static when it never moves past tol/4."""
    v = np.asarray(values, float).reshape(len(values), -1)
    if np.abs(v - v[0]).max() <= tol * 0.25:
        out = fmt(v[0])
        return {"a": 0, "k": out[0] if len(out) == 1 else out}
    keys = thin(v, tol)
    ks = []
    for i, t in enumerate(keys):
        key = {"t": int(t), "s": fmt(v[t])}
        if i < len(keys) - 1:
            key["o"], key["i"] = LINEAR
        ks.append(key)
    return {"a": 1, "k": ks}


def _xy(row):
    return [round(float(x), 3) for x in row]


def plan_to_lottie(plan, tau=0.25, name="image-to-lottie"):
    """Return (document, stats)."""
    if not np.isfinite(tau) or tau < 0:
        raise ValueError("tau must be finite and nonnegative")
    tau = max(tau, 1e-3)
    n = plan.frames
    canvas_r = math.hypot(plan.width, plan.height) / 2
    rest = {"offset": np.zeros((n + 1, 2)), "rotation": np.zeros(n + 1),
            "scale": np.ones((n + 1, 2)), "opacity": np.ones(n + 1)}
    assets, layers, keyframes = [], [], 0
    for idx, lay in enumerate(plan.layers):
        tr = {k: getattr(lay, k) if getattr(lay, k) is not None else v for k, v in rest.items()}
        sc = np.asarray(tr["scale"], float)
        tr["scale"] = np.column_stack([sc, sc]) if sc.ndim == 1 else sc  # Lottie scale is [x, y]
        # what hangs from a null can reach as far as the canvas; an image, its own size
        r = canvas_r if lay.kind == "null" else max(4.0, math.hypot(*lay.size()))
        if lay.kind == "null":
            anchor = np.array(lay.pivot, float)
        else:
            anchor = np.array(lay.pivot, float) - np.array(lay.origin, float)
            if lay.offset is None and lay.rotation is None and lay.scale is None:
                anchor = np.zeros(2)  # a still image: its corner sits at origin
        position = anchor + (np.array(lay.origin, float) if lay.kind == "image" else 0) + tr["offset"]
        ks = {"a": {"a": 0, "k": _xy(anchor)},
              "p": track(position, tau, _xy),
              "s": track(tr["scale"], tau / r, lambda row: [round(100 * float(v), 3) for v in row]),
              "r": track(tr["rotation"], math.degrees(tau / r), lambda row: [round(float(row[0]), 3)]),
              "o": track(100 * tr["opacity"], 0.5, lambda row: [round(float(row[0]), 2)])}
        keyframes += sum(len(p["k"]) for p in ks.values() if p["a"])
        layer = {"ddd": 0, "ind": idx + 1, "ty": 2 if lay.kind == "image" else 3, "nm": lay.name,
                 "sr": 1, "ks": ks, "ao": 0, "ip": 0, "op": n, "st": 0, "bm": 0}
        if lay.kind == "image":
            w, h = lay.size()
            aid = f"img{idx}"
            assets.append({"id": aid, "w": int(w), "h": int(h), "u": "", "p": png_data_url(lay.rgba), "e": 1})
            layer["refId"] = aid
        if lay.parent is not None:
            layer["parent"] = lay.parent + 1
        layers.append(layer)
    doc = {"v": "5.7.0", "fr": plan.fps, "ip": 0, "op": n, "w": int(plan.width), "h": int(plan.height),
           "nm": name, "ddd": 0, "assets": assets, "layers": layers[::-1]}
    stats = {"layers": len(layers), "images": len(assets), "keyframes": keyframes,
             "json_bytes": len(json.dumps(doc, separators=(",", ":"), allow_nan=False))}
    return doc, stats
