"""Independent evaluator for the generated translation and scale tracks."""

import itertools

import numpy as np
from PIL import Image


def ease(x, o, i):
    """Invert the cubic time coordinate by bisection, independently of camera easing."""
    x1, y1, x2, y2 = o["x"][0], o["y"][0], i["x"][0], i["y"][0]
    lo, hi = 0.0, 1.0
    for _ in range(50):
        t = (lo + hi) / 2
        bx = 3 * (1 - t) ** 2 * t * x1 + 3 * (1 - t) * t * t * x2 + t**3
        lo, hi = (t, hi) if bx < x else (lo, t)
    t = (lo + hi) / 2
    return 3 * (1 - t) ** 2 * t * y1 + 3 * (1 - t) * t * t * y2 + t**3


def value_at(prop, frame):
    if prop["a"] == 0:
        return np.atleast_1d(np.array(prop["k"], float))
    ks = prop["k"]
    if frame <= ks[0]["t"]:
        return np.array(ks[0]["s"], float)
    for a, b in itertools.pairwise(ks):
        if frame <= b["t"]:
            y = ease((frame - a["t"]) / (b["t"] - a["t"]), a["o"], a["i"])
            return np.array(a["s"], float) + y * (np.array(b["s"], float) - np.array(a["s"], float))
    return np.array(ks[-1]["s"], float)


def reference_frame(doc, images, frame):
    """Draw one frame back-to-front using the inverse mapping of each transform."""
    canvas = Image.new("RGBA", (doc["w"], doc["h"]))
    for layer in reversed(doc["layers"]):
        ks = layer["ks"]
        a, p = value_at(ks["a"], frame), value_at(ks["p"], frame)
        s = value_at(ks["s"], frame)[:2] / 100.0
        if len(s) == 1:
            s = np.repeat(s, 2)
        inv = (1 / s[0], 0, a[0] - p[0] / s[0], 0, 1 / s[1], a[1] - p[1] / s[1])
        warped = images[layer["refId"]].transform(
            canvas.size, Image.AFFINE, inv, resample=Image.BILINEAR
        )
        canvas = Image.alpha_composite(canvas, warped)
    return canvas


def check_rest(doc, images, input_path):
    """Restore the uncropped source at identity. Loop frame zero may be displaced."""
    with Image.open(input_path) as src:
        img = src.convert("RGBA")
    img.putalpha(255)
    canvas = Image.new("RGBA", img.size)
    centre = np.array(img.size) / 2
    for layer in reversed(doc["layers"]):
        anchor = np.array(layer["ks"]["a"]["k"], float)
        origin = tuple((centre - anchor).round().astype(int))
        canvas.alpha_composite(images[layer["refId"]], dest=origin)
    return int(np.abs(np.asarray(canvas, int) - np.asarray(img, int)).max())
