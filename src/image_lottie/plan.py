"""The layer plan: what the compiler produces and every exporter reads.

A :class:`LayerPlan` is a list of layers, bottom to top, with sampled tracks for frames
0..N. Lottie is one exporter (:mod:`image_lottie.export`); another could read the same
tracks without decoding a Lottie file.

Conventions (canvas pixels, y down):

* an ``image`` layer's picture ``rgba`` has its top-left corner at ``origin`` at rest;
* a ``null`` layer only carries a transform that the layers hanging from it
  (``parent``) inherit; at rest it is the identity, so a child's rest place is the
  same with or without its parent;
* a layer with tracks turns and scales about ``pivot`` and moves by ``offset``. At
  rest (frame 0 and frame N) offset = 0, rotation = 0, scale = 1, opacity = 1.
"""

from dataclasses import dataclass, field

import numpy as np

EDGE_PAD = 2  # px of the picture's own edge colours added outside the canvas


@dataclass
class PlanLayer:
    name: str
    kind: str = "image"  # "image" or "null"
    rgba: np.ndarray | None = None  # uint8 H x W x 4
    origin: tuple = (0, 0)
    parent: int | None = None
    pivot: tuple = (0, 0)
    offset: np.ndarray | None = None  # (N+1, 2) px
    rotation: np.ndarray | None = None  # (N+1,) degrees, clockwise on screen
    scale: np.ndarray | None = None  # (N+1,) even factor, or (N+1, 2) along x and y
    opacity: np.ndarray | None = None  # (N+1,) 0..1

    def size(self):
        return (0, 0) if self.rgba is None else (self.rgba.shape[1], self.rgba.shape[0])


@dataclass
class LayerPlan:
    width: int
    height: int
    frames: int
    fps: int
    layers: list = field(default_factory=list)

    def add(self, layer):
        self.layers.append(layer)
        return len(self.layers) - 1


def rgba_layer(rgb, alpha, pad_edges=False):
    """Crop rgb (float 0..1) and a bool alpha to alpha's box. Returns (rgba, origin), or
    (None, None) when nothing shows.

    With pad_edges, a side that touches the canvas edge is extended by EDGE_PAD px of
    its own edge pixels. They lie outside the canvas at rest, so the picture at rest is
    unchanged, and they absorb sub-pixel rounding when the layer moves."""
    ys, xs = np.nonzero(alpha)
    if len(ys) == 0:
        return None, None
    h, w = alpha.shape
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    rgba = np.dstack([(np.clip(rgb[y0:y1, x0:x1], 0, 1) * 255).round().astype(np.uint8),
                      alpha[y0:y1, x0:x1].astype(np.uint8) * 255])
    # Hidden colours only make the PNG bigger: keep real ones 2 px round what shows
    # (bilinear filtering reads them), flat elsewhere.
    vis = rgba[..., 3] > 0
    ring = vis.copy()
    for _ in range(2):
        g = ring.copy()
        g[1:] |= ring[:-1]
        g[:-1] |= ring[1:]
        g[:, 1:] |= ring[:, :-1]
        g[:, :-1] |= ring[:, 1:]
        ring = g
    if (~ring).any():
        rgba[~ring, :3] = rgba[vis, :3].mean(0).round().astype(np.uint8)
    if pad_edges:
        pads = [(EDGE_PAD if y0 == 0 else 0, EDGE_PAD if y1 == h else 0),
                (EDGE_PAD if x0 == 0 else 0, EDGE_PAD if x1 == w else 0), (0, 0)]
        rgba = np.pad(rgba, pads, mode="edge")
        x0, y0 = x0 - pads[1][0], y0 - pads[0][0]
    return rgba, (x0, y0)
