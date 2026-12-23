"""Read relative grayscale maps or estimate depth from the image row."""

import numpy as np
from PIL import Image


def load_disparity(path, size, is_depth=False):
    with Image.open(path) as image:
        d = np.array(image.convert("L").resize(size, Image.BILINEAR), np.float32)
    if is_depth:
        d = d.max() - d  # crude depth -> disparity flip
    d -= d.min()
    return d / max(d.max(), 1e-6)


def guess_disparity(h, w):
    """No depth model available: assume lower in the frame is nearer."""
    return np.broadcast_to(np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None], (h, w)).copy()
