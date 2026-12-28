"""Fill the holes moving parts leave behind.

When a part moves, the spot it covered shows whatever its group's image has there. A
filler paints that spot. It has one method, ``fill(rgb, known, hole) -> rgb``: rgb is a
float H x W x 3 image in [0, 1], known marks the pixels that may be used as context,
and hole marks the pixels to paint. Only the pixels in ``hole`` of the result are used,
and they are hidden at rest, so frame 0 stays exact whatever the filler paints.

* :class:`SmoothFill`  NumPy only: a blurred blend of the colours round the hole.
  Clean on plain backgrounds; it cannot continue texture or lines.
* :class:`Lama`        LaMa (big-lama, Apache-2.0) as ONNX, run with onnxruntime. It
  continues textures, edges and plain surfaces convincingly. Install with
  ``pip install -e ".[models]"`` and put lama_fp32.onnx in ``models/lama`` (see README).
"""

from pathlib import Path

import numpy as np
from PIL import Image

from .layers import dilate, smooth_fill

DOWNLOAD = "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx"


class SmoothFill:
    name = "smooth"

    def fill(self, rgb, known, hole):
        return smooth_fill(rgb, known)


class Lama:
    """LaMa at its fixed 512 x 512 input. Each hole is painted from a square crop round
    it, with ``context`` times the hole's size on each side (at least 64 px), scaled to
    512 and back; holes far apart are painted separately."""

    name = "lama"
    SIZE = 512

    def __init__(self, model_dir="models/lama", context=0.6):
        d = Path(model_dir)
        path = next((d / f for f in ("lama_fp32.onnx", "lama.onnx") if (d / f).exists()), None)
        if path is None:
            raise FileNotFoundError(f"no lama_fp32.onnx in {d} (download: {DOWNLOAD})")
        try:
            import onnxruntime as ort
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError('LaMa needs onnxruntime: pip install -e ".[models]"') from e
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.context = context

    def fill(self, rgb, known, hole):
        out = smooth_fill(rgb, known)  # a fallback for any pixel a crop does not reach
        for piece in _pieces(hole):
            box = self._crop(piece, rgb.shape[:2])
            y0, y1, x0, x1 = box
            sub = self._paint(rgb[y0:y1, x0:x1], ~known[y0:y1, x0:x1])
            take = piece[y0:y1, x0:x1]
            out[y0:y1, x0:x1][take] = sub[take]
        return out

    def _crop(self, piece, shape):
        h, w = shape
        ys, xs = np.nonzero(piece)
        cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
        side = max(ys.max() - ys.min(), xs.max() - xs.min()) + 1
        side = min(max(side * (1 + 2 * self.context), side + 128), max(h, w))
        y0 = int(np.clip(cy - side / 2, 0, max(h - side, 0)))
        x0 = int(np.clip(cx - side / 2, 0, max(w - side, 0)))
        return y0, min(h, int(y0 + side)), x0, min(w, int(x0 + side))

    def _paint(self, rgb, unknown):
        h, w = unknown.shape
        size = (self.SIZE, self.SIZE)
        image = Image.fromarray((np.clip(rgb, 0, 1) * 255).round().astype(np.uint8)).resize(size, Image.BICUBIC)
        mask = Image.fromarray(dilate(unknown, 2).astype(np.uint8) * 255).resize(size, Image.NEAREST)
        x = (np.asarray(image, np.float32) / 255).transpose(2, 0, 1)[None]
        m = (np.asarray(mask) > 127).astype(np.float32)[None, None]
        names = [i.name for i in self.session.get_inputs()]
        y = self.session.run(None, {names[0]: x, names[1]: m})[0][0].transpose(1, 2, 0)
        painted = Image.fromarray(np.clip(y, 0, 255).round().astype(np.uint8)).resize((w, h), Image.BICUBIC)
        return np.asarray(painted, np.float32) / 255


def _pieces(hole, gap=48):
    """The hole split into groups of nearby pixels (closer than gap px join), so far-apart
    holes get their own crops."""
    from .parts import _flood
    if not hole.any():
        return []
    step = 8  # find the groups on a coarse grid, then take the hole pixels in each
    h, w = hole.shape
    coarse = np.zeros(((h + step - 1) // step, (w + step - 1) // step), bool)
    ys, xs = np.nonzero(hole)
    coarse[ys // step, xs // step] = True
    joined = dilate(coarse, max(1, gap // (2 * step)))
    pieces, seen = [], np.zeros_like(joined)
    for cy, cx in zip(*np.nonzero(coarse)):
        if seen[cy, cx]:
            continue
        group = _flood(joined, cx, cy)
        seen |= group
        full = np.repeat(np.repeat(group, step, 0), step, 1)[:h, :w]
        pieces.append(hole & full)
    return pieces


class AutoFill:
    """LaMa when it loads, else the smooth fill (with ``note`` saying so)."""

    def __init__(self, model_dir="models/lama"):
        try:
            self.filler, self.note = Lama(model_dir), None
        except (ImportError, FileNotFoundError) as exc:
            self.filler = SmoothFill()
            self.note = (f"LaMa is not available ({exc}); holes behind moving parts are filled "
                         "with a smooth blend, which shows on textured backgrounds")
        self.name = self.filler.name

    def fill(self, rgb, known, hole):
        return self.filler.fill(rgb, known, hole)


def make_filler(kind="auto", model_dir="models/lama"):
    """'lama', 'smooth' or 'auto'. Returns (filler, note or None); a fallback also carries
    the note as filler.note, which the compiler reports when parts are cut."""
    if kind == "smooth":
        return SmoothFill(), None
    if kind == "lama":
        return Lama(model_dir), None
    auto = AutoFill(model_dir)
    if auto.note:
        auto.filler.note = auto.note
    return auto.filler, auto.note
