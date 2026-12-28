"""Depth for the camera move: how near each pixel is (1 = nearest, 0 = farthest).

A depth source has ``name`` and ``estimate(rgb) -> H x W array`` (larger = nearer).
Only the camera move reads depth. Sources:

* :class:`DepthMap`       a greyscale picture of the same scene. ``white="near"`` for a
                          disparity map, ``white="far"`` for a relative depth map.
* :class:`DepthAnything`  Depth Anything V2 Small (Apache-2.0) through onnxruntime, from
                          ``models/depth_anything/model.onnx`` or ``model_int8.onnx``.
* :class:`RowGuess`       no model: lower in the frame is nearer.
* :class:`AutoDepth`      Depth Anything when it loads, else the row guess (the default).

:func:`nearness` rescales any of them to 0..1, since the camera needs only relative order.
"""

from pathlib import Path

import numpy as np
from PIL import Image

DOWNLOAD = "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class RowGuess:
    name = "row guess"

    def estimate(self, rgb):
        h, w = rgb.shape[:2]
        return np.broadcast_to(np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None], (h, w)).copy()


class DepthMap:
    def __init__(self, path, white="near"):
        if white not in ("near", "far"):
            raise ValueError("white must be 'near' or 'far'")
        self.path, self.white = Path(path), white
        self.name = f"{'disparity' if white == 'near' else 'depth'} map {self.path.name}"

    def estimate(self, rgb):
        h, w = rgb.shape[:2]
        with Image.open(self.path) as im:
            d = np.asarray(im.convert("L").resize((w, h), Image.BILINEAR), np.float32)
        return d if self.white == "near" else d.max() - d


class DepthAnything:
    """Depth Anything V2 Small. ``size``: the short side the picture is scaled to
    (a multiple of 14; 518 as trained)."""

    name = "depth anything v2 small"

    def __init__(self, model_dir="models/depth_anything", size=518):
        d = Path(model_dir)
        path = next((d / f for f in ("model.onnx", "model_int8.onnx") if (d / f).exists()), None)
        if path is None:
            raise FileNotFoundError(f"no model.onnx or model_int8.onnx in {d} (download: {DOWNLOAD})")
        try:
            import onnxruntime as ort
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError('Depth Anything needs onnxruntime: pip install -e ".[models]"') from e
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.size = int(size) // 14 * 14

    def estimate(self, rgb):
        h, w = rgb.shape[:2]
        k = self.size / min(h, w)
        nh, nw = max(14, round(h * k / 14) * 14), max(14, round(w * k / 14) * 14)
        u8 = (np.clip(rgb, 0, 1) * 255).round().astype(np.uint8)
        x = np.asarray(Image.fromarray(u8).resize((nw, nh), Image.BICUBIC), np.float32) / 255
        x = ((x - MEAN) / STD).transpose(2, 0, 1)[None]
        out = self.session.run(None, {self.session.get_inputs()[0].name: x})[0][0]
        return np.asarray(Image.fromarray(out.astype(np.float32)).resize((w, h), Image.BILINEAR))


class AutoDepth:
    """Depth Anything from ``model_dir`` when it loads, else the row guess. ``note`` says
    which was used and why."""

    def __init__(self, model_dir="models/depth_anything"):
        self.model_dir = model_dir
        self.name, self.note, self._model = "auto", None, None

    def estimate(self, rgb):
        if self._model is None:
            try:
                self._model = DepthAnything(self.model_dir)
            except (ImportError, FileNotFoundError) as exc:
                self._model = RowGuess()
                self.note = (f"depth: Depth Anything is not available ({exc}); lower in the "
                             "frame is treated as nearer. A depth map or the model gives better edges")
            self.name = self._model.name
        return self._model.estimate(rgb)


def nearness(rgb, source):
    """Nearness 0..1 at the picture's size from any depth source."""
    h, w = rgb.shape[:2]
    d = np.asarray(source.estimate(rgb), np.float32)
    if d.shape != (h, w):
        raise ValueError(f"depth is {d.shape[1]}x{d.shape[0]}, the picture is {w}x{h}")
    d = d - d.min()
    return d / max(float(d.max()), 1e-6)
