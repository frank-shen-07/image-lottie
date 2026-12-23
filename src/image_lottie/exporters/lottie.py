"""Serialise 2D transforms and embedded PNGs to a Lottie document."""
from collections.abc import Sequence
from typing import Any

import base64
import io

import numpy as np
from PIL import Image

from ..motion.keyframes import compress_track
from ..scene.models import Animation


def png_data_url(rgba: np.ndarray) -> str:
    """Encode an image array as an optimised PNG ``data:`` URL.

    Args:
        rgba: ``uint8`` image array that Pillow can read, normally H×W×4.

    Returns:
        A ``data:image/png;base64,...`` string for embedding in a Lottie asset.
    """
    buf = io.BytesIO()
    Image.fromarray(rgba).save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()



def animated(
    times: Sequence[float],
    values: Sequence[float | Sequence[float]],
    ease: tuple[float, float, float, float],
) -> dict[str, Any]:
    """Build an animated Lottie property from keyframe times and values.

    Lottie keys used: ``a`` animated flag, ``k`` keyframes, ``t`` frame,
    ``s`` value at that frame, ``o``/``i`` outgoing and incoming handles.

    Args:
        times: Frame number of each keyframe, cast to ``int``.
        values: Property value at each keyframe, a scalar or a vector,
            rounded to two decimal places.
        ease: Cubic-bezier handles ``(x1, y1, x2, y2)`` applied to every
            segment. The last keyframe gets no handles.

    Returns:
        {"a": 1, "k": [...]} with one keyframe dict per time.
    """
    x1, y1, x2, y2 = ease
    keyframes: list[dict[str, Any]] = []
    for index, (time, value) in enumerate(zip(times, values, strict=True)):
        keyframe: dict[str, Any] = {
            "t": int(time),
            "s": [round(float(c), 2) for c in np.atleast_1d(value)],
        }
        if index < len(times) - 1:
            keyframe["o"] = {"x": [x1], "y": [y1]}
            keyframe["i"] = {"x": [x2], "y": [y2]}
        keyframes.append(keyframe)
    return {"a": 1, "k": keyframes}



def _alpha_bbox(alpha: np.ndarray) -> tuple[int, int, int, int]:
    """Return the half-open bounding box ``(x0, y0, x1, y1)`` of nonzero alpha."""
    ys, xs = np.nonzero(alpha)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1



def _crop_asset(
    layer: dict[str, Any],
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    layer_id: str,
) -> dict[str, Any]:
    """Crop a layer to ``[x0, x1) × [y0, y1)`` and wrap it as a Lottie image asset.

    Args:
        layer: Dict with float ``rgb`` (H×W×3) and ``alpha`` (H×W) in [0, 1].
        x0, y0, x1, y1: Half-open crop box in scene pixels.
        layer_id: Asset id that the image layer's ``refId`` points to.

    Returns:
        An embedded asset dict (``e: 1``) holding the cropped RGBA PNG.
    """
    rgba = np.dstack(
        [
            (layer["rgb"][y0:y1, x0:x1] * 255).round().astype(np.uint8),
            (layer["alpha"][y0:y1, x0:x1] * 255).astype(np.uint8),
        ]
    )
    return {
        "id": layer_id,
        "w": int(x1 - x0),
        "h": int(y1 - y0),
        "u": "",
        "p": png_data_url(rgba),
        "e": 1,
    }



def _static_or_animated(
    static_value: list[float],
    is_static: bool,
    keys: Sequence[int],
    animated_value: np.ndarray,
    ease: tuple[float, float, float, float],
) -> dict[str, Any]:
    
    if is_static:
        return {"a": 0, "k": static_value}
    return animated(keys, animated_value, ease)



def _build_transform(
    pos: np.ndarray,
    sc: np.ndarray,
    keys: Sequence[int],
    ease: tuple[float, float, float, float],
    anchor: np.ndarray,
    still_p: bool,
    still_s: bool,
) -> dict[str, Any]:
    """Build the ``ks`` transform block for one layer.

    Rotation is fixed at 0 and opacity at 100, which keeps the export inside
    the supported 2D image-layer subset.

    Args:
        pos: Sampled positions in canvas pixels, shape ``(frames + 1, 2)``.
        sc: Sampled scale factors (1.0 = 100 %), shape ``(frames + 1,)``.
        keys: Sample indices kept as keyframes.
        ease: Cubic-bezier handles for every segment.
        anchor: Anchor point in asset pixels.
        still_p: Emit position as static, using ``pos[0]``.
        still_s: Emit scale as static, using ``sc[0]``.
    """
    return {
        "a": {"a": 0, "k": [round(float(anchor[0]), 2), round(float(anchor[1]), 2)]},
        "p": _static_or_animated(
            [round(float(pos[0, 0]), 2), round(float(pos[0, 1]), 2)],
            still_p,
            keys,
            pos[keys],
            ease,
        ),
        "s": _static_or_animated(
            [round(100 * float(sc[0]), 2)] * 2,
            still_s,
            keys,
            np.repeat(100 * sc[keys, None], 2, 1),
            ease,
        ),
        "r": {"a": 0, "k": 0},
        "o": {"a": 0, "k": 100},
    }



def _build_layer(
    index: int,
    transform: dict[str, Any],
    layer_id: str,
    name: str,
    num_frames: int,
) -> dict[str, Any]:
    """Build one image layer (``ty: 2``) for the Lottie ``layers`` array.

    Args:
        index: Zero-based layer index; Lottie ``ind`` is ``index + 1``.
        transform: The layer's ``ks`` block from :func:`_build_transform`.
        layer_id: Id of the image asset this layer shows.
        name: Display name (``nm``).
        num_frames: Exclusive out point, so the layer covers ``[0, num_frames)``.
    """
    return {
        "ddd": 0,
        "ind": index + 1,
        "ty": 2,
        "nm": name,
        "refId": layer_id,
        "sr": 1,
        "ks": transform,
        "ao": 0,
        "ip": 0,
        "op": num_frames,
        "st": 0,
        "bm": 0,
    }



def _layer_stats(
    index: int,
    layer: dict[str, Any],
    labels: np.ndarray,
    disparity: float,
    keyframes: int,
) -> dict[str, Any]:
    """Summarise one exported layer for the generator report."""
    return {
        "layer": index,
        "disparity": round(float(disparity), 3),
        "pixels": int((labels == index).sum()),
        "filled_band_px": layer["band_px"],
        "keyframes": keyframes,
    }



def _build_document(
    assets: list[dict[str, Any]],
    layers: list[dict[str, Any]],
    width: int,
    height: int,
    fps: int,
    num_frames: int,
) -> dict[str, Any]:
    """Wrap assets and layers in a top-level Lottie 5.7 document."""
    return {
        "v": "5.7.0",
        "fr": fps,
        "ip": 0,
        "op": num_frames,
        "w": int(width),
        "h": int(height),
        "nm": "image-to-lottie demo",
        "ddd": 0,
        "assets": assets,
        "layers": layers,
    }



def write_lottie(
    layers: Sequence[dict[str, Any]],
    labels: np.ndarray,
    deltas: np.ndarray,
    d: np.ndarray,
    s: np.ndarray,
    margin: int,
    radius: Sequence[float],
    motion: dict[str, Any],
    fps: int,
    tau: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build a Lottie document with one animated image layer per label.

    Args:
        layers: Per-label dicts with ``rgb``, ``alpha`` and ``band_px``.
        labels: H×W label image; label ``k`` belongs to ``layers[k]``.
        deltas: Per-layer disparity, used for names and stats.
        d: Offsets in pixels, shape ``(frames + 1, layers, 2)``.
        s: Scale factors, shape ``(frames + 1, layers)``.
        margin: Pixels cropped from each side of the canvas.
        radius: Per-layer radius used in the keyframe error bound.
        motion: Motion spec with ``frames`` and ``preset``.
        fps: Frame rate.
        tau: Keyframe tolerance in pixels.

    Returns:
        ``(doc, stats)``: the Lottie document and one summary dict per layer.
    """
    h, w = labels.shape
    centre = np.array([w / 2, h / 2])
    num_frames = motion["frames"]
    assets, out_layers, stats = [], [], []

    for k, layer in enumerate(layers):
        layer_id = f"layer{k}"
        x0, y0, x1, y1 = _alpha_bbox(layer["alpha"])
        assets.append(_crop_asset(layer, x0, y0, x1, y1, layer_id))

        # The scene centre is the anchor (in asset pixels) and the point
        # that the tracks move (in canvas pixels).
        anchor = centre - [x0, y0]
        pos = centre - margin + d[:, k]
        sc = s[:, k]
        keys, ease = compress_track(pos, sc, radius[k], motion["preset"], tau)
        still_p = np.allclose(pos, pos[0], atol=1e-3)
        still_s = np.allclose(sc, sc[0], atol=1e-6)

        transform = _build_transform(pos, sc, keys, ease, anchor, still_p, still_s)
        name = f"layer {k} (disparity {deltas[k]:.2f})"
        out_layers.append(_build_layer(k, transform, layer_id, name, num_frames))

        keyframes = 1 if (still_p and still_s) else len(keys)
        stats.append(_layer_stats(k, layer, labels, deltas[k], keyframes))

    doc = _build_document(
        assets, out_layers, w - 2 * margin, h - 2 * margin, fps, num_frames
    )
    return doc, stats



def export_lottie(
    animation: Animation,
    fps: int = 30,
    tau: float = 0.25,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Export an :class:`Animation` as a Lottie document.

    Args:
        animation: Output of ``animate_scene`` with layers, tracks and margin.
        fps: Frame rate; must be a positive ``int``.
        tau: Keyframe tolerance in pixels; must be finite and nonnegative.

    Returns:
        ``(doc, stats)`` as returned by :func:`write_lottie`.

    Raises:
        ValueError: If ``fps`` or ``tau`` is invalid.
    """
    
    if not isinstance(fps, int) or fps <= 0:
        raise ValueError("fps must be a positive integer")
    if not np.isfinite(tau) or tau < 0:
        raise ValueError("tau must be finite and nonnegative")

    return write_lottie(
        animation.layers,
        animation.scene.labels,
        animation.scene.deltas,
        animation.offsets,
        animation.scales,
        animation.margin,
        animation.radii,
        animation.motion,
        fps,
        tau,
    )
