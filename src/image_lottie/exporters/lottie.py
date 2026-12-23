"""Serialise 2D transforms and embedded PNGs to a Lottie document."""
from collections.abc import Sequence
from typing import Any

import base64
import io

import numpy as np
from PIL import Image

from ..motion.keyframes import compress_track



def png_data_url(rgba):
    buf = io.BytesIO()
    Image.fromarray(rgba).save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()



def animated(
    times: Sequence[float],
    values: Sequence[float | Sequence[float]],
    ease: tuple[float, float, float, float],
) -> dict[str, Any]:
    
    """Build a Lottie animated property dict from keyframe times and values.

    :param times: Frame timestamps for each keyframe, cast to integers.
    :param values: Target property values at each timestamp (single floats
        for 1D properties or sequences for multi-dimensional properties),
        rounded to two decimal places.
    :param ease: Cubic-bezier easing control points ``(x1, y1, x2, y2)``
        applied to every transition except the final keyframe.
    :return: A Lottie-formatted dictionary with ``"a": 1`` (animated flag)
        and ``"k"`` mapped to the list of keyframe dictionaries.

    .. note::
        Lottie uses minified single-letter keys to keep JSON payloads small:

        * ``"a"``: Animated flag (``1`` for animated, ``0`` for static).
        * ``"k"``: List of keyframe objects.
        * ``"t"``: Keyframe timestamp (frame number).
        * ``"s"``: Start value at frame ``"t"``.
        * ``"o"`` / ``"i"``: Outgoing and incoming cubic-bezier handles.
    """

    (x1, y1, x2, y2) = ease
    
    keyframes: list[dict[str, Any]] = []
    
    for index, (time, value) in enumerate(zip(times, values, strict=True)):
        keyframe: dict[str, Any] = {
            "t": int(time), 
            "s": [round(float(c), 2) for c in np.atleast_1d(value)]
        }
        
        if index < len(times) - 1:
            keyframe["o"] = {"x": [x1], "y": [y1]}
            keyframe["i"] = {"x": [x2], "y": [y2]}
        
        keyframes.append(keyframe)
        
    return {"a": 1, "k": keyframes} 



def _crop_asset(layer, x0, y0, x1, y1, layer_id):
    """Crop a layer to its alpha bounding box and return a Lottie asset."""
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
    


def _static_or_animated(static_value, is_static, keys, animated_value, ease):
    """Emit a Lottie property: static ``{"a": 0, "k": ...}`` or animated."""
    if is_static:
        return {"a": 0, "k": static_value}
    return animated(keys, animated_value, ease)



def _build_transform(pos, sc, keys, ease, anchor, still_p, still_s):
    """Build the Lottie ``ks`` transform block for one layer."""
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
    
    
    
def _build_layer(index, transform, layer_id, name, num_frames):
    """Build one entry of the Lottie ``layers`` array."""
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
    
    

def write_lottie(layers, labels, deltas, d, s, margin, radius, motion, fps, tau):
    """Write a Lottie document with one animated image layer per label.

    Args:
        layers: Per-label dicts with ``"rgb"`` (H×W×3) and ``"alpha"`` (H×W).
        labels: H×W integer label image; layer ``k`` corresponds to label ``k``.
        deltas: Per-layer disparity values (used only for naming/stats).
        d: Per-frame, per-layer displacement, shape (frames, layers, 2).
        s: Per-frame, per-layer scale, shape (frames, layers).
        margin: Canvas margin in pixels.
        radius: Per-layer motion radius, passed through to ``compress_track``.
        motion: Dict with ``"frames"`` and ``"preset"`` (easing preset).
        fps: Output frame rate.
        tau: Compression tolerance, passed through to ``compress_track``.

    Returns:
        ``(doc, stats)`` where ``doc`` is the Lottie JSON document and
        ``stats`` is a list of per-layer summary dicts.
    """
    h, w = labels.shape
    origin = np.array([w / 2, h / 2])
    num_frames = motion["frames"]
    canvas_w, canvas_h = w - 2 * margin, h - 2 * margin

    assets, out_layers, stats = [], [], []

    for k, layer in enumerate(layers):
        layer_id = f"layer{k}"

        # --- Asset: crop to alpha bounding box ---
        ys, xs = np.nonzero(layer["alpha"])
        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        assets.append(_crop_asset(layer, x0, y0, x1, y1, layer_id))

        # --- Motion: anchor, position, scale tracks ---
        anchor = origin - [x0, y0]  # principal point in asset coords
        pos = origin - margin + d[:, k]  # canvas coords
        sc = s[:, k]
        keys, ease = compress_track(pos, sc, radius[k], motion["preset"], tau)
        still_p = np.allclose(pos, pos[0], atol=1e-3)
        still_s = np.allclose(sc, sc[0], atol=1e-6)

        # --- Layer ---
        transform = _build_transform(pos, sc, keys, ease, anchor, still_p, still_s)
        name = f"layer {k} (disparity {deltas[k]:.2f})"
        out_layers.append(_build_layer(k, transform, layer_id, name, num_frames))

        # --- Stats ---
        stats.append(
            {
                "layer": k,
                "disparity": round(float(deltas[k]), 3),
                "pixels": int((labels == k).sum()),
                "filled_band_px": layer["band_px"],
                "keyframes": 1 if (still_p and still_s) else len(keys),
            }
        )

    doc = {
        "v": "5.7.0",
        "fr": fps,
        "ip": 0,
        "op": num_frames,
        "w": int(canvas_w),
        "h": int(canvas_h),
        "nm": "image-to-lottie demo",
        "ddd": 0,
        "assets": assets,
        "layers": out_layers,
    }
    return doc, stats



def export_lottie(animation, fps=30, tau=0.25):
    """Return a JSON-compatible document and per-layer statistics."""
    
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
