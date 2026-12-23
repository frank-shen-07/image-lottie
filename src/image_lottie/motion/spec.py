"""Select a subject and normalise the optional motion request."""

import numpy as np

PRESETS = ("float", "swing", "push_in")


def choose_motion(labels, preset, frames):
    """Classical fallback from Sec. 11.1: the subject is the biggest layer
    near the image centre (never the back plate). A small model would
    return the same JSON object as structured output."""
    h, w = labels.shape
    K = labels.max() + 1
    yy, xx = np.mgrid[0:h, 0:w]
    centre_weight = np.exp(-(((xx - w / 2) / (0.25 * w)) ** 2 + ((yy - h / 2) / (0.25 * h)) ** 2))
    # mean closeness to the centre, ignoring slivers under 1% of the image
    scores = [
        centre_weight[labels == k].mean() if k < K - 1 and (labels == k).mean() > 0.01 else -1
        for k in range(K)
    ]
    return {
        "preset": preset,
        "subject_layer": int(np.argmax(scores)),
        "parallax_px": round(0.03 * w),
        "frames": frames,
        "easing": "ease_in_out",
    }


def validate_motion(m, K, width):
    """Whatever the model says, clamp it so the guarantees still hold."""
    if not isinstance(m, dict):
        raise TypeError("motion must be a JSON object")
    preset = m.get("preset") if m.get("preset") in PRESETS else "float"
    subject = int(np.clip(int(m.get("subject_layer", 0)), 0, max(K - 2, 0)))
    amount = float(m.get("parallax_px", 0.02 * width))
    if not np.isfinite(amount):
        raise ValueError("parallax_px must be finite")
    parallax = float(np.clip(amount, 0.0, 0.03 * width))
    frames = int(np.clip(int(m.get("frames", 90)), 30, 300))
    return {
        "preset": preset,
        "subject_layer": subject,
        "parallax_px": parallax,
        "frames": frames,
        "easing": "ease_in_out",
    }
