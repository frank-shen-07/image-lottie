"""Optional rlottie rendering. Stream every frame instead of storing two full movies."""

from dataclasses import dataclass

import numpy as np

from .reference import check_rest, reference_frame
from .structure import check_structure, decode_asset


@dataclass
class Metrics:
    rest_error: int
    min_alpha: int = 255
    player_alpha: int | None = None
    min_psnr: float | None = None
    median_psnr: float | None = None
    worst_mae: float = -1
    worst_frame: int | None = None


def inspect_animation(doc, input_path, *, player=None, on_frame=None):
    """Check identity and every displayed frame, optionally comparing against rlottie."""
    errors = check_structure(doc)
    if errors:
        raise ValueError(" | ".join(errors))
    images = {a["id"]: decode_asset(a) for a in doc["assets"]}
    result = Metrics(check_rest(doc, images, input_path))
    if player is not None:
        # Some rlottie builds count the closing keyframe. Render only [ip, op).
        if (
            player.lottie_animation_get_totalframe() not in (doc["op"], doc["op"] + 1)
            or player.lottie_animation_get_framerate() != doc["fr"]
            or tuple(player.lottie_animation_get_size()) != (doc["w"], doc["h"])
        ):
            raise ValueError("player metadata mismatch")
        result.player_alpha = 255
    psnrs = []
    for f in range(doc["ip"], doc["op"]):
        ref = reference_frame(doc, images, f)
        result.min_alpha = min(result.min_alpha, ref.getextrema()[3][0])
        if player is None:
            if on_frame is not None:
                on_frame(f, ref)
            continue
        im = player.render_pillow_frame(frame_num=f).convert("RGBA")
        result.player_alpha = min(result.player_alpha, im.getextrema()[3][0])
        d = np.abs(np.asarray(im.convert("RGB"), float) - np.asarray(ref.convert("RGB"), float))
        psnrs.append(10 * np.log10(255**2 / max((d**2).mean(), 1e-9)))
        mae = float(d.mean())
        if mae > result.worst_mae:
            result.worst_mae, result.worst_frame = mae, f
        if on_frame is not None:
            on_frame(f, im)
    if psnrs:
        result.min_psnr = float(min(psnrs))
        result.median_psnr = float(np.median(psnrs))
    return result
