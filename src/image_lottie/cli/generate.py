"""Compile an image to 2D Lottie. Optional map inputs are relative 8-bit greyscale."""

import argparse
import json
import time

from ..motion.spec import PRESETS
from ..pipeline import compile_image


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("image")
    ap.add_argument("--disparity", help="greyscale map, white = near (e.g. from a depth network)")
    ap.add_argument("--depth", help="greyscale map, white = far (flipped to disparity)")
    ap.add_argument("-o", "--out", default="out.json")
    ap.add_argument("--layers", type=int, default=5)
    ap.add_argument("--preset", choices=PRESETS, default="float")
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--tau", type=float, default=0.25, help="keyframe tolerance in pixels")
    ap.add_argument("--motion-json", help="motion object from a model, instead of the stub")

    a = ap.parse_args(argv)
    start = time.perf_counter()
    try:
        motion = json.loads(a.motion_json) if a.motion_json else None
        if a.motion_json and not isinstance(motion, dict):
            raise ValueError("--motion-json must contain an object")
        result = compile_image(
            a.image,
            disparity=a.disparity,
            depth=a.depth,
            layers=a.layers,
            preset=a.preset,
            frames=a.frames,
            motion=motion,
            fps=a.fps,
            tau=a.tau,
        )
        result.save(a.out)
    except (ValueError, OSError, TypeError, OverflowError) as exc:
        ap.error(str(exc))
    report = result.report
    report["seconds"]["total"] = round(time.perf_counter() - start, 3)
    print(json.dumps(report, indent=2))
