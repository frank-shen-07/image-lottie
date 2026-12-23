"""Convenience API for running the complete image-to-Lottie pipeline."""

import json
import time
from dataclasses import dataclass
from pathlib import Path

from .exporters.lottie import export_lottie
from .scene import animate_scene, prepare_scene


@dataclass
class Compilation:
    """In-memory output and CLI-compatible diagnostics."""

    document: dict
    report: dict

    def save(self, path: str | Path) -> None:
        Path(path).write_text(_encode(self.document), encoding="utf-8")


def _encode(document):
    return json.dumps(document, separators=(",", ":"), allow_nan=False)


def compile_image(
    image,
    *,
    disparity=None,
    depth=None,
    layers=5,
    preset="float",
    frames=90,
    motion=None,
    fps=30,
    tau=0.25,
) -> Compilation:
    """Compile a path into a Lottie document without writing files or printing."""
    start = time.perf_counter()
    scene = prepare_scene(image, disparity=disparity, depth=depth, layers=layers)
    prepared = time.perf_counter()
    stages = {}
    animation = animate_scene(scene, preset=preset, frames=frames, motion=motion, timings=stages)
    built = time.perf_counter()
    doc, stats = export_lottie(animation, fps=fps, tau=tau)
    size = len(_encode(doc))
    end = time.perf_counter()
    timings = {
        "layers": prepared - start,
        **stages,
        "keyframes_and_json": end - built,
        "total": end - start,
    }
    return Compilation(
        doc,
        {
            "motion": animation.motion,
            "canvas": [doc["w"], doc["h"]],
            "crop_margin_px": animation.margin,
            "layers": stats,
            "json_bytes": size,
            "seconds": {key: round(value, 3) for key, value in timings.items()},
        },
    )
