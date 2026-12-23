"""Quick local demos and reference playback for generated Lottie files."""

import argparse
import json
import sys
import webbrowser
from pathlib import Path

from PIL import Image

from ..motion.spec import PRESETS
from ..pipeline import compile_image
from ..sample import main as sample
from ..validation.player import inspect_animation


def main(argv=None):
    parser = argparse.ArgumentParser(prog="itl", description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    demo = commands.add_parser("demo", help="Generate a landscape, check it and make a looping GIF")
    make = commands.add_parser("animate", help="Animate your own image")
    make.add_argument("image", type=Path)
    maps = make.add_mutually_exclusive_group()
    maps.add_argument("--disparity", type=Path, help="White is near")
    maps.add_argument("--depth", type=Path, help="White is far")
    for cmd in [demo, make]:
        cmd.add_argument("-p", "--preset", choices=PRESETS, default="float")
        cmd.add_argument(
            "-o", "--outdir", type=Path, default=Path("outputs"), help="Parent for a new run folder"
        )
        cmd.add_argument(
            "--frames", type=int, default=90, choices=None, help="30 to 300 (default 90)"
        )
        cmd.add_argument("--layers", type=int, default=5)
        cmd.add_argument("--open", action="store_true", help="Open the GIF in your browser")
    check = commands.add_parser("check", help="Check JSON against its original image")
    check.add_argument("animation", type=Path)
    check.add_argument("source", type=Path)
    a = parser.parse_args(argv)
    try:
        if a.command == "check":
            doc = json.loads(a.animation.read_text(encoding="utf8"))
            source = a.source
        else:
            if not 30 <= a.frames <= 300 or a.layers < 1:
                parser.error("use 30–300 frames and a positive layer count")
            if a.command == "animate" and not a.image.is_file():
                parser.error(f"image not found: {a.image}")
            name = "demo" if a.command == "demo" else a.image.stem
            base = a.outdir / f"{name}-{a.preset}"
            folder = base
            index = 1
            while folder.exists():
                index += 1
                folder = base.with_name(f"{base.name}-{index}")
            folder.mkdir(parents=True)
            if a.command == "demo":
                sample(folder)
                source = folder / "sample.png"
                maps = dict(disparity=folder / "sample_disparity.png")
            else:
                source = a.image
                maps = dict(disparity=a.disparity, depth=a.depth)
                if not any(maps.values()):
                    print("Using row-based depth. A disparity map gives better object boundaries.")
            print("Generating", a.preset, flush=True)
            result = compile_image(
                source, **maps, preset=a.preset, frames=a.frames, layers=a.layers
            )
            result.save(folder / "animation.json")
            print("Saved", (folder / "animation.json").resolve())
            doc = json.loads((folder / "animation.json").read_text(encoding="utf8"))
        preview = []

        def capture(frame, im):
            small = im.convert("RGB")
            small.thumbnail((540, 540), Image.Resampling.LANCZOS)
            preview.append(small)

        print("Checking structure, reconstruction and frame coverage...", flush=True)
        stats = inspect_animation(doc, source, on_frame=None if a.command == "check" else capture)
        passed = stats.rest_error == 0 and stats.min_alpha == 255
        print(
            "PASS" if passed else "FAIL",
            f"| {doc['op']} frames | identity error {stats.rest_error} | minimum alpha {stats.min_alpha}/255",
        )
        if preview:
            gif = folder / "preview.gif"
            times = [round(n * 100 / doc["fr"]) for n in range(len(preview) + 1)]
            durations = [10 * (y - x) for x, y in zip(times, times[1:])]
            preview[0].save(
                gif, save_all=True, append_images=preview[1:], duration=durations, loop=0
            )
            print("Reference preview", gif.resolve())
            if a.open and not webbrowser.open(gif.resolve().as_uri()):
                print("Open the GIF manually.", file=sys.stderr)
        return 0 if passed else 1
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
