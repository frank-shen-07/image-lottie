"""Command-line entry points.

``itl`` (:func:`main`) is the only command:

- ``itl demo`` and ``itl animate IMAGE`` generate an animation, check it and save a GIF.
  ``--save PATH --json`` writes to an exact path and prints the machine-readable report.
- ``itl check ANIMATION SOURCE`` runs the reference check. ``--player`` adds the rlottie
  comparison and ``--previews DIR`` writes MP4, GIF and contact-sheet previews.

``python -m image_lottie`` runs the same command.

The commands only parse arguments, choose paths and print results. The engine makes every
decision about motion and rendering.
"""

import argparse
import contextlib
import functools
import json
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from .motion.spec import PRESETS
from .pipeline import compile_image
from .sample import main as sample
from .validation.player import inspect_animation
from .validation.preview import write_previews

# Errors from bad input or missing tools. The commands report them and exit with status 2.
_INPUT_ERRORS = (OSError, ValueError, TypeError, OverflowError, subprocess.CalledProcessError)
_PREVIEW_EXTRA = 'Install the preview extra: python -m pip install -e ".[preview]"'


# Helpers


def _read_animation(path):
    """Return the raw text and parsed document of a Lottie file."""
    data = Path(path).read_text(encoding="utf-8")
    return data, json.loads(data)


def _parse_motion(text):
    """Parse a motion request given on the command line, or return None."""
    if text is None:
        return None
    motion = json.loads(text)
    if not isinstance(motion, dict):
        raise ValueError("--motion must contain an object")
    return motion


def _generate(image, out, **options):
    """Compile an image, save the animation to out and return the generator report.

    The report adds the wall-clock time to compile and save. The engine's own report stays
    deterministic, so this is the only timing.
    """
    start = time.perf_counter()
    result = compile_image(image, **options)
    result.save(out)
    return {**result.report, "seconds": {"total": round(time.perf_counter() - start, 3)}}


def _load_player(data):
    """Return an rlottie player for the document text, or None without the preview extra."""
    try:
        from rlottie_python import LottieAnimation
    except ImportError:
        return None
    return LottieAnimation.from_data(data)


def _check(anim, doc, source, *, player=None, preview_dir=None, gif_width=480):
    """Check every displayed frame. Return the metrics and any preview paths written.

    Previews show the player's frames when a player is given, else the reference frames.
    """
    if preview_dir is None:
        return inspect_animation(doc, source, player=player), ()
    preview_dir = Path(preview_dir)
    preview_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=preview_dir) as tmp:

        def store_frame(f, im):
            im.convert("RGB").save(Path(tmp) / f"{f:04d}.png")

        result = inspect_animation(doc, source, player=player, on_frame=store_frame)
        paths = write_previews(tmp, preview_dir, Path(anim).stem, doc, gif_width)
    return result, paths


def _reference_passed(result):
    return result.rest_error == 0 and result.min_alpha == 255


def _player_passed(result, min_alpha, min_psnr):
    return not (
        (min_alpha is not None and result.player_alpha < min_alpha)
        or (min_psnr is not None and result.min_psnr < min_psnr)
    )


def _player_summary(result):
    return (
        f"rlottie min alpha {result.player_alpha}, PSNR min {result.min_psnr:.1f} dB, "
        f"median {result.median_psnr:.1f} dB; worst mean abs diff {result.worst_mae:.2f}/255 "
        f"at frame {result.worst_frame}"
    )


def _fresh_folder(parent, name):
    """Create and return parent/name, adding -2, -3, ... to avoid an existing folder."""
    base = parent / name
    folder = base
    index = 1
    while folder.exists():
        index += 1
        folder = base.with_name(f"{base.name}-{index}")
    folder.mkdir(parents=True)
    return folder


def _save_gif(path, frames, fps):
    """Save frames as a looping GIF. GIF stores delays in centiseconds, so spread the rounding."""
    times = [round(n * 100 / fps) for n in range(len(frames) + 1)]
    durations = [10 * (y - x) for x, y in zip(times, times[1:])]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0)


# itl


def _parser():
    parser = argparse.ArgumentParser(
        prog="itl", description="Turn an image into a looping 2D Lottie animation."
    )
    commands = parser.add_subparsers(required=True, dest="command")
    demo = commands.add_parser("demo", help="Generate a landscape, check it and make a looping GIF")
    make = commands.add_parser("animate", help="Animate your own image")
    make.add_argument("image", type=Path)
    maps = make.add_mutually_exclusive_group()
    maps.add_argument("--disparity", type=Path, help="Greyscale map, white is near")
    maps.add_argument("--depth", type=Path, help="Greyscale map, white is far")
    for cmd in [demo, make]:
        cmd.add_argument("-p", "--preset", choices=PRESETS, default="float")
        cmd.add_argument("--frames", type=int, default=90, help="30 to 300 (default 90)")
        cmd.add_argument("--layers", type=int, default=5)
        cmd.add_argument("--fps", type=int, default=30)
        cmd.add_argument("--tau", type=float, default=0.25, help="Keyframe tolerance in pixels")
        cmd.add_argument(
            "--motion",
            metavar="JSON",
            help="Complete motion object. Replaces --preset, --frames and subject selection",
        )
        dest = cmd.add_mutually_exclusive_group()
        dest.add_argument(
            "-o", "--outdir", type=Path, default=Path("outputs"), help="Parent for a new run folder"
        )
        dest.add_argument(
            "--save",
            type=Path,
            metavar="PATH",
            help="Write the animation to this file instead of a run folder; the GIF goes beside it",
        )
        cmd.add_argument(
            "--json",
            action="store_true",
            help="Print the generator report as JSON on stdout; progress goes to stderr",
        )
        cmd.add_argument("--open", action="store_true", help="Open the GIF in your browser")
    check = commands.add_parser("check", help="Check an animation against its original image")
    check.add_argument("animation", type=Path)
    check.add_argument("source", type=Path)
    check.add_argument(
        "--player", action="store_true", help="Also compare frames rendered by rlottie"
    )
    check.add_argument(
        "--previews", type=Path, metavar="DIR", help="Write MP4, GIF and contact sheet (needs FFmpeg)"
    )
    check.add_argument("--gif-width", type=int, default=480, help="Width of the preview GIF")
    check.add_argument(
        "--min-player-alpha",
        type=int,
        help="With --player, fail below this player alpha (0-255). By default report only",
    )
    check.add_argument(
        "--min-psnr", type=float, help="With --player, fail below this worst-frame PSNR in dB"
    )
    return parser


def main(argv=None):
    """Run ``itl``. Return 0 when the checks pass and 1 when they fail."""
    parser = _parser()
    a = parser.parse_args(argv)
    try:
        if a.command == "check":
            return _check_command(parser, a)
        return _animate_command(parser, a)
    except _INPUT_ERRORS as exc:
        parser.error(str(exc))


def _animate_command(parser, a):
    if not 30 <= a.frames <= 300 or a.layers < 1:
        parser.error("use 30–300 frames and a positive layer count")
    if a.command == "animate" and not a.image.is_file():
        parser.error(f"image not found: {a.image}")
    motion = _parse_motion(a.motion)
    # With --json, stdout carries only the report.
    progress = sys.stderr if a.json else sys.stdout
    say = functools.partial(print, file=progress, flush=True)

    name = "demo" if a.command == "demo" else a.image.stem
    if a.save:
        folder = None
        anim, gif = a.save, a.save.with_suffix(".gif")
        anim.parent.mkdir(parents=True, exist_ok=True)
    else:
        folder = _fresh_folder(a.outdir, f"{name}-{'motion' if motion else a.preset}")
        anim, gif = folder / "animation.json", folder / "preview.gif"
    if a.command == "demo":
        # The demo image and map go in the run folder, or beside the saved animation.
        with contextlib.redirect_stdout(progress):
            sample(anim.parent)
        source = anim.parent / "sample.png"
        maps = dict(disparity=anim.parent / "sample_disparity.png")
    else:
        source = a.image
        maps = dict(disparity=a.disparity, depth=a.depth)
        if not any(maps.values()):
            say("Using row-based depth. A disparity map gives better object boundaries.")

    say("Generating", "the requested motion" if motion else a.preset)
    report = _generate(
        source,
        anim,
        **maps,
        layers=a.layers,
        preset=a.preset,
        frames=a.frames,
        motion=motion,
        fps=a.fps,
        tau=a.tau,
    )
    if folder is not None:
        (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    say("Saved", anim.resolve())

    _, doc = _read_animation(anim)
    preview = []

    def capture(frame, im):
        small = im.convert("RGB")
        small.thumbnail((540, 540), Image.Resampling.LANCZOS)
        preview.append(small)

    say("Checking structure, reconstruction and frame coverage...")
    stats = inspect_animation(doc, source, on_frame=capture)
    passed = _reference_passed(stats)
    say(
        "PASS" if passed else "FAIL",
        f"| {doc['op']} frames | identity error {stats.rest_error} | minimum alpha {stats.min_alpha}/255",
    )
    _save_gif(gif, preview, doc["fr"])
    say("Reference preview", gif.resolve())
    if a.open and not webbrowser.open(gif.resolve().as_uri()):
        print("Open the GIF manually.", file=sys.stderr)
    if a.json:
        print(json.dumps(report, indent=2))
    return 0 if passed else 1


def _check_command(parser, a):
    if not a.player and (a.min_player_alpha is not None or a.min_psnr is not None):
        parser.error("--min-player-alpha and --min-psnr require --player")
    if a.min_player_alpha is not None and not 0 <= a.min_player_alpha <= 255:
        parser.error("player alpha must be between 0 and 255")
    if a.gif_width < 1:
        parser.error("gif width must be positive")
    data, doc = _read_animation(a.animation)
    player = None
    if a.player:
        player = _load_player(data)
        if player is None:
            parser.error(f"--player needs rlottie. {_PREVIEW_EXTRA}")

    print("Checking structure, reconstruction and frame coverage...", flush=True)
    stats, paths = _check(
        a.animation, doc, a.source, player=player, preview_dir=a.previews, gif_width=a.gif_width
    )
    passed = _reference_passed(stats)
    print(
        "PASS" if passed else "FAIL",
        f"| {doc['op']} frames | identity error {stats.rest_error} | minimum alpha {stats.min_alpha}/255",
    )
    if player is not None:
        print("Player:", _player_summary(stats))
        if stats.player_alpha < 255:
            print("Warning: rlottie rendered partially transparent pixels.")
        if not _player_passed(stats, a.min_player_alpha, a.min_psnr):
            print("FAIL | player below the requested threshold")
            passed = False
    if paths:
        print(f"Previews ({'rlottie' if player is not None else 'reference'}):", *paths)
    return 0 if passed else 1
