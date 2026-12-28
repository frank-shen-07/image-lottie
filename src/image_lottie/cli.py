"""``itl``, the only command.

* ``itl animate IMAGE ["PROMPT"]``  animate a picture. With no prompt it runs a camera
  move (``-p float|swing|push_in``) that needs no model. 
  
  With a prompt, a writer turns
  it into a motion spec: ``--writer anthropic``, ``--writer openai`` (with
  ``--base-url`` for any OpenAI-compatible service) or ``--writer command``. Or give a
  spec yourself with ``--reply``.
  
* ``itl demo``  the same on a generated landscape with its own depth map.
* ``itl check ANIMATION SOURCE``  the independent checks, optionally against rlottie.

Each run writes a fresh folder under ``outputs/`` (or ``--save PATH``): the Lottie
file, the spec (``--revise`` reads it), a GIF preview, ``report.json`` and, when parts
were cut, ``parts.png``. The commands only parse, choose paths and print; the engine
makes every decision. Exit 0: checks passed; 1: they failed; 2: invalid input or a
writer error.
"""

import argparse
import contextlib
import functools
import json
import shutil
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from .check import inspect
from .depth import AutoDepth, DepthMap
from .engine import Scene, animate, load_picture
from .moves.camera import PATHS
from .fill import make_filler
from .parts import make_cutter, overlay
from .preview import save_gif, write_previews
from .sample import main as sample
from .spec import SpecError, default_spec
from .writer import (AnthropicWriter, CommandWriter, OpenAIWriter, Reply, WriterError,
                     build_request, parse_reply)

_INPUT_ERRORS = (OSError, ValueError, TypeError, ImportError, NotImplementedError, WriterError,
                 subprocess.CalledProcessError, subprocess.TimeoutExpired)
_PREVIEW_EXTRA = 'Install the dev extra: python -m pip install -e ".[dev]"'


def _fresh_folder(parent, name):
    """parent/name, adding -2, -3, ... to avoid an existing folder."""
    folder, index = parent / name, 1
    while folder.exists():
        index += 1
        folder = parent / f"{name}-{index}"
    folder.mkdir(parents=True)
    return folder


def _writer(parser, a):
    if a.reply is not None:
        if a.writer:
            parser.error("give either --writer or --reply")
        return Reply(a.reply)
    if a.writer is None:
        if a.prompt:
            parser.error("a prompt needs a writer: --writer anthropic | openai | command "
                         "(the first two send the picture to that service), or give a spec with --reply")
        return None
    if a.writer == "anthropic":  # choosing the writer on the command line is the permission
        return AnthropicWriter(a.model or "claude-opus-5-5", allow_upload=True)
    if a.writer == "openai":
        return OpenAIWriter(a.model, allow_upload=True, base_url=a.base_url,
                            key_env=a.api_key_env or "OPENAI_API_KEY")
    if not a.program:
        parser.error('--writer command needs --command "PROGRAM ARGS"')
    return CommandWriter(a.program)


def _parser():
    parser = argparse.ArgumentParser(prog="itl", description="Turn a picture into a looping 2D Lottie animation.")
    commands = parser.add_subparsers(required=True, dest="command")
    demo = commands.add_parser("demo", help="Animate a generated landscape and make a GIF")
    make = commands.add_parser("animate", help="Animate your own picture")
    make.add_argument("image", type=Path, help="PNG or JPEG")
    make.add_argument("prompt", nargs="?", help="What should move, in your words (needs a writer)")
    maps = make.add_mutually_exclusive_group()
    maps.add_argument("--disparity", type=Path, help="Greyscale depth map, white is near")
    maps.add_argument("--depth", type=Path, help="Greyscale depth map, white is far")
    
    for cmd in (demo, make):
        cmd.add_argument("-p", "--preset", choices=PATHS, default="float",
                         help="Camera path when there is no prompt or spec (default float)")
        cmd.add_argument("--frames", type=int, help="30 to 300 (default: the spec's duration)")
        cmd.add_argument("--fps", type=int, default=30)
        cmd.add_argument("--tau", type=float, default=0.25, help="Keyframe tolerance in pixels")
        w = cmd.add_argument_group("writer (who turns the prompt into a motion spec)")
        w.add_argument("--writer", choices=["anthropic", "openai", "command"],
                       help="anthropic: Claude via the anthropic SDK; openai: the openai SDK, or any "
                            "OpenAI-compatible service with --base-url; command: your own program")
        w.add_argument("--model", help="Model name (anthropic default: claude-opus-5-5; required for openai)")
        w.add_argument("--base-url", help="OpenAI-compatible endpoint, e.g. http://localhost:11434/v1")
        w.add_argument("--api-key-env", metavar="VAR", help="Environment variable holding the key "
                                                            "(openai default: OPENAI_API_KEY)")
        w.add_argument("--command", dest="program", metavar="CMD", help="Program for --writer command: request JSON on "
                                                        "stdin, reply on stdout")
        w.add_argument("--reply", metavar="SPEC", help="A spec (JSON or a .json file) instead of a writer")
        w.add_argument("--revise", type=Path, metavar="SPEC_JSON",
                       help="An earlier spec.json; the prompt says what to change")
        w.add_argument("--look", action="store_true",
                       help="Show the writer its cut parts once so it can fix them (one more call)")
        w.add_argument("--show-request", action="store_true", help="Print what the writer is sent, then stop")
        c = cmd.add_argument_group("parts and depth")
        c.add_argument("--cutout", choices=["auto", "mobilesam", "colour"], default="auto",
                       help="Cuts the parts a spec names (auto: MobileSAM if installed, else colour)")
        c.add_argument("--masks", type=Path, metavar="DIR", help="Folder of <part>.png masks instead")
        c.add_argument("--fill", choices=["auto", "lama", "smooth"], default="auto",
                       help="Paints what moving parts uncover (auto: LaMa if installed, else smooth)")
        c.add_argument("--models", type=Path, default=Path("models"),
                       help="Folder with mobilesam/, depth_anything/ and lama/ (default ./models)")
        dest = cmd.add_mutually_exclusive_group()
        dest.add_argument("-o", "--outdir", type=Path, default=Path("outputs"), help="Parent for a new run folder")
        dest.add_argument("--save", type=Path, metavar="PATH",
                          help="Write the animation to this file; the spec, GIF and parts go beside it")
        cmd.add_argument("--json", action="store_true", help="Print the report as JSON on stdout")
        cmd.add_argument("--open", action="store_true", help="Open the GIF in your browser")
    demo.set_defaults(prompt=None, image=None, disparity=None, depth=None)
    check = commands.add_parser("check", help="Check an animation against its original picture")
    check.add_argument("animation", type=Path)
    check.add_argument("source", type=Path)
    check.add_argument("--player", action="store_true", help="Also compare frames rendered by rlottie")
    check.add_argument("--previews", type=Path, metavar="DIR", help="Write MP4, GIF and contact sheet (FFmpeg)")
    check.add_argument("--gif-width", type=int, default=480, help="Width of the preview GIF")
    check.add_argument("--min-player-alpha", type=int, help="With --player, fail below this alpha (0-255)")
    check.add_argument("--min-psnr", type=float, help="With --player, fail below this worst-frame PSNR in dB")
    return parser


def main(argv=None):
    """Run ``itl``. Returns 0 when the checks pass and 1 when they fail."""
    parser = _parser()
    a = parser.parse_args(argv)
    try:
        if a.command == "check":
            return _check_command(parser, a)
        return _animate_command(parser, a)
    except SpecError as exc:
        _discard(a)
        parser.error(f"the spec cannot be used: {exc}")
    except _INPUT_ERRORS as exc:
        _discard(a)
        parser.error(str(exc))
    except BaseException:
        _discard(a)
        raise


def _discard(a):
    """Remove the run folder this command made, when the run did not finish."""
    folder = getattr(a, "made_folder", None)
    if folder is not None and folder.is_dir():
        shutil.rmtree(folder)


def _animate_command(parser, a):
    if a.frames is not None and not 30 <= a.frames <= 300:
        parser.error("use 30-300 frames")
    if a.command == "animate" and not a.image.is_file():
        parser.error(f"image not found: {a.image}")
    if a.revise and not a.prompt and a.reply is None:
        parser.error("--revise needs a prompt saying what to change")
    writer = _writer(parser, a)
    progress = sys.stderr if a.json else sys.stdout  # with --json, stdout carries only the report
    say = functools.partial(print, file=progress, flush=True)

    name = "demo" if a.command == "demo" else a.image.stem
    if a.save:
        folder, anim = None, a.save
        anim.parent.mkdir(parents=True, exist_ok=True)
        side = lambda suffix: anim.with_suffix(suffix)  # noqa: E731
    else:
        label = "spec" if isinstance(writer, Reply) else "prompt" if writer else a.preset
        folder = a.made_folder = _fresh_folder(a.outdir, f"{name}-{label}")
        anim = folder / "animation.json"
        side = {".gif": folder / "preview.gif", ".spec.json": folder / "spec.json",
                ".parts.png": folder / "parts.png"}.get
    if a.command == "demo":
        with contextlib.redirect_stdout(progress):
            sample(anim.parent)
        source, depth = anim.parent / "sample.png", DepthMap(anim.parent / "sample_disparity.png")
    else:
        source = a.image
        depth = (DepthMap(a.disparity) if a.disparity else DepthMap(a.depth, white="far") if a.depth
                 else AutoDepth(a.models / "depth_anything"))
    cutter, note = (make_cutter(a.masks) if a.masks else make_cutter(a.cutout, a.models / "mobilesam"))
    filler, fill_note = make_filler(a.fill, a.models / "lama")
    scene = Scene(source, cutter=cutter, depth=depth, filler=filler)

    if a.show_request:
        vw, vh = writer.view_size(scene.width, scene.height) if writer else (scene.width, scene.height)
        previous = parse_reply(a.revise.read_text(encoding="utf-8")) if a.revise else None
        req = build_request((vw, vh), a.prompt or "Animate this picture gently.", previous)
        print(req["system"], "\n\n", req["user"], sep="")
        _discard(a)  # nothing was made
        return 0

    preview = []

    def capture(_frame, im):
        small = im.convert("RGB")
        small.thumbnail((540, 540), Image.Resampling.LANCZOS)
        preview.append(small)

    say("Animating", f"from the prompt with {writer.name}" if writer and a.prompt else
        "from the spec" if writer else f"with the {a.preset} camera")
    start = time.perf_counter()
    previous = a.revise if a.revise else (default_spec(a.preset) if writer is None else None)
    result = animate(source, a.prompt, writer=writer, previous=previous, scene=scene, fps=a.fps,
                     tau=a.tau, frames=a.frames, on_frame=capture, look=a.look)
    seconds = round(time.perf_counter() - start, 3)
    result.save(anim)
    report = {**result.report, "check": {k: v for k, v in result.check.items() if k != "structure"},
              "seconds": {"total": seconds}}
    if result.writer:
        report["writer"] = result.writer
    for extra in (fill_note, note):  # the cutter and filler only matter when parts were cut
        if extra and report["cut"]:
            report["notes"].insert(0, extra)
    if result.first_reply is not None:  # with --look: the spec before the writer saw its cuts
        spec_path = side(".spec.json")
        spec_path.with_name(spec_path.name[: -len("spec.json")] + "spec-first.json").write_text(
            json.dumps(result.first_reply, indent=1) + "\n", encoding="utf-8")
        say("The writer looked at its cuts and revised the spec")
    side(".spec.json").write_text(json.dumps(result.reply or result.spec, indent=1) + "\n", encoding="utf-8")
    if folder is not None:
        (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for r in report["cut"]:
        say(f"Cut {r['name']}: {r['pixels']} px by {r['cutter']}")
    if result.regions:
        overlay(scene.rgb8, result.regions)[0].save(side(".parts.png"))
        say("Cut parts", side(".parts.png").resolve())
    for line in report["notes"]:
        say("Note:", line)
    usage = (result.writer or {}).get("usage")
    if usage:
        cached = sum(usage.get(k, 0) for k in ("cache_read_tokens", "cache_write_tokens"))
        say(f"Tokens ({result.writer.get('model', result.writer['name'])}): {usage.get('input_tokens', 0):,} in"
            + (f" (+{cached:,} cache)" if cached else "") + f", {usage.get('output_tokens', 0):,} out")
    say("Saved", anim.resolve(), f"({report['export']['json_bytes']:,} bytes, {seconds} s)")
    c = result.check
    if c["structure"]:
        say("FAIL |", "; ".join(c["structure"]))
    else:
        say("PASS" if c["passed"] else "FAIL",
            f"| {c['frames']} frames | rest error {c['rest_error']} | loop error {c['loop_error']} "
            f"| minimum alpha {c['min_alpha']}/255")
        save_gif(side(".gif"), preview, result.document["fr"])
        say("Reference preview", side(".gif").resolve())
        if a.open and not webbrowser.open(side(".gif").resolve().as_uri()):
            print("Open the GIF manually.", file=sys.stderr)
    if a.json:
        print(json.dumps(report, indent=2))
    return 0 if c["passed"] else 1


def _check_command(parser, a):
    if not a.player and (a.min_player_alpha is not None or a.min_psnr is not None):
        parser.error("--min-player-alpha and --min-psnr require --player")
    if a.min_player_alpha is not None and not 0 <= a.min_player_alpha <= 255:
        parser.error("player alpha must be between 0 and 255")
    if a.gif_width < 1:
        parser.error("gif width must be positive")
    data = a.animation.read_text(encoding="utf-8")
    doc = json.loads(data)
    player = None
    if a.player:
        try:
            from rlottie_python import LottieAnimation
        except ImportError:
            parser.error(f"--player needs rlottie. {_PREVIEW_EXTRA}")
        player = LottieAnimation.from_data(data)
    source = load_picture(a.source)
    print("Checking structure, rest frame, loop and frame coverage...", flush=True)
    with TemporaryDirectory() as tmp:
        on_frame = None
        if a.previews:
            on_frame = lambda f, im: im.convert("RGB").save(Path(tmp) / f"{f:04d}.png")  # noqa: E731
        c = inspect(doc, source, player=player, on_frame=on_frame)
        if c["structure"]:
            print("FAIL |", "; ".join(c["structure"]))
            return 1
        print("PASS" if c["passed"] else "FAIL",
              f"| {c['frames']} frames | rest error {c['rest_error']} | loop error {c['loop_error']} "
              f"| minimum alpha {c['min_alpha']}/255")
        passed = c["passed"]
        if player is not None:
            print(f"Player: rlottie min alpha {c['player_min_alpha']}, PSNR min {c['player_psnr_min']} dB, "
                  f"median {c['player_psnr_median']} dB")
            if (a.min_player_alpha is not None and c["player_min_alpha"] < a.min_player_alpha) or (
                    a.min_psnr is not None and c["player_psnr_min"] < a.min_psnr):
                print("FAIL | player below the requested threshold")
                passed = False
        if a.previews:
            a.previews.mkdir(parents=True, exist_ok=True)
            paths = write_previews(tmp, a.previews, a.animation.stem, doc, a.gif_width)
            print(f"Previews ({'rlottie' if player is not None else 'reference'}):", *paths)
    return 0 if passed else 1
