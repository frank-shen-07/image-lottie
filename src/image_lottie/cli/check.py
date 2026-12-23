"""Check a generated animation and optionally render rlottie previews."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from ..validation.player import inspect_animation
from ..validation.preview import write_previews
from ..validation.structure import check_structure


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("anim", type=Path)
    parser.add_argument("--input", required=True)
    parser.add_argument("--outdir", type=Path)
    parser.add_argument("--gif-width", type=int, default=480)
    parser.add_argument(
        "--reference-only", action="store_true", help="Skip rlottie and preview generation"
    )
    parser.add_argument(
        "--no-preview", action="store_true", help="Compare player frames without encoding previews"
    )
    parser.add_argument(
        "--min-player-alpha",
        type=int,
        help="Fail below this player alpha (0-255). By default report only.",
    )
    parser.add_argument("--min-psnr", type=float, help="Fail below this worst-frame PSNR in dB")
    args = parser.parse_args(argv)
    if args.min_player_alpha is not None and not 0 <= args.min_player_alpha <= 255:
        parser.error("player alpha must be between 0 and 255")
    if args.reference_only and (args.min_player_alpha is not None or args.min_psnr is not None):
        parser.error("player thresholds require player rendering")

    if args.gif_width < 1:
        parser.error("gif width must be positive")
    try:
        data = args.anim.read_text(encoding="utf-8")
        doc = json.loads(data)
        errors = check_structure(doc)
        if errors:
            parser.error(" | ".join(errors))
        print("1. structure: OK")
        player = None
        if not args.reference_only:
            try:
                from rlottie_python import LottieAnimation
            except ImportError:
                parser.error("Install the preview extra or use --reference-only")
            player = LottieAnimation.from_data(data)
        if args.reference_only or args.no_preview:
            result = inspect_animation(doc, args.input, player=player)
        else:
            out = args.outdir or args.anim.parent
            out.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=out) as tmp:

                def store_frame(f, im):
                    im.convert("RGB").save(Path(tmp) / f"{f:04d}.png")

                result = inspect_animation(doc, args.input, player=player, on_frame=store_frame)
                paths = write_previews(tmp, out, args.anim.stem, doc, args.gif_width)
                print("previews:", *paths)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print("2. rest: max identity reconstruction error =", result.rest_error)
    print(f"3. holes: min reference alpha over {doc['op']} frames = {result.min_alpha}")
    if player is not None:
        print(
            f"4. player: rlottie min alpha {result.player_alpha}, PSNR min {result.min_psnr:.1f} dB, "
            f"median {result.median_psnr:.1f} dB; worst mean abs diff {result.worst_mae:.2f}/255 at frame {result.worst_frame}"
        )
        if result.player_alpha < 255:
            print("Warning: rlottie rendered partially transparent pixels.")
        if (args.min_player_alpha is not None and result.player_alpha < args.min_player_alpha) or (
            args.min_psnr is not None and result.min_psnr < args.min_psnr
        ):
            return 1
    if result.rest_error or result.min_alpha != 255:
        return 1
    return 0
