"""Check script and module entry points outside the project directory."""

import json
import subprocess
import sys
from pathlib import Path

from image_lottie import compile_image

from .fixtures import SceneCase

ROOT = Path(__file__).resolve().parents[1]


class CommandTests(SceneCase):
    def test_script_and_module(self):
        out = self.tmp / "out.json"
        for cmd in (
            [sys.executable, str(ROOT / "src" / "image_to_lottie.py")],
            [sys.executable, "-m", "image_lottie"],
        ):
            run = subprocess.run(
                [
                    *cmd,
                    str(self.source),
                    "-o",
                    str(out),
                    "--motion-json",
                    '{"preset":"swing","frames":30}',
                ],
                cwd=self.tmp,
                capture_output=True,
                text=True,
                check=True,
            )
            report = json.loads(run.stdout)
            self.assertEqual(report["json_bytes"], out.stat().st_size)
            self.assertEqual(report["motion"]["preset"], "swing")
            self.assertEqual(
                json.loads(out.read_text()),
                compile_image(self.source, motion={"preset": "swing", "frames": 30}).document,
            )
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "src" / "check_and_preview.py"),
                str(out),
                "--input",
                str(self.source),
                "--reference-only",
            ],
            check=True,
            capture_output=True,
        )

    def test_quick_preview(self):
        from image_lottie.cli.quick import main
        from PIL import Image

        args = ["animate", str(self.source), "-p", "swing", "--frames", "30", "-o", str(self.tmp)]
        for suffix in ("", "-2"):
            self.assertEqual(main(args), 0)
            folder = self.tmp / f"{self.source.stem}-swing{suffix}"
            with Image.open(folder / "preview.gif") as gif:
                self.assertEqual(gif.format, "GIF")
            self.assertEqual(main(["check", str(folder / "animation.json"), str(self.source)]), 0)
