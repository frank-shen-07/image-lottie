"""Check script and module entry points outside the project directory."""

import contextlib
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

from image_lottie import compile_image

from .fixtures import SceneCase

ROOT = Path(__file__).resolve().parents[1]


class CommandTests(SceneCase):
    def test_script_and_module(self):
        """The module and both compatibility scripts run itl without the console script."""
        for cmd in (
            [sys.executable, str(ROOT / "src" / "image_to_lottie.py")],
            [sys.executable, str(ROOT / "src" / "check_and_preview.py")],
            [sys.executable, "-m", "image_lottie"],
        ):
            out = self.tmp / "out.json"
            run = subprocess.run(
                [
                    *cmd,
                    "animate",
                    str(self.source),
                    "--save",
                    str(out),
                    "--motion",
                    '{"preset":"swing","frames":30}',
                    "--json",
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
            check = subprocess.run([*cmd, "check", str(out), str(self.source)], capture_output=True)
            self.assertEqual(check.returncode, 0, check.stderr)

    def test_run_folder_preview(self):
        from image_lottie.cli import main
        from PIL import Image

        args = ["animate", str(self.source), "-p", "swing", "--frames", "30", "-o", str(self.tmp)]
        for suffix in ("", "-2"):
            self.assertEqual(main(args), 0)
            folder = self.tmp / f"{self.source.stem}-swing{suffix}"
            with Image.open(folder / "preview.gif") as gif:
                    self.assertEqual(gif.format, "GIF")
            self.assertIn("motion", json.loads((folder / "report.json").read_text()))
            self.assertEqual(main(["check", str(folder / "animation.json"), str(self.source)]), 0)

    def run_itl(self, *args):
        """Run itl in-process and return (exit code, stdout, stderr)."""
        from image_lottie.cli import main

        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = main([str(a) for a in args])
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), err.getvalue()

    def test_itl_replaces_generator(self):
        motion = '{"preset":"swing","frames":30}'
        out = self.tmp / "nested" / "swing.json"
        code, stdout, stderr = self.run_itl(
            "animate", self.source, "--disparity", self.map, "--motion", motion, "--save", out, "--json"
        )
        self.assertEqual(code, 0, stderr)
        self.assertIn("PASS", stderr)
        report = json.loads(stdout)  # stdout holds only the report
        self.assertEqual(report["motion"]["preset"], "swing")
        self.assertEqual(report["json_bytes"], out.stat().st_size)
        self.assertEqual(list(report["seconds"]), ["total"])
        self.assertTrue(out.with_suffix(".gif").is_file())
        expected = compile_image(
            self.source, disparity=self.map, motion=json.loads(motion)
        ).document
        self.assertEqual(json.loads(out.read_text()), expected)

        # The run folder is named for custom motion, and fps and tau reach the engine.
        code, _, stderr = self.run_itl(
            "animate", self.source, "--motion", motion, "--fps", 24, "--tau", 1, "-o", self.tmp
        )
        self.assertEqual(code, 0, stderr)
        doc = json.loads((self.tmp / "scene-motion" / "animation.json").read_text())
        self.assertEqual(doc, compile_image(self.source, motion=json.loads(motion), fps=24, tau=1).document)

    def test_itl_rejects_bad_options(self):
        doc = self.tmp / "doc.json"
        self.compile().save(doc)
        for args in (
            ["check", doc, self.source, "--min-psnr", 30],
            ["check", doc, self.source, "--player", "--min-player-alpha", 300],
            ["check", doc, self.source, "--gif-width", 0],
            ["animate", self.source, "--motion", "[1]", "--save", doc],
            ["animate", self.source, "--save", doc, "-o", self.tmp],
            ["demo", "--frames", 10, "-o", self.tmp],
        ):
            with self.subTest(args=args):
                self.assertEqual(self.run_itl(*args)[0], 2)

    def test_itl_check_previews_and_player(self):
        if shutil.which("ffmpeg") is None:
            self.skipTest("FFmpeg is needed for previews")
        doc = self.tmp / "doc.json"
        self.compile(preset="swing").save(doc)
        code, stdout, stderr = self.run_itl("check", doc, self.source, "--previews", self.tmp / "p")
        self.assertEqual(code, 0, stderr)
        self.assertIn("Previews (reference)", stdout)
        for name in ("doc.mp4", "doc.gif", "doc_frames.png"):
            self.assertTrue((self.tmp / "p" / name).is_file())
        try:
            import rlottie_python  # noqa: F401
        except ImportError:
            self.assertEqual(self.run_itl("check", doc, self.source, "--player")[0], 2)
            self.skipTest("install the preview extra for rlottie")
        code, stdout, stderr = self.run_itl("check", doc, self.source, "--player", "--min-psnr", 25)
        self.assertEqual(code, 0, stderr)
        self.assertIn("Player:", stdout)
        self.assertEqual(self.run_itl("check", doc, self.source, "--player", "--min-psnr", 1e9)[0], 1)
