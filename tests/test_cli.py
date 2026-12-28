"""The itl command, run as a fresh process outside the project directory."""

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
from unittest import mock

from image_lottie.cli import main

from .fixtures import SceneCase


class CommandTests(SceneCase):
    def setUp(self):
        super().setUp()
        here = os.getcwd()
        os.chdir(self.tmp)  # runs without -o write to ./outputs: keep them out of the checkout
        self.addCleanup(os.chdir, here)

    def run_itl(self, *args):
        return subprocess.run([sys.executable, "-m", "image_lottie", *args], cwd=self.tmp,
                              capture_output=True, text=True, timeout=300)

    def test_module_entry_point_with_a_spec(self):
        spec = {"parts": [{"name": "box", "box": [30, 20, 70, 45]}],
                "moves": [{"target": "box", "type": "turn", "deg": 5}]}
        out = self.tmp / "out" / "anim.json"
        run = self.run_itl("animate", str(self.source), "--spec", json.dumps(spec), "--cutout", str(self.masks),
                           "--disparity", str(self.map), "--frames", "30", "-o", str(out), "--json")
        self.assertEqual(run.returncode, 0, run.stderr)
        report = json.loads(run.stdout)  # stdout carries only the report
        self.assertTrue(report["check"]["passed"])
        self.assertIn("Saved", run.stderr)
        for path in (out, out.with_suffix(".gif"), out.with_suffix(".spec.json"), out.with_suffix(".parts.png"),
                     out.with_suffix(".report.json")):
            self.assertTrue(path.is_file(), path)
        self.assertEqual(json.loads(out.with_suffix(".spec.json").read_text())["moves"][0]["deg"], 5)

    def test_camera_preset_run_folder(self):
        code = main(["animate", str(self.source), "-p", "swing", "--frames", "30", "-o", str(self.tmp / "runs"),
                     "--models", str(self.tmp / "none")])
        self.assertEqual(code, 0)
        folder = self.tmp / "runs" / "scene-swing"
        self.assertEqual(sorted(p.name for p in folder.iterdir()),
                         ["animation.json", "preview.gif", "report.json", "spec.json"])
        report = json.loads((folder / "report.json").read_text())
        self.assertTrue(any("lower in the frame" in n for n in report["notes"]))  # no model: the row guess, said so
        main(["animate", str(self.source), "-p", "swing", "--frames", "30", "-o", str(self.tmp / "runs")])
        self.assertTrue((self.tmp / "runs" / "scene-swing-2").is_dir())  # never overwrites

    def test_demo_then_check(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["demo", "--frames", "30", "-o", str(self.tmp / "d" / "demo.json")]), 0)
            self.assertEqual(main(["check", str(self.tmp / "d" / "demo.json"), str(self.tmp / "d" / "sample.png")]), 0)

    def test_show_request_sends_nothing(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["animate", str(self.source), "sway", "--writer", "cmd:false",
                         "--show-request"])
        self.assertEqual(code, 0)
        self.assertIn("Request: sway", out.getvalue())
        self.assertIn("The picture is 100 x 60 pixels.", out.getvalue())

    def test_bad_input_exits_2(self):
        cases = [["animate", "missing.png"],
                 ["animate", str(self.source), "a prompt but no writer"],
                 ["animate", str(self.source), "--frames", "5"],
                 ["animate", str(self.source), "--spec", "{}", "--writer", "cmd:false"],
                 ["animate", str(self.source), "x", "--writer", "cmd"],
                 ["animate", str(self.source), "x", "--writer", "openai"],
                 ["animate", str(self.source), "x", "--writer", "nobody"],
                 ["animate", str(self.source), "--cutout", "no-such-folder"],
                 ["animate", str(self.source), "--spec", '{"moves": []}'],
                 ["animate", str(self.source), "x", "--writer", "cmd:false"],
                 ["animate", str(self.source), "--disparity", "a.png", "--depth", "b.png"],
                 ["check", str(self.source), str(self.source), "--min-psnr", "30"]]
        for args in cases:
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()), \
                    contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as stop:
                main(args)
            self.assertEqual(stop.exception.code, 2)

    def test_unfinished_runs_leave_no_folder(self):
        failing = ["animate", str(self.source), "x", "--writer", "cmd:false"]
        showing = ["animate", str(self.source), "x", "--writer", "cmd:false", "--show-request"]
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                main(failing)
            with self.assertRaises(SystemExit):
                main(["animate", str(self.source), "--spec", '{"moves": []}'])
            main(showing)
        self.assertEqual(list((self.tmp / "outputs").iterdir()), [])

    def test_anthropic_writer_is_opt_in_per_run(self):
        """Choosing --writer anthropic is the upload permission; without it nothing is sent."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            main(["animate", str(self.source), "x", "--writer", "anthropic", "--show-request"])
        self.assertIn("Request: x", out.getvalue())

    def test_writer_choices(self):
        """--writer KIND[:ARG] picks the writer, its model or its program."""
        from image_lottie.cli import _parser, _writer
        parser = _parser()
        with mock.patch.dict(os.environ, {"OPENAI_BASE_URL": "http://localhost:1/v1"}):
            local = _writer(parser, parser.parse_args(["animate", "a.png", "x", "--writer", "openai:llava:13b"]))
        self.assertEqual((local.model, local.base_url, local.api_key), ("llava:13b", "http://localhost:1/v1", "unused"))
        own = _writer(parser, parser.parse_args(["animate", "a.png", "x", "--writer", "anthropic:claude-x"]))
        self.assertEqual(own.model, "claude-x")
        program = _writer(parser, parser.parse_args(["animate", "a.png", "x", "--writer", "cmd:python w.py --fast"]))
        self.assertEqual(program.argv, ["python", "w.py", "--fast"])

    def test_help_hides_advanced_options_until_help_all(self):
        def help_text(flag):
            out = io.StringIO()
            with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
                main(["animate", flag])
            return out.getvalue()
        short, full = help_text("-h"), help_text("--help-all")
        for flag in ("--tau", "--fps", "--cutout", "--fill", "--models", "--show-request"):
            self.assertNotIn(flag, short)
            self.assertIn(flag, full)
        for flag in ("--writer", "--spec", "--frames", "--help-all"):
            self.assertIn(flag, short)

    def test_check_with_previews(self):
        if shutil.which("ffmpeg") is None:
            self.skipTest("FFmpeg is not installed")
        anim = self.tmp / "a.json"
        with contextlib.redirect_stdout(io.StringIO()):
            main(["animate", str(self.source), "--frames", "30", "-o", str(anim)])
            code = main(["check", str(anim), str(self.source), "--previews", str(self.tmp / "p")])
        self.assertEqual(code, 0)
        self.assertTrue(any(p.suffix == ".mp4" for p in (self.tmp / "p").iterdir()))
