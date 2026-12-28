"""Writers with fake clients: what they send, what they refuse, how replies come back.
No network and no keys."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from PIL import Image

from image_lottie import (AnthropicWriter, CommandWriter, OpenAIWriter, Reply, WriterError, animate,
                          build_request)
from image_lottie.writer import claude_view_size, parse_reply

from .fixtures import SceneCase

SPEC = {"duration_s": 2, "parts": [{"name": "box", "box": [60, 40, 140, 90], "points": [[100, 60]]}],
        "moves": [{"target": "box", "type": "turn", "deg": 4}]}
PICTURE = Image.new("RGB", (64, 48), "white")


class FakeAnthropic:
    def __init__(self, stop_reason="end_turn", text=json.dumps(SPEC), category=None):
        self.calls = []
        reply = NS(stop_reason=stop_reason, stop_details=NS(category=category) if category else None,
                   content=[NS(type="thinking", text="ignored"), NS(type="text", text=text)],
                   model="claude-opus-5-5", usage=NS(input_tokens=1234, output_tokens=210,
                                                     cache_read_input_tokens=0, cache_creation_input_tokens=None))
        self.beta = NS(messages=NS(create=lambda **kw: self.calls.append(kw) or reply))


class FakeOpenAI:
    def __init__(self, finish_reason="stop", text=json.dumps(SPEC)):
        self.calls = []
        reply = NS(choices=[NS(finish_reason=finish_reason, message=NS(content=text))], model="m-2025",
                   usage=NS(prompt_tokens=900, completion_tokens=150))
        self.chat = NS(completions=NS(create=lambda **kw: self.calls.append(kw) or reply))


class PermissionTests(unittest.TestCase):
    def test_remote_writers_need_explicit_permission(self):
        with self.assertRaises(PermissionError):
            AnthropicWriter()
        with self.assertRaises(PermissionError):
            OpenAIWriter("m", base_url="http://localhost:1/v1")
        with self.assertRaises(ValueError):
            OpenAIWriter(None, allow_upload=True)


class AnthropicTests(unittest.TestCase):
    def test_request_shape(self):
        fake = FakeAnthropic()
        w = AnthropicWriter(allow_upload=True, client=fake)
        req = build_request((64, 48), "turn the box")
        self.assertEqual(parse_reply(w.write(req, PICTURE)), SPEC)
        kw = fake.calls[0]
        self.assertEqual(kw["model"], "claude-opus-5-5")
        self.assertEqual((kw["fallbacks"], kw["betas"]), ("default", ["server-side-fallback-2026-07-01"]))
        self.assertEqual(kw["output_config"]["effort"], "high")
        self.assertEqual(kw["output_config"]["format"]["schema"], req["schema"])
        image, text = kw["messages"][0]["content"]
        self.assertEqual((image["type"], image["transformations"]), ("image", {"oversized_image": "error"}))
        self.assertIn("64 x 48", text["text"])

    def test_refusal_and_cut_off_are_errors(self):
        for fake, words in ((FakeAnthropic("refusal", "", "cyber"), r"declined the request \(cyber\)"),
                            (FakeAnthropic("max_tokens"), "max_tokens")):
            with self.subTest(words=words), self.assertRaisesRegex(WriterError, words):
                AnthropicWriter(allow_upload=True, client=fake).write(build_request((64, 48), "x"), PICTURE)

    def test_view_size_respects_both_limits(self):
        for size in ((5000, 3000), (2576, 2576), (800, 600), (10000, 100)):
            w, h = claude_view_size(*size, 2576, 4784)
            with self.subTest(size=size):
                self.assertLessEqual(max(w, h), 2576)
                self.assertLessEqual(((w + 27) // 28) * ((h + 27) // 28), 4784)
                self.assertAlmostEqual(w / h, size[0] / size[1], delta=0.05 * size[0] / size[1] + 0.02)
        self.assertEqual(claude_view_size(800, 600, 2576, 4784), (800, 600))


class OpenAITests(unittest.TestCase):
    def test_request_shape(self):
        fake = FakeOpenAI()
        w = OpenAIWriter("local-model", allow_upload=True, base_url="http://localhost:11434/v1", client=fake)
        self.assertEqual(w.api_key, "unused")  # local servers need no key
        self.assertEqual(parse_reply(w.write(build_request((64, 48), "x"), PICTURE)), SPEC)
        kw = fake.calls[0]
        self.assertEqual(kw["model"], "local-model")
        self.assertEqual(kw["messages"][0]["role"], "system")
        self.assertTrue(kw["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,"))

    def test_key_from_named_variable(self):
        import os
        os.environ["ITL_TEST_KEY"] = "k"
        self.addCleanup(os.environ.pop, "ITL_TEST_KEY")
        self.assertEqual(OpenAIWriter("m", allow_upload=True, key_env="ITL_TEST_KEY").api_key, "k")

    def test_cut_off_is_an_error(self):
        with self.assertRaisesRegex(WriterError, "cut off"):
            OpenAIWriter("m", allow_upload=True, client=FakeOpenAI("length")).write(build_request((1, 1), "x"),
                                                                                    PICTURE)


class UsageTests(SceneCase):
    def test_token_usage_reaches_the_result(self):
        result = animate(self.source, "turn the box", writer=AnthropicWriter(allow_upload=True, client=FakeAnthropic()),
                         scene=self.scene(), frames=30)
        self.assertEqual(result.writer, {"name": "anthropic", "calls": 1, "model": "claude-opus-5-5",
                                         "usage": {"input_tokens": 1234, "output_tokens": 210,
                                                   "cache_read_tokens": 0}})
        result = animate(self.source, "x", writer=OpenAIWriter("m", allow_upload=True, client=FakeOpenAI()),
                         scene=self.scene(), frames=30)
        self.assertEqual(result.writer["usage"], {"input_tokens": 900, "output_tokens": 150})
        self.assertEqual(result.writer["model"], "m-2025")

    def test_writers_without_usage_record_none(self):
        result = animate(self.source, "x", writer=Reply(SPEC), scene=self.scene(), frames=30)
        self.assertEqual(result.writer, {"name": "reply", "calls": 1})
        self.assertIsNone(animate(self.source, scene=self.scene(), frames=30).writer)


class LookTests(SceneCase):
    def test_writer_sees_its_cuts_and_fixes_them(self):
        """The first reply's box is too small; shown the tinted cut, the writer widens it.
        Both calls count towards the tokens."""
        seen = []
        replies = [{"parts": [{"name": "box", "box": [50, 30, 52, 32]}],
                    "moves": [{"target": "box", "type": "turn"}]},
                   {"parts": [{"name": "box", "box": [30, 20, 70, 45]}],
                    "moves": [{"target": "box", "type": "turn"}]}]

        class Looking:
            name = "looking"

            def view_size(self, w, h):
                return w, h

            def write(self, request, picture):
                seen.append((request["user"], np.asarray(picture).copy()))
                self.usage = {"input_tokens": 100, "output_tokens": 10}
                return json.dumps(replies[len(seen) - 1])

        result = animate(self.source, "turn the box", writer=Looking(), scene=self.scene(), frames=30, look=True)
        self.assertEqual(len(seen), 2)
        self.assertIn("tinted: box red", seen[1][0])
        self.assertIn("The original request was: turn the box", seen[1][0])
        self.assertIn('"box":[50,30,52,32]', seen[1][0].replace(".0", ""))
        self.assertFalse(np.array_equal(seen[0][1], seen[1][1]))  # the second picture is the overlay
        self.assertEqual(result.first_reply["parts"][0]["box"], [50, 30, 52, 32])
        self.assertEqual(result.spec["parts"][0]["box"], [30, 20, 70, 45])
        self.assertEqual(result.writer, {"name": "looking", "calls": 2,
                                         "usage": {"input_tokens": 200, "output_tokens": 20}})
        self.assertTrue(result.check["passed"])

    def test_no_look_without_parts(self):
        calls = []

        class Counting(Reply):
            def write(self, request, picture):
                calls.append(1)
                return super().write(request, picture)

        animate(self.source, "x", writer=Counting({"moves": [{"target": "all", "type": "camera"}]}),
                scene=self.scene(), frames=30, look=True)
        self.assertEqual(len(calls), 1)


class CommandTests(unittest.TestCase):
    def script(self, body):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "writer.py"
        path.write_text(body)
        return [sys.executable, "-I", str(path)]

    def test_request_on_stdin_reply_on_stdout(self):
        argv = self.script("import json, sys\nr = json.load(sys.stdin)\n"
                           "assert r['image_png_base64'] and r['size'] == [64, 48]\n"
                           "print('here you go:', json.dumps({'moves': [{'target': 'all', 'type': 'move'}]}))\n")
        text = CommandWriter(argv).write(build_request((64, 48), "x"), PICTURE)
        self.assertEqual(parse_reply(text)["moves"][0]["type"], "move")

    def test_failure_is_a_writer_error(self):
        with self.assertRaisesRegex(WriterError, "exited with 3: no model"):
            CommandWriter(self.script("import sys\nsys.stderr.write('no model')\nsys.exit(3)\n")).write(
                build_request((1, 1), "x"), PICTURE)


class ParseTests(unittest.TestCase):
    def test_prose_and_fences_around_the_json(self):
        self.assertEqual(parse_reply('Sure!\n```json\n{"a": {"b": 1}}\n```\nanything {else}'), {"a": {"b": 1}})
        for bad in ("no json here", "{broken", "[1, 2]"):
            with self.subTest(bad=bad), self.assertRaises(WriterError):
                parse_reply(bad)


class AnimateTests(SceneCase):
    def test_reply_coordinates_are_scaled_to_the_picture(self):
        """The writer saw the picture at twice its size, so its box is halved."""
        class Doubled(Reply):
            def view_size(self, width, height):
                return 2 * width, 2 * height
        result = animate(self.source, "turn the box", writer=Doubled(SPEC), scene=self.scene(), frames=30)
        self.assertEqual(result.spec["parts"][0]["box"], [30, 20, 70, 45])
        self.assertEqual(result.reply["parts"][0]["box"], [30, 20, 70, 45])
        self.assertEqual(result.request["size"], [200, 120])
        self.assertTrue(result.check["passed"])

    def test_sdk_errors_become_writer_errors(self):
        class Broken:
            name = "broken"

            def view_size(self, w, h):
                return w, h

            def write(self, request, picture):
                raise ConnectionError("offline")
        with self.assertRaisesRegex(WriterError, "broken: ConnectionError: offline"):
            animate(self.source, "x", writer=Broken(), scene=self.scene())

    def test_a_prompt_without_a_writer_is_refused(self):
        with self.assertRaises(ValueError):
            animate(self.source, "make it move", scene=self.scene())

    def test_revision_keeps_parts_and_sends_the_previous_spec(self):
        seen = []

        class Recording(Reply):
            def write(self, request, picture):
                seen.append(request["user"])
                return json.dumps({"moves": [{"target": "box", "type": "turn", "deg": 1}]})
        result = animate(self.source, "calmer", writer=Recording({}), previous=SPEC | {"parts": [
            {"name": "box", "box": [30, 20, 70, 45]}]}, scene=self.scene(), frames=30)
        self.assertIn('"deg":4', seen[0])
        self.assertEqual(result.spec["parts"][0]["name"], "box")
        self.assertEqual(result.spec["moves"][0]["deg"], 1)
