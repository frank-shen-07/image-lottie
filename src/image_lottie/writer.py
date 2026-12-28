"""Who writes the motion spec, and what they are told.

A writer has two methods:

* ``view_size(width, height) -> (w, h)``: the size the picture is sent at;
* ``write(request, picture) -> str``: the reply text. ``picture`` is a PIL image at the
  view size (pixels only, so no file metadata such as GPS tags is ever sent).

The engine tells the model the view size, and scales the coordinates in the reply back
to the picture. The reply is checked and clamped afterwards, so no writer has to be
trusted. Writers:

* :class:`Reply`           a reply that already exists: a dict, JSON text or a .json file
                           (tests, saved examples, Claude Code answering by hand)
* :class:`AnthropicWriter` Claude through the official ``anthropic`` SDK
* :class:`OpenAIWriter`    the ``openai`` SDK's chat completions; with ``base_url`` it
                           talks to any OpenAI-compatible server (other providers,
                           Ollama, vLLM, LM Studio, ...)
* :class:`CommandWriter`   any program: the request goes to its stdin as JSON, the reply
                           comes back on stdout

Writers that send the picture to a service refuse to run unless constructed with
``allow_upload=True``: never send someone's picture without their permission.
"""

import base64
import io
import json
import math
import os
import shlex
import subprocess
from pathlib import Path

from .moves import MOVES, Choice
from .spec import schema


class WriterError(RuntimeError):
    """The writer could not produce a reply."""


SYSTEM = """You animate a still picture by writing a motion spec. Reply with one JSON object and nothing else:
{"duration_s": seconds per loop (1 to 10), "parts": [part, ...], "moves": [move, ...]}

Parts are the pieces that move. Give each a "name", a "box" [x0, y0, x1, y1] round the whole part, \
including thin ends such as hair tips, tails and fingers, with a little room, and 1 to 6 "points" [x, y] \
well inside it, never on its edge. Coordinates are pixels of the picture you are shown, origin at the top \
left. A cut-out model cuts each part from its box and points. Optional: "exclude", points on things inside \
the box to leave out, and "cut": "best" (default), "largest" for a part the model tends to cut too small \
(a whole head of hair, a whole figure), or "each" for a part in separate pieces or long and thin (one cut \
per point, joined).
Name only the parts a move needs, and name whole things: a held object includes the hand that holds it, \
and hair goes with the head, unless the request moves them on their own. A part inside another part (an \
eye in a face) moves with it and can have moves of its own. Give "front": true to a part that a moving \
part passes behind, such as a hood round flowing hair or the face in front of it: it is drawn above the \
other parts and needs no move of its own. Then a big moving part (all of the hair) can move as a whole \
behind it, with smaller parts inside it (single locks) moving on their own for a flowing wave.

Each move has a "type", a "target" (a part's name, or "all" for the whole picture) and numbers. \
Anything left out takes its default.
MOVES
Everything loops: every move starts at rest and returns to rest, so frame 0 is the picture as drawn. \
Keep motion subtle unless asked. If the request asks for something these moves cannot do, do the \
closest thing they can."""


def _describe(move):
    fields = []
    for key, p in move.params.items():
        if isinstance(p, Choice):
            fields.append(f"{key} {'|'.join(p.options)} (default {p.default})")
        else:
            default = "auto" if p.default is None else f"{p.default:g}"
            fields.append(f"{key} {p.low:g} to {p.high:g} (default {default}){': ' + p.doc if p.doc else ''}")
    targets = " | ".join(t for t, ok in (('"all"', move.on_all), ("a part", move.on_parts)) if ok)
    return f"- {move.name} [{targets}]: {move.summary}. " + "; ".join(fields)


def system_text():
    return SYSTEM.replace("MOVES", "\n".join(_describe(m) for m in MOVES.values()))


def build_request(view_size, prompt, previous=None):
    """The exact text a model sees; the picture goes alongside it. previous: an earlier
    spec in view pixels, when prompt is the person's comment on that animation."""
    w, h = view_size
    if previous is None:
        user = f"The picture is {w} x {h} pixels.\n\nRequest: {prompt}"
    else:
        user = (f"The picture is {w} x {h} pixels.\n\nCurrent spec:\n"
                f"{json.dumps(previous, separators=(',', ':'))}\n\nChange request: {prompt}\n"
                "Reply with the whole changed spec. Keep its parts unless the change needs others.")
    return {"system": system_text(), "user": user, "schema": schema(), "size": [w, h]}


LOOK = ("This picture shows each part as the cut-out model cut it, tinted: {legend}. Where a cut misses "
        "some of the thing it names, or takes in something that is not part of it, fix that part's box, "
        "points, exclude or cut. Leave good parts and the moves as they are. The original request was: "
        "{prompt}")


def build_look_request(view_size, prompt, current, legend):
    """The second request of a look pass: the writer sees its cut parts and fixes them."""
    names = ", ".join(f"{name} {colour}" for name, colour in legend.items())
    return build_request(view_size, LOOK.format(legend=names, prompt=prompt), current)


def parse_reply(text):
    """The first JSON object in a reply (models sometimes add words or a code fence)."""
    if isinstance(text, dict):
        return text
    start = str(text).find("{")
    if start < 0:
        raise WriterError("the reply has no JSON object")
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError as exc:
        raise WriterError(f"the reply's JSON does not parse: {exc}") from exc
    if not isinstance(obj, dict):
        raise WriterError("the reply's JSON is not an object")
    return obj


def png_base64(picture):
    buf = io.BytesIO()
    picture.convert("RGB").save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def fit(width, height, max_edge):
    """The largest size with the same shape whose long side is at most max_edge."""
    k = min(1.0, max_edge / max(width, height))
    return max(1, round(width * k)), max(1, round(height * k))


def claude_view_size(width, height, max_edge, max_tokens):
    """The size Claude would resize an image to (from the API's vision-coordinates
    guide). Sending exactly this size means Claude's coordinates are our coordinates."""

    def fits(w, h):
        return (math.ceil(w / 28) * 28 <= max_edge and math.ceil(h / 28) * 28 <= max_edge
                and math.ceil(w / 28) * math.ceil(h / 28) <= max_tokens)

    if fits(width, height):
        return width, height
    if height > width:
        h, w = claude_view_size(height, width, max_edge, max_tokens)
        return w, h
    aspect = width / height
    lo, hi = 1, width
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if fits(mid, max(round(mid / aspect), 1)):
            lo = mid
        else:
            hi = mid
    return lo, max(round(lo / aspect), 1)


def _usage(response, fields):
    """The token counts a response reports, as {our name: count}; missing ones are left out."""
    u = getattr(response, "usage", None)
    out = {}
    for ours, theirs in fields.items():
        value = getattr(u, theirs, None) if u is not None else None
        if isinstance(value, int):
            out[ours] = value
    return out


def _need_permission(allow_upload, who):
    if not allow_upload:
        raise PermissionError(f"{who} sends the picture to a service; pass allow_upload=True only "
                              "with the picture owner's permission")


class Reply:
    """A reply that already exists: a dict, JSON text, or the path of a .json file."""

    name = "reply"

    def __init__(self, source):
        if isinstance(source, dict):
            self.text = json.dumps(source)
        elif isinstance(source, Path) or (str(source).strip()[:1] != "{" and Path(str(source)).is_file()):
            self.text = Path(source).read_text(encoding="utf-8")
        else:
            self.text = str(source)

    def view_size(self, width, height):
        return width, height

    def write(self, request, picture):
        return self.text


class AnthropicWriter:
    """Claude, through the official SDK (``pip install -e ".[anthropic]"``).

    Credentials come from the SDK's usual places: ``ant auth login`` or
    ANTHROPIC_API_KEY. The view size follows the high-resolution tier of Claude 4.7 and
    later models; for older models pass max_edge=1568, max_visual_tokens=1568.
    Refusals fall back server-side to another model ("default" routing)."""

    name = "anthropic"

    def __init__(self, model="claude-opus-5-5", *, allow_upload=False, effort="high",
                 max_edge=2576, max_visual_tokens=4784, client=None):
        _need_permission(allow_upload, "AnthropicWriter")
        self.model, self.effort = model, effort
        self.max_edge, self.max_visual_tokens = max_edge, max_visual_tokens
        self.client = client

    def view_size(self, width, height):
        return claude_view_size(width, height, self.max_edge, self.max_visual_tokens)

    def write(self, request, picture):
        if self.client is None:
            try:
                import anthropic
            except ImportError as exc:
                raise ImportError('the Anthropic writer needs the SDK: pip install -e ".[anthropic]"') from exc
            self.client = anthropic.Anthropic()
        image = {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                             "data": png_base64(picture)},
                 "transformations": {"oversized_image": "error"}}  # never resized silently
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": self.effort,
                           "format": {"type": "json_schema", "schema": request["schema"]}},
            system=request["system"],
            messages=[{"role": "user", "content": [image, {"type": "text", "text": request["user"]}]}],
        )
        self.usage = _usage(response, {"input_tokens": "input_tokens", "output_tokens": "output_tokens",
                                       "cache_read_tokens": "cache_read_input_tokens",
                                       "cache_write_tokens": "cache_creation_input_tokens"})
        self.answered_by = getattr(response, "model", None) or self.model  # differs after a fallback
        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            raise WriterError(f"{self.model} declined the request"
                              + (f" ({details.category})" if details and details.category else ""))
        if response.stop_reason == "max_tokens":
            raise WriterError("the reply was cut off at max_tokens")
        return "".join(b.text for b in response.content if b.type == "text")


class OpenAIWriter:
    """The ``openai`` SDK's chat completions (``pip install -e ".[openai]"``).

    With base_url it talks to any server that speaks the same API: other providers
    and local servers such as Ollama, vLLM or LM Studio. The key comes from api_key,
    else the environment variable named by key_env (default OPENAI_API_KEY). The
    picture is sent at most max_edge px on its long side, and its size is stated in
    the request, but how a given model maps its coordinates to the picture is up to
    that model: check the cut parts in parts.png."""

    name = "openai"

    def __init__(self, model, *, allow_upload=False, base_url=None, api_key=None,
                 key_env="OPENAI_API_KEY", max_edge=2048, client=None):
        if not model:
            raise ValueError("choose a model for the OpenAI-compatible writer (itl: --writer openai:MODEL)")
        _need_permission(allow_upload, "OpenAIWriter")
        self.model, self.base_url, self.max_edge, self.client = model, base_url, max_edge, client
        self.api_key = api_key or os.environ.get(key_env) or (None if base_url is None else "unused")

    def view_size(self, width, height):
        return fit(width, height, self.max_edge)

    def write(self, request, picture):
        if self.client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise ImportError('the OpenAI writer needs the SDK: pip install -e ".[openai]"') from exc
            self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        url = "data:image/png;base64," + png_base64(picture)
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": request["system"]},
                      {"role": "user", "content": [{"type": "text", "text": request["user"]},
                                                   {"type": "image_url", "image_url": {"url": url}}]}],
        )
        self.usage = _usage(response, {"input_tokens": "prompt_tokens", "output_tokens": "completion_tokens"})
        self.answered_by = getattr(response, "model", None) or self.model
        choice = response.choices[0]
        if getattr(choice, "finish_reason", None) == "length":
            raise WriterError("the reply was cut off at the token limit")
        return choice.message.content or ""


class CommandWriter:
    """Any program. It gets one JSON object on stdin, {"system", "user", "schema",
    "size", "image_png_base64"}, and prints the reply on stdout. What it does with the
    picture is up to it."""

    name = "command"

    def __init__(self, command, *, max_edge=None, timeout=600):
        self.argv = shlex.split(command) if isinstance(command, str) else list(command)
        if not self.argv:
            raise ValueError("give the command to run")
        self.max_edge, self.timeout = max_edge, timeout

    def view_size(self, width, height):
        return fit(width, height, self.max_edge) if self.max_edge else (width, height)

    def write(self, request, picture):
        payload = json.dumps({**request, "image_png_base64": png_base64(picture)})
        run = subprocess.run(self.argv, input=payload, capture_output=True, text=True, timeout=self.timeout)
        if run.returncode != 0:
            raise WriterError(f"{self.argv[0]} exited with {run.returncode}: {run.stderr.strip()[-500:]}")
        return run.stdout
