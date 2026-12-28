"""Picture (and optionally a prompt) in, Lottie out: the whole pipeline in one place.

    from image_lottie import AnthropicWriter, animate
    run = animate("photo.png", "let the boat bob gently",
                  writer=AnthropicWriter(allow_upload=True))
    run.save("boat.json")                       # the Lottie file alone
    run.save_run(run_folder("outputs", "boat"))  # or everything itl writes
    print(run.check["passed"], run.report["notes"])

Steps:

1. writer   a writer turns the request (the prompt, and on a revision the previous
            spec) into a reply: a motion spec with the parts to cut. With no writer
            and no prompt the default spec runs: a camera move, which works on any
            picture with no model at all.
2. spec     the reply is checked and clamped (:func:`image_lottie.spec.normalise`).
3. parts    a cutter cuts each named part (:mod:`image_lottie.parts`).
4. compile  moves become a layer plan (:mod:`image_lottie.compose`); only a camera
            move reads depth (:mod:`image_lottie.depth`).
5. export   the plan becomes Lottie (:mod:`image_lottie.export`).
6. check    the independent checks run on the document (:mod:`image_lottie.check`).

A :class:`Scene` keeps the picture, the cut parts and the depth map, so changing the
motion reuses them: :func:`compile_spec` on the same scene recomputes only the layers,
fills and zoom that depend on the new moves.
"""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from . import spec as specs
from .check import inspect
from .compose import compile_plan
from .depth import RowGuess, nearness
from .export import plan_to_lottie
from .parts import cut_parts, overlay
from .preview import save_gif
from .writer import WriterError, build_look_request, build_request, parse_reply


def encode(document):
    return json.dumps(document, separators=(",", ":"), allow_nan=False)


def load_picture(image):
    """Opaque RGB as uint8 H x W x 3, from a path, a PIL image or an array."""
    if isinstance(image, np.ndarray):
        return np.ascontiguousarray(image[..., :3]).astype(np.uint8)
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"), np.uint8)
    with Image.open(image) as im:
        return np.asarray(im.convert("RGB"), np.uint8)


class Scene:
    """A picture with its cut parts and depth, kept for repeated compiles.

    cutter: cuts the parts a spec names (:func:`image_lottie.parts.make_cutter`).
    depth: a depth source for camera moves (default: the row guess).
    filler: paints the holes moving parts leave (:func:`image_lottie.fill.make_filler`;
    default: the smooth fill). A cutter or filler with a ``note`` (as the factories
    give when they fall back) has it reported whenever parts are cut."""

    def __init__(self, image, *, cutter=None, depth=None, filler=None):
        self.rgb8 = load_picture(image)
        self.rgb = self.rgb8.astype(np.float32) / 255
        self.height, self.width = self.rgb8.shape[:2]
        self.cutter, self.depth, self.filler = cutter, depth, filler
        self._parts, self._near = {}, None

    def regions(self, parts, notes):
        """Cut parts that are not cut yet (cached by name, box and points)."""
        out = {}
        for part in parts:
            key = json.dumps(part, sort_keys=True)
            if key not in self._parts:
                self._parts[key] = cut_parts(self.rgb, [part], self.cutter, notes).get(part["name"])
            if self._parts[key] is not None:
                out[part["name"]] = self._parts[key]
            else:
                notes.append(f"part {part['name']}: nothing was cut; its moves are left out")
        return out

    # The scene is itself a depth source that estimates once and keeps the result.
    @property
    def name(self):
        return getattr(self.depth, "name", "given") if self.depth is not None else RowGuess.name

    @property
    def note(self):
        return getattr(self.depth, "note", None)

    def estimate(self, rgb):
        if self._near is None:
            self._near = nearness(rgb, self.depth if self.depth is not None else RowGuess())
        return self._near


@dataclass
class Result:
    document: dict
    report: dict
    spec: dict
    check: dict = field(default_factory=dict)
    reply: dict | None = None  # the writer's reply, in picture pixels (for --revise)
    request: dict | None = None
    regions: dict = field(default_factory=dict)  # the cut parts, {name: Region}
    writer: dict | None = None  # who wrote the spec: name, model, calls and token usage when known
    first_reply: dict | None = None  # with look: the reply before the writer saw its cuts
    seconds: float | None = None  # how long the compile (or the whole animate) took
    preview: list = field(default_factory=list, repr=False)  # with preview=: the GIF's frames
    picture: np.ndarray | None = field(default=None, repr=False)  # the input, for parts.png

    def save(self, path):
        Path(path).write_text(encode(self.document), encoding="utf-8")

    def run_report(self):
        """What report.json holds: the compile report with the checks, the time taken
        and, when there was one, the writer."""
        report = {**self.report, "check": {k: v for k, v in self.check.items() if k != "structure"}}
        if self.seconds is not None:
            report["seconds"] = {"total": self.seconds}
        if self.writer:
            report["writer"] = self.writer
        return report

    def save_run(self, target):
        """Write everything a run keeps to target (see :func:`run_paths`): the animation,
        the spec (which ``previous=`` reads back), report.json, and when they apply
        spec-first.json (after a look), parts.png (when parts were cut) and the preview
        GIF (with ``preview=``, if the file is well formed). Returns {kind: path} for
        the files written."""
        paths = run_paths(target)
        paths["animation"].parent.mkdir(parents=True, exist_ok=True)

        def dump(kind, data, indent):
            paths[kind].write_text(json.dumps(data, indent=indent) + "\n", encoding="utf-8")
            return kind

        self.save(paths["animation"])
        written = ["animation", dump("spec", self.reply or self.spec, 1)]
        if self.first_reply is not None:
            written.append(dump("spec_first", self.first_reply, 1))
        written.append(dump("report", self.run_report(), 2))
        if self.regions and self.picture is not None:
            overlay(self.picture, self.regions)[0].save(paths["parts"])
            written.append("parts")
        if self.preview and not self.check.get("structure"):
            save_gif(paths["preview"], self.preview, self.document["fr"])
            written.append("preview")
        return {kind: paths[kind] for kind in written}


def run_paths(target):
    """Where :meth:`Result.save_run` writes. A target ending in .json is the animation,
    with the rest beside it (x.spec.json, x.report.json, x.gif, ...); any other target is
    a folder holding animation.json, spec.json, report.json, preview.gif, parts.png and
    spec-first.json."""
    target = Path(target)
    if target.suffix.lower() == ".json":
        side = target.with_suffix
        return {"animation": target, "spec": side(".spec.json"), "spec_first": side(".spec-first.json"),
                "report": side(".report.json"), "parts": side(".parts.png"), "preview": side(".gif")}
    return {"animation": target / "animation.json", "spec": target / "spec.json",
            "spec_first": target / "spec-first.json", "report": target / "report.json",
            "parts": target / "parts.png", "preview": target / "preview.gif"}


def run_folder(parent, name):
    """Make a new folder parent/name, adding -2, -3, ... rather than reuse one."""
    folder, index = Path(parent) / name, 1
    while folder.exists():
        index += 1
        folder = Path(parent) / f"{name}-{index}"
    folder.mkdir(parents=True)
    return folder


def compile_spec(scene, spec, *, fps=30, tau=0.25, frames=None, check=True, on_frame=None, preview=None):
    """Check a spec and compile it on a scene (or a picture path). frames overrides
    duration_s. preview: keep each checked frame, at most this many pixels on its long
    side, for the GIF :meth:`Result.save_run` writes. Returns a Result; its report is
    deterministic (the time taken is in Result.seconds)."""
    start = time.perf_counter()
    if not isinstance(scene, Scene):
        scene = Scene(scene)
    if not isinstance(fps, int) or isinstance(fps, bool) or fps <= 0:
        raise ValueError("fps must be a positive integer")
    clean, notes = specs.normalise(spec, scene.width, scene.height)
    if frames is not None:
        if not isinstance(frames, int) or not 30 <= frames <= 300:
            raise ValueError("frames must be an integer from 30 to 300")
        clean["duration_s"] = round(frames / fps, 4)
    n = frames or max(2, round(clean["duration_s"] * fps))
    regions = scene.regions(clean["parts"], notes)
    if regions:  # how parts were cut and filled matters only when there are parts
        notes[:0] = [n for n in (getattr(scene.cutter, "note", None), getattr(scene.filler, "note", None)) if n]
    plan, report, plan_notes = compile_plan(scene.rgb, clean, regions, fps=fps, frames=n,
                                            depth=scene, filler=scene.filler)
    doc, stats = plan_to_lottie(plan, tau=tau)
    report = {"spec": clean, "notes": notes + plan_notes, "canvas": [scene.width, scene.height],
              "frames": n, "fps": fps, "tau": tau,
              "cut": [{"name": r.name, "pixels": r.area, "cutter": r.cutter, "score": r.score}
                      for r in regions.values()],
              **report, "export": stats}
    result = Result(doc, report, clean, regions=regions, picture=scene.rgb8)
    if check:
        hook = on_frame
        if preview:
            def hook(frame, im):
                small = im.convert("RGB")
                small.thumbnail((preview, preview), Image.Resampling.LANCZOS)
                result.preview.append(small)
                if on_frame is not None:
                    on_frame(frame, im)
        result.check = inspect(doc, scene.rgb8, on_frame=hook)
    result.seconds = round(time.perf_counter() - start, 3)
    return result


def _ask(writer, request, picture):
    """One writer call: (reply text, token usage of this call)."""
    try:
        text = writer.write(request, picture)
    except (WriterError, PermissionError):
        raise
    except Exception as exc:  # an SDK or network error: report it as the writer's
        raise WriterError(f"{getattr(writer, 'name', 'writer')}: {type(exc).__name__}: {exc}") from exc
    return text, dict(getattr(writer, "usage", None) or {})


def animate(image, prompt=None, *, writer=None, previous=None, cutter=None, depth=None,
            scene=None, fps=30, tau=0.25, frames=None, on_frame=None, look=False, preview=None):
    """Run one prompt (or one revision) and check the result.

    writer: turns the prompt into a spec (:mod:`image_lottie.writer`). Without a writer
    and prompt, the default camera spec runs. previous: an earlier reply (a dict, JSON
    text or a .json path); prompt is then the person's comment on it. scene: reuse a
    Scene (its cutter and depth win over the arguments). look: after the first reply,
    show the writer its parts as cut (tinted) once, so it can fix boxes and points; one
    more writer call. preview: as for :func:`compile_spec`."""
    start = time.perf_counter()
    scene = scene or Scene(image, cutter=cutter, depth=depth)
    if isinstance(previous, (str, Path)) and not str(previous).lstrip().startswith("{"):
        previous = Path(previous).read_text(encoding="utf-8")
    previous = parse_reply(previous) if previous is not None else None
    request = writer_info = first = None
    if writer is None:
        if prompt:
            raise ValueError("a prompt needs a writer (or give the reply directly)")
        reply = previous or specs.default_spec()
    else:
        vw, vh = writer.view_size(scene.width, scene.height)
        k = scene.width / vw  # view pixels -> picture pixels
        asked = prompt or "Animate this picture gently."
        request = build_request((vw, vh), asked, specs.rescale(previous, 1 / k) if previous else None)

        def at_view(im):
            return im if (vw, vh) == (scene.width, scene.height) else im.resize((vw, vh), Image.LANCZOS)

        def answer(req, im, earlier):
            text, used = _ask(writer, req, at_view(im))
            out = specs.rescale(parse_reply(text), k)
            if earlier and not out.get("parts") and earlier.get("parts"):
                out["parts"] = earlier["parts"]  # a revision that kept the parts
            return out, used

        reply, usage = answer(request, Image.fromarray(scene.rgb8), previous)
        calls = 1
        if look and reply.get("parts"):
            regions = scene.regions(specs.normalise(reply, scene.width, scene.height)[0]["parts"], [])
            if regions:
                image, legend = overlay(scene.rgb8, regions)
                first = reply
                look_request = build_look_request((vw, vh), asked, specs.rescale(reply, 1 / k), legend)
                reply, more = answer(look_request, image, first)
                usage = {key: usage.get(key, 0) + more.get(key, 0) for key in usage.keys() | more.keys()}
                calls = 2
        writer_info = {"name": getattr(writer, "name", type(writer).__name__), "calls": calls}
        if getattr(writer, "answered_by", None):
            writer_info["model"] = writer.answered_by
        if usage:
            writer_info["usage"] = usage
    result = compile_spec(scene, reply, fps=fps, tau=tau, frames=frames, on_frame=on_frame, preview=preview)
    result.reply, result.request, result.writer, result.first_reply = reply, request, writer_info, first
    result.seconds = round(time.perf_counter() - start, 3)
    return result
