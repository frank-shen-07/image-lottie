"""Cut the parts a spec names out of the picture.

A cutter has one method, ``cut(rgb, part) -> (mask, score)``, where part is a checked
spec part and mask is a bool H x W array. Part fields, in picture pixels: ``name``;
``box`` [x0, y0, x1, y1]; ``points`` [[x, y], ...] on the part; ``exclude``, points on
things to leave out; ``cut``: "best" (one cut from all points, the best-scoring mask),
"largest" (the biggest plausible mask: a whole head of hair, a whole figure) or "each"
(one cut per point, joined: scattered or long, thin parts).

The box guides the cut but is not a wall: a cut may reach :data:`ROOM` of the box's size
past it, and anything further out is dropped with a note. Three cutters:

* :class:`MobileSAM`   MobileSAM (Apache-2.0) as two ONNX files run with onnxruntime;
  the picture is embedded once and every part costs one small decoder call. Install
  with ``pip install -e ".[models]"`` and put encoder.onnx and decoder.onnx in
  ``models/mobilesam`` (see README).
* :class:`ColourFill`  NumPy only: the area of similar colour connected to each point,
  inside the box. Rough, but it needs nothing and the tests use it.
* :class:`SavedMasks`  a folder with one ``<name>.png`` per part (white = part): exact
  masks drawn by hand or saved from another tool.
"""

import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class Region:
    name: str
    mask: np.ndarray  # bool H x W
    cutter: str
    score: float | None = None

    @property
    def area(self):
        return int(self.mask.sum())

    def bbox(self):
        ys, xs = np.nonzero(self.mask)
        return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


ROOM = 0.25  # how far past its box a cut may reach, as a share of the box's size


def box_mask(part, shape, room=0.0):
    """The part's box as a mask, grown by room x its size (at least 8 px when room > 0).
    No box: everything."""
    m = np.ones(shape, bool)
    if "box" in part:
        x0, y0, x1, y1 = part["box"]
        if room:
            gx, gy = max(8, room * (x1 - x0)), max(8, room * (y1 - y0))
            x0, y0, x1, y1 = x0 - gx, y0 - gy, x1 + gx, y1 + gy
        x0, y0 = max(0, int(round(x0))), max(0, int(round(y0)))
        m[:] = False
        m[y0:max(y0, int(round(y1))), x0:max(x0, int(round(x1)))] = True
    return m


def seed_points(part):
    """The part's points, or its box's centre."""
    if part.get("points"):
        return part["points"]
    if "box" in part:
        x0, y0, x1, y1 = part["box"]
        return [[(x0 + x1) / 2, (y0 + y1) / 2]]
    return []


class ColourFill:
    """Pixels within ``tol`` of the colour under each point, joined to it, inside the box."""

    name = "colour"

    def __init__(self, tol=0.12):
        self.tol = tol

    def cut(self, rgb, part):
        h, w = rgb.shape[:2]
        inside = box_mask(part, (h, w))

        def fill(points):
            out = np.zeros((h, w), bool)
            for x, y in points:
                xi, yi = min(int(x), w - 1), min(int(y), h - 1)
                near = (np.abs(rgb - rgb[yi, xi]).max(-1) < self.tol) & inside
                out |= _flood(near, xi, yi)
            return out

        return fill(seed_points(part)) & ~fill(part.get("exclude", [])), None


def _flood(allowed, x, y):
    """The 4-connected area of allowed pixels containing (x, y)."""
    h, w = allowed.shape
    seen = np.zeros_like(allowed)
    if not allowed[y, x]:
        return seen
    queue = deque([(y, x)])
    seen[y, x] = True
    while queue:
        cy, cx = queue.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and allowed[ny, nx] and not seen[ny, nx]:
                seen[ny, nx] = True
                queue.append((ny, nx))
    return seen


def snap_to_colour(rgb, mask, steps, window=4, margin=0.8):
    """Grow a cut outward, one ring of pixels at a time for up to ``steps`` rings, by
    the pixels whose colour is clearly nearer (by ``margin``) the part's colours close
    by than the surroundings' colours close by. A model's mask often stops a few pixels
    inside the true edge, missing tips and rims; this finds them where they differ in
    colour from what is behind them, and never grows more than ``steps`` pixels."""
    from .layers import box_blur, dilate
    if steps < 1 or not mask.any() or mask.all():
        return mask
    rgb = np.asarray(rgb, np.float32)
    m = mask.copy()

    def local_mean(sel):
        weight = box_blur(sel.astype(np.float32), window)
        colour = box_blur(rgb * sel[..., None], window)
        return colour / np.maximum(weight, 1e-6)[..., None], weight > 0.02

    for _ in range(int(steps)):
        ring = dilate(m, 1) & ~m
        inside, has_in = local_mean(m)
        outside, has_out = local_mean(~dilate(m, 2))
        nearer_in = np.linalg.norm(rgb - inside, axis=-1) < margin * np.linalg.norm(rgb - outside, axis=-1)
        join = ring & has_in & has_out & nearer_in
        if not join.any():
            break
        m |= join
    return m


def fill_holes(mask, max_share=0.25):
    """Fill gaps fully enclosed by the mask (windows in a house, an eye in a face) when
    each is at most max_share of the mask's area. Bigger openings, like the middle of
    a ring, are kept."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return mask
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    sub = mask[y0:y1, x0:x1]
    gaps = np.pad(~sub, 1, constant_values=True)  # a free ring round the box joins the outside
    outside = _flood(gaps, 0, 0)
    enclosed = gaps & ~outside
    if not enclosed.any():
        return mask
    out = mask.copy()
    limit = max_share * int(sub.sum())
    seen = np.zeros_like(enclosed)
    for hy, hx in zip(*np.nonzero(enclosed)):
        if seen[hy, hx]:
            continue
        hole = _flood(enclosed, hx, hy)
        seen |= hole
        if hole.sum() <= limit:
            hy_, hx_ = np.nonzero(hole[1:-1, 1:-1])
            out[hy_ + y0, hx_ + x0] = True
    return out


class SavedMasks:
    """``folder/<name>.png`` for each part, the picture's size, white = part."""

    name = "masks"

    def __init__(self, folder):
        self.folder = Path(folder)
        if not self.folder.is_dir():
            raise FileNotFoundError(f"mask folder not found: {self.folder}")

    def cut(self, rgb, part):
        path = self.folder / f"{part['name']}.png"
        if not path.is_file():
            raise FileNotFoundError(f"no mask for part {part['name']!r}: expected {path}")
        with Image.open(path) as im:
            mask = np.asarray(im.convert("L")) > 127
        if mask.shape != rgb.shape[:2]:
            raise ValueError(f"{path} is {mask.shape[1]}x{mask.shape[0]}, the picture is "
                             f"{rgb.shape[1]}x{rgb.shape[0]}")
        return mask, None


MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)


class MobileSAM:
    """MobileSAM through onnxruntime. ``model_dir`` holds encoder.onnx and decoder.onnx."""

    name = "mobilesam"

    def __init__(self, model_dir="models/mobilesam", threads=None):
        d = Path(model_dir)
        missing = [f for f in ("encoder.onnx", "decoder.onnx") if not (d / f).exists()]
        if missing:
            raise FileNotFoundError(f"{d} lacks {', '.join(missing)} (see README: MobileSAM)")
        try:
            import onnxruntime as ort
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError('MobileSAM needs onnxruntime: pip install -e ".[models]"') from e
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = int(threads)
        prov = ["CPUExecutionProvider"]
        self.encoder = ort.InferenceSession(str(d / "encoder.onnx"), opts, providers=prov)
        self.decoder = ort.InferenceSession(str(d / "decoder.onnx"), opts, providers=prov)
        self._key = None
        self.timing = {}

    def _embed(self, rgb):
        key = (id(rgb), rgb.shape)
        if key == self._key:
            return
        t0 = time.perf_counter()
        h, w = rgb.shape[:2]
        self.k = 1024 / max(h, w)
        nh, nw = int(h * self.k + 0.5), int(w * self.k + 0.5)
        u8 = (np.clip(rgb, 0, 1) * 255).round().astype(np.uint8)
        small = np.asarray(Image.fromarray(u8).resize((nw, nh), Image.BILINEAR), np.float32)
        x = np.zeros((1024, 1024, 3), np.float32)
        x[:nh, :nw] = (small - MEAN) / STD
        self.embedding = self.encoder.run(None, {"image": x.transpose(2, 0, 1)[None]})[0]
        self.size, self._key = (h, w), key
        self.timing["encoder_s"] = round(time.perf_counter() - t0, 3)

    def cut(self, rgb, part):
        self._embed(rgb)
        rest = [(p, 0) for p in part.get("exclude", [])]  # label 0: leave out
        if "box" in part:
            x0, y0, x1, y1 = part["box"]
            rest += [([x0, y0], 2), ([x1, y1], 3)]
        points = part.get("points", [])
        mode = part.get("cut", "best")
        if mode == "each" and len(points) > 1:
            out, scores = None, []
            for p in points:
                mask, score = self._pick(*self._decode([(p, 1)] + rest), "best")
                out = mask if out is None else out | mask
                scores.append(score)
            return snap_to_colour(rgb, out, self.snap(rgb)), min(scores)
        mask, score = self._pick(*self._decode([(p, 1) for p in points] + rest), mode)
        return snap_to_colour(rgb, mask, self.snap(rgb)), score

    @staticmethod
    def snap(rgb):
        """How far a cut may grow to meet the colour edge: 0.8% of the short side, at least 3 px."""
        return max(3, round(0.008 * min(rgb.shape[:2])))

    def _decode(self, items):
        """All the decoder's masks (bool, k x H x W) and their scores for these prompts."""
        h, w = self.size
        if not any(lab in (2, 3) for _, lab in items):
            items = items + [([0, 0], -1)]  # SAM's ONNX contract: a padding point without a box
        feeds = {"image_embeddings": self.embedding,
                 "point_coords": (np.asarray([p for p, _ in items], np.float32) * self.k)[None],
                 "point_labels": np.asarray([lab for _, lab in items], np.float32)[None],
                 "mask_input": np.zeros((1, 1, 256, 256), np.float32),
                 "has_mask_input": np.zeros(1, np.float32),
                 "orig_im_size": np.array([h, w], np.float32)}
        masks, scores, _ = self.decoder.run(None, feeds)
        return masks[0] > 0, np.asarray(scores[0], float)

    @staticmethod
    def _pick(masks, scores, mode):
        """best: the top score. largest: the biggest mask scoring within 0.1 of the top."""
        if mode == "largest":
            ok = np.flatnonzero(scores >= scores.max() - 0.1)
            i = int(ok[np.argmax([masks[j].sum() for j in ok])])
        else:
            i = int(np.argmax(scores))
        return masks[i], float(scores[i])


TINTS = (("red", (230, 60, 60)), ("blue", (60, 140, 230)), ("yellow", (250, 190, 40)),
         ("green", (60, 190, 110)), ("purple", (180, 80, 220)), ("orange", (240, 120, 30)))


def overlay(rgb8, regions):
    """The picture with each cut part tinted. Returns (PIL image, {part name: colour name})."""
    out = rgb8.astype(np.float32)
    legend = {}
    for i, (name, region) in enumerate(regions.items()):
        colour, value = TINTS[i % len(TINTS)]
        out[region.mask] = 0.45 * out[region.mask] + 0.55 * np.array(value)
        legend[name] = colour
    return Image.fromarray(out.round().astype(np.uint8)), legend


def make_cutter(kind="auto", model_dir="models/mobilesam"):
    """'mobilesam', 'colour', a folder of saved masks, or 'auto': MobileSAM when it loads,
    else the colour fill. Returns (cutter, note or None); a fallback also carries the
    note as cutter.note, which the compiler reports when parts are cut."""
    if kind == "colour":
        return ColourFill(), None
    if kind in ("auto", "mobilesam"):
        try:
            return MobileSAM(model_dir), None
        except (ImportError, FileNotFoundError) as exc:
            if kind == "mobilesam":
                raise
            fallback = ColourFill()
            fallback.note = f"MobileSAM is not available ({exc}); parts are cut by colour, which is rough"
            return fallback, fallback.note
    return SavedMasks(kind), None


def cut_parts(rgb, parts, cutter, notes):
    """Regions for the checked spec parts. A cut may reach ROOM past its box; what lies
    further out is dropped and noted. An empty cut is reported and left out."""
    h, w = rgb.shape[:2]
    regions = {}
    for part in parts:
        if cutter is None:
            raise ValueError(f"part {part['name']!r} needs a cutter")
        if not part.get("points") and "box" not in part and not isinstance(cutter, SavedMasks):
            notes.append(f"part {part['name']}: no box or points to cut from; left out")
            continue
        mask, score = cutter.cut(rgb, part)
        mask = np.asarray(mask, bool)
        kept = mask & box_mask(part, (h, w), ROOM)
        dropped = int(mask.sum() - kept.sum())
        if dropped > 0.02 * max(int(mask.sum()), 1):
            notes.append(f"part {part['name']}: {100 * dropped / mask.sum():.0f}% of the cut lay well "
                         "outside its box and was dropped; if that was part of it, use a bigger box")
        mask = fill_holes(kept)
        if not mask.any():
            notes.append(f"part {part['name']}: the {cutter.name} cut is empty; left out")
            continue
        regions[part["name"]] = Region(part["name"], mask, cutter.name,
                                       None if score is None else round(score, 3))
    return regions
