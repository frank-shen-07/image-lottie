"""Validate the subset of Lottie that this engine emits and can render."""

import base64
import io
import itertools
import math

from PIL import Image


def decode_asset(a):
    prefix, data = a["p"].split(",", 1)
    if prefix != "data:image/png;base64":
        raise ValueError("expected an embedded PNG")
    with Image.open(io.BytesIO(base64.b64decode(data, validate=True))) as im:
        return im.convert("RGBA")


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _transform_errors(prop, name, start, end):
    if name in ("r", "o"):
        expected = 0 if name == "r" else 100
        if prop["a"] != 0 or prop["k"] != expected:
            yield "unsupported rotation or opacity"
        return
    if prop["a"] == 0:
        values = [prop["k"]]
    elif prop["a"] == 1 and name in ("p", "s"):
        keys = prop["k"]
        times = [k["t"] for k in keys]
        if (
            len(times) < 2
            or not all(_finite(t) for t in times)
            or times[0] != start
            or times[-1] != end
            or any(b <= a for a, b in itertools.pairwise(times))
        ):
            yield "invalid keyframe times"
        for key in keys[:-1]:
            for side in ("o", "i"):
                x, y = key[side]["x"], key[side]["y"]
                if (
                    len(x) != 1
                    or len(y) != 1
                    or not _finite(x[0])
                    or not 0 <= x[0] <= 1
                    or not _finite(y[0])
                ):
                    yield "invalid easing"
        values = [k["s"] for k in keys]
    else:
        yield "unsupported animation flag"
        return
    for v in values:
        if len(v) != 2 or not all(_finite(x) for x in v) or (name == "s" and min(v) <= 0):
            yield "invalid transform values"
            return


def check_structure(doc):
    """Return errors instead of traversing invalid fields after a failed check."""
    if not isinstance(doc, dict):
        return ["expected a JSON object"]
    errors = [
        f"missing top-level {k}"
        for k in ("v", "fr", "ip", "op", "w", "h", "layers", "assets")
        if k not in doc
    ]
    if errors:
        return errors
    if (
        doc.get("ddd", 0) != 0
        or doc["ip"] != 0
        or type(doc["ip"]) is not int
        or any(type(doc[k]) is not int or doc[k] <= 0 for k in ("op", "w", "h", "fr"))
    ):
        errors.append("expected 2D frames from 0, positive integer dimensions, fps and duration")
    if not all(isinstance(doc[k], list) and doc[k] for k in ("layers", "assets")):
        return errors + ["expected nonempty layers and assets"]
    ids = set()
    for i, a in enumerate(doc["assets"]):
        try:
            if a["id"] in ids:
                errors.append(f"duplicate asset {a['id']}")
            ids.add(a["id"])
            if decode_asset(a).size != (a["w"], a["h"]):
                errors.append(f"asset {i}: incorrect dimensions")
        except (KeyError, TypeError, ValueError, OSError, AttributeError) as exc:
            errors.append(f"asset {i}: {exc}")
    for i, layer in enumerate(doc["layers"]):
        if not isinstance(layer, dict) or not isinstance(layer.get("ks"), dict):
            errors.append(f"layer {i}: missing transform")
            continue
        if (
            layer.get("ty") != 2
            or not isinstance(layer.get("refId"), str)
            or layer["refId"] not in ids
        ):
            errors.append(f"layer {i}: expected image with known refId")
        if any(
            layer.get(key, default) != default
            for key, default in (
                ("ddd", 0),
                ("ip", 0),
                ("op", doc["op"]),
                ("st", 0),
                ("sr", 1),
                ("bm", 0),
            )
        ):
            errors.append(f"layer {i}: unsupported layer options")
        for name in ("a", "p", "s", "r", "o"):
            try:
                errors.extend(
                    f"layer {i}: {name}: {err}"
                    for err in _transform_errors(layer["ks"][name], name, doc["ip"], doc["op"])
                )
            except (KeyError, TypeError, IndexError, ValueError) as exc:
                errors.append(f"layer {i}: {name}: {exc}")
    return errors
