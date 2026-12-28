"""Independent checks for the Lottie documents the engine writes.

This module reads only the document. It does not import the compiler, the moves or
the exporter, so a bug in them cannot hide itself here.

* structure  the supported subset: image (ty 2) and null (ty 3) layers, parenting,
             anchor / position / scale / rotation / opacity with linear or cubic
             keyframes, embedded PNGs. Anything else is an error, never ignored.
* render     a back-to-front reference renderer of that subset (parent chains,
             rotation, scale, opacity), bilinear, straight alpha
* rest       frame 0 against the input, 8-bit exact: every move starts at rest
* loop       every layer's world transform at op (the exclusive end) equals frame 0
* holes      the lowest alpha of every displayed frame in [ip, op) (255 = no hole)
* player     optionally, rlottie frames against the reference (PSNR)
"""

import base64
import io
import itertools
import math

import numpy as np
from PIL import Image

DOC_KEYS = {"v", "fr", "ip", "op", "w", "h", "nm", "ddd", "assets", "layers", "markers"}
LAYER_KEYS = {"ddd", "ind", "ty", "nm", "refId", "sr", "ks", "ao", "ip", "op", "st", "bm", "parent"}
ASSET_KEYS = {"id", "w", "h", "u", "p", "e"}
KEY_KEYS = {"t", "s", "o", "i"}


def _finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def decode_asset(a):
    prefix, data = a["p"].split(",", 1)
    if prefix != "data:image/png;base64":
        raise ValueError("expected an embedded PNG")
    with Image.open(io.BytesIO(base64.b64decode(data, validate=True))) as im:
        return im.convert("RGBA")


def _values_ok(name, v):
    arr = v if isinstance(v, list) else [v]
    if not all(_finite(x) for x in arr):
        return "values must be finite numbers"
    if name in ("a", "p", "s") and len(arr) != 2:
        return "expected two values"
    if name in ("r", "o") and len(arr) != 1:
        return "expected one value"
    if name == "s" and min(arr) <= 0:
        return "scale must be positive"
    if name == "o" and not 0 <= arr[0] <= 100:
        return "opacity must be 0-100"
    return None


def _prop_errors(prop, name, start, end):
    if not isinstance(prop, dict) or set(prop) - {"a", "k"} or prop.get("a") not in (0, 1):
        return ["expected {a: 0 or 1, k: ...}"]
    if prop["a"] == 0:
        err = _values_ok(name, prop["k"])
        return [err] if err else []
    ks = prop["k"]
    if not isinstance(ks, list) or len(ks) < 2 or not all(isinstance(k, dict) for k in ks):
        return ["expected at least two keyframes"]
    errors = []
    times = [k.get("t") for k in ks]
    if (not all(type(t) is int for t in times) or times[0] != start or times[-1] != end
            or any(b <= a for a, b in itertools.pairwise(times))):
        errors.append("keyframe times must be integers rising from ip to op")
    for k in ks:
        extra = set(k) - KEY_KEYS
        if extra:
            errors.append(f"unsupported keyframe fields {sorted(extra)}")
        err = _values_ok(name, k.get("s"))
        if err:
            errors.append(err)
    for k in ks[:-1]:
        for side in ("o", "i"):
            hd = k.get(side)
            try:
                x, y = hd["x"], hd["y"]
                good = (len(x) == 1 and len(y) == 1 and _finite(x[0]) and 0 <= x[0] <= 1
                        and _finite(y[0]))
            except (TypeError, KeyError):
                good = False
            if not good:
                errors.append("invalid easing handles")
    return sorted(set(errors))


def check_structure(doc):
    """A list of errors; empty when the document is inside the supported subset."""
    if not isinstance(doc, dict):
        return ["expected a JSON object"]
    errors = [f"missing top-level {k}" for k in ("v", "fr", "ip", "op", "w", "h", "layers", "assets")
              if k not in doc]
    if errors:
        return errors
    errors += [f"unsupported top-level field {k!r}" for k in sorted(set(doc) - DOC_KEYS)]
    if (doc.get("ddd", 0) != 0 or type(doc["ip"]) is not int or doc["ip"] != 0
            or any(type(doc[k]) is not int or doc[k] <= 0 for k in ("op", "w", "h", "fr"))):
        errors.append("expected 2D frames from 0 and positive integer size, fps and duration")
        return errors
    if not isinstance(doc["layers"], list) or not doc["layers"] or not isinstance(doc["assets"], list):
        return errors + ["expected a nonempty layer list and an asset list"]
    ids = set()
    for i, a in enumerate(doc["assets"]):
        try:
            errors += [f"asset {i}: unsupported field {k!r}" for k in sorted(set(a) - ASSET_KEYS)]
            if a["id"] in ids:
                errors.append(f"asset {i}: duplicate id {a['id']!r}")
            ids.add(a["id"])
            if decode_asset(a).size != (a["w"], a["h"]):
                errors.append(f"asset {i}: size does not match its PNG")
        except (KeyError, TypeError, ValueError, OSError, AttributeError) as exc:
            errors.append(f"asset {i}: {exc}")
    inds = {}
    for i, lay in enumerate(doc["layers"]):
        if not isinstance(lay, dict) or not isinstance(lay.get("ks"), dict):
            errors.append(f"layer {i}: missing transform")
            continue
        errors += [f"layer {i}: unsupported field {k!r}" for k in sorted(set(lay) - LAYER_KEYS)]
        if lay.get("ty") == 2:
            if lay.get("refId") not in ids:
                errors.append(f"layer {i}: an image layer needs a known refId")
        elif lay.get("ty") == 3:
            if "refId" in lay:
                errors.append(f"layer {i}: a null layer has no refId")
        else:
            errors.append(f"layer {i}: unsupported layer type {lay.get('ty')!r}")
        if type(lay.get("ind")) is not int or lay["ind"] in inds:
            errors.append(f"layer {i}: ind must be a unique integer")
        inds[lay.get("ind")] = i
        for key, default in (("ddd", 0), ("ip", 0), ("op", doc["op"]), ("st", 0), ("sr", 1),
                             ("bm", 0), ("ao", 0)):
            if lay.get(key, default) != default:
                errors.append(f"layer {i}: unsupported {key} {lay.get(key)!r}")
        ks = lay["ks"]
        errors += [f"layer {i}: unsupported transform {k!r}" for k in sorted(set(ks) - set("apsro"))]
        for name in "apsro":
            if name not in ks:
                errors.append(f"layer {i}: missing transform {name}")
                continue
            errors += [f"layer {i} {name}: {e}" for e in _prop_errors(ks[name], name, doc["ip"], doc["op"])]
    for i, lay in enumerate(doc["layers"]):
        seen, p = set(), lay.get("parent") if isinstance(lay, dict) else None
        while p is not None:
            if p not in inds:
                errors.append(f"layer {i}: unknown parent {p!r}")
                break
            if p in seen:
                errors.append(f"layer {i}: parent cycle")
                break
            seen.add(p)
            p = doc["layers"][inds[p]].get("parent")
    return errors


# -- reference renderer ----------------------------------------------------------------


def _ease(x, o, i):
    """Bezier time curve, inverted by bisection (independent of any easing in the engine)."""
    x1, y1, x2, y2 = o["x"][0], o["y"][0], i["x"][0], i["y"][0]
    lo, hi = 0.0, 1.0
    for _ in range(50):
        t = (lo + hi) / 2
        bx = 3 * (1 - t) ** 2 * t * x1 + 3 * (1 - t) * t * t * x2 + t**3
        lo, hi = (t, hi) if bx < x else (lo, t)
    t = (lo + hi) / 2
    return 3 * (1 - t) ** 2 * t * y1 + 3 * (1 - t) * t * t * y2 + t**3


def value_at(prop, frame):
    if prop["a"] == 0:
        return np.atleast_1d(np.array(prop["k"], float))
    ks = prop["k"]
    if frame <= ks[0]["t"]:
        return np.atleast_1d(np.array(ks[0]["s"], float))
    for a, b in itertools.pairwise(ks):
        if frame <= b["t"]:
            sa, sb = np.array(a["s"], float), np.array(b["s"], float)
            if frame == b["t"]:
                return np.atleast_1d(sb)
            return np.atleast_1d(sa + _ease((frame - a["t"]) / (b["t"] - a["t"]), a["o"], a["i"]) * (sb - sa))
    return np.atleast_1d(np.array(ks[-1]["s"], float))


def _local(lay, frame):
    ks = lay["ks"]
    a, p = value_at(ks["a"], frame)[:2], value_at(ks["p"], frame)[:2]
    s = value_at(ks["s"], frame)[:2] / 100
    r = math.radians(float(value_at(ks["r"], frame)[0]))
    rs = np.array([[math.cos(r) * s[0], -math.sin(r) * s[1]], [math.sin(r) * s[0], math.cos(r) * s[1]]])
    m = np.eye(3)
    m[:2, :2] = rs
    m[:2, 2] = p - rs @ a
    return m


def world_matrices(doc, frame):
    by_ind = {lay["ind"]: lay for lay in doc["layers"]}
    cache = {}

    def world(lay):
        if lay["ind"] not in cache:
            m = _local(lay, frame)
            if lay.get("parent") is not None:
                m = world(by_ind[lay["parent"]]) @ m
            cache[lay["ind"]] = m
        return cache[lay["ind"]]

    return {lay["ind"]: world(lay) for lay in doc["layers"]}


def render(doc, images, frame, scale=1.0):
    """One frame as a PIL RGBA image, scale < 1 for a smaller preview."""
    size = (max(1, round(doc["w"] * scale)), max(1, round(doc["h"] * scale)))
    canvas = Image.new("RGBA", size)
    zoom = np.diag([scale, scale, 1.0])
    mats = world_matrices(doc, frame)
    for lay in reversed(doc["layers"]):
        if lay["ty"] != 2:
            continue
        opacity = float(value_at(lay["ks"]["o"], frame)[0]) / 100
        if opacity <= 0:
            continue
        inv = np.linalg.inv(zoom @ mats[lay["ind"]])
        im = images[lay["refId"]].transform(size, Image.AFFINE, tuple(inv[:2].ravel()),
                                            resample=Image.BILINEAR)
        if opacity < 1:
            im.putalpha(im.getchannel("A").point(lambda v: round(v * opacity)))
        canvas = Image.alpha_composite(canvas, im)
    return canvas


def decode_images(doc):
    return {a["id"]: decode_asset(a) for a in doc["assets"]}


def inspect(doc, source_rgb, *, player=None, on_frame=None):
    """Run every check. source_rgb: uint8 H x W x 3. on_frame(f, image) sees each
    rendered frame (the player's when a player is given). Returns a dict."""
    errors = check_structure(doc)
    if errors:
        return {"structure": errors, "passed": False}
    images = decode_images(doc)
    src = np.asarray(source_rgb, np.int16)
    out = {"structure": [], "frames": doc["op"]}
    if src.shape[:2] != (doc["h"], doc["w"]):
        out["rest_error"] = None
    first = np.asarray(render(doc, images, doc["ip"]), np.int16)
    if src.shape[:2] == (doc["h"], doc["w"]):
        out["rest_error"] = int(np.abs(first[..., :3] - src).max())
    m0, m1 = world_matrices(doc, doc["ip"]), world_matrices(doc, doc["op"])
    out["loop_error"] = round(max(float(np.abs(m0[k] - m1[k]).max()) for k in m0), 6)
    min_alpha, psnrs = 255, []
    if player is not None:
        if (player.lottie_animation_get_framerate() != doc["fr"]
                or tuple(player.lottie_animation_get_size()) != (doc["w"], doc["h"])
                or player.lottie_animation_get_totalframe() not in (doc["op"], doc["op"] + 1)):
            raise ValueError("player metadata does not match the document")
        out["player_min_alpha"] = 255
    for f in range(doc["ip"], doc["op"]):
        ref = render(doc, images, f)
        min_alpha = min(min_alpha, ref.getextrema()[3][0])
        shown = ref
        if player is not None:
            shown = player.render_pillow_frame(frame_num=f).convert("RGBA")
            out["player_min_alpha"] = min(out["player_min_alpha"], shown.getextrema()[3][0])
            diff = np.asarray(shown.convert("RGB"), float) - np.asarray(ref.convert("RGB"), float)
            psnrs.append(10 * math.log10(255**2 / max(float((diff**2).mean()), 1e-9)))
        if on_frame is not None:
            on_frame(f, shown)
    out["min_alpha"] = int(min_alpha)
    if psnrs:
        out["player_psnr_min"] = round(min(psnrs), 2)
        out["player_psnr_median"] = round(float(np.median(psnrs)), 2)
    out["passed"] = out["rest_error"] == 0 and out["min_alpha"] == 255 and out["loop_error"] < 1e-6
    return out
