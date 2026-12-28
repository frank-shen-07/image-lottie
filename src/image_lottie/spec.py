"""The motion spec: what a writer (a model, a person or a saved file) produces.

    {"duration_s": 4,
     "parts": [{"name": "boat", "box": [410, 300, 620, 420], "points": [[500, 360]]}],
     "moves": [{"target": "boat", "type": "move", "dx": 18, "cycles": 2},
               {"target": "all", "type": "camera", "path": "float"}]}

* ``parts`` name the pieces that move. A cutter (:mod:`image_lottie.parts`) cuts each
  one from its box and points, in picture pixels.
* ``moves`` each name a ``target`` (a part, or ``"all"`` for the whole picture), a
  ``type`` from :data:`image_lottie.moves.MOVES` and that move's numbers.

:func:`normalise` checks and clamps any spec, whatever was written, so the compiler's
guarantees hold (the exact picture at frame 0, a closed loop, no holes). Everything it
changes is reported as a note.
"""

import copy
import math

from .moves import MOVES, Choice, Num

DURATION = (1.0, 10.0, 3.0)  # low, high, default seconds


class SpecError(ValueError):
    """The spec cannot be compiled at all (as opposed to being clamped)."""


def default_spec(path="float"):
    """What runs with no prompt: a camera move, which works on any picture."""
    return {"duration_s": DURATION[2], "moves": [{"target": "all", "type": "camera", "path": path}]}


def _number(raw, spec, where, notes):
    if raw is None:
        if spec.nullable:
            return None
        return spec.default
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
        notes.append(f"{where}: {raw!r} is not a number; using {spec.default}")
        return spec.default
    v = min(max(float(raw), spec.low), spec.high)
    if v != raw:
        notes.append(f"{where}: {raw:g} -> {v:g} (allowed {spec.low:g} to {spec.high:g})")
    return int(round(v)) if spec.integer else v


def _params(move, raw, where, notes):
    out = {}
    for key, spec in move.params.items():
        if isinstance(spec, Choice):
            v = raw.get(key, spec.default)
            if v not in spec.options:
                notes.append(f"{where}.{key}: {v!r} is not one of {', '.join(spec.options)}; "
                             f"using {spec.default}")
                v = spec.default
            out[key] = v
        else:
            out[key] = _number(raw.get(key), spec, f"{where}.{key}", notes)
    for key in sorted(set(raw) - set(move.params) - {"type", "target"}):
        notes.append(f"{where}: {move.name} has no field {key!r}; ignored")
    return out


CUTS = ("best", "largest", "each")  # see image_lottie.parts


def _part(raw, i, width, height, notes):
    where = f"parts[{i}]"
    if not isinstance(raw, dict) or not isinstance(raw.get("name"), str) or not raw["name"].strip():
        notes.append(f"{where}: a part needs a name; dropped")
        return None
    name = raw["name"].strip()
    out = {"name": name}
    box = raw.get("box")
    if box is not None:
        try:
            x0, y0, x1, y1 = (float(v) for v in box)
            if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
                raise ValueError
        except (TypeError, ValueError):
            notes.append(f"{where} {name}: box must be [x0, y0, x1, y1]; ignored")
        else:
            x0, x1 = sorted((min(max(x0, 0), width), min(max(x1, 0), width)))
            y0, y1 = sorted((min(max(y0, 0), height), min(max(y1, 0), height)))
            if x1 - x0 >= 1 and y1 - y0 >= 1:
                out["box"] = [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)]
            else:
                notes.append(f"{where} {name}: the box is empty inside the picture; ignored")
    for key in ("points", "exclude"):
        points = []
        for p in raw.get(key) or []:
            try:
                x, y = (float(v) for v in p)
            except (TypeError, ValueError):
                continue
            if math.isfinite(x) and math.isfinite(y):
                points.append([round(min(max(x, 0), width - 1), 1), round(min(max(y, 0), height - 1), 1)])
        if points:
            out[key] = points[:8]
    cut = raw.get("cut", "best")
    if cut not in CUTS:
        notes.append(f"{where} {name}: cut {cut!r} is not one of {', '.join(CUTS)}; best is used")
        cut = "best"
    if cut != "best":
        out["cut"] = cut
    front = raw.get("front", False)
    if not isinstance(front, bool):
        notes.append(f"{where} {name}: front must be true or false; false is used")
        front = False
    if front:
        out["front"] = True
    for key in sorted(set(raw) - {"name", "box", "points", "exclude", "cut", "front"}):
        notes.append(f"{where} {name}: unknown field {key!r}; ignored")
    return out


def normalise(spec, width, height):
    """Return (clean spec, notes). Raises SpecError when nothing can be animated."""
    if not isinstance(spec, dict):
        raise SpecError("the spec must be a JSON object")
    notes = []
    lo, hi, default = DURATION
    duration = _number(spec.get("duration_s"), Num(default, lo, hi), "duration_s", notes)

    parts, names = [], set()
    raw_parts = spec.get("parts") or []
    if not isinstance(raw_parts, list):
        raise SpecError("parts must be a list")
    for i, raw in enumerate(raw_parts):
        part = _part(raw, i, width, height, notes)
        if part is None:
            continue
        if part["name"] in names or part["name"] == "all":
            notes.append(f"parts[{i}]: the name {part['name']!r} is taken; dropped")
            continue
        names.add(part["name"])
        parts.append(part)

    moves, cameras = [], 0
    raw_moves = spec.get("moves")
    if not isinstance(raw_moves, list):
        raise SpecError("the spec needs a list of moves")
    for i, raw in enumerate(raw_moves):
        where = f"moves[{i}]"
        if not isinstance(raw, dict):
            notes.append(f"{where}: not an object; dropped")
            continue
        move = MOVES.get(raw.get("type"))
        if move is None:
            notes.append(f"{where}: unknown move {raw.get('type')!r} "
                         f"(moves: {', '.join(MOVES)}); dropped")
            continue
        target = raw.get("target", "all")
        if target != "all" and target not in names:
            notes.append(f"{where}: no part named {target!r}; dropped")
            continue
        if (target == "all" and not move.on_all) or (target != "all" and not move.on_parts):
            notes.append(f"{where}: {move.name} cannot target "
                         f"{'the whole picture' if target == 'all' else 'a part'}; dropped")
            continue
        if move.layered:
            cameras += 1
            if cameras > 1:
                notes.append(f"{where}: only one camera move is used; dropped")
                continue
        where = f"{where} {move.name} {target}"
        p = move.cap(_params(move, raw, where, notes), width, height, notes, where)
        moves.append({"target": target, "type": move.name, **p})
    if not moves:
        raise SpecError("the spec has no move that can be compiled"
                        + (f" ({'; '.join(notes)})" if notes else ""))
    used = {m["target"] for m in moves} | {p["name"] for p in parts if p.get("front")}
    for part in parts:
        if part["name"] not in used:
            notes.append(f"part {part['name']}: no move targets it and it is not front; not cut")
    parts = [p for p in parts if p["name"] in used]
    for key in sorted(set(spec) - {"duration_s", "parts", "moves"}):
        notes.append(f"unknown field {key!r}; ignored")
    return {"duration_s": duration, "parts": parts, "moves": moves}, notes


def rescale(spec, k):
    """The spec with every picture-pixel number multiplied by k (for a picture sent at
    another size). Unknown fields are kept as they are."""
    out = copy.deepcopy(spec)
    for part in out.get("parts") or []:
        if not isinstance(part, dict):
            continue
        if isinstance(part.get("box"), list):
            part["box"] = [_mul(v, k) for v in part["box"]]
        for key in ("points", "exclude"):
            if isinstance(part.get(key), list):
                part[key] = [[_mul(v, k) for v in p] if isinstance(p, list) else p for p in part[key]]
    for m in out.get("moves") or []:
        move = MOVES.get(m.get("type")) if isinstance(m, dict) else None
        for key, p in (move.params.items() if move else ()):
            if isinstance(p, Num) and p.px and key in m:
                m[key] = _mul(m[key], k)
    return out


def _mul(v, k):
    return round(v * k, 1) if isinstance(v, (int, float)) and not isinstance(v, bool) else v


def schema():
    """JSON Schema for structured output (strict: every object closes its properties).
    Ranges are given in descriptions; :func:`normalise` enforces them."""

    def field(spec):
        if isinstance(spec, Choice):
            return {"type": "string", "enum": list(spec.options), "description": spec.doc}
        kind = "integer" if spec.integer else "number"
        doc = f"{spec.doc} ({spec.low:g} to {spec.high:g})".strip()
        return {"type": [kind, "null"] if spec.nullable else kind, "description": doc}

    def move_schema(move):
        props = {"type": {"type": "string", "const": move.name},
                 "target": {"type": "string", "description": ('"all"' if move.on_all else "") +
                            (" or a part name" if move.on_parts else "")}}
        props.update({k: field(v) for k, v in move.params.items()})
        return {"type": "object", "description": move.summary, "properties": props,
                "required": ["type", "target"], "additionalProperties": False}

    point = {"type": "array", "items": {"type": "number"}, "description": "[x, y] px"}
    part = {"type": "object", "additionalProperties": False, "required": ["name", "box"],
            "properties": {"name": {"type": "string"},
                           "box": {"type": "array", "items": {"type": "number"},
                                   "description": "[x0, y0, x1, y1] px round the part"},
                           "points": {"type": "array", "items": point,
                                      "description": "1-6 points on the part, never on an edge"},
                           "exclude": {"type": "array", "items": point,
                                       "description": "points on things to leave out of the part"},
                           "cut": {"type": "string", "enum": list(CUTS),
                                   "description": "best: one cut from all points; largest: the biggest "
                                                  "plausible cut; each: one cut per point, joined"},
                           "front": {"type": "boolean",
                                     "description": "draw above the other parts, moving or not (what a "
                                                    "moving part passes behind)"}}}
    return {"type": "object", "additionalProperties": False, "required": ["duration_s", "parts", "moves"],
            "properties": {"duration_s": {"type": "number", "description": "seconds per loop (1 to 10)"},
                           "parts": {"type": "array", "items": part},
                           "moves": {"type": "array", "items": {"anyOf": [move_schema(m) for m in MOVES.values()]}}}}
