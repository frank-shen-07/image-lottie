"""Compile a checked spec and its cut parts into a layer plan.

The plan, bottom to top:

1. A root null ``all`` when the whole picture moves (a rigid move on ``"all"``, or a
   camera move). It zooms in, frame by frame, only as far as needed so the picture's
   edge never shows; at frame 0 the zoom is 1.
2. Layer groups. Without a camera there is one group: the whole picture. With a
   camera, each depth layer is a group with its own null (parallax tracks) and image,
   drawn far to near; each layer reaches under its nearer neighbours by as far as they
   can move (:func:`image_lottie.layers.build_layers`). Every top-level part keeps one
   depth, so it sits in exactly one group.
3. Parts. A part's pixels are cut out of its group's image, and the hole is filled from
   what lies behind and around it, so moving the part never shows a gap. Each part is a
   null (its tracks) with an image hanging from it. A part that lies inside another
   part (90 % of its pixels) hangs from that part: the eye turns with the head and can
   still blink on its own. Where parts overlap without nesting, the smaller one wins,
   unless one is a front part.
4. Front parts (``"front": true`` in the spec), with whatever hangs from them, are drawn
   above the other parts of their group and win the pixels they overlap: a hood and a
   face that flowing hair passes behind. A front part never hangs from a part that is
   not front (it sits in front of it), so a generous cut of the hair cannot carry the
   face along. A front part that no move targets stays still,
   and nothing is filled behind it, since nothing there is ever uncovered.

At rest every track is the identity, so frame 0 draws the input exactly.
"""

import numpy as np

from .depth import RowGuess, nearness
from .layers import build_layers, dilate, drop_slivers, grow_nearer, make_layers
from .moves import MOVES, Tracks
from .moves.camera import subject_layer
from .plan import LayerPlan, PlanLayer, rgba_layer


def pivot_point(name, box):
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return {"centre": (cx, cy), "top": (cx, y0), "bottom": (cx, y1),
            "left": (x0, cy), "right": (x1, cy)}[name or "centre"]


def cover_zoom(w, h, t, edge_x, edge_y):
    """Root scale per frame: t's own scale, raised so the canvas stays covered when the
    root moves by t and the layers under it shift inward by up to edge_x, edge_y px."""
    a = np.radians(t.rotation)
    c, s = np.abs(np.cos(a)), np.abs(np.sin(a))
    o = np.linalg.norm(t.offset, axis=1)
    need = np.maximum.reduce([np.ones_like(c),
                              (w * c + h * s + 2 * o) / np.maximum(w - 2 * edge_x, 1),
                              (w * s + h * c + 2 * o) / np.maximum(h - 2 * edge_y, 1)])
    own = t.scale.min(axis=1)  # the root zooms evenly; "all" moves scale evenly
    return own * np.maximum(need / own, 1.0)


def edge_px(w, h):
    """How far a part's mask is grown, and how wide a strip next to a nearer layer is
    left out of a fill: cut edges sit a pixel or two inside the true edge, so the pixels
    just outside still carry the part's colours. Filling from them leaves a ghost
    outline when the part moves."""
    return max(2, round(0.004 * min(w, h)))


def _mode(values):
    return int(np.bincount(values.ravel()).argmax())


def compile_plan(rgb, spec, regions, *, fps, frames, depth=None, filler=None):
    """rgb: float H x W x 3 in [0, 1]. spec: from :func:`image_lottie.spec.normalise`.
    regions: {name: Region}. depth: a depth source (only read by a camera move).
    filler: paints the holes moving parts leave (:mod:`image_lottie.fill`; default smooth).
    Returns (plan, report, notes)."""
    h, w = rgb.shape[:2]
    n = frames
    notes = []
    if filler is None:
        from .fill import SmoothFill
        filler = SmoothFill()
    plan = LayerPlan(w, h, n, fps)

    camera, tracks = None, {}
    for m in spec["moves"]:
        move = MOVES[m["type"]]
        if move.layered:
            camera = m
            continue
        target = m["target"]
        if target != "all" and target not in regions:
            notes.append(f"{m['type']} {target}: the part was not cut; move left out")
            continue
        t = move.tracks(m, n)
        tracks[target] = tracks[target].combine(t, notes, target) if target in tracks else t
    front = {p["name"] for p in spec["parts"] if p.get("front") and p["name"] in regions}
    still = front - set(tracks)
    for name in still:
        tracks[name] = Tracks.rest(n)

    # -- parts: ownership and nesting ------------------------------------------------
    edge = edge_px(w, h)
    order = sorted((k for k in tracks if k != "all"), key=lambda k: -regions[k].area)
    cut = {k: dilate(regions[k].mask, edge) for k in order}  # a part carries its own edge
    parent = {}

    def in_front(i):  # a part inside a front part comes forward with it
        return order[i] in front or (parent[i] is not None and in_front(parent[i]))

    for i, k in enumerate(order):
        inner = cut[k]
        parent[i] = None
        for j in range(i):  # bigger parts; the last match is the smallest container
            if k in front and not in_front(j):
                continue  # a front part sits in front of the rest, not on it
            if (inner & cut[order[j]]).sum() >= 0.9 * inner.sum():
                parent[i] = j
    children = {i: [c for c in range(len(order)) if parent[c] == i] for i in range(len(order))}

    def stacking(i):  # bottom to top: the rest by size, then front parts by size
        return (in_front(i), -regions[order[i]].area)

    owner = np.full((h, w), -1, np.int32)
    for i in sorted(range(len(order)), key=stacking):
        owner[cut[order[i]]] = i
    fixed = {i for i, k in enumerate(order) if k in still}

    def family(i):
        out = [i]
        for c in children[i]:
            out += family(c)
        return out

    own = {i: owner == i for i in range(len(order))}
    full = {i: np.isin(owner, family(i)) for i in range(len(order))}
    top = [i for i in range(len(order)) if parent[i] is None]
    moving = (owner >= 0) & ~np.isin(owner, list(fixed))

    # -- groups ----------------------------------------------------------------------
    report = {"parts": {}}
    if camera is not None:
        source = depth if depth is not None else RowGuess()
        disp = nearness(rgb, source)
        for i in top:  # one depth per part, so it never tears across layers
            disp[full[i]] = np.median(disp[full[i]])
        labels, deltas = make_layers(disp, camera["layers"])
        labels = grow_nearer(drop_slivers(labels, edge), edge)
        for i in top:  # despeckling may have moved a few edge pixels
            labels[full[i]] = _mode(labels[full[i]])
        active = np.flatnonzero(np.bincount(labels.ravel(), minlength=len(deltas)))
        if len(active) < len(deltas):
            labels, deltas = np.searchsorted(active, labels), deltas[active]
        subject = subject_layer(labels)
        d, s = MOVES["camera"].layer_motion(camera, deltas, subject, w, h, n)
        groups, _, _ = build_layers(rgb, labels, deltas, d, s, edge=edge)
        report["camera"] = {"path": camera["path"], "depth": getattr(source, "name", "given"),
                            "layers": len(deltas), "subject_layer": subject,
                            "disparity": [round(float(x), 3) for x in deltas],
                            "filled_band_px": [g["band_px"] for g in groups]}
        if getattr(source, "note", None):
            notes.append(source.note)
    else:
        labels = np.zeros((h, w), np.int64)
        d, s = np.zeros((n + 1, 1, 2)), np.ones((n + 1, 1))
        groups = [{"alpha": np.ones((h, w), bool), "rgb": rgb, "band_px": 0}]
    group_of = {i: _mode(labels[full[i]]) for i in top}

    # -- root ------------------------------------------------------------------------
    root = None
    centre = (w / 2, h / 2)
    if camera is not None or "all" in tracks:
        t = tracks.get("all", Tracks.rest(n))
        if t.pivot not in (None, "centre"):
            notes.append("all: the whole picture turns and scales about its centre")
        zoom = cover_zoom(w, h, t, np.abs(d[..., 0]).max(1), np.abs(d[..., 1]).max(1))
        if zoom.max() > 1.0001:
            notes.append(f"all: zoomed in up to {100 * (zoom.max() - 1):.1f}% so the picture's "
                         "edge never shows")
        root = plan.add(PlanLayer("all", "null", pivot=centre, offset=t.offset,
                                  rotation=t.rotation, scale=zoom))
        report["zoom_max"] = round(float(zoom.max()), 4)

    # -- layers, far to near ---------------------------------------------------------
    def emit(i, under, fade):
        name = regions[order[i]].name
        t = tracks[name]
        box = regions[name].bbox()
        pivot = pivot_point(t.pivot, box)
        null = plan.add(PlanLayer(name, "null", pivot=pivot, offset=t.offset, rotation=t.rotation,
                                  scale=t.scale, parent=under))
        opacity = fade * t.opacity  # Lottie parents pass on transforms, not opacity
        colour = rgb
        if own[i].any():
            behind = full[i] & ~own[i]  # under nested parts, painted from all that is around
            if behind.any():  # (only this part's own pixels starve LaMa of context)
                colour = rgb.copy()
                colour[behind] = filler.fill(rgb, ~behind, behind)[behind]
            rgba, origin = rgba_layer(colour, full[i])
            plan.add(PlanLayer(f"{name} image", "image", rgba, origin, parent=null,
                               opacity=None if opacity.min() >= 1 else opacity))
        report["parts"][name] = {"pixels": int(own[i].sum()), "pivot": [round(v, 1) for v in pivot],
                                 "front": in_front(i), "still": i in fixed,
                                 "inside": regions[order[parent[i]]].name if parent[i] is not None else None,
                                 "depth_layer": group_of.get(i) if camera is not None else None}
        for c in sorted(children[i], key=stacking):
            emit(c, null, opacity)

    for k in range(len(groups) - 1, -1, -1):
        under = root
        if camera is not None:
            under = plan.add(PlanLayer(f"depth {k}", "null", pivot=centre, offset=d[:, k],
                                       scale=s[:, k], parent=root))
        g = groups[k]
        mine = [i for i in top if group_of[i] == k]
        colour = g["rgb"]
        hole = np.zeros((h, w), bool)
        for i in mine:
            if i not in fixed:  # a still part uncovers nothing; what moves in it is filled in it
                hole |= full[i]
        if hole.any():  # fill what the parts uncover from what lies behind and around them
            known = (labels >= k) & ~moving
            if not known.any():
                known = ~moving
            colour = np.array(colour, np.float32, copy=True)
            if known.any():
                colour[hole] = filler.fill(g["rgb"], known, hole)[hole]
            else:
                colour[hole] = rgb.reshape(-1, 3).mean(0)
                notes.append("the parts cover the whole picture, so nothing is left to fill "
                             "behind them; a flat colour is used")
        rgba, origin = rgba_layer(colour, g["alpha"], pad_edges=True)
        if rgba is not None:
            label = f"depth {k} image" if camera is not None else "picture"
            plan.add(PlanLayer(label, "image", rgba, origin, parent=under))
        for i in sorted(mine, key=stacking):
            emit(i, under, np.ones(n + 1))

    if order:
        report["fill"] = filler.name
    report["layers"] = {"total": len(plan.layers),
                        "images": sum(lay.kind == "image" for lay in plan.layers),
                        "nulls": sum(lay.kind == "null" for lay in plan.layers)}
    return plan, report, notes
