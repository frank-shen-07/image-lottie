"""move: slide the target and back."""

import numpy as np

from . import Move, Num, Tracks, cap_px, curve, register, timing


@register
class Slide(Move):
    name = "move"
    summary = "slide by dx, dy px and back (boats, clouds, a bobbing object)"
    params = {"dx": Num(0.0, -400, 400, "px to the right", px=True),
              "dy": Num(0.0, -400, 400, "px down", px=True), **timing("sine")}

    def cap(self, p, width, height, notes, where):
        return cap_px(p, ("dx", "dy"), 0.08 * min(width, height), notes, where)

    def tracks(self, p, n):
        t = Tracks.rest(n)
        t.offset = np.outer(curve(p, n), [p["dx"], p["dy"]])
        return t
