"""scale: grow (or shrink) the target about a pivot and back."""

import numpy as np

from . import PIVOTS, Choice, Move, Num, Tracks, curve, register, timing


@register
class Scale(Move):
    name = "scale"
    summary = "grow by amount (0.05 = 5%) about a pivot and back (breathing, a heartbeat)"
    params = {"amount": Num(0.04, -0.2, 0.5, "relative size change; negative shrinks"),
              "pivot": Choice("centre", PIVOTS, "point of the target's box it grows from"),
              **timing("pulse")}

    def tracks(self, p, n):
        t = Tracks.rest(n)
        t.scale = np.outer(1 + p["amount"] * curve(p, n), [1.0, 1.0])
        t.pivot = p["pivot"]
        return t
