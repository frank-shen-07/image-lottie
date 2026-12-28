"""fade: lower the target's opacity and back; what is behind it is filled in."""

import numpy as np

from . import Move, Num, Tracks, curve, register, timing


@register
class Fade(Move):
    name = "fade"
    summary = "lower opacity by amount (1 = invisible) and back; the area behind is filled in"
    params = {"amount": Num(0.5, 0.0, 1.0, "how much opacity drops at the peak"), **timing("pulse")}
    on_all = False  # fading the whole picture would show an empty canvas

    def tracks(self, p, n):
        t = Tracks.rest(n)
        t.opacity = 1 - p["amount"] * np.abs(curve(p, n))
        return t
