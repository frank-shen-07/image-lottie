"""blink: squash the target's height towards a pivot and back, quickly."""

import numpy as np

from . import Choice, Move, Num, Tracks, cap_px, register


@register
class Blink(Move):
    name = "blink"
    summary = ("squash the height flat towards a pivot and back in a short snap, at rest the rest of "
               "the time. An eye: blink the eyeball with pivot bottom, and give the upper lid line and "
               "lashes, as their own part, the same timing with drop set to the eye's height, so the "
               "lid comes down to the lower lid")
    params = {"amount": Num(0.9, 0.1, 0.97, "how flat at the peak: 0.9 leaves a tenth of the height"),
              "pivot": Choice("bottom", ("bottom", "centre", "top"), "the edge it closes towards"),
              "drop": Num(0.0, -400, 400, "px it moves down at the peak (an upper lid)", px=True),
              "length": Num(0.1, 0.03, 0.5, "how long each blink lasts, as a share of its cycle"),
              "cycles": Num(1, 1, 8, "blinks per loop", integer=True),
              "phase": Num(0.5, 0.0, 1.0, "when in its cycle the blink happens, 0-1")}
    on_all = False  # squashing the whole picture would show an empty canvas

    def cap(self, p, width, height, notes, where):
        return cap_px(p, ("drop",), 0.15 * min(width, height), notes, where)

    def tracks(self, p, n):
        x = (p["cycles"] * np.arange(n + 1) / n) % 1.0  # where each frame is in its cycle
        half = p["length"] / 2
        centre = min(max(p["phase"], half), 1 - half)  # the whole blink fits inside the cycle
        u = np.clip(1 - np.abs(x - centre) / half, 0, 1)
        closed = 0.5 - 0.5 * np.cos(np.pi * u)  # 0 at rest, 1 at the peak
        closed[0] = closed[-1] = 0.0
        t = Tracks.rest(n)
        t.scale[:, 1] = 1 - p["amount"] * closed
        t.offset[:, 1] = p["drop"] * closed
        t.pivot = p["pivot"]
        return t
