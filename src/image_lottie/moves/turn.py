"""turn: rotate the target about a pivot and back."""

from . import PIVOTS, Choice, Move, Num, Tracks, curve, register, timing


@register
class Turn(Move):
    name = "turn"
    summary = "rotate by deg about a pivot and back (a swinging sign, a nodding head)"
    params = {"deg": Num(3.0, -30, 30, "degrees, clockwise"),
              "pivot": Choice("centre", PIVOTS, "point of the target's box it turns about"),
              **timing("sine")}

    def tracks(self, p, n):
        t = Tracks.rest(n)
        t.rotation = p["deg"] * curve(p, n)
        t.pivot = p["pivot"]
        return t
