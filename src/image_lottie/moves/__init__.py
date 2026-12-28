"""The move registry.

A move is one file in this folder: a :class:`Move` subclass decorated with
:func:`register`, imported at the bottom of this file. The spec checker
(:mod:`image_lottie.spec`), the JSON schema and the instructions a model is given
(:mod:`image_lottie.writer`) are all generated from this registry, so adding a move
means adding a file and one import line here.

Two kinds of move:

* rigid moves (``move``, ``turn``, ``scale``, ``blink``, ``fade``) return :class:`Tracks` for
  one target: a part, or ``"all"`` for the whole picture;
* the layered move (``camera``) splits the picture into depth layers and returns
  tracks for each layer (see :mod:`image_lottie.moves.camera`).

Every move is at rest at frame 0 and back at rest at frame N, so frame 0 shows the
picture exactly and the loop closes.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Num:
    """A number with an absolute range. ``px`` numbers are picture pixels: they are
    rescaled with the picture when a writer sends it at another size."""

    default: float | None
    low: float
    high: float
    doc: str = ""
    integer: bool = False
    nullable: bool = False  # None means "choose automatically"
    px: bool = False


@dataclass(frozen=True)
class Choice:
    default: str
    options: tuple
    doc: str = ""


SHAPES = ("sine", "pulse")
PIVOTS = ("centre", "top", "bottom", "left", "right")


def timing(shape):
    """The timing fields every rigid move takes. sine swings through rest to both sides;
    pulse goes out to one side and back."""
    return {
        "shape": Choice(shape, SHAPES, "sine: there and back through rest; pulse: out and back"),
        "cycles": Num(1, 1, 8, "repeats per loop", integer=True),
        "phase": Num(0.0, 0.0, 1.0, "where in its cycle the move starts, 0-1"),
    }


def curve(params, n):
    """How far a move has gone at frames 0..n: 0 at both ends, peak magnitude 1."""
    t = np.arange(n + 1) / n
    x = params["cycles"] * t + params["phase"]

    def f(v):
        if params["shape"] == "sine":
            return np.sin(2 * np.pi * v)
        return 0.5 - 0.5 * np.cos(2 * np.pi * v)

    u = f(x) - f(np.float64(params["phase"]))
    u[0] = u[-1] = 0.0
    peak = float(np.abs(u).max())
    return u / peak if peak > 1e-9 else u


@dataclass
class Tracks:
    """One layer's transform at frames 0..N. Pixel x is drawn at
    pivot + offset + R(rotation) S (x - pivot), S = diag(scale x, scale y), at the
    given opacity (Lottie's order: scale, then rotate)."""

    offset: np.ndarray  # (N+1, 2) px
    rotation: np.ndarray  # (N+1,) degrees, clockwise on screen
    scale: np.ndarray  # (N+1, 2) factor along x and y
    opacity: np.ndarray  # (N+1,) 0..1
    pivot: str | None = None  # a name from PIVOTS, resolved against the target's box

    @classmethod
    def rest(cls, n):
        return cls(np.zeros((n + 1, 2)), np.zeros(n + 1), np.ones((n + 1, 2)), np.ones(n + 1))

    def combine(self, other, notes, where):
        """Apply other on top of self: offsets and turns add, scales and opacities multiply."""
        if self.pivot and other.pivot and self.pivot != other.pivot:
            notes.append(f"{where}: turn and scale share one pivot; {self.pivot} was used")
        return Tracks(self.offset + other.offset, self.rotation + other.rotation,
                      self.scale * other.scale, self.opacity * other.opacity,
                      self.pivot or other.pivot)


class Move:
    """Base class. Subclasses set the class attributes and implement :meth:`tracks`
    (rigid) or, with ``layered = True``, the camera interface."""

    name = ""
    summary = ""
    params: dict = {}
    on_all = True  # may target "all", the whole picture
    on_parts = True  # may target a part
    layered = False

    def cap(self, p, width, height, notes, where):
        """Picture-dependent limits on top of the absolute ranges. Return p."""
        return p

    def tracks(self, p, n):
        raise NotImplementedError


MOVES: dict[str, Move] = {}


def register(cls):
    MOVES[cls.name] = cls()
    return cls


def cap_px(p, keys, limit, notes, where):
    """Clamp the named px fields to +-limit and note it."""
    for k in keys:
        if p[k] is not None and abs(p[k]) > limit:
            v = float(np.clip(p[k], -limit, limit))
            notes.append(f"{where}.{k}: {p[k]:g} -> {v:.1f} (at most {limit:.1f} px for this picture)")
            p[k] = round(v, 1)
    return p


from . import blink, camera, fade, move, scale, turn  # noqa: E402,F401  (register the moves)

__all__ = ["MOVES", "PIVOTS", "SHAPES", "Choice", "Move", "Num", "Tracks", "curve", "register", "timing"]
