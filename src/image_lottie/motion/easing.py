"""Cubic easing shared by camera paths and keyframe compression."""

EASE_IN_OUT = (0.42, 0.0, 0.58, 1.0)  # CSS ease-in-out: (x1, y1, x2, y2)


def bezier_ease(x, x1, y1, x2, y2):
    """Evaluate a CSS/Lottie cubic easing y(x) (Newton + bisection)."""

    def bx(t):
        return 3 * (1 - t) ** 2 * t * x1 + 3 * (1 - t) * t * t * x2 + t**3

    def by(t):
        return 3 * (1 - t) ** 2 * t * y1 + 3 * (1 - t) * t * t * y2 + t**3

    lo, hi, t = 0.0, 1.0, x
    for _ in range(40):
        err = bx(t) - x
        if abs(err) < 1e-9:
            break
        if err > 0:
            hi = t
        else:
            lo = t
        d = 3 * (1 - t) ** 2 * x1 + 6 * (1 - t) * t * (x2 - x1) + 3 * t * t * (1 - x2)
        t = t - err / d if d > 1e-6 and lo < t - err / d < hi else (lo + hi) / 2
    return by(t)
