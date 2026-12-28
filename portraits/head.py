"""The common head that all features are laid over."""

from __future__ import annotations

import numpy as np

from painting import curve, poly


class _Head:
    """Head coordinates (x, y) to canvas pixels, plus the two strokes used most.

    All features are laid out on one plain head; ``warp`` then gives it the
    proportions and the pose of the person.
    """

    def __init__(self, p, c, r, rot, s=None):
        self.p, self.c, self.r, self.rot = p, c, r, rot
        self.lw = max(2.4, r * 0.045)
        self.s = s
        if s:
            fore, mid, low = s["thirds"]
            nose = 0.1 - 0.40 * mid
            chin = nose - 0.75 * low
            top = 0.1 + 0.9 * fore
            self.knots = (-3, -1.05, -0.30, 0.10, 1.0, 4), (
                chin - 1.95,
                chin,
                nose,
                0.1,
                top,
                top + 3,
            )
            skull, brow, cheek, jaw, chin_w = s["build"]
            self.width = (-1.3, -1.0, -0.6, -0.05, 0.6, 1.2), (1.0, chin_w, jaw, cheek, brow, skull)
            self.fit = 2.5 / (top - chin + 0.42)  # tall and short faces fill the same space

    def warp(self, x, y):
        if not self.s:
            return x, y
        side = np.interp(y, (-1.25, -0.95, 0.9, 1.6), (0, 1, 1, 0.45)) * max(0, 1 - (x / 0.95) ** 2)
        u = x * np.interp(y, *self.width)
        u += self.s["turn"] * 0.21 * side
        return u * self.fit, (np.interp(y, *self.knots) + 0.05) * self.fit

    def __call__(self, x, y):
        x, y = self.warp(x, y)
        return self.c + self.r * (x + 1j * y) * np.exp(1j * self.rot)

    def path(self, *v, n=44):
        return curve([self(*q) for q in v], n)

    def stroke(self, points, width, colour, **k):
        k.setdefault("dry", 0.08)
        k.setdefault("jit", 0.03)
        self.p.stroke(self.path(*points), max(2.0, self.r * width), colour, **k)

    def fill(self, points, colour, dab=0.2, outline=1.0, ang=0.0):
        poly(self.p, self.path(*points), self.r * dab, colour, self.lw * outline, self.rot + ang)


def _tint(colour, k):
    return np.clip(np.asarray(colour) * k, 0, 1)
