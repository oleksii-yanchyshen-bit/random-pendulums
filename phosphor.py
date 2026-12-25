"""Von Neumann's dream on the phosphor screen of a cold war computer.

Nothing here is painted: a beam draws bright lines on dark glass, as on the radar
screens of the fifties, and what moves leaves an afterglow. Three phosphors add up
like light. The head is a relief modelled for this scene and scanned line by line.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from PIL import Image, ImageDraw
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from artists import K, SNOW, Flat, Sheet, _blur, bobs, helix, loop, noise, outline, oval, springs
from painting import W
from portraits import LOOKS, party_hat, portrait

GREEN, AMBER, ICE = range(3)
PHOSPHOR = np.array([[0.10, 0.95, 0.42], [1.0, 0.47, 0.07], [0.42, 0.80, 1.0]], np.float32)
CYCLE, BLAST, FLIGHT = 6.5, 0.9, 2.2  # seconds: the whole dream, its explosion, the missiles
WIDE = 1.28  # the cloud is broader than tall


class Beam:
    """Adds up the light of beam strokes, one layer for each phosphor."""

    def __init__(self):
        self.light = np.zeros((3, W, W), np.float32)
        self.todo = [[], [], []]

    def dots(self, z, a, k=GREEN):
        z = np.asarray(z, complex).ravel()
        self.todo[k].append((z, np.broadcast_to(np.asarray(a, float), z.shape)))

    def line(self, z, a=1.0, k=GREEN, close=False):
        """A stroke through ``z``; ``a`` is its brightness, or one for each point."""
        z = np.asarray(z, complex)
        a = np.broadcast_to(np.asarray(a, float), z.shape)
        if close:
            z, a = np.append(z, z[0]), np.append(a, a[0])
        s = np.concatenate([[0], np.cumsum(np.abs(np.diff(z)))])
        n = int(s[-1] / 0.7) + 2
        u = np.linspace(0, s[-1], n)
        self.dots(np.interp(u, s, z.real) + 1j * np.interp(u, s, z.imag), np.interp(u, s, a), k)

    def disc(self, z, r, a=1.0, k=GREEN):
        for q in np.arange(r, 0, -1.6):
            self.line(oval(z, q, q, 0, True), a, k)

    def text(self, s, z, size, a=1.0, k=GREEN):
        for q in _letters(s, size):
            self.line(z + q, a, k)

    def flush(self):
        for k, batch in enumerate(self.todo):
            if not batch:
                continue
            z = np.concatenate([b[0] for b in batch])
            a = np.concatenate([b[1] for b in batch])
            x, y = z.real, W - 1 - z.imag
            ok = (x >= 0) & (x < W - 1) & (y >= 0) & (y < W - 1)
            x, y, a = x[ok], y[ok], a[ok]
            i, j = x.astype(int), y.astype(int)
            u, v = x - i, y - j
            if not len(j):
                continue
            first, rows = j.min(), np.ptp(j) + 2  # only the rows that the beam touched
            at = (j - first) * W + i
            sum_ = np.zeros(rows * W)
            for step, w in (
                (0, (1 - u) * (1 - v)),
                (1, u * (1 - v)),
                (W, (1 - u) * v),
                (W + 1, u * v),
            ):
                sum_ += np.bincount(at + step, a * w, rows * W)
            self.light[k, first : first + rows] += sum_.reshape(rows, W).astype(np.float32)
        self.todo = [[], [], []]

    def blank(self, z, keep=0.0):
        """Whatever was drawn inside ``z`` lies behind something: hide it."""
        self.flush()
        z = np.asarray(z, complex)
        x0, x1 = np.clip([z.real.min() - 1, z.real.max() + 2], 0, W).astype(int)
        y0, y1 = np.clip([W - 2 - z.imag.max(), W + 1 - z.imag.min()], 0, W).astype(int)
        if x1 > x0 and y1 > y0:
            box = np.s_[:, y0:y1, x0:x1]
            self.light[box] *= 1 - (1 - keep) * _cover(z)[box[1:]]

    def only(self, z, also=None):
        self.flush()
        self.light *= _cover(z) if also is None else np.maximum(_cover(z), _cover(also))

    def glass(self):
        """The light as a picture, 0..1: sharp lines, their bloom, and white where it burns."""
        self.flush()
        out = np.zeros((W, W, 3), np.float32)
        for e, c in zip(self.light, PHOSPHOR):
            if not e.any():
                continue
            near = gaussian_filter(e, 0.85)
            out += (1.75 * near + 0.75 * _blur(e, 5) + 1.2 * _blur(e, 26))[..., None] * c
            out += 0.42 * np.clip(near - 0.75, 0, 3)[..., None]
        return 1 - np.exp(-1.15 * out)


def _cover(z):
    im = Image.new("L", (W, W), 0)
    z = np.asarray(z, complex)
    ImageDraw.Draw(im).polygon(list(zip(z.real, W - 1 - z.imag)), fill=1)
    return np.asarray(im, np.float32)


@lru_cache(None)
def _letters(s, size):
    path = TextPath((0, 0), s, size=size, prop=FontProperties(family="DejaVu Sans"))
    lines = [q[:, 0] + 1j * q[:, 1] for q in path.to_polygons(closed_only=False)]
    middle = max(q.real.max() for q in lines) / 2
    return [q - middle for q in lines]


# --------------------------------------------------------------------------- #
# The head                                                                     #
# --------------------------------------------------------------------------- #

ROWS, COLS = np.arange(-1.16, 1.27, 0.0255), np.linspace(-1.0, 1.0, 620)
_X, _Y = np.meshgrid(COLS, ROWS)
#               y      face  with hair
_EDGE = np.array(
    [
        (-1.16, 0.10, 0.10),
        (-1.10, 0.32, 0.32),
        (-0.98, 0.56, 0.56),
        (-0.78, 0.74, 0.74),
        (-0.50, 0.83, 0.83),
        (-0.20, 0.845, 0.845),
        (0.10, 0.82, 0.83),
        (0.35, 0.79, 0.82),
        (0.62, 0.73, 0.79),
        (0.85, 0.60, 0.71),
        (1.02, 0.41, 0.60),
        (1.13, 0.10, 0.47),
        (1.20, 0.02, 0.33),
        (1.245, 0.01, 0.17),
        (1.26, 0.01, 0.05),
    ]
)
EYES = ((-0.29, 0.10), (0.29, 0.10))


def _hill(x, y, a, b, rot=0.0):
    u, v = _X - x, _Y - y
    c, s = np.cos(rot), np.sin(rot)
    return np.exp(-(((u * c + v * s) / a) ** 2 + ((v * c - u * s) / b) ** 2) / 2)


def _groove(points, w):
    z = np.array([complex(*p) for p in points])
    k = np.linspace(0, len(z) - 1, 40)
    z = np.interp(k, np.arange(len(z)), z.real) + 1j * np.interp(k, np.arange(len(z)), z.imag)
    fade = np.clip(np.minimum(k, k[-1] - k) * 3, 0.3, 1)
    d = np.min([np.hypot(_X - q.real, _Y - q.imag) / g for q, g in zip(z, fade)], 0)
    return np.exp(-((d / w) ** 2) / 2)


@lru_cache(1)
def _relief():
    """Depth and brightness of the head on the lines of the scan, and where it is."""
    half = np.maximum(PchipInterpolator(_EDGE[:, 0], _EDGE[:, 2])(_Y), 0.02)
    s = np.abs(_X) / half
    inside = s < 1
    z = 0.92 * np.clip(1 - s**2.3, 0, 1) ** 0.5
    z *= np.clip(1 - (np.abs(_Y - 0.05) / 1.24) ** 3.4, 0, 1) ** 0.5
    for m in (-1, 1):
        z += 0.075 * _hill(0.29 * m, 0.33, 0.19, 0.06, -0.1 * m)  # brow
        z -= 0.105 * _hill(0.27 * m, 0.13, 0.15, 0.085)  # socket
        z += 0.050 * _hill(0.29 * m, 0.10, 0.11, 0.055)  # eyeball
        z += 0.040 * _hill(0.30 * m, -0.06, 0.13, 0.04, 0.1 * m)  # bag
        z += 0.120 * _hill(0.44 * m, -0.26, 0.19, 0.15)  # round cheeks
        z += 0.080 * _hill(0.50 * m, -0.66, 0.15, 0.17)  # jowls
        z -= 0.060 * _groove([(0.17 * m, -0.20), (0.32 * m, -0.40), (0.36 * m, -0.62)], 0.035)
        z += 0.085 * _hill(0.125 * m, -0.235, 0.055, 0.055)  # wings of the nose
        z -= 0.060 * _hill(0.065 * m, -0.315, 0.035, 0.018)  # nostrils
        z += 0.030 * _hill(0.22 * m, 0.72, 0.16, 0.14)  # the great forehead
    ridge = np.clip((0.28 - _Y) / 0.5, 0, 1)
    along = np.clip((_Y + 0.33) / 0.07, 0, 1) * np.clip((0.36 - _Y) / 0.14, 0, 1)
    z += (0.06 + 0.19 * ridge) * along * np.exp(-((_X / (0.055 + 0.045 * ridge)) ** 2) / 2)
    z += 0.115 * _hill(0, -0.225, 0.090, 0.070)  # a fleshy tip
    z += 0.055 * _hill(0, -0.50, 0.26, 0.13)
    z += 0.038 * _hill(0, -0.455, 0.17, 0.026) + 0.052 * _hill(0, -0.575, 0.15, 0.036)
    z -= 0.050 * _hill(0, -0.665, 0.15, 0.030)
    z += 0.095 * _hill(0, -0.80, 0.17, 0.085)  # chin
    z -= 0.040 * _groove([(-0.42, -0.86), (-0.2, -0.955), (0.2, -0.955), (0.42, -0.86)], 0.030)
    z += 0.025 * _hill(0, -1.05, 0.30, 0.06)  # and the second one
    for y in (0.60, 0.74):
        z -= 0.010 * _groove([(-0.34, y - 0.02), (0, y + 0.015), (0.34, y - 0.02)], 0.018)

    dy, dx = np.gradient(z, ROWS, COLS)
    n = np.stack([-dx, -dy, np.ones_like(dx)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    key, rim = np.array([-0.55, 0.42, 0.72]), np.array([0.93, 0.10, 0.25])
    lit = np.clip(n @ key, 0, 1) ** 2.3 * 1.75 + 0.95 * np.clip(n @ rim, 0, 1) ** 2.4 + 0.04
    # dark hair combed back from a receding line, bare at the temples
    edge = 0.83 + 0.10 * np.cos(4.4 * _X) - 0.62 * np.clip((np.abs(_X) - 0.42) / 0.30, 0, 1) ** 2
    hair = np.clip((_Y - edge) / 0.035, 0, 1)
    side = np.clip((np.abs(_X) - 0.69 - 0.45 * np.clip(0.30 - _Y, 0, 1)) / 0.03, 0, 1)
    hair = np.maximum(hair, side)
    comb = 0.5 + 0.5 * np.sin(62 * np.arctan2(_X, _Y - 0.1) + 2.5 * np.sin(5 * _Y))
    sheen = 0.05 + 0.62 * comb**3 * np.exp(-(((_X + 0.30) / 0.30) ** 2 + ((_Y - 1.02) / 0.15) ** 2))
    lit = lit * (1 - hair) + (sheen + 0.10 * comb) * hair
    for m in (-1, 1):  # the scan leaves the eyes to the strokes below
        lit *= 1 - 0.88 * _hill(0.29 * m, 0.095, 0.105, 0.048)
    lit *= 1 - 0.5 * _hill(0, -0.515, 0.17, 0.02)
    return z, lit * inside * np.clip((1 - s) * 14, 0, 1) ** 0.5, half


def _depth(x, y):
    z, _, _ = _relief()
    i = np.clip(np.searchsorted(ROWS, y), 0, len(ROWS) - 1)
    return z[i, np.clip(np.searchsorted(COLS, x), 0, len(COLS) - 1)]


def _head(b, trunk, skull, r, rot, t, look, yaw, hat):
    """A head on a spring that comes out of the collar of a suit."""
    c, turn = trunk, r * np.exp(0.3j * rot)  # the body first; it leans less

    def X(x, y, z=None, lift=0.0):
        x, y = np.asarray(x, float), np.asarray(y, float)
        z = (_depth(x, y) if z is None else z) + lift
        return c + turn * (x * np.cos(yaw) + (z - 0.35) * np.sin(yaw) + 1j * (y + 0.17 * (z - 0.5)))

    # shoulders, lapels and tie, drawn as a plain cut
    def cloth(v, down=0.0):
        far = np.clip((np.abs(v) - 0.8) / 0.2, 0, 1)
        return X(1.5 * v, -1.10 - 0.30 * np.abs(v) ** 1.5 - 0.35 * far**2 - down, 0.0)

    v = np.linspace(-1, 1, 400)
    coat = cloth(v)
    b.blank(np.concatenate([[coat[0].real - 500j], coat, [coat[-1].real - 500j]]))
    b.line(coat, 0.95, ICE)
    for k in range(1, 26):
        shade = 0.12 + 0.30 * np.clip(-v + 0.1, 0, 1) + 0.25 * np.clip(v - 0.35, 0, 1)
        b.line(cloth(v, 0.05 * k), shade * (np.abs(v) > 0.10), ICE)
    neck = X([-0.52, -0.50, 0.0, 0.50, 0.52], [-0.85, -1.22, -1.62, -1.22, -0.85], 0.1)
    b.blank(neck)
    for m in (-1, 1):
        flap = X(np.array([0.50, 0.60, 0.26, 0.0]) * m, [-1.02, -1.30, -1.60, -1.36], 0.15)
        b.blank(flap)
        b.line(flap, 0.95, ICE, True)
        lapel = [0.60, 0.86, 0.74, 0.84, 0.12]
        b.line(X(np.array(lapel) * m, [-1.24, -1.52, -1.60, -1.72, -2.3], 0.05), 0.8, ICE)
    knot = X([-0.09, 0.09, 0.06, 0.13, -0.13, -0.06], [-1.38, -1.38, -1.55, -2.4, -2.4, -1.55], 0.2)
    b.blank(knot)
    b.line(knot, 0.8, AMBER, True)
    for y in np.arange(-1.62, -2.4, -0.07):
        b.line(X([-0.08, 0.08], [y - 0.04, y + 0.04], 0.2), 0.5, AMBER)

    neck = helix(complex(X(0.0, -1.36, 0.1)), skull - 1.02j * r * np.exp(1j * rot), 5, 36, 30)
    b.line(neck, 1.5, ICE)
    b.line(neck + 3, 0.6, ICE)
    c, turn = skull, r * np.exp(1j * rot)
    z, lit, half = _relief()
    for m in (-1, 1):
        ear = [(0.76, 0.24), (0.90, 0.30), (0.97, 0.18), (0.92, -0.05), (0.85, -0.24), (0.76, -0.22)]
        for k, a in ((1.0, 0.9), (0.62, 0.45)):
            q = [(0.84 + (x - 0.84) * k, 0.03 + (y - 0.03) * k) for x, y in ear]
            q = loop([X(m * x, y, 0.12) for x, y in q], 50)
            if k == 1:
                b.blank(q)
            b.line(q, a, ICE, True)

    grid = X(_X, _Y, z)
    on = np.abs(_X) < half
    left = np.where(on, (grid / turn).real, 9e9).argmin(1)
    right = np.where(on, (grid / turn).real, -9e9).argmax(1)
    rows = np.arange(len(ROWS))
    left, right = (gaussian_filter1d(grid[rows, q], 1.6, mode="nearest") for q in (left, right))
    shape = np.concatenate([left, right[::-1]])
    b.blank(shape)
    sweep = 1 + 0.55 * np.exp(-(((ROWS + 1.5 - (1.1 * t) % 3.4) / 0.07) ** 2))[:, None]
    b.dots(grid[on], (0.66 * lit * sweep)[on], ICE)
    b.line(left, 0.5, ICE)
    b.line(right, 0.5, ICE)

    lid = 1.0 if t % 3.7 > 3.58 else 0.16
    for m, (ex, ey) in zip((-1, 1), EYES):
        u = np.linspace(-1, 1, 24)
        w = 0.150
        top = ey + 0.082 * (1 - lid) * (1 - np.abs(u) ** 2.3) + 0.010 * m * u
        low = ey - 0.052 * (1 - u * u) + 0.010 * m * u
        for k in range(2):
            b.line(X(ex + w * u, top + 0.008 * k, lift=0.02), 1.25, ICE)
        b.line(X(ex + w * u, low, lift=0.02), 0.6, ICE)
        b.line(X(ex + 1.1 * w * u, top + 0.055 - 0.02 * u * u, lift=0.02), 0.5, ICE)
        if lid < 1:
            gx, gy = ex + 0.045 * look.real, ey + 0.012 + 0.015 * look.imag
            for q in np.arange(0.026, 0.066, 0.0075):
                a = np.linspace(0, 2 * np.pi, 40)
                x, y = gx + q * np.cos(a), gy + q * np.sin(a)
                hi = np.interp(x, ex + w * u, top)
                lo = np.interp(x, ex + w * u, low)
                b.line(X(x, y, _depth(gx, gy) + 0.02), 0.85 * ((y < hi) & (y > lo)), ICE)
            b.disc(X(gx - 0.022, gy + 0.024, lift=0.03), 3.0, 1.6, ICE)
        for k in range(17):  # strong dark brows, as short strokes
            v = k / 16
            x = ex + m * (-0.17 + 0.37 * v)
            y = ey + 0.185 + 0.085 * np.sin(np.pi * v**0.9) - 0.035 * v
            b.line(X([x, x + m * 0.045], [y, y + 0.040 - 0.055 * v], lift=0.03), 0.95, ICE)
        b.line(
            X(m * np.array([0.10, 0.165, 0.185, 0.15]), [-0.305, -0.29, -0.23, -0.17], lift=0.02),
            0.75,
            ICE,
        )
        b.line(X(m * np.array([0.03, 0.065, 0.10]), [-0.315, -0.30, -0.315], lift=0.02), 0.9, ICE)
        fold = loop([m * 0.20 - 0.22j, m * 0.33 - 0.38j, m * 0.375 - 0.60j], 30)[:20]
        b.line(X(fold.real, fold.imag, lift=0.01), 0.45, ICE)
    u = np.linspace(-1, 1, 40)  # a knowing smile, higher on one side
    smile = -0.545 + 0.055 * u * u + 0.018 * u
    for k in range(2):
        b.line(X(0.245 * u, smile - 0.006 * k, lift=0.02), 1.15, ICE)
    bow = -0.455 + 0.012 * np.cos(3 * np.pi * u) * (1 - u * u) - 0.045 * u * u
    b.line(X(0.19 * u, bow, lift=0.02), 0.45, ICE)
    b.line(X(0.15 * u, -0.625 + 0.045 * u * u, lift=0.02), 0.6, ICE)
    if hat:
        _hat(b, lambda x, y: X(x, y, 0.35), t)


def _hat(b, X, t):
    """A party hat is a cone, and a cone is a good first exercise for a plotter."""
    a = np.linspace(0, 2 * np.pi, 60)
    top = 1.86
    ring = lambda v: X(0.05 + 0.30 * (1 - v) * np.cos(a), 1.12 + (top - 1.12) * v + 0.07 * (1 - v) * np.sin(a))
    b.blank(np.append(ring(0)[30:], X(0.05, top)))
    for v in np.linspace(0, 0.86, 7):
        b.line(ring(v), np.where(np.sin(a) < 0.05, 1.0, 0.22), AMBER)
    for k in range(10):
        q = 2 * np.pi * k / 10 + 0.8 * t
        foot = X(0.05 + 0.30 * np.cos(q), 1.12 + 0.07 * np.sin(q))
        b.line([foot, X(0.05, top)], 0.75 if np.sin(q) < 0 else 0.18, AMBER)
    for k in range(9):
        q = 2 * np.pi * k / 9 + t
        b.line([X(0.05, top), X(0.05 + 0.11 * np.cos(q), top + 0.11 * np.sin(q))], 1.1, AMBER)


def _scan(b, st, c, r, rot, t, look):
    """Anybody else, or nobody: the painted portrait, read by the beam line by line."""
    sh = Sheet(np.zeros((W, W, 3), np.uint8))
    if st.person is None:
        sh.dot(c, r, SNOW)
        for m in (-1, 1):
            sh.dot(c + r * (0.35 * m + 0.2j), 0.12 * r, K)
        sh.line(c + 0.55 * r * np.exp(1j * np.linspace(3.6, 5.8, 12)), 6, K)
    else:
        p = Flat(sh)
        portrait(p, c, r, rot, 0.13 + 0.09 * np.sin(4 * t), look, t, st.person, True)
        if st.hat:
            party_hat(p, c, r, rot, t, LOOKS.get(st.person, {}).get("top", 1.42) - 0.12)
    grey = sh.image.max(-1).astype(np.float32) / 255
    rows = np.arange(0, W, 4)
    on = grey[rows] > 0.02
    j, i = np.nonzero(on)
    level = grey[rows][on]
    cover = 1 - gaussian_filter((grey > 0.02).astype(np.float32), 3)
    b.flush()
    b.light *= cover
    b.dots(i + 1j * (W - 1 - rows[j] + 7 * level), 0.55 * level**1.6, ICE)


# --------------------------------------------------------------------------- #
# The dream                                                                    #
# --------------------------------------------------------------------------- #


def _tower(b, foot, top, w, kind):
    """A tower as a plotter would draw it, from its foot to its shaken top."""
    d = top - foot
    n = -1j * d / (abs(d) + 1e-6)
    X = lambda *v: np.array([foot + d * y + n * w * x for x, y in v])
    a = np.linspace(0, 2 * np.pi, 11)[:-1]
    if kind == "wall":  # a Kremlin tower: brick courses, a clock, a spire, a star
        outer = X((-1, 0), (-0.95, 0.52), (-0.7, 0.52), (-0.62, 0.7), (0, 0.98))
        outer = np.append(outer, X((0.62, 0.7), (0.7, 0.52), (0.95, 0.52), (1, 0)))
        b.blank(outer)
        b.line(outer, 0.95, GREEN, True)
        for y in np.arange(0.05, 0.52, 0.052):
            b.line(X((-0.97, y), (0.97, y)), 0.26)
        b.line(X((-1.05, 0.52), (1.05, 0.52)), 0.95)
        b.line(X((-0.62, 0.7), (0.62, 0.7)), 0.8)
        for x in (-0.3, 0, 0.3):
            b.line(X((x, 0.7), (0, 0.98)), 0.4)
            b.line(X((x * 1.3, 0.55), (x * 1.3, 0.66)), 0.8)
        clock = X((0, 0.38))[0]
        b.blank(oval(clock, 0.42 * w, 0.42 * w))
        b.line(oval(clock, 0.42 * w, 0.42 * w, 0, True), 1.0)
        b.line([clock + 0.26j * w, clock, clock + 0.18 * w], 1.0)
        star = top + 13 * np.where(np.arange(10) % 2, 0.42, 1) * np.exp(1j * (a + np.pi / 2))
        b.line(star, 1.5, AMBER, True)
        return
    drum = X((-0.55, 0), (-0.48, 0.55), (0.48, 0.55), (0.55, 0))
    side = [(0.45, 0.53), (0.95, 0.68), (0.45, 0.86), (0.05, 1.0)]
    dome = loop(X(*[(-x, y) for x, y in side], *side[::-1]), 60)
    b.blank(drum)
    b.line(drum, 0.85, GREEN, True)
    for x in (-0.25, 0, 0.25):
        b.line(X((x, 0.1), (x, 0.42)), 0.35)
    b.blank(dome)
    b.line(dome, 1.0, GREEN, True)
    for k in np.linspace(-0.75, 0.75, 5):  # the twisted ribs
        y = np.linspace(0, 1, 16)
        wide = np.interp(y, [0, 0.32, 0.7, 1], [0.45, 0.95, 0.45, 0.02])
        x = wide * np.clip(k + 0.5 * (y - 0.4) * (kind == "gold"), -1, 1)
        b.line(X(*zip(x, 0.53 + 0.47 * y)), 0.45)
    cross = X((0, 1.0), (0, 1.16))
    b.line(cross, 0.9)
    b.line(X((-0.16, 1.1), (0.16, 1.1)), 0.9)


def _crown(z, h, k=1.0):
    """The outline of the cap of the cloud, ``k`` times its size."""
    a = np.linspace(0, 2 * np.pi, 200)
    return z + h * (0.42 * WIDE * k * np.cos(a) + 1j * (0.80 + 0.21 * k * np.sin(a)))


def _cloud(b, z, h, t, glow):
    """The mushroom as a turning wire frame: a stem and a rolling ring of fire."""
    a = np.linspace(0, 2 * np.pi, 90)
    front = np.where(np.sin(a) < 0, 1.0, 0.15)
    spin = 0.5 * t
    boil = lambda q, v: 1 + 0.055 * np.sin(5 * q + 3 * v + 1.4 * t) + 0.035 * np.sin(9 * q - 2.1 * t)
    ring = lambda y, r, q=a: z + h * (WIDE * r * np.cos(q) + 1j * (y + 0.26 * r * np.sin(q)))
    for k in range(9):  # rings run up the stem
        v = (k + (0.9 * t) % 1) / 9
        r = 0.075 + 0.17 * (1 - v) ** 3.5 + 0.05 * v**4
        b.line(ring(0.70 * v, r * boil(a, v)), 1.1 * glow * front, AMBER)
    for k in range(12):
        q = 2 * np.pi * k / 12 + spin
        v = np.linspace(0, 1, 20)
        r = 0.075 + 0.17 * (1 - v) ** 3.5 + 0.05 * v**4
        b.line(ring(0.70 * v, r, q), glow * (1.0 if np.sin(q) < 0 else 0.15), AMBER)
    p = np.linspace(0, 1, 40)  # the cap, from under its brim to the crown
    knots = [0, 0.2, 0.42, 0.62, 0.82, 1]
    wide = PchipInterpolator(knots, [0.09, 0.27, 0.43, 0.42, 0.27, 0.0])
    high = PchipInterpolator(knots, [0.66, 0.60, 0.69, 0.84, 0.96, 1.0])
    b.blank(_crown(z, h), 1 - 0.9 * min(1, glow))
    for k in range(14):  # it rolls outwards and up for ever
        v = (k + (1.3 * t) % 1) / 14
        r = wide(v) * boil(a, 6 * v)
        b.line(ring(high(v), r), 1.35 * glow * front * min(1, 6 * v, 7 * (1 - v)), AMBER)
    for k in range(22):
        q = 2 * np.pi * k / 22 + spin
        r = wide(p) * boil(q, 6 * p)
        b.line(ring(high(p), r, q), glow * (1.0 if np.sin(q) < 0 else 0.12), AMBER)
    for k in range(7):  # the white-hot heart
        r = 0.20 * (k + 0.5 + 0.5 * np.sin(3 * t + k)) / 7
        b.line(ring(0.80, r * boil(a, k)), 0.75 * glow, ICE)
    for k, r in enumerate((0.36, 0.47, 0.60)):  # the skirt of dust
        b.line(ring(0.015, r * boil(a, k)), (1.0 - 0.27 * k) * glow * front, AMBER)


def _plain(b, base, line, age):
    """The ground in perspective, with the shock wave running over it."""

    def X(x, far):
        r = np.hypot(x, 2.6 * (far - 2.4))
        wave = np.zeros_like(r)
        if age > 0:
            wave = 0.85 * np.exp(-(((r - 2.4 * age) / 0.55) ** 2) - 0.40 * age)
            wave = wave * np.cos(5 * (r - 2.4 * age))
        return base.real + 40 + 330 * x / far + 1j * (line - 215 / far + 105 + 130 * wave / far), wave

    for far in 1.0 / np.linspace(0.49, 1.5, 13):
        x = np.linspace(-6, 6, 260)
        z, wave = X(x, np.full_like(x, far))
        b.line(z, 0.42 + 1.6 * np.abs(wave), GREEN)
    for x in np.arange(-6, 6.1, 0.5):
        far = 1.0 / np.linspace(0.49, 1.5, 60)
        z, wave = X(np.full_like(far, x), far)
        b.line(z, 0.36 + 1.6 * np.abs(wave), GREEN)


def _front(b, z, age):
    """The blast wave: a dome of pressed air and its bright foot on the ground."""
    a = np.linspace(0, np.pi, 160)
    for k in range(4):
        r = 330 * (age - 0.07 * k)
        if r <= 0:
            continue
        a_ = np.exp(-1.1 * age) * (1.7 if k == 0 else 0.75 - 0.15 * k)
        b.line(z + r * (np.cos(a) + 0.8j * np.sin(a)), a_, ICE if k == 0 else AMBER)
        b.line(oval(z, r, 0.24 * r, 0, True, 160), 1.2 * a_, AMBER)


def _missile(b, z, way, s, a=1.0):
    q = z + s * way * np.array([1.5, 0.7 + 0.35j, -1 + 0.35j, -1.5 + 0.8j, -1.5 - 0.8j, -1 - 0.35j, 0.7 - 0.35j])
    b.line(q, a, AMBER, True)


def _fat_man(b, q, up, s):
    """The bomb as a wire frame: a fat ellipsoid with a box of fins."""
    X = lambda x, y: q + s * up * (np.asarray(y) - 1j * np.asarray(x))
    a = np.linspace(0, 2 * np.pi, 60)
    fins = X([-0.26, -0.62, -0.62, 0.62, 0.62, 0.26], [0.85, 1.25, 1.72, 1.72, 1.25, 0.85])
    b.blank(fins)
    b.line(fins, 1.0, AMBER, True)
    b.line(X([-0.62, 0.62], [1.25, 1.25]), 0.8, AMBER)
    for x in (-0.2, 0.2):
        b.line(X([x * 0.8, x], [0.9, 1.72]), 0.6, AMBER)
    hull = X(0.86 * np.cos(a), 1.04 * np.sin(a))
    b.blank(hull)
    b.line(hull, 1.35, AMBER)
    for k in (-0.62, -0.25, 0.25, 0.62):
        b.line(X(0.86 * k * np.cos(a[:31] - np.pi / 2), 1.04 * np.sin(a[:31] - np.pi / 2)), 0.6, AMBER)
    for y in (-0.62, -0.2, 0.25, 0.65):
        w = 0.86 * np.sqrt(1 - (y / 1.04) ** 2)
        b.line(X(w * np.cos(a[30:]), y + 0.14 * np.sin(a[30:])), 0.75, AMBER)


def _tube(b, z, r):
    """The round face of a small tube."""
    b.blank(oval(z, r, r))
    b.line(oval(z, r, r, 0, True), 1.0)
    b.line(oval(z, r + 7, r + 7, 0, True), 0.4)


# What he wins and Moscow loses, a zero-sum game: rows are his choice, columns are theirs.
# With 299 bombs against 5 it pays to strike; between equals the value would be zero.
# The payoffs are invented, the numbers of bombs are the estimates for 1950.
GAME = np.array([[7, 9], [-3, 0]])
ARMS = 299, 5


def _choice(b, z, t):
    """His theorem at work: the beam wanders over the game until the finger comes down."""
    _tube(b, z, 112)
    u = t % CYCLE
    chosen = BLAST - 0.5 < u < BLAST + 2.8
    flash = 1.2 * np.exp(-1.5 * max(0, u - BLAST)) if chosen else 0.0
    lit = (0, 0) if chosen else ((1, 1), (0, 1), (1, 0), (1, 1), (0, 1), (1, 0))[int(2.2 * t) % 6]
    w, h = 26, 20  # half a cell
    o = z + 3 + 8j
    for k in (-1, 0, 1):
        b.line([o + 2 * k * w - 2j * h, o + 2 * k * w + 2j * h], 0.7)
        b.line([o - 2 * w + 2j * k * h, o + 2 * w + 2j * k * h], 0.7)
    low, high = GAME.min(1), GAME.max(0)  # the worst of each row, the best of each column
    for i, word in enumerate(("BOMB", "WAIT")):
        x, y = (2 * i - 1) * w, (1 - 2 * i) * h
        b.text(word, o + x + 1j * (2 * h + 8), 14, 1.0)
        b.text(word, o - 2 * w - 24 + 1j * (y - 5), 14, 1.0)
        for value, q, best in (
            (low[i], o + 2 * w + 19 + 1j * y, low.max()),
            (high[i], o + x - 1j * (2 * h + 14), high.min()),
        ):
            hit = chosen and value == best
            b.text(str(value).replace("-", "\u2212"), q - 6j, 16, 1.4 + flash if hit else 0.7, AMBER)
            if hit:
                b.line(oval(q, 12, 12, 0, True), 0.9 + flash, AMBER)
        for j in range(2):
            m = o + (2 * j - 1) * w + 1j * y
            on = (i, j) == lit
            value = str(GAME[i, j]).replace("-", "\u2212")
            b.text(value, m - 8j, 22, 1.6 + flash if on else 0.75, AMBER if on else GREEN)
            for g in (4, 7) if on else ():
                e = np.array([-1 - 1j, 1 - 1j, 1 + 1j, -1 + 1j])
                b.line(m + (w - g) * e.real + 1j * (h - g) * e.imag, 1.0 + flash, AMBER, True)
    b.text("1950", z + 76j, 16, 0.9)
    b.text(f"USA {ARMS[0]} : {ARMS[1]} USSR", z - 78j, 14.5, 1.3, AMBER)
    b.text("max min = min max" + (f" = {low.max()}" if chosen else ""), z - 141j, 18, 1.0)


@lru_cache(1)
def _memory(n=24, steps=400):
    """Rule 30, one of the simplest of the automata he began."""
    out = np.zeros((steps, n), bool)
    out[0, [n // 2, 3]] = True
    for a, b in zip(out, out[1:]):
        b[:] = np.roll(a, 1) ^ (a | np.roll(a, -1))
    return out


def _store(b, z, t, r=80):
    """A Williams tube: his machine kept its memory as dots and dashes on a screen."""
    _tube(b, z, r)
    n, top = 24, int(6 * t)
    bits = _memory()[np.arange(top, top + n) % 376][::-1]
    y, x = np.mgrid[0:n, 0:n] - (n - 1) / 2
    step = 0.058 * r
    q = z + step * (x - 1j * y)
    b.dots(q[~bits], 0.8)
    dash = q[bits][:, None] + step * np.linspace(-0.35, 0.35, 6)
    b.dots(dash, 0.8)
    b.dots(q[0][:, None] + step * np.linspace(-0.4, 0.4, 7), 0.5, AMBER)


def _click(u):
    """How far the finger has come down to the button, and how far it pushes it, 0..1."""
    ease = lambda a, b: (lambda v: v * v * (3 - 2 * v))(np.clip((u - a) / (b - a), 0, 1))
    touch = ease(BLAST - 0.80, BLAST - 0.40) - ease(BLAST + 0.45, BLAST + 0.95)
    press = ease(BLAST - 0.40, BLAST - 0.10) - ease(BLAST + 0.20, BLAST + 0.45)
    return touch, press


def _limb(b, points, radii, a=1.0, gap=4.6, tip=True):
    """A finger, a palm or a sleeve: a bent tube, scanned across like the face."""
    k = np.arange(len(points))
    v = np.linspace(0, k[-1], 80)
    z, r = CubicSpline(k, np.array(points)), PchipInterpolator(k, radii)
    c, w = z(v), r(v)
    d = np.gradient(c)
    d /= np.abs(d)
    end = np.linspace(np.pi / 2, -np.pi / 2, 16)
    cap = c[-1] + w[-1] * d[-1] * np.exp(1j * end) if tip else c[-1:]
    side = np.concatenate([c + 1j * d * w, cap, (c - 1j * d * w)[::-1]])
    b.blank(side)
    b.line(side, 0.85 * a, ICE)
    along = np.concatenate([[0], np.cumsum(np.abs(np.diff(c)))])
    q = np.linspace(0, np.pi, 30)
    for s in np.arange(gap, along[-1], gap):
        m = np.interp(s, along, np.arange(80))
        i = int(m)
        across = 1j * d[i] * np.cos(q) + 0.30 * d[i] * np.sin(q)
        light = np.clip((across * np.conj(np.exp(2.3j))).real, 0, 1) ** 1.4
        b.line(np.interp(s, along, c.real) + 1j * np.interp(s, along, c.imag) + w[i] * across,
               a * (0.12 + 0.62 * light), ICE)


def _arm(b, tip, hero, r, rot):
    """His left arm, from the seam of the shoulder to the ``tip`` of the forefinger."""
    H = lambda *v: [tip + 1.2 * complex(x, y) for x, y in v]
    wrist = H((-112, 6))[0]
    shoulder = hero + r * np.exp(1j * rot) * (1.14 - 1.60j)
    elbow = (shoulder + wrist) / 2 + 22 - 62j
    way = (wrist - elbow) / abs(wrist - elbow)
    sleeve = [shoulder, 0.55 * shoulder + 0.45 * elbow + 6j, elbow, wrist - 22 * way]
    _limb(b, sleeve, [48, 45, 41, 31], 0.95, 8, False)
    _limb(b, [wrist - 26 * way, wrist - 6 * way], [28, 26], 1.6, 5, False)  # the cuff
    b.disc(wrist - 16 * way + 12, 4, 1.2, AMBER)
    for x, y in ((-20, -7), (-9, -3), (2, 1)):  # three folded fingers behind, farthest first
        knuckle = H((-52 + x, 36 + y), (-22 + x, 30 + y), (-19 + x, 12 + y), (-30 + x, -6 + y))
        _limb(b, knuckle, [12, 11.5, 11, 9.5], 1.1)
    _limb(b, H((-114, 5), (-86, 20), (-52, 33)), [18, 25, 17], 1.3)
    # the forefinger: three straight bones and the two joints between them
    bones = H((-62, 36), (-46, 42), (-31, 46), (-20, 40), (-11, 27), (-5, 17), (0, 7))
    _limb(b, bones, [14, 13, 12.5, 11.5, 9.5, 9.5, 7], 1.5, 4)
    for m in (-1, 1):
        b.line(H((-31 + 3 * m, 50), (-27 + 3 * m, 39)), 0.9, ICE)
    _limb(b, H((-104, 10), (-84, -6), (-62, -9), (-40, 1)), [14, 14, 11.5, 8.5], 1.4, 4)
    b.line(oval(H((-39, 3))[0], 7, 4.5, 0.45, True), 1.0, ICE)
    b.line(oval(H((4, 10))[0], 3.2, 6.5, 0.35, True), 1.0, ICE)


def _swing(x, length=170.0, dt=1 / 24, g=2600.0):
    """Angles of a receiver hung from a phone that moves along ``x`` (pixels a frame).

    A damped pendulum in the accelerating frame of its hook; every blast gives it a push.
    """
    push = np.gradient(np.gradient(x, dt), dt) if len(x) > 2 else np.zeros(len(x))
    angle, speed, out, n = 0.22, 0.0, [], 8
    for f, a in enumerate(push):
        out.append(angle)
        if abs((f * dt - BLAST - 0.6) % CYCLE) < dt:
            speed += 2.6
        for _ in range(n):
            force = -g * np.sin(angle) - a * np.cos(angle)
            speed += (force / length - 0.35 * speed) * dt / n
            angle += speed * dt / n
    return np.array(out)


def _phones(b, st, f):
    """The hot line to Moscow: both receivers are off the hook."""
    held = [e for e, k in zip(st.s.edges, st.s.look) if k == "coil" and e[1] == st.s.hero]
    for post, _ in held:
        path = st.Z(st.node[post])
        left = path[0].real < W / 2
        q = path[f] + (48 + 152j if left else -78 + 152j)
        angle = _swing(path.real)[f] if left else -_swing(-path.real)[f]
        case = q + 1.3 * np.array([-36 - 28j, 36 - 28j, 26 + 24j, -26 + 24j])
        b.blank(case)
        b.line(case, 1.6, AMBER, True)
        b.line(q + 0.9 * (case - q), 0.45, AMBER, True)
        dial = q - 3j
        b.line(oval(dial, 25, 25, 0, True), 1.3, AMBER)
        b.line(oval(dial, 9, 9, 0, True), 0.9, AMBER)
        for k in range(10):
            b.line(oval(dial + 17 * np.exp(1j * (0.56 * k + 0.2)), 3, 3, 0, True), 1.0, AMBER)
        for m in (-1, 1):  # the empty cradle
            b.line(q + np.array([20 * m + 31j, 20 * m + 45j, 35 * m + 48j]), 1.5, AMBER)
        hook = q - 36j
        up = -1j * np.exp(1j * angle)  # points down along the cord
        low = hook + 74 * up
        b.line(helix(hook, low, 9, 10), 1.3, AMBER)
        half = [(0, -5), (2, 12), (16, 25), (30, 20), (29, 8), (42, 7)]
        shape = half + [(84 - x, y) for x, y in half[::-1]] + [(66, -9), (42, -11), (18, -9)]
        shell = loop([low + 1.22 * up * complex(x, y - 4) for x, y in shape], 110)
        b.blank(shell)
        b.line(shell, 1.7, AMBER, True)
        for x in (16, 68):  # the discs of the ear and the mouth
            b.line(low + 1.22 * up * np.array([x - 9 + 13j, x + 9 + 13j]), 1.0, AMBER)


def armageddon_ground(st):
    """The dark glass of the tube and the light of the room in it."""
    y, x = np.mgrid[0:W, 0:W] / W - 0.5
    fall = np.clip(1.15 - 1.5 * (x * x + y * y), 0, 1)[..., None]
    glass = np.array([5, 17, 17.0]) * fall + 1.2 * noise(9, 0.8)[..., None]
    return np.clip(glass, 0, 255).astype(np.uint8)


def armageddon(sh, st, f, t):
    s, b = st.s, Beam()
    N = lambda n: st.Z(st.node[n, f])
    u = t % CYCLE
    age = u - BLAST
    base, hero = N(s.dream), N(s.hero) + 42j
    line = base.imag - 60  # the horizon
    zero = base + 40 - 1j * (base.imag - line + 52)
    grow = np.clip(age / 2.0, 0, 1) ** 0.45 if age > 0 else 0.0
    fade = np.clip((CYCLE - 0.15 - u) / 1.1, 0, 1)

    size = grow * min(500, 1035 - zero.imag)

    def edge(g):
        """The elastic edge at frame ``g``, knocked outwards by the blast wave."""
        rim = outline(st, s.skin, g, 6)
        late = (t - (f - g) * t / max(f, 1)) % CYCLE - BLAST - 0.45
        if late <= 0:
            return rim
        d = rim - zero
        kick = 46 * np.exp(-1.5 * late) * np.sin(7 * late) * (d.imag > 0)
        return rim + kick * np.clip(d.imag / 200, 0, 1) * d / np.abs(d)

    # what he dreams of
    for r in range(1, 5):
        q = oval(base + 40 + 1j * (line - base.imag), 105 * r, 105 * r, 0, True, 90)
        b.line(q, 0.16)
    for x in range(-5, 6):
        b.line([base + 40 + 80 * x + 1j * (line - base.imag), base + 40 + 80 * x + 600j], 0.07)
    rim = edge(f)
    b.blank([-9 - 9j, W + 9 - 9j, W + 9 + 1j * line, -9 + 1j * line])
    _plain(b, base, line, age)
    if age > 0 and fade > 0:
        _cloud(b, zero, size, t, fade * (1 + 1.2 * np.exp(-3 * age)))
    if 0 < age < 3:
        _front(b, zero, age)
    if 0 < age < 0.7:  # the flash swells and dies within a second
        for r in np.arange(10, 230, 7):
            b.line(oval(zero + 20j, r, 0.8 * r, 0, True), 0.9 * np.sin(np.pi * age / 0.7) * (1 - r / 240), AMBER)
    for a, c, w, kind in s.towers:
        foot, top = N(a), N(c)
        late = age - abs(foot - zero) / 330  # the wave has to get there first
        if late > 0:
            top += np.sign((foot - zero).real) * 60 * np.exp(-1.6 * late) * np.sin(6 * late)
        _tower(b, foot, top, w, kind)
    v = 1 + (u - BLAST) / FLIGHT if u < BLAST else (u - CYCLE - BLAST) / FLIGHT + 1
    if v > 0:  # three arcs meet in one point
        for x, h in ((-420, 330), (440, 300), (-250, 420)):
            k = np.linspace(0, 1, 90)
            arc = zero + x * (1 - k) + 1j * h * (1 - k * k)
            b.line(arc, 0.22 * (np.arange(90) % 6 < 3), AMBER)
            past = k <= v
            b.line(arc[past], 1.3 * np.exp((k[past] - v) * 5), AMBER) if past.sum() > 1 else None
            here = zero + x * (1 - v) + 1j * h * (1 - v * v)
            way = -x - 2j * h * v
            _missile(b, here, way / abs(way), 9, 1.6)
    # the cloud is too big for the dream and breaks out of it
    burst = _crown(zero, size, 1.12) if age > 0 and fade > 0 else None
    b.only(rim, burst)

    # the rest of the big board is drawn apart, then the two are added
    dream, b.light = b.light, np.zeros_like(b.light)
    for k in range(12, -1, -1):  # the elastic edge leaves an afterglow
        if k in (0, 4, 8, 12) and f >= k:
            b.line(edge(f - k), 1.5 if k == 0 else 0.42 - 0.03 * k, GREEN, True)
    inner = rim.mean() + (rim - rim.mean()) * 0.965
    b.line(inner, 0.35, GREEN, True)
    for i in range(0, len(rim), 3):
        b.line([inner[i], inner[i] + (rim[i] - inner[i]) * (0.4 if i % 15 else 1)], 0.5)
    if burst is not None:
        b.blank(_crown(zero, size), 1 - 0.92 * fade)
    b.light += dream
    for a, c, strain in springs(st, f, "coil"):
        if abs(c - N(s.hero)) < 1:  # what holds his head stays out of sight
            continue
        b.line(helix(a, c, 9, 15), 0.9 + np.clip(2 * abs(strain), 0, 0.6))
        b.line(oval(a, 7, 7, 0, True), 1.0)
    for i, n in enumerate(st.pend):
        path = st.Z(st.fine[i][max(0, 4 * f - 150) : 4 * f + 1])
        if len(path) > 1:
            b.line(path, 0.95 * np.exp(-np.arange(len(path))[::-1] / 42), AMBER)
    for joints, up, k in bobs(st, f):
        b.line(joints, 1.0)
        b.line(oval(joints[1], 7, 7, 0, True), 1.1)
        _fat_man(b, joints[-1], up, 42 if k == 0 else 33)

    _choice(b, 128 + 160j, t)
    _store(b, W - 97 + 378j, t)
    b.text("S = \u2212Tr \u03c1 log \u03c1", W - 100 + 270j, 17, 0.9)

    _phones(b, st, f)
    a, c = max(0, f - 2), min(st.T - 1, f + 2)
    speed = 6 * (st.node[s.hero, c] - st.node[s.hero, a]).real / max(1, c - a)
    look = st.look(st.node[s.hero, f], f)
    lean = float(np.clip(-0.05 * speed, -0.2, 0.2))
    if st.person == "neumann":
        yaw = 0.30 * np.sin(0.75 * t) + 0.10 * np.clip(speed, -1, 1)
        skull = 540 + 1.5 * (hero.real - 540) + 1j * (hero.imag + 38)
        hero = 540 + 0.25 * (hero.real - 540) + 278j
        _head(b, hero, skull, 160, 1.6 * lean, t, look, yaw, st.hat)
    else:
        _scan(b, st, hero, 150, lean, t, look)

    touch, press = _click(u)
    x, y = W - 92, N(s.button).imag - 25  # the button is a mass on a spring too
    y += (62 - y) * press
    box = np.array([x - 58 + 6j, x + 58 + 6j, x + 48 + 34j, x - 48 + 34j])
    cap = loop([x + 1j * y + q for q in (-44, -36 + 24j, 33j, 36 + 24j, 44, -9j)], 40)
    b.blank(box)
    b.line(box, 1.0, GREEN, True)
    b.line(helix(x + 34j, x + 1j * y, 4, 17), 1.0)
    b.blank(cap)
    b.line(cap, 1.6 + 1.2 * press, AMBER, True)
    for k in (0.75, 0.5, 0.25):
        b.line(x + 1j * y + 8j + (cap - x - 1j * y - 8j) * k, 0.6 + 1.6 * press, AMBER, True)
    if st.person:
        hover = 168 + 5 * np.sin(1.7 * t)
        _arm(b, x + 1j * (hover + (y + 33 - hover) * touch), hero, 160, 0.48 * lean)
    light = b.glass()
    back = sh.im[..., :3].astype(np.float32) / 255
    sh.im[..., :3] = np.clip(255 * (back + light * (1 - back)), 0, 255).astype(np.uint8)


def armageddon_finish():
    """The lines of the raster and a pale window reflected in the curved glass."""
    y, x = np.mgrid[0:W, 0:W].astype(np.float32)
    raster = 1 - 0.13 * (y % 3 == 2)
    u, v = x / W - 0.5, y / W - 0.5
    raster *= np.clip(1.10 - 0.75 * (u * u + v * v), 0, 1)
    shine = 9 * np.exp(-(((u + 0.36) / 0.16) ** 2 + ((v + 0.40) / 0.09) ** 2))
    raster, shine = raster[..., None], shine[..., None] * np.array([0.7, 1.0, 1.0], np.float32)
    return lambda im: np.clip(im * raster + shine, 0, 255).astype(np.uint8)


PHOSPHOR_SCENES = {"armageddon": (armageddon_ground, armageddon, armageddon_finish)}
