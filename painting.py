"""A small painting kit: every picture is a heap of brush strokes.

``Paint`` collects bristles in painter's order, ``Canvas`` rasterises them with
one matplotlib LineCollection. Coordinates are canvas pixels as complex numbers.
"""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path
from matplotlib.textpath import TextPath
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter

W = 1080  # canvas side, pixels


def col(h):
    return np.array(to_rgb(h))


INK = col("#1d0f12")
RED, YEL, BLU, GRN, PNK, ORA, LIL, WHT, TUR = map(
    col,
    (
        "#d8201f",
        "#f4cf1c",
        "#1f49b8",
        "#3f9a2f",
        "#ee8f9b",
        "#ee7417",
        "#9a5bb5",
        "#f3ead2",
        "#2aa79b",
    ),
)
BRN, LILC, VIO, HOT, BAND, HAIR = map(
    col, ("#8a4b22", "#cf9fdc", "#8a5cae", "#f0276e", "#f2d21a", "#4a3a34")
)
BLK = INK
CC = [RED, YEL, BLU, GRN, LIL, ORA, TUR, PNK]
FACES = [
    (PNK, GRN),
    (YEL, RED),
    (TUR, ORA),
    (col("#e9a56b"), BLU),
    (LIL, YEL),
    (col("#a8bf4a"), RED),
]
_FONT = FontProperties(family="DejaVu Sans")
_GLYPHS = {}


class Paint:
    """Collects bristles in painter's order; coordinates are pixels as complex numbers."""

    def __init__(s, seed):
        s.r = np.random.default_rng(seed)
        s.L, s.C, s.W = [], [], []

    def stroke(s, z, w, c, dry=0.35, jit=0.07, a=1.0, wob=0.0, taper=0):
        r = s.r
        z = np.asarray(z, complex)
        if wob:
            z = (
                z
                + wob
                * (
                    np.convolve(r.normal(size=len(z) + 4), np.ones(5) / 5, "valid")
                    + 1j * np.convolve(r.normal(size=len(z) + 4), np.ones(5) / 5, "valid")
                )
                * 2
            )
        d = np.gradient(z)
        n = 1j * d / (np.abs(d) + 1e-6)
        nb = 1 if w < 7 else max(3, int(w / 3.2))
        m = len(z)
        c = np.asarray(c)
        tone = r.normal(0, jit, 3) * 0.5
        for q in (np.linspace(-0.42, 0.42, nb) if nb > 1 else [0]):
            i0 = int(m * r.random() * dry * 0.35)
            i1 = m - int(m * r.random() * dry * 0.8)
            if i1 - i0 < 2:
                continue
            e = z[i0:i1] + n[i0:i1] * (
                q * w * (1 - taper * np.linspace(0, 1, m)[i0:i1]) + r.normal(0, 0.5)
            )
            s.L.append(np.column_stack([e.real, e.imag]))
            s.W.append(w * r.uniform(0.85, 1.15) if nb == 1 else w / nb * r.uniform(0.9, 1.9))
            s.C.append((*np.clip(c + tone + r.normal(0, jit), 0, 1), a))

    def line(s, z0, z1, w, c, n=8, **k):
        s.stroke(z0 + (z1 - z0) * np.linspace(0, 1, n), w, c, **k)

    def ring(s, c, r, w, colr, sq=1.0, ang=0, turns=1.12, wob=0.03, **k):
        th = s.r.uniform(0, 6.28) + np.linspace(0, 2 * np.pi * turns, 30 if r < 100 else 110)
        rr = r * (
            1
            + wob * np.sin(2 * th + s.r.uniform(0, 6))
            + wob * 0.7 * np.sin(3 * th + s.r.uniform(0, 6))
        )
        s.stroke(
            c + np.exp(1j * ang) * rr * (np.cos(th) + 1j * sq * np.sin(th)), w, colr, dry=0.12, **k
        )

    def blob(s, c, r, colr, ang=None, sq=1.0, w=None, rot=0, **k):
        """Fill an ellipse with parallel dabs."""
        w = w or max(5, r * 0.5)
        ang = s.r.uniform(0, 3.14) if ang is None else ang
        e = np.exp(1j * ang)
        for y in np.arange(-r + w * 0.4, r, w * 0.62):
            h = np.sqrt(max(0, r * r - y * y))
            t = np.linspace(-1, 1, 7)
            z = (t * h + 1j * (y + 0.12 * r * (t**2 - 0.4))) * e
            z = z.real + 1j * sq * z.imag
            s.stroke(c + z * np.exp(1j * rot), w, colr, dry=0.14, **k)


class Canvas:
    """Rasterises a Paint over an optional background image."""

    def __init__(self, grain_seed=3):
        self.fig = Figure(figsize=(W / 100, W / 100), dpi=100)
        self.agg = FigureCanvasAgg(self.fig)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.axis("off")
        g = np.random.default_rng(grain_seed)
        fibre = gaussian_filter(g.normal(size=(W, W)), (0.6, 5)) + gaussian_filter(
            g.normal(size=(W, W)), (5, 0.6)
        )
        self.weave = 1 + 0.032 * fibre / fibre.std()

    def show(self, paint, background=None):
        for artist in list(self.ax.images) + list(self.ax.collections):
            artist.remove()
        if background is not None:
            self.ax.imshow(background, extent=(0, W, 0, W), interpolation="nearest", zorder=0)
        self.ax.add_collection(
            LineCollection(
                paint.L,
                colors=paint.C,
                linewidths=np.array(paint.W) * 0.72,
                zorder=1,
                capstyle="round",
                joinstyle="round",
            )
        )
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(0, W)
        self.agg.draw()
        return np.asarray(self.agg.buffer_rgba())[..., :3].copy()

    def varnish(self, image):
        """Emboss the strokes and press the picture into a canvas weave."""
        im = image / 255.0
        low = gaussian_filter(im.mean(-1), 0.8)
        relief = np.roll(low, (2, 2), (0, 1)) - np.roll(low, (-2, -2), (0, 1))
        light = self.weave + np.clip(-0.65 * relief, -0.14, 0.2)
        return (np.clip(im * light[..., None], 0, 1) * 255).astype(np.uint8)


def face(p, c, r, rot, gap, i, look, t):
    """A small grotesque mug; the mouth opens as its springs stretch."""
    skin, hair = FACES[i % 6]
    e = np.exp(1j * rot)
    P = lambda x, y: c + r * (x + 1j * y) * e
    for k in range(9):  # hair or a hat
        a = 0.5 + k * 0.27
        p.line(
            P(0.8 * np.cos(a), 0.85 * np.sin(a)),
            P((1.15 + 0.12 * (k % 2)) * np.cos(a + 0.1), 1.5 * np.sin(a)),
            r * 0.17,
            hair,
            n=5,
        )
    p.blob(c, r, skin, sq=1.12, ang=0.4 + i, rot=rot, w=r * 0.36)
    p.stroke([P(-0.75, -0.45), P(-0.45, -0.85), P(0.1, -1.0), P(0.55, -0.8)], r * 0.22, skin * 0.6)
    for sx in (-1, 1):
        p.blob(P(sx * 0.56, -0.12), r * 0.2, np.clip(skin * 0.4 + RED * 0.7, 0, 1), w=r * 0.16)
    p.ring(c, r, r * 0.12, INK, sq=1.12, ang=rot)
    for sx, z in ((-1, 0.30 + 0.05 * (i % 2)), (1, 0.24 + 0.07 * (i % 3 == 0))):  # mismatched eyes
        q = P(sx * 0.36, 0.28 + 0.05 * sx * (i % 2))
        p.blob(q, r * z, WHT, w=r * 0.16)
        p.ring(q, r * z, r * 0.07, INK)
        p.blob(q + look * r * z * 0.45, r * 0.11, INK, w=r * 0.1)
        p.stroke(
            [P(sx * 0.62, 0.62), P(sx * 0.36, 0.70 + 0.06 * i % 0.1), P(sx * 0.1, 0.56)],
            r * 0.11,
            INK,
        )
    p.stroke(
        [P(-0.02, 0.25), P(0.16, -0.02), P(0.2, -0.16), P(0, -0.2), P(-0.1, -0.14)],
        r * 0.14,
        np.clip(skin * 0.75 + RED * 0.3, 0, 1),
    )
    p.stroke([P(0.0, 0.22), P(0.2, -0.12), P(-0.04, -0.2)], r * 0.06, INK)
    g = np.clip(gap, 0.05, 0.42)
    m = P(0.02, -0.52)
    p.blob(m, r * 0.42, RED * 0.62, sq=g / 0.42, ang=0, rot=rot, w=r * 0.14)
    for x in np.linspace(-0.27, 0.27, 4)[(i % 2) :]:
        p.line(P(x, -0.52 + g * 0.85), P(x + 0.02, -0.52 + g * 0.2), r * 0.12, WHT, n=4)
    p.ring(m, r * 0.43, r * 0.085, INK, sq=max(0.12, g / 0.42), ang=rot)


def spring(p, a, b, l0, w, coils, amp, c1):
    """A hand-drawn zigzag, coloured by strain."""
    d = b - a
    L = abs(d) + 1e-6
    u = d / L
    st = L / l0 - 1
    am = amp * np.clip(1 - 0.8 * st, 0.35, 1.9)
    k = np.arange(2 * coils + 1)
    s_ = np.concatenate([[0, 0.07], 0.1 + 0.8 * (k + 0.5) / len(k), [0.93, 1]])
    y = np.concatenate([[0, 0], am * np.where(k % 2, 1, -1.0), [0, 0]])
    z = a + u * (s_ * L + 1j * y)
    t = np.arange(len(z))
    tt = np.linspace(0, len(z) - 1, 4 * len(z))
    z = np.interp(tt, t, z.real) + 1j * np.interp(tt, t, z.imag)
    c = c1 + (RED - c1) * np.clip(2.2 * st, 0, 1) + (BLU - c1) * np.clip(-2.2 * st, 0, 1)
    p.stroke(z + 1.5 - 2j, w * 1.7, INK, dry=0.05, jit=0.03)
    p.stroke(z, w, np.clip(c, 0, 1), dry=0.08)


def ground(seed, sky, mid, low, horizon=-0.62, disc=0.9, wave=0.1):
    p = Paint(100 + seed)
    base = np.random.default_rng(1)
    p.L.append(np.array([[0, W / 2], [W, W / 2]]))
    p.C.append((*col(mid[-1]) * 0.85, 1))
    p.W.append(W * 1.2)
    for i in range(950):
        x, y = base.uniform(-40, W + 40, 2)
        u, v = (x / W * 2 - 1), (y / W * 2 - 1)
        rr = np.hypot(u, v)
        if v < horizon + wave * np.sin(5 * u):
            c, a = low[i % len(low)], 0.1
        elif rr > disc:
            c, a = sky[i % len(sky)], 1.2 + 2 * u
        else:
            c, a = mid[i % len(mid)], np.arctan2(v, u) + 1.57
        L = base.uniform(60, 170)
        a += base.normal(0, 0.35)
        t = np.linspace(-0.5, 0.5, 9)
        p.stroke(
            x + 1j * y + (t * L + 1j * 22 * t**2) * np.exp(1j * a),
            base.uniform(26, 52),
            col(c),
            dry=0.45,
            jit=0.06,
            a=0.92,
        )
    return p


def curve(z, n=40):
    z = np.array(z, complex)
    d = np.linspace(0, len(z) - 1, n)
    k = CubicSpline(range(len(z)), z) if len(z) > 3 else None
    return (
        k(d)
        if k is not None
        else np.interp(d, range(len(z)), z.real) + 1j * np.interp(d, range(len(z)), z.imag)
    )


def poly(p, z, w, c, outline=5, ang=0.0):
    """Fill a polygon with dabs, then an ink contour."""
    z = np.asarray(z, complex)
    if hasattr(p, "polygon"):  # a surface that fills shapes by itself
        return p.polygon(z, c, outline)
    path = Path(np.column_stack([z.real, z.imag]))
    m = z.mean()
    e = np.exp(1j * ang)
    q = (z - m) / e
    pad = w * 0.35
    for y in np.arange(q.imag.min() + pad, q.imag.max(), w * 0.62):
        t = np.arange(q.real.min(), q.real.max(), 5.0)
        s = m + (t + 1j * y) * e
        ok = path.contains_points(np.column_stack([s.real, s.imag]))
        s = s[ok]
        if len(s) > 3:
            p.stroke(s[::2] if len(s) > 8 else s, w, c, dry=0.1)
    if outline:
        p.stroke(np.append(z, z[:2]), outline, INK, dry=0.02, wob=0.6)


def fish(p, q, u, c, r):
    X = lambda x, y: q + r * u * (x + 1j * y)
    a = np.linspace(0, 6.28, 22)
    body = X(0.95 * np.cos(a), 0.48 * np.sin(a) * (1 - 0.25 * np.cos(a)))
    poly(p, [X(-0.75, 0), X(-1.45, 0.5), X(-1.25, 0), X(-1.45, -0.5)], r * 0.24, c * 0.75, 4)
    poly(p, body, r * 0.3, c, 5, np.angle(u))
    for x in (-0.4, -0.1, 0.2):
        p.stroke(curve([X(x, 0.3), X(x + 0.13, 0), X(x, -0.3)], 8), 3.4, INK, dry=0.2)
    p.blob(X(0.58, 0.14), r * 0.17, WHT, w=7)
    p.ring(X(0.58, 0.14), r * 0.17, 3.4, INK)
    p.blob(X(0.61, 0.14), r * 0.06, INK, w=5)
    p.stroke(curve([X(0.95, -0.02), X(0.78, -0.12), X(0.62, -0.1)], 8), 5, RED * 0.7)


def sausage(p, q, u, c, r):
    X = lambda x, y: q + r * u * (x + 1j * y)
    z = curve([X(-1.0, 0.1), X(-0.4, -0.14), X(0.4, -0.14), X(1.0, 0.12)], 20)
    p.stroke(z, r * 0.72, INK, dry=0)
    p.stroke(z, r * 0.58, RED * 0.8 + PNK * 0.15, dry=0.02)
    p.stroke(z + r * 0.12 * 1j * u, r * 0.12, PNK, dry=0.3)
    for x in (-0.45, 0, 0.45):
        p.line(X(x - 0.08, -0.32), X(x + 0.1, 0.08), 4, INK, n=4)
    p.line(X(-1.25, 0.2), X(-0.95, 0.1), 6, INK, n=4)
    p.line(X(1.25, 0.24), X(0.95, 0.12), 6, INK, n=4)


def mushroom(p, q, u, c, r):
    X = lambda x, y: q + r * u * (x + 1j * y)  # hangs by its cap
    poly(
        p,
        [X(-0.1, -0.3), X(1.0, -0.22), X(1.1, 0), X(1.0, 0.22), X(-0.1, 0.3)],
        r * 0.26,
        WHT,
        4.5,
        np.angle(u),
    )
    a = np.linspace(-1.57, 1.57, 14)
    poly(p, X(0.05 - 0.95 * np.cos(a), 0.95 * np.sin(a)), r * 0.3, c, 5, np.angle(u) + 1.57)
    for x, y in ((-0.55, 0.1), (-0.25, -0.5), (-0.22, 0.52)):
        p.blob(X(x, y), r * 0.14, WHT, w=7)


def boot(p, q, u, c, r, side=1):
    X = lambda x, y: q + r * u * (x + 1j * side * y)
    z = [
        X(-0.9, -0.35),
        X(0.35, -0.35),
        X(0.85, -0.4),
        X(0.9, 0.75),
        X(0.62, 1.0),
        X(0.32, 0.8),
        X(0.2, 0.3),
        X(-0.9, 0.3),
    ]
    poly(p, z, r * 0.28, c, 5, np.angle(u))
    p.line(X(0.93, -0.42), X(0.95, 0.85), r * 0.16, INK, n=5)
    p.line(X(-0.82, -0.34), X(-0.82, 0.3), r * 0.2, YEL, n=5)


def bauble(p, z, r, c, c2):
    p.blob(z, r, c, w=r * 0.5)
    p.stroke(z + r * 0.62 * np.exp(1j * np.linspace(-1.9, 0.1, 7)), r * 0.34, c * 0.55, dry=0.2)
    p.line(z + r * (-0.45 + 0.3j), z + r * (-0.05 + 0.52j), r * 0.28, c2, n=4)
    p.ring(z, r, max(2.6, r * 0.16), INK)


def hatch(p, z, ln, w=3, c=BLK, step=9, side=1, lean=0.3, jit=0.35):
    """Short parallel ticks standing on a contour."""
    z = np.asarray(z, complex)
    s = np.concatenate([[0], np.cumsum(np.abs(np.diff(z)))])
    q = np.arange(step / 2, s[-1], step)
    x = np.interp(q, s, z.real) + 1j * np.interp(q, s, z.imag)
    d = np.gradient(x) if len(x) > 1 else np.array([1])
    d = d / (np.abs(d) + 1e-9)
    for a, u in zip(x, d):
        p.line(
            a,
            a + ln * p.r.uniform(1 - jit, 1 + jit) * side * 1j * u * np.exp(1j * lean),
            w,
            c,
            n=3,
            dry=0,
        )


def head(p, c, r, rot, gap, look, i, t):
    """A tall lilac head cut out of black: hatching, hot pink dabs, sunken eyes."""
    e = np.exp(1j * rot)
    X = lambda x, y: c + r * (x + 1j * y) * e
    flip = 1 if i % 2 else -1
    Y = lambda x, y: X(flip * x, y)
    C = lambda *v: curve([Y(*q) for q in v], 26)
    fl = max(1.6, r * 0.030)
    base = [LILC, PNK * 0.97, col("#b9a6e8"), col("#e3b4c8"), col("#a7c0b0")][i % 5]
    hair = C(
        (-0.86, -0.1),
        (-1.0, 0.75),
        (-0.7, 1.5),
        (0, 1.78),
        (0.72, 1.6),
        (1.08, 0.8),
        (0.98, 0),
        (0.86, -0.8),
        (0.3, -1.35),
        (-0.35, -1.3),
        (-0.8, -0.75),
        (-0.86, -0.1),
    )
    poly(p, hair, max(8, r * 0.3), BLK, r * 0.09, rot + 1.4)
    skull = C(
        (-0.74, -0.1),
        (-0.80, 0.62),
        (-0.58, 1.28),
        (-0.02, 1.52),
        (0.52, 1.36),
        (0.70, 0.8),
        (0.62, 0.1),
        (0.60, -0.5),
        (0.18, -1.02),
        (-0.30, -1.0),
        (-0.64, -0.55),
        (-0.74, -0.1),
    )
    poly(p, skull, max(6, r * 0.2), base, r * 0.055, rot + 1.2)
    for (x, y), (x2, y2), cc, w in (
        ((-0.5, 0.1), (-0.55, 1.0), WHT, 0.13),
        ((-0.28, 0.75), (-0.1, 1.35), PNK, 0.16),
        ((0.42, 0.5), (0.3, 1.2), VIO, 0.17),
        ((0.12, 0.55), (0.02, 1.1), col("#9fb4ee"), 0.15),
        ((0.42, -0.1), (0.36, -0.55), VIO, 0.16),
        ((-0.48, -0.15), (-0.32, -0.6), PNK * 0.9, 0.16),
        ((-0.1, 1.3), (0.3, 1.25), WHT, 0.08),
    ):
        p.stroke(C((x, y), ((x + x2) / 2 + 0.05, (y + y2) / 2), (x2, y2)), r * w, cc, dry=0.3)
    for k in range(4):  # furrowed brow
        y = 0.72 + 0.19 * k
        w_ = C(
            (-0.50 + 0.05 * k, y - 0.04),
            (-0.2, y + 0.10),
            (0.1, y + 0.02 * (-1) ** k),
            (0.46 - 0.04 * k, y + 0.07),
        )
        p.stroke(w_, r * 0.05, BLK, dry=0.03)
        hatch(p, w_[3:-3], r * 0.10, fl, step=r * 0.085, side=-flip)
        p.stroke(w_[4:-6] + r * 0.055j * e, r * 0.035, np.ones(3), dry=0.4)
    for x, y, s in (
        (-0.46, 0.98, 0.13),
        (0.2, 1.18, 0.12),
        (-0.5, -0.16, 0.15),
        (0.44, 0.02, 0.11),
        (-0.05, 1.42, 0.09),
    ):
        p.stroke(C((x - s, y), (x, y + 0.03), (x + s, y - 0.03)), r * 0.11, HOT, dry=0.35)
    for sx, wd in ((-1, 0.30), (1, 0.27)):  # eyes
        E0 = (0.33 * sx - 0.02, 0.26 + 0.03 * sx)
        a = np.linspace(0, 6.4, 18)
        q = Y(*E0)
        p.stroke(
            C(
                (E0[0] - wd * 1.15, E0[1] + 0.02),
                (E0[0] - 0.05, E0[1] + 0.28),
                (E0[0] + wd * 1.1, E0[1] + 0.10),
            ),
            r * 0.13,
            BLK,
            dry=0.05,
        )
        poly(
            p,
            [Y(E0[0] + wd * np.cos(b) * 0.95, E0[1] + 0.135 * np.sin(b)) for b in a[:-1]],
            max(4, r * 0.09),
            col("#d9d6e6"),
            r * 0.055,
            rot,
        )
        iris = q + r * np.array([look.real * 0.10 + 1j * look.imag * 0.04])[0]
        p.blob(iris, r * 0.115, col("#5a3a58"), w=max(4, r * 0.09))
        p.blob(iris, r * 0.065, BLK, w=max(3, r * 0.06))
        p.line(iris + r * (-0.05 + 0.05j), iris + r * (-0.02 + 0.06j), r * 0.045, np.ones(3), n=3)
        for k in np.linspace(-1, 1, 6):
            p.line(
                Y(E0[0] + wd * 0.8 * k, E0[1] - 0.16 + 0.03 * abs(k)),
                Y(E0[0] + wd * 1.15 * k, E0[1] - 0.33 - 0.03 * (k * k)),
                fl,
                BLK,
                n=3,
                dry=0,
            )
    n_ = C((-0.10, 0.42), (-0.13, 0.05), (-0.24, -0.18), (-0.05, -0.30), (0.12, -0.20))
    p.stroke(n_, r * 0.06, BLK, dry=0.02)
    p.stroke(C((0.02, 0.36), (0.0, 0.05), (-0.06, -0.14)), r * 0.07, WHT, dry=0.25)
    p.line(Y(-0.15, -0.22), Y(-0.05, -0.24), r * 0.08, BLK, n=3)
    for s_, x in ((1, 0.62), (-1, -0.7)):
        hatch(
            p,
            C((x, 0.0), (x * 0.98, -0.3), (x * 0.86, -0.55)),
            r * 0.2,
            fl,
            step=r * 0.07,
            side=s_ * flip,
        )
    g = np.clip(gap, 0.06, 0.36)
    m = -0.58
    if i % 3 != 1:  # beard: a black mass with pale strands
        poly(
            p,
            C(
                (-0.60, -0.40),
                (-0.2, -0.36),
                (0.2, -0.38),
                (0.58, -0.42),
                (0.56, -1.0),
                (0.2, -1.55),
                (-0.25, -1.5),
                (-0.55, -1.0),
                (-0.60, -0.40),
            ),
            max(6, r * 0.2),
            BLK,
            0,
            rot + 1.5,
        )
        for k, x in enumerate(np.linspace(-0.44, 0.44, 7)):
            p.stroke(
                C(
                    (x, -0.80 - g * 0.5),
                    (x * 1.05 + 0.02 * np.sin(3 * t + k), -1.1),
                    (x * 0.8 + 0.05 * np.sin(3 * t + k), -1.42 + 0.25 * abs(x)),
                ),
                r * 0.065,
                [LILC, np.ones(3) * 0.92, VIO][k % 3],
                dry=0.15,
            )
    mouth = [Y(0.34 * np.cos(b), m + g * 0.62 * np.sin(b)) for b in np.linspace(0, 6.0, 14)]
    poly(p, mouth, max(4, r * 0.1), HOT * 0.55, r * 0.05, rot)
    for x in np.linspace(-0.22, 0.22, 5):
        p.line(Y(x, m + g * 0.55), Y(x + 0.01, m + g * 0.12), r * 0.07, WHT, n=3, dry=0)
    p.stroke(
        C(
            (-0.42, m + g * 0.75),
            (-0.1, m + g * 0.95 + 0.06),
            (0.05, m + g * 0.8),
            (0.42, m + g * 0.8),
        ),
        r * 0.10,
        BLK,
        dry=0.05,
    )


def band(p, zs, w, c):
    """One straight of the pentagram: a black plank with pale paint and ticks; it bends with the springs."""
    z = curve(zs, 40)
    d = np.gradient(z)
    n = 1j * d / np.abs(d)
    p.stroke(z, w * 1.5, BLK, dry=0)
    p.stroke(z + n * w * 0.10, w * 0.85, c, dry=0.03)
    p.stroke(z[2:-2] + n[2:-2] * w * 0.36, w * 0.16, np.ones(3), dry=0.4)
    hatch(p, z - n * w * 0.48, w * 0.52, 2.8, step=9, side=1)


def formula(p, s, z, size, c, ang=0.0, w=4.2):
    """A formula chalked by hand: the outline of every glyph is one wobbly stroke."""
    if s not in _GLYPHS:
        q = TextPath((0, 0), s, size=100, prop=_FONT)
        P_ = [a[:, 0] + 1j * a[:, 1] for a in q.to_polygons() if len(a) > 2]
        m = max(a.real.max() for a in P_) / 2
        _GLYPHS[s] = [a - m - 35j for a in P_]
    e = size / 100 * np.exp(1j * ang)
    for a in _GLYPHS[s]:
        a = np.append(a, a[:1])
        L = np.concatenate([[0], np.cumsum(np.abs(np.diff(a)))])
        t = np.linspace(0, L[-1], max(6, int(L[-1] * size / 100 / 6)))
        q = np.interp(t, L, a.real) + 1j * np.interp(t, L, a.imag)
        p.stroke(z + q * e, w, c, dry=0.03, jit=0.04, wob=0.5)


def upright(q, u, r):
    up = -u / 1j
    return lambda x, y: q + r * up * (x + 1j * y)


def cat(p, q, u, c, r):
    X = upright(q, u, r)
    p.stroke(
        curve([X(0.5, -0.8), X(1.2, -0.7), X(1.25, 0.1), X(1.0, 0.35)], 14), r * 0.22, INK, dry=0
    )
    p.stroke(
        curve([X(0.5, -0.8), X(1.2, -0.7), X(1.25, 0.1), X(1.0, 0.35)], 14), r * 0.13, c, dry=0
    )
    a = np.linspace(0, 6.1, 14)
    poly(p, X(0.72 * np.cos(a), -0.75 + 0.7 * np.sin(a)), r * 0.3, c, 4.5)
    poly(
        p,
        [
            X(-0.62, 0.5),
            X(-0.66, 1.15),
            X(-0.2, 0.8),
            X(0.2, 0.8),
            X(0.66, 1.15),
            X(0.62, 0.5),
            X(0.5, -0.02),
            X(-0.5, -0.02),
        ],
        r * 0.26,
        c,
        4.5,
    )
    for s_ in (-1, 1):
        p.blob(X(0.26 * s_, 0.42), r * 0.17, YEL, w=6)
        p.line(X(0.26 * s_, 0.53), X(0.26 * s_, 0.3), 4, INK, n=3)
        [p.line(X(0.25 * s_, 0.13), X(0.95 * s_, 0.2 * k), 2.6, INK, n=3) for k in (0, 1)]
    p.blob(X(0, 0.18), r * 0.08, PNK, w=5)
    [p.line(X(x, -0.5), X(x + 0.1, -0.95), 4, INK, n=3) for x in (-0.35, -0.05, 0.25)]


def cow(p, q, u, c, r):
    X = upright(q, u, r)
    [p.line(X(x, -0.5), X(x, -1.15), r * 0.2, INK, n=4, dry=0) for x in (-0.65, -0.3, 0.35, 0.7)]
    poly(p, [X(-0.95, 0.4), X(0.95, 0.4), X(1.0, -0.5), X(-0.9, -0.55)], r * 0.3, WHT, 5)
    for x, y in ((-0.45, 0.1), (0.3, -0.15), (0.7, 0.2)):
        p.blob(X(x, y), r * 0.2, INK, w=8)
    poly(p, [X(-1.45, 0.95), X(-0.75, 0.95), X(-0.8, 0.25), X(-1.4, 0.2)], r * 0.25, WHT, 4.5)
    p.blob(X(-1.1, 0.3), r * 0.24, PNK, w=8)
    [p.blob(X(x, 0.72), r * 0.08, INK, w=5) for x in (-1.25, -0.95)]
    [p.line(X(x, 0.95), X(x + d, 1.25), 5, YEL, n=3) for x, d in ((-1.35, -0.12), (-0.85, 0.12))]
    p.blob(X(0.4, -0.6), r * 0.17, PNK, w=7)


def samovar(p, q, u, c, r):
    X = upright(q, u, r)
    poly(
        p,
        [
            X(-0.35, -1.1),
            X(0.35, -1.1),
            X(0.25, -0.75),
            X(0.72, -0.2),
            X(0.7, 0.5),
            X(0.35, 0.8),
            X(-0.35, 0.8),
            X(-0.7, 0.5),
            X(-0.72, -0.2),
            X(-0.25, -0.75),
        ],
        r * 0.26,
        YEL * 0.92,
        5,
    )
    p.stroke([X(-0.7, 0.3), X(-1.05, 0.4), X(-1.0, -0.1), X(-0.72, -0.1)], 6, INK, dry=0)
    p.stroke([X(0.7, 0.3), X(1.05, 0.4), X(1.0, -0.1), X(0.72, -0.1)], 6, INK, dry=0)
    p.line(X(-0.35, 0.85), X(0.35, 0.85), r * 0.16, ORA, n=4)
    p.blob(X(0, 1.1), r * 0.25, RED, w=8)
    p.ring(X(0, 1.1), r * 0.25, 4, INK)
    p.line(X(0, -0.35), X(0.1, -0.65), 8, INK, n=3)
    p.line(X(-0.42, 0.4), X(-0.44, -0.1), r * 0.12, np.ones(3), n=4)


def telly(p, q, u, c, r):
    X = upright(q, u, r)
    [p.line(X(0, 0.75), X(x, 1.4), 4.5, INK, n=3) for x in (-0.5, 0.55)]
    poly(p, [X(-1, 0.75), X(1, 0.75), X(0.95, -0.75), X(-0.95, -0.75)], r * 0.3, ORA * 0.8, 5)
    poly(p, [X(-0.8, 0.55), X(0.45, 0.55), X(0.45, -0.5), X(-0.8, -0.5)], r * 0.24, TUR, 4)
    [
        p.stroke(
            X(np.linspace(-0.7, 0.35, 9), y + 0.12 * np.sin(np.linspace(0, 9, 9))), 4, WHT, dry=0.1
        )
        for y in (0.25, -0.15)
    ]
    [p.blob(X(0.7, y), r * 0.1, YEL, w=6) for y in (0.4, 0.05)]


def duck(p, q, u, c, r):
    X = upright(q, u, r)
    a = np.linspace(0, 6.1, 14)
    poly(p, X(0.85 * np.cos(a), -0.35 + 0.5 * np.sin(a)), r * 0.28, YEL, 4.5)
    p.blob(X(-0.5, 0.45), r * 0.42, YEL, w=r * 0.3)
    p.ring(X(-0.5, 0.45), r * 0.42, 4.5, INK)
    poly(p, [X(-0.85, 0.5), X(-1.35, 0.38), X(-0.85, 0.25)], 9, ORA, 4)
    p.blob(X(-0.6, 0.58), r * 0.09, INK, w=5)
    p.stroke(curve([X(0, -0.2), X(0.35, -0.5), X(0.65, -0.15)], 9), 4.5, ORA, dry=0)


def varenyk(p, q, u, c, r):
    X = upright(q, u, r)
    a = np.linspace(0, np.pi, 14)
    poly(p, list(X(1.05 * np.cos(a), -0.35 + 1.0 * np.sin(a))), r * 0.3, WHT, 5)
    [
        p.line(
            X(1.0 * np.cos(b), -0.35 + 0.95 * np.sin(b)),
            X(0.78 * np.cos(b), -0.35 + 0.72 * np.sin(b)),
            4,
            ORA * 0.7,
            n=3,
        )
        for b in np.linspace(0.25, 2.9, 9)
    ]
    [p.blob(X(x, 0.1), r * 0.08, INK, w=5) for x in (-0.25, 0.25)]
    p.stroke(curve([X(-0.25, -0.1), X(0, -0.24), X(0.25, -0.1)], 8), 4, RED, dry=0)


def mug(p, q, u, c, r):  # the mug that is a doughnut
    X = upright(q, u, r)
    p.ring(X(0.75, 0), r * 0.38, r * 0.2, INK)
    p.ring(X(0.75, 0), r * 0.38, r * 0.1, c)
    poly(p, [X(-0.7, 0.7), X(0.6, 0.7), X(0.52, -0.75), X(-0.62, -0.75)], r * 0.28, c, 5)
    p.line(X(-0.6, 0.66), X(0.5, 0.66), r * 0.13, HAIR, n=5)
    p.stroke(
        X(-0.1 + 0.12 * np.sin(np.linspace(0, 6, 8)), np.linspace(0.85, 1.6, 8)),
        4.5,
        np.ones(3),
        dry=0.3,
    )


def donut(p, q, u, c, r):
    p.ring(q, r * 0.62, r * 0.62, ORA * 0.8, wob=0.01)
    p.ring(q, r * 0.64, r * 0.42, PNK, wob=0.05)
    [
        p.line(
            q + r * (0.62 + 0.1 * (k % 2)) * np.exp(1j * k),
            q + r * (0.62 + 0.1 * (k % 2)) * np.exp(1j * (k + 0.22)),
            4.5,
            CC[k % 7],
            n=3,
        )
        for k in range(9)
    ]
    p.ring(q, r * 0.97, 4, INK)
    p.ring(q, r * 0.3, 4, INK)


def pickles(p, q, u, c, r):
    X = upright(q, u, r)
    poly(
        p,
        [X(-0.65, 0.7), X(0.65, 0.7), X(0.75, 0.4), X(0.72, -1.0), X(-0.72, -1.0), X(-0.75, 0.4)],
        r * 0.3,
        col("#bfd8b0"),
        5,
    )
    [
        (
            p.line(X(x, -0.75), X(x + 0.08, 0.35), r * 0.3, GRN * 0.75, n=6),
            p.line(X(x + 0.05, -0.6), X(x + 0.1, 0.2), 3, YEL, n=4),
        )
        for x in (-0.42, -0.02, 0.36)
    ]
    p.line(X(-0.65, 0.85), X(0.65, 0.85), r * 0.24, RED, n=5)


def cake(p, q, u, c, r):
    """A birthday cake with three candles."""
    X = upright(q, u, r)
    poly(p, [X(-1, 0.1), X(1, 0.1), X(0.92, -0.95), X(-0.92, -0.95)], r * 0.3, PNK, 5)
    p.stroke(
        curve(
            [
                X(-1, 0.1),
                X(-0.7, -0.25),
                X(-0.4, 0.0),
                X(-0.1, -0.3),
                X(0.2, 0.0),
                X(0.5, -0.28),
                X(0.8, 0.0),
                X(1, 0.1),
            ],
            24,
        ),
        r * 0.22,
        WHT,
        dry=0.05,
    )
    p.line(X(-0.94, -0.55), X(0.94, -0.55), r * 0.14, RED, n=6)
    for x, k in ((-0.55, BLU), (0, YEL), (0.55, GRN)):
        p.line(X(x, 0.15), X(x, 0.7), r * 0.15, k, n=4, dry=0)
        p.blob(X(x, 0.95), r * 0.17, ORA, w=r * 0.15)
        p.blob(X(x, 0.92), r * 0.08, YEL, w=5)


THINGS = [cat, donut, samovar, duck, mug, varenyk, telly, cow, pickles]
SMALL = [fish, mushroom, boot]
