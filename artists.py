"""Scenes painted the way particular artists painted.

The other painted scenes share one brush, one kind of face and one box of toys.
Nothing of that is used here: every artist gets their own ground, technique,
springs, pendulums and faces. ``Sheet`` is a plain drawing surface (clean shapes,
smooth oil volumes, glows); coordinates are canvas pixels as complex numbers, y up.

ARTISTS maps a scene to (ground, painter, finish): ``ground(stage)`` paints what
never moves, ``painter(sheet, stage, f, t)`` one frame on top of it, and
``finish(image)`` treats the whole picture (varnish, relief) or is None.
"""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path
from matplotlib.textpath import TextPath
from matplotlib.transforms import IdentityTransform
from PIL import Image
from scipy.interpolate import CubicSpline
from scipy.ndimage import binary_erosion, gaussian_filter
from scipy.spatial import cKDTree

from painting import Paint, W, col, curve
from portraits import CHARACTER, DEFAULTS, _Head, portrait

_ID = IdentityTransform()
_ROWS, _COLS = np.mgrid[0:W, 0:W]
_UP = 1 - _ROWS / W  # height in the picture, 0 at the bottom
K = col("#14100f")
SNOW = np.ones(3)


def outline(st, L, f, m=5):
    """The smooth closed curve through the nodes ``L`` of an elastic skin."""
    z = st.Z(st.node[L, f])
    n = len(z)
    path = CubicSpline(np.arange(n + 1), np.append(z, z[0]), bc_type="periodic")
    return path(np.linspace(0, n, m * n + 1))


# name: (family, weight, width, height, unsteadiness of the hand)
LETTERS = {
    "poster": ("DejaVu Sans", "bold", 0.66, 1.08, 0.0),
    "clean": ("DejaVu Sans", "normal", 0.86, 0.98, 0.0),
    "hand": ("DejaVu Sans", "normal", 0.90, 0.95, 0.028),
}


class Sheet:
    """An antialiased drawing surface over a background image."""

    def __init__(self, back):
        self.r = RendererAgg(W, W, 72)
        self.im = np.asarray(self.r.buffer_rgba())
        self.im[..., :3], self.im[..., 3] = back, 255
        self.m = RendererAgg(W, W, 72)
        self.mask = np.asarray(self.m.buffer_rgba())
        self.gc = self.r.new_gc()
        self.gc.set_joinstyle("round")

    @property
    def image(self):
        return self.im[..., :3].copy()

    def _draw(self, path, face, edge, w, a, cap="round"):
        g = self.gc
        g.set_capstyle(cap)
        g.set_linewidth(w if edge is not None else 0)
        g.set_foreground((*np.clip(K if edge is None else edge, 0, 1), a), isRGBA=True)
        self.r.draw_path(g, path, _ID, None if face is None else (*np.clip(face, 0, 1), a))

    def fill(self, z, c, a=1.0, edge=None, w=0.0):
        z = np.asarray(z, complex)
        v = np.append(z, z[0])
        self._draw(Path(np.column_stack([v.real, v.imag]), closed=True), c, edge, w, a)

    def line(self, z, w, c, a=1.0, cap="round"):
        z = np.asarray(z, complex)
        self._draw(Path(np.column_stack([z.real, z.imag])), None, c, w, a, cap)

    def tape(self, z, w, c, a=1.0):
        """A line whose width is the array ``w``."""
        z = np.asarray(z, complex)
        d = np.gradient(z)
        n = 0.5j * d / (np.abs(d) + 1e-6) * w
        self.fill(np.concatenate([z + n, (z - n)[::-1]]), c, a)

    def dot(self, z, r, c, a=1.0, sq=1.0, rot=0.0, edge=None, w=0.0):
        self.fill(oval(z, r, r * sq, rot), c, a, edge, w)

    def ring(self, z, r, w, c, a=1.0):
        self.line(oval(z, r, r, 0, True), w, c, a)

    def text(self, s, z, size, c, a=1.0, rot=0.0, family="DejaVu Sans"):
        # only DejaVu comes with matplotlib; the other faces are cut out of it,
        # so that a picture is the same on every computer
        family, weight, wide, tall, shake = LETTERS.get(family, (family, "normal", 1, 1, 0))
        p = TextPath((0, 0), s, size=size, prop=FontProperties(family=family, weight=weight))
        x, y = p.vertices[:, 0], p.vertices[:, 1]
        v = wide * x + 1j * tall * y
        if shake:
            k = 2 * np.pi / size
            v = v + shake * size * (np.sin(1.3 * k * y + 0.9 * k * x) + 1j * np.sin(0.45 * k * x))
        v = z + (v - v.real.max() / 2) * np.exp(1j * rot)
        self._draw(Path(np.column_stack([v.real, v.imag]), p.codes), c, None, 0, a)

    def _box(self, z, pad):
        """Coverage of the polygon ``z`` within its bounding box."""
        z = np.asarray(z, complex)
        x0, x1 = int(max(0, z.real.min() - pad)), int(min(W, z.real.max() + pad + 1))
        y0, y1 = int(max(0, W - z.imag.max() - pad)), int(min(W, W - z.imag.min() + pad + 1))
        if x1 - x0 < 2 or y1 - y0 < 2:
            return None, None
        g = self.m.new_gc()
        g.set_linewidth(0)
        v = np.append(z, z[0])
        p = Path(np.column_stack([v.real, v.imag]), closed=True)
        self.m.draw_path(g, p, _ID, (1.0, 1.0, 1.0, 1.0))
        box = np.s_[y0:y1, x0:x1]
        cover = self.mask[box][..., 3].astype(np.float32) / 255
        self.mask[box] = 0
        return box, cover

    def _mix(self, box, cover, c):
        under = self.im[box][..., :3].astype(np.float32)
        new = under + (np.clip(c, 0, 1) * 255 - under) * cover[..., None]
        self.im[box[0], box[1], :3] = np.clip(new + 0.5, 0, 255).astype(np.uint8)

    def glow(self, z, c, blur, a=1.0):
        """A shape with a soft edge: light, shadow, blush or haze."""
        box, cover = self._box(z, 2.5 * blur)
        if box is not None:
            self._mix(box, _blur(cover, blur) * a, np.asarray(c, np.float32))

    def volume(self, z, c, depth=0.6, dark=None, hi=None, a=1.0, light=(-0.55, 0.55, 0.63)):
        """A shape modelled in smooth oil paint, lit from the upper left."""
        box, cover = self._box(z, 2)
        if box is None:
            return
        c = np.asarray(c, np.float32)
        dark = c * 0.22 if dark is None else np.asarray(dark, np.float32)
        hi = c + (1 - c) * 0.55 if hi is None else np.asarray(hi, np.float32)
        s = max(1.0, 0.25 * depth * min(cover.shape))
        h = 1.9 * s * np.sqrt(np.clip((_blur(cover, s) - 0.42) / 0.58, 0, 1))
        h = _blur(h, 0.18 * s)
        dy, dx = np.gradient(h)
        lam = (-dx * light[0] + dy * light[1] + light[2]) / np.sqrt(1 + dx * dx + dy * dy)
        lam = np.clip(lam, 0, 1)[..., None]
        low = np.clip(lam / 0.66, 0, 1)
        low = low * low * (3 - 2 * low)
        up = np.clip((lam - 0.74) / 0.26, 0, 1) ** 1.6
        paint = dark + (c - dark) * low
        self._mix(box, cover * a, paint + (hi - paint) * up)

    def texture(self, z, picture, a=1.0):
        """Show ``picture`` (H x W x 3, 0..1) through the shape."""
        box, cover = self._box(z, 1)
        if box is not None:
            self._mix(box, cover * a, picture[box])


def _blur(x, s):
    """Gaussian blur; wide ones are computed on a smaller copy."""
    k = int(s // 5)
    if k < 2 or min(x.shape) < 4 * k:
        return gaussian_filter(x, s)
    h, w = x.shape
    size = max(2, w // k), max(2, h // k)
    small = np.asarray(Image.fromarray(x.astype(np.float32)).resize(size, Image.BOX))
    small = gaussian_filter(small, s / k)
    return np.asarray(Image.fromarray(small).resize((w, h), Image.BICUBIC))


class Flat(Paint):
    """Takes the strokes of a portrait and lays them down as flat, even colour."""

    def __init__(self, sheet, tone=None, ink=0.8):
        super().__init__(0)
        self.sheet, self.tone, self.ink = sheet, tone or (lambda c: c), ink

    def stroke(self, z, w, c, dry=0, jit=0, a=1.0, wob=0, taper=0):
        z, c = np.asarray(z, complex), self.tone(np.clip(c, 0, 1))
        if len(z) < 2:
            return
        if taper:
            self.sheet.tape(z, w * 0.9 * (1 - taper * np.linspace(0, 1, len(z))), c, a)
        else:
            self.sheet.line(z, 0.85 * w, c, a)

    def polygon(self, z, c, edge):
        self.sheet.fill(z, self.tone(np.clip(c, 0, 1)))
        if edge:
            self.sheet.line(np.append(z, z[:2]), edge * self.ink, self.tone(K))


# --------------------------------------------------------------------------- #
# Shared shapes, textures and springs                                         #
# --------------------------------------------------------------------------- #


def oval(c, a, b, rot=0.0, closed=False, n=0):
    n = n or int(np.clip(3.0 * np.sqrt(abs(a) + abs(b)), 14, 90))
    th = np.linspace(0, 2 * np.pi, n + (1 if closed else 0), endpoint=closed)
    return c + (a * np.cos(th) + 1j * b * np.sin(th)) * np.exp(1j * rot)


def loop(points, n=60):
    z = np.array(points, complex)
    k = np.arange(len(z) + 1)
    path = CubicSpline(k, np.append(z, z[0]), bc_type="periodic")
    return path(np.linspace(0, len(z), n, endpoint=False))


def noise(seed, *scales):
    """Smooth random relief, zero mean and unit variance."""
    r, out = np.random.default_rng(seed), np.zeros((W, W))
    for s in scales:
        g = gaussian_filter(r.normal(size=(W, W)), s)
        out += g / g.std()
    return out / out.std()


def ramp(v, stops):
    """Colours along ``v``; stops are (value, colour) in rising order."""
    x, c = [s[0] for s in stops], np.array([col(s[1]) for s in stops])
    return np.stack([np.interp(v, x, c[:, i]) for i in range(3)], -1)


def _byte(im):
    return (np.clip(im, 0, 1) * 255).astype(np.uint8)


def craquelure(seed, n, width=1.1):
    """1 on the cracks of old paint, 0 elsewhere."""
    r = np.random.default_rng(seed)
    q = np.column_stack([_ROWS.ravel(), _COLS.ravel()]).astype(np.float32)
    warp = 7 * np.column_stack([noise(seed + 1, 14).ravel(), noise(seed + 2, 14).ravel()])
    d, _ = cKDTree(r.uniform(-20, W + 20, (n, 2))).query(q + warp, k=2, workers=-1)
    return gaussian_filter(np.clip(1.4 - (d[:, 1] - d[:, 0]) / width, 0, 1).reshape(W, W), 0.6)


def zigzag(a, b, coils, amp, lead=0.08):
    """A drawn spring: pointed turns that spread as it stretches."""
    k = np.arange(2 * coils + 1)
    s = np.concatenate([[0, lead], lead + (1 - 2 * lead) * (k + 0.5) / len(k), [1 - lead, 1]])
    y = np.concatenate([[0, 0], np.where(k % 2, amp, -amp), [0, 0]])
    d = b - a
    return a + d * s + 1j * y * d / (abs(d) + 1e-6)


def helix(a, b, coils, amp, n=22):
    """A wire spring seen slightly from the side."""
    u = np.linspace(0, 1, coils * n)
    th = 2 * np.pi * coils * u
    d = b - a
    e = d / (abs(d) + 1e-6)
    env = np.clip(np.minimum(u, 1 - u) * 14, 0, 1)
    return a + d * u + e * env * amp * (0.45 * (np.cos(th) - 1) + 1j * np.sin(th))


def springs(st, f, look):
    """(start, end, strain) of every spring with the given look."""
    for k, (a, b) in enumerate(st.s.edges):
        if st.s.look[k] == look:
            yield st.Z(st.node[a, f]), st.Z(st.node[b, f]), st.strain(k, f)


def bobs(st, f):
    """(joints, up, number) of every pendulum; ``up`` points back to its pivot."""
    for i, n in enumerate(st.pend):
        yield st.Z(st.J[n][:, f]), -st.unit(n, f), i


def frame_at(q, up, r):
    return lambda x, y: q + r * up * (y - 1j * x)


def head_of(st, c, r, rot):
    s = {**DEFAULTS, **CHARACTER[st.person]} if st.person in CHARACTER else None
    return _Head(None, c, r, rot + (s["tilt"] if s else 0), s)


def soft_face(
    sh,
    X,
    r,
    skin,
    look,
    t,
    *,
    iris="#5a4a38",
    lips="#a85a50",
    brow=K,
    gap=0.0,
    lid=0.35,
    blush=0.25,
    big=1.0,
):
    """A head modelled like an oil portrait; ``X`` maps head coordinates to pixels."""
    P = lambda *v: np.array([X(x, y) for x, y in v])
    dark, light = skin * np.array([0.42, 0.30, 0.26]), skin + (1 - skin) * 0.5
    side = [(0.0, 1.05), (0.46, 0.92), (0.68, 0.45), (0.66, 0.02), (0.60, -0.42), (0.38, -0.86)]
    head = loop([X(x, y) for x, y in side + [(0, -1.04)] + [(-x, y) for x, y in side[:0:-1]]], 80)
    for m in (-1, 1):
        ear = loop(P((m * 0.62, 0.22), (m * 0.80, 0.24), (m * 0.80, -0.05), (m * 0.64, -0.26)), 24)
        sh.volume(ear, skin * 0.92, 0.7, dark)
    sh.volume(head, skin, 0.95, dark, light)
    for m in (-1, 1):
        sh.glow(oval(X(m * 0.31, 0.12), 0.21 * r, 0.12 * r), dark, 0.07 * r, 0.55)
        sh.glow(oval(X(m * 0.42, -0.30), 0.14 * r, 0.11 * r), col("#c8443c"), 0.09 * r, blush)
    sh.glow(P((0.03, 0.12), (0.17, -0.28), (0.02, -0.36)), dark, 0.05 * r, 0.75)
    nose = loop(
        P(
            (-0.05, 0.16),
            (0.05, 0.16),
            (0.09, -0.12),
            (0.15, -0.29),
            (0, -0.37),
            (-0.15, -0.29),
            (-0.08, -0.12),
        ),
        40,
    )
    sh.volume(nose, skin * 1.03, 0.8, skin * 0.62, light, 0.92)
    for m in (-1, 1):
        sh.dot(X(m * 0.065, -0.325), 0.028 * r, dark * 0.5, 0.8, 0.6)
    for m in (-1, 1):
        u = np.linspace(-1, 1, 15)
        w, x0 = 0.15 * big, m * 0.31
        top = np.array([X(x0 + w * v, 0.09 + 0.085 * big * (1 - lid) * (1 - v * v)) for v in u])
        low = np.array([X(x0 + w * v, 0.09 - 0.055 * big * (1 - v * v)) for v in u])
        white = np.concatenate([top, low[::-1]])
        sh.fill(white, col("#e6dfd0"))
        g = X(x0, 0.095 - 0.03 * lid) + r * complex(0.055 * look.real, 0.015 * look.imag)
        sh.dot(g, 0.062 * r * big, col(iris))
        sh.dot(g, 0.030 * r * big, K)
        sh.dot(g + r * (-0.02 + 0.022j), 0.013 * r, SNOW)
        cover = np.concatenate(
            [top, [X(x0 + w * v, 0.09 + 0.17 * big * (1 - 0.75 * v * v)) for v in u[::-1]]]
        )
        sh.volume(cover, skin * 0.94, 0.9, dark, light)
        sh.line(top, max(1.5, 0.028 * r), dark * 0.45)
        sh.line(low, max(1, 0.012 * r), dark, 0.7)
        arch = curve(P((m * 0.10, 0.29), (m * 0.25, 0.37), (m * 0.38, 0.375), (m * 0.52, 0.29)), 16)
        sh.tape(arch, r * np.linspace(0.055, 0.015, 16), brow, 0.85)
    y, lip = -0.60, col(lips)
    sh.glow(P((-0.2, y - 0.13), (0.2, y - 0.13), (0, y - 0.20)), dark, 0.04 * r, 0.6)
    sh.fill(
        curve(P((-0.23, y), (0, y - 0.02 - 0.9 * gap), (0.23, y), (0, y + 0.01), (-0.23, y)), 30),
        dark * 0.35,
    )
    under = loop(
        P(
            (-0.20, y - 0.01 - 0.4 * gap),
            (0, y - 0.03 - 0.9 * gap),
            (0.20, y - 0.01 - 0.4 * gap),
            (0, y - 0.12 - 0.9 * gap),
        ),
        30,
    )
    sh.volume(under, lip * 1.08, 0.7, lip * 0.6)
    upper = P(
        (-0.24, y), (-0.07, y + 0.065), (0, y + 0.045), (0.07, y + 0.065), (0.24, y), (0, y + 0.005)
    )
    sh.volume(curve([*upper, upper[0]], 40), lip * 0.88, 0.7, lip * 0.5)
    return head


# --------------------------------------------------------------------------- #
# Hieronymus Bosch: thin glazes over a dark ground, a burning horizon          #
# --------------------------------------------------------------------------- #


def _imp(sh, q, up, r, kind, t):
    """Small creatures put together from the wrong parts."""
    X = frame_at(q, up, r)
    P = lambda *v: np.array([X(x, y) for x, y in v])
    kick = 0.12 * np.sin(5 * t + kind)
    legs = lambda c, y=-0.5: [
        sh.line(
            P(
                (m * 0.2, y),
                (m * 0.3 + kick, y - 0.45),
                (m * 0.25, y - 0.8),
                (m * 0.25 + 0.3, y - 0.84),
            ),
            0.13 * r,
            c,
        )
        for m in (-1, 1)
    ]
    if kind == 0:  # a fish that walks and swallows somebody's boot
        legs(col("#7d4a34"))
        sh.volume(P((-0.8, 0.0), (-1.45, 0.45), (-1.25, 0), (-1.45, -0.45)), col("#8c4a3a"))
        sh.volume(
            loop(
                P((-0.9, 0), (-0.2, 0.5), (0.7, 0.35), (1.0, 0.05), (0.7, -0.3), (-0.2, -0.5)), 50
            ),
            col("#b8674a"),
            0.8,
        )
        for x in (-0.5, -0.25, 0.0):
            sh.line(
                curve(P((x, 0.32), (x + 0.12, 0), (x, -0.32)), 8), 0.05 * r, col("#5a2a20"), 0.7
            )
        sh.volume(
            P((0.9, 0.12), (1.45, 0.1), (1.5, 0.42), (1.72, 0.42), (1.7, -0.1), (0.9, -0.12)),
            col("#2c2a30"),
        )
        sh.dot(X(0.6, 0.16), 0.12 * r, col("#e8d9a8"))
        sh.dot(X(0.62, 0.16), 0.055 * r, K)
    elif kind == 1:  # a messenger bird: funnel, cloak, a letter in the beak
        legs(col("#c08a3a"), -0.6)
        sh.volume(
            loop(P((0, 0.4), (0.55, -0.1), (0.5, -0.8), (-0.6, -0.8), (-0.5, -0.1)), 40),
            col("#a8332a"),
            0.8,
        )
        sh.volume(oval(X(0, 0.55), 0.38 * r, 0.36 * r), col("#d8cba8"), 0.9)
        sh.volume(P((0.28, 0.66), (1.2, 0.42), (0.26, 0.42)), col("#c89a40"))
        sh.fill(P((0.85, 0.62), (1.35, 0.5), (1.25, 0.16), (0.76, 0.28)), col("#e9dfc4"), 1, K, 1)
        sh.volume(
            P((-0.42, 0.78), (0.42, 0.78), (0.09, 1.2), (0.09, 1.6), (-0.09, 1.6), (-0.09, 1.2)),
            col("#8f8f93"),
        )
        sh.dot(X(0.12, 0.62), 0.07 * r, K)
    elif kind == 2:  # an owl, who has seen it all
        sh.volume(
            loop(
                P((0, 0.9), (0.62, 0.5), (0.55, -0.6), (0, -0.95), (-0.55, -0.6), (-0.62, 0.5)), 50
            ),
            col("#7a5a38"),
            0.8,
        )
        for m in (-1, 1):
            sh.volume(P((m * 0.58, 1.1), (m * 0.2, 0.72), (m * 0.6, 0.55)), col("#6a4a2c"))
            sh.volume(oval(X(m * 0.26, 0.42), 0.25 * r, 0.25 * r), col("#d9c08a"), 0.7)
            sh.dot(X(m * 0.26, 0.42), 0.12 * r, K)
            sh.dot(X(m * 0.26 - 0.04, 0.47), 0.035 * r, SNOW)
        sh.volume(P((-0.09, 0.3), (0.09, 0.3), (0, 0.05)), col("#c8963c"))
        for k in range(9):
            sh.line(
                P(
                    (-0.3 + 0.3 * (k % 3), -0.1 - 0.2 * (k // 3)),
                    (-0.3 + 0.3 * (k % 3), -0.2 - 0.2 * (k // 3)),
                ),
                0.06 * r,
                col("#3a2616"),
            )
    elif kind == 3:  # an egg on legs, wearing a knife
        legs(col("#8a8f86"), -0.7)
        sh.volume(oval(X(0, 0), 0.62 * r, 0.82 * r, np.angle(up) - np.pi / 2), col("#d8c8a0"), 0.95)
        sh.fill(
            P((-0.3, 0.3), (-0.1, 0.42), (0.1, 0.25), (0.32, 0.38), (0.25, 0.0), (-0.25, 0.02)),
            col("#20130e"),
        )
        sh.dot(X(-0.08, 0.18), 0.06 * r, col("#e8b45a"))
        sh.dot(X(0.14, 0.16), 0.06 * r, col("#e8b45a"))
        sh.volume(P((-1.1, -0.42), (1.2, -0.22), (1.05, -0.45), (-1.1, -0.56)), col("#b9c0c2"))
    else:  # a key, large enough for a gate, with someone stuck in the ring
        sh.line(P((0, 0.9), (0, -0.9)), 0.26 * r, col("#2e2a26"))
        sh.line(P((-0.03, 0.9), (-0.03, -0.9)), 0.10 * r, col("#9a9286"))
        sh.ring(X(0, -1.2), 0.38 * r, 0.2 * r, col("#4a443c"))
        for y in (0.55, 0.8):
            sh.volume(
                P((0.05, y + 0.1), (0.55, y + 0.1), (0.55, y - 0.08), (0.05, y - 0.08)),
                col("#6a6258"),
            )
        sh.volume(oval(X(0, -1.18), 0.2 * r, 0.2 * r), col("#d9b48c"))


def bosch_ground(st):
    glow = np.exp(-(((_UP - 0.80) / 0.075) ** 2)) * (0.55 + 0.45 * np.clip(noise(5, 40, 90), -1, 2))
    im = ramp(
        _UP,
        (
            (0, "#0f1a1c"),
            (0.16, "#182a2c"),
            (0.30, "#2f2a1c"),
            (0.55, "#43331f"),
            (0.74, "#241811"),
            (0.82, "#3a1a10"),
            (1, "#0a0809"),
        ),
    )
    im = im * (1 + 0.10 * noise(6, 3, 18))[..., None]
    im += np.clip(glow, 0, 2)[..., None] * np.array([0.85, 0.36, 0.08]) * 0.8
    sh, r = Sheet(_byte(im)), np.random.default_rng(3)
    for k in range(9):  # beams of light from behind the burning town
        x, a = W * (0.08 + 0.11 * k), 1.57 + 0.5 * np.sin(2.1 * k)
        e = np.exp(1j * a)
        z = x + 0.8j * W
        sh.glow([z - 5, z + 5, z + 300 * e + 24, z + 300 * e - 24], col("#e8a050"), 9, 0.20)
    for k in range(24):  # the town: broken towers, gables, a mill, fire behind them
        x, w, h = W * (k + r.uniform(0, 0.8)) / 23, r.uniform(24, 58), r.uniform(14, 62)
        y, kind = 0.765 * W + 10 * np.sin(k), k % 4
        a, b = x - w / 2, x + w / 2
        if kind == 0:  # a ruin
            tip = [
                b + 1j * (y + h),
                x + 0.2 * w + 1j * (y + 0.6 * h),
                x + 1j * (y + h + 14),
                x - 0.2 * w + 1j * (y + 0.7 * h),
                a + 1j * (y + 0.8 * h),
            ]
        elif kind == 1:  # a round tower under a pointed cap
            a, b = x - 11, x + 11
            tip = [
                b + 1j * (y + h + 34),
                b + 5 + 1j * (y + h + 34),
                x + 1j * (y + h + 84),
                a - 5 + 1j * (y + h + 34),
                a + 1j * (y + h + 34),
            ]
        else:  # a stepped gable
            tip = [
                b + 1j * (y + 0.6 * h),
                x + 0.3 * w + 1j * (y + 0.6 * h),
                x + 0.3 * w + 1j * (y + h),
                x + 0.1 * w + 1j * (y + h),
                x + 0.1 * w + 1j * (y + h + 14),
                x - 0.1 * w + 1j * (y + h + 14),
                x - 0.1 * w + 1j * (y + h),
                x - 0.3 * w + 1j * (y + h),
                x - 0.3 * w + 1j * (y + 0.6 * h),
                a + 1j * (y + 0.6 * h),
            ]
        if k % 3 == 0:
            sh.glow(oval(x + 1j * (y + h), 40, 58), col("#ffb040"), 20, 0.8)
        sh.fill([a + 1j * (y - 30), b + 1j * (y - 30), *tip], col("#0b0706"))
        q = x + 1j * (y + 0.35 * h)
        sh.fill(loop([q - 3, q + 3, q + 3 + 8j, q + 11j, q - 3 + 8j], 12), col("#ffb648"), 0.9)
        if k == 14:  # sails of the mill
            for m in range(4):
                e = 60 * np.exp(1j * (0.5 + 1.57 * m))
                sh.line([x + 1j * (y + h), x + 1j * (y + h) + e], 4, col("#0b0706"))
    for y, c, k in ((0.755, "#1c120c", 1), (0.66, "#2a2014", 2), (0.55, "#3a2c1a", 3)):
        x = np.linspace(-10, W + 10, 60)
        ridge = W * y + 16 * np.sin(0.011 * x * k + k) + 7 * np.sin(0.037 * x + 2 * k)
        sh.fill(
            [-10 + 1j * (W * y - 90), *(x + 1j * ridge), W + 10 + 1j * (W * y - 90)], col(c), 0.75
        )
    for k in range(46):  # a procession with torches and ladders
        x = W * (0.02 + 0.96 * k / 45)
        y = W * (0.665 + 0.02 * np.sin(5 * x / W)) + r.uniform(-5, 5)
        c = [col("#b9a07a"), col("#8a3a2c"), col("#56707a"), col("#cbb892")][k % 4] * r.uniform(
            0.6, 1
        )
        sh.volume(oval(x + 1j * y, 4.5, 11), c)
        sh.dot(x + 1j * (y + 14), 4, col("#caa27a") * 0.9)
        if k % 4 == 0:
            sh.line([x + 5 + 1j * (y - 4), x + 9 + 1j * (y + 32)], 1.4, col("#120c08"))
            sh.glow(oval(x + 9 + 1j * (y + 34), 4, 6), col("#ffc45a"), 4, 1.0)
    a = 0.10 * W  # black water with thin reflections of the fire
    for k in range(60):
        z, n = complex(r.uniform(0, W), r.uniform(12, 190)), r.uniform(12, 60)
        sh.line([z - n, z + n], 1.6, col("#c8743a") if k % 4 == 0 else col("#47686c"), 0.30)
    for x, h, m in ((0.045, 0.36, 1), (0.965, 0.33, -1)):  # pale plants that are also towers
        b = W * x + 1j * a
        for y, w in ((0, 52), (0.36, 38), (0.68, 26)):
            q = b + 1j * h * W * y
            sh.volume(
                loop(
                    [
                        q - w,
                        q - 0.35 * w + 0.32j * h * W,
                        q + 0.35 * w + 0.32j * h * W,
                        q + w,
                        q - 14j,
                    ],
                    40,
                ),
                col("#c07a72"),
                0.7,
                col("#3a1a1c"),
            )
            sh.volume(
                curve(
                    [
                        q + m * 0.4 * w + 50j,
                        q + m * 1.6 * w + 70j,
                        q + m * 1.7 * w + 115j,
                        q + m * 1.25 * w + 90j,
                        q + m * 0.4 * w + 65j,
                    ],
                    30,
                ),
                col("#a85f5c"),
            )
    return sh.image


def bosch(sh, st, f, t):
    px, bone = st.px, col("#d6c8a4")
    for a, b, _ in springs(st, f, "string"):
        z = helix(a, b, 13, 10)
        sh.line(z + 1 - 1.5j, 4.6, col("#120b07"))
        sh.line(z, 2.8, col("#a8884c"))
        sh.line(z - 0.6 + 0.7j, 1.0, col("#f0dba0"), 0.8)
    # two ears with a knife between them
    L, n = st.s.skins[1], st.s.hubs[1]
    z, c = outline(st, L, f), st.Z(st.node[n, f])
    a = np.exp(1j * (0.10 * np.sin(1.3 * t) - 0.15))
    blade = np.array(
        [
            c + px * a * v
            for v in (-0.2 + 0.5j, 1.9 + 0.62j, 2.15 + 0.05j, 1.8 - 0.16j, -0.2 - 0.12j)
        ]
    )
    for d, tone in ((0.42 - 0.14j, 0.72), (0, 1.0)):
        ear = z[:-1] + d * px
        sh.volume(ear, col("#cf9a78") * tone, 0.75, col("#4a2018"))
        for u, w, tint in ((0.72, 7, 0.55), (0.46, 5, 0.45)):
            m = len(z) - 1
            whorl = (c + d * px + u * (z[: int(0.72 * m)] - c)) * 1.0
            sh.line(whorl, w, col("#8a4a38") * tone, tint)
            sh.line(whorl + 2 - 2j, w * 0.4, col("#f0c8a4") * tone, tint)
        sh.glow(oval(c + d * px - 0.1j * px, 0.2 * px, 0.32 * px), col("#2a0f0c"), 9, 0.9)
        if d:
            sh.volume(blade, col("#aeb8bc"), 0.5, col("#3a4448"))
            sh.line(blade[[1, 2, 3]], 1.4, SNOW, 0.7)
    # the bird on its high chair, with a cauldron for a crown
    L, n = st.s.skins[2], st.s.hubs[2]
    z, c = outline(st, L, f), st.Z(st.node[n, f])
    nod = np.exp(0.09j * np.sin(1.5 * t))
    X = lambda x, y: c + px * (x + 1j * y) * nod
    P = lambda *v: np.array([X(x, y) for x, y in v])
    for m in (-1, 1):
        sh.line([c + 0.45 * m * px - 0.5j * px, c + 0.6 * m * px - 1.9j * px], 9, col("#5a3a20"))
        jug = [
            (m * 0.38 - 0.17, -1.35),
            (m * 0.38 + 0.17, -1.35),
            (m * 0.38 + 0.24, -1.75),
            (m * 0.38 - 0.24, -1.75),
        ]
        sh.volume(loop(P(*jug), 24), col("#6a7a70"))
    sh.volume(z[:-1], col("#3f6f8c"), 0.85, col("#0c1a28"))
    sh.volume(
        loop(
            P((-0.42, 1.1), (0.1, 1.45), (0.55, 1.15), (0.5, 0.65), (0.0, 0.45), (-0.42, 0.7)), 40
        ),
        col("#5b8a94"),
        0.9,
        col("#10242c"),
    )
    g = 0.10 + 0.12 * max(0, np.sin(2.1 * t))
    sh.volume(P((-0.3, 1.02), (-1.25, 0.86 + g), (-0.32, 0.80 + 0.3 * g)), col("#c79a48"))
    sh.volume(P((-0.3, 0.78), (-1.15, 0.78 - g), (-0.28, 0.66)), col("#a87a34"))
    sh.volume(P((-0.55, 1.35), (0.65, 1.42), (0.52, 1.85), (-0.42, 1.80)), col("#54504a"), 0.7)
    sh.line(P((-0.62, 1.34), (0.72, 1.42)), 7, col("#8a8478"))
    sh.dot(X(-0.05, 1.05), 0.11 * px, col("#f0dca0"))
    sh.dot(X(-0.08, 1.05), 0.055 * px, K)
    # the tree-man: a broken egg for a body, hollow trunks for legs, boats for shoes
    L, n = st.s.skins[0], st.s.hubs[0]
    z, c = outline(st, L, f), st.Z(st.node[n, f])
    J = st.Z(st.node[L, f])
    m = len(z) - 1
    for i, x, w in ((14, -0.75, 1), (10, 0.85, -1)):
        foot = c.real + x * 2.0 * px + 1j * (120 + 7 * np.sin(1.2 * t + x))
        hull = [foot - 150 + 22j, foot + 150 + 22j, foot + 105 - 34j, foot - 105 - 34j]
        sh.glow(oval(foot - 38j, 150, 12), K, 10, 0.8)
        sh.volume(hull, col("#7a4a26"), 0.8)
        sh.line([hull[0], hull[1]], 6, col("#b98a50"))
        knee = 0.5 * (J[i] + foot) - w * 34
        trunk = curve([J[i] + 0.35j * px, knee, foot + 14j], 30)
        width = np.interp(np.linspace(0, 1, 30), (0, 0.45, 0.6, 1), (92, 58, 66, 44))
        e = np.gradient(trunk)
        e = 0.5j * e / np.abs(e) * width
        sh.volume(np.concatenate([trunk + e, (trunk - e)[::-1]]), bone * 0.93, 0.8, col("#3a2a1c"))
        for k in range(6):  # cracks in the bark
            q = trunk[4 + 4 * k]
            sh.line([q - 12 + 10j, q - 3 - 6j, q + 8 - 24j], 1.6, col("#4a3826"), 0.8)
        for k, (u, s) in enumerate(((9, -w), (16, w), (21, -w))):  # dead twigs
            q = trunk[u]
            twig = curve(
                [
                    q,
                    q + 60 * s + 34j,
                    q + 92 * s + 92j,
                    q + 120 * s + 100j + 4j * np.sin(2 * t + k),
                ],
                16,
            )
            sh.tape(twig, np.linspace(11, 2, 16), col("#8d7a58"))
            sh.line([twig[8], twig[8] + 26 * s + 6j], 2.6, col("#8d7a58"))
    sh.volume(z[:-1], bone, 0.95, col("#35261a"))
    at = lambda u, v: c + v * (z[int(u * m) % m] - c)
    hole = np.array(
        [
            at(u, v)
            for u, v in (
                (0.10, 0.80),
                (0.16, 0.93),
                (0.21, 0.84),
                (0.27, 0.95),
                (0.33, 0.86),
                (0.40, 0.93),
                (0.46, 0.80),
                (0.43, 0.42),
                (0.30, 0.20),
                (0.14, 0.34),
            )
        ]
    )
    sh.fill(hole, col("#160c08"), 1, col("#efe2bd"), 5)
    mid = hole.mean()
    sh.glow(oval(mid, 0.95 * px, 0.42 * px), col("#d8772a"), 24, 0.75)
    sh.volume(
        [mid - 0.7 * px - 14j, mid + 0.7 * px - 14j, mid + 0.75 * px - 24j, mid - 0.75 * px - 24j],
        col("#a87c48"),
    )
    for k in range(4):  # a tavern inside
        q = mid + (-0.55 + 0.36 * k) * px + 1j * (4 + 3 * np.sin(3 * t + 2 * k))
        sh.volume(
            oval(q, 11, 20),
            [col("#a83a2c"), col("#5d7f86"), col("#cdb98c"), col("#6f5a86")][k],
            0.8,
        )
        sh.volume(oval(q + 25j, 9, 10), col("#d8aa80"), 0.9)
        sh.fill(
            [q - 11 + 30j, q + 11 + 30j, q + 3 + 50j], [K, col("#c8b080"), col("#7d2a22"), K][k]
        )
    for k in range(9):  # cracks run over the shell and open as it bends
        q = at(0.55 + 0.045 * k, 0.55 + 0.05 * (k % 4))
        v = np.exp(1j * (2.4 * k))
        sh.line([q, q + 18 * v, q + 30 * v * np.exp(0.6j), q + 52 * v], 1.5, col("#4a3826"), 0.75)
    # he looks back at us over the shoulder
    q = 0.55 * z[int(0.80 * m)] + 0.45 * z[int(0.86 * m)] + (0.25 + 0.42j) * px
    if st.person:
        q += 0.1 * px
    r, e = 0.98 * px, np.exp(1j * (0.13 + 0.05 * np.sin(1.2 * t)))
    H = lambda x, y: q + r * (x + 1j * y) * e
    sh.volume(
        loop(
            [
                H(x, y)
                for x, y in (
                    (-0.85, 0.3),
                    (-0.8, 0.95),
                    (0, 1.25),
                    (0.8, 0.95),
                    (0.85, 0.2),
                    (0.75, -0.7),
                    (0, -1.2),
                    (-0.8, -0.8),
                )
            ],
            50,
        ),
        col("#e2d8c0"),
        0.8,
        col("#4a3a2c"),
    )
    soft_face(
        sh,
        lambda x, y: H(0.86 * x, 0.86 * y),
        0.86 * r,
        col("#d9b592"),
        st.look(st.node[n, f], f),
        t,
        iris="#4a4438",
        lips="#a0685a",
        brow=col("#6a5238"),
        lid=0.45,
        gap=0.02,
    )
    brim = oval(H(0, 1.12), 1.75 * r, 0.30 * r, np.angle(e))
    sh.glow(brim - 14j, K, 10, 0.5)
    sh.volume(brim - 7j, col("#8d8468"), 0.6)
    sh.volume(brim, col("#d8cda8"), 0.5, col("#6a5a40"))
    for k in range(5):  # demons lead their guests around the brim
        a = 0.5 * t + 2 * np.pi * k / 5
        o = H(1.45 * np.cos(a), 1.16 + 0.20 * np.sin(a))
        sh.volume(
            oval(o + 13j, 7, 15),
            [col("#a83a2c"), col("#4f7a70"), col("#d6c39a"), col("#5a4a7a"), col("#c08a3c")][k],
        )
        sh.volume(oval(o + 32j, 6, 7), col("#d8aa80") if k % 2 else col("#6a7a5a"))
    bag = loop(
        [
            H(x, y)
            for x, y in (
                (-0.5, 1.25),
                (-0.62, 1.75),
                (-0.1, 2.1),
                (0.5, 1.85),
                (0.55, 1.4),
                (0, 1.22),
            )
        ],
        50,
    )
    sh.volume(bag, col("#d08a80"), 0.95, col("#4a1f22"))
    for x, y in ((-0.95, 2.25), (0.05, 2.62), (1.05, 2.3)):
        pipe = [H(0.45 * x, 1.9), H(x, y)]
        sh.line(pipe, 12, col("#3a2416"))
        sh.line(np.array(pipe) - 1.5 + 1j, 5, col("#b08048"))
    for J_, up, i in bobs(st, f):
        sh.line(J_, 3.4, col("#120b07"))
        sh.line(J_ - 0.6, 1.4, col("#b09058"))
        sh.volume(oval(J_[1], 8, 8), col("#8f8f93"))
        _imp(sh, J_[2], up, 0.42 * px, i % 5, t)


def bosch_finish():
    crack = craquelure(11, 11000, 0.8)
    edge = 1 - 0.38 * np.clip(np.hypot(_COLS / W - 0.5, _ROWS / W - 0.5) - 0.42, 0, 1) / 0.29
    tone = (np.array([1.06, 0.97, 0.80]) * (edge * (1 - 0.17 * crack))[..., None]).astype(
        np.float32
    )
    return lambda im: np.clip(im * tone + 3, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Wassily Kandinsky: ruled lines, exact circles, transparent planes, haloes    #
# --------------------------------------------------------------------------- #


def kandinsky_ground(st):
    im = (
        ramp(_UP, ((0, "#e9dcc0"), (0.5, "#f1e8d2"), (1, "#e3dcc8")))
        + 0.012 * noise(4, 2, 30)[..., None]
    )
    sh = Sheet(_byte(im))
    for x, y, r, c, a in (
        (0.33, 0.68, 260, "#e8b84a", 0.45),
        (0.74, 0.34, 190, "#7fb4c8", 0.5),
        (0.82, 0.82, 130, "#d8829a", 0.45),
        (0.16, 0.18, 150, "#9a8cc4", 0.35),
    ):
        sh.glow(oval(W * (x + 1j * y), r, r), col(c), 60, a)
    return sh.image


def _halo(sh, z, r, c, rim, w=5):
    """A disc with the blurred aura that Kandinsky gives to his circles."""
    sh.glow(oval(z, 1.28 * r, 1.28 * r), c, 0.22 * r, 0.75)
    sh.dot(z, r, rim)
    sh.dot(z, r - w, c)


def kandinsky(sh, st, f, t):
    px, red, blue, yel, black = (
        st.px,
        col("#c8321e"),
        col("#22458f"),
        col("#efb72a"),
        col("#17140f"),
    )
    sky, pink, vio, grn = col("#7eb6cc"), col("#dd8fa4"), col("#5d3f86"), col("#4f8a5a")
    sway = lambda k: np.exp(0.035j * np.sin(0.9 * t + k))
    ray = lambda z0, z1, w, k=0, c=black: sh.line(
        [
            (z0 + z1) / 2 * W - (z1 - z0) / 2 * W * sway(k),
            (z0 + z1) / 2 * W + (z1 - z0) / 2 * W * sway(k),
        ],
        w,
        c,
        cap="butt",
    )
    # two long acute angles, sharp enough to hurt
    for apex, a, b, c, k in (
        (0.60 + 0.985j, 0.34 + 0.02j, 0.52 + 0.02j, sky, 0),
        (0.985 + 0.62j, 0.46 + 0.42j, 0.46 + 0.30j, yel, 2),
    ):
        m = W * apex
        tri = np.array([m, m + (W * a - m) * sway(k), m + (W * b - m) * sway(k)])
        sh.fill(tri, c, 0.42)
        sh.line(tri[[1, 0, 2]], 3, black)
    for k, (z0, z1, w) in enumerate(
        (
            (0.02 + 0.10j, 0.98 + 0.90j, 7),
            (0.05 + 0.03j, 1.0 + 0.78j, 2.5),
            (0.0 + 0.47j, 0.66 + 0.03j, 2.5),
            (0.02 + 0.55j, 0.99 + 0.47j, 2),
            (0.72 + 0.99j, 0.93 + 0.36j, 4),
            (0.03 + 0.93j, 0.42 + 0.99j, 2),
        )
    ):
        ray(z0, z1, w, k)
    for k in range(5):  # parallel strokes, each ending in a point
        z = W * (0.80 + 0.018 * k + 1j * (0.55 + 0.012 * k))
        sh.tape(
            np.linspace(z, z + W * (0.10 + 0.17j) * sway(k), 12),
            np.linspace(1, 6, 12),
            [black, red, black, blue, black][k],
        )
    for k, (c, w) in enumerate(((black, 5), (red, 9), (black, 2), (yel, 10), (blue, 6))):  # arcs
        a = np.linspace(0.1, 2.2, 50) + 0.12 * np.sin(0.8 * t)
        sh.line(W * (0.70 + 0.60j) + (62 + 17 * k) * np.exp(1j * a), w, c, cap="butt")
    for k in range(4):  # half-moons along a line
        z = W * (0.09 + 0.055 * k + 1j * (0.445 - 0.004 * k))
        a = np.linspace(0, np.pi, 30) + 0.15 * np.sin(1.5 * t + k)
        sh.fill(z + 25 * np.exp(1j * a), [red, black, yel, blue][k], 0.95)
        sh.line(z + 25 * np.exp(1j * a), 2.5, black)
    for x0, y0, sx, sy, n, rows in (
        (0.60, 0.055, 0.045, 0.030, 7, 4),
        (0.045, 0.79, 0.026, 0.026, 4, 5),
    ):
        lean = 0.35 + 0.05 * np.sin(t)
        for i in range(n):  # chessboards that slide out of square
            for j in range(rows):
                X = lambda u, v: W * (x0 + sx * u + lean * sy * v + 1j * (y0 + sy * v + 0.004 * u))
                c = [black, SNOW * 0.96, red, SNOW * 0.96, blue, yel][(3 * i + 2 * j + i * j) % 6]
                sh.fill([X(i, j), X(i + 1, j), X(i + 1, j + 1), X(i, j + 1)], c, 0.95, black, 1.6)
    x = np.linspace(0, 1, 60)
    for k in range(3):
        sh.line(
            W * (0.05 + 0.20 * x + 1j * (0.355 + 0.013 * k)) + 9j * np.sin(17 * x + 2 * t),
            [4, 2, 2][k],
            [black, red, black][k],
        )
    for k, (u, v, r, c) in enumerate(
        (
            (0.47, 0.90, 26, red),
            (0.93, 0.13, 17, vio),
            (0.50, 0.12, 21, yel),
            (0.965, 0.93, 24, blue),
            (0.36, 0.055, 13, grn),
            (0.055, 0.635, 17, pink),
        )
    ):
        _halo(sh, W * (u + 1j * v) + 7 * np.exp(1j * (0.8 * t + k)), r, c, black, 3.5)
    for a, b, s in springs(st, f, "string"):
        sh.line(zigzag(a, b, 11, 10), 3, black)
        sh.dot(a, 6, red)
        sh.dot(b, 6, black)
    hub = [st.Z(st.node[q, f]) for q in st.s.hubs]
    out = [outline(st, L, f) for L in st.s.skins]
    plates = (
        (3, ((1, sky), (0.62, red), (0.30, yel))),
        (4, ((1, black), (0.80, pink), (0.40, blue))),
    )
    for j, layers in plates:
        sh.glow(hub[j] + 1.22 * (out[j] - hub[j]), layers[0][1], 16, 0.6)
        for u, c in layers:
            sh.fill(hub[j] + u * (out[j] - hub[j]), c)
        sh.line(out[j], 4, black)
    # the square and the triangle stay see-through
    sh.fill(out[2], grn, 0.72)
    sh.line(out[2], 4, black)
    for u, c in ((0.66, yel), (0.36, red)):
        sh.fill(hub[2] + u * (out[2] - hub[2]) * np.exp(0.35j), c, 0.8, black, 2)
    sh.fill(out[1], yel, 0.80)
    P = st.Z(st.node[st.s.skins[1], f])
    for k in range(1, 5):
        sh.fill(
            [P[4], P[4] + (P[8] - P[4]) * (k / 5), P[4] + (P[8] - P[4]) * ((k + 0.55) / 5), P[0]],
            [blue, red, black, vio][k - 1],
            0.55,
        )
    sh.line(np.append(P, P[0]), 5, black)
    # the great circle
    z, c = out[0], hub[0]
    sh.glow(c + 1.20 * (z - c), col("#d85a78"), 30, 0.85)
    sh.fill(z, black)
    for u, h in ((0.93, vio), (0.70, col("#3c2a66"))):
        sh.fill(c + u * (z - c), h)
    if st.person:
        look = st.look(st.node[st.s.hubs[0], f], f)
        X = lambda x, y: c + 1.45 * px * (x + 1j * y) * np.exp(1j * (0.10 + 0.05 * np.sin(1.4 * t)))
        P = lambda *v: np.array([X(x, y) for x, y in v])
        sh.fill(
            P((-0.52, 0.72), (0.40, 0.80), (0.50, -0.30), (0.06, -1.0), (-0.40, -0.52)),
            col("#f0dcb8"),
        )
        sh.fill(P((0.02, 0.77), (0.40, 0.80), (0.50, -0.30), (0.06, -1.0)), col("#e79a6a"), 0.75)
        a = np.linspace(0.25, 2.75, 30)
        for k in range(4):  # hair parted with a ruler
            sh.line(
                X(0, 0.28) + (0.60 + 0.055 * k) * 1.45 * px * np.exp(1j * a[: 30 - 5 * k]),
                5,
                [black, col("#6a4a2a"), black, col("#6a4a2a")][k],
            )
        sh.line(P((0.02, 0.42), (0.17, -0.22), (-0.04, -0.20)), 5, black)
        for m, h in ((-1, sky), (1, yel)):  # the glasses
            q = X(0.24 * m, 0.18)
            sh.dot(q, 0.27 * px, h, 0.85)
            sh.ring(q, 0.27 * px, 5, black)
            sh.dot(q + 0.09 * px * look, 0.09 * px, black)
            sh.line(P((0.08 * m, 0.45), (0.42 * m, 0.47 + 0.04 * m)), 7, black, cap="butt")
        sh.line(P((-0.06, 0.18), (0.06, 0.18)), 4, black)
        sh.line(P((0.42, 0.18), (0.60, 0.28)), 4, black)
        g = 0.03 + 0.03 * np.sin(4 * t)
        sh.fill(P((-0.17, -0.44), (0.20, -0.40), (0.02, -0.47 - g)), red)
        sh.fill(
            P((-0.42, -0.86), (0.02, -1.08), (0.44, -0.80), (0.42, -1.12), (-0.40, -1.16)), black
        )
    else:
        for u, h, off in (
            (0.52, red, 0.12),
            (0.36, yel, 0.20),
            (0.20, col("#9fd0dc"), 0.26),
            (0.09, black, 0.30),
        ):
            sh.dot(c + off * px * np.exp(0.7j * t), u * 1.9 * px, h)
    for J, up, i in bobs(st, f):
        sh.line(J, 3, black)
        sh.dot(J[1], 7, [red, blue][i % 2])
        r, h = 0.30 * px, [red, yel, blue, pink, grn][i % 5]
        if i % 3 == 0:
            _halo(sh, J[2], r, h, black, 4)
            sh.dot(J[2], 0.4 * r, black)
        elif i % 3 == 1:
            sh.fill(
                [J[2] + 1.2 * r * up * np.exp(2j * np.pi * k / 3) for k in range(3)],
                h,
                0.9,
                black,
                3.5,
            )
        else:
            sh.fill(J[2] + r * up * np.exp(1j * np.linspace(-1.57, 1.57, 24)), h, 1, black, 3.5)
            sh.fill(
                J[2] - r * up * np.exp(1j * np.linspace(-1.57, 1.57, 24)),
                SNOW * 0.95,
                1,
                black,
                3.5,
            )


# --------------------------------------------------------------------------- #
# Jean-Michel Basquiat: oil stick over torn blocks of acrylic                  #
# --------------------------------------------------------------------------- #

_CAPS = {
    "F": "0,0 0,1 .7,1|0,.55 .5,.55",
    "=": "0,.35 .7,.35|0,.65 .7,.65",
    "-": "0,.5 .6,.5",
    "K": "0,0 0,1|.7,1 0,.45 .7,0",
    "X": "0,0 .7,1|0,1 .7,0",
    "L": "0,1 0,0 .65,0",
    "T": "0,1 .8,1|.4,1 .4,0",
    "V": "0,1 .35,0 .7,1",
    "E": ".7,1 0,1 0,0 .7,0|0,.5 .5,.5",
    "M": "0,0 0,1 .4,.4 .8,1 .8,0",
    "C": ".7,.85 .35,1 0,.6 0,.3 .35,0 .7,.15",
    "2": "0,.8 .3,1 .6,.75 0,0 .7,0",
    "P": "0,.9 .8,.9|.2,.9 .15,0|.6,.9 .65,0",
    "O": ".35,1 0,.5 .35,0 .7,.5 .35,1",
    "S": ".7,.9 .3,1 .05,.75 .6,.3 .3,0 0,.1",
}


def _scrawl(sh, r, z, w, c, wob=1.6, times=1):
    """An oil-stick line: shaky, broken in places, often gone over twice."""
    z = np.asarray(z, complex)
    s = np.concatenate([[0], np.cumsum(np.abs(np.diff(z)))])
    n = max(3, int(s[-1] / 9))
    u = np.linspace(0, s[-1], n)
    base = np.interp(u, s, z.real) + 1j * np.interp(u, s, z.imag)
    for _ in range(times):
        q = base + wob * (r.normal(size=n) + 1j * r.normal(size=n)) + r.normal(0, 1.2 * (times - 1))
        sh.line(q, w * r.uniform(0.85, 1.15), c)


def _letters(sh, r, s, z, h, w, c, struck=False):
    x = 0.0
    for ch in s:
        for part in _CAPS[ch].split("|"):
            q = [complex(*map(float, p.split(","))) for p in part.split()]
            _scrawl(sh, r, [z + h * (x + 0.85 * v.real + 1j * v.imag) for v in q], w, c, 1.3)
        x += 0.88
    if struck:
        for y in (0.42, 0.60):
            _scrawl(
                sh, r, [z + h * (-0.15 + 1j * y), z + h * (x + 0.05 + 1j * (y + 0.06))], w, c, 1.5
            )


def basquiat_ground(st):
    sh, r = Sheet(
        _byte(np.ones((W, W, 3)) * col("#d9cfb8") + 0.03 * noise(8, 1, 25)[..., None])
    ), np.random.default_rng(12)
    blocks = (
        (-20, 560, 400, 540, "#2f7fae"),
        (640, 600, 460, 500, "#e9b62c"),
        (-20, -20, 360, 400, "#d4502a"),
        (700, -20, 400, 380, "#1d1b1c"),
        (330, 890, 330, 210, "#e58fa0"),
        (310, -20, 420, 150, "#e8dfca"),
        (380, 300, 330, 560, "#c9c2ae"),
        (690, 360, 400, 270, "#7fb09a"),
    )
    for x, y, w, h, c in blocks:  # house paint rolled on in a hurry
        n = int(h / 26)
        for i in range(n):
            v = y + 26 * i + r.uniform(-6, 6)
            a, b = x + r.uniform(-14, 30), x + w - r.uniform(-14, 60)
            u = np.linspace(a, b, 12)
            sh.line(u + 1j * (v + r.normal(0, 3, 12)), 36, col(c) * r.uniform(0.94, 1.06), 0.93)
        for _ in range(5):  # it dripped
            u = r.uniform(x + 30, x + w - 50)
            sh.line(
                [u + 1j * (y + 10), u + r.uniform(-3, 3) + 1j * (y - r.uniform(30, 130))],
                r.uniform(3, 7),
                col(c),
                0.9,
            )
    for _ in range(7):  # and was painted over
        z = complex(r.uniform(50, W - 200), r.uniform(80, W - 60))
        for k in range(4):
            sh.line(
                [z - 17j * k, z + r.uniform(90, 180) - 17j * k + r.normal(0, 4)],
                22,
                SNOW * 0.93,
                0.75,
            )
    im = sh.image / 255.0
    dry = np.clip(noise(21, 1.2) * 0.5 + noise(22, 9) * 0.5, -2, 2)
    return _byte(im + (0.05 * dry)[..., None] - 0.05 * (dry > 1.1)[..., None])


def _crown(sh, r, P, c, w):
    _scrawl(sh, r, np.append(P, P[0]), w, c, 2.2, 2)


def basquiat(sh, st, f, t):
    r = np.random.default_rng(50 + f // 5)  # the line shivers, but not at every frame
    px, black, white, red, yel, blue = (
        st.px,
        col("#141213"),
        col("#f2ecdd"),
        col("#d22a20"),
        col("#f0c022"),
        col("#2a62b0"),
    )
    words = (
        ("F=-KX", 38, 1000, 40, black, 1),
        ("L=T-V", 846, 1004, 38, black, 0),
        ("E=MC2", 800, 42, 46, white, 1),
        ("2P", 60, 336, 54, white, 0),
        ("OXO", 890, 296, 34, white, 0),
        ("SSS", 400, 32, 40, black, 1),
        ("K", 30, 700, 66, white, 0),
        ("X", 1000, 640, 60, black, 0),
    )
    for s, x, y, h, c, struck in words:
        _letters(sh, r, s, x + 1j * y, h, 5.5, c, bool(struck))
    for k, (x, y, c) in enumerate(
        ((60, 110, white), (930, 790, black), (420, 985, black), (965, 150, yel))
    ):
        q = x + 1j * y  # arrows, ladders, bones
        if k % 2:
            for u in range(5):
                _scrawl(sh, r, [q + 17j * u, q + 46 + 17j * u], 5, c)
            for d in (0, 46):
                _scrawl(sh, r, [q + d - 14j, q + d + 84j], 5, c)
        else:
            _scrawl(sh, r, [q, q + 110, q + 84 + 18j, q + 110, q + 84 - 18j], 6, c)
    for a, b, s in springs(st, f, "string"):
        _scrawl(sh, r, zigzag(a, b, 7, 15), 6.5, black, 1.0)
        _scrawl(sh, r, zigzag(a + 3, b + 3, 7, 13), 2.5, white, 1.0)
    for i, fill, line in ((1, yel, black), (2, red, black)):  # three-pointed crowns
        P = st.Z(st.node[st.s.skins[i], f])
        sh.fill(P + r.normal(0, 2.5, len(P)), fill, 0.95)
        c = st.Z(st.node[st.s.hubs[i], f])
        for k in range(6):
            _scrawl(
                sh,
                r,
                [c + (-60 + 22 * k) - 52j, c + (-44 + 22 * k) - 14j],
                5,
                white if k % 2 else line,
                1.5,
            )
        _crown(sh, r, P, line, 8)
    L, n = st.s.skins[0], st.s.hubs[0]
    z, c = outline(st, L, f), st.Z(st.node[n, f])
    X = lambda x, y: c + px * (
        x * np.ptp(z.real) / (4.6 * px) + 1j * y * np.ptp(z.imag) / (5.2 * px)
    )
    P = lambda *v: np.array([X(x, y) for x, y in v])
    look = st.look(st.node[n, f], f)
    if st.person:  # his hair stands up like rays
        for k in range(11):
            a = 0.35 + 0.245 * k
            q = c + 2.25 * px * np.exp(1j * a)
            lock = q + np.linspace(0, 1, 8) * px * (1.1 + 0.3 * (k % 2)) * np.exp(
                1j * (a + 0.10 * np.sin(2 * t + k))
            )
            sh.tape(lock, np.linspace(34, 22, 8), black)
            _scrawl(sh, r, lock[1:], 3, [red, yel, white, blue][k % 4], 2)
    skin = col("#9a6238") if st.person else col("#c9b48c")
    sh.fill(z + r.normal(0, 1.5, len(z)), skin)
    aqua = col("#5fa8b8")
    patches = (
        (-1.2, 1.35, 1.0, 0.45, red),
        (0.9, 1.45, 1.0, 0.4, aqua),
        (1.45, 0.0, 0.5, 0.7, yel),
        (-1.55, -0.3, 0.45, 0.7, blue),
        (0.1, -1.95, 1.3, 0.3, black),
        (0, 0.3, 0.5, 0.5, white if not st.person else col("#c98a50")),
        (-0.75, -0.55, 0.7, 0.35, col("#e58fa0")),
        (0.85, -0.5, 0.6, 0.3, col("#6a3a20")),
    )
    for x, y, w, h, q in patches:
        for v in np.linspace(-h, h, 6):
            _scrawl(sh, r, P((x - w / 2, y + v), (x + w / 2, y + v + 0.12)), 15, q, 3)
    ink = black
    _scrawl(sh, r, z, 11, black, 2, 2)
    for m_, h in ((-1, 0.40), (1, 0.33)):  # eyes that do not match
        q = X(0.85 * m_, 0.35)
        sh.dot(q, h * px, yel if m_ == 1 else white, 1, 0.62)
        _scrawl(sh, r, oval(q, h * px, 0.62 * h * px, 0, True), 6, ink, 2.2, 2)
        sh.dot(q + 0.35 * h * px * look, 0.36 * h * px, black)
        for k in range(3):
            _scrawl(
                sh,
                r,
                oval(q, (h + 0.10 + 0.07 * k) * px, (h + 0.05) * px, 0, True)[8:20],
                3.5,
                ink,
                1.6,
            )
        _scrawl(sh, r, P((0.4 * m_, 1.02), (1.3 * m_, 1.12 - 0.1 * m_)), 8, ink, 2.5, 2)
    _scrawl(
        sh,
        r,
        P((0.05, 0.4), (-0.26, -0.45), (-0.05, -0.55), (0.1, -0.42), (0.28, -0.55), (0.16, -0.2)),
        7,
        ink,
        2,
    )
    gap = 0.10 + 0.08 * np.sin(3.5 * t)
    if st.person:  # a closed, unimpressed mouth and a small beard
        _scrawl(
            sh, r, P((-0.62, -1.12), (-0.2, -1.05), (0.15, -1.08), (0.66, -1.0)), 9, black, 2, 2
        )
        _scrawl(sh, r, P((-0.35, -1.32 - gap), (0.38, -1.28 - gap)), 6, black, 2)
        for v in np.linspace(-0.4, 0.4, 9):
            _scrawl(sh, r, P((v, -1.62), (1.1 * v, -1.92)), 4, black, 1.5)
    else:
        jaw = P((-1.15, -0.95), (1.15, -0.95), (0.95, -1.5 - gap), (-0.95, -1.5 - gap))
        sh.fill(jaw, white)
        _scrawl(sh, r, np.append(jaw, jaw[0]), 7, black, 2, 2)
        for u in np.linspace(0.1, 0.9, 9):  # a grid of teeth
            _scrawl(
                sh,
                r,
                [jaw[0] + (jaw[1] - jaw[0]) * u, jaw[3] + (jaw[2] - jaw[3]) * u],
                4.5,
                black,
                1.2,
            )
        _scrawl(sh, r, [(jaw[0] + jaw[3]) / 2, (jaw[1] + jaw[2]) / 2], 5, black, 1.5)
    u = np.linspace(-1.5, 1.5, 12)  # stitches over the cranium, wires inside
    seam = np.array([X(v, 1.75 + 0.18 * np.cos(2 * v)) for v in u])
    _scrawl(sh, r, seam, 4.5, ink, 1.4)
    for q in seam[1:-1]:
        _scrawl(sh, r, [q - 13j, q + 13j], 4, ink, 1.2)
    _scrawl(sh, r, P((1.75, 0.6), (1.5, 0.1), (1.8, -0.2), (1.5, -0.6)), 4, red, 2)
    top = c + 1j * (z.imag.max() - c.imag) + (0.6 if st.person else 0.12) * 1j * px
    zig = np.array(
        [-0.95 + 0j, -1.1 + 1.0j, -0.5 + 0.4j, 0 + 1.15j, 0.5 + 0.4j, 1.1 + 1.0j, 0.95 + 0j]
    )
    _crown(sh, r, top + 0.95 * px * zig * np.exp(0.06j * np.sin(1.7 * t)), yel, 11)
    for J, up, i in bobs(st, f):
        _scrawl(sh, r, J, 5, black, 1.0)
        X_, q = frame_at(J[2], up, 0.34 * px), J[2]
        if i % 3 == 0:  # a small skull
            sh.dot(q, 0.32 * px, white, 1, 0.9)
            _scrawl(sh, r, oval(q, 0.32 * px, 0.29 * px, 0, True), 5, black, 1.5)
            for m_ in (-1, 1):
                sh.dot(X_(0.38 * m_, 0.15), 7, black)
            for v in (-0.4, -0.1, 0.2, 0.5):
                _scrawl(sh, r, [X_(v, -0.35), X_(v, -0.7)], 3.5, black, 0.8)
        elif i % 3 == 1:
            _crown(sh, r, np.array([X_(v.real, v.imag - 0.5) for v in zig]), [yel, white][i % 2], 6)
        else:  # a halo of thorns
            _scrawl(sh, r, oval(q, 0.30 * px, 0.24 * px, 0, True), 5, red, 2, 2)
            for k in range(8):
                e = np.exp(2j * np.pi * k / 8)
                _scrawl(sh, r, [q + 0.27 * px * e, q + 0.42 * px * e], 4, black, 1)


def basquiat_finish():
    """Oil stick skips over the weave: dark and light crumbs all over the lines."""
    grain = noise(31, 0.8) * 0.75 + noise(32, 2.2) * 0.5
    hole = np.clip((grain - 1.25) * 2, 0, 1)[..., None].astype(np.float32)
    tone = (1 + 0.035 * grain)[..., None].astype(np.float32)

    def finish(im):
        soft = np.roll(im, (7, -9), (0, 1)).astype(np.float32)
        return np.clip((im + (soft - im) * 0.55 * hole) * tone, 0, 255).astype(np.uint8)

    return finish


# --------------------------------------------------------------------------- #
# Kazimir Malevich: matte planes adrift in white                               #
# --------------------------------------------------------------------------- #


def malevich_ground(st):
    paint = noise(41, 2, 7) * 0.010 + noise(42, 60) * 0.012
    dabs = gaussian_filter(np.random.default_rng(4).normal(size=(W, W)), (2, 14))
    return _byte(col("#ece7db") + (paint + 0.010 * dabs / dabs.std())[..., None])


_CRACKED = {}


def _plane(sh, P, c, name="plain"):
    """An even, hand-laid plane whose edges are not quite ruler-straight."""
    if name not in _CRACKED:
        tone = 1 + 0.035 * noise(43, 2, 11)
        base = np.repeat(tone[..., None], 3, 2)
        if name == "old":  # the famous square has cracked, and colours show through
            crack = craquelure(44, 420, 1.6)[..., None]
            under = ramp(_UP, ((0, "#a9553c"), (0.5, "#cdbb98"), (1, "#6a8a80")))
            _CRACKED[name] = (base * c * (1 - crack) + under * crack * 0.75).astype(np.float32)
        else:
            _CRACKED[name] = base.astype(np.float32)
    picture = _CRACKED[name]
    sh.texture(P, picture if name == "old" else picture * c)


def malevich(sh, st, f, t):
    px, black, red, yel, blue, grn = (
        st.px,
        col("#17151a"),
        col("#c22a22"),
        col("#e2ae22"),
        col("#23458c"),
        col("#2f6b4a"),
    )
    # thin bars far behind, moving on their own
    for k, (x, y, w, h, a, c) in enumerate(
        (
            (0.80, 0.93, 0.17, 0.011, -0.35, black),
            (0.12, 0.60, 0.012, 0.16, -0.2, col("#8d8a86")),
            (0.92, 0.55, 0.09, 0.02, 0.5, col("#d58a9a")),
            (0.62, 0.05, 0.22, 0.009, 0.1, black),
            (0.08, 0.10, 0.05, 0.05, 0.4, col("#d9a23a")),
            (0.55, 0.93, 0.05, 0.022, -0.6, red),
            (0.93, 0.10, 0.03, 0.10, 0.3, col("#6f86a8")),
        )
    ):
        q = W * (x + 1j * y) + 10 * np.exp(1j * (0.5 * t + k))
        e = np.exp(1j * (a + 0.05 * np.sin(0.7 * t + k))) * W / 2
        _plane(
            sh, [q + e * (u * w + 1j * v * h) for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))], c
        )
    for a, b, s in springs(st, f, "string"):  # a spring reduced to a row of bars
        d = b - a
        u = d / (abs(d) + 1e-6)
        for k in np.linspace(0.05, 0.95, 11):
            h = 13 * np.clip(1 - 0.9 * s, 0.45, 1.6)
            q = a + d * k
            sh.fill(
                [
                    q + h * 1j * u - 2.6 * u,
                    q + h * 1j * u + 2.6 * u,
                    q - h * 1j * u + 2.6 * u,
                    q - h * 1j * u - 2.6 * u,
                ],
                black,
            )
    tones = (black, red, yel, blue, black, grn)
    for j in (3, 4, 5, 2, 1, 0):
        _plane(sh, st.Z(st.node[st.s.skins[j], f]), tones[j], "old" if j == 0 else "plain")
    if st.person:  # one of his late peasants, faceless, in front of the square
        c = st.Z(st.node[st.s.hubs[0], f]) - 0.55j * px
        e = np.exp(1j * (0.05 * np.sin(1.3 * t)))
        X = lambda x, y: c + 1.22 * px * (x + 1j * y) * e
        P = lambda *v: np.array([X(x, y) for x, y in v])
        half = [(0, -0.72), (0.34, -0.80), (1.30, -1.15), (1.62, -2.35), (0, -2.35)]
        _plane(sh, P(*half), red)
        _plane(sh, P(*[(-x, y) for x, y in half]), SNOW * 0.93)
        for k, h in enumerate((yel, blue, grn, black)):
            y = -1.38 - 0.25 * k
            _plane(
                sh,
                P((0, y), (1.42 + 0.05 * k, y - 0.02), (1.45 + 0.05 * k, y - 0.13), (0, y - 0.11)),
                h,
            )
            _plane(
                sh,
                P(
                    (0, y),
                    (-1.42 - 0.05 * k, y - 0.02),
                    (-1.45 - 0.05 * k, y - 0.13),
                    (0, y - 0.11),
                ),
                (blue, red, black, yel)[k],
            )
        _plane(sh, P((-0.26, -0.55), (0.26, -0.55), (0.30, -1.0), (-0.30, -1.0)), col("#c9794e"))
        th = np.linspace(-np.pi / 2, np.pi / 2, 40)
        rim = lambda s: np.array(
            [X(s * 0.76 * np.cos(a) * (1 + 0.10 * np.sin(a)), 0.18 + 1.0 * np.sin(a)) for a in th]
        )
        _plane(sh, rim(1), col("#d9905e"))
        _plane(sh, rim(-1), col("#efe3cc"))
        cap = lambda s: np.array(
            [
                X(s * 0.80 * np.cos(a) * (1 + 0.10 * np.sin(a)), 0.19 + 1.04 * np.sin(a))
                for a in np.linspace(0.12, np.pi / 2, 24)
            ]
        )
        _plane(sh, np.concatenate([cap(1), P((0, 0.72), (0.42, 0.66), (0.60, 0.30))]), black)
        _plane(
            sh,
            np.concatenate([cap(-1), P((0, 0.72), (-0.42, 0.66), (-0.60, 0.30))]),
            col("#3a2620"),
        )
    for J, up, i in bobs(st, f):
        sh.line(J, 3.5, black, cap="butt")
        w, h, c = (
            (0.52, 0.13, red),
            (0.27, 0.27, black),
            (0.62, 0.09, blue),
            (0.25, 0.25, yel),
            (0.5, 0.11, black),
        )[i % 5]
        X = frame_at(J[2], up, px)
        _plane(sh, [X(-w, -h), X(w, -h), X(w, h), X(-w, h)], c)


# --------------------------------------------------------------------------- #
# Piet Mondrian: black bars, white fields, three colours                       #
# --------------------------------------------------------------------------- #


def mondrian_ground(st):
    dabs = gaussian_filter(np.random.default_rng(6).normal(size=(W, W)), (16, 1.6))
    return _byte(col("#dcd9d0") + (0.008 * dabs / dabs.std() + 0.006 * noise(9, 80))[..., None])


def mondrian(sh, st, f, t):
    px, black, red, blue, yel = (
        st.px,
        col("#131214"),
        col("#c81f1a"),
        col("#1c3f94"),
        col("#f0c419"),
    )
    whites = [col(c) for c in ("#f1efe8", "#ebe9e2", "#f4f2ec", "#e4e4e0")]
    G = st.Z(st.node[np.array(st.s.grid), f])
    paint = {
        (0, 0): red,
        (0, 1): red,
        (1, 0): red,
        (1, 1): red,
        (0, 4): blue,
        (2, 0): yel,
        (3, 3): red,
        (4, 1): blue,
        (4, 4): yel,
        (3, 4): yel,
        (1, 3): black,
    }
    for i in range(5):
        for j in range(5):
            cell = [G[i, j], G[i, j + 1], G[i + 1, j + 1], G[i + 1, j]]
            c = paint.get((i, j), whites[(i + 2 * j) % 4])
            sh.fill(cell, c, 1, c, 1.5)
    missing = {
        ("v", 0, 1),
        ("h", 1, 0),
        ("h", 1, 1),
        ("v", 1, 1),
        ("h", 4, 3),
    }  # some bars stop short
    bar = lambda a, b, w: sh.line(
        [a - 0.5 * w * (b - a) / abs(b - a), b + 0.5 * w * (b - a) / abs(b - a)],
        w,
        black,
        cap="butt",
    )
    k = 0
    for i in range(6):  # the bars are the springs: they swell when squeezed
        for j in range(6):
            for way, on, end in (("h", j < 5, (i, j + 1)), ("v", i < 5, (i + 1, j))):
                if on and (way, i, j) not in missing:
                    a, b = G[i, j], G[end]
                    rest = (
                        abs(
                            complex(
                                *(st.s.pts[st.s.grid[i][j]] - st.s.pts[st.s.grid[end[0]][end[1]]])
                            )
                        )
                        * px
                    )
                    n = i if way == "h" else j
                    bar(
                        a,
                        b,
                        (17, 11, 21, 13, 19, 12)[n]
                        * np.clip((rest / abs(b - a)) ** 1.8, 0.45, 1.9),
                    )
                k += 1
    if st.person:  # a portrait with no line that is not upright or level
        a, b, d = G[2, 2], G[2, 3], G[4, 2]
        o, u, v = G[2:4, 2:4].mean(), (b - a) / abs(b - a), (a - d) / abs(a - d)
        X = lambda x, y: o + px * (x * u + y * v)
        box = lambda x0, y0, x1, y1, c, w=0: sh.fill(
            [X(x0, y0), X(x1, y0), X(x1, y1), X(x0, y1)], c, 1, black, w
        )
        look = st.look(st.node[st.s.grid[2][2], f], f)
        box(-0.62, -1.02, 0.62, 1.12, whites[2], 9)
        box(-0.62, 0.98, 0.62, 1.24, black)
        box(-0.72, 0.42, -0.60, 1.05, black)
        box(0.60, 0.42, 0.72, 1.05, black)
        box(-0.10, -0.12, 0.10, 0.52, yel, 5)
        for m in (-1, 1):
            box(m * 0.33 - 0.24, 0.12, m * 0.33 + 0.24, 0.50, blue if m < 0 else whites[0], 7)
            q = 0.11 * np.sign(look.real) * min(1, 2 * abs(look.real))
            box(m * 0.33 + q - 0.07, 0.20, m * 0.33 + q + 0.07, 0.40, black if m > 0 else whites[2])
            box(m * 0.60 - 0.02, 0.28, m * 0.72 + 0.02, 0.34, black)
        box(-0.24, -0.33, 0.24, -0.20, black)
        g = 0.05 + 0.04 * np.sin(4 * t)
        box(-0.17, -0.52 - g, 0.17, -0.46, red)
        box(-0.34, -1.26, 0.34, -1.02, whites[1], 6)
        box(-0.08, -1.26, 0.08, -1.02, red, 4)
    for J, up, i in bobs(st, f):
        sh.line(J, 7, black, cap="butt")
        X, c = frame_at(J[2], up, 0.32 * px), [red, blue, yel, whites[2], red, blue][i % 6]
        P = [X(-1, -1), X(1, -1), X(1, 1), X(-1, 1)]
        sh.fill(P, c, 1, black, 9)


# --------------------------------------------------------------------------- #
# Salvador Dali: hard light, a long horizon, everything soft that was solid    #
# --------------------------------------------------------------------------- #


def dali_ground(st):
    y = _UP
    sky = ramp(
        y,
        (
            (0.36, "#f3d88e"),
            (0.44, "#efe0ae"),
            (0.56, "#a9cdd2"),
            (0.75, "#5a96b8"),
            (1, "#23568a"),
        ),
    )
    land = ramp(
        y,
        (
            (0, "#5a3414"),
            (0.12, "#8e5a22"),
            (0.26, "#bd8434"),
            (0.345, "#d9ab58"),
            (0.36, "#8a7a58"),
        ),
    )
    im = np.where((y > 0.36)[..., None], sky, land * (1 + 0.025 * noise(7, 2, 25))[..., None])
    sea = (y > 0.36) & (y < 0.385) & (_COLS > 0.30 * W)
    im = np.where(sea[..., None], ramp(y, ((0.36, "#5f93a4"), (0.385, "#9cc0bc"))), im)
    sh = Sheet(_byte(im))
    for k, (x, h, w) in enumerate(((0.99, 0.135, 0.17), (0.86, 0.085, 0.13), (0.74, 0.035, 0.09))):
        b, r = W * (x + 0.372j), np.random.default_rng(k + 3)
        top = [
            b + W * (u * w + 1j * h * (1 - abs(u) ** 1.4) * r.uniform(0.75, 1.05))
            for u in np.linspace(-1, 1, 11)
        ]
        sh.volume([*top, b + W * w - 6j, b - W * w - 6j], col("#d9a350"), 0.35, col("#6a4426"))
    for x, s in ((0.60, 1.0), (0.17, 0.72)):  # elephants on legs of smoke
        b = W * (x + 0.36j)
        for m, d in ((-22, -9), (-12, 4), (13, -4), (24, 9)):
            leg = curve([b + s * (m + 130j), b + s * (m + d + 70j), b + s * (m + d * 0.4 + 0j)], 12)
            sh.line(leg, 2.4 * s, col("#5a4a48"), 0.85)
            sh.line(
                [b + s * (m + 0.4 * d), b + s * (m + 0.4 * d) - 90 - 14j], 1.6, col("#6a4420"), 0.45
            )
        sh.volume(
            loop(
                [
                    b + s * v
                    for v in (-34 + 132j, -30 + 160j, 0 + 168j, 28 + 160j, 34 + 134j, 0 + 126j)
                ],
                40,
            ),
            col("#a08a80"),
            0.8,
        )
        sh.volume(oval(b + s * (40 + 156j), 15 * s, 16 * s), col("#a08a80"))
        sh.line(
            curve([b + s * (50 + 150j), b + s * (62 + 128j), b + s * (70 + 140j)], 10),
            4 * s,
            col("#8a766c"),
        )
        sh.fill([b + s * (-7 + 168j), b + s * (7 + 168j), b + s * 214j], col("#d8c8a8"))
    for x, y, s in ((0.30, 0.86, 90), (0.68, 0.80, 60), (0.52, 0.93, 70)):
        for k in range(5):
            sh.glow(
                oval(W * (x + 1j * y) + s * (k - 2) * 0.55 + 6j * np.sin(3 * k), s * 0.5, 7),
                SNOW,
                9,
                0.35,
            )
    return sh.image


def _softclock(sh, z, c, t, w, speed, numerals=True, hands=True):
    """A watch with no bones: gold rim, enamel dial, limp hands."""
    n = len(z) - 1
    sh.glow(z[:-1] + 16 - 22j, col("#3a2410"), 18, 0.45)
    sh.volume(z[:-1], col("#d6a23c"), 0.45, col("#5a3208"), col("#fff2c0"))
    dial = c + 0.87 * (z - c)
    sh.volume(dial[:-1], col("#bcd6de"), 0.75, col("#4f7488"), col("#f8fcfa"))
    for k in range(12):
        q = z[int(k * n / 12) % n]
        d = (q - c) / abs(q - c)
        if numerals:
            s = ("XII", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI")[k]
            sh.text(
                s,
                c + 0.70 * (q - c) - 9j,
                27,
                col("#20283a"),
                0.95,
                np.angle(d) - np.pi / 2 if d.imag > 0 else np.angle(d) + np.pi / 2,
                "DejaVu Serif",
            )
        else:
            sh.line([c + 0.64 * (q - c), c + 0.76 * (q - c)], w, col("#20283a"))
    if hands:
        for turn, size, thick in ((0.08 * speed, 0.38, 1.5), (speed, 0.60, 1.0)):
            e = c + size * (z[int(n * ((turn * t) % 1))] - c)
            sh.tape(
                curve([c, c + 0.5 * (e - c) + 3j, e - 4j, e - 15j], 16),
                np.linspace(2.4, 0.6, 16) * w * thick,
                col("#20283a"),
            )
        sh.dot(c, 1.3 * w, col("#8a6420"))


def _drip(sh, q, n, w, c):
    y = np.linspace(0, 1, 14)
    side = w * (0.5 + 0.5 * (1 - y) ** 2 + 0.55 * np.exp(-(((y - 0.86) / 0.12) ** 2)))
    z = q - 1j * n * y
    sh.volume(np.concatenate([z + side, (z - side)[::-1]]), c, 0.8)


def _crutch(sh, top, foot):
    sh.line([foot + 3 - 4j, foot + 120 - 20j], 5, col("#5a3a18"), 0.5)
    for w, c in ((11, "#4a2e14"), (6, "#a8743a"), (2, "#e8c088")):
        z = top + (foot - top) * 0.2
        sh.line([foot, z], w, col(c))
        for m in (-1, 1):
            sh.line(
                curve([z, z + 13 * m + 12j, top + 19 * m, top + 21 * m + 9j], 10), w * 0.8, col(c)
            )


def dali(sh, st, f, t):
    px, wood = st.px, col("#7a5630")
    # a dead olive tree for the clocks to hang from
    trunk = curve(
        [
            18 + 215j,
            46 + 420j,
            30 + 640j,
            64 + 860j,
            190 + 978j,
            400 + 1010j,
            740 + 1012j,
            1066 + 1030j,
        ],
        110,
    )
    e = np.gradient(trunk)
    e = (
        0.5j
        * e
        / np.abs(e)
        * np.interp(np.linspace(0, 1, 110), (0, 0.45, 0.65, 1), (78, 50, 30, 6))
    )
    sh.volume(
        np.concatenate([trunk + e, (trunk - e)[::-1]]), wood, 0.055, col("#22130a"), col("#d8b484")
    )
    for k in range(9):
        q = trunk[3 + 4 * k]
        sh.line([q - 8 - 18j, q - 3 + 14j, q + 4 + 34j], 1.8, col("#2a180c"), 0.7)
    for a, b, s in springs(st, f, "string"):
        z = helix(a, b, 14, 11)
        sh.line(z + 2 - 2j, 5, col("#2a2a30"), 0.75)
        sh.line(z, 3.4, col("#8e98a0"))
        sh.line(z - 0.8 + 0.9j, 1.1, SNOW)
    hub = [st.Z(st.node[q, f]) for q in st.s.hubs]
    out = [outline(st, L, f) for L in st.s.skins]
    low = [z.imag.min() for z in out]
    ground = 0.17 * W
    sh.glow(oval(hub[0].real + 130 + 1j * ground, 300, 26), col("#2a1606"), 16, 0.7)
    for m, y in ((-0.42, -6), (0.50, 14)):  # crutches carry the great soft thing
        _crutch(
            sh,
            hub[0] + m * 2.35 * px + 1j * (low[0] - hub[0].imag + 0.32 * px),
            hub[0].real * 0.6 + 0.4 * W / 2 + m * 2.7 * px + 1j * (ground + y),
        )
    for i in (1, 2):
        _drip(
            sh,
            hub[i] + 0.35 * px + 1j * (low[i] - hub[i].imag + 14),
            66 + 14 * np.sin(1.1 * t + i),
            13,
            col("#c8953a"),
        )
        _softclock(sh, out[i], hub[i], t, 4, 0.12, numerals=False)
    for x, n in ((-0.75, 92), (0.15, 130), (0.85, 74)):
        _drip(
            sh,
            hub[0] + x * px + 1j * (low[0] - hub[0].imag + 34 - 26 * abs(x)),
            n + 20 * np.sin(1.1 * t + 3 * x),
            19,
            col("#d6a23c"),
        )
    look = st.look(st.node[st.s.hubs[0], f], f)
    if st.person:  # his moustache tells the time
        z, c = out[0], hub[0]
        _softclock(sh, z, c, t, 9, 0.1, hands=False)
        H = head_of(st, c + 0.02j * px, 1.22 * px, 0.08 * np.sin(1.2 * t))
        soft_face(
            sh,
            H,
            1.22 * px,
            col("#dcaa84"),
            look,
            t,
            iris="#3a2418",
            lips="#b0584a",
            brow=col("#160f0e"),
            lid=0.0,
            big=1.35,
            blush=0.15,
            gap=0.02 + 0.02 * np.sin(4 * t),
        )
        side = [(0.70, 0.30), (0.76, 0.75), (0.50, 1.12), (0, 1.24)]  # hair, sleek with wax
        cap = [H(x, y) for x, y in side] + [H(-x, y) for x, y in side[-2::-1]]
        rim = [
            H(x, y)
            for x, y in ((-0.56, 0.35), (-0.50, 0.78), (0, 0.92), (0.50, 0.78), (0.56, 0.35))
        ]
        sh.volume(
            np.concatenate([curve(cap, 40), curve(rim, 30)]),
            col("#1f1614"),
            0.6,
            K * 0.5,
            col("#8a7a78"),
        )
        for m in (-1, 1):
            tip = 0.10 * np.sin(1.6 * t + m)
            hand = curve(
                [
                    H(0.02 * m, -0.44),
                    H(0.30 * m, -0.52),
                    H(0.66 * m, -0.34 + tip),
                    H(0.86 * m, 0.22 + 1.6 * tip),
                    H(0.80 * m, 0.62 + 2 * tip),
                ],
                30,
            )
            sh.tape(hand, px * np.linspace(0.11, 0.012, 30), col("#120c0c"))
    else:
        _softclock(sh, out[0], hub[0], t, 9, 0.12)
    r = np.random.default_rng(9)
    for k in range(26):  # ants gather where the paint is sweetest
        q = W * (0.20 + 0.055j) + 40 * complex(*r.normal(0, 1, 2)) * (1.6 + 0.6j)
        q += 9 * np.exp(1j * (1.7 * t + 2 * k))
        a = np.exp(1j * (1.7 * t + 2 * k + 1.57))
        for m in (-0.8, 0, 0.8):
            sh.line([q + a * (3 * m + 6j), q + a * (3 * m - 6j)], 1, K, 0.8)
        for d, s in ((-6, 4.2), (0, 2.6), (5, 3)):
            sh.dot(q + d * a, s, K)
    for J, up, i in bobs(st, f):
        sh.line(J, 3.2, col("#2a2a30"))
        sh.volume(oval(J[1], 7, 7), col("#b9c0c4"))
        X = frame_at(J[2], up, 0.36 * px)
        P = lambda *v: np.array([X(x, y) for x, y in v])
        if i % 4 == 0:  # an egg about to open
            sh.volume(
                oval(J[2], 0.27 * px, 0.36 * px, np.angle(up) - np.pi / 2),
                col("#efe6d2"),
                0.95,
                col("#7a6450"),
            )
            sh.line(
                P((-0.5, 0.1), (-0.2, 0.25), (0, 0.02), (0.25, 0.2), (0.5, 0.02)),
                1.8,
                col("#5a4636"),
            )
        elif i % 4 == 1:  # a lobster answers the telephone
            sh.volume(
                loop(
                    P(
                        (-1.0, 0.15),
                        (-0.5, 0.42),
                        (0.5, 0.42),
                        (1.0, 0.15),
                        (0.6, -0.1),
                        (-0.6, -0.1),
                    ),
                    40,
                ),
                col("#c8402a"),
                0.8,
            )
            for m in (-1, 1):
                sh.volume(
                    loop(P((m * 0.9, 0.1), (m * 1.3, -0.3), (m * 1.1, -0.75), (m * 0.8, -0.4)), 24),
                    col("#c8402a"),
                )
                for k in range(3):
                    sh.line(
                        curve(
                            P(
                                (m * 0.2 * (k + 1), 0),
                                (m * 0.25 * (k + 1), -0.35),
                                (m * 0.2 * (k + 1), -0.6),
                            ),
                            8,
                        ),
                        2.2,
                        col("#8a2416"),
                    )
            for k in range(4):
                sh.line(
                    curve(
                        P(
                            (-0.45 + 0.3 * k, 0.38),
                            (-0.40 + 0.3 * k, 0.15),
                            (-0.45 + 0.3 * k, -0.08),
                        ),
                        8,
                    ),
                    1.6,
                    col("#6a1a10"),
                )
        elif i % 4 == 2:  # a drawer that fell out of somebody
            sh.volume(
                P((-0.8, 0.45), (0.8, 0.45), (0.8, -0.45), (-0.8, -0.45)),
                col("#d6a87a"),
                0.5,
                col("#5a3418"),
            )
            sh.fill(P((-0.68, 0.33), (0.68, 0.33), (0.60, 0.12), (-0.60, 0.12)), col("#2a160a"))
            sh.volume(oval(X(0, -0.16), 6, 6), col("#e8d9a8"))
        else:  # a rose without a stem
            for k in range(9):
                e = np.exp(2.4j * k)
                sh.volume(
                    oval(J[2] + (0.27 - 0.024 * k) * px * e, 0.17 * px, 0.12 * px, 2.4 * k),
                    col("#c2283a"),
                    0.8,
                    col("#3a060e"),
                )


# --------------------------------------------------------------------------- #
# Gustav Klimt: gold leaf, mosaics and one real face                           #
# --------------------------------------------------------------------------- #


def klimt_ground(st):
    r = np.random.default_rng(14)
    leaf = np.repeat(np.repeat(r.normal(0, 1, (18, 18)), 60, 0), 60, 1)
    seams = np.clip(1 - np.minimum(_ROWS % 60, _COLS % 60) / 1.5, 0, 1)
    tone = 0.035 * leaf + 0.05 * noise(15, 1.5, 6) + 0.05 * noise(16, 70) - 0.06 * seams
    im = (
        ramp(_UP, ((0, "#7a5618"), (0.25, "#a87a26"), (0.6, "#c39a3c"), (1, "#a87c28")))
        * (1 + tone)[..., None]
    )
    im += (np.clip(noise(17, 0.9) - 2.3, 0, 1) * 0.6)[..., None] * np.array([1, 0.85, 0.5])
    sh = Sheet(_byte(im))
    for k in range(230):  # loose coins, eyes and flakes in the gold
        q, s = complex(*r.uniform(0, W, 2)), r.uniform(4, 11)
        sh.ring(q, s, 2, col("#f2d88a") if k % 3 else col("#6a4a14"), 0.7)
        if k % 2:
            sh.dot(q, 0.45 * s, [col("#6a4a14"), col("#f4e2a4"), col("#8a3a20")][k % 3], 0.8)
    for k in range(620):  # a meadow without perspective
        q = complex(r.uniform(0, W), 190 * r.power(0.55) if k % 5 else r.uniform(0, 150))
        q = q.real + 1j * (190 - q.imag) if k % 5 else q
        c = (
            "#3f6a34",
            "#2f5a3c",
            "#5f8a3a",
            "#d8b43a",
            "#c84a5a",
            "#e8e0d0",
            "#6a5ab0",
            "#e0803a",
        )[k % 8]
        if k % 8 < 3:
            sh.fill(oval(q, 11, 5, r.uniform(0, 3)), col(c))
        else:
            for a in range(5):
                sh.dot(q + 5.5 * np.exp(1.257j * a), 4, col(c))
            sh.dot(q, 3, col("#f0d060"))
    return sh.image


def _volute(sh, c, r, w, colour, turn, way=1, turns=2.6):
    a = np.linspace(0, 2 * np.pi * turns, 90)
    z = c + r * (a / a[-1]) ** 0.85 * np.exp(1j * (way * a + turn))
    sh.line(z, w, colour)
    return z[-1]


def klimt(sh, st, f, t):
    px, gold, pale, dark = st.px, col("#d9ab3a"), col("#f6e3a0"), col("#3a2410")
    for x, m in ((0.055, 1), (0.945, -1)):  # the tree of life curls up on both sides
        root = W * (x + 0.10j)
        stem = curve([root, root + 14 * m + 260j, root - 6 * m + 560j, root + 20 * m + 800j], 40)
        for w, c in ((24, dark), (17, col("#8a5a1c")), (5, pale)):
            sh.tape(stem, np.linspace(w, w * 0.5, 40), c)
        for k, (h, r, d) in enumerate(
            ((330, 50, 62), (480, 62, 74), (640, 54, 66), (790, 78, 92), (880, 44, 160))
        ):
            c = root + m * d + 1j * h
            turn = 0.12 * np.sin(0.8 * t + k)
            a = np.exp(1j * (np.pi * 1.35 if m > 0 else -np.pi * 0.35))
            for w, h_ in ((13, dark), (8, col("#a8742a")), (2.4, pale)):
                e = _volute(sh, c, r, w, h_, np.angle(a) + turn, m)
                sh.line(
                    curve(
                        [
                            stem[int(h / 22) - 5],
                            stem[int(h / 22) - 3],
                            (stem[int(h / 22) - 1] + e) / 2 - 8j,
                            e,
                        ],
                        16,
                    ),
                    w,
                    h_,
                )
    for a, b, s in springs(st, f, "string"):
        z = helix(a, b, 12, 10)
        sh.line(z, 5.5, dark)
        sh.line(z, 3.2, gold)
        sh.line(z - 0.7 + 0.7j, 1.0, col("#fff6d0"))
    hub = [st.Z(st.node[q, f]) for q in st.s.hubs]
    out = [outline(st, L, f) for L in st.s.skins]
    for i in (1, 2):  # peacock discs
        z, c = out[i], hub[i]
        for u, h in (
            (1, dark),
            (0.95, gold),
            (0.80, col("#1f4f5a")),
            (0.62, gold),
            (0.52, [0, col("#8a2a30"), col("#3a3a7a")][i]),
            (0.30, pale),
            (0.16, K),
        ):
            sh.fill(c + u * (z - c), h)
        for k in range(18):
            q = c + 0.71 * (z[int(k * (len(z) - 1) / 18)] - c)
            sh.dot(q, 4.5, [pale, col("#d86a3a"), col("#7ab0a0")][k % 3])
    z, c = out[0], hub[0]
    n = len(z) - 1
    sh.glow(z[:-1] + 8 - 10j, col("#3a2408"), 16, 0.6)
    sh.fill(z[:-1], gold)
    r = np.random.default_rng(6)
    at = lambda u, v: c + v * (z[int((u % 1) * n)] - c)
    for k in range(150):  # his ornament: upright slabs; hers: rounds and flowers
        v, u = np.sqrt(r.uniform(0.01, 0.94)), r.uniform()
        q, s = at(u, v), r.uniform(9, 19)
        left = q.real < c.real + 20 * np.sin(q.imag / 40)
        if left:
            a, b = s * 0.55, s * r.uniform(0.9, 1.7)
            h = [K, SNOW * 0.93, col("#8c8a86"), K, col("#b8862a"), pale][k % 6]
            sh.fill(
                [q - a - 1j * b, q + a - 1j * b, q + a + 1j * b, q - a + 1j * b],
                h,
                1,
                col("#7a5414"),
                1.4,
            )
        elif k % 3 == 0:
            _volute(sh, q, s * 0.95, 2.6, col("#6a4410"), k, 1, 2.2)
        else:
            for w, h in (
                (
                    1,
                    [
                        col("#a83040"),
                        col("#3a5a9a"),
                        col("#d8703a"),
                        col("#4a7a4a"),
                        col("#7a4a9a"),
                    ][k % 5],
                ),
                (0.62, pale),
                (0.32, [K, col("#a83040")][k % 2]),
            ):
                sh.dot(q, w * s * 0.85, h)
    for k in range(60):  # a braided hem, sewn to the elastic outline
        q = at(k / 60, 0.965)
        sh.dot(q, 8, dark)
        sh.dot(q, 5.5, [pale, col("#a83040"), col("#2f6a70")][k % 3])
    sh.line(z, 4, dark)
    top = z[np.argmax(z.imag)]
    r_, rot = 1.12 * px, 0.07 * np.sin(1.3 * t) + (0 if st.person else 0.28)
    h = top + 0.98j * px
    for k in range(26):  # halo
        a = 2 * np.pi * k / 26 + 0.1 * t
        q = h + 1.72 * r_ * np.exp(1j * a)
        sh.dot(q, 12, dark)
        sh.dot(q, 9, [pale, gold, col("#2f6a70")][k % 3])
        sh.dot(q, 3.5, [col("#a83040"), K, pale][k % 3])
    sh.fill(oval(h, 1.58 * r_, 1.58 * r_), col("#b98a2c"), 1, dark, 3)
    for k in range(9):
        a = 2 * np.pi * k / 9 - 0.12 * t
        _volute(sh, h + 1.30 * r_ * np.exp(1j * a), 0.24 * r_, 3, pale, a, 1, 2)
    look, g = st.look(st.node[st.s.hubs[0], f], f), np.random.default_rng(3)
    if st.person:
        H = head_of(st, h, r_, rot)
        fringe = lambda x0, x1, y0, y1, n_, c_, dx, dy: [
            sh.line(
                curve(
                    [
                        H(a, b),
                        H(a + dx * np.sign(a) * 0.5, b + dy * 0.6),
                        H(a + dx * np.sign(a), b + dy),
                    ],
                    8,
                ),
                2.6,
                col(c_[k % len(c_)]),
            )
            for k, (a, b) in enumerate(zip(g.uniform(x0, x1, n_), g.uniform(y0, y1, n_)))
        ]
        grey = ("#8a7a68", "#6a5a4a", "#b8a890", "#a08c74")
        for m in (-1, 1):  # tufts over the ears, none on top
            fringe(m * 0.60 - 0.08, m * 0.60 + 0.10, 0.10, 0.75, 70, grey, 0.20, 0.10)
        soft_face(
            sh,
            H,
            r_,
            col("#d9a884"),
            look,
            t,
            iris="#4a5a60",
            lips="#a8564c",
            brow=col("#6a5644"),
            lid=0.3,
        )
        for k in range(330):  # the beard, hair by hair
            x = g.uniform(-0.58, 0.58)
            y = -0.50 - 0.42 * g.uniform() + 0.55 * x * x * 1.4
            if abs(x) < 0.20 and -0.70 < y < -0.53:
                continue
            sh.line(
                curve(
                    [
                        H(x, y),
                        H(1.05 * x, y - 0.14),
                        H(0.92 * x, y - 0.32 - 0.03 * np.sin(2 * t + 5 * x)),
                    ],
                    7,
                ),
                2.6,
                col(grey[k % 4]),
                0.95,
            )
        for k in range(70):
            x = g.uniform(-0.30, 0.30)
            sh.line(
                curve([H(x * 0.5, -0.42), H(x, -0.48), H(1.25 * x, -0.56)], 6),
                2.8,
                col(grey[k % 4]),
            )
    else:  # a sleeper with flowers in her hair
        H = lambda x, y: h - 0.05j * r_ + 0.94 * r_ * (x + 1j * y) * np.exp(1j * rot)
        cloud = [
            (-0.9, -0.6),
            (-1.12, 0.2),
            (-0.98, 0.95),
            (-0.35, 1.42),
            (0.4, 1.42),
            (1.0, 0.95),
            (1.12, 0.15),
            (0.88, -0.65),
            (0.4, -0.7),
            (-0.4, -0.7),
        ]
        sh.volume(
            loop([H(x, y) for x, y in cloud], 70),
            col("#6a2f1c"),
            0.8,
            col("#1c0a06"),
            col("#b8623a"),
        )
        soft_face(
            sh,
            H,
            0.94 * r_,
            col("#ecc8ac"),
            look,
            t,
            iris="#5a6a70",
            lips="#c0403c",
            brow=col("#4a2418"),
            lid=0.86,
            blush=0.55,
        )
        for m in (-1, 1):
            a = [
                H(0.72 * m, 0.1),
                H(0.66 * m, 0.62),
                H(0.2 * m, 0.98),
                H(0, 1.0),
                H(0, 1.3),
                H(0.7 * m, 1.1),
                H(0.98 * m, 0.4),
            ]
            sh.volume(loop(a, 40), col("#74351f"), 0.6, col("#24100a"), col("#c06a3c"))
        for k in range(13):
            a = 0.25 + 0.22 * k
            q = H(1.02 * np.cos(a), 0.32 + 0.98 * np.sin(a))
            for p in range(5):
                sh.dot(
                    q + 7 * np.exp(1.257j * p),
                    5.5,
                    [col("#e8e4f0"), col("#7a8ac8"), col("#e8a23a")][k % 3],
                )
            sh.dot(q, 4, gold)
    for J, up, i in bobs(st, f):
        sh.line(J, 4, dark)
        sh.line(J, 1.8, pale)
        q, s = J[2], 0.30 * px
        for w, h_ in (
            (1, dark),
            (0.88, gold),
            (0.62, [col("#1f4f5a"), col("#8a2a30"), col("#3a3a7a"), K][i % 4]),
            (0.36, pale),
        ):
            sh.dot(q, w * s, h_)
        for k in range(10):
            sh.dot(q + 0.75 * s * up * np.exp(0.628j * k), 2.6, [K, col("#a83040")][k % 2])


# --------------------------------------------------------------------------- #
# Maria Prymachenko: gouache beasts, every inch of them patterned              #
# --------------------------------------------------------------------------- #


def prymachenko_ground(st):
    y = _UP + 0.012 * np.sin(_COLS / 60)
    im = (
        np.where((y > 0.13)[..., None], col("#f6c81e"), col("#2f9448"))
        * (1 + 0.018 * noise(51, 3, 14))[..., None]
    )
    sh = Sheet(_byte(im))
    for x, m in ((0.06, 1), (0.94, -1)):  # a tall flower in each corner
        b = W * x + 0.12j * W
        stem = curve([b, b + 12 * m + 150j, b - 6 * m + 330j], 30)
        sh.line(stem, 13, col("#1f7a3a"))
        for k in range(5):
            for s in (-1, 1):
                q = stem[4 + 5 * k]
                leaf = loop([q, q + s * 26 + 26j, q + s * 62 + 34j, q + s * 32 + 4j], 24)
                sh.fill(leaf, col("#2fa04a") if k % 2 else col("#1f7a3a"))
                sh.line([q, q + s * 50 + 28j], 2.5, col("#c8e86a"))
    return sh.image


def _rosette(sh, q, r, petals, colours, turn=0.0):
    """A flower built the way she built them: ring upon ring."""
    a, b, c, d = map(col, colours)
    for k in range(petals):
        e = np.exp(1j * (2 * np.pi * k / petals + turn))
        sh.fill(
            oval(q + 0.70 * r * e, 0.34 * r, 0.62 * np.pi * r / petals, np.angle(e)),
            a if k % 2 else b,
        )
        sh.fill(oval(q + 0.72 * r * e, 0.20 * r, 0.24 * np.pi * r / petals, np.angle(e)), d)
        sh.dot(q + 0.76 * r * e, 0.05 * r, a)
    sh.dot(q, 0.46 * r, c)
    for k in range(12):
        sh.dot(q + 0.36 * r * np.exp(1j * (np.pi * k / 6 - turn)), 0.05 * r, d)
    sh.dot(q, 0.24 * r, b)
    sh.dot(q, 0.12 * r, d)


def prymachenko(sh, st, f, t):
    px, blue, white = st.px, col("#1f56b8"), col("#fdf6e4")
    red, pink, org, grn, vio, sky, navy = map(
        col, ("#d8242c", "#ee6a9a", "#f07a1c", "#2fa04a", "#6a3aa0", "#58b4e0", "#141c4a")
    )
    for k in range(10):  # flowers along the hem
        x = W * (0.05 + 0.1 * k)
        sh.line([x + 0j, x + 1j * (70 + 16 * (k % 2))], 8, col("#1f7a3a"))
        for s in (-1, 1):
            sh.fill(
                loop([x + 18j, x + 24 * s + 40j, x + 34 * s + 66j, x + 6 * s + 44j], 20),
                col("#8fd048"),
            )
        _rosette(
            sh,
            x + 1j * (84 + 18 * (k % 2)),
            34,
            8,
            [
                ("#d8242c", "#ee6a9a", "#f6e020", "#fdf6e4"),
                ("#1f56b8", "#58b4e0", "#f07a1c", "#fdf6e4"),
                ("#fdf6e4", "#ee6a9a", "#d8242c", "#f6e020"),
            ][k % 3],
            0.12 * np.sin(1.4 * t + k),
        )
    for a, b, s in springs(st, f, "string"):
        z = zigzag(a, b, 8, 13)
        sh.line(z, 8, navy)
        sh.line(z, 4.5, [white, pink][int(a.real) % 2])
    hub = [st.Z(st.node[q, f]) for q in st.s.hubs]
    out = [outline(st, L, f) for L in st.s.skins]
    for i, c4 in (
        (1, ("#d8242c", "#ee6a9a", "#1f56b8", "#f6e020")),
        (2, ("#6a3aa0", "#f07a1c", "#2fa04a", "#fdf6e4")),
    ):
        z, c = out[i], hub[i]  # the great flowers stretch with their springs
        n, (a, b, d, e) = len(z) - 1, map(col, c4)
        for k in range(14):
            q = z[int(k * n / 14)] - c
            u = q / abs(q)
            sh.fill(
                oval(c + 1.12 * q, 0.42 * abs(q), 0.20 * abs(q), np.angle(u)), a if k % 2 else b
            )
            sh.fill(oval(c + 1.14 * q, 0.26 * abs(q), 0.09 * abs(q), np.angle(u)), e)
        for u, h in ((0.86, d), (0.68, e), (0.58, a), (0.36, b), (0.18, navy)):
            sh.fill(c + u * (z - c), h)
        for k in range(16):
            sh.dot(c + 0.77 * (z[int(k * n / 16)] - c), 5, white)
            sh.dot(c + 0.47 * (z[int(k * n / 16)] - c), 4, white)
    L, (z, c) = st.s.skins[0], (out[0], hub[0])
    J, n = st.Z(st.node[L, f]), len(z) - 1
    tail = curve(
        [J[18] + 20, J[18] - 60 + 10j, J[18] - 95 - 60j, J[18] - 60 - 165j + 16j * np.sin(2.4 * t)],
        30,
    )
    for w, h in ((40, navy), (32, vio)):
        sh.tape(tail, np.linspace(w, 0.55 * w, 30), h)
    for k in range(2, 28, 4):
        sh.dot(tail[k], 7, [white, col("#f6e020")][k // 4 % 2])
    _rosette(
        sh, tail[-1], 58, 9, ("#d8242c", "#f07a1c", "#1f56b8", "#fdf6e4"), 0.3 * np.sin(2.4 * t)
    )
    for k, i in enumerate((16, 14, 10, 8)):  # legs like embroidered towels
        swing = np.sin(3.2 * t + 1.7 * k)
        foot = (
            J[i].real
            + (k - 1.5) * 16
            + 20 * swing
            + 1j * (128 + 14 * max(0, np.sin(3.2 * t + 1.7 * k + 1.2)))
        )
        leg = np.linspace(J[i] + 34j, foot, 24)
        sh.line(leg, 66, navy)
        sh.line(leg, 56, blue if k % 2 else vio)
        for u in range(5, 23, 3):
            sh.line(
                [leg[u] - 24, leg[u] + 24], 9, [col("#f6e020"), pink, white][u % 9 // 3], cap="butt"
            )
        for m in (-1, 0, 1):
            sh.fill(oval(foot + 20 * m - 26j, 11, 17), red, 1, navy, 3)
    sh.fill(z[:-1], blue, 1, navy, 8)
    for u, m, s in (
        (0.86, 26, 1.0),
        (0.64, 18, 1.2),
        (0.40, 11, 1.35),
        (0.15, 5, 1.2),
    ):  # rows of eyes and dots
        for k in range(m):
            q = c + u * (z[int((k + 0.5 * (m % 4 == 2)) * n / m) % n] - c)
            sh.dot(q, 15 * s, [white, col("#f6e020"), pink][(k + m) % 3])
            sh.dot(q, 9.5 * s, [red, navy, vio][(k + m) % 3])
            sh.dot(q, 4 * s, [white, sky, col("#f6e020")][(k + m) % 3])
    for u, h in ((0.95, white), (0.75, col("#f6e020")), (0.52, pink)):
        for k in range(44):
            sh.dot(c + u * (z[int(k * n / 44)] - c), 3.2, h)
    h, r = J[5] + 0.72 * px + 0.42j * px, 1.0 * px  # a head with a human look
    nod = np.exp(0.08j * np.sin(2.0 * t))
    X = lambda x, y: h + r * (x + 1j * y) * nod
    P = lambda *v: np.array([X(x, y) for x, y in v])
    for k in range(17):  # mane
        e = np.exp(2j * np.pi * k / 17)
        sh.fill(
            oval(h + 1.25 * r * e * nod, 0.42 * r, 0.19 * r, np.angle(e * nod)),
            [org, red, col("#fdf6e4")][k % 3],
            1,
            navy,
            2.5,
        )
        sh.dot(h + 1.36 * r * e * nod, 7, [white, col("#f6e020"), red][k % 3])
    for m in (-1, 1):
        sh.fill(
            loop(P((m * 0.45, 0.80), (m * 0.62, 1.42), (m * 0.98, 1.30), (m * 0.86, 0.52)), 24),
            blue,
            1,
            navy,
            5,
        )
        sh.fill(
            loop(P((m * 0.60, 0.88), (m * 0.68, 1.22), (m * 0.86, 1.16), (m * 0.78, 0.74)), 20),
            pink,
        )
    sh.fill(oval(h, r, 0.98 * r), sky, 1, navy, 7)
    look = st.look(st.node[st.s.hubs[0], f] + 3, f)
    for m in (-1, 1):
        q = X(0.40 * m, 0.24)
        for k in range(7):
            e = np.exp(1j * (0.35 + 0.41 * k)) * nod
            sh.line([q + 0.26 * r * e, q + 0.43 * r * e], 4, navy)
        sh.fill(oval(q, 0.29 * r, 0.24 * r, np.angle(nod)), white, 1, navy, 5)
        sh.dot(q + 0.09 * r * look, 0.15 * r, grn)
        sh.dot(q + 0.09 * r * look, 0.075 * r, navy)
        sh.dot(X(0.62 * m, -0.26), 0.15 * r, pink)
        for k in range(6):
            sh.dot(X(0.62 * m, -0.26) + 0.10 * r * np.exp(1.047j * k), 3, white)
    sh.fill(
        P((-0.10, 0.12), (0.10, 0.12), (0.17, -0.16), (0, -0.24), (-0.17, -0.16)), org, 1, navy, 4
    )
    g = 0.12 + 0.10 * np.sin(2.6 * t)
    sh.fill(
        curve(
            P(
                (-0.52, -0.34),
                (0, -0.46),
                (0.52, -0.34),
                (0.30, -0.58 - g),
                (0, -0.66 - g),
                (-0.30, -0.58 - g),
                (-0.52, -0.34),
            ),
            50,
        ),
        red,
        1,
        navy,
        5,
    )
    for x in np.linspace(-0.32, 0.32, 6):
        sh.fill(
            P((x - 0.055, -0.41), (x + 0.055, -0.41), (x + 0.045, -0.53), (x - 0.045, -0.53)), white
        )
    if st.person:
        top = J[22]
        portrait(
            Flat(sh, ink=0.7),
            top + 1.62j * px,
            0.92 * px,
            0.06 * np.sin(1.6 * t),
            0.15 + 0.08 * np.sin(4 * t),
            look,
            t,
            st.person,
            True,
        )
        for k in range(7):  # she embroidered the blouse too
            q = top + 0.92 * px * (-0.78 + 0.26 * k - 1.72j)
            _rosette(
                sh,
                q + 1.75j * px * 0 + 1.62j * px,
                11,
                5,
                ("#d8242c", "#141c4a", "#f6e020", "#d8242c"),
            )
    else:
        bird = J[23] + 0.42j * px  # nobody rides; a bird sits there
        B = lambda x, y: bird + 0.62 * px * (x + 1j * y) * np.exp(0.10j * np.sin(3 * t))
        for k in range(5):
            sh.fill(
                oval(B(-1.25, 0.45 - 0.22 * k), 0.45 * px, 0.10 * px, 2.6 + 0.22 * k),
                [red, white, grn, pink, vio][k],
                1,
                navy,
                2.5,
            )
        sh.fill(
            loop(
                [
                    B(x, y)
                    for x, y in (
                        (-0.9, 0),
                        (-0.2, 0.6),
                        (0.6, 0.75),
                        (1.0, 1.2),
                        (1.35, 0.9),
                        (0.95, -0.1),
                        (0, -0.7),
                    )
                ],
                50,
            ),
            org,
            1,
            navy,
            5,
        )
        for k in range(12):
            sh.dot(B(-0.45 + 0.28 * (k % 4), 0.2 - 0.26 * (k // 4)), 7, [white, red, navy][k % 3])
        sh.fill([B(1.28, 1.05), B(1.75, 0.9), B(1.28, 0.8)], red, 1, navy, 3)
        sh.dot(B(1.02, 0.95), 9, white, 1, 1, 0, navy, 3)
        sh.dot(B(1.05, 0.95), 4, navy)
    for J_, up, i in bobs(st, f):
        sh.line(J_, 6, navy)
        sh.dot(J_[1], 10, col("#f6e020"), 1, 1, 0, navy, 3)
        _rosette(
            sh,
            J_[2],
            0.42 * px,
            9,
            [
                ("#d8242c", "#fdf6e4", "#1f56b8", "#f6e020"),
                ("#1f56b8", "#58b4e0", "#d8242c", "#fdf6e4"),
                ("#ee6a9a", "#6a3aa0", "#f6e020", "#fdf6e4"),
            ][i % 3],
            np.angle(up),
        )


# --------------------------------------------------------------------------- #
# Katsushika Hokusai: a woodblock print in Prussian blue                       #
# --------------------------------------------------------------------------- #

_PRINT = [
    col(c)
    for c in (
        "#1c2f52",
        "#2f5580",
        "#7ea3b8",
        "#e9dcbc",
        "#f6eed8",
        "#e3bf92",
        "#c98d5e",
        "#8a6a48",
        "#b8503a",
    )
]


def _block(c):
    """The nearest colour for which a block has been cut."""
    return min(_PRINT, key=lambda q: float(((q - c) ** 2 * (1.0, 1.2, 0.9)).sum()))


def hokusai_ground(st):
    im = ramp(
        _UP,
        (
            (0, "#e6d6b2"),
            (0.30, "#e9dbb9"),
            (0.42, "#b9b09c"),
            (0.60, "#dccfae"),
            (0.85, "#e9dbb9"),
            (1, "#c3b797"),
        ),
    )
    sh = Sheet(_byte(im))
    for x, y, s in ((0.80, 0.87, 1.0), (0.60, 0.94, 0.7)):  # flat clouds
        q = W * (x + 1j * y)
        sh.fill(
            loop(
                [
                    q + s * v
                    for v in (-170, -90 + 26j, -10 + 16j, 70 + 34j, 170 + 4j, 60 - 14j, -60 - 10j)
                ],
                60,
            ),
            col("#eee2c4"),
        )
    b, h = W * (0.765 + 0.335j), 178  # Fuji, small and calm
    slope = lambda m: [b + m * 285, b + m * 160 + 52j, b + m * 76 + 122j, b + m * 28 + 1j * h]
    sh.fill([*slope(-1), *slope(1)[::-1]], col("#3f6288"))
    snow = [
        b - 92 + 108j,
        b - 76 + 122j,
        b - 28 + 1j * h,
        b + 28 + 1j * h,
        b + 76 + 122j,
        b + 92 + 108j,
        b + 62 + 112j,
        b + 44 + 92j,
        b + 22 + 116j,
        b + 2 + 86j,
        b - 20 + 114j,
        b - 46 + 94j,
        b - 62 + 114j,
    ]
    sh.fill(snow, col("#f6eed8"))
    sh.line([*slope(-1), *slope(1)[::-1]], 2.4, col("#1c2f52"))
    return sh.image


def _foam(sh, z, n, size, t, line, white):
    """The edge of a breaker: claws that fork into smaller claws."""
    m = len(z)
    for k in range(n):
        i = int((k + 0.5) / n * (m - 2)) + 1
        d = z[min(i + 1, m - 1)] - z[i - 1]
        out = 1j * d / (abs(d) + 1e-6)
        s = size * (0.75 + 0.5 * ((k * 7) % 5) / 4) * (1 + 0.10 * np.sin(2.6 * t + 1.3 * k))
        for a, u in ((-0.15, 1.0), (-0.75, 0.75), (0.40, 0.62)):
            e = out * np.exp(1j * a)
            claw = curve(
                [
                    z[i],
                    z[i] + 0.55 * s * u * e,
                    z[i] + 0.95 * s * u * e * np.exp(-0.35j),
                    z[i] + 0.98 * s * u * e * np.exp(-0.85j),
                ],
                12,
            )
            w = np.linspace(0.42, 0.10, 12) * s
            sh.tape(claw, w + 4.4, line)
            sh.dot(claw[-1], 0.5 * w[-1] + 2.2, line)
            sh.tape(claw, w, white)
            sh.dot(claw[-1], 0.5 * w[-1], white)


def hokusai(sh, st, f, t):
    px, navy, mid, light, white, wood = st.px, *map(
        col, ("#1c2f52", "#2f5580", "#7ea3b8", "#f6eed8", "#dcb67c")
    )
    z = outline(st, st.s.skins[0], f)
    m = len(z) - 1
    seg = lambda a, b, n=60: np.interp(
        np.linspace(a / 18 * m, b / 18 * m, n), np.arange(m + 1), z.real
    ) + 1j * np.interp(np.linspace(a / 18 * m, b / 18 * m, n), np.arange(m + 1), z.imag)
    r = np.random.default_rng(2)
    sh.fill(z[:-1], navy)
    back, front = seg(0.4, 8), seg(15.4, 9.2)
    for k in range(7):  # water drawn up in bands of three blues
        a, b = (k + 0.25) / 7, (k + 0.78) / 7
        p, q = back + (front - back) * a, back + (front - back) * b
        band = np.concatenate([p[: 58 - k], q[: 58 - k][::-1]])
        sh.fill(band, [light, white, mid][k % 3])
        sh.line(p[: 58 - k], 2.2, navy)
        sh.line(q[: 58 - k], 2.2, navy)
    inner = seg(8.4, 12.6)
    sh.tape(inner + 8, 26 * np.sin(np.linspace(0.1, 3.04, 60)), light)
    sh.line(z, 4, navy)
    for a, b, s in springs(st, f, "string"):
        q = helix(a, b, 9, 9)
        sh.line(q, 4.5, navy)
        sh.line(q, 1.8, white)
    crest = seg(2.6, 9.0, 120)
    d = np.gradient(crest)
    cap = np.concatenate(
        [
            crest + 6j * d / np.abs(d),
            (crest - 34j * d / np.abs(d) * np.sin(np.linspace(0.15, 3.0, 120)))[::-1],
        ]
    )
    sh.fill(cap, white, 1, navy, 2.6)
    _foam(sh, crest, 24, 44, t, navy, white)
    _foam(sh, seg(8.0, 11.0, 50), 7, 26, t + 1, navy, white)
    for k in range(80):  # spray like snow
        u = (0.22 * t * (0.7 + 0.6 * r.uniform()) + r.uniform()) % 1
        q = (
            crest[int(r.integers(30, 119))]
            + complex(r.uniform(-10, 170) * u, 70 * u - 330 * u * u * r.uniform(0.3, 1))
            + 30j
        )
        s = r.uniform(3, 7)
        sh.dot(q, s + 1.6, navy)
        sh.dot(q, s, white)
    H, b = st.Z(st.node[st.s.skins[1], f]), st.Z(st.node[st.s.hubs[1], f])
    e = (H[3] - H[0]) / abs(H[3] - H[0])
    X = lambda x, y: b + px * (x + 1j * y) * e
    P = lambda *v: np.array([X(x, y) for x, y in v])
    look = st.look(st.node[st.s.hubs[1], f], f)
    if st.person:
        portrait(
            Flat(sh, _block, 0.45),
            X(0, 1.66),
            0.92 * px,
            np.angle(e) + 0.03 * np.sin(1.5 * t),
            0.14 + 0.06 * np.sin(4 * t),
            look,
            t,
            st.person,
            True,
        )
        brush = np.array([X(1.02, 0.55), X(1.24, 2.05)])  # the old man mad about drawing
        sh.line(brush, 11, navy)
        sh.line(brush, 7, wood)
        sh.fill(P((1.16, 2.0), (1.33, 1.98), (1.31, 2.45)), navy)
    for k, x in enumerate(
        (-1.35, -0.72, 0.72, 1.35) if st.person else (-1.4, -0.85, -0.28, 0.28, 0.85, 1.4)
    ):
        bow = 0.10 * np.sin(2.2 * t)  # rowers bent over their oars
        sh.fill(
            loop(
                P(
                    (x - 0.26, 0.4),
                    (x - 0.2, 0.86),
                    (x + 0.10 + bow, 1.02),
                    (x + 0.28, 0.72),
                    (x + 0.26, 0.4),
                ),
                30,
            ),
            [mid, light][k % 2],
            1,
            navy,
            2.2,
        )
        q = X(x + 0.18 + bow, 1.10)
        sh.dot(q, 0.17 * px, col("#e9cda4"), 1, 1.05, 0, navy, 2.2)
        sh.fill(q + 0.17 * px * e * np.exp(1j * np.linspace(0.7, 3.5, 16)), navy)
        sh.line([q + (5 + 2j) * e, q + (9 + 2j) * e], 1.8, navy)
        sh.line(P((x + 0.2, 0.62), (x - 0.15 + 2 * bow, -0.75)), 6, navy)
        sh.line(P((x + 0.2, 0.62), (x - 0.15 + 2 * bow, -0.75)), 3, wood)
    mix = lambda i, x, y: 0.4 * H[i] + 0.6 * X(x, y)  # planks give a little
    rail = [X(-2.35, 0.86), mix(0, -1.7, 0.45), X(0, 0.32), mix(3, 1.7, 0.45), X(2.45, 0.92)]
    keel = [X(2.2, 0.5), mix(6, 1.05, -0.45), X(0, -0.58), mix(9, -1.05, -0.45), X(-2.1, 0.45)]
    hull = np.concatenate([curve(rail, 30), curve(keel, 30)])
    sh.fill(hull, wood, 1, navy, 3)
    for u in (0.35, 0.68):
        sh.line(hull[:30] + (hull[30:][::-1] - hull[:30]) * u, 1.8, navy)
    for J, up, i in bobs(st, f):
        sh.line(J, 3, navy)
        Y = frame_at(J[2], up, 0.36 * px)
        Q = lambda *v: np.array([Y(x, y) for x, y in v])
        if i % 3 == 0:  # a carp
            sh.fill(Q((0, -0.7), (0.5, -1.25), (0, -1.05), (-0.5, -1.25)), mid, 1, navy, 2)
            sh.fill(
                loop(
                    Q((0, 1.0), (0.45, 0.4), (0.32, -0.4), (0, -0.85), (-0.32, -0.4), (-0.45, 0.4)),
                    40,
                ),
                _PRINT[8],
                1,
                navy,
                2.2,
            )
            for k in range(7):
                sh.line(
                    Y(-0.18 + 0.18 * (k % 3), 0.25 - 0.28 * (k // 3))
                    + 6 * up * np.exp(1j * np.linspace(1.6, 4.7, 9)),
                    1.6,
                    white,
                )
            sh.dot(Y(0.18, 0.62), 4, white, 1, 1, 0, navy, 1.6)
        elif i % 3 == 1:  # a plover
            sh.fill(
                loop(
                    Q(
                        (-0.9, 0.5),
                        (-0.2, 0.25),
                        (0.35, 0.55),
                        (0.55, 0.2),
                        (0.2, -0.25),
                        (-0.4, -0.05),
                    ),
                    40,
                ),
                white,
                1,
                navy,
                2.2,
            )
            flap = 0.5 * np.sin(6 * t + i)
            sh.fill(Q((-0.2, 0.2), (0.15, 0.25), (-0.5, 1.0 + flap)), light, 1, navy, 2)
            sh.fill(Q((0.52, 0.3), (0.85, 0.2), (0.52, 0.16)), navy)
        else:  # a paper umbrella
            a = np.linspace(0, np.pi, 24)
            sh.line(Q((0, 0.5), (0, -1.0)), 4, _PRINT[7])
            sh.fill([Y(1.0 * np.cos(v), 0.55 * np.sin(v)) for v in a], _PRINT[8], 1, navy, 2.4)
            for v in a[3:-1:4]:
                sh.line(Q((0, 0.55), (np.cos(v), 0.55 * np.sin(v) * 0.05)), 1.4, navy)
    x = np.linspace(-20, W + 20, 90)
    for k in range(5):  # the trough in front: scalloped, outlined, foaming
        y = 176 - 40 * k + (27 - 3 * k) * np.sin(0.0085 * x + 1.3 * t + 2.1 * k)
        top = x + 1j * y
        sh.fill([-20 - 30j, *top, W + 20 - 30j], [mid, light, navy, mid, navy][k], 1, navy, 3)
        for v in (9, 18):
            sh.line(top - 1j * v, 2.4, [white, navy, light, white, light][k])


def hokusai_finish():
    """Paper fibres, and the grain of the cherry block showing in the flat inks."""
    y = _ROWS + 26 * noise(61, 70) + 7 * noise(62, 25)
    grain = 0.5 * np.sin(y / 3.1) + 0.5 * np.sin(y / 7.7 + 1)
    fibre = gaussian_filter(np.random.default_rng(5).normal(size=(W, W)), (0.6, 5))
    paper = 0.022 * fibre / fibre.std()
    wood = 0.035 * grain

    def finish(im):
        ink = 1 - im.mean(-1) / 255.0
        return np.clip(im * (1 + paper + wood * ink * 1.6)[..., None], 0, 255).astype(np.uint8)

    return finish


# --------------------------------------------------------------------------- #
# Vincent van Gogh: short loaded strokes that all follow the current           #
# --------------------------------------------------------------------------- #


def _current(q, hubs, size, wind, reach=2.4):
    """The direction of the paint at the points ``q``: wind plus vortices."""
    v = np.full(q.shape, wind, complex)
    for i, (h, s) in enumerate(zip(hubs, size)):
        d = q - h
        v += (
            (1 if i % 2 else -1)
            * -1j
            * d
            / (np.abs(d) + 1)
            * reach
            * np.exp(-((np.abs(d) / s) ** 2) / 2)
        )
    return v / (np.abs(v) + 0.15)


def _strokes(sh, q, hubs, size, wind, t, colours, step, w, seed, n=6):
    """Dabs that ride the current; each fades out and starts again upstream."""
    r = np.random.default_rng(seed)
    phase = (0.30 * t + r.uniform(size=len(q))) % 1
    q = q + _current(q, hubs, size, wind) * ((phase - 0.5) * 46)
    path = [q]
    for _ in range(n):
        path.append(path[-1] + step * _current(path[-1], hubs, size, wind))
    path, wide = np.array(path).T, w * r.uniform(0.7, 1.3, len(q))
    alpha = np.sin(np.pi * phase) ** 0.35
    for z, c, a, s in zip(path, colours, alpha, wide):
        sh.line(z, s, c, a)


def _relief(im, k=0.9):
    low = gaussian_filter(im.mean(-1) / 255.0, 0.9)
    d = np.roll(low, (2, 2), (0, 1)) - np.roll(low, (-2, -2), (0, 1))
    return np.clip(im * (1 - k * np.clip(d, -0.22, 0.22))[..., None], 0, 255).astype(np.uint8)


def starry_ground(st):
    return _byte(ramp(_UP, ((0, "#16263a"), (0.25, "#1c3a5c"), (0.5, "#23509a"), (1, "#16306e"))))


def _dabbed(sh, st, name, c, r, rot, look, t, seed=4):
    """A portrait repainted with short directional strokes."""
    key = np.array([255, 0, 255], np.uint8)
    pad = Sheet(np.full((W, W, 3), key))
    portrait(Flat(pad, ink=0.9), c, r, rot, 0.12 + 0.06 * np.sin(4 * t), look, t, name, True)
    im = pad.image
    x0, x1 = int(max(0, c.real - 1.75 * r)), int(min(W, c.real + 1.75 * r))
    y0, y1 = int(max(0, W - c.imag - 1.9 * r)), int(min(W, W - c.imag + 2.4 * r))
    part = im[y0:y1, x0:x1]
    solid = np.abs(part.astype(int) - key).sum(-1) > 60
    solid = binary_erosion(solid, iterations=2)
    if not solid.any():

        return
    grey = gaussian_filter(np.where(solid, part.mean(-1), 60), 3.5)
    gy, gx = np.gradient(grey)
    g = np.random.default_rng(seed)
    for n, s, length, blur in (
        (2300, 9.5, 15, 1),
        (2600, 5.0, 8, 0),
    ):  # broad ones first, then the drawing
        u, v = g.uniform(0, 1, n), g.uniform(0, 1, n)
        i, j = (v * (y1 - y0 - 1)).astype(int), (u * (x1 - x0 - 1)).astype(int)
        q = (j + x0) + 1j * (W - (i + y0))
        d = np.conj(1j * (gx[i, j] + 1j * gy[i, j]))
        rel = q - c
        soft = 1j * rel / (np.abs(rel) + 1e-6) * 1.4  # otherwise around the face
        d = d + soft * np.where((d * np.conj(soft)).real < 0, -1, 1)
        d = d / (np.abs(d) + 1e-6)
        strong = np.hypot(gx, gy)[i, j]
        tone = g.normal(0, 0.055, (n, 3)) + g.normal(0, 0.03, (n, 1))
        for k in np.flatnonzero(solid[i, j]):
            if blur == 0 and strong[k] < 2.2:
                continue
            colour = part[i[k], j[k]] / 255.0
            if blur and k % 9 == 0:  # green and blue in the shadows, yellow in the light
                colour = 0.6 * colour + 0.4 * (
                    col("#4f9a8a") if colour.mean() < 0.55 else col("#f0d878")
                )
            e = d[k] * length
            sh.line(
                [q[k] - e, q[k] - 0.1 * e + 0.12j * e, q[k] + e],
                s,
                colour + tone[k] * (1.0 if blur else 0.5),
            )
    H = head_of(st, c, r, rot)
    for m in (-1, 1):  # the eyes need a finer brush
        o = H(0.315 * m, 0.09)
        for q in o + r * (g.uniform(-0.23, 0.23, 420) + 1j * g.uniform(-0.14, 0.14, 420)):
            colour = im[int(np.clip(W - q.imag, 0, W - 1)), int(np.clip(q.real, 0, W - 1))] / 255.0
            sh.line([q - 3, q + 3 + 0.6j], 3.4, colour + g.normal(0, 0.025, 3))


def starry(sh, st, f, t):
    px = st.px
    hubs = [st.Z(st.node[q, f]) for q in st.s.hubs]
    size, r = (150, 110, 88, 98, 135, 98), np.random.default_rng(33)
    q = r.uniform(-20, W + 20, 2900) + 1j * r.uniform(210, W + 20, 2900)
    near = np.min([np.abs(q - h) / s for h, s in zip(hubs, size)], 0)
    night = np.array(
        [
            col(c)
            for c in (
                "#1b3f8f",
                "#2a5fb4",
                "#4f8fc8",
                "#16306e",
                "#8fc0d4",
                "#2f6fae",
                "#c8dccc",
                "#1d4a86",
            )
        ]
    )
    fire = np.array([col(c) for c in ("#f4d03a", "#f8e88a", "#e8a828", "#dfe8b0")])
    pick = r.integers(0, 8, 2900)
    colours = night[pick] + r.normal(0, 0.025, (2900, 3))
    ring = np.sin(9 * near + r.uniform(-0.5, 0.5, 2900)) > 0.1
    lit = (near < 1.25) & ring
    colours[lit] = fire[pick[lit] % 4]
    _strokes(sh, q, hubs, size, 0.75 + 0.10j, t, colours, 7.5, 8.5, 34)
    for i, h in enumerate(hubs):  # hearts of the stars; the first is the moon
        z = outline(st, st.s.skins[i], f)
        n = len(z) - 1
        for u, c in ((0.62, "#e8a828"), (0.46, "#f6d040"), (0.30, "#fbf0a0")):
            w = h + u * (z - h)
            for k in range(0, n, 4):
                sh.line(
                    w[k : k + 5] * 1.0, 0.17 * abs(z[0] - h) + 3, col(c) + 0.05 * np.sin(5 * k + i)
                )
        sh.dot(h, 0.2 * abs(z[0] - h), col("#fffbe0"))
        for u in (0.82, 1.0):  # the elastic skin itself: a ring of dashes
            w = h + u * (z - h) * np.exp(0.4j * t * (-1) ** i)
            for k in range(0, n - 3, 5):
                sh.line(w[k : k + 4], 8, col(["#f8e88a", "#f4d03a", "#cfe0b8"][(k // 5) % 3]))
        if i == 0:
            a = np.linspace(-1.9, 1.9, 24)
            crescent = np.concatenate(
                [h + 60 * np.exp(1j * a), (h - 26 + 52 * np.exp(1j * a * 0.93))[::-1]]
            )
            sh.fill(crescent, col("#f0a81c"))
            for k in range(3, 21, 2):
                sh.line(
                    [h + 56 * np.exp(1j * a[k]), h + 40 * np.exp(1j * (a[k] - 0.12))],
                    7,
                    col("#f8d860"),
                )
    x = np.linspace(-40, W + 40, 46)
    for j, (y, cs) in enumerate(
        (
            (292, ("#3a6ea0", "#2a5488", "#5a90b0")),
            (236, ("#2f6a78", "#3a5a8a", "#4f8a7a")),
            (170, ("#2f5a38", "#4f7a3a", "#24443a")),
        )
    ):
        ridge = lambda v: y + 44 * np.sin(0.0062 * v + 1.3 * j) + 15 * np.sin(0.017 * v + j)
        sh.fill([-40 - 40j, *(x + 1j * ridge(x)), W + 40 - 40j], col(cs[1]))
        for k in range(330):  # hills combed along their slope
            v, d = r.uniform(-20, W + 20), r.uniform(0, 100 + 60 * j)
            e = np.linspace(-17, 17, 5)
            sh.line(v + e + 1j * (ridge(v + e) - d), 7.5, col(cs[k % 3]) * r.uniform(0.85, 1.2))
    for k, (u, y, s) in enumerate(
        (
            (0.30, 118, 1),
            (0.40, 84, 1.1),
            (0.735, 112, 1.1),
            (0.83, 78, 1.2),
            (0.93, 120, 0.95),
            (0.98, 66, 1.1),
        )
    ):
        b = W * u + 1j * y
        wall, roof = [("#6a8aa8", "#23344f"), ("#4f7a80", "#7a3a2a"), ("#8aa0a0", "#2a3a5a")][k % 3]
        for j in range(5):
            sh.line(
                [b - 30 * s + 8j * j * s, b + 30 * s + 8j * j * s], 9, col(wall) * (0.9 + 0.05 * j)
            )
            sh.line(
                [
                    b - (38 - 8 * j) * s + 1j * s * (42 + 8 * j),
                    b + (38 - 8 * j) * s + 1j * s * (42 + 8 * j),
                ],
                9,
                col(roof) * (0.9 + 0.08 * j),
            )
        sh.line(
            [b - 9 + 17j, b - 9 + 27j], 10, col("#f8c840") * (0.9 + 0.1 * np.sin(4 * t + 2 * k))
        )
        sh.line([b + 13 + 17j, b + 13 + 25j], 8, col("#f8c840"))
    b = W * 0.655 + 120j  # the church
    sh.line([b, b + 60j], 26, col("#5a7a9a"))
    sh.tape([b + 60j, b + 185j], np.array([27, 2]), col("#1c2c48"))
    for a, b, s in springs(st, f, "string"):
        z = zigzag(a, b, 9, 12)
        sh.line(z, 7.5, col("#122048"))
        for k in range(0, len(z) - 1):
            sh.line(z[k : k + 2], 4, col(["#f4d03a", "#f8e88a"][k % 2]))
    A, B = (curve(st.Z(st.node[L, f]), 60) for L in st.s.tree)
    sh.fill([*A, *B[::-1]], col("#14281c"))
    for k in range(260):  # the cypress burns upwards
        i, v = int(r.integers(0, 54)), r.uniform(-0.10, 1.10)
        o = A[i] + (B[i] - A[i]) * v
        lean = (0.5 - v) * 26 + 9 * np.sin(1.8 * t + 0.25 * i + 5 * v)
        sh.line(
            curve([o, o + 0.35 * lean + 24j, o + lean + 46j, o + 0.6 * lean + 66j], 7),
            6.5,
            col(["#1f4a2c", "#3a6a34", "#0f1f18", "#6a7a30", "#274a48", "#7a5a2a"][k % 6]),
        )
    n = st.s.c
    c, look = st.Z(st.node[n, f]), st.look(st.node[n, f], f)
    if st.person:
        _dabbed(sh, st, st.person, c, 1.32 * px, 0.06 * np.sin(1.4 * t), look, t)
    else:  # a vase of sunflowers looks at the night instead
        c = c - 0.2j * px
        for j in range(16):
            y = -1.75 * px + 0.10 * px * j
            w = px * (0.62 + 0.28 * np.sin(np.pi * j / 15))
            sh.line(
                [c - w + 1j * y, c - 0.3 * w + 1j * (y + 3), c + w + 1j * y],
                13,
                col("#e0a828" if j < 9 else "#e8d890") * (0.92 + 0.05 * (j % 3)),
            )
        for j, (u, v, s) in enumerate(
            (
                (-0.95, 0.35, 0.62),
                (0.05, 0.12, 0.58),
                (0.98, 0.42, 0.62),
                (-0.42, 1.12, 0.66),
                (0.55, 1.2, 0.64),
                (0.02, 1.95, 0.55),
            )
        ):
            _sunflower(
                sh,
                c + px * (u + 1j * v) + 5j * np.sin(1.7 * t + j),
                s * px,
                0.12 * np.sin(1.3 * t + j),
                c - 0.15j * px,
            )
    for J, up, i in bobs(st, f):
        sh.line(J, 5, col("#122048"))
        if i % 2 == 0:
            _sunflower(sh, J[2], 0.44 * px, np.angle(up))
        else:  # a crow from the wheatfield
            X = frame_at(J[2], up, 0.52 * px)
            flap = 0.35 * np.sin(7 * t + i)
            for m in (-1, 1):
                for k in range(3):
                    sh.line(
                        [
                            X(0, 0.05 * k),
                            X(m * 0.55, 0.45 + flap - 0.1 * k),
                            X(m * 1.15, 0.1 + flap - 0.16 * k),
                        ],
                        9,
                        col(["#0f1220", "#1c2444", "#0a0a14"][k]),
                    )
            sh.line([X(0, 0.4), X(0, -0.45)], 15, col("#0f1220"))


def _sunflower(sh, q, r, turn, foot=None):
    if foot is not None:
        sh.line([foot, q], 8, col("#4f7a2c"))
    for k in range(18):
        e = np.exp(1j * (2 * np.pi * k / 18 + turn))
        sh.line(
            [q + 0.4 * r * e, q + (1.0 + 0.12 * (k % 3)) * r * e * np.exp(0.10j)],
            0.22 * r,
            col(["#f4b81c", "#e8961c", "#f8d850"][k % 3]),
        )
    for k in range(26):
        a = 2.4 * k
        o = q + 0.42 * r * np.sqrt(k / 26) * np.exp(1j * a)
        sh.line(
            [o - 3 * np.exp(1j * a), o + 4 * np.exp(1j * a)],
            0.15 * r,
            col(["#6a3a14", "#a8641c", "#3a200c", "#8a7a20"][k % 4]),
        )


# --------------------------------------------------------------------------- #
# Gregory Horndeski: a swirling landscape, poured paint and a written frame    #
# --------------------------------------------------------------------------- #

_RIM = 76


def horndeski_ground(st):
    return _byte(
        ramp(
            _UP,
            (
                (0, "#12351f"),
                (0.28, "#2a6a3a"),
                (0.34, "#7a3a8a"),
                (0.6, "#c8502a"),
                (1, "#1a2a7a"),
            ),
        )
    )


def _pour(sh, z, w, c, seed, t):
    """Enamel straight from the can: glossy, uneven, with beads that broke away."""
    r, n = np.random.default_rng(seed), len(z)
    u = np.linspace(0, 1, n)
    wide = (
        w * (1 + 0.28 * np.sin(23 * u + seed) + 0.18 * np.sin(51 * u + 2 * seed)) * (1 - 0.45 * u)
    )
    sh.tape(z + 3 - 5j, wide + 4, K, 0.45)
    sh.tape(z, wide, c)
    d = np.gradient(z)
    e = 1j * d / (np.abs(d) + 1e-6)
    side = np.where((e * np.conj(-0.6 + 0.8j)).real > 0, 1, -1)
    sh.tape(z + 0.24 * wide * e * side, 0.16 * wide, c + (1 - c) * 0.75, 0.85)
    for _ in range(26):
        i, s = int(r.integers(0, n)), r.uniform(2, 7)
        q = z[i] + e[i] * r.normal(0, 1) * w * 1.6 + r.uniform(-8, 8)
        sh.dot(q, s, c)
        sh.dot(q + 0.3 * s * (-1 + 1j), 0.28 * s, SNOW, 0.8)


def horndeski(sh, st, f, t):
    px, r = st.px, np.random.default_rng(71)
    hubs = [st.Z(st.node[0, f]), *(st.Z(st.node[q, f]) for q in st.s.hubs)]
    size, n = (250, 125, 112, 120), 2300
    q = r.uniform(40, W - 40, n) + 1j * r.uniform(60, W - 40, n)
    dusk = np.array(
        [
            col(c)
            for c in (
                "#e8482a",
                "#f08a24",
                "#f6c83a",
                "#c83a7a",
                "#7a3ab0",
                "#2a4ac8",
                "#1a9ac0",
                "#f4e8c0",
            )
        ]
    )
    near = np.min([np.abs(q - h) / s for h, s in zip(hubs, size)], 0)
    band = (2.2 * near + 4 * q.imag / W + r.uniform(0, 1.6, n)).astype(int) % 8
    _strokes(sh, q, hubs, size, 0.55 - 0.25j, t, dusk[band] + r.normal(0, 0.04, (n, 3)), 11, 11, 72)
    x = np.linspace(-20, W + 20, 60)
    for j, (y, cs) in enumerate(
        ((282, ("#1f7a4a", "#2fa05a", "#14503a")), (212, ("#6ab02a", "#3a8a2a", "#c8c83a")))
    ):  # hills and a street below
        ridge = lambda v: y + 34 * np.sin(0.008 * v + 2 * j) + 8 * np.sin(0.03 * v)
        sh.fill([-20 - 20j, *(x + 1j * ridge(x)), W + 20 - 20j], col(cs[0]))
        for k in range(230):
            v, d = r.uniform(0, W), r.uniform(0, 130)
            e = np.linspace(-20, 20, 5)
            sh.line(v + e + 1j * (ridge(v + e) - d + 5 * np.sin(0.09 * e)), 9, col(cs[k % 3]))
    for k in range(6):  # crooked houses lean towards the nearest vortex
        b, s = 150 + 156 * k + 1j * (120 + 26 * (k % 2)), 1 + 0.15 * (k % 3)
        e = np.exp(0.10j * np.sin(1.1 * t + 1.7 * k))
        X = lambda u, v: b + 38 * s * (u + 1j * v) * e
        sh.fill(
            [X(-1, 0), X(1, 0), X(1.15, 1.7), X(-0.9, 1.8)],
            col(["#e8d23a", "#d84a3a", "#3a8ad0", "#e88ab0"][k % 4]),
            1,
            K,
            4,
        )
        sh.fill(
            [X(-1.3, 1.65), X(1.45, 1.55), X(0.15, 2.9)],
            col(["#7a2a5a", "#2a3a8a", "#a8321e"][k % 3]),
            1,
            K,
            4,
        )
        for u in (-0.45, 0.45):
            sh.fill(
                [X(u - 0.22, 0.8), X(u + 0.22, 0.8), X(u + 0.22, 1.3), X(u - 0.22, 1.3)],
                col("#fff2a0"),
                1,
                K,
                3,
            )
    for a, b, s in springs(st, f, "string"):
        z = helix(a, b, 9, 13)
        sh.line(z + 2 - 3j, 9, K, 0.6)
        sh.line(z, 6, col("#f4f0e0"))
    for i, L in enumerate(st.s.skins):  # pools of poured colour
        z, c = outline(st, L, f), hubs[i + 1]
        tones = (
            ("#f6d02a", "#d8302a", "#f6d02a", "#2a2a8a"),
            ("#20b0c0", "#f4f0e0", "#d83a8a", "#20b0c0"),
            ("#e8602a", "#2a2a8a", "#f4f0e0", "#e8602a"),
        )[i]
        sh.fill(z + 4 - 7j, K, 0.45)
        for k, h in enumerate(tones):
            u, a = 1 - 0.25 * k, np.angle(z - c)
            wave = 1 + 0.10 * k * np.sin(3 * a + 1.1 * t + i)
            sh.fill(c + 7 * k * np.exp(1j * t) * (k > 0) + u * wave * (z - c), col(h))
        sh.line((c + 0.86 * (z - c))[int(0.30 * len(z)) : int(0.44 * len(z))], 6, SNOW, 0.7)
    for j, arm in enumerate(st.s.arms):  # the galaxy: two arms of enamel wound around a star
        z = curve(st.Z(st.node[[0, *arm], f]), 110)
        for k, (w, c) in enumerate(
            (
                (40, ("#14143a", "#3a0a2a")[j]),
                (25, ("#2a6af0", "#f0402a")[j]),
                (9, ("#e8f4ff", "#ffe04a")[j]),
            )
        ):
            _pour(sh, z + 5 * k * (1 - 1j), w, col(c), 3 * j + k, t)
    c = hubs[0]
    for k in range(28):
        e = np.exp(1j * (2 * np.pi * k / 28 + 0.3 * t))
        sh.line(
            [c + 34 * e, c + (62 + 20 * (k % 3)) * e],
            7,
            col(["#fff2a0", "#f6c83a", "#f08a24"][k % 3]),
        )
    sh.dot(c, 40, col("#f6c83a"))
    sh.dot(c, 26, col("#fff8d8"))
    for J, up, i in bobs(st, f):
        sh.line(J, 5, K)
        h = col(["#f6d02a", "#20b0c0", "#d83a8a", "#f4f0e0"][i % 4])
        s = 0.28 * px
        sh.dot(J[2] + 3 - 5j, s, K, 0.5)
        sh.dot(J[2], s, h)
        sh.dot(J[2], 0.55 * s, h * 0.5)
        sh.dot(J[2], 0.30 * s, h)
        sh.dot(J[2] + 0.45 * s * (-1 + 1j), 0.17 * s, SNOW, 0.85)
    _written_frame(sh, t)


def _written_frame(sh, t):
    """The frame belongs to the picture: a score on two sides, a Lagrangian on the others."""
    wood = col("#1c1a3a")
    for z in (
        [0, W, W + 1j * _RIM, 1j * _RIM],
        [1j * W, W + 1j * W, W + 1j * (W - _RIM), 1j * (W - _RIM)],
        [0, _RIM, _RIM + 1j * W, 1j * W],
        [W, W - _RIM, W - _RIM + 1j * W, W + 1j * W],
    ):
        sh.fill(z, wood)
    a, b = _RIM, W - _RIM
    sh.line([a + 1j * a, b + 1j * a, b + 1j * b, a + 1j * b, a + 1j * a], 8, col("#e8b83a"))
    sh.text(
        r"$\mathcal{L}=G_2(\phi,X)-G_3(\phi,X)\,\nabla_\mu\nabla^\mu\phi+G_4(\phi,X)\,R+\ldots$",
        W / 2 + 26j,
        36,
        col("#ffe9a0"),
    )
    sh.text(
        r"$S=\int d^4x\,\sqrt{-g}\,(\mathcal{L}_2+\mathcal{L}_3+\mathcal{L}_4+\mathcal{L}_5)$",
        W / 2 + 1j * (W - 52),
        36,
        col("#ffe9a0"),
    )
    for x0 in (0, W - _RIM):  # staves climb the sides, and the notes hop on them
        for k in range(5):
            u = x0 + 16 + 11 * k
            sh.line([u + 1j * (_RIM + 12), u + 1j * (W - _RIM - 12)], 1.8, col("#8a86c0"))
        for k in range(17):
            y = _RIM + 38 + 53 * k
            u = x0 + 16 + 5.5 * ((k * 5 + (3 if x0 else 0)) % 9) + 2.5 * np.sin(3 * t + k)
            c = col(["#ffe9a0", "#f07a4a", "#7ad0e0"][k % 3])
            sh.fill(oval(u + 1j * y, 8.5, 6.5, 1.2), c)
            sh.line([u - 6 + 1j * y, u - 6 + 1j * (y + 32)], 2.4, c)
            if k % 3 == 0:
                sh.line([u - 6 + 1j * (y + 32), u + 6 + 1j * (y + 24)], 4, c)


# --------------------------------------------------------------------------- #
# Frida Kahlo: a frontal stare, a wall of leaves and a heart worn outside       #
# --------------------------------------------------------------------------- #


def _leaf(sh, q, length, width, a, c, veins=8):
    e = np.exp(1j * a)
    u = np.linspace(0, 1, 24)
    half = width * np.sin(np.pi * u**0.8) ** 0.9
    spine = q + e * (length * u + 0.10j * length * np.sin(np.pi * u))
    sh.volume(
        np.concatenate([spine + 1j * e * half, (spine - 1j * e * half)[::-1]]), c, 0.5, c * 0.30
    )
    pale = c + (1 - c) * 0.35
    sh.line(spine, 2.6, pale)
    for k in range(3, 22, max(1, 20 // veins)):
        for m in (-1, 1):
            sh.line([spine[k], spine[min(23, k + 2)] + 0.85j * m * e * half[k]], 1.3, pale, 0.8)


def kahlo_ground(st):
    im = (
        ramp(_UP, ((0, "#26301a"), (0.5, "#3a4a22"), (1, "#8a9a8c")))
        + 0.02 * noise(81, 2, 20)[..., None]
    )
    sh, r = Sheet(_byte(im)), np.random.default_rng(82)
    greens = [
        col(c)
        for c in ("#3f6a2a", "#5f8a30", "#2f5232", "#7a9a3a", "#4a6a44", "#a8a23a", "#36603a")
    ]
    for row in range(10):  # large leaves, overlapping like tiles
        for k in range(8):
            q = W * complex(
                (k + 0.5 * (row % 2)) / 7 + r.uniform(-0.03, 0.03),
                1.02 - 0.105 * row + r.uniform(-0.03, 0.03),
            )
            a = -np.pi / 2 + (q.real / W - 0.5) * 1.5 + r.uniform(-0.45, 0.45)
            _leaf(sh, q + 90j, r.uniform(200, 290), r.uniform(36, 58), a, greens[(k * 3 + row) % 7])
    return sh.image


def kahlo(sh, st, f, t):
    px, blood, dark = st.px, col("#b01c22"), col("#3a0a0c")
    hub = [st.Z(st.node[q, f]) for q in st.s.hubs]
    out = [outline(st, L, f) for L in st.s.skins]
    c = hub[0]
    if st.person:  # a white Tehuana blouse behind the heart
        body = [
            (-3.1, -4.2),
            (-2.75, -0.6),
            (-1.6, 0.75),
            (-0.55, 1.35),
            (0.55, 1.35),
            (1.6, 0.75),
            (2.75, -0.6),
            (3.1, -4.2),
        ]
        cloth = curve([c + px * (x + 1j * (y + 0.95)) for x, y in body], 60)
        sh.glow(cloth + 10 - 8j, K, 16, 0.6)
        sh.volume(cloth, col("#ece4d4"), 0.5, col("#6a5a50"))
        for m in (-1, 1):  # embroidered bands
            for k in range(9):
                q = c + px * (m * (1.25 + 0.16 * k) + 1j * (1.35 - 0.36 * k))
                for p in range(5):
                    sh.dot(
                        q + 9 * np.exp(1.257j * p),
                        6.5,
                        [blood, col("#e0a020"), col("#2a5a9a")][k % 3],
                    )
                sh.dot(q, 5, col("#f4e0a0"))
    for a, b, s in springs(st, f, "string"):  # arteries, coiled like springs
        z = helix(a, b, 9, 12)
        sh.line(z + 2 - 3j, 9, K, 0.5)
        sh.line(z, 7.5, dark)
        sh.line(z, 5, blood)
        sh.line(z - 1 + 1.2j, 1.5, col("#f09a90"), 0.9)
    for i in (1, 2):  # fruit cut open
        z, q = out[i], hub[i]
        sh.glow(z[:-1] + 10 - 12j, K, 12, 0.6)
        sh.volume(z[:-1], [0, col("#2f6a34"), col("#d89a2a")][i], 0.5)
        sh.fill(q + 0.86 * (z - q), [0, col("#e8eecb"), col("#f0c860")][i])
        flesh = q + 0.76 * (z - q)
        sh.volume(
            flesh[:-1],
            [0, col("#dd3a3c"), col("#ee7a2c")][i],
            0.8,
            [0, col("#8a1a20"), col("#9a3a10")][i],
        )
        n = len(z) - 1
        if i == 1:
            for k in range(22):
                o = q + (0.34 + 0.24 * (k % 2)) * (z[int(k * n / 22)] - q)
                sh.dot(o, 7, K, 1, 0.6, np.angle(z[int(k * n / 22)] - q))
                sh.dot(o - 1.5 + 1.5j, 1.6, SNOW, 0.8)
        else:
            sh.fill(q + 0.36 * (z - q), col("#5a2410"))
            for k in range(26):
                sh.volume(
                    oval(q + 0.31 * np.sqrt(k / 26) * (z[int(k * 17) % n] - q), 7, 7),
                    col("#2a2a2c"),
                )
    if st.person:
        look, r = st.look(st.node[st.s.hubs[0], f], f), 1.32 * px
        q = c + 1j * (4.05 * px) + 4j * np.sin(1.3 * t)
        H = head_of(st, q, r, 0.03 * np.sin(1.1 * t))
        P = lambda *v: np.array([H(x, y) for x, y in v])
        hair, shine = col("#1a1210"), col("#6a5a58")
        neck = P((-0.34, -0.65), (0.34, -0.65), (0.44, -1.62), (-0.44, -1.62))
        for k in range(9):  # braids tied up with flowers and ribbon
            a = 0.25 + 0.33 * k
            sh.volume(
                oval(H(0.78 * np.cos(a), 0.72 + 0.62 * np.sin(a)), 0.27 * r, 0.21 * r, a + 1.57),
                hair * 1.3,
                0.7,
                K * 0.4,
                shine,
            )
        sh.volume(neck, col("#b9805c"), 0.7, col("#4a2418"))
        soft_face(
            sh,
            H,
            r,
            col("#c98f68"),
            look,
            t,
            iris="#2a1710",
            lips="#a8262a",
            brow=hair,
            lid=0.22,
            blush=0.6,
        )
        sides = P(
            (-0.70, 0.05),
            (-0.60, 0.62),
            (-0.30, 0.90),
            (0, 0.98),
            (0.30, 0.90),
            (0.60, 0.62),
            (0.70, 0.05),
        )
        crown = P(
            (0.76, 0.35),
            (0.68, 0.98),
            (0.35, 1.25),
            (0, 1.32),
            (-0.35, 1.25),
            (-0.68, 0.98),
            (-0.76, 0.35),
        )
        sh.volume(np.concatenate([curve(sides, 40), curve(crown, 40)]), hair, 0.5, K * 0.5, shine)
        sh.line(P((0, 0.98), (0, 1.3)), 2, col("#b98a6a"))
        for m in (-1, 1):  # the brows meet, like a bird in flight
            sh.tape(
                curve(P((0, 0.255), (m * 0.14, 0.315), (m * 0.33, 0.385), (m * 0.56, 0.30)), 20),
                r * np.linspace(0.075, 0.02, 20),
                hair,
            )
        for x in np.linspace(-0.19, 0.19, 15):
            sh.line(P((x, -0.45), (1.15 * x, -0.495)), 1.0, hair, 0.35)
        for k, (x, y, s) in enumerate(
            ((-0.62, 1.12, 0.24), (-0.24, 1.36, 0.27), (0.22, 1.37, 0.28), (0.62, 1.12, 0.24))
        ):
            for p in range(11):  # flowers
                e = np.exp(2.4j * p)
                sh.volume(
                    oval(
                        H(x, y) + s * r * (0.72 - 0.05 * p) * e, 0.52 * s * r, 0.36 * s * r, 2.4 * p
                    ),
                    [col("#d8304a"), col("#f0a0b0"), col("#e8782a"), col("#c02040")][k],
                    0.7,
                )
            sh.dot(H(x, y), 0.14 * s * r, col("#f4d050"))
        th = np.linspace(np.pi * 1.06, np.pi * 1.94, 46)  # a necklace of thorns
        chain = np.array([H(0.47 * np.cos(a), -1.02 + 0.50 * np.sin(a)) for a in th])
        sh.line(chain, 7, col("#3a2614"))
        sh.line(chain - 1 + 1j, 2.4, col("#8a6a40"))
        for k in range(2, 45, 4):
            for m in (-1, 1):
                sh.tape(
                    [chain[k], chain[k] + (13 * m + 12j * (k % 8 - 3) / 3)],
                    np.array([5, 0.5]),
                    col("#3a2614"),
                )
        for k in (8, 18, 28, 38):
            sh.dot(chain[k] - 9j, 4, blood)
            sh.tape(
                [chain[k] - 12j, chain[k] - (34 + 5 * np.sin(2 * t + k)) * 1j],
                np.array([5, 2.5]),
                blood,
            )
    z, n = out[0], len(out[0]) - 1  # the heart
    beat = 1 + 0.035 * np.exp(-5 * ((1.15 * t) % 1))
    z = c + beat * (z - c)
    for m, x, y, h, w in (
        (1, 0.42, 1.55, blood, 40),
        (-1, -0.30, 1.6, col("#5a6a9a"), 40),
        (1, 0.05, 1.75, blood, 30),
    ):
        tube = curve(
            [
                c + px * (0.8 * x + 0.5j),
                c + px * (x + 0.72j * y),
                c + px * (1.35 * x + 0.92j * y),
                c + px * (1.5 * x + 1j * y),
            ],
            20,
        )
        e = np.gradient(tube)
        e = 0.5j * e / np.abs(e) * w
        sh.volume(np.concatenate([tube + e, (tube - e)[::-1]]), h, 0.8, h * 0.25)
        sh.dot(tube[-1], 0.46 * w, dark, 1, 0.55)
    sh.volume(z[:-1], blood, 0.9, dark, col("#f08a80"))
    for k in range(9):  # veins that stretch with it
        a = c + 0.95 * (z[int(k * n / 9)] - c)
        b = c + 0.35 * (z[int((k + 0.7) * n / 9) % n] - c)
        m = (a + b) / 2 + 16 * np.exp(2.1j * k)
        for w, h in ((6, col("#6a0c14")), (2.6, [col("#d8484a"), col("#5a6a9a")][k % 2])):
            sh.line(curve([a, m, b, c + 0.18 * (b - c)], 18), w, h)
            sh.line([m, m + 26 * np.exp(1j * (2.1 * k + 1))], 0.6 * w, h)
    for J, up, i in bobs(st, f):
        sh.line(J, 4.5, dark)
        sh.line(J - 0.7, 1.8, col("#d8686a"))
        X = frame_at(J[2], up, 0.42 * px)
        P = lambda *v: np.array([X(x, y) for x, y in v])
        if i % 3 == 0:  # a hummingbird
            flap = 0.45 * np.sin(13 * t + i)
            sh.volume(
                loop(
                    P(
                        (-0.9, -0.75),
                        (-0.2, 0.1),
                        (0.25, 0.42),
                        (0.5, 0.2),
                        (0.2, -0.3),
                        (-0.5, -0.75),
                    ),
                    40,
                ),
                col("#1f6a5a"),
                0.8,
                col("#06201c"),
                col("#7ae0b0"),
            )
            sh.volume(oval(X(0.42, 0.42), 0.24 * 0.42 * px, 0.22 * 0.42 * px), col("#1f6a5a"), 0.9)
            sh.line(P((0.6, 0.46), (1.35, 0.6)), 2.6, K)
            for m in (0, 0.25):
                sh.volume(
                    loop(
                        P(
                            (0.05, 0.1),
                            (-0.5 - m, 0.8 + flap),
                            (-0.9 - m, 0.75 + flap),
                            (-0.3, 0.0),
                        ),
                        24,
                    ),
                    col("#35806a") * (1 - m),
                )
            sh.dot(X(0.48, 0.48), 2.6, SNOW)
        elif i % 3 == 1:  # a yellow butterfly
            flap = 0.65 + 0.35 * np.cos(6 * t + i)
            for m in (-1, 1):
                for y, a in ((0.38, 0.55), (-0.32, -0.5)):
                    sh.volume(
                        oval(
                            X(m * 0.5 * flap, y),
                            0.24 * px * flap + 4,
                            0.15 * px,
                            np.angle(up) - np.pi / 2 + m * a,
                        ),
                        col("#e8b02a"),
                        0.5,
                    )
                    sh.dot(X(m * 0.62 * flap, y), 4, K)
            sh.line(P((0, 0.65), (0, -0.6)), 6, K)
        else:  # a prickly pear
            sh.volume(
                oval(X(0, 0), 0.26 * px, 0.36 * px, np.angle(up) - np.pi / 2), col("#b8325a"), 0.9
            )
            for k in range(9):
                sh.line(
                    [
                        X(-0.35 + 0.35 * (k % 3), -0.45 + 0.4 * (k // 3)),
                        X(-0.30 + 0.35 * (k % 3), -0.33 + 0.4 * (k // 3)),
                    ],
                    2,
                    col("#f4e0a0"),
                )


ARTISTS = {
    "kahlo": (kahlo_ground, kahlo, None),
    "bosch": (bosch_ground, bosch, bosch_finish),
    "kandinsky": (kandinsky_ground, kandinsky, None),
    "basquiat": (basquiat_ground, basquiat, basquiat_finish),
    "malevich": (malevich_ground, malevich, None),
    "mondrian": (mondrian_ground, mondrian, None),
    "dali": (dali_ground, dali, None),
    "klimt": (klimt_ground, klimt, None),
    "prymachenko": (prymachenko_ground, prymachenko, None),
    "hokusai": (hokusai_ground, hokusai, hokusai_finish),
    "starry": (starry_ground, starry, lambda: _relief),
    "horndeski": (horndeski_ground, horndeski, lambda: _relief),
}
