"""Every symmetry keeps something: glass in a kaleidoscope tumbles, its energy flows between
motion and springs, and the ring round Emmy Noether, which is their sum, never opens."""

import numpy as np

from artists import SNOW, bobs, helix, springs, _COLS, _ROWS, _byte
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit, _tilt

GLASS = [
    col(c) for c in ("#e8344a", "#ffb020", "#1fa0e0", "#28b070", "#8a4ad8", "#ff6fa8", "#18c8c0")
]
GOLD, DEEP = col("#e9c46a"), col("#120a24")
SECTOR = np.pi / 6


def motion(rng):
    s = Scene(g=0.0, d=0.0, half=5.4)
    n, s.free = 9, []
    c = np.array([3.0, 0.9])  # a body that touches nothing
    m = 0.35
    for i in range(n):
        a = 2 * np.pi * i / n
        s.free.append(s.node(c + (1.5 + 0.4 * (i % 2)) * np.array([np.cos(a), np.sin(a)]), 0.2, m))
    s.free.append(s.node(c, 0.2, m))
    P = np.array([s.pts[q] for q in s.free]) - c
    v = (
        rng.choice((-1, 1)) * 0.8 * np.column_stack([-P[:, 1], P[:, 0]])
        + rng.normal(0, 0.9, P.shape)
        + 0.5 * P
    )
    v -= v.mean(0)
    for q, u in zip(s.free, v):
        s.vel[q] = u
    for i in range(n):
        s.edge(s.free[i], s.free[(i + 1) % n], 5.0, "coil")
        s.edge(s.free[i], s.free[(i + 2) % n], 2.0, "glass")
        s.edge(s.free[i], s.free[-1], 3.6, "coil")
    s.hero = s.node((0, 0), 0.4, 2.0)
    _home(s, s.hero, 14)
    s.vel[s.hero] = (rng.uniform(0.5, 0.8), 0.3)
    for x, y in ((2.2, 0.6), (4.0, 1.5)):
        q = s.node((x, y), 0.1)
        s.drive[q] = _sway(rng, 0.3, 0.3, 0.2, 0.4)
        s.pendulum(
            q, 0.45, rng.uniform(0, 6), (0.14, 0.2), rng.uniform(2.5, 4) * rng.choice((-1, 1))
        )
    return s


def energy(st):
    """Kinetic and elastic energy of the free body in every frame."""
    s = st.s
    v = np.gradient(st.node[s.free], axis=1) * 24
    kin = 0.5 * (np.array([s.mass[q] for q in s.free])[:, None] * abs(v) ** 2).sum(0)
    pot, rest = 0.0, s.rest()
    for i, (a, b) in enumerate(s.edges):
        if a in s.free and b in s.free:
            pot = pot + 0.5 * s.kap[i] * (abs(st.node[a] - st.node[b]) - rest[i]) ** 2
    return kin, pot


def ground(st):
    st.kin, st.pot = energy(st)
    z = _COLS - 539.5 + 1j * (539.5 - _ROWS)
    a = np.angle(z) + np.pi
    a = np.abs((a / SECTOR) % 2 - 1) * SECTOR  # the mirrors
    q = 0.70 * np.abs(z) * np.exp(1j * a)
    x, y = np.clip(539.5 + q.real, 0, W - 2), np.clip(539.5 - q.imag, 0, W - 2)
    st.col, st.row = x.astype(int), y.astype(int)
    st.dx, st.dy = (x % 1)[..., None], (y % 1)[..., None]
    st.seam = np.clip(np.minimum(a, SECTOR - a) * np.abs(z) / 1.6, 0.55, 1)[..., None]
    v = (0.5 + 0.5 * np.sin(_COLS / 60 + _ROWS / 47))[..., None]
    return _byte(DEEP + (col("#3a1a5e") - DEEP) * v)


def paint(sh, st, f, t):
    s = st.s
    r = np.random.default_rng(3)
    for i in range(16):  # loose chips behind the body turn with the tube
        q = (
            540
            + 540j
            + r.uniform(160, 540)
            * np.exp(1j * (r.uniform(0, 1.1) - 0.25 + 0.10 * np.sin(0.4 * t + i)))
        )
        n = int(r.integers(3, 6))
        a = np.arange(n) * 2 * np.pi / n + 0.3 * t * (-1) ** i
        sh.fill(q + r.uniform(28, 65) * np.exp(1j * a), GLASS[i % 7], 0.45, GLASS[i % 7] * 1.4, 2)
    z = st.Z(st.node[s.free, f])
    c = z[-1]
    for i in range(9):
        g = GLASS[(2 * i) % 7]
        tri = np.array([z[i], z[(i + 1) % 9], c])
        sh.fill(tri, g, 0.82, SNOW, 2.5)
        m = tri.mean()
        sh.fill(m + 0.5 * (tri - m), g + (1 - g) * 0.55, 0.75)
    for a, b, u in springs(st, f, "coil"):
        sh.line(helix(a, b, 7, 9), 6, DEEP)
        sh.line(helix(a, b, 7, 9), 3, SNOW)
    for q in z:
        sh.dot(q, 20, GOLD, 1, 1, 0, DEEP, 4)
        sh.dot(q - 5 + 6j, 6, SNOW)
    for joints, up, k in bobs(st, f):
        sh.line(joints, 5, GOLD)
        sh.dot(joints[1], 13, SNOW)
        a = np.arange(8) * np.pi / 4 + np.angle(up)
        sh.fill(
            joints[-1] + np.where(np.arange(8) % 2, 18, 48) * np.exp(1j * a),
            GLASS[3 * k + 1],
            1,
            SNOW,
            3,
        )
    im, i, j = sh.image, st.row, st.col
    above = im[i, j] * (1 - st.dx) + im[i, j + 1] * st.dx
    below = im[i + 1, j] * (1 - st.dx) + im[i + 1, j + 1] * st.dx
    sh.im[..., :3] = ((above * (1 - st.dy) + below * st.dy) * st.seam).astype(np.uint8)
    c, R = st.Z(st.node[s.hero, f]), 226
    sh.dot(c, R + 26, DEEP)
    sh.dot(c, R - 14, col("#f4e6cf"))
    for k in range(48):
        w = np.exp(1j * np.pi * k / 24)
        sh.line([c + (R + 24) * w, c + (R + (40 if k % 4 else 52)) * w], 4, GOLD)
    part = st.kin[f] / (st.kin[f] + st.pot[f])
    a0 = np.pi / 2
    a = np.linspace(0, 2 * np.pi, 200)
    ring = c + R * np.exp(1j * (a0 + a))
    m = int(np.clip(part * 199, 1, 198))
    sh.line(ring[: m + 1], 26, col("#ff5a3c"), 1, "butt")
    sh.line(ring[m:], 26, col("#2f9ce0"), 1, "butt")
    for q in (ring[0], ring[m]):
        sh.dot(q, 17, GOLD, 1, 1, 0, DEEP, 4)
    _sit(sh, st, c - 6j, 128, _tilt(st, s.hero, f), t, st.look(st.node[s.hero, f], f), False)


def finish():
    x, y = _COLS / W - 0.5, _ROWS / W - 0.5
    edge = np.clip(1.12 - 1.1 * np.clip(np.hypot(x, y) - 0.36, 0, 1) * 2.0, 0, 1.1)[..., None]
    return lambda im: _byte(im / 255.0 * edge)
