"""Painted elastic scenes for birthdays and winter holidays.

Every scene is an ordinary network for ``pendulum_system.simulate_network``
(point masses, springs, double pendulums). ``render`` then paints the motion
with brush strokes instead of the usual diagram.
"""

from __future__ import annotations

import subprocess

from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline

from painting import (
    BAND,
    BLU,
    BRN,
    CC,
    FACES,
    GRN,
    HOT,
    INK,
    LIL,
    VIO,
    LILC,
    ORA,
    PNK,
    RED,
    SMALL,
    THINGS,
    TUR,
    W,
    WHT,
    YEL,
    Canvas,
    Paint,
    band,
    bauble,
    boot,
    cake,
    cat,
    col,
    cow,
    curve,
    donut,
    duck,
    face,
    fish,
    formula,
    ground,
    head,
    mug,
    mushroom,
    pickles,
    poly,
    sausage,
    spring,
    telly,
    upright,
    varenyk,
)
from pendulum_system import _find_ffmpeg, _link_positions
from artists import ARTISTS, Sheet, outline as _outline
from phosphor import PHOSPHOR_SCENES
from portraits import LOOKS, party_hat, portrait
from styles import STYLES

FLESH = col("#e9a56b")
TECHNIQUES = {**ARTISTS, **PHOSPHOR_SCENES}  # not painted with the house brush
BOIL = 5  # frames between two repaintings of the same brushwork


def _unit(a):
    return np.array([np.cos(a), np.sin(a)])


class Scene:
    """Point masses, springs between them and double pendulums hanging from them."""

    def __init__(self, g=9.8, d=0.02, half=5.4, cy=0.0):
        self.pts, self.size, self.mass, self.edges, self.kap, self.look = [], [], [], [], [], []
        self.pend, self.drive, self.vel, self.tip = {}, {}, {}, []
        self.g, self.d, self.rep = g, d, None
        self.slack = {}  # look -> natural length / initial length
        self.half, self.cy = half, cy  # the picture shows y in cy ± half

    def node(self, p, size=0.1, mass=None):
        self.pts.append(np.array(p, float))
        self.size.append(size)
        self.mass.append(2.6 * size**2 if mass is None else mass)
        return len(self.pts) - 1

    def edge(self, a, b, kappa, look="coil"):
        self.edges.append((a, b))
        self.kap.append(kappa)
        self.look.append(look)

    def pendulum(self, n, l, alpha, sizes, omega=0.0):
        self.pend[n] = dict(l=l, alpha=alpha, sizes=sizes, omega=omega)

    def bob(self, n, rng, l=0.55, w=2.5):
        self.pendulum(
            n, l * rng.uniform(0.85, 1.15), rng.uniform(-1.4, 1.4), (0.15, 0.24), rng.uniform(-w, w)
        )

    def rest(self):
        return np.array([np.hypot(*(self.pts[a] - self.pts[b])) for a, b in self.edges])

    def params(self):
        """Arguments for simulate_network, plus this object under "painted"."""
        chains, conns = [], []
        for n, p in enumerate(self.pts):
            c = {"N": 0}
            if n in self.drive:
                amp, freq, phase = (np.array(v, float) for v in self.drive[n])
                c["free_pivot"] = False
                c["pivot_drive"] = {
                    "centre": tuple(p - amp * np.sin(phase)),
                    "amp": tuple(amp),
                    "freq": tuple(freq),
                    "phase": tuple(phase),
                }
            else:
                c.update(pivot=tuple(p), pivot_mass=float(self.mass[n]), free_pivot=True)
                if n in self.vel:
                    c["pivot_velocity0"] = tuple(map(float, self.vel[n]))
            if n in self.pend:
                q = self.pend[n]
                c.update(
                    N=len(q["sizes"]),
                    l=float(q["l"]),
                    alpha0=float(q["alpha"]),
                    omega0=float(q["omega"]),
                    masses=np.array([3.3 * z**2 for z in q["sizes"]]),
                )
            chains.append(c)
        springs = [
            {"kappa": float(k), "rest_length": float(l * self.slack.get(look, 1.0))}
            for k, l, look in zip(self.kap, self.rest(), self.look)
        ]
        for i, pair in enumerate(self.edges):
            conns += [{"chain": n, "joint": 0, "spring": i} for n in pair]
        for a, b, k, l in self.tip:  # springs between two pendulum tips
            springs.append({"kappa": float(k), "rest_length": float(l)})
            conns += [{"chain": n, "joint": 2, "spring": len(springs) - 1} for n in (a, b)]
        return dict(
            chains=chains,
            springs=springs,
            connections=conns,
            g=self.g,
            d=self.d,
            repulsion=self.rep,
            painted=self,
        )


# --------------------------------------------------------------------------- #
# Motion: birthday scenes                                                     #
# --------------------------------------------------------------------------- #


def _star(s, c, R, k, m, web=None):
    c = np.array(c, float)
    hub = s.node(c, 0.3, m * 1.6)
    o = [s.node(c + R * _unit(np.pi / 2 + 2 * np.pi * i / 5), 0.2, m) for i in range(5)]
    n = [
        s.node(c + 0.382 * R * _unit(np.pi / 2 + 2 * np.pi * (i + 0.5) / 5), 0.1, m * 0.5)
        for i in range(5)
    ]
    for i in range(5):
        s.edge(o[i], n[i], k, "band")
        s.edge(o[i], n[i - 1], k, "band")
        s.edge(n[i], n[(i + 1) % 5], k * 1.4, "band")
        s.edge(hub, n[i], k * 1.2, "spoke")
        if web:
            s.edge(o[i], o[(i + 1) % 5], web, "web")
    return dict(c=hub, o=o, n=n)


def strings(rng):
    """Four closed strings ringing in different modes around the hero."""
    s, k = Scene(g=5.0, d=0.008, half=5.3, cy=-0.15), 0.5 * rng.uniform(0.85, 1.25)
    c = s.node((0, 0.2), 0.4, 2.0)
    s.drive[c] = ((0.35, 0.3), (rng.uniform(0.4, 0.5), rng.uniform(0.7, 0.85)), (0, 0))
    s.loops, n = [], 12
    for j, (x, y, R) in enumerate(
        ((-3.1, 2.55, 1.2), (3.1, 2.55, 1.2), (-3.1, -1.95, 1.15), (3.1, -1.95, 1.15))
    ):
        mode = int(rng.integers(2, 4))
        th = np.pi / 2 + 2 * np.pi * np.arange(n) / n
        L = [s.node(np.array([x, y]) + R * _unit(a), 0.1, 0.09) for a in th]
        s.loops.append(L)
        for i in range(n):
            s.edge(L[i], L[(i + 1) % n], 170 * k, "loop")
            s.edge(L[i], L[(i + 2) % n], 75 * k, "hide")
            if i < 6:
                s.edge(L[i], L[i + 6], 7 * k, "hide")
            s.vel[L[i]] = 3.0 * np.cos(mode * th[i] + rng.uniform(0, 0.4) + j) * _unit(
                th[i]
            ) + 0.8 * (-1) ** j * _unit(th[i] + np.pi / 2)
        for q in sorted(L, key=lambda q: np.hypot(*(s.pts[q] - s.pts[c])))[:2]:
            s.edge(q, c, 22, "string")
        if y > 0:
            a = s.node((x * 1.05, 4.7), 0.15)
            s.drive[a] = ((0.3, 0.15), (0.6 + 0.1 * j, 0.9), (j, 0))
            s.edge(a, L[0], 60, "string")
            s.bob(L[3 if x < 0 else 9], rng)
        else:
            s.edge(L[0], s.loops[j - 2][6], 60, "string")
            for q in (4, 6, 8):
                s.bob(L[q], rng)
    return s


def knot(rng):
    """A trefoil of beads, spinning and breathing."""
    s, k, n = Scene(g=2.5, d=0.006, half=5.85, cy=-0.1), 2.5 * rng.uniform(0.85, 1.2), 33
    c = s.node((0, 0), 0.4, 2.0)
    s.drive[c] = ((0.3, 0.3), (rng.uniform(0.45, 0.55), rng.uniform(0.65, 0.75)), (0, 0))
    t, spin = 2 * np.pi * np.arange(n) / n, rng.choice((-1, 1)) * rng.uniform(0.9, 1.2)
    r = 1.32 * (2 + 1.05 * np.cos(3 * t))
    P = np.column_stack([r * np.cos(2 * t), r * np.sin(2 * t)])
    s.z = np.sin(3 * t)  # height of the strand, for over and under
    s.loop = L = [s.node(p, 0.1, 0.13) for p in P]
    for i in range(n):
        s.edge(L[i], L[(i + 1) % n], 260 * k, "loop")
        s.edge(L[i], L[(i + 2) % n], 90 * k, "hide")
        if i % 3 != 1:
            s.edge(L[i], c, 14 * k, "string" if i % 3 == 0 else "hide")
        a = np.arctan2(P[i, 1], P[i, 0])
        s.vel[L[i]] = spin * np.array([-P[i, 1], P[i, 0]]) + 1.3 * np.cos(3 * a) * _unit(a)
    for i in np.argsort(-r)[:9]:
        s.bob(L[i], rng, 0.5)
    return s


def stars(rng):
    """Pentagrams turning on the vertices of a pentagram."""
    s, k = Scene(g=6.0, d=0.006, half=5.6, cy=-0.2), rng.uniform(0.85, 1.2)
    A, spin = _star(s, (0, 0), 3.0, 330 * k, 0.25, 90 * k), rng.choice((-1, 1)) * rng.uniform(
        0.9, 1.15
    )
    s.stars, turn = [A], lambda p: spin * np.array([-p[1], p[0]])
    s.drive[A["c"]] = ((0.25, 0.25), (rng.uniform(0.45, 0.55), rng.uniform(0.65, 0.75)), (0, 0))
    for i, v in enumerate(A["o"]):
        p = s.pts[v]
        a0 = np.arctan2(p[1], p[0])
        o = [s.node(p + 1.12 * _unit(a0 + 2 * np.pi * j / 5), 0.1, 0.05) for j in range(5)]
        n = [s.node(p + 0.43 * _unit(a0 + 2 * np.pi * (j + 0.5) / 5), 0.1, 0.05) for j in range(5)]
        for j in range(5):
            s.edge(o[j], n[j], 130 * k, "band")
            s.edge(o[j], n[j - 1], 130 * k, "band")
            s.edge(n[j], n[(j + 1) % 5], 130 * k, "band")
            s.edge(v, n[j], 130 * k, "hide")
            s.edge(o[j], o[(j + 1) % 5], 40 * k, "web")
        for q in o + n:
            d = s.pts[q] - p
            s.vel[q] = turn(p) + 2.6 * (-1) ** i * np.array([-d[1], d[0]])
        s.vel[v] = turn(p)
        s.stars.append(dict(c=v, o=o, n=n))
        for j in (0, 2):
            s.bob(o[j], rng, 0.4)
    for q in A["n"]:
        s.vel[q] = turn(s.pts[q])
    return s


def ufo(rng):
    """A saucer with six springy strings of loot."""
    s, k = Scene(d=0.03, half=5.5, cy=0.2), 0.9 * rng.uniform(0.85, 1.25)
    s.ship = [s.node((x, 3.3), 0.2) for x in np.linspace(-3.0, 3.0, 6)]
    freq, s.lines = (rng.uniform(0.22, 0.3), rng.uniform(0.55, 0.67)), []
    for a in s.ship:
        s.drive[a] = ((0.6, 0.3), freq, (0, 0))
    for j, a in enumerate(s.ship):
        line = [a]
        for i in range(3 + j % 2):
            q = s.node(s.pts[a] + (0.1 * (j - 2.5) * (i + 1), -1.3 * (i + 1)), 0.15, 0.22)
            s.edge(line[-1], q, 60 * k, "coil")
            s.vel[q] = rng.uniform(-1.1, 1.1, 2)
            line.append(q)
        s.bob(line[-1], rng, 0.5)
        s.lines.append(line)
    for a, b in zip(s.lines, s.lines[1:]):
        for i in (1, 3):
            s.edge(a[i], b[i], 16 * k, "web")
    return s


def octopus(rng):
    """Eight elastic tentacles around a driven body, in almost weightless water."""
    s, k = Scene(g=2.2, d=0.03, half=5.3, cy=-0.2), 0.5 * rng.uniform(0.9, 1.4)
    s.c = c = s.node((0, 0.8), 0.4, 2.0)
    s.drive[c] = ((0.7, 0.6), (rng.uniform(0.33, 0.4), rng.uniform(0.65, 0.75)), (0, 0))
    A = np.pi / 2 + np.pi * np.array([0.36, 0.55, 0.74, 0.91, 1.09, 1.26, 1.45, 1.64])
    R, s.arms = [s.node(s.pts[c] + 1.05 * _unit(a), 0.1, 0.3) for a in A], []
    for i in range(8):
        s.edge(R[i], c, 500 * k, "hide")
        s.edge(R[i], R[(i + 1) % 8], 400 * k, "hide")
        s.edge(R[i], R[(i + 3) % 8], 200 * k, "hide")
        arm, back, phase = [R[i]], c, rng.uniform(0, 6.28)
        for j in range(6):
            q = s.node(
                s.pts[c] + (1.05 + 0.56 * (j + 1)) * _unit(A[i] + 0.05 * j * np.sign(i - 3.5)),
                0.1,
                0.14 - 0.012 * j,
            )
            s.edge(arm[-1], q, 150 * k, "coil")
            s.edge(back, q, 60 * k, "hide")
            s.vel[q] = 1.1 * (j + 1) ** 0.8 * np.sin(1.3 * j + phase) * _unit(A[i] + np.pi / 2)
            back = arm[-1]
            arm.append(q)
        s.arms.append(arm)
        s.bob(arm[-1], rng, 0.35, 1.5)
    return s


def wormhole(rng):
    """An elastic Einstein-Rosen bridge: a net pinched into a throat."""
    s, k = Scene(g=1.5, d=0.02, half=5.4), rng.uniform(0.85, 1.25)
    X, V = np.linspace(-4.4, 4.4, 11), np.linspace(-1, 1, 5)
    s.grid = G = [[s.node((x, (0.5 + 0.135 * x * x) * v), 0.1, 0.08) for v in V] for x in X]
    phase, freq = rng.uniform(0, 6.28), rng.uniform(0.4, 0.55)
    for i, column in enumerate(G):
        for j, n in enumerate(column):
            if j < 4:
                s.edge(n, column[j + 1], 90 * k, "net")
            if i < 10:
                s.edge(n, G[i + 1][j], 120 * k, "net")
                for m in (j - 1, j + 1):
                    if 0 <= m < 5:
                        s.edge(n, G[i + 1][m], 35 * k, "hide")
            s.vel[n] = (
                0,
                2.0 * V[j] * np.sin(1.4 * X[i] + phase) + 0.8 * np.sin(0.7 * X[i] + phase),
            )
    for i, j in ((0, 0), (0, 4), (10, 0), (10, 4)):
        s.drive[G[i][j]] = ((0.15, 0.4), (freq, 1.4 * freq), (i, j))
    for i in (1, 3, 4, 6, 7, 9):
        s.bob(G[i][0], rng, 0.5)
    return s


def branes(rng):
    """Two elastic D-branes with open strings stretched between them."""
    s, k = Scene(g=3.0, d=0.012, half=5.4), rng.uniform(0.85, 1.25)
    c = s.node((0, 0.3), 0.4, 2.0)
    s.drive[c] = ((0.35, 0.3), (rng.uniform(0.4, 0.5), rng.uniform(0.65, 0.8)), (0, 0))
    Y, s.sheets, s.open = np.linspace(4.5, -4.5, 11), [], []
    for side in (-1, 1):
        a = [s.node((side * 3.1, y), 0.1, 0.16) for y in Y]
        b = [s.node((side * 3.8, y + 0.45), 0.1, 0.16) for y in Y]
        mode, amp = int(rng.integers(2, 5)), rng.uniform(1.8, 2.8)
        for i in range(11):
            s.edge(a[i], b[i], 260 * k, "hide")
            for q in (a, b):
                s.vel[q[i]] = (amp * np.sin(mode * np.pi * i / 10), 0)
                if i < 10:
                    s.edge(q[i], q[i + 1], 300 * k, "sheet")
            if i < 10:
                s.edge(a[i], b[i + 1], 160 * k, "hide")
        for q in (a[0], b[0], a[-1], b[-1]):
            s.drive[q] = ((0.2, 0.1), (rng.uniform(0.5, 0.7), 0.8), (side, 0))
        s.sheets.append((a, b))
        for i in (4, 6):
            s.edge(a[i], c, 24, "string")
    left, right = s.sheets[0][0], s.sheets[1][0]
    for i, j in ((1, 2), (3, 1), (7, 8), (9, 8)):  # open strings, ending on different branes
        A, B = s.pts[left[i]], s.pts[right[j]]
        inner = [s.node(A + (B - A) * u, 0.1, 0.1) for u in (0.2, 0.4, 0.6, 0.8)]
        line = [left[i], *inner, right[j]]
        for n, m in zip(line, line[1:]):
            s.edge(n, m, 70 * k, "open")
        for n in inner:
            s.vel[n] = (0, rng.uniform(-2, 2))
        s.open.append(line)
    for line in s.open[2:]:
        s.bob(line[2], rng, 0.5)
        s.bob(line[4], rng, 0.5)
    s.bob(s.open[0][3], rng, 0.45)
    return s


def rose(rng):
    """A six-petalled rosette, after the usual pictures of a Calabi-Yau section."""
    s, k = Scene(g=3.0, d=0.008, half=5.6, cy=-0.1), rng.uniform(0.9, 1.3)
    c, spin = s.node((0, 0), 0.4, 2.0), rng.choice((-1, 1)) * rng.uniform(0.8, 1.1)
    s.drive[c] = ((0.25, 0.25), (rng.uniform(0.45, 0.55), rng.uniform(0.65, 0.75)), (0, 0))
    s.petals, n, u = [], 10, 2 * np.pi * np.arange(10) / 10
    for i in range(6):
        a = np.pi / 2 + i * np.pi / 3
        P = [
            (2.45 - 1.65 * np.cos(q)) * _unit(a)
            + 1.0 * np.sin(q) * (1 - 0.25 * np.cos(q)) * _unit(a + np.pi / 2)
            for q in u
        ]
        L = [s.node(p, 0.1, 0.09) for p in P]
        for j in range(n):
            s.edge(L[j], L[(j + 1) % n], 260 * k, "loop")
            s.edge(L[j], L[(j + 2) % n], 110 * k, "hide")
            s.vel[L[j]] = spin * np.array([-P[j][1], P[j][0]]) + 1.4 * (-1) ** i * np.cos(
                u[j]
            ) * _unit(a)
        for j in range(1, 5):
            s.edge(L[j], L[n - j], 45 * k, "rule")  # rulings across the petal
        for j in (0, 1, 9):
            s.edge(c, L[j], 420 * k, "hide")
        s.bob(L[5], rng, 0.5)
        s.petals.append(L)
    for i in range(6):
        s.edge(s.petals[i][3], s.petals[(i + 1) % 6][7], 40 * k, "web")
    return s


def balloon(rng):
    """A hot-air balloon with an elastic envelope; the basket hangs on springs."""
    s, k, n = Scene(g=4.0, d=0.02, half=5.6, cy=0.1), rng.uniform(0.85, 1.25), 14
    c = s.node((0, 2.5), 0.4, 2.0)
    s.c, s.hull = c, []
    s.drive[c] = ((0.8, 0.4), (rng.uniform(0.3, 0.38), rng.uniform(0.6, 0.75)), (0, 0))
    mode, phase = int(rng.integers(2, 4)), rng.uniform(0, 6.28)
    for i in range(n):
        a = np.pi / 2 + 2 * np.pi * i / n
        q = s.node(s.pts[c] + 2.25 * _unit(a), 0.1, 0.13)
        s.vel[q] = 2.6 * np.cos(mode * a + phase) * _unit(a)
        s.hull.append(q)
        s.edge(c, q, 55 * k, "hide")
    for i, q in enumerate(s.hull):
        s.edge(q, s.hull[(i + 1) % n], 200 * k, "hull")
        s.edge(q, s.hull[(i + 2) % n], 110 * k, "hide")
    s.basket = B = [
        s.node(p, 0.1, 0.3) for p in ((-0.9, -1.9), (0.9, -1.9), (0.7, -3.0), (-0.7, -3.0))
    ]
    for i, j in ((0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)):
        s.edge(B[i], B[j], 700, "hide")
    for q, b in ((s.hull[5], B[0]), (s.hull[6], B[0]), (s.hull[8], B[1]), (s.hull[9], B[1])):
        s.edge(q, b, 45 * k, "string")
    swing = rng.uniform(-1.5, 1.5)
    for b in B:
        s.vel[b] = (swing, 0)
    for q in (s.hull[3], s.hull[4], s.hull[10], s.hull[11], B[2], B[3]):
        s.bob(q, rng, 0.55)
    return s


def stave(rng):
    """Six taut strings ringing in their harmonics, with notes riding on them."""
    s, k, n = Scene(g=1.0, d=0.006, half=5.4), rng.uniform(0.85, 1.2), 15
    s.slack = {"wire": 0.93}  # the wires are stretched from the start
    c = s.node((0, 0), 0.4, 2.0)
    s.drive[c] = ((0.5, 0.25), (rng.uniform(0.4, 0.5), rng.uniform(0.7, 0.85)), (0, 0))
    s.wires = []
    for j, y in enumerate((3.7, 2.8, 1.9, -1.8, -2.7, -3.6)):
        u = np.linspace(0, 1, n)
        L = [s.node((-4.9 + 9.8 * v, y), 0.1, 0.09) for v in u]
        amp, mode = rng.uniform(2.0, 3.2) * rng.choice((-1, 1)), j % 4 + 1
        for a, b in zip(L, L[1:]):
            s.edge(a, b, 330 * k, "wire")
        for q, v in zip(L, u):
            s.vel[q] = (0, amp * np.sin(mode * np.pi * v))
        for q in (L[0], L[-1]):
            s.drive[q] = ((0.05, 0.12), (0.5, rng.uniform(0.8, 1.3)), (0, j))
        s.wires.append(L)
    for q in (s.wires[2][5], s.wires[2][9], s.wires[3][5], s.wires[3][9]):
        s.edge(q, c, 14, "string")
    for j, i in ((2, 2), (2, 12), (3, 3), (4, 8), (5, 5), (5, 11)):
        s.bob(s.wires[j][i], rng, 0.42)
    return s


# --------------------------------------------------------------------------- #
# Motion: holiday scenes                                                      #
# --------------------------------------------------------------------------- #


def tree(rng):
    """A Christmas tree built as a mobile of four swinging tiers."""
    s, k = Scene(half=6.4, cy=-0.45), 0.45 * rng.uniform(0.9, 1.35)
    apex, prev = np.array([0, 4.6]), None
    for w, h, n in ((1.05, 1.0, 2), (1.6, 1.2, 2), (2.2, 1.4, 4), (2.8, 1.5, 4)):
        idx = {
            (i, j): s.node(
                apex + [w * (2 * j - i) / n, -h * i / n],
                0.2 if i == n else 0.36 if prev is None and i == 0 else 0.17,
            )
            for i in range(n + 1)
            for j in range(i + 1)
        }
        for (i, j), a in idx.items():
            for b in ((i, j + 1), (i + 1, j), (i + 1, j + 1)):
                if b in idx:
                    s.edge(a, idx[b], 700 * k)
        if prev is None:
            s.drive[idx[0, 0]] = (
                (0.5, 0.2),
                (rng.uniform(0.55, 0.68), rng.uniform(0.8, 1.0)),
                (0, 0),
            )
        else:
            s.edge(prev, idx[0, 0], 1600, "rod")
        for q in (0, n):
            s.pendulum(idx[n, q], rng.uniform(0.38, 0.55), rng.uniform(-1, 1), (0.17, 0.25))
        prev, base = idx[n, n // 2], apex + [0, -h]
        apex = base + [0, -0.28]
    s.edge(prev, s.node(base + [0, -0.45], 0.42), 1600, "rod")
    swing = rng.choice((-1, 1)) * rng.uniform(0.55, 0.8)
    for n, p in enumerate(s.pts):
        s.vel[n] = (swing * (4.6 - p[1]), 0)
    return s


def garland(rng):
    """Three elastic garlands with ornaments on double pendulums."""
    s, n = Scene(half=5.5, cy=-0.35), 18
    k = GARLAND_K * rng.uniform(0.9, 1.25)
    for r, (y, sag) in enumerate(((4.0, 1.0), (1.7, 1.1), (-0.6, 1.0))):
        u = np.linspace(-1, 1, n + 1)
        ids = [
            s.node((4.7 * v, y - sag * (1 - v * v)), 0.13 if abs(v) < 1 else 0.22, 0.07) for v in u
        ]
        for a, b in zip(ids, ids[1:]):
            s.edge(a, b, 330 * k)
        for end, phase in ((0, 0), (-1, np.pi)):
            f = rng.uniform(0.6, 1.0)
            s.drive[ids[end]] = ((0.15, 0.55), (f, f), (0, phase))
        for i in ((3, 7, 11, 15) if r % 2 == 0 else (2, 6, 9, 12, 16)):
            s.pendulum(
                ids[i],
                rng.uniform(0.4, 0.6),
                rng.uniform(-1.6, 1.6),
                (0.16, rng.uniform(0.25, 0.34)),
                rng.uniform(-4, 4),
            )
    return s


def sleigh(rng):
    """Three galloping deer and a sleigh; every leg is a double pendulum."""
    s, f = Scene(d=0.03, half=5.4, cy=0.2), rng.uniform(0.45, 0.55)

    def add(origin, spec):
        return {k: s.node(np.array(origin) + v[:2], *v[2:]) for k, v in spec.items()}

    def tie(ids, pairs, kappa=420, look="coil"):
        for pair in pairs.split():
            a, b = pair.split("-")
            s.edge(ids[a], ids[b], kappa, look)

    def gallop(*ids):  # a wave travelling along the team
        for n in ids:
            lag = -0.55 * s.pts[n][0]
            s.drive[n] = ((0.1, 0.5), (f, f), (lag, lag))

    s.deer = []
    for m, x in enumerate((-0.55, 1.6, 3.75)):
        d = add(
            (x, 1.1),
            dict(
                D=(0, 0.3, 0.2),
                R=(-0.5, 0.24, 0.2),
                C=(0.42, 0.26, 0.2),
                a=(-0.52, -0.14, 0.16),
                b=(-0.2, -0.17, 0.17),
                c=(0.16, -0.17, 0.17),
                e=(0.44, -0.12, 0.16),
                N=(0.66, 0.68, 0.16, 0.05),
                H=(0.98, 0.92, 0.19, 0.05),
                O=(1.25, 0.8, 0.1, 0.025),
                A=(0.62, 1.5, 0.1, 0.025),
                B=(1.08, 1.55, 0.1, 0.025),
                T=(-0.8, 0.4, 0.1, 0.025),
            ),
        )
        tie(d, "R-D D-C R-a a-b b-c c-e C-e R-b D-b D-c C-c T-R T-a T-D")
        tie(d, "C-N D-N N-H C-H D-H H-O N-O", 3000)
        tie(d, "H-A H-B N-A N-B A-B", 1200)
        gallop(d["R"], d["C"])
        for q in "abce":
            s.pendulum(d[q], 0.36, rng.uniform(-1.2, 1.2), (0.09, 0.11), rng.uniform(-6, 6))
        s.deer.append(d)
    s.sled = q = add(
        (-3.0, 0.9),
        dict(
            P=(0, 0.42, 0.2),
            u=(-0.95, 0.75, 0.22),
            v=(-0.5, 0.4, 0.2),
            w=(0.5, 0.36, 0.2),
            y=(0.95, 0.6, 0.2),
            z=(1.15, 0.95, 0.16),
            f=(-0.85, 0, 0.2),
            g=(-0.3, -0.08, 0.2),
            h=(0.3, -0.08, 0.2),
            i=(0.8, 0.08, 0.2),
            j=(-0.95, -0.5, 0.1),
            k=(-0.2, -0.52, 0.1),
            l=(0.55, -0.5, 0.1),
            m=(1.2, -0.28, 0.1),
            s=(-0.12, 0.88, 0.3, 0.1),
            t=(-0.05, 1.3, 0.2, 0.05),
            o=(-0.12, 1.66, 0.2, 0.03),
        ),
    )
    tie(
        q,
        "u-v v-P P-w w-y y-z u-f v-f v-g P-g P-h w-h w-i y-i f-g g-h h-i z-w u-P z-i v-s P-s w-s s-t v-t w-t t-o "
        "s-o w-o v-o f-j g-j g-k h-k h-l i-l i-m y-m j-k k-l l-m",
    )
    gallop(q["v"], q["w"])
    for a, b in (
        (q["y"], s.deer[0]["R"]),
        (s.deer[0]["C"], s.deer[1]["R"]),
        (s.deer[1]["C"], s.deer[2]["R"]),
    ):
        s.edge(a, b, 6, "rein")
    s.pendulum(q["u"], 0.5, rng.uniform(-1.6, -0.6), (0.24, 0.2, 0.27), -2)
    s.pendulum(q["f"], 0.45, rng.uniform(-1.2, -0.3), (0.2, 0.25), 3)
    return s


def dance(rng):
    """A ring of heads on springs, spinning around a big one."""
    s, k, n, R = Scene(d=0.01, half=5.0), 2.3 * rng.uniform(0.85, 1.2), 8, 2.55
    spin = rng.choice((-1, 1)) * rng.uniform(1.3, 1.6)
    c = s.node((0, 0), 0.4)
    s.drive[c] = ((0.3, 0.3), (rng.uniform(0.45, 0.55), rng.uniform(0.65, 0.75)), (0, 0))
    ring = [s.node(R * _unit(np.pi / 2 + 2 * np.pi * i / n), 0.3, 0.4) for i in range(n)]
    for i, q in enumerate(ring):
        s.edge(c, q, 42 * k, "spoke")
        s.edge(q, ring[(i + 1) % n], 60 * k, "web")
        s.pendulum(q, rng.uniform(0.5, 0.62), rng.uniform(-1.5, 1.5), (0.16, 0.24))
        p = s.pts[q]
        s.vel[q] = spin * np.array([-p[1], p[0]]) + 1.8 * (-1) ** i / R * p
    s.rep = {"range": 0.3, "stiffness": 200.0}
    return s


def puppet(rng):
    """A marionette with an accordion: the head is on springs, limbs are double pendulums."""
    s, f = Scene(d=0.03, half=5.0, cy=0.6), rng.uniform(0.5, 0.6)
    s.names = q = {
        k: s.node((x, y), 0.2, m)
        for k, x, y, m in (
            ("TL", -1.5, 4.7, 1),
            ("TR", 1.5, 4.7, 1),
            ("SL", -0.95, 1.1, 0.3),
            ("SR", 0.95, 1.1, 0.3),
            ("HL", -0.6, -0.75, 0.35),
            ("HR", 0.6, -0.75, 0.35),
            ("M", 0, 0.2, 0.3),
            ("H", 0, 2.35, 0.55),
        )
    }
    s.drive[q["TL"]] = ((0.45, 0.5), (f, f * 1.31), (0, 0))
    s.drive[q["TR"]] = ((0.45, 0.5), (f, f * 1.31), (0, np.pi))
    for pairs, kappa, look in (
        ("TL-SL TR-SR", 48, "string"),
        ("SL-SR SL-HL SR-HR HL-HR SL-M SR-M HL-M HR-M", 260, "body"),
        ("H-SL H-SR", 75, "neck"),
        ("H-M", 45, "neck"),
    ):
        for pair in pairs.split():
            a, b = pair.split("-")
            s.edge(q[a], q[b], kappa, look)
    s.pendulum(q["SL"], 0.82, rng.uniform(-0.9, -0.6), (0.16, 0.2))
    s.pendulum(q["SR"], 0.82, rng.uniform(0.6, 0.9), (0.16, 0.2))
    s.pendulum(q["HL"], 0.85, rng.uniform(-1.2, -0.6), (0.22, 0.3), -3)
    s.pendulum(q["HR"], 0.85, rng.uniform(0.6, 1.2), (0.22, 0.3), 3)
    s.tip = [(q["SL"], q["SR"], 26, 1.35)]
    return s


GARLAND_K = 0.5
# --------------------------------------------------------------------------- #
# Motion: single-day festivals                                                #
# --------------------------------------------------------------------------- #


def _heart(n, R):
    t = 2 * np.pi * np.arange(n) / n
    y = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
    return R / 16 * np.column_stack([16 * np.sin(t) ** 3, y + 2])


def _oval(n, a, b, egg=0.0):
    t = np.pi / 2 - 2 * np.pi * np.arange(n) / n
    return np.column_stack([a * np.cos(t) * (1 - egg * np.sin(t)), b * np.sin(t)])


def _skin(s, hub, P, k, amp, rng):
    """An elastic outline P (relative to its hub) with tension, bending and spokes."""
    n, mode, phase = len(P), int(rng.integers(2, 4)), rng.uniform(0, 6.28)
    L = [s.node(s.pts[hub] + q, 0.1, 0.11) for q in P]
    for i, q in enumerate(P):
        s.edge(L[i], L[(i + 1) % n], 240 * k, "loop")
        s.edge(L[i], L[(i + 2) % n], 120 * k, "hide")
        s.edge(L[i], L[(i + 3) % n], 90 * k, "hide")
        if i < n // 2:  # chords keep the figure recognisable
            s.edge(L[i], L[n - i if i else n // 2], 60 * k, "hide")
        s.edge(hub, L[i], 48 * k, "hide")
        a = np.arctan2(q[1], q[0])
        s.vel[L[i]] = amp * np.cos(mode * a + phase) * _unit(a)
    return L


def _family(rng, main, side, places, g=4.0, half=5.5, bobs=(0.42, 0.58), y=0.3):
    """A driven elastic body with smaller ones hanging beside it."""
    s, k = Scene(g=g, d=0.015, half=half), rng.uniform(0.85, 1.25)
    c = s.node((0, y), 0.4, 2.0)
    s.drive[c] = ((0.45, 0.35), (rng.uniform(0.4, 0.5), rng.uniform(0.65, 0.8)), (0, 0))
    s.hubs, s.skins = [c], [_skin(s, c, main, k, 2.4, rng)]
    for j, (x, h) in enumerate(places):
        hub = s.node((x, h), 0.3, 0.6)
        s.vel[hub] = rng.uniform(-1.2, 1.2, 2)
        L = _skin(s, hub, side, 0.8 * k, 1.8, rng)
        a = s.node((1.08 * x, half - 0.4), 0.15)
        s.drive[a] = ((0.3, 0.2), (0.55 + 0.1 * j, rng.uniform(0.8, 1.0)), (j, 0))
        s.edge(a, max(L, key=lambda q: s.pts[q][1]), 40, "string")
        near = lambda q: np.hypot(*(s.pts[q] - s.pts[hub]))
        s.edge(min(s.skins[0], key=near), min(L, key=lambda q: abs(s.pts[q][0])), 26, "string")
        s.bob(min(L, key=lambda q: s.pts[q][1]), rng, 0.5)
        s.hubs.append(hub)
        s.skins.append(L)
    for u in bobs:
        s.bob(s.skins[0][int(u * len(main))], rng, 0.55)
    return s


def valentine(rng):
    """A big beating heart and two small ones."""
    return _family(rng, _heart(24, 2.6), _heart(12, 1.05), ((-3.9, -1.7), (3.9, -1.7)))


def pysanka(rng):
    """A painted Easter egg that wobbles, with two small ones."""
    side = _oval(12, 0.85, 1.1, 0.14)
    return _family(rng, _oval(24, 2.2, 2.9, 0.14), side, ((-3.7, -1.6), (3.7, -1.6)))


def pumpkin(rng):
    """A soft jack-o'-lantern between two ghosts."""
    side = _oval(12, 0.85, 1.15, -0.1)
    return _family(rng, _oval(22, 2.75, 2.2), side, ((-4.0, 0.9), (4.0, 0.9)), y=-0.4, half=5.9)


def cosmos(rng):
    """A rocket tethered to three elastic planets."""
    s, k = Scene(g=1.0, d=0.015, half=6.0), rng.uniform(0.85, 1.25)
    c = s.node((0, 0), 0.4, 2.0)
    s.drive[c] = ((0.65, 0.55), (rng.uniform(0.3, 0.4), rng.uniform(0.5, 0.65)), (0, 0))
    s.nose, s.tail = s.node((0.5, 1.6), 0.1, 0.4), s.node((-0.5, -1.6), 0.1, 0.4)
    for a, b, q in ((s.nose, c, 500), (s.tail, c, 500), (s.nose, s.tail, 500)):
        s.edge(a, b, q, "hide")
    s.hubs, s.skins = [], []
    for j, (x, y, r) in enumerate(((-3.4, 2.7, 1.25), (3.2, 1.3, 1.0), (-1.9, -3.3, 1.05))):
        hub = s.node((x, y), 0.3, 0.8)
        s.vel[hub] = 1.3 * np.array([-y, x]) / np.hypot(x, y) * rng.uniform(0.7, 1.2)
        L = _skin(s, hub, _oval(12, r, r), 0.8 * k, 2.0, rng)
        s.edge(hub, s.node((1.3 * x, 1.3 * y), 0.1), 22, "hide")  # keeps it in its orbit
        s.drive[len(s.pts) - 1] = ((0.3, 0.3), (0.4, 0.6), (j, 0))
        end = s.nose if y > 0 else s.tail
        s.edge(min(L, key=lambda q: np.hypot(*(s.pts[q] - s.pts[end]))), end, 14, "string")
        for u in (3, 8):
            s.bob(L[u], rng, 0.5)
        s.hubs.append(hub)
        s.skins.append(L)
    return s


def pi_day(rng):
    """The letter pi as an elastic truss, with a pie on springs between its legs."""
    s, k = Scene(g=4.0, d=0.015, half=5.4), rng.uniform(0.85, 1.25)
    X = np.linspace(-3.4, 3.4, 11)
    top, low = [s.node((x, 3.0), 0.1, 0.12) for x in X], [s.node((x, 2.0), 0.1, 0.12) for x in X]

    def truss(A, B):
        for i, (a, b) in enumerate(zip(A, B)):
            if i:
                s.edge(A[i - 1], a, 330 * k, "rim")
                s.edge(B[i - 1], b, 330 * k, "rim")
                s.edge(A[i - 1], b, 130 * k, "hide")
                s.edge(B[i - 1], a, 130 * k, "hide")
            s.edge(a, b, 200 * k, "rung")

    truss(top, low)
    phase = rng.uniform(0, 6.28)
    for a, x in zip(top + low, np.tile(X, 2)):
        s.vel[a] = (0, 1.8 * np.sin(1.3 * x + phase))
    s.bar, s.legs = (top, low), []
    for i, bend in ((2, -0.05), (7, 0.05)):
        A, B, kick = [low[i]], [low[i + 1]], rng.uniform(1.5, 2.6) * rng.choice((-1, 1))
        for q in range(1, 7):
            y, dx = 2.0 - 0.8 * q, bend * q * q * 0.6
            for side, x in ((A, X[i]), (B, X[i + 1])):
                side.append(s.node((x + dx, y), 0.1, 0.12))
                s.vel[side[-1]] = (kick * q / 6, 0)
        truss(A, B)
        s.legs.append((A, B))
        foot = s.node((1.35 * (X[i] + 0.34), -4.6), 0.1)  # hidden, keeps the legs apart
        s.drive[foot] = ((0.6, 0.1), (rng.uniform(0.5, 0.7), 0.8), (i, 0))
        s.edge(foot, A[-1], 26, "hide")
        s.edge(foot, B[-1], 26, "hide")
    for j, x in enumerate((-2.7, 2.7)):
        a = s.node((x, 5.0), 0.15)
        s.drive[a] = ((0.45, 0.25), (rng.uniform(0.45, 0.6), rng.uniform(0.8, 1.0)), (j, 0))
        s.edge(a, top[1 if j == 0 else 9], 90, "string")
        s.edge(a, top[3 if j == 0 else 7], 90, "string")
    s.pie = s.node((0, -0.2), 0.3, 0.9)
    s.vel[s.pie] = rng.uniform(-1.5, 1.5, 2)
    for q in (low[4], low[6], s.legs[0][1][4], s.legs[1][0][4]):
        s.edge(s.pie, q, 24, "string")
    for q in (low[0], low[10], s.legs[0][0][6], s.legs[1][1][6]):
        s.bob(q, rng, 0.55)
    return s


def shamrock(rng):
    """Three heart-shaped leaves around a face, on a springy stem."""
    s, k = Scene(g=3.0, d=0.012, half=5.5), rng.uniform(0.85, 1.25)
    c = s.node((0, 0.5), 0.4, 2.0)
    s.drive[c] = ((0.4, 0.3), (rng.uniform(0.42, 0.5), rng.uniform(0.65, 0.8)), (0, 0))
    s.hubs, s.skins = [], []
    for a in np.pi / 2 + 2 * np.pi / 3 * np.arange(3):
        turn = a - np.pi / 2
        R = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
        hub = s.node(s.pts[c] + 2.2 * _unit(a), 0.3, 0.5)
        L = _skin(s, hub, _heart(16, 1.55) @ R.T, k, 1.8, rng)
        s.vel[hub] = rng.uniform(-2, 2) * _unit(a + np.pi / 2)
        for q in (7, 8, 9):
            s.edge(c, L[q], 180 * k, "hide")
        s.edge(c, hub, 60 * k, "hide")
        s.edge(hub, s.node(s.pts[c] + 3.0 * _unit(a), 0.1), 45, "hide")  # holds the leaf in place
        s.drive[len(s.pts) - 1] = ((0.35, 0.35), (0.5, rng.uniform(0.6, 0.8)), (a, 0))
        s.hubs.append(hub)
        s.skins.append(L)
        s.bob(L[3], rng, 0.5)
        s.bob(L[13], rng, 0.5)
    for i in range(3):
        s.edge(s.skins[i][12], s.skins[(i + 1) % 3][4], 30 * k, "string")
    s.stem = [c]
    for i in range(1, 7):
        s.stem.append(s.node((0.12 * np.sin(i), 0.5 - 0.75 * i), 0.1, 0.12))
        s.edge(*s.stem[-2:], 260 * k, "stem")
        if i > 1:
            s.edge(s.stem[-3], s.stem[-1], 90 * k, "hide")
    s.edge(s.stem[-1], s.node((0.8, -5.2), 0.1), 60, "stem")
    s.drive[len(s.pts) - 1] = ((0.5, 0.05), (0.6, 0.6), (0, 0))
    s.vel[s.stem[-1]] = (rng.uniform(2, 4) * rng.choice((-1, 1)), 0)
    return s


def kupala(rng):
    """A wreath of flowers floating round a bonfire, ribbons swinging below."""
    s, k = Scene(g=4.0, d=0.012, half=5.4), rng.uniform(0.85, 1.25)
    c = s.node((0, 0.4), 0.4, 2.0)
    s.drive[c] = ((0.35, 0.3), (rng.uniform(0.42, 0.5), rng.uniform(0.65, 0.8)), (0, 0))
    s.wreath = _skin(s, c, _oval(20, 3.0, 2.9), 0.6 * k, 3.0, rng)
    spin = rng.choice((-1, 1)) * rng.uniform(0.5, 0.9)
    for n in s.wreath:
        d = s.pts[n] - s.pts[c]
        s.vel[n] = s.vel[n] + spin * np.array([-d[1], d[0]])
    for n in s.wreath[1::3]:
        s.pendulum(n, 0.62, rng.uniform(-1.2, 1.2), (0.13, 0.17), rng.uniform(-2, 2))
    return s


def sunflower(rng):
    """A spinning elastic sunflower over a wheat field."""
    s, k, n = Scene(g=3.0, d=0.012, half=5.5), rng.uniform(0.85, 1.25), 14
    c = s.node((0, 1.0), 0.4, 2.0)
    s.drive[c] = ((0.4, 0.3), (rng.uniform(0.42, 0.5), rng.uniform(0.65, 0.8)), (0, 0))
    s.disc = _skin(s, c, _oval(n, 1.45, 1.45), 1.4 * k, 0.6, rng)
    spin, mode = rng.choice((-1, 1)) * rng.uniform(0.6, 0.9), int(rng.integers(2, 5))
    s.tips = []
    for i in range(n):
        a = np.pi / 2 - 2 * np.pi * (i + 0.5) / n
        q = s.node(s.pts[c] + 3.1 * _unit(a), 0.1, 0.12)
        s.edge(q, s.disc[i], 110 * k, "petal")
        s.edge(q, s.disc[(i + 1) % n], 110 * k, "petal")
        s.vel[q] = 2.2 * np.cos(mode * a) * _unit(a)
        s.tips.append(q)
    for i in range(n):
        s.edge(s.tips[i], s.tips[(i + 1) % n], 16 * k, "web")
    for q in s.disc + s.tips:
        d = s.pts[q] - s.pts[c]
        s.vel[q] = s.vel[q] + spin * np.array([-d[1], d[0]])
    for i in (1, 5, 8, 12):
        s.bob(s.tips[i], rng, 0.5)
    return s


def clocks(rng):
    """Huygens' pendulum clocks, feeling each other through an elastic beam."""
    s, k = Scene(g=6.0, d=0.012, half=5.4), rng.uniform(0.85, 1.25)
    c = s.node((0, -0.4), 0.4, 2.0)
    s.drive[c] = ((0.35, 0.3), (rng.uniform(0.42, 0.5), rng.uniform(0.65, 0.8)), (0, 0))
    X = np.linspace(-4.4, 4.4, 12)
    top, low = [s.node((x, 3.9), 0.1, 0.15) for x in X], [s.node((x, 3.2), 0.1, 0.15) for x in X]
    for i in range(12):
        s.edge(top[i], low[i], 260 * k, "rung")
        s.vel[top[i]] = s.vel[low[i]] = (0, 1.4 * np.sin(1.1 * X[i] + rng.uniform(0, 0.3)))
        if i:
            for a, b, q in ((top, top, 420), (low, low, 420), (top, low, 160), (low, top, 160)):
                s.edge(a[i - 1], b[i], q * k, "hide")
    s.beam = (top, low)
    for j, i in enumerate((1, 10)):
        a = s.node((X[i], 5.1), 0.15)
        s.drive[a] = ((0.35, 0.15), (rng.uniform(0.5, 0.6), rng.uniform(0.8, 1.0)), (j, 0))
        s.edge(a, top[i - 1], 110, "string")
        s.edge(a, top[i + 1], 110, "string")
    s.cases = []
    for i, j in ((1, 2), (9, 10)):
        x = (X[i] + X[j]) / 2
        up = s.node((x, 1.6), 0.3, 0.7)
        down = s.node((0.94 * x, -1.7), 0.3, 0.5)
        s.edge(low[i], up, 70 * k, "string")
        s.edge(low[j], up, 70 * k, "string")
        s.edge(up, down, 40 * k, "string")
        s.edge(up, c, 9, "string")
        s.edge(down, c, 9, "string")
        for n, l in ((up, 0.85), (down, 0.8)):
            s.vel[n] = rng.uniform(-1.5, 1.5, 2)
            s.pendulum(n, l, rng.uniform(0.5, 1.1) * rng.choice((-1, 1)), (0.12, 0.26))
            s.cases.append(n)
    return s


def coils(rng):
    """Hooke's law: weights bouncing on long springs of different stiffness."""
    s, k = Scene(g=6.0, d=0.012, half=5.6), rng.uniform(0.85, 1.25)
    s.slack = {"coil": 0.8}  # already stretched by the weights
    c = s.node((0, -0.9), 0.4, 2.0)
    s.drive[c] = ((0.35, 0.35), (rng.uniform(0.42, 0.5), rng.uniform(0.65, 0.8)), (0, 0))
    s.weights = []
    for j, (x, y) in enumerate(
        ((-4.3, -2.1), (-2.7, 0.0), (-1.0, 1.9), (1.0, 1.7), (2.7, 0.2), (4.3, -1.9))
    ):
        a = s.node((x, 4.8), 0.15)
        s.drive[a] = ((0.15, 0.3), (0.5, rng.uniform(0.7, 1.1)), (j, 0.7 * j))
        n, kick = 5, rng.uniform(1.8, 3.4) * rng.choice((-1, 1))
        for i in range(1, n + 1):
            u = i / n
            b = s.node((x, 4.8 + (y - 4.8) * u), 0.1, 0.05 if i < n else 0.35 + 0.1 * (j % 3))
            s.edge(a, b, (150 + 45 * (j % 3)) * k, "coil")
            s.vel[b] = (0.5 * kick * np.sin(np.pi * u), kick * u)
            a = b
        s.weights.append(a)
        s.bob(a, rng, 0.45)
    for a, b in zip(s.weights, s.weights[1:]):
        s.edge(a, b, 7, "web")
    for i in (1, 4):
        s.edge(s.weights[i], c, 12, "string")
    return s


def apples(rng):
    """An elastic apple tree; the apples dance on springs over the hero's head."""
    s, k = Scene(g=8.0, d=0.02, half=5.6), rng.uniform(0.85, 1.25)
    s.slack = {"string": 0.75}
    c = s.node((0, -2.1), 0.4, 2.0)
    s.drive[c] = ((0.3, 0.2), (rng.uniform(0.42, 0.5), rng.uniform(0.65, 0.8)), (0, 0))
    s.crown_hub = h = s.node((0, 2.7), 0.4, 2.0)
    s.drive[h] = ((0.45, 0.25), (rng.uniform(0.35, 0.45), rng.uniform(0.6, 0.75)), (1, 0))
    n = 26
    a = np.pi / 2 - 2 * np.pi * np.arange(n) / n
    r = 1 + 0.08 * np.cos(6 * a)
    s.crown = _skin(s, h, np.column_stack([4.1 * r * np.cos(a), 1.75 * r * np.sin(a)]), k, 2.2, rng)
    s.apples = []
    for i, drop in ((8, 1.1), (9, 2.3), (11, 1.0), (13, 1.0), (15, 0.9), (17, 2.5), (18, 1.2)):
        p = s.pts[s.crown[i]]
        q = s.node((p[0], p[1] - drop), 0.3, 0.3)
        s.edge(s.crown[i], q, 26 * k, "string")
        s.vel[q] = rng.uniform(-1.6, 1.6, 2)
        s.apples.append(q)
    for i in (0, 1, 5, 6):
        s.bob(s.apples[i], rng, 0.45)
    for i, j in ((0, 1), (5, 6)):
        s.edge(s.apples[i], s.apples[j], 10, "web")
    return s


# --------------------------------------------------------------------------- #
# Motion: philosophers with a style of their own (see styles.py)              #
# --------------------------------------------------------------------------- #


def _box(s, hub, w, h, k, m=0.12):
    """A braced rectangle around a hub; its corners start at the bottom left."""
    B = [s.node(s.pts[hub] + q, 0.1, m) for q in ((-w, -h), (w, -h), (w, h), (-w, h))]
    for i, j in ((0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)):
        s.edge(B[i], B[j], 210 * k, "hide")
    for q in B:
        s.edge(hub, q, 90 * k, "hide")
    return B


def television(rng):
    """Television sets on springs, every one showing the same man."""
    s, k = Scene(g=4.0, d=0.012, half=5.4), rng.uniform(0.85, 1.25)
    c = s.node((0, 0), 0.4, 2.0)
    s.drive[c] = ((0.4, 0.35), (rng.uniform(0.42, 0.5), rng.uniform(0.65, 0.8)), (0, 0))
    s.sets = [(c, _box(s, c, 1.55, 1.3, 1.6 * k))]
    for j, (x, y) in enumerate(((-3.4, 2.7), (3.4, 2.7), (3.3, -2.8), (-3.3, -2.8))):
        hub = s.node((x, y), 0.3, 0.5)
        B = _box(s, hub, 1.0, 0.85, k)
        for q in B:
            s.vel[q] = rng.uniform(-1.8, 1.8, 2)
        if y > 0:
            a = s.node((x, 5.1), 0.15)
            s.drive[a] = ((0.35, 0.2), (0.55 + 0.1 * j, rng.uniform(0.8, 1.0)), (j, 0))
            s.edge(a, B[2], 60, "string")
            s.edge(a, B[3], 60, "string")
        near = min(B, key=lambda q: np.hypot(*s.pts[q]))
        s.edge(near, s.sets[0][1][[3, 2, 1, 0][j]], 34, "string")
        s.sets.append((hub, B))
    for i, j in ((1, 4), (2, 3)):
        s.edge(s.sets[i][1][0], s.sets[j][1][3], 34, "string")
        s.edge(s.sets[i][1][1], s.sets[j][1][2], 34, "string")
    for i in (3, 4):
        for q in s.sets[i][1][:2]:
            s.bob(q, rng, 0.5)
    return s


def panopticon(rng):
    """A ring of elastic cells around a watchtower."""
    s, k, n = Scene(g=1.5, d=0.01, half=5.7), rng.uniform(0.85, 1.25), 9
    c = s.node((0, 0), 0.4, 2.0)
    s.drive[c] = ((0.25, 0.25), (rng.uniform(0.42, 0.5), rng.uniform(0.65, 0.8)), (0, 0))
    spin, mode = rng.choice((-1, 1)) * rng.uniform(0.35, 0.6), int(rng.integers(2, 4))
    s.cells = []
    for i in range(n):
        a = np.pi / 2 + 2 * np.pi * i / n
        q = s.node(3.75 * _unit(a), 0.3, 0.35)
        s.vel[q] = 3.75 * spin * _unit(a + np.pi / 2) + 2.4 * np.cos(mode * a) * _unit(a)
        s.cells.append(q)
        s.edge(q, c, 13 * k, "spoke")
    for i in range(n):
        s.edge(s.cells[i], s.cells[(i + 1) % n], 75 * k, "wall")
        s.edge(s.cells[i], s.cells[(i + 2) % n], 14 * k, "hide")
    for q in s.cells[::2]:
        s.bob(q, rng, 0.5)
    return s


def collage(rng):
    """Anything goes: random things joined by random springs."""
    s = Scene(g=4.0, d=0.015, half=5.4)
    c = s.node((0, 0), 0.4, 2.0)
    s.drive[c] = ((0.5, 0.4), (rng.uniform(0.42, 0.5), rng.uniform(0.65, 0.8)), (0, 0))
    s.bits = []
    while len(s.bits) < 12:
        p = rng.uniform(-4.3, 4.3, 2)
        if all(np.hypot(*(p - s.pts[q])) > (2.3 if q == c else 1.5) for q in [c, *s.bits]):
            s.bits.append(s.node(p, 0.3, rng.uniform(0.15, 0.5)))
            s.vel[s.bits[-1]] = rng.uniform(-2.5, 2.5, 2)
    joined = set()
    for q in s.bits:
        for o in sorted([c, *s.bits], key=lambda o: np.hypot(*(s.pts[q] - s.pts[o])))[1:4]:
            if (o, q) not in joined:
                joined.add((q, o))
                s.edge(q, o, rng.uniform(15, 90), "string")
        s.edge(q, s.node(1.02 * s.pts[q], 0.1), 7, "hide")  # so that nothing leaves the page
        s.drive[len(s.pts) - 1] = ((0.3, 0.3), (0.5, 0.7), tuple(rng.uniform(0, 6, 2)))
    for q in s.bits[:5]:
        s.bob(q, rng, 0.5)
    return s


_DUCKRABBIT = [
    *((0.2, 1.5), (1.1, 1.45), (1.9, 0.95), (2.3, 0.2), (2.1, -0.4), (1.8, -1.0), (1.4, -1.7)),
    *((1.3, -2.6), (0.4, -2.8), (-0.5, -2.6), (-0.5, -1.7), (-0.9, -1.0), (-1.7, -0.75)),
    *((-2.7, -0.75), (-3.5, -0.5), (-2.7, -0.05), (-1.7, 0.1), (-2.6, 0.4), (-3.5, 0.95)),
    *((-2.8, 1.3), (-1.7, 1.2), (-0.7, 1.3)),
]


def duckrabbit(rng):
    """An elastic duck that is also a rabbit."""
    s, k = Scene(g=4.0, d=0.015, half=5.4), rng.uniform(0.85, 1.25)
    c = s.node((2.7, -3.0), 0.4, 2.0)
    s.drive[c] = ((0.3, 0.2), (rng.uniform(0.42, 0.5), rng.uniform(0.65, 0.8)), (0, 0))
    s.hub = s.node((-0.4, 1.0), 0.4, 2.0)
    s.drive[s.hub] = ((0.45, 0.35), (rng.uniform(0.35, 0.45), rng.uniform(0.6, 0.75)), (1, 0))
    s.skin = L = _skin(s, s.hub, np.array(_DUCKRABBIT), 1.3 * k, 1.8, rng)
    for j, (i, x) in enumerate(((21, -1.6), (2, 1.8))):
        a = s.node((x, 5.0), 0.15)
        s.drive[a] = ((0.3, 0.15), (0.55 + 0.1 * j, 0.9), (j, 0))
        s.edge(a, L[i], 45, "string")
    s.edge(L[6], c, 26, "string")
    for i in (14, 18, 9, 4):
        s.bob(L[i], rng, 0.55)
    return s


def ladder(rng):
    """The ladder of the Tractatus: climbed, and then thrown away."""
    s, k = Scene(g=5.0, d=0.012, half=5.4), rng.uniform(0.85, 1.25)
    c = s.node((0, 3.1), 0.4, 2.0)
    s.drive[c] = ((0.7, 0.2), (rng.uniform(0.3, 0.38), rng.uniform(0.65, 0.8)), (0, 0))
    s.rails, kick = ([], []), rng.uniform(1.5, 3.0) * rng.choice((-1, 1))
    for i in range(8):
        for side, rail in zip((-1, 1), s.rails):
            rail.append(s.node((side * (0.8 + 0.03 * i), 1.6 - 0.85 * i), 0.1, 0.14))
            s.vel[rail[-1]] = (kick * i / 7 * np.cos(0.5 * i), 0)
        for rail in s.rails:
            if i:
                s.edge(rail[-2], rail[-1], 380 * k, "rail")
        s.edge(s.rails[0][-1], s.rails[1][-1], 260 * k, "rung")
        if i:
            s.edge(s.rails[0][-2], s.rails[1][-1], 90 * k, "hide")
            s.edge(s.rails[1][-2], s.rails[0][-1], 90 * k, "hide")
    for rail in s.rails:
        s.edge(c, rail[0], 150, "string")
    for rail, i in ((0, 2), (1, 3), (0, 5), (1, 7)):
        s.bob(s.rails[rail][i], rng, 0.7)
    return s


# --------------------------------------------------------------------------- #
# Motion: New Year, April Fools' Day, Vyshyvanka Day, St Nicholas             #
# --------------------------------------------------------------------------- #


def new_year(rng):
    """A clock a few seconds before midnight, and two glasses."""
    glass = [(-0.85, 1.5), (0, 1.45), (0.85, 1.5), (0.8, 0.6), (0.4, -0.2), (0.3, -0.9)]
    glass += [(0.75, -1.35), (0, -1.4), (-0.75, -1.35), (-0.3, -0.9), (-0.4, -0.2), (-0.8, 0.6)]
    places = ((-4.1, -1.9), (4.1, -1.9))
    return _family(rng, _oval(24, 2.5, 2.5), np.array(glass), places, half=6.0)


def april_fish(rng):
    """The April fish with two smaller ones hooked to it."""
    t = np.pi / 2 - 2 * np.pi * np.arange(24) / 24
    big = np.column_stack([3.0 * np.cos(t), 1.75 * np.sin(t)])
    for i, q in ((17, (-3.6, -1.3)), (18, (-2.7, 0)), (19, (-3.6, 1.3))):
        big[i] = q  # the tail
    side = _oval(12, 1.15, 0.7)
    side[8], side[9], side[10] = (-1.4, -0.55), (-1.0, 0), (-1.4, 0.55)
    return _family(rng, big, side, ((-3.4, -2.3), (3.4, -2.2)), half=6.0, y=0.9)


def vyshyvanka(rng):
    """An embroidered shirt blowing on a clothes line, with a head on top."""
    s, k = Scene(g=4.0, d=0.02, half=5.6), rng.uniform(0.85, 1.25)
    c = s.node((0, 3.05), 0.4, 2.0)
    s.drive[c] = ((0.35, 0.2), (rng.uniform(0.42, 0.5), rng.uniform(0.65, 0.8)), (0, 0))
    s.net, phase = {}, rng.uniform(0, 6.28)
    for i in range(-5, 6):
        for j in range(8 if abs(i) <= 2 else 3):
            drop = 0.62 * max(0, abs(i) - 2)
            x, y = 0.88 * i, 2.2 - 0.82 * j - drop
            q = s.net[i, j] = s.node((x, y), 0.1, 0.09)
            s.vel[q] = (1.6 * np.sin(0.8 * y + phase), 1.0 * np.sin(1.2 * x + phase))
    for (i, j), q in s.net.items():
        for di, dj, kap in ((1, 0, 170), (0, 1, 170), (1, 1, 60), (-1, 1, 60)):
            if (i + di, j + dj) in s.net:
                s.edge(q, s.net[i + di, j + dj], kap * k, "cloth" if di * dj == 0 else "hide")
    for i in (-1, 1):
        s.edge(c, s.net[i, 0], 60, "hide")
    for n, i in enumerate((-4, -2, 2, 4)):
        a = s.node((0.88 * i, 4.9 - 0.12 * abs(i)), 0.15)
        s.drive[a] = ((0.25, 0.2), (0.5, rng.uniform(0.7, 0.9)), (0.4 * n, 0.5 * n))
        s.edge(a, s.net[i, 0], 55, "string")
    s.line = [e[0] for e in s.edges[-4:]]
    for q in ((-5, 2), (5, 2), (-2, 7), (0, 7), (2, 7)):
        s.bob(s.net[q], rng, 0.5)
    return s


def mykolai(rng):
    """Saint Nicholas in an elastic robe between two presents."""
    u = np.linspace(-1, 1, 4)[:-1]
    square = (
        [(x, 1) for x in u] + [(1, -x) for x in u] + [(-x, -1) for x in u] + [(-1, x) for x in u]
    )
    robe = _oval(24, 2.3, 2.5, 0.22)
    return _family(
        rng, robe, 0.85 * np.array(square), ((-4.1, -0.6), (4.1, -0.6)), half=5.9, y=-0.6
    )


def pantheon(rng):
    """Léon Foucault's pendulum under an elastic dome."""
    s, k = Scene(g=7.0, d=0.004, half=5.6), rng.uniform(0.85, 1.25)
    c = s.node((0, -2.6), 0.4, 2.0)
    s.drive[c] = ((0.25, 0.2), (rng.uniform(0.42, 0.5), rng.uniform(0.65, 0.8)), (0, 0))
    n = 13
    s.arch = [
        s.node((4.9 * np.cos(a), 2.0 + 2.8 * np.sin(a)), 0.12, 0.25)
        for a in np.linspace(np.pi, 0, n)
    ]
    for i in range(0, n, 2):  # ribs that hold the shape; the arcs between them bounce
        s.drive[s.arch[i]] = ((0.1, 0.14), (0.35, 0.5), (0.4 * i, 0.5 * i))
    for i in range(n - 1):
        s.edge(s.arch[i], s.arch[i + 1], 260 * k, "arch")
        if i < n - 2:
            s.edge(s.arch[i], s.arch[i + 2], 160 * k, "hide")
        s.vel[s.arch[i]] = rng.uniform(-1.3, 1.3, 2)
    a, m = s.arch[n // 2], 5
    speed = rng.uniform(3.0, 3.5) * rng.choice((-1, 1))
    for i in range(1, m + 1):  # the cable, with the brass globe at its end
        b = s.node((0, 4.8 - 3.9 * i / m), 0.1, 0.06 if i < m else 3.0)
        s.edge(a, b, 420 * k, "cable")
        s.vel[b] = (speed * i / m, 0)
        a = b
    s.globe = a
    s.lamps = []
    for i in (1, 3, n - 4, n - 2):
        x, y = s.pts[s.arch[i]]
        b = s.node((x, y - (1.7 if i in (1, n - 2) else 0.9)), 0.2, 0.35)
        s.edge(s.arch[i], b, 40, "string")
        s.vel[b] = rng.uniform(-1.5, 1.5, 2)
        s.bob(b, rng, 0.42)
        s.lamps.append(b)
    return s


def butterfly(rng):
    """The butterfly of the butterfly effect, flapping four elastic wings."""
    s, k = Scene(g=2.5, d=0.015, half=5.8), rng.uniform(0.85, 1.25)
    c = s.node((0, 0.3), 0.4, 2.0)
    s.drive[c] = ((0.4, 0.35), (rng.uniform(0.4, 0.5), rng.uniform(0.8, 1.0)), (0, 0))
    s.wings, flap = [], rng.uniform(0.5, 0.62)
    for x, y, a, b, tilt in ((3.0, 1.9, 2.15, 1.5, 0.55), (2.3, -1.9, 1.6, 1.25, -0.6)):
        for sd in (-1, 1):
            hub = s.node((sd * x, y), 0.3, 1.0)
            s.drive[hub] = ((sd * 0.35, 0.45), (flap, flap), (0, 0.6 if y > 0 else -0.6))
            w = np.pi / 2 - 2 * np.pi * np.arange(16) / 16
            r = 1 + 0.09 * np.cos(3 * w)
            u, v = a * r * np.cos(w), b * r * np.sin(w)
            P = np.column_stack(
                [u * np.cos(tilt) - v * np.sin(tilt), u * np.sin(tilt) + v * np.cos(tilt)]
            )
            P[:, 0] *= sd
            L = _skin(s, hub, P, 1.5 * k, 2.0, rng)
            for i, q in enumerate(L):  # stiffer spokes and veins, or the wings crumple
                s.edge(hub, q, 120 * k, "hide")
                s.edge(q, L[(i + 5) % 16], 70 * k, "hide")
            for q in sorted(L, key=lambda q: np.hypot(*(s.pts[q] - s.pts[c])))[:2]:
                s.edge(c, q, 45, "string")
            s.bob(
                (
                    max(L, key=lambda q: abs(s.pts[q][0]))
                    if y > 0
                    else min(L, key=lambda q: s.pts[q][1])
                ),
                rng,
                0.5,
            )
            s.wings.append((hub, L))
    return s


# --------------------------------------------------------------------------- #
# Motion: Sundays                                                             #
# --------------------------------------------------------------------------- #


def hammock(rng):
    """An elastic hammock between two swaying trees, with somebody asleep in it."""
    s, k, n = Scene(g=5.0, d=0.02, half=5.5), rng.uniform(0.85, 1.25), 13
    X = np.linspace(-3.9, 3.9, n)
    sag = 2.3 * (1 - (X / 3.9) ** 2)
    s.net = [
        [s.node((x, 1.5 - y - 0.75 * row), 0.1, 0.12) for x, y in zip(X, sag)] for row in (0, 1)
    ]
    for row in s.net:
        for i in range(n - 1):
            s.edge(row[i], row[i + 1], 300 * k, "loop")
        for i in range(n - 2):
            s.edge(row[i], row[i + 2], 60 * k, "hide")
    for i in range(n):
        s.edge(s.net[0][i], s.net[1][i], 160 * k, "web")
        if i < n - 1:
            s.edge(s.net[0][i], s.net[1][i + 1], 70 * k, "hide")
            s.edge(s.net[1][i], s.net[0][i + 1], 70 * k, "hide")
    freq = rng.uniform(0.3, 0.38)
    s.posts = []
    for j, x in enumerate((-4.6, 4.6)):
        a = s.node((x, 1.75), 0.2)
        s.drive[a] = ((0.3, 0.22), (freq, 2 * freq), (0, j))
        for row in s.net:
            s.edge(a, row[-j], 260 * k, "string")
        s.posts.append(a)
    s.sleeper = [
        s.node(p, 0.3, m) for p, m in (((-1.75, 0.35), 0.5), ((0, -0.1), 0.6), ((1.75, 0.1), 0.3))
    ]
    for q, places in zip(s.sleeper, ((1, 3, 5), (4, 6, 8), (7, 9, 11))):
        for i in places:
            s.edge(q, s.net[0][i], 90 * k, "hide")
        s.vel[q] = rng.uniform(-1.5, 1.5, 2)
    for a, b in zip(s.sleeper, s.sleeper[1:]):
        s.edge(a, b, 120 * k, "hide")
    for i, v in enumerate(X):
        for row in s.net:
            s.vel[row[i]] = (0, 1.6 * np.sin(np.pi * (v + 3.9) / 3.9))
    for i in (2, 4, 6, 8, 10):
        s.bob(s.net[1][i], rng, 0.5)
    return s


def varenyky(rng):
    """A huge varenyk on springs over a plate, with two small ones."""

    def dumpling(n, a, b):
        t = np.pi / 2 - 2 * np.pi * np.arange(n) / n
        y = np.sin(t)
        return np.column_stack([a * np.cos(t), np.where(y > 0, b * y, 0.4 * b * y) - 0.25 * b])

    places = ((-3.9, 1.7), (3.9, 1.7))
    return _family(rng, dumpling(24, 2.9, 2.3), dumpling(12, 1.2, 1.0), places, y=0.2, half=5.7)


_LAUNDRY = [  # outlines from the top middle, clockwise, mirror-symmetric
    [(0, 0.8), (0.55, 1), (1.2, 0.45), (0.9, 0), (0.6, 0.2), (0.6, -1.2)],
    [(0, 1), (0.6, 1), (0.7, 0), (0.75, -1.3), (0.25, -1.3), (0.12, -0.1)],
    [(0, 0.9), (0.4, 1), (0.6, 0.6), (0.4, 0.1), (0.75, -0.6), (1.05, -1.3)],
]


def laundry(rng):
    """A washing line in the wind: elastic clothes on a springy rope."""
    s, k, n = Scene(g=3.5, d=0.02, half=5.5), rng.uniform(0.85, 1.25), 17
    X = np.linspace(-4.9, 4.9, n)
    s.slack = {"wire": 0.95}
    s.rope = [s.node((x, 3.3 - 0.5 * (1 - (x / 4.9) ** 2)), 0.1, 0.14) for x in X]
    for a, b in zip(s.rope, s.rope[1:]):
        s.edge(a, b, 420 * k, "wire")
    for j, q in enumerate((s.rope[0], s.rope[-1])):
        s.drive[q] = ((0.2, 0.3), (rng.uniform(0.35, 0.45), rng.uniform(0.6, 0.75)), (0, j))
    s.hubs, s.skins = [], []
    wind = rng.uniform(1.6, 2.6) * rng.choice((-1, 1))
    for j, x in enumerate((-3.1, 0, 3.1)):
        right = np.array(_LAUNDRY[j]) * (1.25, 1.35)
        # the lower middle joins the two halves
        low = np.array([[0, right[-1][1] if j != 1 else 0.05]])
        P = np.vstack([right, low, (right[1:] * (-1, 1))[::-1]])
        hub = s.node((x, 0.95), 0.3, 0.35)
        L = _skin(s, hub, P, 0.9 * k, 1.8, rng)
        for q in L:
            s.vel[q] = s.vel[q] + np.array([wind * (3.3 - s.pts[q][1]) / 2.5, 0])
        for q in (L[1], L[-1]):
            near = np.argsort([np.hypot(*(s.pts[m] - s.pts[q])) for m in s.rope])[:2]
            for m in near:
                s.edge(q, s.rope[m], 90 * k, "hide")
            s.edge(q, s.rope[near[0]], 60 * k, "peg")
        for q in (L[4], L[-4]) if j != 1 else (L[3], L[-3]):
            s.bob(q, rng, 0.42)
        s.hubs.append(hub)
        s.skins.append(L)
    return s


def basquiat(rng):
    """An elastic skull between two crowns."""
    half = [(0, 1), (0.35, 0.2), (1, 0.95), (0.95, 0), (0.9, -0.7), (0.45, -0.75), (0, -0.75)]
    crown = np.array(half + [(-x, y) for x, y in half[5:0:-1]])
    skull = _oval(24, 2.3, 2.6, -0.2)
    return _family(rng, skull, crown, ((-4.0, 1.4), (4.0, 1.4)), y=-0.3, half=5.7)


def bosch(rng):
    """An egg on legs between two giant strawberries."""
    side = _oval(12, 0.95, 1.1, -0.22)
    return _family(rng, _oval(24, 2.5, 1.9), side, ((-4.0, 1.0), (4.0, 1.0)), y=0.1, half=5.8)


def kandinsky(rng):
    """Circles, a triangle and a square that pull at each other."""
    s, k = Scene(g=1.0, d=0.012, half=5.5), rng.uniform(0.85, 1.25)

    triangle = _polygon([(0, 1.7), (1.6, -1.1), (-1.6, -1.1)])
    square = _polygon([(-0.9, 0.9), (0.9, 0.9), (0.9, -0.9), (-0.9, -0.9)])
    s.hubs, s.skins = [], []
    for j, (p, P) in enumerate(
        (
            ((-1.7, 1.6), _oval(20, 1.9, 1.9)),
            ((2.3, -1.3), triangle),
            ((-2.6, -2.7), square),
            ((3.1, 3.0), _oval(12, 1.0, 1.0)),
            ((0.1, -3.6), _oval(12, 0.75, 0.75)),
        )
    ):
        hub = s.node(p, 0.3, 0.8)
        if j < 3:
            s.drive[hub] = (
                (0.45, 0.35),
                (rng.uniform(0.3, 0.45), rng.uniform(0.5, 0.65)),
                (j, 2 * j),
            )
        else:
            s.vel[hub] = rng.uniform(-2, 2, 2)
        s.hubs.append(hub)
        s.skins.append(_skin(s, hub, P, 0.8 * k, 2.6, rng))
    for a, b in ((0, 1), (0, 2), (0, 3), (1, 3), (1, 4), (2, 4)):
        near = lambda L, q: min(L, key=lambda m: np.hypot(*(s.pts[m] - s.pts[q])))
        s.edge(near(s.skins[a], s.hubs[b]), near(s.skins[b], s.hubs[a]), 30, "string")
    for L, places in zip(s.skins, ((5, 15), (4, 8), (9,), (3,), ())):
        for i in places:
            s.bob(L[i], rng, 0.55)
    return s


def horndeski(rng):
    """Two spiral arms wound around a star, and three vortices that they drag along."""
    s, k, n = Scene(g=1.0, d=0.008, half=5.6), rng.uniform(0.85, 1.25), 14
    c, spin = s.node((0, 0), 0.4, 2.0), rng.uniform(0.7, 1.0)
    s.drive[c] = ((0.35, 0.3), (rng.uniform(0.4, 0.5), rng.uniform(0.65, 0.75)), (0, 0))
    turn = lambda p: spin * np.array([-p[1], p[0]])
    s.arms = []
    for j in range(2):
        u = np.arange(1, n + 1) / n
        arm = [s.node((0.9 + 2.5 * v) * _unit(np.pi * j - 4.2 * v), 0.1, 0.13) for v in u]
        for a, b in zip([c, *arm], arm):
            s.edge(a, b, 230 * k, "arm")
        for a, b in zip([c, *arm], arm[1:]):
            s.edge(a, b, 90 * k, "hide")
        for i, q in enumerate(arm):
            s.edge(c, q, 26 * k, "hide")
            s.vel[q] = turn(s.pts[q]) + 1.5 * np.sin(1.1 * i + j) * _unit(np.pi * j - 4.2 * u[i])
        for i in (6, 10, 13):
            s.bob(arm[i], rng, 0.5)
        s.arms.append(arm)
    for a, b in zip(*s.arms):
        s.edge(a, b, 14 * k, "hide")
    s.hubs, s.skins = [], []
    for j, (x, y, r) in enumerate(((-4.0, 3.6, 0.95), (4.1, 3.2, 0.8), (3.7, -3.8, 0.9))):
        hub = s.node((x, y), 0.3, 0.7)
        s.drive[hub] = ((0.3, 0.3), (rng.uniform(0.35, 0.5), rng.uniform(0.5, 0.65)), (j, 0))
        L = _skin(s, hub, _oval(12, r, r), 0.7 * k, 2.0, rng)
        near = lambda q: np.hypot(*(s.pts[q] - s.pts[hub]))
        s.edge(
            min(L, key=lambda q: np.hypot(*s.pts[q])),
            min(s.arms[0] + s.arms[1], key=near),
            16,
            "string",
        )
        s.hubs.append(hub)
        s.skins.append(L)
    return s


def _polygon(corners, n=12):
    """n points along the sides of a polygon."""
    c = np.array([*corners, corners[0]], float)
    u = np.arange(n) * len(corners) / n
    i = u.astype(int)
    return c[i] + (u - i)[:, None] * (c[i + 1] - c[i])


def _turned(P, a):
    return P @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])


def malevich(rng):
    """Weightless quadrilaterals: a black square holds the rest on springs."""
    s, k = Scene(g=0.6, d=0.01, half=5.5), rng.uniform(0.85, 1.25)
    box = lambda w, h, a, n=12: _turned(_polygon([(-w, h), (w, h), (w, -h), (-w, -h)], n), a)
    s.hubs, s.skins = [], []
    for j, (p, P) in enumerate(
        (
            ((-0.6, 0.8), box(2.0, 2.0, 0.10, 20)),
            ((3.0, -2.2), box(0.95, 0.95, -0.25)),
            ((3.5, 2.2), box(0.45, 1.5, 0.5)),
            ((-3.6, -2.9), box(1.3, 0.35, 0.45)),
            ((0.3, -3.6), box(1.5, 0.28, -0.2)),
            ((-4.3, 3.3), box(0.5, 0.5, 0.3)),
        )
    ):
        hub = s.node(p, 0.3, 0.8)
        if j < 3:
            s.drive[hub] = ((0.4, 0.35), (rng.uniform(0.3, 0.42), rng.uniform(0.5, 0.62)), (j, j))
        else:
            s.vel[hub] = rng.uniform(-1.6, 1.6, 2)
        s.hubs.append(hub)
        s.skins.append(_skin(s, hub, P, 0.9 * k, 1.9, rng))
    near = lambda L, q: min(L, key=lambda m: np.hypot(*(s.pts[m] - s.pts[q])))
    for a, b in ((0, 1), (0, 2), (0, 3), (0, 5), (1, 4), (3, 4), (1, 2)):
        s.edge(near(s.skins[a], s.hubs[b]), near(s.skins[b], s.hubs[a]), 28, "string")
    for L, i in (
        (s.skins[1], 6),
        (s.skins[2], 0),
        (s.skins[3], 9),
        (s.skins[4], 6),
        (s.skins[0], 10),
    ):
        s.bob(L[i], rng, 0.55)
    return s


def mondrian(rng):
    """A picture on an elastic lattice; its corners are pulled about."""
    s, k = Scene(g=1.0, d=0.012, half=5.4), rng.uniform(0.85, 1.25)
    X, Y = (-4.3, -3.0, -1.3, 1.5, 3.1, 4.3), (4.3, 3.1, 1.7, -1.2, -2.7, -3.9)
    s.grid = G = [[s.node((x, y), 0.1, 0.22) for x in X] for y in Y]
    phase = rng.uniform(0, 6.28, 2)
    for i in range(6):
        for j in range(6):
            q = G[i][j]
            if j < 5:
                s.edge(q, G[i][j + 1], 130 * k, "line")
            if i < 5:
                s.edge(q, G[i + 1][j], 130 * k, "line")
            if i < 5 and j < 5:
                s.edge(q, G[i + 1][j + 1], 34 * k, "hide")
                s.edge(G[i + 1][j], G[i][j + 1], 34 * k, "hide")
            s.vel[q] = 1.9 * np.array(
                [np.sin(1.3 * Y[i] + phase[0]), np.sin(1.3 * X[j] + phase[1])]
            )
    freq = rng.uniform(0.35, 0.45)
    for n, (i, j) in enumerate(((0, 0), (0, 5), (5, 0), (5, 5))):
        s.drive[G[i][j]] = ((0.3, 0.3), (freq, 1.4 * freq), (n, 2 * n))
    for j in (1, 2, 3, 4):
        s.bob(G[5][j], rng, 0.45)
    for i, j in ((1, 5), (3, 0)):
        s.bob(G[i][j], rng, 0.4)
    return s


def dali(rng):
    """A big soft clock and two small ones."""
    main, side = _oval(24, 2.35, 2.6, -0.06), _oval(12, 1.2, 0.95, -0.15)
    return _family(rng, main, side, ((-4.0, 1.2), (4.0, 1.2)), g=5.5, half=5.7)


def klimt(rng):
    """A golden robe between two discs."""
    robe, side = _oval(24, 2.7, 2.5, 0.28), _oval(12, 0.95, 0.95)
    return _family(rng, robe, side, ((-4.0, 1.0), (4.0, 1.0)), y=-1.5, half=5.8)


def kahlo(rng):
    """A heart on arteries between two halves of fruit."""
    a = 2 * np.pi * np.arange(24) / 24
    y = 13 * np.cos(a) - 5 * np.cos(2 * a) - 2 * np.cos(3 * a) - np.cos(4 * a)
    heart = np.column_stack([1.55 * np.sin(a) ** 3, 1.55 * (y + 2) / 15])
    side = _oval(12, 1.05, 0.85)
    return _family(rng, heart, side, ((-4.1, -0.4), (4.1, -0.4)), g=3.0, y=-2.5, half=5.8)


def prymachenko(rng):
    """An improbable beast between two flowers as big as itself."""
    beast, side = _oval(24, 2.7, 1.65), _oval(12, 0.9, 0.9)
    return _family(rng, beast, side, ((-4.1, 1.9), (4.1, 1.9)), y=-0.5, half=5.8)


def hokusai(rng):
    """An elastic wave with claws of foam over a small boat."""
    s, k = Scene(g=2.0, d=0.015, half=5.6), rng.uniform(0.85, 1.25)
    hub = s.node((-1.9, -0.3), 0.4, 2.0)
    s.drive[hub] = ((0.55, 0.4), (rng.uniform(0.3, 0.4), rng.uniform(0.55, 0.7)), (0, 1))
    wave = np.array(
        [(-3.6, -3.4), (-3.6, -1.5), (-3.3, 0.4), (-2.6, 2.1), (-1.4, 3.3), (0.1, 3.8), (1.6, 3.6)]
        + [(2.8, 2.8), (3.5, 1.7), (2.6, 2.0), (1.7, 1.9), (0.9, 1.1), (0.6, -0.1), (0.9, -1.4)]
        + [(1.8, -2.5), (3.0, -3.2), (1.0, -3.6), (-1.4, -3.6)]
    )
    s.hubs, s.skins = [hub], [_skin(s, hub, wave, 0.8 * k, 1.7, rng)]
    boat = s.node((2.9, -2.4), 0.3, 1.2)
    hull = _polygon([(-1.7, 0.45), (1.7, 0.45), (1.05, -0.45), (-1.05, -0.45)])
    s.hubs.append(boat)
    s.skins.append(_skin(s, boat, hull, k, 0.8, rng))
    for x, j in ((1.2, 0), (4.8, 1)):  # the swell under the boat
        a = s.node((x, -4.6), 0.15)
        s.drive[a] = ((0.3, 0.45), (rng.uniform(0.35, 0.45), rng.uniform(0.5, 0.6)), (j, 1.5 * j))
        s.edge(a, s.skins[1][8 if j == 0 else 6], 60 * k, "hide")
        s.edge(a, boat, 50 * k, "hide")
    s.edge(s.skins[0][8], s.skins[1][3], 10, "string")
    s.edge(s.skins[0][14], s.skins[1][0], 16, "string")
    for i in (5, 7, 8, 10):
        s.bob(s.skins[0][i], rng, 0.5)
    for i in (3, 0):
        s.bob(s.skins[1][i], rng, 0.4)
    return s


def starry(rng):
    """Six stars that stir the night, a cypress and somebody watching."""
    s, k = Scene(g=1.5, d=0.012, half=5.6), rng.uniform(0.85, 1.25)
    s.hubs, s.skins = [], []
    for j, (x, y, r) in enumerate(
        (
            (3.7, 3.6, 1.15),
            (-1.0, 3.7, 0.8),
            (1.3, 3.9, 0.6),
            (-2.5, 1.3, 0.7),
            (0.6, 1.5, 0.95),
            (4.0, 0.7, 0.7),
        )
    ):
        hub = s.node((x, y), 0.3, 0.7)
        s.drive[hub] = ((0.3, 0.3), (rng.uniform(0.35, 0.5), rng.uniform(0.5, 0.65)), (j, 2 * j))
        s.hubs.append(hub)
        s.skins.append(_skin(s, hub, _oval(12, r, r), 0.7 * k, 1.9, rng))
    c = s.node((1.2, -2.3), 0.4, 2.0)
    s.c = c
    s.drive[c] = ((0.35, 0.25), (rng.uniform(0.4, 0.5), rng.uniform(0.6, 0.7)), (0, 0))
    low = lambda L: min(L, key=lambda q: s.pts[q][1])
    for j in (3, 4, 5):
        s.edge(low(s.skins[j]), c, 16, "string")
    for a, b in ((0, 2), (2, 1), (1, 3), (0, 5)):
        near = lambda L, q: min(L, key=lambda m: np.hypot(*(s.pts[m] - s.pts[q])))
        s.edge(near(s.skins[a], s.hubs[b]), near(s.skins[b], s.hubs[a]), 14, "string")
    Y = np.linspace(-5.2, 4.0, 10)  # the cypress: two elastic strands joined at the top
    s.tree = []
    for side in (-1, 1):
        width = 0.95 * np.sin(np.pi * (0.22 + 0.78 * (Y + 5.2) / 9.2)) ** 0.8
        s.tree.append([s.node((-4.35 + side * w, y), 0.1, 0.12) for y, w in zip(Y, width + 0.03)])
    A, B = s.tree
    for i in range(10):
        s.edge(A[i], B[i], 160 * k, "hide")
        if i < 9:
            s.edge(A[i], A[i + 1], 260 * k, "loop")
            s.edge(B[i], B[i + 1], 260 * k, "loop")
            s.edge(A[i], B[i + 1], 130 * k, "hide")
            s.edge(B[i], A[i + 1], 130 * k, "hide")
        for q in (A[i], B[i]):
            s.vel[q] = (1.7 * np.sin(0.35 * i), 0)
    for q in (A[0], B[0]):
        s.drive[q] = ((0.08, 0.02), (rng.uniform(0.4, 0.5), 0.5), (0, 0))
    s.bob(A[9], rng, 0.4)
    for j in (0, 1, 4, 5):
        s.bob(low(s.skins[j]), rng, 0.45)
    return s


def fountain(rng):
    """Skovoroda's fountain: vessels of every size, and all of them full."""
    s, k = Scene(g=5.0, d=0.02, half=5.6), rng.uniform(0.85, 1.25)
    c = s.node((0, -1.3), 0.4, 2.0)
    s.drive[c] = ((0.4, 0.3), (rng.uniform(0.4, 0.5), rng.uniform(0.65, 0.75)), (0, 0))
    s.vessels, s.widths = [], (0.55, 1.15, 0.8, 0.45, 1.0, 0.65)
    freq = rng.uniform(0.3, 0.4)
    places = ((-4.5, 1.1), (-3.0, -1.6), (-1.75, 1.7), (1.75, 1.7), (3.1, -1.4), (4.5, 1.1))
    for j, ((x, y), w) in enumerate(zip(places, s.widths)):
        a = s.node((x, 5.2), 0.15)
        s.drive[a] = ((0.35, 0.25), (freq, rng.uniform(0.55, 0.7)), (0.5 * j, j))
        q = s.node((x, y), 0.3, 0.35 + 0.6 * w)
        s.edge(a, q, 26 * k * (0.6 + w), "coil")
        s.vel[q] = rng.uniform(-2.0, 2.0, 2)
        s.bob(q, rng, 0.55)
        s.vessels.append(q)
    for a, b in zip(s.vessels, s.vessels[1:]):
        s.edge(a, b, 9 * k, "web")
    for j in (1, 4):
        s.edge(s.vessels[j], c, 14, "string")
    return s


def _sway(rng, x, y, lo=0.35, hi=0.7):
    """Drive settings for a support that swings by up to (x, y)."""
    return (
        (x, y),
        (rng.uniform(lo, hi), rng.uniform(lo, hi)),
        (rng.uniform(0, 6), rng.uniform(0, 6)),
    )


def _home(s, n, kappa, reach=6.0):
    """Four unseen springs around ``n``, so that it does not leave the picture."""
    for a in np.arange(4) * np.pi / 2:
        post = s.node(s.pts[n] + reach * _unit(a), 0.1)
        s.drive[post] = ((0, 0), (1, 1), (0, 0))
        s.edge(post, n, kappa, "hide")


def armageddon(rng):
    """A wobbling dream over a professor's head: towers on springs, and bombs above them."""
    s, k = Scene(g=4.5, d=0.012, half=5.4), rng.uniform(0.85, 1.2)
    s.dream = s.node((0, 1.75), 0.4, 2.0)
    s.drive[s.dream] = _sway(rng, 0.3, 0.2, 0.4, 0.7)
    n, s.skin = 18, []
    for a in np.pi / 2 + 2 * np.pi * np.arange(n) / n:
        q = s.node((4.1 * np.cos(a), 1.75 + 2.75 * np.sin(a)), 0.1, 0.14)
        s.vel[q] = 1.6 * np.cos(3 * a + rng.uniform(0, 0.5)) * _unit(a)
        s.skin.append(q)
    for i, q in enumerate(s.skin):
        s.edge(q, s.skin[(i + 1) % n], 120 * k, "hide")
        s.edge(q, s.skin[(i + 2) % n], 50 * k, "hide")
        s.edge(q, s.dream, 14 * k, "hide")
    s.towers = []
    for x, h, w, kind in (
        (-2.75, 1.9, 34, "wall"),
        (-1.75, 1.5, 40, "gold"),
        (-0.85, 2.2, 44, "mint"),
        (1.35, 2.75, 42, "wall"),
        (2.35, 1.5, 36, "gold"),
        (3.05, 1.7, 28, "wall"),
    ):
        foot, top = s.node((x, 0.0), 0.1), s.node((x, h), 0.2, 0.3)
        s.drive[foot] = s.drive[s.dream]
        s.edge(foot, top, 60 * k, "hide")
        for side in (-1, 1):  # guys that let it sway
            peg = s.node((x + 1.2 * side, 0.0), 0.1)
            s.drive[peg] = s.drive[s.dream]
            s.edge(peg, top, 16 * k, "hide")
        s.vel[top] = (rng.uniform(1.5, 3.0) * rng.choice((-1, 1)), 0)
        s.towers.append((foot, top, w, kind))
    for x, l in ((0.1, 0.95), (-3.3, 0.6), (3.5, 0.6)):
        top = s.node((x, 4.9), 0.2)
        s.drive[top] = _sway(rng, 0.35, 0.1, 0.25, 0.45)
        hook = s.node((x, 3.95), 0.15, 0.35)
        s.edge(top, hook, 42, "coil")
        s.pendulum(hook, 0.5 * l, rng.uniform(-1.2, 1.2), (0.15, 0.27), rng.uniform(-1.5, 1.5))
    s.hero = s.node((0, -2.6), 0.4, 1.5)
    for x in (-3.3, 3.3):
        post = s.node((x, -2.5), 0.1)
        s.drive[post] = _sway(rng, 0.2, 0.3)
        s.edge(post, s.hero, 40, "coil")
    _home(s, s.hero, 40)
    s.button, base = s.node((1.75, -4.05), 0.2, 0.35), s.node((1.75, -4.6), 0.1)
    s.drive[base] = ((0, 0.16), (1, rng.uniform(1.4, 1.9)), (0, 0))
    s.edge(base, s.button, 170, "hide")
    return s

BIRTHDAY_SCENES = {
    "strings": strings,
    "knot": knot,
    "stars": stars,
    "ufo": ufo,
    "octopus": octopus,
    "wormhole": wormhole,
    "branes": branes,
    "rose": rose,
    "balloon": balloon,
    "stave": stave,
    "clocks": clocks,
    "coils": coils,
    "apples": apples,
}
HOLIDAY_SCENES = {
    "tree": tree,
    "garland": garland,
    "sleigh": sleigh,
    "dance": dance,
    "puppet": puppet,
}
SIGNATURE_SCENES = {  # drawn for one person only, see occasions.SIGNATURE
    "pantheon": pantheon,
    "butterfly": butterfly,
    "television": television,
    "panopticon": panopticon,
    "collage": collage,
    "duckrabbit": duckrabbit,
    "ladder": ladder,
    "fountain": fountain,
    "basquiat": basquiat,
    "kandinsky": kandinsky,
    "malevich": malevich,
    "mondrian": mondrian,
    "starry": starry,
    "dali": dali,
    "klimt": klimt,
    "prymachenko": prymachenko,
    "kahlo": kahlo,
    "hokusai": hokusai,
    "armageddon": armageddon,
}
FESTIVAL_SCENES = {  # one scene per festival in occasions.FESTIVALS
    "valentine": valentine,
    "pi_day": pi_day,
    "shamrock": shamrock,
    "cosmos": cosmos,
    "pysanka": pysanka,
    "kupala": kupala,
    "sunflower": sunflower,
    "pumpkin": pumpkin,
    "new_year": new_year,
    "april_fish": april_fish,
    "vyshyvanka": vyshyvanka,
    "mykolai": mykolai,
}
SUNDAY_SCENES = {
    "hammock": hammock,
    "varenyky": varenyky,
    "laundry": laundry,
    "bosch": bosch,
    "horndeski": horndeski,
}
PAINTED_SCENES = {
    **BIRTHDAY_SCENES,
    **SIGNATURE_SCENES,
    **HOLIDAY_SCENES,
    **FESTIVAL_SCENES,
    **SUNDAY_SCENES,
}

# Four formulas per person; the first is the long one.
FORMULAS = dict(
    witten=(
        r"$Z=\int\!\mathcal{D}A\;e^{\,ikCS(A)}$",
        r"$\mathrm{Tr}\,(-1)^F$",
        r"$\{Q,\bar{Q}\}=2H$",
        r"$\chi=2-2g$",
    ),
    susskind=(r"$S=A/4G$", r"$ER=EPR$", r"$C=V/G\ell$", r"$S\leq A/4G$"),
    maldacena=(
        r"$Z_{CFT}=Z_{grav}$",
        r"$AdS_5\times S^5$",
        r"$\lambda\leq 2\pi T/\hbar$",
        r"$ER=EPR$",
    ),
    polchinski=(r"$T_p\sim 1/g_s$", r"$\partial_\tau X=0$", r"$\beta^G_{\mu\nu}=0$", r"$Dp$"),
    schwarz=(r"$T=1/2\pi\alpha'$", r"$SO(32)$", r"$n=496$", r"$D=10$"),
    green=(r"$I_{12}=X_4X_8$", r"$SO(32)$", r"$n=496$", r"$D=10$"),
    veneziano=(
        r"$A=B(-\alpha(s),-\alpha(t))$",
        r"$\Gamma(-\alpha(s))$",
        r"$\alpha(s)=\alpha_0+\alpha's$",
        r"$J=\alpha'M^2$",
    ),
    vafa=(r"$y^2=x^3+fx+g$", r"$S=A/4$", r"$|\nabla V|\geq cV$", r"$D=12$"),
    strominger=(
        r"$S=2\pi\sqrt{Q_1Q_5n}$",
        r"$S=A/4$",
        r"$h^{1,1}\leftrightarrow h^{2,1}$",
        r"$c_1=0$",
    ),
    gross=(r"$\alpha_s(Q)\to 0$", r"$\beta(g)<0$", r"$E_8\times E_8$", r"$D=10$"),
    seiberg=(
        r"$\tilde{N}_c=N_f-N_c$",
        r"$\tau\to -1/\tau$",
        r"$[x,y]=i\theta$",
        r"$u=\mathrm{Tr}\,\phi^2$",
    ),
    greene=(r"$h^{1,1}\leftrightarrow h^{2,1}$", r"$R\to 1/R$", r"$c_1=0$", r"$D=10$"),
    polyakov=(
        r"$S=\int\!\sqrt{h}\;h^{ab}\partial_aX\,\partial_bX$",
        r"$c=26$",
        r"$\langle W(C)\rangle$",
        r"$e^{2\phi}$",
    ),
    nambu=(
        r"$S=-T\int\!\sqrt{-\det\gamma}$",
        r"$J=\alpha'M^2$",
        r"$\langle\bar\psi\psi\rangle\neq 0$",
        r"$SU(3)$",
    ),
    einstein=(
        r"$G_{\mu\nu}=8\pi G\,T_{\mu\nu}$",
        r"$E=mc^2$",
        r"$ds^2=g_{\mu\nu}dx^\mu dx^\nu$",
        r"$E=h\nu$",
    ),
    newton=(r"$F=G\,m_1m_2/r^2$", r"$F=ma$", r"$(1+x)^{1/2}$", r"$\dot{x},\ \ddot{x}$"),
    hooke=(r"ceiiinosssttuv", r"$F=-kx$", r"$E=kx^2/2$", r"$\omega^2=k/m$"),
    huygens=(
        r"$T=2\pi\sqrt{\ell/g}$",
        r"$F=mv^2/r$",
        r"$x=\theta-\sin\theta$",
        r"$y=1-\cos\theta$",
    ),
    foucault=(r"$P\leftrightarrow S$", r"$1\to\infty$", r"$\forall x\ \exists\,\odot$", r"$1975$"),
    baudrillard=(
        r"$x\to\hat{x}\to\hat{\hat{x}}$",
        r"$\nexists\,x$",
        r"$1=1=1$",
        r"$\hat{x}\neq x$",
    ),
    popper=(
        r"$p\to q,\ \neg q\ \vdash\ \neg p$",
        r"$\exists x\,\neg P(x)$",
        r"$P(h)=0$",
        r"$P_1\to P_2$",
    ),
    kuhn=(r"$P_1\neq P_2$", r"$P_1\to\,!\to P_2$", r"$m\neq m$", r"$1962$"),
    lakatos=(r"$V-E+F=2$", r"$T_1,\,T_2,\,T_3\ldots$", r"$V-E+F=0$", r"$P\wedge R$"),
    feyerabend=(r"$2+2=5$", r"$\forall\,!$", r"$\neg\,M$", r"$1=\sqrt{?}$"),
    rorty=(r"$T(p)\ ?$", r"$A\leftrightarrow B$", r"$x\approx y$", r"$\ldots$"),
    deleuze=(r"$n-1$", r"$dy/dx$", r"$1000$", r"$\Delta\neq$"),
    derrida=(r"$a\neq a$", r"$/\!\!\!\!A$", r"$x\ldots$", r"$(\ )$"),
    nietzsche=(r"$x(t+T)=x(t)$", r"$T\to\infty$", r"$\exists!\,t$", r"$+/-$"),
    wittgenstein=(r"$[\bar{p},\bar{\xi},N(\bar{\xi})]$", r"$p\vee\neg p$", r"$aRb$", r"$\vdash p$"),
    galileo=(r"$s=gt^2/2$", r"$T\propto\sqrt{\ell}$", r"$x'=x-vt$", r"$1:3:5:7$"),
    leon_foucault=(
        r"$\Omega=\omega\,\sin\varphi$",
        r"$T=2\pi\sqrt{\ell/g}$",
        r"$\ell=67\,m$",
        r"$11^\circ/h$",
    ),
    poincare=(r"$\oint p\,dq$", r"$\pi_1(S^3)=0$", r"$d^2=0$", r"$x_{n+1}=P(x_n)$"),
    lyapunov=(
        r"$|\delta(t)|\sim e^{\lambda t}$",
        r"$\dot{V}\leq 0$",
        r"$\lambda>0$",
        r"$A^TP+PA=-Q$",
    ),
    lorenz=(
        r"$\dot{x}=\sigma(y-x)$",
        r"$\dot{y}=x(\rho-z)-y$",
        r"$\dot{z}=xy-\beta z$",
        r"$\rho=28$",
    ),
    lagrange=(
        r"$\frac{d}{dt}\frac{\partial L}{\partial\dot{q}}=\frac{\partial L}{\partial q}$",
        r"$L=T-V$",
        r"$\nabla f=\lambda\nabla g$",
        r"$L_4,\ L_5$",
    ),
    euler=(r"$e^{i\pi}+1=0$", r"$V-E+F=2$", r"$\zeta(2)=\pi^2/6$", r"$e=2.71828\ldots$"),
    hamilton=(
        r"$i^2=j^2=k^2=ijk=-1$",
        r"$\dot{q}=\partial H/\partial p$",
        r"$\dot{p}=-\partial H/\partial q$",
        r"$\delta S=0$",
    ),
    gamow=(
        r"$T\sim e^{-2\pi\eta}$",
        r"$\alpha\beta\gamma$",
        r"$T\approx 5\,K$",
        r"$1,2,3\ldots\infty$",
    ),
    bogolyubov=(
        r"$b=ua+va^{\dagger}$",
        r"$|u|^2-|v|^2=1$",
        r"$E=\sqrt{\xi^2+\Delta^2}$",
        r"$R=1-K$",
    ),
    ostrogradsky=(
        r"$\oint F\cdot n\,dS=\int\nabla\cdot F\,dV$",
        r"$H\to-\infty$",
        r"$L(q,\dot{q},\ddot{q})$",
        r"$\iiint$",
    ),
    noether=(
        r"$\partial_\mu j^\mu=0$",
        r"$\delta S=0\ \Rightarrow\ \dot{Q}=0$",
        r"$I_1\subset I_2\subset\ldots$",
        r"$G/\ker f\cong\mathrm{im}\,f$",
    ),
    feynman=(
        r"$\int\!\mathcal{D}x\;e^{iS/\hbar}$",
        r"$\alpha=1/137$",
        r"$\gamma^\mu p_\mu-m$",
        r"$e^-\to e^-\gamma$",
    ),
    dirac=(
        r"$(i\gamma^\mu\partial_\mu-m)\psi=0$",
        r"$\langle\phi|\psi\rangle$",
        r"$\delta(x)$",
        r"$eg=n\hbar c/2$",
    ),
    hawking=(
        r"$S=\frac{kc^3A}{4G\hbar}$",
        r"$T=\hbar c^3/8\pi GMk$",
        r"$\Delta A\geq 0$",
        r"$|\Psi\rangle$",
    ),
    beauvoir=(r"$x\neq\bar{x}$", r"$1949$", r"$1\neq 2$", r"$x\to x'$"),
    prymachenko=(r"$\forall$", r"$\heartsuit$", r"$\infty$", r"$\exists$"),
    boltzmann=(r"$S=k\,\log W$", r"$e^{-E/kT}$", r"$dH/dt\leq 0$", r"$\sigma T^4$"),
    schopenhauer=(
        r"$\leftarrow\,0\,\rightarrow$",
        r"$T=2\pi\sqrt{\ell/g}$",
        r"$-\infty$",
        r"$\neg x$",
    ),
    malevich=(r"$\blacksquare$", r"$0.10$", r"$\blacksquare$", r"$+$"),
    mondrian=(r"$x\perp y$", r"$90^\circ$", r"$+\;-$", r"$\blacksquare$"),
    banach=(r"$\|Tx-Ty\|\leq q\,\|x-y\|$", r"$\|x+y\|\leq\|x\|+\|y\|$", r"$1=1+1$", r"$T(x)=x$"),
    vangogh=(r"$\nabla\times v$", r"$E(k)\sim k^{-5/3}$", r"$\odot$", r"$\star$"),
    kant=(r"$7+5=12$", r"$a\,priori$", r"$15:30$", r"$x=\,?$"),
    planck=(
        r"$E=h\nu$",
        r"$u=\frac{8\pi h\nu^3/c^3}{e^{h\nu/kT}-1}$",
        r"$\ell_P=\sqrt{\hbar G/c^3}$",
        r"$n=1,2,3\ldots$",
    ),
    gauss=(
        r"$\int K\,dA=2\pi\chi$",
        r"$e^{-x^2/2}$",
        r"$1+2+\ldots+100=5050$",
        r"$\nabla\cdot E=\rho$",
    ),
    kierkegaard=(r"$A\vee B$", r"$x\to\,!$", r"$\frac{1}{0}$", r"$A\;/\;B$"),
    hume=(r"$P(x_{n+1})=\,?$", r"$A,B\;A,B$", r"$is\neq ought$", r"$n\to n+1\,?$"),
    dali=(r"$t\to\infty$", r"$\int dt$", r"$\sim$", r"$\approx$"),
    maxwell=(
        r"$\partial_\mu F^{\mu\nu}=J^\nu$",
        r"$c=1/\sqrt{\varepsilon_0\mu_0}$",
        r"$\nabla\cdot B=0$",
        r"$f(v)\sim v^2e^{-v^2}$",
    ),
    latour=(r"$A\leftrightarrow B\leftrightarrow C$", r"$F=-kx$", r"$\sum_{ij}k_{ij}$", r"$n^2$"),
    turing=(r"$\partial_tu=D\nabla^2u+f(u,v)$", r"$H(H)=\,?$", r"$0110\,1001$", r"$|Tape|=\infty$"),
    kahlo=(r"$\heartsuit$", r"$\infty$", r"$1+1$", r"$\sim$"),
    klimt=(r"$\varphi=1.618\ldots$", r"$Au$", r"$r=ae^{b\theta}$", r"$\circ$"),
    penrose=(
        r"$\varphi=\frac{1+\sqrt{5}}{2}$",
        r"$Z^\alpha=(\omega^A,\pi_{A'})$",
        r"$\theta\to-\infty$",
        r"$72^\circ$",
    ),
    schrodinger=(
        r"$i\hbar\,\partial_t\psi=H\psi$",
        r"$\frac{1}{\sqrt{2}}(|0\rangle+|1\rangle)$",
        r"$|\psi|^2$",
        r"$H\psi=E\psi$",
    ),
    bohr=(r"$E_n=-13.6/n^2$", r"$L=n\hbar$", r"$h\nu=E_2-E_1$", r"$a_0=0.53$"),
    arendt=(r"$1+1+1\ldots$", r"$\forall\,x\;?$", r"$1958$", r"$x\neq y$"),
    chandrasekhar=(r"$M<1.44\,M_\odot$", r"$P\sim\rho^{4/3}$", r"$GM^2/R$", r"$r_s=2M$"),
    hokusai=(r"$\omega^2=gk$", r"$36$", r"$\sim\sim$", r"$\nabla\cdot v=0$"),
    curie=(
        r"$N=N_0e^{-\lambda t}$",
        r"$\alpha,\,\beta,\,\gamma$",
        r"$Ra,\;Po$",
        r"$t_{1/2}=\ln 2/\lambda$",
    ),
    camus=(r"$\sum\Delta h=0$", r"$mgh$", r"$mgh$", r"$n\to n+1$"),
    spinoza=(r"$1=\infty$", r"$Q.E.D.$", r"$x\subset 1$", r"$\exists!$"),
    skovoroda=(r"$V_1\neq V_2\neq V_3$", r"$V_i/V_i=1$", r"$=$", r"$\neq$"),
    heisenberg=(
        r"$\Delta x\,\Delta p\geq\hbar/2$",
        r"$qp-pq=i\hbar$",
        r"$S_{fi}$",
        r"$H=-J\sum\sigma_i\sigma_j$",
    ),
    lovelace=(
        r"$\frac{x}{e^x-1}=\sum B_n\frac{x^n}{n!}$",
        r"$B_7$",
        r"$V_1\times V_2\to V_4$",
        r"$n:=n+1$",
    ),
    kandinsky=(r"$\cdot\;-\;\blacksquare$", r"$\circ$", r"$\triangle$", r"$\perp$"),
    ramanujan=(
        r"$1729=1^3+12^3=9^3+10^3$",
        r"$p(n)\sim e^{\pi\sqrt{2n/3}}$",
        r"$\tau(n)$",
        r"$-1/12$",
    ),
    basquiat=(r"$=$", r"$\neq$", r"$\pi$", r"$\kappa$"),
    kepler=(
        r"$T^2\propto a^3$",
        r"$r=\frac{p}{1+e\cos\theta}$",
        r"$dA/dt=0$",
        r"$\frac{3}{2},\;\frac{4}{3},\;\frac{5}{4}$",
    ),
    neumann=(
        r"$S=-\mathrm{Tr}\,\rho\log\rho$",
        r"$\max\,\min=\min\,\max$",
        r"$0=\{\,\}$",
        r"$1011\,0110$",
    ),
)

# --------------------------------------------------------------------------- #
# Painting                                                                    #
# --------------------------------------------------------------------------- #

#            edge colours, middle colours, ground colours, horizon, radius of the middle
GROUNDS = {
    "fountain": (
        ["#6fb4dc", "#86c4e4", "#5aa2d0"],
        ["#cfe6ee", "#e2f0ee", "#bcdcec", "#f0f0dc"],
        ["#e4b83c", "#f0c850", "#d0a02c", "#c8b040"],
        -0.55,
        0.95,
        0.05,
    ),
    "hammock": (
        ["#7ab8d8", "#8ec6e0", "#68a8cc"],
        ["#f4e4b0", "#cfe4dc", "#f8ecc4", "#b8dce4"],
        ["#5a9a3a", "#6fb04a", "#4a8630", "#86bc58"],
        -0.62,
        0.8,
    ),
    "varenyky": (
        ["#c8543a", "#d8684a", "#b8462e"],
        ["#f0b860", "#e8a850", "#f4c878", "#e09a48"],
        ["#8a4a2a", "#a05c34", "#743c22"],
        -0.55,
        0.95,
    ),
    "laundry": (
        ["#5aa4dc", "#74b4e4", "#4a92cc"],
        ["#a8d4f0", "#c0e0f4", "#90c4e8", "#d4eaf6"],
        ["#6aa63c", "#7eb84c", "#588f30", "#98c860"],
        -0.7,
        0.9,
    ),
    "pantheon": (
        ["#3a4a6a", "#465878", "#2e3c5a"],
        ["#7088a8", "#8098b4", "#607898", "#90a6c0"],
        ["#a08a68", "#b09a76", "#8e7a5a", "#c0aa84"],
        -0.66,
        0.95,
    ),
    "butterfly": (
        ["#8ab8a8", "#9ac6b4", "#7aaa9a"],
        ["#e8eccc", "#dce6bc", "#f0f2da", "#cfdcae"],
        ["#8ab8a8"],
        -2,
        0.95,
    ),
    "television": (
        ["#1c1a2c", "#26223a", "#14121f"],
        ["#4a4668", "#5a5478", "#3a3856", "#6a5f80"],
        ["#1c1a2c"],
        -2,
        0.95,
    ),
    "panopticon": (
        ["#5a4a3a", "#6a5844", "#4a3c30"],
        ["#c8a878", "#d8b888", "#b89868", "#e0c494"],
        ["#5a4a3a"],
        -2,
        1.0,
    ),
    "collage": (
        ["#d8c8a0", "#e4d6b0", "#ccba90"],
        ["#f0e6cc", "#e8dcbc", "#f6eed8", "#e0d0a8"],
        ["#d8c8a0"],
        -2,
        0.95,
    ),
    "duckrabbit": (
        ["#c8b890", "#d6c8a2", "#baa87e"],
        ["#f0e4c4", "#e8dab4", "#f6eed6", "#e0cfa4"],
        ["#c8b890"],
        -2,
        0.95,
    ),
    "ladder": (
        ["#dcdcd8", "#e2e2de", "#d6d6d2"],
        ["#e4e4e0", "#e8e8e4", "#e0e0dc", "#ececea"],
        ["#dcdcd8"],
        -2,
        0.95,
    ),
    "new_year": (
        ["#141232", "#1c1844", "#0e0c26"],
        ["#2a2460", "#342c70", "#221e54", "#40347c"],
        ["#e8eef8", "#d4e0f0", "#f4f6fa", "#c4d4ea"],
        -0.72,
        0.95,
    ),
    "april_fish": (
        ["#4a9ac8", "#3a88b8", "#5cacd4"],
        ["#8cd0e4", "#a4dcea", "#78c4dc", "#b8e6f0"],
        ["#6ab04a", "#7cc058", "#5aa03e", "#a0cc60"],
        -0.72,
        0.95,
    ),
    "vyshyvanka": (
        ["#6ab4e8", "#5aa6de", "#7cc0ee"],
        ["#a4d6f4", "#b8e0f8", "#92ccf0", "#c8e8fa"],
        ["#5aa83e", "#6cb84a", "#4a9834", "#8ac85a"],
        -0.66,
        0.95,
    ),
    "mykolai": (
        ["#1c2858", "#26346c", "#141e46"],
        ["#3c5098", "#4a60a8", "#304488", "#5a70b4"],
        ["#f0f4fa", "#dce6f2", "#ffffff", "#c8d8ec"],
        -0.7,
        0.95,
    ),
    "clocks": (
        ["#4a2a1c", "#5c3524", "#3a2018"],
        ["#a8683a", "#b87a44", "#965a34", "#c48a50"],
        ["#4a2a1c"],
        -2,
        0.95,
    ),
    "coils": (
        ["#8fae9c", "#7a9c8c", "#a4c0ac"],
        ["#efe4c0", "#e8d8a8", "#f5edd2", "#dfd0a4"],
        ["#7a6a4a"],
        -2,
        0.95,
    ),
    "apples": (
        ["#8cc4e8", "#76b4e0", "#a2d2ee"],
        ["#cfe8f2", "#bcdff0", "#e0f0f0", "#aed8ee"],
        ["#7cb84a", "#6aa83c", "#8cc85a", "#a8cf5a"],
        -0.55,
        0.95,
    ),
    # sky, light patch, land, horizon, size of the patch
    "valentine": (
        ["#c43a5e", "#a82a54", "#d8506a"],
        ["#f6b8c4", "#f4a4b8", "#fad0d0", "#f0b0cc"],
        ["#8a2040"],
        -2,
        0.98,
    ),
    "pi_day": (
        ["#1f6f78", "#185a68", "#2a8580"],
        ["#2f8f96", "#3aa09a", "#277f90", "#46a8a0"],
        ["#1f4a58"],
        -2,
        0.9,
    ),
    "shamrock": (
        ["#8ec8e8", "#7ab8e0", "#a4d4ec"],
        ["#d4ecf4", "#c0e4f0", "#e4f2ee", "#b4dcf0"],
        ["#4a9a40", "#5cb04a", "#388a3a", "#8abf4a"],
        -0.6,
        0.9,
    ),
    "cosmos": (
        ["#15123a", "#1e1850", "#0f1030"],
        ["#2c2a72", "#3a2f86", "#23346e", "#4a3a92"],
        ["#15123a"],
        -2,
        0.95,
    ),
    "pysanka": (
        ["#8fcaf0", "#a8d8f4", "#7cbce8"],
        ["#fbe9a8", "#fdf0c4", "#f8dd90", "#fff4d4"],
        ["#5cb04a", "#74c050", "#469a40", "#a8cf4a"],
        -0.62,
        0.92,
    ),
    "kupala": (
        ["#141a44", "#1c2456", "#101438"],
        ["#263a78", "#2f3f86", "#1f4a70", "#3a3a80"],
        ["#0f3a50", "#14506a", "#0c2c44", "#1a5f70"],
        -0.2,
        0.95,
    ),
    "sunflower": (
        ["#2f7fd0", "#3a8cd8", "#2670c0"],
        ["#5aa8e8", "#74b8ee", "#4a9ae0", "#8cc6f2"],
        ["#f2c21a", "#e8b010", "#f6d040", "#d89c18"],
        -0.45,
        0.95,
    ),
    "pumpkin": (
        ["#2a1440", "#3a1a54", "#1c1034"],
        ["#8a3a6a", "#a84a50", "#6a2f78", "#c0603a"],
        ["#2a3a1c", "#34481f", "#1f2c18", "#4a4a20"],
        -0.68,
        0.85,
    ),
    "wormhole": (
        ["#1a1238", "#2a1a52", "#141a44"],
        ["#3a2a78", "#2c3a8a", "#52308a", "#243070"],
        ["#1a1238"],
        -2,
        0.95,
    ),
    "branes": (
        ["#c9442e", "#b8383a", "#d9603a"],
        ["#f2b05a", "#f6c979", "#eea04e", "#f3bb8a"],
        ["#8c4a24"],
        -2,
        0.95,
    ),
    "rose": (
        ["#3a2a63", "#4c2f7a", "#2c2458"],
        ["#f3e2a0", "#efd07c", "#f6ecc0", "#e8c890"],
        ["#3a2a63"],
        -2,
        0.84,
    ),
    "balloon": (
        ["#6fb4e6", "#5aa2dc", "#86c4ee"],
        ["#8fcaf0", "#a8d8f4", "#7cbce8", "#bce2f6"],
        ["#5aa040", "#74b04a", "#3f8a3a", "#a8bf4a"],
        -0.74,
        0.95,
    ),
    "stave": (
        ["#8f2430", "#b23a2a", "#6e1f3c"],
        ["#f3e6c4", "#eedcb0", "#f7edd2", "#ead2a4"],
        ["#8c4a24"],
        -2,
        1.12,
    ),
    "knot": (
        ["#2a8c8c", "#1f6f86", "#3aa38f"],
        ["#f0a3b4", "#e98aa6", "#f4bfa6", "#ea9cc0"],
        ["#7a3f8c", "#5f2f7a"],
        -2,
        0.93,
    ),
    "ufo": (
        ["#1c1a4a", "#2a2266", "#141c44", "#3a2370"],
        ["#33307c", "#262a6a", "#402a7c"],
        ["#3f8a3a", "#2f6f34", "#5aa040", "#88b048"],
        -0.74,
        0.75,
    ),
    "octopus": (
        ["#0f4a6a", "#13607c", "#0c3a5c"],
        ["#1f8a96", "#2a9ea0", "#187a8e", "#3aaea4"],
        ["#d9b46a", "#c79a52", "#e6c884"],
        -0.8,
        0.9,
    ),
    "tree": (
        ["#22306b", "#2b4b8c", "#3a2a63", "#1f5a7a"],
        ["#4a5fa8", "#6a5aa0", "#3f7fa6", "#5b6fc0", "#3b4a8c"],
        ["#dfe6e8", "#bcd0de", "#e9dccb"],
        -0.7,
        0.85,
    ),
    "dance": (
        ["#8f2430", "#b23a2a", "#6e1f3c", "#a8482c"],
        ["#8fb04a", "#c2c24e", "#6f9f4f", "#d6c95c", "#7fae6a"],
        ["#8c4a24"],
        -2,
        0.88,
    ),
    "garland": (
        ["#d66a7c", "#c9506a", "#e08a86"],
        ["#f0c9a0", "#e9b3a0", "#f3d9a4", "#e6a890"],
        ["#5a7f4a", "#3f6a55", "#79954a"],
        -0.8,
        1.0,
    ),
    "sleigh": (
        ["#d9608a", "#b0509a", "#e07a6a", "#7a4aa0"],
        ["#f0a060", "#ee8a70", "#f3c070", "#e57a90"],
        ["#cfdbe6"],
        -2,
        0.72,
    ),
    "puppet": (
        ["#8c1c24", "#6d1420", "#a82a2c", "#7a1a34"],
        ["#e0a040", "#d98a3a", "#e9bd58", "#cf7a3c"],
        ["#6d4a2a", "#8c6234", "#53361f"],
        -0.66,
        0.8,
    ),
    "strings": (
        ["#17403a", "#1f5248", "#123834", "#245c4a"],
        ["#2a6a58", "#235a4e", "#31785f", "#1f4f4a"],
        ["#6d3b22", "#8c4a24", "#4c2a3a"],
        -0.9,
        1.02,
    ),
    "stars": (
        ["#a9bdf0", "#93a8e4", "#b9c8f4"],
        ["#c9b4ea", "#a9bdf0", "#bda6e2", "#d6c2ee"],
        ["#f2d21a"],
        -2,
        0.98,
    ),
}


class Stage:
    """Simulated motion in canvas pixels plus the brush helpers all scenes share."""

    def __init__(self, scene, result, person=None, hat=False):
        self.s, self.person, self.hat = scene, person, hat
        self.px = W / (2 * scene.half)
        pos = [
            _link_positions(a, c["l"], p) if c["N"] else (p[:1], p[1:2])
            for c, a, p in zip(result["chains"], result["angles"], result["pivots"])
        ]
        joints = [np.asarray(x) + 1j * np.asarray(y) for x, y in pos]
        self.node = np.array([z[0] for z in joints])
        self.T = self.node.shape[1]
        self.pend = list(scene.pend)
        self.J = {n: joints[n] for n in self.pend}
        self.tips = np.array([joints[n][-1] for n in self.pend])
        self.fine = [
            CubicSpline(np.arange(self.T), z)(np.arange(4 * self.T - 3) / 4) for z in self.tips
        ]
        self.rest = scene.rest() * self.px
        rb = np.random.default_rng(8)
        self.sx, self.sy, self.sp = (
            rb.uniform(0, W, 70),
            rb.uniform(0, W, 70),
            rb.uniform(0.4, 1.2, 70),
        )

    def Z(self, z):
        return (z - 1j * self.s.cy) * self.px + (1 + 1j) * W / 2

    def unit(self, n, f, j=-1):
        d = self.J[n][j, f] - self.J[n][j - 1, f]
        return d / (abs(d) + 1e-9)

    def look(self, z, f):
        """Eyes follow the nearest pendulum tip."""
        d = self.tips[np.abs(self.tips[:, f] - z).argmin(), f] - z
        return d / (abs(d) + 0.3)

    def strain(self, k, f):
        a, b = self.s.edges[k]
        return abs(self.node[a, f] - self.node[b, f]) * self.px / self.rest[k] - 1

    def springs(self, p, f, look, w, coils, amp, colour):
        for k, (a, b) in enumerate(self.s.edges):
            if self.s.look[k] == look:
                c = colour[k % len(colour)] if isinstance(colour, list) else colour
                spring(
                    p,
                    self.Z(self.node[a, f]),
                    self.Z(self.node[b, f]),
                    self.rest[k],
                    w,
                    coils,
                    amp,
                    c,
                )

    def smears(self, p, f, w=11, n=84):
        for i, path in enumerate(self.fine):
            z = self.Z(path[max(0, 4 * f - n) : 4 * f + 1])
            for q in range(0, len(z) - 12, 12):
                p.stroke(z[q : q + 15 : 2], 3 + w * q / n, CC[i % 8], dry=0.65, a=0.3 + 0.5 * q / n)

    def rods(self, p, n, f, w=5.5, colour=INK):
        z = self.Z(self.J[n][:, f])
        for a, b in zip(z, z[1:]):
            p.line(a, b, w, colour, n=5, dry=0)

    def things(self, p, f, r, first=0, kit=None):
        """Assorted objects on the pendulums; a cake comes first when hats are on."""
        kit = kit or THINGS + SMALL
        for i, n in enumerate(self.pend):
            self.rods(p, n, f)
            bauble(p, self.Z(self.J[n][1, f]), 10, CC[(i + 2) % 8], WHT)
        for i, n in enumerate(self.pend):
            draw = cake if i == 0 and self.hat else kit[(i + first) % len(kit)]
            draw(p, self.Z(self.J[n][2, f]), self.unit(n, f), CC[(3 * i) % 8], r * self.px)

    def commas(self, p, t, colour, n=70):
        for x, y, s in zip(self.sx[:n], self.sy[:n], self.sp):
            p.stroke(
                x + 1j * y + 9 * s * np.exp(1j * (np.linspace(2.7, 5.6, 7) + s)),
                4.2,
                colour,
                dry=0.1,
            )

    def snow(self, p, t, wind):
        for x, y, v in zip(self.sx[:60], self.sy, self.sp):
            c, r = (x - wind * v * t) % W + 1j * ((y - 75 * v * t) % W), 4 + 5 * v
            for a in (0, 1.05, 2.1):
                p.line(c - r * np.exp(1j * (a + v)), c + r * np.exp(1j * (a + v)), 3.4, WHT, n=3)

    def formulas(self, p, t, slots, colours, w=4.2):
        if self.person is None:
            return
        for k, (i, x, y, size) in enumerate(slots):
            text = FORMULAS[self.person][i]
            z = W * x + 1j * (W * y + 7 * np.sin(1.6 * t + k))
            formula(p, text, z, size, colours[k % len(colours)], 0.05 * np.sin(1.1 * t + 2 * k), w)

    def hero(self, p, c, r, rot, t, look, body=False, speed=4.1):
        if self.person is None:  # nobody's day: one of the usual mugs takes the place
            if body:
                shirt = [
                    (-0.7, -0.8),
                    (0.7, -0.8),
                    (1.25, -1.35),
                    (1.3, -2.1),
                    (-1.3, -2.1),
                    (-1.25, -1.35),
                ]
                poly(p, [c + r * (x + 1j * y) for x, y in shirt], 26, TUR, 8)
            face(p, c, r, rot, 0.2 + 0.12 * np.sin(speed * t), 3, look, t)
            return
        portrait(p, c, r, rot, 0.13 + 0.10 * np.sin(speed * t), look, t, self.person, body)
        if self.hat:
            top = LOOKS.get(self.person, {}).get("top", 1.42)
            party_hat(p, c, r, rot, t, top - 0.12)


def _loop(st, p, L, f, w, colour):
    """A closed string: one smooth thick stroke through its beads."""
    z = st.Z(st.node[L, f])
    m = len(z)
    path = CubicSpline(np.arange(m + 1), np.append(z, z[0]), bc_type="periodic")(
        np.linspace(0, m, 5 * m + 1)
    )
    p.stroke(path, w * 1.55, INK, dry=0)
    p.stroke(path, w, colour, dry=0.03)
    p.stroke(path + w * 0.2 * (1j - 0.5), w * 0.2, np.ones(3), dry=0.4)


def _loop_gap(st, L, f):
    """Mouth opening from the mean stretch of a loop."""
    ring = [k for k, (a, b) in enumerate(st.s.edges) if st.s.look[k] == "loop" and a in L]
    return 0.16 + 0.9 * np.mean([st.strain(k, f) for k in ring])


def _candles(p, t, xs):
    for k, (x, h, w, c) in enumerate(xs):
        for y in np.arange(8, h, 13):
            p.line(
                x - w / 2 + 1j * (y - 5),
                x + w / 2 + 1j * (y + 4),
                15,
                c * (0.8 if y < h / 2 else 1),
                n=5,
                dry=0.1,
            )
        p.stroke(
            [
                x - w / 2 - 5j,
                x - w / 2 + 3 + 0.5j * h,
                x - w / 2 + 1j * h,
                x + 1j * (h + 5),
                x + w / 2 + 1j * (h - 4),
                x + w / 2 - 2 + 0.5j * h,
                x + w / 2 - 5j,
            ],
            5,
            INK,
            dry=0.03,
            wob=1,
        )
        hh = 58 * (1 + 0.16 * np.sin(11 * t + 2 * k) + 0.1 * np.sin(17 * t + 5 * k))
        lean = 7 * np.sin(6 * t + 1.7 * k)
        y0 = h + 10
        for s_, c_ in ((1, RED), (0.72, ORA), (0.42, YEL)):
            p.stroke(
                [
                    x + 1j * y0,
                    x - 3 + 1j * (y0 + 0.3 * hh * s_),
                    x + 0.5 * lean + 1j * (y0 + 0.65 * hh * s_),
                    x + lean * s_ + 1j * (y0 + hh * s_),
                ],
                34 * s_,
                c_,
                dry=0.1,
                taper=0.92,
            )


def paint_strings(st, p, f, t):
    st.formulas(
        p,
        t,
        ((0, 0.5, 0.955, 46), (1, 0.5, 0.84, 46), (2, 0.5, 0.175, 42), (3, 0.5, 0.075, 44)),
        [WHT, YEL, PNK],
    )
    st.smears(p, f)
    st.springs(p, f, "string", 4.5, 9, 11, WHT)
    for j, L in enumerate(st.s.loops):
        _loop(st, p, L, f, 13, [RED, YEL, TUR, ORA][j])
        c = st.node[L, f].mean()
        for i, n in enumerate(L):
            bauble(p, st.Z(st.node[n, f]), 11, CC[(i + j) % 8], WHT)
        if j < 2:
            face(
                p,
                st.Z(c),
                0.60 * st.px,
                0.25 * np.sin(2 * t + j),
                _loop_gap(st, L, f),
                j * 2 + 1,
                st.look(c, f),
                t,
            )
        else:
            (cat if j == 2 else telly)(
                p, st.Z(c), np.exp(1j * (-np.pi / 2 + 0.2 * np.sin(2.3 * t + j))), ORA, 0.55 * st.px
            )
    st.things(p, f, 0.30, 1)
    c = st.node[0, f]
    st.hero(p, st.Z(c), 1.18 * st.px, 0.10 * np.sin(1.7 * t), t, st.look(c, f), True)


def paint_knot(st, p, f, t):
    st.commas(p, t, WHT, 60)
    st.formulas(
        p,
        t,
        ((0, 0.27, 0.955, 42), (1, 0.86, 0.95, 42), (2, 0.13, 0.05, 40), (3, 0.84, 0.05, 42)),
        [INK],
        4.6,
    )
    st.smears(p, f)
    st.springs(p, f, "string", 4, 10, 10, YEL)
    L = st.s.loop
    n = len(L)
    z = st.Z(st.node[L, f])
    cs = CubicSpline(np.arange(n + 1), np.append(z, z[0]), bc_type="periodic")
    hs = CubicSpline(np.arange(n + 1), np.append(st.s.z, st.s.z[0]), bc_type="periodic")
    c = st.node[0, f]
    order = np.argsort(
        [hs(i + 0.5) for i in range(n)]
    )  # paint the strands from the lowest to the highest
    for i in order:
        q = cs(np.linspace(i - 0.28, i + 1.28, 14))
        p.stroke(q, 47, INK, dry=0)
        p.stroke(
            cs(np.linspace(i - 0.36, i + 1.36, 14)),
            34,
            [RED, YEL, TUR, ORA, LIL, GRN][(i // 3) % 6],
            dry=0.02,
        )
        p.stroke(q + 9 * (1j - 0.4), 6, np.ones(3), dry=0.3)
    for i in np.argsort(st.s.z):
        if i % 3 == 0:
            face(
                p,
                z[i],
                0.30 * st.px,
                0.2 * np.sin(2 * t + i),
                0.2 + 0.13 * np.sin(4 * t + i),
                i // 3,
                st.look(st.node[L[i], f], f),
                t,
            )
    st.things(p, f, 0.33, 0)
    st.hero(p, st.Z(c), st.px, 0.14 * np.sin(1.9 * t), t, st.look(c, f))


def paint_stars(st, p, f, t):
    st.commas(p, t, np.ones(3), 70)
    c = st.Z(st.node[0, f])
    for r_, w in ((5.15, 10), (4.72, 6)):
        p.ring(st.Z(0j), r_ * st.px, w, INK, wob=0.006, turns=1.03)
    for k in range(66):
        a = 2 * np.pi * k / 66 - 0.1 * t
        p.line(
            st.Z(0j) + 4.76 * st.px * np.exp(1j * a),
            st.Z(0j) + 5.1 * st.px * np.exp(1j * (a + 0.03)),
            5 if k % 6 else 14,
            INK if k % 6 else HOT,
            n=4,
            dry=0,
        )
    st.smears(p, f)
    st.springs(p, f, "web", 3.6, 5, 8, BAND)
    for si, one in enumerate(st.s.stars):
        o, n = one["o"], one["n"]
        PZ = lambda i: st.Z(st.node[i, f])
        w = 19 if si == 0 else 9
        for i in range(5):
            band(
                p,
                [PZ(o[i]), PZ(n[i]), PZ(n[(i + 1) % 5]), PZ(o[(i + 2) % 5])],
                w,
                [LILC, col("#9fb4ee"), PNK, BAND, WHT][(i + si) % 5],
            )
    st.things(p, f, 0.27, 3)
    for si, one in enumerate(st.s.stars[1:]):
        for i, m in enumerate(one["o"]):
            r_ = 9
            p.blob(st.Z(st.node[m, f]), r_, CC[(i + si) % 8], w=7)
            p.ring(st.Z(st.node[m, f]), r_, 3.5, INK)
        q = st.node[one["c"], f]
        (
            head
            if si % 2 == 0
            else lambda p, c, r, a, g, l, i, t: face(p, c, r * 1.15, a, g, i, l, t)
        )(
            p,
            st.Z(q),
            0.43 * st.px,
            0.3 * np.sin(2 * t + si),
            0.18 + 0.12 * np.sin(3.7 * t + si),
            st.look(q, f),
            si,
            t,
        )
    st.hero(p, c, 0.92 * st.px, 0.12 * np.sin(1.8 * t), t, st.look(st.node[0, f], f))


def paint_ufo(st, p, f, t):
    for x, y, s in zip(st.sx, st.sy, st.sp):
        if y > 200:
            z = x + 1j * y
            r_ = 5 + 5 * s * abs(np.sin(2 * t * s + x))
            p.line(z - r_, z + r_, 3.6, YEL if s > 0.8 else WHT, n=3)
            p.line(z - 1j * r_, z + 1j * r_, 3.6, WHT, n=3)
    q = 905 + 930j
    p.blob(q, 62, YEL, w=26)
    p.ring(q, 62, 7, INK)
    face(p, q, 46, 0.1 * np.sin(t), 0.2 + 0.1 * np.sin(3 * t), 1, st.look(3 + 3j, f), t)
    a, b = st.Z(st.node[st.s.ship[0], f]), st.Z(st.node[st.s.ship[-1], f])
    m = (a + b) / 2
    for k in range(15):
        x = np.linspace(-1, 1, 15)[k]
        p.line(
            m + 250 * x,
            540 + 520 * x + 60j + (m.real - 540) * 0.3,
            26,
            BAND if k % 2 else WHT,
            n=14,
            dry=0.5,
            a=0.20 + 0.06 * np.sin(5 * t + k),
        )
    for k in range(7):
        x = 60 + 160 * k
        [p.line(x - 40 + d + 60j, x - 40 + d + 118j, 11, WHT, n=4) for d in (0, 28, 56)]
        p.line(x - 48 + 95j, x + 30 + 97j, 9, WHT, n=5)  # a crooked fence
    st.smears(p, f)
    st.springs(p, f, "web", 3.4, 9, 9, PNK)
    st.springs(p, f, "coil", 5, 7, 12, [YEL, WHT, TUR])
    for j, line in enumerate(st.s.lines):
        for i, n in enumerate(line[1:]):
            z = st.node[n, f]
            d = st.node[n, f] - st.node[line[i], f]
            u = d / abs(d)
            if (i + j) % 2:
                face(
                    p,
                    st.Z(z),
                    0.34 * st.px,
                    0.5 * (np.angle(u) + np.pi / 2),
                    0.2 + 0.13 * np.sin(4 * t + i + 2 * j),
                    i + j,
                    st.look(z, f),
                    t,
                )
            else:
                THINGS[(2 * i + 3 * j + 1) % 9](p, st.Z(z), u, CC[(i + 3 * j) % 8], 0.36 * st.px)
    st.things(p, f, 0.38, 7)
    up = (b - a) / abs(b - a)
    X = lambda x, y: m + st.px * up * (x + 1j * y)
    g = np.linspace(0, np.pi, 18)
    poly(p, list(X(1.75 * np.cos(g), 0.3 + 1.55 * np.sin(g))), 34, col("#bfe6ea"), 7)
    st.hero(
        p,
        X(0, 1.0),
        0.55 * st.px,
        np.angle(up) + 0.1 * np.sin(2 * t),
        t,
        st.look(st.node[st.s.ship[2], f], f),
    )
    g = np.linspace(0, 6.1, 26)
    poly(p, X(3.9 * np.cos(g), 0.02 + 0.55 * np.sin(g)), 30, LIL, 8, np.angle(up))
    p.stroke(
        X(np.linspace(-3.2, 3.2, 20), 0.33 - 0.02 * np.linspace(-3.2, 3.2, 20) ** 2),
        9,
        PNK,
        dry=0.2,
    )
    for k in range(9):
        x = np.linspace(-3.3, 3.3, 9)[k]
        q = X(x, -0.05 - 0.22 * (1 - (x / 3.9) ** 2))
        p.blob(q, 15, YEL if (k + int(6 * t)) % 3 else RED, w=11)
        p.ring(q, 15, 4.5, INK)


def paint_octopus(st, p, f, t):
    for x, y, s in zip(st.sx[:46], st.sy, st.sp):
        z = x + 8 * np.sin(3 * t * s + x) + 1j * ((y + 90 * s * t) % W)
        p.ring(z, 6 + 9 * s, 3.6, WHT)
        p.line(z + 3 * (1j - 1), z + 5 * (1j - 0.2), 3, WHT, n=3)
    for k in range(5):
        z = (
            (150 * k * 1.7 + 70 * (1 + 0.3 * k) * t * (-1) ** k) % (W + 200)
            - 100
            + 1j * (150 + 190 * k + 14 * np.sin(2 * t + k))
        )
        fish(p, z, (-1) ** k + 0j, CC[(3 * k + 5) % 8], 40)
    for x in range(30, W, 95):
        p.stroke(
            x
            + 14 * np.sin(np.linspace(0, 5, 10) + 2 * t + x)
            + 1j * np.linspace(10, 110 + 40 * np.sin(x), 10),
            13,
            GRN * 0.8,
            dry=0.1,
            taper=0.7,
        )
    st.smears(p, f)
    for j, A in enumerate(st.s.arms):
        z = curve(list(st.Z(st.node[[st.s.c] + A, f])), 60)
        w = np.linspace(50, 17, 60)
        for g_c, ex in ((INK, 12), (ORA if j % 2 else col("#e8562a"), 0)):
            for q in range(0, 56, 4):
                p.stroke(z[q : q + 7], w[q] + ex, g_c, dry=0, jit=0.03)
    st.springs(p, f, "coil", 4.2, 4, 9, YEL)
    for j, A in enumerate(st.s.arms):
        for i, n in enumerate(A[1:]):
            r_ = 13 - 1.1 * i
            p.blob(st.Z(st.node[n, f]), r_, PNK, w=8)
            p.ring(st.Z(st.node[n, f]), r_, 3.6, INK)
            p.blob(st.Z(st.node[n, f]), 3, INK, w=4)
    st.things(p, f, 0.42, 0)
    c = st.Z(st.node[st.s.c, f])
    X = lambda x, y: c + st.px * (x + 1j * y) * np.exp(0.08j * np.sin(2 * t))
    poly(
        p,
        curve(
            [
                X(-1.0, -0.7),
                X(-1.25, 0.2),
                X(-1.35, 1.2),
                X(-0.7, 2.1),
                X(0.1, 2.3),
                X(0.9, 2.0),
                X(1.4, 1.1),
                X(1.25, 0.2),
                X(1.0, -0.7),
                X(0, -1.0),
                X(-1.0, -0.7),
            ],
            44,
        ),
        38,
        col("#e8562a"),
        8,
        0.3,
    )
    for x, y, r_ in ((-0.7, 1.75, 0.16), (0.2, 2.0, 0.13), (0.85, 1.6, 0.18), (-1.05, 0.9, 0.1)):
        p.blob(X(x, y), r_ * st.px, YEL, w=10)
    st.hero(p, X(0, 0.45), 1.02 * st.px, 0.08 * np.sin(2 * t), t, st.look(st.node[st.s.c, f], f))
    st.formulas(p, t, ((1, 0.15, 0.95, 40), (2, 0.82, 0.95, 40)), [WHT])


def paint_tree(st, p, f, t):
    st.snow(p, t, 12)
    r = p.r
    for k, ((a, b), lk) in enumerate(
        zip(st.s.edges, st.s.look)
    ):  # fir branches: brush marks hanging from every spring
        if lk != "coil":
            continue
        A_, B_ = st.Z(st.node[a, f]), st.Z(st.node[b, f])
        sw = 0.5 * np.sin(2 * t + k)
        for u in (0.12, 0.32, 0.52, 0.72, 0.92):
            o = A_ + (B_ - A_) * u
            d = (o.real - st.Z(st.node[0, f]).real) / 420
            L = r.uniform(30, 48)
            p.stroke(
                [o, o + L * (0.35 * d + 0.05 * sw - 0.5j), o + L * (d + 0.12 * sw - 1j)],
                r.uniform(13, 20),
                [GRN * 0.55, GRN * 0.8, TUR * 0.6, GRN * 1.05][(k + int(u * 9)) % 4],
                dry=0.35,
            )
    for k, (a, b) in enumerate(st.s.edges):
        if st.s.look[k] == "coil":
            spring(p, st.Z(st.node[a, f]), st.Z(st.node[b, f]), st.rest[k], 3.4, 4, 8, YEL)
        else:
            p.line(st.Z(st.node[a, f]), st.Z(st.node[b, f]), 9, BRN * 0.7, n=5)
    for n in range(1, len(st.node) - 1):
        bauble(p, st.Z(st.node[n, f]), st.s.size[n] * st.px * 0.95, CC[(n * 5) % 8], WHT)
    q = st.Z(st.node[len(st.node) - 1, f])
    up = st.Z(st.node[st.s.edges[-1][0], f]) - q
    X = lambda x, y: q + 52 * (x + 1j * y) * (up / abs(up)) / 1j
    poly(p, [X(-0.95, 0.75), X(0.95, 0.75), X(0.65, -0.85), X(-0.65, -0.85)], 15, RED * 0.85, 6)
    p.line(X(-1.05, 0.75), X(1.05, 0.72), 13, YEL, n=6)
    st.smears(p, f, 9, 60)
    for i, n in enumerate(st.pend):
        st.rods(p, n, f, 4.5)
        u = st.unit(n, f)
        q = st.Z(st.J[n][-1, f])
        [fish, mushroom, sausage][i % 3](p, q, u, [ORA, RED, RED, TUR, YEL][i % 5], 0.40 * st.px)
    c = st.Z(st.node[0, f])
    for k in range(12):
        a = k * np.pi / 6 + 0.5 * t
        p.stroke(
            [c + 46 * np.exp(1j * a), c + (92 + 12 * np.sin(7 * t + k)) * np.exp(1j * a)],
            17,
            YEL if k % 2 else ORA,
            dry=0.1,
            taper=0.85,
        )
    face(
        p, c, 50, 0.12 * np.sin(2 * t), 0.22 + 0.12 * np.sin(3 * t), 1, st.look(st.node[0, f], f), t
    )


def paint_garland(st, p, f, t):
    for x in range(-1, 7):  # crude wallpaper flowers
        for y in range(6):
            q = 95 + 180 * x + 90 * (y % 2) + 1j * (120 + 185 * y)
            for k in range(5):
                p.blob(q + 17 * np.exp(1.2566j * k), 9, [RED * 0.8, LIL][(x + y) % 2], w=8, a=0.5)
            p.blob(q, 7, YEL, w=6, a=0.6)
    st.smears(p, f, 10, 70)
    for k, (a, b) in enumerate(st.s.edges):
        spring(p, st.Z(st.node[a, f]), st.Z(st.node[b, f]), st.rest[k], 4.6, 4, 10, GRN)
    for n in range(len(st.node)):
        bauble(
            p,
            st.Z(st.node[n, f]),
            st.s.size[n] * st.px * (1.05 if st.s.size[n] < 0.2 else 1.2),
            CC[(n * 3) % 8],
            WHT,
        )
    for i, n in enumerate(st.pend):
        st.rods(p, n, f, 4.5)
        u = st.unit(n, f)
        q = st.Z(st.J[n][-1, f])
        kind = i % 4
        if kind == 3:
            face(
                p,
                q,
                0.40 * st.px,
                np.angle(u) + np.pi / 2,
                0.22 + 0.15 * np.sin(4 * t + i),
                i // 2,
                st.look(st.J[n][0, f], f),
                t,
            )
        else:
            [fish, sausage, mushroom][kind](p, q, u, [TUR, RED, RED, ORA, BLU][i % 5], 0.47 * st.px)


def paint_sleigh(st, p, f, t):
    st.snow(p, t, 190)
    for L_, (c, base, am, speed, sd) in enumerate(
        (("#a9bfe0", 330, 60, 60, 1), ("#cfdcec", 235, 46, 130, 2), ("#f4f1e6", 130, 30, 250, 3))
    ):
        rr_ = np.random.default_rng(sd)
        hy = (
            lambda x: base
            + am * np.sin(0.0065 * (x + speed * t) + sd)
            + 0.4 * am * np.sin(0.017 * (x + speed * t))
        )
        wx = 1400
        xs = rr_.uniform(0, wx, 150)
        dy = rr_.uniform(0, 1, 150) ** 1.3 * (base if L_ == 2 else 150)
        for j in np.argsort(-dy)[::-1]:
            x = (xs[j] - speed * t) % wx - 150
            h = np.linspace(-70, 70, 8)
            p.stroke(
                x + h + 1j * (hy(x + h) - dy[j]),
                34,
                np.clip(col(c) * (1 - 0.22 * ((j * 7) % 5) / 5), 0, 1),
                dry=0.3,
                jit=0.03,
            )
        x = np.arange(-20, W + 40, 24.0)
        p.stroke(x + 1j * (hy(x) + 14), 4, INK, a=0.8, dry=0)
    G = st.s.deer + [st.s.sled]
    P_ = lambda g, k: st.Z(st.node[g[k], f])
    for k, (a, b) in enumerate(st.s.edges):
        if st.s.look[k] == "rein":
            p.stroke(
                curve(
                    [
                        st.Z(st.node[a, f]),
                        (st.Z(st.node[a, f]) + st.Z(st.node[b, f])) / 2 - 16j,
                        st.Z(st.node[b, f]),
                        st.Z(st.node[b, f]),
                    ],
                    14,
                ),
                6,
                RED * 0.8,
                dry=0.05,
            )
    for m, g in enumerate(G[:3]):
        fur = [BRN * 1.15, ORA * 0.75, FLESH * 0.85][m]
        for k in "abce":
            n = g[k]
            for j in (0, 1):
                p.stroke(
                    [
                        st.Z(st.J[n][j, f]),
                        st.Z((st.J[n][j, f] + st.J[n][j + 1, f]) / 2),
                        st.Z(st.J[n][j + 1, f]),
                    ],
                    15 - 4 * j,
                    INK,
                    dry=0,
                )
                p.stroke(
                    [
                        st.Z(st.J[n][j, f]),
                        st.Z((st.J[n][j, f] + st.J[n][j + 1, f]) / 2),
                        st.Z(st.J[n][j + 1, f]),
                    ],
                    9 - 3 * j,
                    fur,
                    dry=0,
                )
            p.blob(st.Z(st.J[n][2, f]), 10, INK, w=8)
        poly(p, [P_(g, "C"), P_(g, "N") + 14j, P_(g, "H"), P_(g, "e")], 16, fur, 5, 0.8)
        m_ = (P_(g, "R") + P_(g, "C") + P_(g, "a") + P_(g, "e")) / 4
        o = lambda k: m_ + (P_(g, k) - m_) * 1.28
        body = curve(
            [o("a"), o("R"), o("D"), o("C"), o("e"), o("b") * 0.5 + o("c") * 0.5, o("a")], 30
        )
        poly(p, body, 20, fur, 6, np.angle(P_(g, "C") - P_(g, "R")))
        for d in (0.25, 0.5, 0.75):
            p.blob(o("R") * (1 - d) + o("e") * d, 7, WHT, w=7)
        p.stroke([o("R"), P_(g, "T"), P_(g, "T") + 8j], 10, WHT, dry=0.1)
        h, a_, b_ = P_(g, "H"), P_(g, "A"), P_(g, "B")
        for q, s in ((a_, -1), (b_, 1)):
            p.stroke([h + 12j, (h + q) / 2 + 6 * s, q], 7, YEL * 0.85, dry=0)
            v = (q - h) * 0.38
            p.line(h + v * 1.3, h + v * 1.3 + abs(v) * (s * 0.9 + 0.5j), 6, YEL * 0.85, n=4)
            p.line(h + v * 2, h + v * 2 + abs(v) * (-s * 0.6 + 0.5j), 5, YEL * 0.85, n=4)
        face(
            p,
            h,
            33,
            np.angle(P_(g, "O") - h) + 0.35,
            0.2 + 0.16 * np.sin(6 * t + 2 * m),
            [3, 1, 5][m],
            np.exp(0.2j),
            t,
        )
        p.blob(P_(g, "O"), 12, RED if m == 2 else INK, w=9)
        p.ring(P_(g, "O"), 12, 3.5, INK)
    g = G[3]
    for a, c in (("u", BLU), ("f", GRN)):  # flying gifts
        n = g[a]
        for j in range(1, len(st.J[n])):
            p.line(st.Z(st.J[n][j - 1, f]), st.Z(st.J[n][j, f]), 5, INK, n=4)
        for j in range(1, len(st.J[n])):
            q = st.Z(st.J[n][j, f])
            e = st.J[n][j, f] - st.J[n][j - 1, f]
            e = e / abs(e) * 24
            poly(
                p,
                [q + e * (1 + 1j), q + e * (-1 + 1j), q + e * (-1 - 1j), q + e * (1 - 1j)],
                13,
                CC[(j * 3 + (a == "f")) % 8],
                5,
            )
            p.line(q - e, q + e, 7, WHT, n=4)
            p.line(q - 1j * e, q + 1j * e, 7, WHT, n=4)
    for a, b in ("fj", "gk", "hl", "im"):
        p.line(P_(g, a), P_(g, b), 6, INK, n=4)
    p.stroke(
        curve([P_(g, "j") - 14, P_(g, "k"), P_(g, "l"), P_(g, "m"), P_(g, "m") + 18 + 26j], 24),
        13,
        YEL * 0.9,
        dry=0,
    )
    p.stroke(
        curve([P_(g, "j") - 14, P_(g, "k"), P_(g, "l"), P_(g, "m"), P_(g, "m") + 18 + 26j], 24)
        - 8j,
        4,
        INK,
        dry=0,
    )
    s = P_(g, "s")
    poly(p, s + 58 * np.exp(1j * np.linspace(0, 6, 14)) * (0.85 + 0j), 24, RED, 6)
    poly(
        p,
        [
            P_(g, "u") + 12j - 10,
            P_(g, "v") + 6j,
            P_(g, "P") + 4j,
            P_(g, "w") + 4j,
            P_(g, "y") + 10j,
            P_(g, "z") + 14j,
            P_(g, "z") + 22,
            P_(g, "i") + 14 - 8j,
            P_(g, "h") - 14j,
            P_(g, "g") - 14j,
            P_(g, "f") - 14 - 10j,
        ],
        22,
        RED * 0.72 + LIL * 0.15,
        7,
    )
    p.stroke(
        curve([P_(g, "u"), P_(g, "v") - 12j, P_(g, "w") - 12j, P_(g, "y"), P_(g, "z")], 24),
        8,
        YEL,
        dry=0.1,
    )
    h = P_(g, "t") + 8j
    up = P_(g, "o") - s
    up /= abs(up)
    face(
        p,
        h,
        44,
        np.angle(up) - np.pi / 2,
        0.25 + 0.15 * np.sin(4 * t),
        0,
        st.look(st.node[g["t"], f], f),
        t,
    )
    X = lambda x, y: h + 44 * (x + 1j * y) * up / 1j
    for x in np.linspace(-0.8, 0.8, 9):
        p.stroke(
            [
                X(x, -0.55 - 0.15 * (1 - abs(x))),
                X(x * 1.05, -1.1),
                X(x * 0.8, -1.75 + 0.5 * abs(x)),
            ],
            15,
            WHT * (0.9 + 0.1 * (abs(x) < 0.4)),
            dry=0.25,
        )
    poly(
        p,
        [
            X(-1.0, 0.62),
            X(1.0, 0.62),
            X(0.55, 1.5),
            X(-0.5 - 0.5 * np.sin(3 * t) * 0.4, 2.0),
            X(-1.25, 1.45),
            X(-0.75, 1.35),
        ],
        17,
        RED,
        6,
    )
    p.line(X(-1.1, 0.66), X(1.1, 0.66), 17, WHT, n=7)
    p.blob(X(-1.3, 1.4), 13, WHT, w=9)


def paint_dance(st, p, f, t):
    c = st.Z(st.node[0, f])
    for k in range(26):
        a = 2 * np.pi * k / 26 + 0.12 * t
        q = (1 + 1j) * W / 2 + 505 * np.exp(1j * a)
        p.blob(q, 17, [YEL, WHT, BLU][k % 3], w=11)
        p.ring(q, 17, 3.5, INK)
    st.smears(p, f, 13)
    for k, (a, b) in enumerate(st.s.edges):
        spring(
            p,
            st.Z(st.node[a, f]),
            st.Z(st.node[b, f]),
            st.rest[k],
            5 if st.s.look[k] == "web" else 4,
            9,
            15 if st.s.look[k] == "web" else 11,
            YEL if st.s.look[k] == "web" else WHT,
        )
    for i, n in enumerate(st.pend):  # legs with boots, a skirt, and the head on top
        st.rods(p, n, f, 9, FACES[i % 6][0] * 0.75)
        bauble(p, st.Z(st.J[n][1, f]), 13, CC[(i + 3) % 8], WHT)
        boot(p, st.Z(st.J[n][-1, f]), st.unit(n, f), CC[i % 8], 0.33 * st.px, 1 if i % 2 else -1)
    for i, n in enumerate(st.pend):
        z = st.node[n, f]
        web = [
            st.strain(k, f) for k, e in enumerate(st.s.edges) if n in e and st.s.look[k] == "web"
        ]
        v = st.node[n, min(f + 2, st.T - 1)] - st.node[n, max(f - 2, 0)]
        face(
            p,
            st.Z(z),
            0.52 * st.px,
            np.clip(-1.6 * v.real, -0.6, 0.6),
            0.2 + 0.9 * np.mean(web),
            i,
            st.look(z, f),
            t,
        )
    face(
        p,
        c,
        0.95 * st.px,
        0.2 * np.sin(2.2 * t),
        0.22
        + 0.8
        * np.mean([st.strain(k, f) for k in range(len(st.s.edges)) if st.s.look[k] == "spoke"])
        + 0.1 * np.sin(5 * t),
        3,
        st.look(st.node[0, f], f),
        t,
    )


def paint_puppet(st, p, f, t):
    q = st.s.names
    P_ = lambda k: st.Z(st.node[q[k], f])
    sL, sR, hL, hR = (P_(k) for k in ("SL", "SR", "HL", "HR"))
    st.smears(p, f, 14)
    for k in range(9):  # curtain folds
        for sd in (0, 1):
            x = (18 + 25 * k) if not sd else W - 18 - 25 * k
            yb = 250 + 65 * k + 10 * np.sin(1.5 * t + k)
            p.stroke(
                curve([x + 1j * W, x + 5 + 0.5j * (W + yb), x - 4 + 1j * yb, x + 1j * yb], 12),
                24,
                [RED * 0.55, RED * 0.85, RED * 0.7][k % 3],
                dry=0.08,
            )
    bar = [P_("TL") - 40, (P_("TL") + P_("TR")) / 2, P_("TR") + 40]
    p.stroke(bar, 26, INK, dry=0)
    p.stroke(bar, 17, BRN * 1.3, dry=0.02)
    E_ = {
        l: [(a, b, k) for k, ((a, b), lk) in enumerate(zip(st.s.edges, st.s.look)) if lk == l]
        for l in ("string", "neck")
    }
    for a, b, k in E_["string"]:
        spring(p, st.Z(st.node[a, f]), st.Z(st.node[b, f]), st.rest[k], 5, 13, 13, WHT)
    for j, (n, c) in enumerate(((q["HL"], BLU), (q["HR"], BLU * 0.9))):  # legs
        for m in (0, 1):
            z = [
                st.Z(st.J[n][m, f]),
                st.Z((st.J[n][m, f] + st.J[n][m + 1, f]) / 2),
                st.Z(st.J[n][m + 1, f]),
            ]
            p.stroke(z, 40 - 6 * m, INK, dry=0)
            p.stroke(z, 30 - 6 * m, c, dry=0.03)
        p.blob(st.Z(st.J[n][1, f]), 19, c, w=14)
        boot(p, st.Z(st.J[n][2, f]), st.unit(n, f), INK + RED * 0.3, 0.5 * st.px, 1 if j else -1)
    o = (sL + sR + hL + hR) / 4
    g_ = lambda z, s: o + (z - o) * s
    body = curve(
        [
            g_(sL, 1.15),
            g_((sL + sR) / 2, 1.1) + 10j,
            g_(sR, 1.15),
            g_((sR + hR) / 2, 1.0),
            g_(hR, 1.25),
            g_((hL + hR) / 2, 1.2),
            g_(hL, 1.25),
            g_((sL + hL) / 2, 1.0),
            g_(sL, 1.15),
        ],
        40,
    )
    poly(p, body, 30, WHT * 0.95, 7, 0.1)
    for u in np.linspace(0.12, 0.88, 6):
        a_, b_ = g_(sL + (sR - sL) * u, 1.0), g_(hL + (hR - hL) * u, 1.12)
        p.line(a_, b_, 9, RED, n=7, dry=0.1)
    for a, b, k in E_["neck"]:
        spring(p, st.Z(st.node[a, f]), st.Z(st.node[b, f]), st.rest[k], 6, 7, 15, YEL)
    nL, nR = q["SL"], q["SR"]
    tL, tR = st.Z(st.J[nL][2, f]), st.Z(st.J[nR][2, f])  # the accordion lives between the hands
    d = tR - tL
    L = abs(d)
    u = d / L
    v = 1j * u * (62 + 900 / (L / 10 + 10))
    K = 9
    top = [tL + d * (0.5 + j) / K * 1.0 + v * (1.0 if j % 2 else 0.84) for j in range(K)]
    bot = [tL + d * (0.5 + j) / K - v * (1.0 if j % 2 else 0.84) for j in range(K)]
    for j in range(K - 1):
        poly(
            p,
            [top[j], top[j + 1], bot[j + 1], bot[j]],
            15,
            [RED, RED * 0.65][j % 2],
            4,
            np.angle(v),
        )
    for e_, s in ((tL, -1), (tR, 1)):
        a_ = e_ + (0 if L > 60 else 0)
        poly(
            p,
            [a_ + v * 1.1, a_ + v * 1.1 + s * u * 34, a_ - v * 1.1 + s * u * 34, a_ - v * 1.1],
            15,
            TUR * 0.9,
            6,
            np.angle(v),
        )
        for y in np.linspace(-0.8, 0.8, 6):
            p.blob(a_ + s * u * 18 + v * y, 7, WHT, w=6)
    for n in (nL, nR):
        for m in (0, 1):
            z = [
                st.Z(st.J[n][m, f]),
                st.Z((st.J[n][m, f] + st.J[n][m + 1, f]) / 2),
                st.Z(st.J[n][m + 1, f]),
            ]
            p.stroke(z, 32 - 5 * m, INK, dry=0)
            p.stroke(z, 23 - 5 * m, RED * 0.9 if m == 0 else WHT, dry=0.03)
        p.blob(st.Z(st.J[n][2, f]), 21, FLESH, w=13)
        p.ring(st.Z(st.J[n][2, f]), 21, 5, INK)
    n_, h = st.node[q["M"], f], st.node[q["H"], f]
    gap = 0.24 + 0.9 * (L / st.px / 1.35 - 1) * 0.3
    a_ = np.angle(h - n_) - np.pi / 2
    hz = st.Z(h) + 26 * 1j
    face(p, hz, 98, 0.8 * a_, np.clip(gap, 0.1, 0.42), 3, st.look(h, f), t)
    X = lambda x, y: hz + 98 * (x + 1j * y) * np.exp(0.8j * a_)
    poly(
        p,
        [X(-1.15, 0.78), X(1.2, 0.84), X(0.85, 1.55), X(-0.7, 1.62)],
        26,
        INK * 1.6 + BLU * 0.15,
        7,
    )
    p.line(X(-1.25, 0.78), X(1.45, 0.84), 20, INK, n=7)
    fl = X(0.72, 1.2)
    for k in range(5):
        p.blob(fl + 17 * np.exp(1.2566j * k), 11, RED, w=9)
    p.blob(fl, 8, YEL, w=7)
    _candles(
        p, t, ((60, 96, 40, WHT), (124, 66, 38, RED), (956, 70, 40, GRN), (1020, 104, 40, WHT))
    )


def _net_curve(st, nodes, f, n=40):
    return curve(st.Z(st.node[nodes, f]), n)


def paint_wormhole(st, p, f, t):
    G = st.s.grid
    for x, y, s in zip(st.sx, st.sy, st.sp):
        c, r = x + 1j * y, 3 + 4 * s * abs(np.sin(2 * t * s + x))
        p.line(c - r, c + r, 3.2, WHT, n=3)
        p.line(c - 1j * r, c + 1j * r, 3.2, YEL, n=3)
    top, bottom = [q[4] for q in G], [q[0] for q in G]
    hi, lo = _net_curve(st, top, f, 31), _net_curve(st, bottom, f, 31)
    for i in range(30):  # by columns: the outline is not convex
        u = np.linspace(0, 1, 7)[:, None]
        z = (hi[i] + (lo[i] - hi[i]) * u + (hi[i + 1] - hi[i]) * 0.5).ravel()
        p.stroke(
            z, abs(hi[i + 1] - hi[i]) + 9, col(["#120d2c", "#1b1440", "#0e1030"][i % 3]), dry=0.05
        )
    for j in range(5):  # the fabric glows towards the throat
        z = _net_curve(st, [q[j] for q in G], f)
        p.stroke(z, 9, [VIO, BLU, TUR, BLU, VIO][j], dry=0.15, a=0.8)
    st.smears(p, f)
    st.springs(p, f, "net", 3.4, 6, 8, [TUR, PNK, WHT])
    middle = st.Z(st.node[[q[2] for q in G], f])
    height = np.array([abs(st.node[q[4], f] - st.node[q[0], f]) for q in G])
    for k in range(4):  # loot falls through the bridge
        u = (0.085 * t + k / 4) % 1
        x = 2.4 + 5.2 * u
        z = np.interp(x, range(11), middle.real) + 1j * np.interp(x, range(11), middle.imag)
        size = 0.34 * np.interp(x, range(11), height) / 1.7
        THINGS[(2 * k + int(0.085 * t + k / 4)) % 9](
            p, z, np.exp(1j * (3 * u + 1.5 * t + k)), CC[k + 2], np.clip(size, 0.20, 0.5) * st.px
        )
    for n in top + bottom:
        bauble(p, st.Z(st.node[n, f]), 9, CC[n % 8], WHT)
    for q, c in ((G[0], ORA), (G[-1], TUR)):  # the two horizons
        z = _net_curve(st, q, f)
        ring = np.concatenate(
            [
                z - 26 * np.sin(np.linspace(0, np.pi, len(z))),
                z[::-1] + 26 * np.sin(np.linspace(0, np.pi, len(z))),
            ]
        )
        p.stroke(ring, 24, INK, dry=0)
        p.stroke(ring, 14, c, dry=0.05)
    st.things(p, f, 0.32, 2)
    for i, side in ((1, -1), (9, 1)):  # an entangled pair: one looks away, both speak together
        c = st.node[[G[i][1], G[i][2], G[i][3]], f].mean()
        look = st.look(c, f)
        st.hero(p, st.Z(c), 1.0 * st.px, side * 0.12 * np.sin(1.7 * t), t, side * abs(look) + 0j)
    st.formulas(
        p,
        t,
        ((0, 0.5, 0.90, 46), (1, 0.5, 0.78, 42), (2, 0.5, 0.20, 42), (3, 0.5, 0.09, 42)),
        [WHT, YEL, PNK],
    )


def paint_branes(st, p, f, t):
    st.smears(p, f)
    for k, (a, b) in enumerate(st.s.sheets):
        front, back = _net_curve(st, a, f, 50), _net_curve(st, b, f, 50)
        c = [LIL, TUR][k]
        poly(p, np.concatenate([front, back[::-1]]), 30, c, 8, 1.5)
        for u in (0.3, 0.6):
            p.stroke(front + (back - front) * u, 6, np.clip(c * 1.45, 0, 1), dry=0.4)
        for i in range(2, 48, 4):
            p.line(front[i], front[i] + (back[i] - front[i]) * 0.22, 3.4, INK, n=3)
        for n in a[1:-1:2]:
            bauble(p, st.Z(st.node[n, f]), 11, CC[n % 8], WHT)
    st.springs(p, f, "string", 4.5, 10, 11, WHT)
    for k, line in enumerate(st.s.open):
        z = _net_curve(st, line, f)
        p.stroke(z, 17, INK, dry=0)
        p.stroke(z, 11, [RED, BLU, GRN, HOT][k], dry=0.03)
    st.springs(p, f, "open", 3.6, 5, 11, YEL)
    for k, line in enumerate(st.s.open):
        for n in (line[0], line[-1]):  # the ends are glued to the branes
            p.blob(st.Z(st.node[n, f]), 19, YEL, w=13)
            p.ring(st.Z(st.node[n, f]), 19, 5, INK)
        q = st.node[line[2 if k < 2 else 3], f]
        face(
            p,
            st.Z(q),
            0.36 * st.px,
            0.25 * np.sin(2 * t + k),
            0.2 + 0.13 * np.sin(4 * t + k),
            k + 1,
            st.look(q, f),
            t,
        )
    st.things(p, f, 0.36, 5)
    c = st.node[0, f]
    st.hero(p, st.Z(c), 1.12 * st.px, 0.1 * np.sin(1.7 * t), t, st.look(c, f))
    st.formulas(p, t, ((0, 0.5, 0.955, 44), (1, 0.5, 0.345, 42)), [INK], 4.6)


def paint_rose(st, p, f, t):
    st.commas(p, t, YEL, 60)
    st.smears(p, f)
    for i, L in enumerate(st.s.petals):
        z = st.Z(st.node[L, f])
        path = CubicSpline(np.arange(11), np.append(z, z[0]), bc_type="periodic")(
            np.linspace(0, 10, 61)
        )
        c = CC[(i * 3) % 8]
        poly(p, path[:-1], 26, np.clip(c * 0.75 + 0.25, 0, 1), 0, np.angle(z[5] - z[0]))
        for u in np.linspace(3, 27, 11):  # rulings make the petal look folded
            a, b = path[int(u)], path[60 - int(u)]
            p.stroke(
                curve([a, (a + b) / 2 + 0.10 * (z[5] - z[0]) * np.sin(1.5 * t + i), b], 10),
                4,
                np.clip(c * 0.55, 0, 1),
                dry=0.2,
            )
        p.stroke(path, 19, INK, dry=0)
        p.stroke(path, 12, c, dry=0.03)
        p.stroke(path + 3 * (1j - 0.5), 3, np.ones(3), dry=0.4)
    st.springs(p, f, "rule", 3.4, 6, 9, WHT)
    st.springs(p, f, "web", 4.6, 6, 12, YEL)
    for i, L in enumerate(st.s.petals):
        for n in L[1:]:
            bauble(p, st.Z(st.node[n, f]), 10, CC[(n + i) % 8], WHT)
        q = st.node[[L[4], L[6]], f].mean()
        face(
            p,
            st.Z(q),
            0.42 * st.px,
            0.3 * np.sin(2 * t + i),
            0.2 + 0.13 * np.sin(4 * t + 2 * i),
            i,
            st.look(q, f),
            t,
        )
    st.things(p, f, 0.36, 1)
    c = st.node[0, f]
    st.hero(p, st.Z(c), 1.0 * st.px, 0.12 * np.sin(1.8 * t), t, st.look(c, f))
    st.formulas(
        p,
        t,
        ((0, 0.17, 0.955, 38), (1, 0.87, 0.955, 40), (2, 0.13, 0.05, 40), (3, 0.88, 0.05, 40)),
        [WHT, YEL],
    )


def paint_balloon(st, p, f, t):
    for k in range(5):  # clouds drift past
        x = (260 * k + (14 + 6 * k) * t) % (W + 300) - 150
        y = 330 + 150 * ((3 * k) % 5)
        for dx, dy, r in ((-52, 0, 34), (0, 16, 46), (50, 0, 36), (8, -14, 36)):
            p.blob(x + dx + 1j * (y + dy), r, WHT * (1 if dy >= 0 else 0.9), w=22)
    q = 130 + 930j
    for k in range(14):
        a = 2 * np.pi * k / 14 + 0.3 * t
        p.stroke(
            [q + 66 * np.exp(1j * a), q + (108 + 10 * np.sin(6 * t + k)) * np.exp(1j * a)],
            15,
            [YEL, ORA][k % 2],
            dry=0.1,
            taper=0.8,
        )
    face(p, q, 62, 0.1 * np.sin(t), 0.2 + 0.1 * np.sin(3 * t), 1, st.look(-3 + 3j, f), t)
    for k in range(3):  # crooked houses on the hills
        x, y = 150 + 390 * k, 70 + 22 * (k % 2)
        poly(
            p,
            [
                x - 46 + 1j * y,
                x + 40 + 1j * (y + 4),
                x + 44 + 1j * (y + 74),
                x - 42 + 1j * (y + 66),
            ],
            18,
            [WHT, PNK, YEL][k],
            5,
        )
        poly(
            p, [x - 60 + 1j * (y + 64), x + 58 + 1j * (y + 72), x + 4 + 1j * (y + 132)], 18, RED, 5
        )
        p.line(x - 6 + 1j * y, x - 6 + 1j * (y + 38), 18, BRN, n=4)
    st.smears(p, f)
    c, hull = st.Z(st.node[st.s.c, f]), st.Z(st.node[st.s.hull, f])
    n = len(hull)
    rim = CubicSpline(np.arange(n + 1), np.append(hull, hull[0]), bc_type="periodic")
    for i in range(n):  # striped gores
        z = rim(np.linspace(i, i + 1, 8))
        poly(p, [*z, c], 26, [RED, YEL, BLU, WHT, GRN, ORA, LIL][i % 7], 0, np.angle(z[4] - c))
    edge = rim(np.linspace(0, n, 90))
    p.stroke(edge, 20, INK, dry=0)
    p.stroke(edge, 12, YEL, dry=0.05)
    st.springs(p, f, "hull", 3.6, 6, 9, WHT)
    face(
        p,
        c,
        1.28 * st.px,
        0.14 * np.sin(1.6 * t),
        0.22 + 0.12 * np.sin(3 * t),
        3,
        st.look(st.node[st.s.c, f], f),
        t,
    )
    st.springs(p, f, "string", 4.6, 9, 11, BRN)
    B = st.Z(st.node[st.s.basket, f])
    mid, side = (B[0] + B[1]) / 2, (B[1] - B[0]) / abs(B[1] - B[0])
    st.hero(
        p,
        mid + 1j * side * 0.52 * st.px,
        0.84 * st.px,
        np.angle(side),
        t,
        st.look(st.node[st.s.basket[0], f], f),
    )
    poly(p, B, 24, col("#c98a45"), 8, np.angle(side))
    for u in np.linspace(0.12, 0.88, 6):
        p.line(B[0] + (B[1] - B[0]) * u, B[3] + (B[2] - B[3]) * u, 5, BRN, n=5)
    for u in (0.35, 0.68):
        p.line(B[0] + (B[3] - B[0]) * u, B[1] + (B[2] - B[1]) * u, 6, BRN, n=6)
    p.line(B[0] - 10 * side, B[1] + 10 * side, 20, INK, n=6, dry=0)
    p.line(B[0] - 8 * side, B[1] + 8 * side, 12, ORA, n=6, dry=0.05)
    st.things(p, f, 0.40, 4)
    st.formulas(p, t, ((1, 0.84, 0.955, 40), (2, 0.85, 0.30, 38)), [INK], 4.6)


def paint_stave(st, p, f, t):
    st.smears(p, f)
    for j, L in enumerate(st.s.wires):
        z = _net_curve(st, L, f, 90)
        p.stroke(z, 9, INK, dry=0)
        p.stroke(z + 1j, 4, [ORA, RED, BLU, GRN, LIL, TUR][j], dry=0.05)
    st.springs(p, f, "wire", 3.2, 4, 9, YEL)
    st.springs(p, f, "string", 4.4, 9, 10, WHT)
    for j, L in enumerate(st.s.wires):
        for q in (L[0], L[-1]):  # tuning pegs
            p.blob(st.Z(st.node[q, f]), 20, BRN, w=14)
            p.ring(st.Z(st.node[q, f]), 20, 5, INK)
        for m, i in enumerate(((3, 8, 11), (6, 12), (4, 10), (7, 11), (3, 12), (2, 8))[j]):
            q, up = st.node[L[i], f], 1 if (i + j) % 2 else -1  # notes: heads with stems and flags
            c, r = st.Z(q), 0.33 * st.px
            a, b = c + r * 0.9 * up, c + r * 0.9 * up + 1j * up * 2.6 * r
            p.line(a, b, 7, INK, n=5, dry=0)
            for d in range(1 + (i + m) % 2):
                e = b - 1j * up * 0.55 * r * d
                p.stroke(
                    curve([e, e + r * (0.6 - 0.5j * up), e + r * (0.75 - 1.2j * up)], 10),
                    9,
                    INK,
                    dry=0,
                )
            face(
                p,
                c,
                r,
                0.3 * np.sin(2.2 * t + i + j),
                0.2 + 0.15 * np.sin(5 * t + i),
                i + j,
                st.look(q, f),
                t,
            )
    st.things(p, f, 0.34, 3)
    c = st.Z(st.node[0, f])
    beat = np.exp(1j * (0.9 + 0.7 * np.sin(5 * t)))
    hand = c + (1.25 - 0.55j) * st.px
    p.line(c + (0.5 - 0.75j) * st.px, hand, 24, INK, n=5, dry=0)
    p.line(c + (0.5 - 0.75j) * st.px, hand, 15, RED, n=5, dry=0.05)
    p.line(hand, hand + 1.35 * st.px * beat, 10, INK, n=5, dry=0)
    p.line(hand, hand + 1.33 * st.px * beat, 5, WHT, n=5, dry=0)
    p.blob(hand, 17, FLESH, w=12)
    p.ring(hand, 17, 4.5, INK)
    st.hero(p, c, 1.0 * st.px, 0.14 * np.sin(2.5 * t), t, st.look(st.node[0, f], f))
    st.formulas(
        p,
        t,
        ((0, 0.21, 0.545, 36), (1, 0.86, 0.545, 36), (2, 0.18, 0.445, 36), (3, 0.86, 0.445, 36)),
        [INK],
        4.6,
    )


# --------------------------------------------------------------------------- #
# Painting: single-day festivals                                              #
# --------------------------------------------------------------------------- #


def _body(st, p, L, f, c, w=26, rim=YEL):
    """A filled elastic outline with its springs showing along the edge."""
    z = _outline(st, L, f)
    poly(p, z[:-1], w, c, 0)
    p.stroke(z, 17, INK, dry=0)
    p.stroke(z, 9, np.clip(rim, 0, 1), dry=0.05)
    return z


def _heartlet(p, q, u, c, r):
    X = upright(q, u, r)
    P = _heart(24, 1.0)
    poly(p, X(P[:, 0], P[:, 1]), r * 0.3, HOT if c[2] > 0.4 else RED, 4)
    p.line(X(-0.55, 0.55), X(-0.3, 0.75), r * 0.16, WHT, n=4)


def _egg(p, q, u, c, r):
    X = upright(q, u, r)
    P = _oval(20, 0.75, 1.0, 0.14)
    poly(p, X(P[:, 0], P[:, 1]), r * 0.3, c, 4)
    for y in (-0.35, 0.3):
        x = np.linspace(-0.65, 0.65, 9)
        p.stroke(X(x, y + 0.1 * (-1) ** np.arange(9)), r * 0.13, WHT, dry=0.05)


def _bat(p, q, u, c, r):
    X = upright(q, u, r)
    wing = ((0.2, 0.3), (0.8, 0.7), (1.6, 0.3), (1.2, 0.1), (0.95, -0.25), (0.6, -0.1), (0.2, -0.4))
    for m in (-1, 1):
        poly(p, [X(m * x, y) for x, y in wing], r * 0.24, VIO * 0.6, 3)
        poly(p, [X(m * 0.1, 0.4), X(m * 0.3, 0.8), X(m * 0.4, 0.3)], r * 0.15, INK, 2)
    p.blob(q, r * 0.45, INK, w=r * 0.3)
    for m in (-1, 1):
        p.blob(X(m * 0.18, 0.12), r * 0.12, YEL, w=r * 0.1)


def _coin(p, q, u, c, r):
    p.blob(q, r * 0.7, YEL, w=r * 0.4)
    p.ring(q, r * 0.7, 5, INK)
    p.ring(q, r * 0.45, 4, ORA)


def _starlet(p, q, u, c, r):
    a = np.angle(u) + np.pi * np.arange(10) / 5
    z = q + r * np.where(np.arange(10) % 2, 0.45, 1.05) * np.exp(1j * a)
    poly(p, z, r * 0.3, YEL, 4)


def _flower(p, z, r, c, turn=0.0, heart=YEL):
    for a in turn + 2 * np.pi * np.arange(6) / 6:
        p.stroke([z + 0.3 * r * np.exp(1j * a), z + r * np.exp(1j * a)], r * 0.62, c, dry=0.15)
    p.blob(z, r * 0.38, heart, w=r * 0.3)


def paint_valentine(st, p, f, t):
    for x, y, v in zip(st.sx[:22], st.sy, st.sp):  # little hearts float up
        q = x + 14 * np.sin(2 * t + x) + 1j * ((y + 60 * v * t) % W)
        P = _heart(12, 13 + 9 * v)
        p.stroke(
            q + np.append(P[:, 0], P[0, 0]) + 1j * np.append(P[:, 1], P[0, 1]), 5, WHT, dry=0.2
        )
    st.smears(p, f)
    st.springs(p, f, "string", 4.8, 9, 11, WHT)
    c = st.Z(st.node[st.s.hubs[0], f])
    a = 0.35 + 0.08 * np.sin(2 * t)
    A = lambda x, y: c + st.px * (x + 1j * y) * np.exp(1j * a)
    p.line(A(-4.1, 0), A(0, 0), 14, INK, n=6, dry=0)
    p.line(A(-4.1, 0), A(0, 0), 7, BRN * 1.3, n=6, dry=0.05)
    for x in (-4.1, -3.8, -3.5):
        for m in (-1, 1):
            p.line(A(x, 0), A(x - 0.4, 0.42 * m), 11, TUR, n=4, dry=0.1)
    for i, L in enumerate(st.s.skins):
        z = _body(st, p, L, f, [RED, HOT, HOT][i], 30 if i == 0 else 20, PNK)
        m = st.Z(st.node[st.s.hubs[i], f])
        p.stroke(
            m + 0.8 * (z[len(z) * 78 // 100 : len(z) * 90 // 100] - m),
            13 if i == 0 else 7,
            WHT,
            dry=0.35,
        )
    st.springs(p, f, "loop", 3.4, 5, 8, WHT)
    p.line(A(2.0, 0), A(4.0, 0), 14, INK, n=6, dry=0)
    p.line(A(2.0, 0), A(4.0, 0), 7, BRN * 1.3, n=6, dry=0.05)
    poly(p, [A(4.7, 0), A(3.9, 0.38), A(4.1, 0), A(3.9, -0.38)], 14, YEL, 5)
    for i, h in enumerate(st.s.hubs):
        q = st.node[h, f]
        gap = _loop_gap(st, st.s.skins[i], f)
        face(
            p,
            st.Z(q),
            (0.95 if i == 0 else 0.5) * st.px,
            0.14 * np.sin(1.7 * t + i),
            gap,
            2 * i + 1,
            st.look(q, f),
            t,
        )
    st.things(p, f, 0.38, kit=[_heartlet, cake, cat, _heartlet, duck])


def _paint_egg(st, p, L, f, colours, w):
    """Bands of a pysanka, stretched between the two sides of the elastic shell."""
    base = _body(st, p, L, f, colours[0], w, INK)
    m = len(base) - 1
    side = lambda u: (base[int(round((1 - u) * m)) % m], base[int(round(u * m))])  # left, right
    size = w / 26
    row = lambda u, x: side(u)[0] + (side(u)[1] - side(u)[0]) * x
    for u, c, h in ((0.14, colours[1], 20), (0.36, colours[2], 20), (0.25, WHT, 62)):
        p.stroke(row(u, np.linspace(0.05, 0.95, 14)), h * size, c, dry=0.1)
    x = np.linspace(0.06, 0.94, 13)
    lo, hi = row(0.285, x), row(0.215, x)
    p.stroke(np.where(np.arange(13) % 2, hi, lo), 11 * size, colours[3], dry=0.03)
    for q in np.linspace(0.12, 0.88, 6):
        for u in (0.14, 0.36):
            p.blob(row(u, q), 7 * size, YEL, w=8 * size)
    return row


def paint_pysanka(st, p, f, t):
    for x0, m in ((40, 1), (W - 40, -1)):  # willow twigs
        for k in range(3):
            tip = x0 + m * (90 + 90 * k) + 14 * np.sin(1.3 * t + k) + 1j * (560 - 90 * k)
            z = curve(
                [x0 + 60j, x0 + m * 20 + 280j, (x0 + tip.real) / 2 + 1j * (tip.imag - 60), tip], 16
            )
            p.stroke(z, 8, BRN, dry=0.1)
            for i in range(5, 16, 2):
                p.blob(z[i] + (9 if i % 4 == 1 else -9), 13, WHT * 0.93, w=12)
    st.smears(p, f)
    st.springs(p, f, "string", 4.8, 9, 11, BRN)
    sets = ([RED, YEL, GRN, INK], [BLU, ORA, YEL, RED], [GRN, PNK, ORA, VIO])
    for i, L in enumerate(st.s.skins):
        row = _paint_egg(st, p, L, f, sets[i], 26 if i == 0 else 13)
        if i == 0:
            for q in np.linspace(0.2, 0.8, 4):  # flowers near the blunt end
                _flower(p, row(0.425, q), 20, WHT, t * 0.5, ORA)
            _flower(p, row(0.075, 0.5), 24, YEL, -t * 0.5, RED)
    st.springs(p, f, "loop", 3.4, 5, 8, YEL)
    q = st.node[st.s.hubs[0], f]
    face(
        p,
        st.Z(q) - 0.45j * st.px,
        0.8 * st.px,
        0.14 * np.sin(1.7 * t),
        _loop_gap(st, st.s.skins[0], f),
        1,
        st.look(q, f),
        t,
    )
    st.things(p, f, 0.42, kit=[duck, _egg, sausage, _egg, duck])


def paint_pumpkin(st, p, f, t):
    for x0, y0, a0 in ((0, W, -np.pi / 2), (W, W, np.pi)):  # cobwebs in the corners
        rays = a0 + np.linspace(0.05, np.pi / 2 - 0.05, 5)
        for a in rays:
            p.line(x0 + 1j * y0, x0 + 1j * y0 + 290 * np.exp(1j * a), 3.2, WHT * 0.85, n=5)
        for R in (80, 150, 220, 285):
            z = [x0 + 1j * y0 + R * np.exp(1j * a) for a in rays]
            for a, b in zip(z, z[1:]):
                p.stroke(
                    curve([a, 0.5 * (a + b) * 0.93 + 0.07 * (x0 + 1j * y0), b], 8), 3, WHT * 0.85
                )
    st.smears(p, f)
    st.springs(p, f, "string", 4.6, 9, 11, LIL)
    L = st.s.skins[0]
    c, z = st.Z(st.node[st.s.hubs[0], f]), _outline(st, L, f)
    p.stroke(curve([z[0] - 10j, z[0] + 6 + 34j, z[0] + 40 + 66j], 10), 34, INK, dry=0)
    p.stroke(curve([z[0] - 10j, z[0] + 6 + 34j, z[0] + 40 + 66j], 10), 23, GRN * 0.8, dry=0.05)
    _body(st, p, L, f, ORA, 32, ORA * 0.6)
    m = len(z) - 1
    for u in (0.12, 0.3, 0.5, 0.7, 0.88):  # ribs squeeze together with the shell
        k = int(0.25 * m)
        side = z[(m - k) % m] + (z[k] - z[(m - k) % m]) * u
        top, bottom = z[0] + 0.5 * u * (z[4] - z[0]), z[m // 2]
        bulge = side + 0.35 * (side - c)
        p.stroke(
            curve([top, 0.5 * (top + bulge), bulge, 0.5 * (bottom + bulge), bottom], 22),
            6,
            ORA * 0.6,
            dry=0.3,
        )
    glow = np.clip(YEL * (0.93 + 0.07 * np.sin(13 * t)), 0, 1)
    g = _loop_gap(st, L, f)
    X = lambda x, y: c + st.px * (x + 1j * y) * np.exp(0.12j * np.sin(1.7 * t))
    gaze = st.look(st.node[st.s.hubs[0], f], f)
    for s_ in (-1, 1):
        poly(p, [X(s_ * 0.35, 0.3), X(s_ * 1.5, 0.45), X(s_ * 0.95, 1.2)], 20, glow, 7)
        p.blob(X(s_ * 0.93, 0.6) + 11 * gaze, 14, INK, w=12)
    poly(p, [X(-0.22, -0.1), X(0.22, -0.1), X(0, 0.32)], 12, glow, 6)
    x = np.linspace(-1.6, 1.6, 13)
    up = -0.55 + 0.16 * x**2 - 0.2 * (np.arange(13) % 4 == 2)
    low = -0.85 - 0.9 * g + 0.25 * x**2 + 0.24 * (np.arange(13) % 4 == 0)
    poly(p, [*X(x, np.maximum(up, low + 0.04)), *X(x[::-1], low[::-1])], 18, glow, 7)
    st.springs(p, f, "loop", 3.2, 5, 8, YEL)
    for i in (1, 2):  # ghosts
        z, q = _outline(st, st.s.skins[i], f), st.node[st.s.hubs[i], f]
        n, o = len(z) - 1, st.Z(q)
        hem = z[int(0.32 * n) : int(0.68 * n)]
        wave = 24 * np.sin(np.linspace(0, 5 * np.pi, len(hem)) + 4 * t)
        poly(
            p,
            [*z[int(0.68 * n) : n], *z[: int(0.32 * n)], *(hem - 1j * (26 + wave))],
            20,
            WHT * 0.97,
            7,
        )
        d = 9 * st.look(q, f)
        for s_ in (-1, 1):
            p.blob(o + s_ * 25 + 24j + d, 14, INK, w=11, sq=1.3)
        p.blob(o - 28j + d, 12 + 22 * _loop_gap(st, st.s.skins[i], f), INK, w=12)
    st.things(p, f, 0.42, kit=[_bat, mushroom, _bat, _bat, cat])


def paint_cosmos(st, p, f, t):
    for x, y, v in zip(st.sx, st.sy, st.sp):
        c, r = x + 1j * y, 3 + 5 * v * abs(np.sin(2 * t * v + x))
        p.line(c - r, c + r, 3.2, WHT, n=3)
        p.line(c - 1j * r, c + 1j * r, 3.2, YEL, n=3)
    st.smears(p, f)
    st.springs(p, f, "string", 4.8, 11, 11, WHT)
    for i, L in enumerate(st.s.skins):
        q = st.node[st.s.hubs[i], f]
        c, R = st.Z(q), [1.25, 1.0, 1.05][i] * st.px
        belt = c + R * 1.75 * np.exp(-0.35j) * (
            np.cos(a := np.linspace(0, 2 * np.pi, 50)) + 0.28j * np.sin(a)
        )
        if i == 0:
            p.stroke(belt[:26], 17, YEL, dry=0.2)
        z = _body(st, p, L, f, [ORA, RED, TUR][i], 24, [YEL, PNK, WHT][i])
        n = len(z) - 1
        for u in (0.16, 0.36) if i != 1 else ():  # stripes that bend with the planet
            p.stroke(
                np.linspace(z[int((1 - u) * n)], z[int(u * n)], 9)[1:-1],
                13,
                [BRN * 1.4, 0, GRN][i],
                dry=0.3,
            )
        for a in (0.5, 2.4, 4.3) if i == 1 else ():
            p.ring(c + 0.68 * R * np.exp(1j * a), 11, 5, INK)
        if i == 0:
            p.stroke(belt[25:], 17, YEL, dry=0.2)
        face(
            p, c, 0.62 * R, 0.2 * np.sin(1.5 * t + i), _loop_gap(st, L, f), i + 2, st.look(q, f), t
        )
    st.springs(p, f, "loop", 3.2, 5, 8, WHT)
    st.things(p, f, 0.38, kit=[cat, _starlet, telly, cow, _starlet, donut])
    a, b = st.Z(st.node[st.s.tail, f]), st.Z(st.node[st.s.nose, f])
    e, m = (b - a) / abs(b - a) / 1j, (a + b) / 2
    X = lambda x, y: m + st.px * (x + 1j * y) * e
    for h, w, c in ((1.7, 44, RED), (1.25, 32, ORA), (0.8, 18, YEL)):
        h *= 1 + 0.2 * np.sin(19 * t + w)
        p.stroke(
            [X(0, -1.7), X(0.08 * np.sin(9 * t), -1.7 - 0.5 * h), X(0.2 * np.sin(7 * t), -1.7 - h)],
            w,
            c,
            dry=0.1,
            taper=0.9,
        )
    for s_ in (-1, 1):
        poly(p, [X(s_ * 0.6, -0.6), X(s_ * 1.35, -1.9), X(s_ * 0.5, -1.5)], 20, RED, 7)
    hull = curve(
        [
            X(-0.55, -1.7),
            X(-0.9, -0.2),
            X(-0.65, 1.2),
            X(0, 2.4),
            X(0.65, 1.2),
            X(0.9, -0.2),
            X(0.55, -1.7),
        ],
        36,
    )
    poly(p, hull, 28, WHT, 8)
    poly(p, [X(-0.6, 1.3), X(0, 2.4), X(0.6, 1.3)], 20, RED, 6)
    p.line(X(-0.72, -1.1), X(0.72, -1.1), 17, BLU, n=6, dry=0.1)
    p.blob(X(0, 0.2), 0.74 * st.px, TUR * 0.8, w=24)
    q = st.node[0, f]
    face(p, X(0, 0.15), 0.56 * st.px, np.angle(e), 0.22 + 0.12 * np.sin(4 * t), 0, st.look(q, f), t)
    p.ring(X(0, 0.2), 0.76 * st.px, 11, INK)
    p.ring(X(0, 0.2), 0.76 * st.px, 5, YEL)


def paint_pi_day(st, p, f, t):
    for k, (text, x, y, size) in enumerate(
        (
            (r"$\pi=3.14159265\ldots$", 0.5, 0.055, 46),
            (r"$e^{i\pi}=-1$", 0.13, 0.42, 48),
            (r"$S=\pi R^2$", 0.87, 0.42, 38),
        )
    ):
        formula(
            p,
            text,
            W * x + 1j * (W * y + 7 * np.sin(1.6 * t + k)),
            size,
            [YEL, WHT, PNK][k],
            0.05 * np.sin(1.1 * t + 2 * k),
            4.6,
        )
    st.smears(p, f)
    st.springs(p, f, "string", 5, 10, 12, WHT)
    parts = [(st.s.bar, RED)] + [(leg, c) for leg, c in zip(st.s.legs, (BLU, GRN))]
    for (A, B), c in parts[1:] + parts[:1]:
        a, b = _net_curve(st, A, f, 40), _net_curve(st, B, f, 40)
        poly(p, np.concatenate([a, b[::-1]]), 28, c, 11)
        for u in (0.3, 0.68):
            p.stroke(a[2:-2] + (b - a)[2:-2] * u, 6, np.clip(c * 1.5 + 0.1, 0, 1), dry=0.4)
    st.springs(p, f, "rung", 3.8, 5, 9, YEL)
    for q in [
        *st.s.bar[0],
        *st.s.bar[1],
        *st.s.legs[0][0][1:],
        *st.s.legs[0][1][1:],
        *st.s.legs[1][0][1:],
        *st.s.legs[1][1][1:],
    ]:
        bauble(p, st.Z(st.node[q, f]), 9, CC[q % 8], WHT)
    q = st.node[st.s.pie, f]
    c, r = st.Z(q), 1.05 * st.px
    a, turn = np.linspace(0, 2 * np.pi, 73), 0.5 * np.sin(0.9 * t)
    rim = c + r * (1.12 + 0.07 * np.cos(14 * a)) * np.exp(1j * (a + turn))
    poly(p, rim[:-1], 26, BRN * 1.5, 7)  # a pie, of course
    p.blob(c, r * 0.95, YEL * 0.95, w=26)
    p.ring(c, r * 0.97, 5, BRN)
    for k in range(4):
        d = np.exp(1j * (turn + k * np.pi / 4))
        p.line(c - 0.9 * r * d, c + 0.9 * r * d, 9, ORA, n=6)
    if st.person:  # Einstein was born on Pi Day
        st.hero(p, c, 0.95 * r, 0.12 * np.sin(2 * t), t, st.look(q, f))
    else:
        face(p, c, 0.68 * r, 0.15 * np.sin(2 * t), 0.2 + 0.14 * np.sin(4 * t), 3, st.look(q, f), t)
    st.things(p, f, 0.4, kit=[donut, cat, duck, mug])


def paint_shamrock(st, p, f, t):
    a = np.linspace(0.04, np.pi - 0.04, 60)
    for k, c in enumerate((RED, ORA, YEL, GRN, BLU, LIL)):
        R = 510 - 27 * k + 5 * np.sin(1.5 * t + k)
        p.stroke(W / 2 + 330j + R * np.exp(1j * a) * (1 + 0j), 27, c, dry=0.25)
    st.smears(p, f)
    z = _net_curve(st, st.s.stem, f)
    p.stroke(z, 32, INK, dry=0)
    p.stroke(z, 22, GRN * 0.75, dry=0.05)
    st.springs(p, f, "stem", 4, 5, 11, YEL)
    for i, L in enumerate(st.s.skins):
        z = _body(st, p, L, f, [GRN, GRN * 0.8, np.clip(GRN * 1.2, 0, 1)][i], 28, YEL * 0.9)
        c, tip = st.Z(st.node[0, f]), z[0]
        p.stroke([c, 0.5 * (c + tip), tip + 0.1 * (c - tip)], 7, WHT, dry=0.4)
        for u in (0.12, 0.22, 0.78, 0.88):  # veins
            v = z[int(u * (len(z) - 1))]
            p.line(c + 0.5 * (tip - c), v + 0.2 * (c - v), 5, GRN * 0.5, n=6)
    st.springs(p, f, "loop", 3.2, 5, 8, WHT)
    st.springs(p, f, "string", 4.8, 8, 11, ORA)
    for i, h in enumerate(st.s.hubs):
        q = st.node[h, f]
        face(
            p,
            st.Z(q),
            0.5 * st.px,
            0.2 * np.sin(1.8 * t + i),
            _loop_gap(st, st.s.skins[i], f),
            i + 1,
            st.look(q, f),
            t,
        )
    st.things(p, f, 0.4, kit=[_coin, mug, _coin, boot, _coin, cow])
    q, r = st.node[0, f], 1.05 * st.px
    c, rot = st.Z(q), 0.14 * np.sin(1.9 * t)
    X = lambda x, y: c + r * (x + 1j * y) * np.exp(1j * rot)
    face(p, c, r, rot, 0.24 + 0.13 * np.sin(3.5 * t), 1, st.look(q, f), t)
    poly(p, [X(-0.62, 0.85), X(-0.68, 1.95), X(0.68, 1.95), X(0.62, 0.85)], 24, GRN * 0.7, 8)
    p.line(X(-1.15, 0.85), X(1.15, 0.85), 30, INK, n=6, dry=0)
    p.line(X(-1.12, 0.85), X(1.12, 0.85), 20, GRN * 0.7, n=6, dry=0.05)
    p.line(X(-0.64, 1.12), X(0.64, 1.12), 21, INK, n=6, dry=0.05)
    p.ring(X(0, 1.12), 15, 9, YEL)


def paint_kupala(st, p, f, t):
    for x, y, v in zip(st.sx, st.sy, st.sp):
        if y > 0.42 * W:
            r = 3 + 4 * v * abs(np.sin(2 * t * v + x))
            p.line(x - r + 1j * y, x + r + 1j * y, 3.2, WHT, n=3)
            p.line(x + 1j * (y - r), x + 1j * (y + r), 3.2, YEL, n=3)
        else:  # glints on the river
            p.line(
                x - 26 * v + 8 * np.sin(2 * t + y) + 1j * y,
                x + 26 * v + 8 * np.sin(2 * t + y) + 1j * y,
                4,
                [YEL, ORA, TUR][int(9 * v) % 3],
                n=4,
            )
    p.blob(930 + 950j, 62, YEL * 0.97, w=26)
    p.ring(930 + 950j, 62, 5, ORA)
    st.smears(p, f, 9)
    c = st.Z(st.node[0, f])
    for k in range(3):  # logs
        d = 95 * np.exp(1j * (0.35 + 1.1 * k))
        p.line(c - 105j - d, c - 105j + d * 0.9, 27, INK, n=5, dry=0)
        p.line(c - 105j - d, c - 105j + d * 0.9, 18, BRN, n=5, dry=0.1)
    for h, colour in ((1.0, RED), (0.74, ORA), (0.5, YEL)):
        for k in range(-3, 4):
            H = st.px * h * (3.3 - 0.5 * abs(k)) * (1 + 0.13 * np.sin(9 * t + 2 * k))
            x, lean = 31 * k * h, 14 * np.sin(6 * t + 1.7 * k)
            p.stroke(
                [
                    c + x - 100j,
                    c + 1.1 * x + 1j * (0.35 * H - 100),
                    c + 0.8 * x + lean + 1j * (0.7 * H - 100),
                    c + 0.5 * x + 1.7 * lean + 1j * (H - 100),
                ],
                58 * h,
                colour,
                dry=0.15,
                taper=0.75,
            )
    q = st.node[0, f]
    face(
        p,
        c - 30j,
        0.62 * st.px,
        0.1 * np.sin(2 * t),
        0.24 + 0.14 * np.sin(5 * t),
        1,
        st.look(q, f),
        t,
    )
    z = _outline(st, st.s.wreath, f)
    p.stroke(z, 30, INK, dry=0.05)
    p.stroke(z, 24, GRN * 0.85, dry=0.05)
    for i in range(0, len(z) - 1, 2):  # leaves on both sides of the braid
        d = z[i + 1] - z[i]
        d /= abs(d)
        s_ = 1 if i % 4 else -1
        p.stroke(
            [z[i], z[i] + 21 * d + 21j * s_ * d, z[i] + 42 * d + 29j * s_ * d],
            16,
            [GRN, GRN * 0.65, TUR * 0.7][i % 3],
            dry=0.2,
            taper=0.7,
        )
    st.springs(p, f, "loop", 3.4, 5, 9, YEL)
    for i, n in enumerate(st.pend):  # ribbons
        J = st.Z(st.J[n][:, f])
        end = J[2] + 60 * st.unit(n, f) + 16 * np.sin(5 * t + i) * 1j * st.unit(n, f)
        p.stroke(curve([J[0], J[1], J[2], end], 20), 21, INK, dry=0)
        p.stroke(
            curve([J[0], J[1], J[2], end], 20),
            14,
            [RED, YEL, BLU, HOT, TUR, ORA, LIL][i % 7],
            dry=0.05,
        )
    for i, n in enumerate(st.s.wreath):
        z = st.Z(st.node[n, f])
        if i % 4 == 2:
            face(
                p,
                z,
                31,
                0.3 * np.sin(2 * t + i),
                0.2 + 0.13 * np.sin(4 * t + i),
                i,
                st.look(st.node[n, f], f),
                t,
            )
        else:
            _flower(
                p,
                z,
                29 + 7 * (i % 2),
                [RED, WHT, BLU, HOT, YEL][i % 5],
                0.8 * np.sin(t + i),
                [INK, YEL, WHT, YEL, BRN][i % 5],
            )


def paint_sunflower(st, p, f, t):
    for k in range(4):  # clouds
        x, y = (330 * k + (12 + 5 * k) * t) % (W + 300) - 150, 960 - 110 * ((3 * k) % 4)
        for dx, dy, r in ((-46, 0, 28), (0, 12, 38), (44, 0, 30)):
            p.blob(x + dx + 1j * (y + dy), r, WHT, w=20)
    for k in range(46):  # wheat
        x, h = 24 * k + 7 * np.sin(5 * k), 190 + 60 * np.sin(7.3 * k)
        tip = x + 26 * np.sin(1.6 * t + 0.02 * x) + 1j * h
        p.stroke(curve([x, 0.5 * (x + tip) - 5, tip], 8), 5, [ORA * 0.9, YEL * 0.8][k % 2], dry=0.2)
        for u in range(4):
            for s_ in (-1, 1):
                q = tip - 13j * u
                p.line(q, q + 9 * s_ + 14j, 7, [YEL, ORA][(k + u) % 2], n=3)
    q = st.node[0, f]
    c = st.Z(q)
    z = curve(
        [c, c.real * 0.6 + 0.4 * W / 2 + 30 * np.sin(1.4 * t) + 0.55j * c.imag, W / 2 - 20j], 24
    )
    p.stroke(z, 36, INK, dry=0)
    p.stroke(z, 26, GRN * 0.8, dry=0.05)
    for s_, i in ((-1, 14), (1, 17)):
        a = z[i]
        poly(
            p,
            [
                a,
                a + s_ * 70 + 55j,
                a + s_ * 170 + 1j * (45 + 16 * np.sin(2 * t + s_)),
                a + s_ * 95 - 12j,
            ],
            24,
            GRN,
            6,
        )
    st.smears(p, f)
    st.springs(p, f, "web", 3.8, 7, 9, WHT)
    n, disc = len(st.s.disc), st.Z(st.node[st.s.disc, f])
    tips = st.Z(st.node[st.s.tips, f])
    for i in [*range(0, n, 2), *range(1, n, 2)]:
        a, b, e = disc[i], disc[(i + 1) % n], tips[i]
        a, b = a + 0.45 * (a - b), b + 0.45 * (b - a)
        m, w = (a + b) / 2, (b - a) * 0.62
        petal = curve([a, m + 0.55 * (e - m) - w, e, m + 0.55 * (e - m) + w, b], 24)
        poly(p, petal, 22, [YEL, np.clip(YEL * 0.6 + ORA * 0.4, 0, 1)][i % 2], 6)
        p.line(m + 0.2 * (e - m), m + 0.85 * (e - m), 5, ORA, n=5)
    st.springs(p, f, "petal", 3.2, 7, 8, [BLU, ORA])
    _body(st, p, st.s.disc, f, BRN, 28, ORA)
    r = 1.45 * st.px
    for k in range(60):  # seeds in the golden-angle spiral
        p.blob(
            c + r * 0.9 * np.sqrt((k + 0.5) / 60) * np.exp(1j * (2.39996 * k + 0.3 * t)),
            6,
            INK,
            w=7,
        )
    st.springs(p, f, "loop", 3.2, 5, 8, YEL)
    face(
        p,
        c,
        0.98 * st.px,
        0.14 * np.sin(1.7 * t),
        0.24 + 0.13 * np.sin(3.5 * t),
        1,
        st.look(q, f),
        t,
    )
    st.things(p, f, 0.42, kit=[varenyk, cat, pickles, duck])


def _flea(p, q, u, c, r):
    """The flea of Micrographia."""
    X = upright(q, u, r)
    for x, d in ((-0.4, -0.35), (0.0, 0.1), (0.35, 0.45)):
        p.stroke([X(x, -0.3), X(x + d - 0.2, -0.75), X(x + d + 0.15, -1.15)], r * 0.13, INK, dry=0)
    a = np.linspace(0, 6.1, 16)
    poly(p, X(0.95 * np.cos(a), 0.62 * np.sin(a)), r * 0.28, BRN * 1.2, 4)
    for x in (-0.45, -0.1, 0.25):
        p.stroke([X(x, 0.5), X(x + 0.12, 0), X(x, -0.5)], r * 0.09, INK, dry=0.1)
    p.blob(X(0.68, 0.15), r * 0.17, WHT, w=r * 0.14)
    p.blob(X(0.72, 0.15), r * 0.08, INK, w=r * 0.08)


def _apple(p, z, r, c, t, look=None, i=0):
    a = np.linspace(0, 2 * np.pi, 26)[:-1]
    poly(p, z + r * (1 - 0.16 * np.exp(-8 * (a - np.pi / 2) ** 2)) * np.exp(1j * a), r * 0.36, c, 5)
    p.stroke([z + 0.8j * r, z + 0.1 * r + 1.35j * r], r * 0.16, BRN, dry=0.05)
    poly(
        p,
        [z + 1.05j * r, z + r * (0.45 + 1.4j), z + r * (0.8 + 1.15j), z + r * (0.4 + 1.0j)],
        r * 0.2,
        GRN,
        3,
    )
    if look is not None:
        face(
            p,
            z - 0.05j * r,
            0.66 * r,
            0.2 * np.sin(2 * t + i),
            0.2 + 0.13 * np.sin(4 * t + 2 * i),
            i,
            look,
            t,
        )


def _apple_bob(p, q, u, c, r):
    _apple(p, q, 0.8 * r, RED if c[0] > 0.6 else GRN * 1.1, 0.0)


def paint_clocks(st, p, f, t):
    st.smears(p, f)
    st.springs(p, f, "string", 4.8, 9, 11, WHT)
    a, b = (_net_curve(st, q, f, 50) for q in st.s.beam)
    poly(p, np.concatenate([a, b[::-1]]), 26, BRN * 1.25, 10)
    for u in (0.3, 0.7):
        p.stroke(a[1:-1] + (b - a)[1:-1] * u, 6, BRN * 0.7, dry=0.4)
    st.springs(p, f, "rung", 3.8, 4, 9, YEL)
    for q in (*st.s.beam[0], *st.s.beam[1]):
        bauble(p, st.Z(st.node[q, f]), 9, CC[q % 8], WHT)
    for i, n in enumerate(st.s.cases):
        z, r = st.Z(st.node[n, f]), 0.86 * st.px
        rot = 0.10 * np.sin(1.6 * t + 2 * i)
        X = lambda x, y: z + r * (x + 1j * y) * np.exp(1j * rot)
        c = [RED, BLU, GRN, LIL][i]
        poly(p, [X(-0.85, -0.7), X(0.85, -0.7), X(0.7, -1.75), X(-0.7, -1.75)], 22, INK * 2.2, 7)
        J = st.Z(st.J[n][:, f])  # the real double pendulum swings in the case
        p.line(J[0], J[1], 8, YEL, n=5, dry=0)
        p.line(J[1], J[2], 8, YEL, n=5, dry=0)
        bauble(p, J[1], 12, ORA, WHT)
        p.blob(J[2], 0.27 * st.px, YEL, w=15)
        p.ring(J[2], 0.27 * st.px, 5, INK)
        poly(p, [X(-1.05, 0.55), X(0, 1.5), X(1.05, 0.55), X(1.0, -0.85), X(-1.0, -0.85)], 24, c, 8)
        p.blob(z, 0.80 * r, WHT, w=22)
        p.ring(z, 0.80 * r, 9, INK)
        for k in range(12):
            d = np.exp(1j * (rot + k * np.pi / 6))
            p.line(z + 0.64 * r * d, z + 0.75 * r * d, 5, INK, n=3, dry=0)
        q = st.node[n, f]
        face(p, z, 0.52 * r, rot, 0.2 + 0.14 * np.sin(5 * t + i), i + 1, st.look(q, f), t)
        for ln, w, speed in ((0.45, 8, 0.35), (0.68, 6, 4.2)):
            p.line(
                z,
                z + ln * r * np.exp(1j * (np.pi / 2 - speed * t - i)),
                w,
                [INK, RED][w == 6],
                n=4,
                dry=0,
            )
    q = st.node[0, f]
    st.hero(p, st.Z(q), 1.15 * st.px, 0.1 * np.sin(1.7 * t), t, st.look(q, f), body=True)
    st.formulas(
        p,
        t,
        ((0, 0.5, 0.055, 42), (1, 0.5, 0.71, 36), (2, 0.11, 0.05, 32), (3, 0.89, 0.05, 32)),
        [WHT, YEL],
        4.4,
    )


def paint_coils(st, p, f, t):
    st.smears(p, f)
    st.springs(p, f, "web", 3.6, 8, 9, ORA)
    st.springs(p, f, "string", 4.6, 9, 11, WHT)
    st.springs(
        p,
        f,
        "coil",
        6,
        6,
        17,
        [RED] * 5 + [BLU] * 5 + [GRN] * 5 + [HOT] * 5 + [TUR] * 5 + [VIO] * 5,
    )
    p.line(20 + 1j * (W - 62), W - 20 + 1j * (W - 62), 46, INK, n=14, dry=0)
    p.line(20 + 1j * (W - 62), W - 20 + 1j * (W - 62), 32, BRN, n=14, dry=0.1)
    q = st.node[0, f]
    st.hero(p, st.Z(q), 1.2 * st.px, 0.1 * np.sin(1.7 * t), t, st.look(q, f), body=True)
    for i, n in enumerate(st.s.weights):
        q, r = st.node[n, f], (0.46 + 0.07 * (i % 3)) * st.px
        z = st.Z(q)
        X = lambda x, y: z + r * (x + 1j * y)
        p.ring(X(0, 1.15), 0.24 * r, 7, INK)
        poly(
            p,
            [X(-0.6, 1.0), X(0.6, 1.0), X(1.15, -1.0), X(-1.15, -1.0)],
            r * 0.4,
            [YEL, ORA, TUR, LIL, GRN, RED][i],
            8,
        )
        face(
            p,
            z - 0.1j * r,
            0.72 * r,
            0.12 * np.sin(2 * t + i),
            0.2 + 0.14 * np.sin(4 * t + i),
            i,
            st.look(q, f),
            t,
        )
    st.things(p, f, 0.36, kit=[_flea, duck, mushroom, _flea, cat, fish])
    st.formulas(
        p,
        t,
        ((0, 0.5, 0.05, 46), (1, 0.5, 0.115, 38), (2, 0.14, 0.05, 36), (3, 0.86, 0.05, 36)),
        [INK],
        4.6,
    )


def paint_apples(st, p, f, t):
    p.blob(960 + 560j, 44, WHT, w=20)  # the Moon falls too
    p.ring(960 + 560j, 44, 5, INK)
    face(p, 960 + 560j, 30, 0.1 * np.sin(t), 0.2, 0, -1 + 0j, t)
    hub, r = st.Z(st.node[st.s.crown_hub, f]), p.r
    trunk = curve(
        [W * 0.70 + 90j, W * 0.68 + 260j, 0.5 * (hub + W * 0.68) + 60j, hub + 90 - 40j], 24
    )
    p.stroke(trunk, 96, INK, dry=0)
    p.stroke(trunk, 80, BRN, dry=0.15)
    for d in (-22, 4, 25):
        p.stroke(trunk + d, 6, BRN * 0.55, dry=0.4)
    z = _outline(st, st.s.crown, f)
    poly(p, z[:-1], 34, GRN * 0.8, 0)
    n = len(z) - 1
    for k in range(120):  # leaves follow the stretching crown
        q = hub + (z[(k * 47) % n] - hub) * np.sqrt((k + 0.5) / 120) * 0.95
        a = r.uniform(0, 6.28)
        p.stroke(
            [q, q + 15 * np.exp(1j * a), q + 32 * np.exp(1j * (a + 0.4))],
            17,
            [GRN, GRN * 0.6, np.clip(GRN * 1.3, 0, 1), YEL * 0.8][k % 4],
            dry=0.2,
            taper=0.6,
        )
    p.stroke(z, 15, INK, dry=0)
    st.springs(p, f, "loop", 4, 5, 10, YEL)
    face(
        p,
        hub + 0.1j * st.px,
        0.95 * st.px,
        0.1 * np.sin(1.4 * t),
        _loop_gap(st, st.s.crown, f),
        2,
        st.look(st.node[st.s.crown_hub, f], f),
        t,
    )
    st.smears(p, f)
    st.springs(p, f, "web", 3.6, 8, 9, ORA)
    st.springs(p, f, "string", 4.8, 9, 12, BRN)
    q = st.node[0, f]
    st.hero(p, st.Z(q), 1.25 * st.px, 0.1 * np.sin(1.7 * t), t, st.look(q, f), body=True)
    st.things(p, f, 0.42, kit=[_apple_bob, cat, _apple_bob, duck])
    for i, n in enumerate(st.s.apples):
        q = st.node[n, f]
        _apple(
            p,
            st.Z(q),
            0.46 * st.px,
            [RED, HOT, RED, GRN * 1.15, YEL, RED, ORA][i],
            t,
            st.look(q, f),
            i,
        )
    st.formulas(
        p,
        t,
        ((0, 0.19, 0.25, 40), (1, 0.84, 0.31, 38), (2, 0.17, 0.05, 32), (3, 0.83, 0.05, 32)),
        [INK],
        4.6,
    )


# --------------------------------------------------------------------------- #
# Painting: philosophers with a style of their own                            #
# --------------------------------------------------------------------------- #


def _gift(p, q, u, c, r):
    X = upright(q, u, r)
    poly(p, [X(-0.8, 0.6), X(0.8, 0.6), X(0.8, -0.8), X(-0.8, -0.8)], r * 0.3, c, 4)
    p.line(X(0, 0.6), X(0, -0.8), r * 0.22, YEL, n=4, dry=0.05)
    for m in (-1, 1):
        p.stroke([X(0, 0.6), X(m * 0.45, 1.1), X(m * 0.6, 0.7), X(0, 0.6)], r * 0.16, YEL, dry=0.05)


def _ticket(p, q, u, c, r):
    """A scrap of paper with scribbles."""
    X = upright(q, u, r)
    poly(p, [X(-0.7, 0.9), X(0.75, 0.8), X(0.7, -0.95), X(-0.75, -0.85)], r * 0.3, WHT, 4)
    for y in (0.45, 0.1, -0.25, -0.6):
        x = np.linspace(-0.45, 0.45, 7)
        p.stroke(X(x, y + 0.06 * (-1) ** np.arange(7)), r * 0.09, INK, dry=0.05)


def paint_television(st, p, f, t):
    st.smears(p, f)
    st.springs(p, f, "string", 4.8, 9, 11, WHT)
    tones = [TUR * 0.7, PNK, YEL, LIL, GRN]
    for i, (_, B) in enumerate(st.s.sets):
        B = st.Z(st.node[B, f])
        X = lambda x, y: (  # bilinear map of the unit square onto the bent case
            (1 - x) * (1 - y) * B[0] + x * (1 - y) * B[1] + x * y * B[2] + (1 - x) * y * B[3]
        )
        e = (B[1] - B[0]) / abs(B[1] - B[0])
        for x in (0.3, 0.62):
            p.line(X(0.45, 1), X(x + 0.1, 1.32), 5, INK, n=4)
        for x in (0.15, 0.85):
            p.line(X(x, 0), X(x + 0.12 * (x - 0.5), -0.13), 13, INK, n=3, dry=0)
        poly(p, B, 24, [BRN, RED, BLU, GRN, ORA][i], 9, np.angle(e))
        poly(p, [X(0.07, 0.1), X(0.76, 0.1), X(0.76, 0.9), X(0.07, 0.9)], 22, tones[i], 7)
        for y in (0.75, 0.55):
            p.blob(X(0.88, y), 0.11 * st.px * (1.4 if i == 0 else 1), YEL, w=9)
        for y in (0.2, 0.28, 0.36):
            p.line(X(0.82, y), X(0.94, y), 4, INK, n=3)
        r = (1.0 if i == 0 else 0.62) * st.px
        beat = t - 0.22 * i  # the copies lag behind an original that is one of them
        look = np.exp(0.8j * beat) * 0.6
        st.hero(p, X(0.415, 0.46), r * 0.92, np.angle(e) + 0.08 * np.sin(1.7 * beat), beat, look)
    st.things(p, f, 0.4, kit=[telly, telly, duck, telly])
    st.formulas(p, t, ((0, 0.5, 0.045, 38), (1, 0.5, 0.945, 38)), [YEL], 4.4)


def paint_panopticon(st, p, f, t):
    st.smears(p, f)
    c, cells = st.Z(st.node[0, f]), st.Z(st.node[st.s.cells, f])
    st.springs(p, f, "spoke", 3.6, 14, 9, WHT)
    st.springs(p, f, "wall", 6, 6, 14, ORA)
    for i, z in enumerate(cells):
        e = (z - c) / abs(z - c)
        X = lambda x, y: z + 0.92 * st.px * (x + 1j * y) * e / 1j
        poly(
            p,
            [X(-0.8, -0.8), X(0.8, -0.8), X(1.0, 0.85), X(-1.0, 0.85)],
            24,
            [BLU, VIO, TUR][i % 3],
            9,
        )
        gaze = (c - z) / abs(c - z)  # everyone watches the tower
        face(p, z, 0.58 * st.px, np.angle(e / 1j), 0.2 + 0.13 * np.sin(4 * t + i), i, gaze, t)
        for x in (-0.55, -0.18, 0.18, 0.55):
            p.line(X(x, -0.8), X(1.15 * x, 0.85), 6, INK, n=5, dry=0)
    st.things(p, f, 0.36, 3)
    r = 1.5 * st.px
    a = np.linspace(0, 2 * np.pi, 9)[:-1] + np.pi / 8
    poly(p, c + r * np.exp(1j * a), 28, YEL * 0.9, 11)
    p.ring(c, 0.83 * r, 8, BRN)
    for k in range(8):
        d = np.exp(1j * (np.pi / 4 * k))
        p.line(c + 0.84 * r * d, c + 0.92 * r * d, 16, INK, n=3, dry=0)
    lamp = np.exp(0.95j * t)
    st.hero(p, c - 6j, 1.0 * st.px, 0.08 * np.sin(1.7 * t), t, 0.8 * lamp)


def paint_collage(st, p, f, t):
    st.smears(p, f)
    st.springs(p, f, "string", 5, 9, 12, [RED, BLU, GRN, INK, ORA])
    kit = [telly, cow, fish, mushroom, boot, duck, varenyk, mug, donut, pickles, cat, sausage]
    for i, n in enumerate(st.s.bits):
        q = st.node[n, f]
        z, u = st.Z(q), np.exp(1j * (-np.pi / 2 + 0.7 * np.sin(1.3 * t + 2 * i)))
        size = (0.62 + 0.12 * (i % 3)) * st.px
        if i % 3 == 2:
            head(
                p,
                z,
                0.75 * size,
                0.2 * np.sin(1.5 * t + i),
                0.2 + 0.1 * np.sin(4 * t + i),
                st.look(q, f),
                i,
                t,
            )
        else:
            kit[i](p, z, u, CC[(3 * i) % 8], size)
    st.things(p, f, 0.42, kit=[_ticket, donut, _ticket, boot, duck])
    q = st.node[0, f]
    st.hero(p, st.Z(q), 1.25 * st.px, 0.35 * np.sin(1.1 * t), t, st.look(q, f), body=True)
    st.formulas(p, t, ((0, 0.24, 0.94, 44), (1, 0.78, 0.06, 48)), [INK, RED], 5)


def paint_duckrabbit(st, p, f, t):
    rabbit = f >= st.T / 2 + 5
    st.smears(p, f)
    st.springs(p, f, "string", 4.8, 9, 11, BRN)
    if rabbit:  # a meadow, or a pond
        for k in range(40):
            x = 28 * k
            p.stroke(
                [x, x + 6 * np.sin(2 * t + k) + 34j, x + 14 * np.sin(2 * t + k) + 78j],
                9,
                [GRN, GRN * 0.7][k % 2],
                dry=0.1,
                taper=0.7,
            )
    else:
        for k in range(5):
            x = np.linspace(-10, W + 10, 40)
            p.stroke(
                x + 1j * (18 + 24 * k + 8 * np.sin(0.03 * x + 2 * t + k)),
                9,
                [BLU, TUR][k % 2],
                dry=0.2,
            )
    L = st.s.skin
    z = _body(st, p, L, f, WHT if rabbit else YEL, 30, BRN)
    P = st.Z(st.node[L, f])
    for tip, a, b in ((14, 13, 15), (18, 17, 19)):  # the bill, or two ears
        root = 0.5 * (P[a - 1] + P[b + 1]) if tip == 14 else 0.5 * (P[16] + P[20])
        c, end = (PNK, 0.80) if rabbit else (ORA, 1.0)
        mid = 0.5 * (P[a] + P[b])
        p.stroke(
            curve([root, mid, P[tip]], 14)[: int(14 * end)],
            34 if rabbit else 48,
            c,
            dry=0.05,
            taper=0.6,
        )
    c = st.Z(st.node[st.s.hub, f])
    eye, look = c + st.px * (0.75 + 0.35j), (1 if rabbit else -1) * (0.75 + 0.1j)
    for m in range(26):  # engraved hatching
        q = (
            c
            + st.px * (1.2 + 0.6j)
            + (z[(m * 4 + 6) % (len(z) - 1)] - c - st.px * (1.2 + 0.6j)) * 0.8
        )
        p.line(q, q + (18 - 20j), 3.5, INK, n=3, dry=0.1)
    p.blob(eye, 0.33 * st.px, WHT, w=16)
    p.ring(eye, 0.33 * st.px, 8, INK)
    p.blob(eye + 0.13 * st.px * look, 0.16 * st.px, INK, w=11)
    if rabbit:
        nose = P[4]
        p.blob(nose, 17, PNK, w=13)
        for k in (-1, 0, 1):
            p.line(
                nose, nose + 78 * np.exp(1j * (-0.2 + 0.3 * k + 0.05 * np.sin(9 * t))), 4, INK, n=4
            )
        for x in (0, 13):
            p.line(P[5] + x - 5j, P[5] + x - 34j, 12, WHT, n=3, dry=0)
    else:
        for m in (-1, 1):
            p.blob(0.6 * P[13] + 0.4 * P[17] + 8 * m, 5, INK, w=6)
    st.springs(p, f, "loop", 3.4, 5, 8, HOT if rabbit else YEL)
    st.things(p, f, 0.42, kit=[fish, duck, mushroom, cat])
    q = st.node[0, f]
    st.hero(
        p,
        st.Z(q),
        1.05 * st.px,
        0.1 * np.sin(1.7 * t),
        t,
        (c - st.Z(q)) / abs(c - st.Z(q)),
        body=True,
    )
    st.formulas(p, t, ((0, 0.22, 0.17, 40), (1, 0.5, 0.95, 40)), [INK], 4.6)


def paint_ladder(st, p, f, t):
    a, b = (_net_curve(st, q, f, 50) for q in st.s.rails)
    for rail in (a, b):
        p.stroke(rail, 25, INK, dry=0)
        p.stroke(rail, 13, WHT, dry=0)
    st.springs(p, f, "rail", 3.6, 6, 9, WHT)
    A, B = (st.Z(st.node[q, f]) for q in st.s.rails)
    for i, (x, y) in enumerate(zip(A, B)):
        p.line(x, y, 23, INK, n=6, dry=0)
        p.line(x, y, 12, WHT, n=6, dry=0)
        if i < 7:  # the seven main propositions, numbered from the bottom rung
            side = 1 if i % 2 else -1
            o = (y if side > 0 else x) + side * 62
            p.ring(o, 30, 4, INK, wob=0)
            formula(p, str(7 - i), o, 34, INK, 0.0, 4)
    st.springs(p, f, "rung", 4, 6, 9, WHT)
    st.springs(p, f, "string", 5, 7, 11, WHT)
    for i, n in enumerate(st.pend):
        st.rods(p, n, f, 4)
        J, u = st.Z(st.J[n][:, f]), st.unit(n, f)
        p.ring(J[1], 9, 4, INK, wob=0)
        [duck, _ticket, cat, boot][i](p, J[2], u, WHT, 0.42 * st.px)
        arc = np.linspace(-np.pi / 2, np.angle(J[1] - J[0]), 14)
        p.stroke(J[0] + 34 * np.exp(1j * arc), 3, INK, dry=0)  # measured angles
    q = st.node[0, f]
    z = st.Z(q)
    st.hero(p, z, 1.0 * st.px, 0.07 * np.sin(1.7 * t), t, st.look(q, f), body=True)
    for s_ in (-1, 1):  # dimension lines
        p.line(
            z + s_ * 1.0 * st.px + 1.95j * st.px,
            z + s_ * 1.0 * st.px + 1.7j * st.px,
            3,
            INK,
            n=3,
            dry=0,
        )
    p.line(z + (-1 + 1.82j) * st.px, z + (1 + 1.82j) * st.px, 3, INK, n=3, dry=0)
    st.formulas(
        p,
        t,
        ((0, 0.17, 0.72, 36), (1, 0.82, 0.72, 38), (2, 0.18, 0.12, 36), (3, 0.82, 0.12, 36)),
        [INK],
        4.2,
    )


# --------------------------------------------------------------------------- #
# Painting: New Year, April Fools' Day, Vyshyvanka Day, St Nicholas           #
# --------------------------------------------------------------------------- #


def paint_new_year(st, p, f, t):
    r = np.random.default_rng(4)
    for k in range(9):  # fireworks
        born, z = r.uniform(-1, 3) + 1.9 * (k % 4), r.uniform(80, W - 80) + 1j * r.uniform(
            620, 1010
        )
        age = (t - born) % 4.2
        c = CC[k % 8]
        if age < 1.9:
            R = 150 * (1 - np.exp(-2.6 * age))
            for a in np.linspace(0, 2 * np.pi, 15)[:-1]:
                d, drop = np.exp(1j * (a + k)), -26j * age**2
                p.stroke(
                    [z + 0.55 * R * d + 0.5 * drop, z + R * d + drop],
                    max(3, 13 - 5 * age),
                    [c, YEL][k % 2 if a > 3 else 0],
                    dry=0.1,
                )
    st.smears(p, f)
    st.springs(p, f, "string", 4.8, 9, 11, WHT)
    for i in (1, 2):
        _body(st, p, st.s.skins[i], f, WHT * 0.93, 18, TUR)
        P = st.Z(st.node[st.s.skins[i], f])
        poly(p, [P[11], P[3], P[4], P[10]], 16, YEL, 0)
        for k in range(7):
            u = (0.5 * t + k / 7) % 1
            p.blob(
                P[10] * (1 - k / 6) + P[4] * k / 6 + u * 1.3 * (P[1] - 0.5 * (P[4] + P[10])),
                7,
                WHT,
                w=7,
            )
        face(
            p,
            0.5 * (P[11] + P[3]) + 6j,
            0.36 * st.px,
            0.2 * np.sin(2 * t + i),
            0.25 + 0.1 * np.sin(4 * t + i),
            i,
            st.look(st.node[st.s.hubs[i], f], f),
            t,
        )
    L, q = st.s.skins[0], st.node[st.s.hubs[0], f]
    z, c = _body(st, p, L, f, WHT, 30, YEL), st.Z(q)
    st.springs(p, f, "loop", 3.8, 5, 9, RED)
    n = len(z) - 1
    for k, text in enumerate(
        ("XII", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI")
    ):
        o = c + 0.82 * (z[round(k * n / 12) % n] - c)
        formula(
            p,
            text,
            o,
            34,
            RED if k == 0 else INK,
            -k * np.pi / 6 if k not in (4, 5, 6, 7, 8) else 0,
            5,
        )
    face(
        p,
        c - 0.35j * st.px,
        1.0 * st.px,
        0.1 * np.sin(1.7 * t),
        _loop_gap(st, L, f),
        1,
        st.look(q, f),
        t,
    )
    left = max(0.0, 14.0 - t)  # both hands meet at twelve two seconds before the end
    for ln, w, a in ((0.95, 20, 0.022 * left), (1.62, 13, 0.27 * left)):
        d = np.exp(1j * (np.pi / 2 + a))
        p.line(c, c + ln * st.px * d, w, INK, n=6, dry=0)
    p.blob(c, 17, RED, w=12)
    st.things(p, f, 0.42, kit=[_starlet, donut, _starlet, _gift, varenyk])


def paint_april_fish(st, p, f, t):
    for x, y, v in zip(st.sx[:26], st.sy, st.sp):
        p.ring(x + 1j * ((y + 95 * v * t) % W), 8 + 11 * v, 4, WHT)
    for k in range(4):
        x, y = 140 + 270 * k, 60 + 18 * (k % 2)
        poly(
            p,
            [x - 44 + 1j * y, x + 40 + 1j * y, x + 42 + 1j * (y + 70), x - 42 + 1j * (y + 66)],
            18,
            [WHT, PNK, YEL, TUR][k],
            5,
        )
        poly(p, [x - 58 + 1j * (y + 64), x + 56 + 1j * (y + 70), x + 1j * (y + 128)], 18, RED, 5)
        p.line(x + 1j * y, x + 34j + 1j * y, 18, BRN, n=4)
    st.smears(p, f)
    st.springs(p, f, "string", 4.8, 9, 11, WHT)
    for i, L in enumerate(st.s.skins):
        _body(st, p, L, f, [ORA, HOT, TUR][i], 28 if i == 0 else 18, YEL)
        q = st.node[st.s.hubs[i], f]
        c, P, k = st.Z(q), st.Z(st.node[L, f]), len(L)
        for m in range(2 if i else 4):  # scales
            for y in (-0.5, 0, 0.5):
                o = c + (0.75 if i else 1.55) * st.px * (-0.25 - 0.28 * m + 1j * y * 0.75)
                p.stroke(
                    o + (0.13 if i else 0.27) * st.px * np.exp(1j * np.linspace(1.7, 4.6, 8)),
                    5,
                    INK,
                    dry=0.05,
                )
        head_ = c + 0.45 * (P[k // 4] - c)
        size = (0.42 if i else 1.0) * st.px
        face(
            p, head_, size, 0.2 * np.sin(1.8 * t + i), _loop_gap(st, L, f), i + 2, st.look(q, f), t
        )
        if i == 0:  # a jester's cap
            for m, a, colour in ((-1, 2.3, RED), (0, 1.57, YEL), (1, 0.85, BLU)):
                base, tip = head_ + size * (0.45 * m + 0.95j), head_ + size * 2.0 * np.exp(
                    1j * (a + 0.1 * np.sin(5 * t + m))
                )
                poly(p, [base - 0.36 * size, base + 0.36 * size, tip], 18, colour, 6)
                bauble(p, tip, 15, YEL, WHT)
    st.springs(p, f, "loop", 3.2, 5, 8, WHT)
    st.things(p, f, 0.42, kit=[fish, boot, fish, telly, cow])


def paint_vyshyvanka(st, p, f, t):
    st.smears(p, f)
    ends = st.Z(st.node[st.s.line, f])
    rope = curve([-10 + 1j * (ends[0].imag + 20), *ends, W + 10 + 1j * (ends[-1].imag + 20)], 40)
    p.stroke(rope, 11, INK, dry=0)
    p.stroke(rope, 5, YEL, dry=0)
    st.springs(p, f, "string", 5.5, 5, 11, BRN)
    net = {k: st.Z(st.node[n, f]) for k, n in st.s.net.items()}
    cells = [
        k
        for k in net
        if (k[0] + 1, k[1]) in net and (k[0] + 1, k[1] + 1) in net and (k[0], k[1] + 1) in net
    ]
    corner = lambda i, j: (net[i, j], net[i + 1, j], net[i + 1, j + 1], net[i, j + 1])
    for k in cells:
        poly(p, corner(*k), 26, WHT, 0)
    for i, j in cells:
        a, b, c, d = corner(i, j)
        M = lambda u, v: (1 - v) * ((1 - u) * a + u * b) + v * ((1 - u) * d + u * c)
        side = lambda pts: np.array([M(u, v) for u, v in pts])
        front, cuff, hem = i in (-1, 0), i in (-5, 4), j == 6
        if front or cuff or hem or abs(i + 0.5) == 3.5:
            main, other = (RED, INK) if (i + j) % 2 else (INK, RED)
            p.stroke(
                side([(0.5, 0.08), (0.92, 0.5), (0.5, 0.92), (0.08, 0.5), (0.5, 0.08)]),
                13,
                main,
                dry=0,
            )
            p.blob(M(0.5, 0.5), 12, other, w=11)
            for u, v in ((0.1, 0.1), (0.9, 0.1), (0.1, 0.9), (0.9, 0.9)):
                p.blob(M(u, v), 7, other, w=8)
    for path in (
        [(i, 0) for i in range(-5, 6)],
        [(i, 7) for i in range(-2, 3)],
        [(-2, j) for j in range(2, 8)],
        [(2, j) for j in range(2, 8)],
        [(-5, j) for j in range(3)],
        [(5, j) for j in range(3)],
        [(-5, 2), (-4, 2), (-3, 2), (-2, 2)],
        [(2, 2), (3, 2), (4, 2), (5, 2)],
    ):
        p.stroke(curve([net[q] for q in path], 30), 9, INK, dry=0)
    st.things(p, f, 0.5, kit=[varenyk, duck, _flowerlet, cat, varenyk])
    q = st.node[0, f]
    c, r = st.Z(q), 0.98 * st.px
    face(p, c, r, 0.12 * np.sin(1.7 * t), 0.24 + 0.13 * np.sin(3.5 * t), 1, st.look(q, f), t)
    for k, a in enumerate(np.linspace(0.25, np.pi - 0.25, 7)):  # a wreath
        _flower(
            p,
            c + 1.12 * r * np.exp(1j * (a + 0.05 * np.sin(2 * t))),
            25,
            [RED, YEL, BLU, HOT][k % 4],
            0.5 * np.sin(t + k),
            [INK, RED, WHT, YEL][k % 4],
        )


def _flowerlet(p, q, u, c, r):
    p.line(q, q - 1.5 * r * u, r * 0.2, GRN, n=4)
    _flower(p, q, 0.85 * r, RED, np.angle(u), INK)


def paint_mykolai(st, p, f, t):
    st.snow(p, t, 14)
    st.smears(p, f)
    st.springs(p, f, "string", 4.8, 9, 11, WHT)
    for i in (1, 2):
        L, q = st.s.skins[i], st.node[st.s.hubs[i], f]
        _body(st, p, L, f, [0, GRN, BLU][i], 20, YEL)
        P = st.Z(st.node[L, f])
        p.line(0.5 * (P[1] + P[2]), 0.5 * (P[7] + P[8]), 19, RED, n=6, dry=0.05)
        p.line(0.5 * (P[4] + P[5]), 0.5 * (P[10] + P[11]), 19, RED, n=6, dry=0.05)
        for m in (-1, 1):
            o = 0.5 * (P[1] + P[2])
            p.stroke([o, o + m * 34 + 44j, o + m * 52 + 12j, o], 13, YEL, dry=0.05)
        face(
            p,
            st.Z(q),
            0.46 * st.px,
            0.15 * np.sin(2 * t + i),
            _loop_gap(st, L, f),
            i,
            st.look(q, f),
            t,
        )
    L, q = st.s.skins[0], st.node[st.s.hubs[0], f]
    _body(st, p, L, f, RED, 32, YEL)
    c = st.Z(q)
    P, r = st.Z(st.node[L, f]), 1.12 * st.px
    p.stroke(curve([P[0], c, P[12]], 14), 40, WHT, dry=0.1)
    for k in range(5):
        o = P[0] + (P[12] - P[0]) * (0.42 + 0.12 * k)
        p.line(o - 13, o + 13, 7, ORA, n=3)
        p.line(o - 13j, o + 13j, 7, ORA, n=3)
    st.springs(p, f, "loop", 3.6, 5, 9, WHT)
    hold = 0.5 * (P[6] + c) + 60  # the crosier
    p.stroke([hold - 190j, hold + 150j], 16, INK, dry=0)
    p.stroke([hold - 190j, hold + 150j], 9, YEL, dry=0)
    hook = hold + 150j + 38 + 38 * np.exp(1j * np.linspace(np.pi, -1.9, 16))
    p.stroke(hook, 16, INK, dry=0)
    p.stroke(hook, 9, YEL, dry=0)
    h = c + 1.55j * st.px
    rot = 0.08 * np.sin(1.7 * t)
    X = lambda x, y: h + r * (x + 1j * y) * np.exp(1j * rot)
    face(p, h, r, rot, 0.22 + 0.12 * np.sin(3.3 * t), 1, st.look(q, f), t)
    for k in range(17):  # beard
        a = np.pi * (1.02 + 0.96 * k / 16)
        d = np.cos(a) + 1j * np.sin(a)
        end = X(d.real * 0.95, 1.55 * d.imag - 0.1 + 0.04 * np.sin(2.5 * t + k))
        p.stroke(
            [X(0.78 * d.real, 0.75 * d.imag - 0.05), end],
            22,
            [WHT, WHT * 0.86, WHT * 0.95][k % 3],
            dry=0.1,
        )
    for m in (-1, 1):
        p.stroke([X(0, -0.18), X(m * 0.3, -0.22), X(m * 0.55, -0.42)], 19, WHT, dry=0.05)
    poly(
        p, [X(-0.78, 0.72), X(-0.92, 1.35), X(0, 2.35), X(0.92, 1.35), X(0.78, 0.72)], 26, WHT, 8
    )  # mitre
    p.line(X(-0.78, 0.8), X(0.78, 0.8), 19, YEL, n=6, dry=0.05)
    p.line(X(0, 1.0), X(0, 1.95), 17, RED, n=5, dry=0.05)
    p.line(X(-0.36, 1.5), X(0.36, 1.5), 17, RED, n=5, dry=0.05)
    st.things(p, f, 0.45, kit=[_gift, boot, _gift, _starlet, duck])


def paint_pantheon(st, p, f, t):
    arch = _net_curve(st, st.s.arch, f, 60)
    for x in (34, W - 34):  # columns
        p.line(x + 0j, x + 1j * arch[0].imag, 66, INK, n=10, dry=0)
        p.line(x + 0j, x + 1j * arch[0].imag, 54, WHT * 0.9, n=10, dry=0.05)
        for d in (-14, 0, 14):
            p.line(x + d + 30j, x + d + 1j * arch[0].imag, 4, BRN, n=8, dry=0.3)
    for k in range(6, 55, 6):  # coffers of the dome
        z = arch[k]
        d = z - (0.5 * W + 0.62j * W)
        p.stroke([z, z + 0.5 * d / abs(d) * 200], 9, YEL * 0.8, dry=0.2)
    p.stroke(arch, 40, INK, dry=0)
    p.stroke(arch, 28, BLU, dry=0.05)
    st.springs(p, f, "arch", 4, 5, 11, YEL)
    flat = lambda z: 0.5 * W + 112j + 440 * (z.real + 0.24j * z.imag)
    rim = np.exp(1j * np.linspace(0, 2 * np.pi, 61))
    poly(p, flat(rim[:-1]), 26, WHT * 0.88, 7)
    turn = 0.18  # the Earth turns under the swing
    past = np.linspace(0, t, int(14 * t) + 2)
    p.stroke(flat(0.86 * np.cos(2.6 * past) * np.exp(1j * turn * past)), 5, RED, dry=0.05)
    for k in range(24):  # skittles; the swing knocks them down one after another
        a = 2 * np.pi * (k + 0.5) / 24
        z, late = flat(0.97 * np.exp(1j * a)), turn * t - (a % np.pi)
        lean = np.clip(5 * late, 0, 1) * 1.45 * (1 if np.cos(a) > 0 else -1)
        tip = z + 40 * np.exp(1j * (np.pi / 2 - lean))
        p.line(z, tip, 13, INK, n=3, dry=0)
        p.line(z, tip, 8, [HOT, TUR, ORA][k % 3], n=3, dry=0)
    st.smears(p, f)
    st.springs(p, f, "string", 4.8, 9, 11, BRN)
    q = st.node[0, f]
    st.hero(
        p,
        st.Z(q),
        1.15 * st.px,
        0.1 * np.sin(1.7 * t),
        t,
        (st.node[st.s.globe, f] - q) / 4,
        body=True,
    )
    for i, n in enumerate(st.s.lamps):
        _starlet(p, st.Z(st.node[n, f]), 1j, [YEL, ORA, HOT, YEL][i], 0.38 * st.px)
    st.things(p, f, 0.42, kit=[duck, cat, mug, fish])
    st.springs(p, f, "cable", 5, 4, 8, WHT)
    q = st.node[st.s.globe, f]
    z, r = st.Z(q), 0.68 * st.px
    u = z - st.Z(st.node[st.s.globe - 1, f])
    u /= abs(u)
    poly(p, [z + r * u * np.exp(0.3j), z + 1.6 * r * u, z + r * u * np.exp(-0.3j)], 12, ORA, 5)
    p.blob(z, r, INK, w=26)
    p.blob(z, 0.9 * r, YEL, w=24)
    p.stroke(z + 0.72 * r * np.exp(1j * np.linspace(1.9, 2.9, 8)), 9, WHT, dry=0.1)
    face(p, z, 0.72 * r, np.angle(u) + np.pi / 2, 0.2 + 0.12 * np.sin(4 * t), 1, st.look(q, f), t)
    st.formulas(
        p,
        t,
        ((0, 0.23, 0.44, 40), (1, 0.79, 0.44, 36), (2, 0.18, 0.30, 34), (3, 0.83, 0.30, 34)),
        [YEL, WHT],
        4.6,
    )


@lru_cache(maxsize=4)
def _lorenz(shift, n=1500, dt=0.02):
    """A track on the Lorenz attractor, as points of the picture."""
    rate = lambda q: np.array(
        [10 * (q[1] - q[0]), q[0] * (28 - q[2]) - q[1], q[0] * q[1] - 8 / 3 * q[2]]
    )
    q, out = np.array([2.0 + shift, 3.0, 16.0]), []
    for _ in range(n):
        out.append(complex(q[0], q[2]))
        a = rate(q)
        b = rate(q + dt / 2 * a)
        c = rate(q + dt / 2 * b)
        q = q + dt / 6 * (a + 2 * b + 2 * c + rate(q + dt * c))
    z = np.array(out)
    return W * (0.5 + z.real / 44 + 1j * (0.05 + z.imag / 54))


def paint_butterfly(st, p, f, t):
    now = 3 + int(75 * t)
    for shift, c in ((0.0, RED), (1e-3, BLU)):  # two nearly equal starts soon part ways
        z = _lorenz(shift)[:now]
        p.stroke(z, 3.5, c * 0.75 + 0.25, dry=0.1)
        p.stroke(z[-70:], 9, c, dry=0.05)
        bauble(p, z[-1], 17, c, WHT)
    st.smears(p, f)
    c = st.Z(st.node[0, f])
    st.springs(p, f, "string", 5, 5, 11, BRN)
    for i, (hub, L) in enumerate(st.s.wings):
        up, h = i < 2, st.Z(st.node[hub, f])
        z = _body(st, p, L, f, ORA if up else HOT, 28, YEL)
        n = len(z) - 1
        root = z[np.argmin(abs(z - c))]
        for k in range(0, n, n // 8):  # veins
            p.stroke(curve([root, 0.5 * (h + z[k]), z[k]], 10), 6, INK, dry=0.05)
        for k in range(0, n, n // 11):
            o = h + 0.86 * (z[k] - h)
            if abs(o - root) > 1.1 * st.px:
                p.blob(o, 9, WHT, w=9)
        r = (0.62 if up else 0.44) * st.px
        p.blob(h, r * 1.15, INK, w=18)
        p.blob(h, r, [TUR, GRN][i // 2], w=18)
        face(
            p,
            h,
            0.8 * r,
            0.15 * np.sin(2 * t + i),
            0.2 + 0.13 * np.sin(4 * t + i),
            i,
            st.look(st.node[hub, f], f),
            t,
        )
    p.stroke([c - 60j, c - 250j - 14 * np.sin(2 * t)], 82, INK, dry=0, taper=0.25)
    p.stroke([c - 60j, c - 242j - 14 * np.sin(2 * t)], 66, BRN, dry=0.1, taper=0.25)
    for k in range(4):
        p.line(c - 26 - (130 + 28 * k) * 1j, c + 26 - (130 + 28 * k) * 1j, 7, YEL, n=4)
    for m in (-1, 1):  # antennae
        sway = 8 * np.sin(5 * t + m)
        a = curve([c + 90j + 20 * m, c + 60 * m + 205j, c + (112 * m + sway) + 235j], 12)
        p.stroke(a, 9, INK, dry=0)
        bauble(p, a[-1], 14, YEL, WHT)
    q = st.node[0, f]
    st.hero(p, c, 1.15 * st.px, 0.1 * np.sin(1.7 * t), t, st.look(q, f))
    st.things(p, f, 0.4, kit=[_ticket, duck, cat, mug])
    st.formulas(
        p,
        t,
        ((0, 0.18, 0.95, 38), (1, 0.79, 0.95, 38), (2, 0.18, 0.05, 38), (3, 0.86, 0.05, 38)),
        [INK],
        4.6,
    )


# --------------------------------------------------------------------------- #
# Painting: Sundays                                                           #
# --------------------------------------------------------------------------- #


def _sun(p, q, r, t):
    for k in range(14):
        a = 2 * np.pi * k / 14 + 0.3 * t
        p.stroke(
            [
                q + 1.08 * r * np.exp(1j * a),
                q + (1.75 + 0.15 * np.sin(6 * t + k)) * r * np.exp(1j * a),
            ],
            0.25 * r,
            [YEL, ORA][k % 2],
            dry=0.1,
            taper=0.8,
        )
    face(p, q, r, 0.1 * np.sin(t), 0.2 + 0.1 * np.sin(3 * t), 1, 0.6 * np.exp(0.7j * t), t)


def paint_hammock(st, p, f, t):
    _sun(p, W * 0.5 + 920j, 62, t)
    top, low = (_net_curve(st, row, f, 60) for row in st.s.net)
    for j, q in enumerate(st.s.posts):  # trees bend with their ropes
        z, side = st.Z(st.node[q, f]), 2 * j - 1
        trunk = curve(
            [W * (0.5 + 0.45 * side) + 40j, z + 20 * side - 180j, z + 14 * side, z + 260j], 24
        )
        p.stroke(trunk, 74, INK, dry=0)
        p.stroke(trunk, 60, BRN, dry=0.15)
        for d in (-16, 4, 18):
            p.stroke(trunk + d, 5, BRN * 0.55, dry=0.4)
        for k, (dx, dy, r) in enumerate(
            ((0, 330, 120), (-70, 250, 84), (70, 260, 88), (10, 400, 80))
        ):
            p.blob(z + dx + 1j * dy, r, GRN * [0.75, 1.0, 0.6, 1.15][k], w=34)
        for k in range(26):
            a, r = p.r.uniform(0, 6.28), 120 * np.sqrt(p.r.uniform())
            q_ = z + 310j + r * np.exp(1j * a)
            p.stroke(
                [q_, q_ + 24 * np.exp(1j * (a + 1))],
                15,
                [YEL, GRN * 0.5, GRN * 1.3][k % 3],
                dry=0.2,
            )
    st.springs(p, f, "string", 5, 8, 12, WHT)
    st.smears(p, f)
    head_, belly, feet = (st.Z(st.node[q, f]) for q in st.s.sleeper)
    breath = 1 + 0.10 * np.sin(2.1 * t)
    m = len(top)
    for side in (0, 1):  # feet stick out of the blanket
        q = feet + (0.62 + 0.25 * side) * st.px + (0.55 - 0.1 * side) * 1j * st.px
        u = np.exp(1j * (0.9 + 0.25 * np.sin(2 * t + side)))
        p.line(feet, q, 26, FLESH, n=5, dry=0.05)
        boot(p, q, u, [RED, BLU][side], 0.36 * st.px, -1)
    back = top[m // 4 : -m // 8]
    bump = curve(
        [
            back[0] + 30j,
            belly - 60 + 1.05j * breath * st.px,
            belly + 60 + 0.95j * breath * st.px,
            feet + 0.6j * st.px,
            back[-1],
        ],
        24,
    )
    poly(p, np.concatenate([bump, low[m // 4 : -m // 8][::-1]]), 26, BLU, 8)
    for u in (0.25, 0.5, 0.75):
        i, j = int(u * 23), int(u * (len(back) - 1))
        p.line(bump[i] - 6j, back[j], 17, [YEL, WHT, PNK][int(4 * u) - 1], n=8, dry=0.1)
    # asleep: the head rocks on a pillow, and the snoring opens the mouth
    r = 0.85 * st.px
    c = head_ + 0.55j * st.px
    poly(
        p,
        [
            c - 1.35 * r - 0.9j * r,
            c - 1.45 * r + 0.55j * r,
            c + 0.5 * r + 0.75j * r,
            c + 0.7 * r - 0.9j * r,
        ],
        24,
        WHT,
        6,
    )
    rot = 0.75 + 0.10 * np.sin(1.05 * t)
    face(p, c, r, rot, 0.16 + 0.14 * np.sin(2.1 * t), 3, 0j, t)
    for sx in (-1, 1):  # closed eyelids
        q = c + r * (sx * 0.36 + 0.29j) * np.exp(1j * rot)
        p.blob(q, 0.31 * r, FLESH, w=0.18 * r)
        p.stroke(
            q + 0.27 * r * np.exp(1j * (rot + np.linspace(np.pi * 1.08, np.pi * 1.92, 9))),
            6,
            INK,
            dry=0,
        )
    for k in range(3):  # Zzz
        v = (0.35 * t + k / 3) % 1
        formula(
            p,
            "Z",
            c + (40 + 150 * v) + 1j * (100 + 210 * v) + 14 * np.sin(5 * v + k),
            30 + 42 * v,
            INK,
            0.3 * np.sin(4 * v),
            5,
        )
    cloth = np.concatenate([top, low[::-1]])
    for i in range(12):  # stripes of the hammock, one per mesh
        a, b = i * (m - 1) // 12, (i + 1) * (m - 1) // 12 + 1
        poly(p, np.concatenate([top[a:b], low[a:b][::-1]]), 20, [RED, YEL, GRN, WHT][i % 4], 0)
    p.stroke(np.append(cloth, cloth[0]), 7, INK, dry=0)
    st.springs(p, f, "loop", 4, 5, 10, WHT)
    st.springs(p, f, "web", 3.4, 5, 8, WHT)
    st.things(p, f, 0.42, kit=[mug, cat, donut, duck, varenyk, fish])


def paint_varenyky(st, p, f, t):
    a = np.linspace(0, 2 * np.pi, 40)
    plate = W / 2 + 175j
    for r, c in ((1.0, WHT), (0.80, BLU), (0.72, WHT)):  # a painted plate
        poly(p, plate + r * (450 * np.cos(a) + 130j * np.sin(a)), 26, c, 7 if r == 1 else 3)
    for k in range(18):
        q = plate + 0.895 * (450 * np.cos(k * np.pi / 9) + 130j * np.sin(k * np.pi / 9))
        _flower(p, q, 15, [RED, BLU][k % 2], 0.4 * k)
    cream = plate + 0.5 * (450 * np.cos(a) + 120j * np.sin(a)) * (1 + 0.07 * np.sin(5 * a))
    poly(p, cream, 24, col("#fff2c8"), 5)
    p.stroke(plate + 0.3 * (450 * np.cos(a[:26]) + 110j * np.sin(a[:26])), 12, WHT, dry=0.05)
    for k in range(5):  # steam
        y = np.linspace(0, 1, 16)
        x = W * (0.2 + 0.15 * k)
        p.stroke(
            x + 34 * np.sin(5 * y - 2.4 * t + k) + 1j * (W * 0.74 + 210 * y),
            13,
            WHT,
            dry=0.4,
            a=0.6,
            taper=0.7,
        )
    st.smears(p, f)
    st.springs(p, f, "string", 4.8, 9, 11, RED)
    for i in (1, 2, 0):
        L, q = st.s.skins[i], st.node[st.s.hubs[i], f]
        dough = col("#f6e7c4")
        z = _outline(st, L, f)
        poly(p, z[:-1], [30, 20, 20][i], dough, 0)
        c, big = st.Z(q), i == 0
        shade = c + (z - c) * 0.86
        n = len(z) - 1
        p.stroke(shade[n // 4 + 2 : 3 * n // 4 - 2], [26, 13, 13][i], dough * 0.82, dry=0.2)
        p.stroke(z, 12, INK, dry=0)
        for k in range(-n // 4, n // 4, 3 if big else 4):  # the pinched edge follows the springs
            w = z[k % n]
            d = (w - c) / abs(w - c)
            p.line(
                w + 13 * d,
                w - [36, 20, 20][i] * d * np.exp(0.35j),
                [17, 10, 10][i],
                dough * 0.9,
                n=5,
                dry=0,
            )
            p.line(w + 13 * d, w - [36, 20, 20][i] * d * np.exp(0.35j), 4, ORA * 0.6, n=5, dry=0)
        for k in range(5 if big else 2):  # fried onion
            o = (
                c
                + (-1.6 + 0.8 * k) * (1 if big else 0.6) * st.px
                - (0.95 if big else 0.4) * 1j * st.px
            )
            p.stroke(o + 16 * np.exp(1j * np.linspace(0.3 * k, 4 + 0.3 * k, 9)), 6, ORA, dry=0.05)
        face(
            p,
            c - 0.05j * st.px,
            [1.12, 0.45, 0.45][i] * st.px,
            0.12 * np.sin(1.7 * t + i),
            _loop_gap(st, L, f),
            [1, 3, 0][i],
            st.look(q, f),
            t,
        )
    st.springs(p, f, "loop", 3.4, 5, 8, YEL)
    st.things(p, f, 0.45, kit=[mushroom, varenyk, _flowerlet, pickles, cat])


def paint_laundry(st, p, f, t):
    for k in range(4):  # clouds hurry past
        x = (330 * k + (40 + 9 * k) * t) % (W + 300) - 150
        for dx, dy, r in ((-52, 0, 32), (0, 16, 44), (50, 0, 34)):
            p.blob(x + dx + 1j * (905 + 45 * (k % 2) + dy), r, WHT * 0.97, w=22)
    for q, side in ((st.s.rope[0], -1), (st.s.rope[-1], 1)):
        z = st.Z(st.node[q, f])
        p.line(z.real + 14 * side + 30j, z + 60j, 40, INK, n=9, dry=0)
        p.line(z.real + 14 * side + 34j, z + 56j, 28, BRN, n=9, dry=0.15)
    st.smears(p, f)
    z = _net_curve(st, st.s.rope, f, 100)
    p.stroke(z, 10, INK, dry=0)
    p.stroke(z, 5, WHT, dry=0)
    for j, L in enumerate(st.s.skins):
        P, q = st.Z(st.node[L, f]), st.node[st.s.hubs[j], f]
        n = len(P)
        poly(p, P, 24, [RED, BLU, YEL][j], 9)
        if j == 0:  # an embroidered shirt front
            p.stroke(curve([P[0], st.Z(q), P[n // 2]], 14), 34, WHT, dry=0.05)
            p.stroke(curve([P[0], st.Z(q), P[n // 2]], 14)[::2], 9, INK, dry=0)
        elif j == 1:  # patches
            for u, i, c in ((0.55, 3, ORA), (0.45, -3, PNK)):
                o = st.Z(q) + (P[i] - st.Z(q)) * u
                poly(p, o + 30 * np.exp(1j * (0.4 + np.pi / 2 * np.arange(4))), 15, c, 4)
        else:  # dots on the dress
            for i in range(n):
                p.blob(
                    st.Z(q) + (P[i] - st.Z(q)) * (0.55 + 0.2 * (i % 2)), 13, [RED, WHT][i % 2], w=9
                )
        gap = _loop_gap(st, L, f)
        face(
            p,
            st.Z(q) + 0.12j * st.px,
            0.62 * st.px,
            0.2 * np.sin(2 * t + j),
            gap,
            [1, 4, 2][j],
            st.look(q, f),
            t,
        )
        for i in (1, -1):  # pegs reach for the rope
            o = z[np.abs(z - P[i]).argmin()]
            up = (o - P[i]) / (abs(o - P[i]) + 1e-9)
            p.line(P[i] - 14 * up, o + 15 * up, 19, INK, n=4, dry=0)
            p.line(P[i] - 11 * up, o + 12 * up, 11, ORA, n=4, dry=0)
    st.springs(p, f, "loop", 3.6, 5, 9, WHT)
    for k in (4, 8, 12):  # sparrows on the rope
        o = st.Z(st.node[st.s.rope[k], f])
        duck(p, o + 26j, np.exp(-0.5j * np.pi + 0.15j * np.sin(3 * t + k)), RED, 24)
    st.things(p, f, 0.42, kit=[boot, fish, boot, cat, mug, duck])


# Sundays in the manner of a painter: their palette and habits, no particular picture.


def _bone(p, q, u, c, r):
    p.line(q - r * u, q + r * u, r * 0.5, INK, n=5, dry=0)
    p.line(q - r * u, q + r * u, r * 0.3, WHT, n=5, dry=0)
    for e in (-1, 1):
        for m in (-1, 1):
            z = q + e * r * u + m * 0.25j * r * u
            p.blob(z, r * 0.26, WHT, w=r * 0.2)
            p.ring(z, r * 0.26, 3.5, INK)


def _walkfish(p, q, u, c, r):
    X = upright(q, u, r)
    for x in (-0.35, 0.3):  # a fish that has grown legs
        p.stroke(
            [X(x, -0.3), X(x + 0.15, -0.8), X(x, -1.2), X(x - 0.35, -1.2)],
            r * 0.17,
            FLESH * 0.8,
            dry=0,
        )
    fish(p, q, np.exp(1j * np.angle(X(1, 0) - q)), c * 0.6 + LIL * 0.3, r)


def _ear(p, q, u, c, r):
    X = upright(q, u, r)  # an ear armed with a knife
    poly(p, [X(0.2, 0.25), X(1.9, 0.75), X(2.0, 0.45), X(0.3, -0.15)], r * 0.2, WHT * 0.85, 4)
    a = np.linspace(-0.6, 4.4, 16)
    poly(p, X(0.72 * np.cos(a), np.sin(a)), r * 0.28, FLESH, 4.5)
    p.stroke(X(0.42 * np.cos(a), 0.12 + 0.62 * np.sin(a)), r * 0.14, FLESH * 0.6, dry=0)


def _owl(p, q, u, c, r):
    X = upright(q, u, r)
    a = np.linspace(0, 6.1, 14)
    poly(p, X(0.75 * np.cos(a), 1.05 * np.sin(a)), r * 0.28, BRN, 4.5)
    for m in (-1, 1):
        p.blob(X(0.33 * m, 0.42), r * 0.3, YEL, w=r * 0.2)
        p.ring(X(0.33 * m, 0.42), r * 0.3, 3.5, INK)
        p.blob(X(0.33 * m, 0.42), r * 0.12, INK, w=5)
        p.line(X(0.3 * m, 0.85), X(0.62 * m, 1.35), r * 0.2, BRN * 0.7, n=4)
    poly(p, [X(-0.12, 0.25), X(0.12, 0.25), X(0, -0.05)], 6, ORA, 3)


def _shape(p, q, u, c, r, k):
    """A disc, a triangle or a checkerboard."""
    X = upright(q, u, r)
    if k == 0:
        for v, h in ((1, INK), (0.8, c), (0.4, YEL)):
            p.blob(q, v * r, h, w=r * 0.4)
    elif k == 1:
        poly(p, [X(0, 1.1), X(1, -0.8), X(-1, -0.8)], r * 0.3, c, 4)
    else:
        for i in range(3):
            for j in range(3):
                x, y = 0.66 * i - 1, 0.66 * j - 1
                square = [X(x, y), X(x + 0.62, y), X(x + 0.62, y + 0.62), X(x, y + 0.62)]
                poly(p, square, r * 0.22, INK if (i + j) % 2 else c, 2)


def paint_fountain(st, p, f, t):
    source = W * (0.5 + 0.93j)
    st.springs(p, f, "coil", 5, 14, 13, YEL)
    st.springs(p, f, "web", 3.4, 9, 9, ORA)
    st.springs(p, f, "string", 4.4, 9, 11, WHT)
    st.smears(p, f, 8)
    u = np.linspace(0, 1, 26)
    for j, n in enumerate(st.s.vessels):  # a jet for each vessel, and none goes empty
        w = st.s.widths[j] * st.px * 0.72
        q = st.Z(st.node[n, f])
        rim = q + 1.0j * w
        z = source + (rim - source).real * u + 1j * ((rim - source).imag * u**2 + 130 * u * (1 - u))
        for width, c in ((13, BLU), (7, col("#9fd0ee"))):
            p.stroke(z, width, c, dry=0.02)
        for k in range(4):
            i = int(((1.1 * t + k / 4 + 0.1 * j) % 1) * 24)
            p.blob(z[i], 8, WHT, w=6)
    p.blob(source, 52, BLU, w=20)
    p.ring(source, 52, 7, INK)
    face(p, source, 38, 0.1 * np.sin(2 * t), 0.4, 2, -1j, t)
    q = st.node[0, f]
    st.hero(p, st.Z(q), 1.3 * st.px, 0.08 * np.sin(1.6 * t), t, st.look(q, f), body=True)
    if st.person:  # a flute for the wanderer
        c, r = st.Z(q), 1.3 * st.px
        a, b = c + r * (-1.0 - 1.75j), c + r * (1.0 - 1.35j + 0.05j * np.sin(3 * t))
        p.line(a, b, 25, INK, n=6, dry=0)
        p.line(a, b, 16, col("#d8a860"), n=6, dry=0)
        for v in (0.35, 0.45, 0.55, 0.65, 0.75):
            p.blob(a + (b - a) * v, 5, INK, w=5)
        for v in (0.4, 0.7):
            p.blob(a + (b - a) * v - 7j, 17, FLESH, w=12)
            p.ring(a + (b - a) * v - 7j, 17, 4, INK)
    st.things(p, f, 0.40, kit=[_flowerlet, duck, _apple_bob, varenyk, cat, mushroom])
    for j, n in enumerate(st.s.vessels):
        w, z = st.s.widths[j] * st.px * 0.72, st.Z(st.node[n, f])
        e = np.exp(0.08j * np.sin(1.9 * t + j))
        X = lambda x, y: z + w * (x + 1j * y) * e
        jug = [
            (-0.7, 1.0),
            (0.7, 1.0),
            (0.55, 0.65),
            (1.0, 0.0),
            (0.75, -0.8),
            (-0.75, -0.8),
            (-1.0, 0.0),
            (-0.55, 0.65),
        ]
        poly(p, [X(x, y) for x, y in jug], max(12, 0.35 * w), [RED, ORA, GRN, HOT, LIL, TUR][j], 6)
        p.line(X(-0.66, 1.02), X(0.66, 1.02), max(9, 0.17 * w), col("#9fd0ee"), n=6, dry=0)
        x = np.linspace(-0.85, 0.85, 13)
        p.stroke(X(x, -0.55 + 0.1 * (-1) ** np.arange(13)), 5, WHT, dry=0)
        face(
            p,
            X(0, 0.02),
            0.45 * w,
            0.1 * np.sin(2 * t + j),
            0.2 + 0.1 * np.sin(4 * t + j),
            j,
            st.look(st.node[n, f], f),
            t,
        )
    if st.person:
        for k, (i, x, y, size) in enumerate(
            ((0, 0.5, 0.05, 40), (2, 0.09, 0.06, 60), (3, 0.91, 0.06, 60))
        ):
            formula(
                p,
                FORMULAS[st.person][i],
                W * x + 1j * (W * y + 7 * np.sin(1.6 * t + k)),
                size,
                INK,
                0,
                5,
            )


PAINTERS = {
    "fountain": paint_fountain,
    "hammock": paint_hammock,
    "varenyky": paint_varenyky,
    "laundry": paint_laundry,
    "pantheon": paint_pantheon,
    "butterfly": paint_butterfly,
    "television": paint_television,
    "panopticon": paint_panopticon,
    "collage": paint_collage,
    "duckrabbit": paint_duckrabbit,
    "ladder": paint_ladder,
    "new_year": paint_new_year,
    "april_fish": paint_april_fish,
    "vyshyvanka": paint_vyshyvanka,
    "mykolai": paint_mykolai,
    "clocks": paint_clocks,
    "coils": paint_coils,
    "apples": paint_apples,
    "valentine": paint_valentine,
    "pi_day": paint_pi_day,
    "shamrock": paint_shamrock,
    "cosmos": paint_cosmos,
    "pysanka": paint_pysanka,
    "kupala": paint_kupala,
    "sunflower": paint_sunflower,
    "pumpkin": paint_pumpkin,
    "wormhole": paint_wormhole,
    "branes": paint_branes,
    "rose": paint_rose,
    "balloon": paint_balloon,
    "stave": paint_stave,
    "strings": paint_strings,
    "knot": paint_knot,
    "stars": paint_stars,
    "ufo": paint_ufo,
    "octopus": paint_octopus,
    "tree": paint_tree,
    "garland": paint_garland,
    "sleigh": paint_sleigh,
    "dance": paint_dance,
    "puppet": paint_puppet,
}


class Renderer:
    """Paints single frames of one simulated scene."""

    def __init__(self, name, scene, result, person=None, hat=False, fps=24):
        self.name, self.fps = name, fps
        self.stage = Stage(scene, result, person, hat)
        self.artist = TECHNIQUES.get(name)
        if self.artist:  # painted in a technique of its own
            ground_of, _, finish = self.artist
            self.back = ground_of(self.stage)
            self.finish = finish() if finish else None
            return
        self.canvas = Canvas()
        self.grounds = [self.canvas.show(ground(k, *GROUNDS[name])) for k in range(3)]

    def frame(self, f):
        if self.artist:
            sheet = Sheet(self.back)
            self.artist[1](sheet, self.stage, f, f / self.fps)
            return self.finish(sheet.image) if self.finish else sheet.image
        b = f // BOIL
        p = Paint(1000 + b % 7)
        PAINTERS[self.name](self.stage, p, f, f / self.fps)
        image = self.canvas.varnish(self.canvas.show(p, self.grounds[(b // 2) % 3]))
        style = STYLES.get(self.name)
        return style(image, f, self.fps, self.stage) if style else image


def render(name, scene, result, path, person=None, hat=False, fps=24, frames=None):
    """Paint every frame and encode an H.264 video at ``path``."""
    r = Renderer(name, scene, result, person, hat, fps)
    return encode((r.frame(f) for f in (range(r.stage.T) if frames is None else frames)), path, fps)


# Telegram does not read the size, length and preview of a video above 10 MB and shows
# it as a tiny one. At this rate the usual 15 seconds stay below that.
MAX_KBPS = 4800


def encode(pictures, path, fps=24, crf=25):
    """Write W x W RGB pictures as an H.264 video small enough for Telegram."""
    ffmpeg = _find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError("Painted scenes need ffmpeg")
    command = [
        ffmpeg,
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{W}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        str(crf),
        "-maxrate",
        f"{MAX_KBPS}k",
        "-bufsize",
        f"{MAX_KBPS}k",
        "-preset",
        "medium",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        path,
    ]
    pipe = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for picture in pictures:
            pipe.stdin.write(picture.tobytes())
    finally:
        pipe.stdin.close()
        code = pipe.wait()
    if code:
        raise RuntimeError(f"ffmpeg exited with code {code}")
    return path
