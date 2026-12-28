"""Birthday scenes: how they move and how they are painted."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

from .base import FLESH, Scene, _apple, _apple_bob, _loop_gap, _net_curve, _skin, _unit
from artists import outline as _outline
from painting import (
    BAND,
    BLU,
    BRN,
    CC,
    GRN,
    HOT,
    INK,
    LIL,
    LILC,
    ORA,
    PNK,
    RED,
    THINGS,
    TUR,
    VIO,
    W,
    WHT,
    YEL,
    band,
    bauble,
    cat,
    col,
    curve,
    duck,
    face,
    fish,
    head,
    mushroom,
    poly,
    telly,
    upright,
)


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
