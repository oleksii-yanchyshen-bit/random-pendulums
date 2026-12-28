"""Motion of the scenes in a technique of their own.

They are painted in ``artists.py``, ``thinkers.py`` and ``hyperreal.py``.
"""

from __future__ import annotations

import numpy as np

from .base import Scene, _family, _oval, _skin, _unit
from thinkers import life_steps


def _box(s, hub, w, h, k, m=0.12):
    """A braced rectangle around a hub; its corners start at the bottom left."""
    B = [s.node(s.pts[hub] + q, 0.1, m) for q in ((-w, -h), (w, -h), (w, h), (-w, h))]
    for i, j in ((0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)):
        s.edge(B[i], B[j], 210 * k, "hide")
    for q in B:
        s.edge(hub, q, 90 * k, "hide")
    return B


def television(rng):
    """The same man on every set; his portrait hangs behind them on the same springs."""
    s, k = Scene(g=4.0, d=0.012, half=5.4), rng.uniform(0.85, 1.25)
    c = s.node((0, 0.35), 0.4, 2.0)
    s.drive[c] = ((0.26, 0.2), (rng.uniform(0.42, 0.5), rng.uniform(0.65, 0.8)), (0, 0))
    sheet = [s.node(s.pts[c] + q, 0.1, 1.0) for q in ((-4.8, 0.62), (0, -2), (4.8, 0.62), (0, 2.5))]
    for i, j in ((0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)):
        s.edge(sheet[i], sheet[j], 380, "hide")
    for q in sheet:
        s.edge(c, q, 160, "hide")
    for q in sheet[::2]:
        _home(s, q, 36)
    s.sets = [(c, sheet)]
    for j, (x, y) in enumerate(((-3.85, 3.2), (3.85, 3.2), (3.85, -1.2), (-3.85, -1.2))):
        hub = s.node((x, y), 0.3, 0.5)
        B = _box(s, hub, 1.02, 0.868, k)
        for q in B:
            s.vel[q] = rng.uniform(-1.6, 1.6, 2)
        if y > 0:
            a = s.node((x, 5.1), 0.15)
            s.drive[a] = ((0.3, 0.2), (0.55 + 0.1 * j, rng.uniform(0.8, 1.0)), (j, 0))
            s.edge(a, B[2], 60, "string")
            s.edge(a, B[3], 60, "string")
        _home(s, hub, 17)
        s.sets.append((hub, B))
    left, right, low_right, low_left = (B for _, B in s.sets[1:])
    s.edge(left[1], low_left[2], 34, "string")
    s.edge(right[0], low_right[3], 34, "string")
    for a, pin, b in ((left[0], sheet[0], low_left[3]), (right[1], sheet[2], low_right[2])):
        s.edge(a, pin, 34, "string")
        s.edge(pin, b, 34, "string")
    # a microphone and a cup hang from one set, an ashtray and a steel ball from the other
    for (hub, B), side in zip(s.sets[3:], (1, -1)):
        inner, outer = B[:2] if side > 0 else B[1::-1]
        m = s.node(0.64 * s.pts[inner] + 0.36 * s.pts[outer], 0.1, 0.12)
        for q in (hub, inner, outer):
            s.edge(m, q, 210 * k, "hide")
        for q, l in ((inner, 1.12), (m, 0.80)):
            lean = -side * rng.uniform(0.35, 1.25)  # they start towards the middle of the picture
            s.pendulum(q, l * rng.uniform(0.94, 1.06), lean, (0.15, 0.24), rng.uniform(-1.6, 1.6))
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


def life(rng):
    """An elastic cloth on three moving hooks: the board of Conway's Game of Life."""
    s, k, n, m = Scene(g=5.0, d=0.02, half=5.4), rng.uniform(0.85, 1.2), 6, 7
    xs, ys = np.linspace(-4.1, 4.1, m), np.linspace(3.9, -1.2, n)
    s.grid = [[s.node((x, y), 0.1, 0.16) for x in xs] for y in ys]
    at = lambda i, j: s.grid[i][j]
    for i in range(n):
        for j in range(m):
            if j + 1 < m:
                s.edge(at(i, j), at(i, j + 1), 70 * k, "hide")
            if i + 1 < n:
                s.edge(at(i, j), at(i + 1, j), 70 * k, "hide")
            if i + 1 < n and j + 1 < m:
                s.edge(at(i, j), at(i + 1, j + 1), 26 * k, "hide")
                s.edge(at(i + 1, j), at(i, j + 1), 26 * k, "hide")
            s.vel[at(i, j)] = rng.normal(0, 1.2, 2)
    for j in (0, m // 2, m - 1):
        hook = s.node((xs[j], 4.9), 0.2)
        s.drive[hook] = _sway(rng, 0.45, 0.3, 0.4, 0.85)
        s.edge(hook, at(0, j), 60, "rope")
    s.hero = s.node((0, -2.6), 0.4, 1.5)
    for j in (2, 4):
        s.edge(at(n - 1, j), s.hero, 34, "rope")
    for i, j in ((n - 1, 0), (n - 1, m - 1), (n - 1, 1), (n - 1, m - 2)):
        s.bob(at(i, j), rng, 0.6, 4.0)
    s.board = max(  # the liveliest of a few random beginnings
        (rng.random((26, 42)) < 0.27 for _ in range(12)),
        key=lambda b: min(np.count_nonzero(a) for a in life_steps(b, 70)[::10]),
    )
    for y, x in ((2, 3), (2, 30), (18, 16)):  # and three gliders, whatever becomes of them
        s.board[y : y + 5, x : x + 5] = False
        for i, j in ((1, 2), (2, 3), (3, 1), (3, 2), (3, 3)):
            s.board[y + i, x + j] = True
    return s


def voronoi(rng):
    """Free masses tied to their neighbours; each owns the pane of glass around it."""
    s, k = Scene(g=0.6, d=0.01, half=5.4), rng.uniform(0.85, 1.25)
    s.hero = s.node((0, 0.1), 0.5, 3.0)
    s.drive[s.hero] = _sway(rng, 0.4, 0.35)
    s.cells = []
    for y in np.linspace(-4.7, 4.7, 7):
        for x in np.linspace(-4.7, 4.7, 7):
            p = np.array([x, y]) + rng.uniform(-0.42, 0.42, 2)
            if np.hypot(*p) > 2.2:
                s.cells.append(s.node(p, 0.1, 0.35))
    P = np.array([s.pts[q] for q in s.cells])
    for i, q in enumerate(s.cells):
        near = np.argsort(np.hypot(*(P - P[i]).T))[1:5]
        for j in near:
            if i < j or i not in np.argsort(np.hypot(*(P - P[j]).T))[1:5]:
                s.edge(q, s.cells[j], 7 * k, "came" if (i + j) % 3 == 0 else "hide")
        if np.hypot(*P[i]) < 3.3:
            s.edge(s.hero, q, 7 * k, "came" if i % 2 else "hide")
        s.vel[q] = rng.normal(0, 2.6, 2)
        if max(abs(P[i])) > 4.2:  # held by the frame
            post = s.node(P[i] * 1.12, 0.1)
            s.drive[post] = _sway(rng, 0.25, 0.25, 0.3, 0.8)
            s.edge(post, q, 16 * k, "hide")
    for i in rng.choice(len(s.cells), 6, replace=False):
        s.bob(s.cells[i], rng, 0.5)
    return s


def fractal(rng):
    """A slow double pendulum picks a point of the Mandelbrot set; the rest swings along."""
    s = Scene(g=1.5, d=0.004, half=5.4)
    s.map = s.node((-3.1, -3.0), 0.2)
    s.drive[s.map] = ((0, 0), (0.5, 0.5), (0, 0))
    s.pendulum(
        s.map,
        0.82,
        rng.choice((-1, 1)) * rng.uniform(1.7, 2.6),
        (0.15, 0.2),
        rng.uniform(-1.5, 1.5),
    )
    s.hero = s.node((2.0, -1.0), 0.5, 2.4)
    knots = [s.node((x, y), 0.15, 0.4) for x, y in ((0.4, 1.9), (3.7, 1.7), (-1.0, 0.6))]
    tops = [s.node((x, y), 0.2) for x, y in ((-1.6, 4.2), (1.6, 4.9), (4.7, 4.1))]
    for q in tops:
        s.drive[q] = _sway(rng, 0.5, 0.35)
    for a, b, v in ((0, 0, 30), (1, 0, 26), (1, 1, 26), (2, 1, 30), (0, 2, 22)):
        s.edge(tops[a], knots[b], v, "coil")
    for q, v in zip(knots, (34, 34, 16)):
        s.edge(q, s.hero, v, "coil")
        s.bob(q, rng, 0.65)
    s.edge(knots[0], knots[2], 14, "coil")
    s.bob(tops[0], rng, 0.6)
    s.vel[s.hero] = rng.normal(0, 1.5, 2)
    _home(s, s.hero, 9)
    return s


def string_figure(rng):
    """Cat's cradle: two hands move, the threads between their fingers do the rest."""
    s, k = Scene(g=3.0, d=0.015, half=5.4), rng.uniform(0.85, 1.2)
    tips = np.array([(-3.7, 3.6), (-3.0, 3.2), (-2.55, 2.5), (-2.5, 1.6), (-2.9, 0.75)])
    s.hands = []
    for side in (1, -1):
        phase, hand = rng.uniform(0, 6), []
        for i, (x, y) in enumerate(tips):
            q = s.node((side * x, y), 0.1)
            s.drive[q] = ((0.34, 0.26), (0.42, 0.63), (phase + 0.25 * i, phase + 0.5 * i))
            hand.append(q)
        s.hands.append(hand)
    s.lines, beads = [], []
    for i, j in [(i, i) for i in range(5)] + [(i, i + 1) for i in range(4)] + [(4, 0)]:
        a, b = s.hands[0][i], s.hands[1][j]
        inner = []
        for u in (0.25, 0.5, 0.75):
            q = s.node(
                s.pts[a] * (1 - u) + s.pts[b] * u - np.array([0, 0.25 * np.sin(np.pi * u)]),
                0.1,
                0.09,
            )
            s.vel[q] = rng.normal(0, 2.4, 2)
            inner.append(q)
        chain = [a, *inner, b]
        for x, y in zip(chain, chain[1:]):
            s.edge(x, y, 48 * k, "thread")
        s.lines.append(chain)
        beads.append(inner)
    s.slack["thread"] = 0.9
    for a, b in zip(beads, beads[1:]):  # threads that cross hold each other
        s.edge(a[1], b[1], 12 * k, "hide")
    s.hero = s.node((0, -2.6), 0.4, 1.5)
    low = sorted((q for line in beads for q in line), key=lambda q: s.pts[q][1])
    for q in (low[0], low[2]):
        s.edge(q, s.hero, 26, "coil")
    for x in (-4.6, 4.6):
        post = s.node((x, -3.9), 0.1)
        s.drive[post] = _sway(rng, 0.2, 0.3)
        s.edge(post, s.hero, 9, "coil")
    for line, i in ((0, 0), (1, 2), (3, 0), (4, 2), (7, 1), (2, 2)):
        s.bob(beads[line][i], rng, 0.6)
    return s


def spheres(rng):
    """Balls in the densest packing of the plane, shaken around a big one."""
    s, k = Scene(g=0.8, d=0.012, half=5.4), rng.uniform(0.85, 1.2)
    s.R, s.big = 0.53, 1.72
    s.hero = s.node((0, 0), 0.5, 3.0)
    s.drive[s.hero] = _sway(rng, 0.5, 0.45, 0.45, 0.8)
    s.balls, s.colour, where = [], [], {}
    for i in range(-5, 6):
        for j in range(-5, 6):
            p = 1.12 * np.array([i + j / 2, j * np.sqrt(3) / 2])
            if 2.1 < np.hypot(*p) < 5.6:
                where[i, j] = q = s.node(p, 0.2, 0.3)
                s.balls.append(q)
                s.colour.append((i + 3 * j) % 7)
                s.vel[q] = rng.normal(0, 2.0, 2)
    for (i, j), q in where.items():
        for di, dj in ((1, 0), (0, 1), (-1, 1)):
            if (i + di, j + dj) in where:
                s.edge(q, where[i + di, j + dj], 40 * k, "coil")
        for di, dj in ((1, 1), (2, -1), (1, -2)):  # keeps the sheet from folding
            if (i + di, j + dj) in where:
                s.edge(q, where[i + di, j + dj], 14 * k, "hide")
        far = np.hypot(*s.pts[q])
        if far < 3.5:
            s.edge(s.hero, q, 14 * k, "hide")
        elif far > 4.4:  # the rim hangs on the frame
            post = s.node(s.pts[q] * (1 + 2 / far), 0.1)
            s.drive[post] = _sway(rng, 0.3, 0.3, 0.3, 0.6)
            s.edge(post, q, 12 * k, "hide")
    outer = sorted(s.balls, key=lambda q: -np.hypot(*s.pts[q]))
    for q in rng.choice(outer[:12], 5, replace=False):
        s.bob(int(q), rng, 0.55)
    return s


def exclusion(rng):
    """One chair pulls two equal fermions; a spring between them forbids it."""
    s, side = Scene(g=1.5, d=0.006, half=5.4), rng.choice((-1, 1))
    s.seat = s.node((0, -0.9), 0.4)
    s.drive[s.seat] = _sway(rng, 0.9, 0.12, 0.3, 0.5)
    s.twins = [
        s.node((-2.5, 1.6 + 0.6 * side), 0.4, 1.4),
        s.node((2.5, 1.6 - 0.6 * side), 0.4, 1.4),
    ]
    for q, v in zip(s.twins, (1, -1)):
        s.edge(s.seat, q, 13, "coil")
        s.vel[q] = (v * rng.uniform(3, 5), rng.uniform(-2, 2))
    s.edge(*s.twins, 17, "apart")
    s.slack.update(coil=0.55, apart=0.78, hang=1.0)
    for x, q in zip((-4.4, 4.4), s.twins):
        top = s.node((x, 4.6), 0.2)
        s.drive[top] = _sway(rng, 0.35, 0.3)
        s.edge(top, q, 8, "coil")
        s.bob(top, rng, 0.62, 4)
    for q in s.twins:
        s.bob(q, rng, 0.95, 3)
        _home(s, q, 5)
    s.pairs = []
    for y, xs in ((-3.55, (-2.9, 0.0, 2.9)), (-4.72, (0.0,))):
        for x in xs:
            pair = [s.node((x + d, y), 0.2, 0.3) for d in (-0.5, 0.5)]
            for d, q in zip((-1.1, 1.1), pair):
                post = s.node((x + d, y), 0.1)
                s.drive[post] = _sway(rng, 0.06, 0.07, 0.8, 1.6)
                s.edge(post, q, 26, "hide")
                s.vel[q] = (rng.normal(0, 0.8), rng.normal(0, 1.2))
            s.edge(*pair, 30, "hide")
            s.pairs += pair
    return s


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


def rhizome(rng):
    """Any point can be connected to any other: a net of tubers without a centre."""
    s, k = Scene(g=2.0, d=0.012, half=5.4), rng.uniform(0.85, 1.2)
    s.hero = s.node((0.9, -0.6), 0.45, 1.8)
    spots = [(-3.0, 3.4), (-0.7, 3.0), (1.9, 3.6), (4.1, 2.4), (-3.6, 0.6), (-1.7, 1.2)]
    spots += [(-3.0, -2.2), (-1.4, -3.9), (3.9, -0.9), (3.3, -3.6)]
    s.tubers = [s.node(np.array(p) + rng.uniform(-0.35, 0.35, 2), 0.2, 0.5) for p in spots]
    for q in s.tubers:
        s.vel[q] = rng.normal(0, 2.2, 2)
    s.orchid = int(rng.choice((1, 5)))
    s.ends = []
    for x, y in (
        (-5.0, 4.6),
        (0.4, 5.0),
        (5.0, 4.6),
        (-5.0, -1.0),
        (-4.4, -4.6),
        (0.9, -5.0),
        (5.0, -2.6),
    ):
        q = s.node((x, y), 0.1)
        s.drive[q] = _sway(rng, 0.4, 0.35, 0.3, 0.7)
        s.ends.append(q)
        near = min(s.tubers, key=lambda j: np.hypot(*(s.pts[j] - s.pts[q])))
        s.edge(q, near, 22 * k, "wire")
    pairs = [(a, b) for i, a in enumerate(s.tubers) for b in s.tubers[i + 1 :]]
    length = lambda e: np.hypot(*(s.pts[e[0]] - s.pts[e[1]]))
    links = {e for q in s.tubers for e in sorted((e for e in pairs if q in e), key=length)[:2]}
    rest = [e for e in pairs if e not in links and length(e) < 6]
    links |= {rest[i] for i in rng.choice(len(rest), 4, replace=False)}
    for i, (a, b) in enumerate(sorted(links)):
        s.edge(a, b, 13 * k, "pipe" if i % 3 == 0 else "wire")
    for q in sorted(s.tubers, key=lambda j: np.hypot(*(s.pts[j] - s.pts[s.hero])))[:4]:
        s.edge(q, s.hero, 12 * k, "wire")
    _home(s, s.hero, 9)
    for q in s.tubers:
        _home(s, q, 2)
    for i in rng.permutation([0, 2, 3, 4, 6]):
        s.bob(s.tubers[i], rng, 0.72, 3.5)
    return s
