"""Single-day festivals: motion and painting."""

from __future__ import annotations

import numpy as np

from .base import (
    Scene,
    _body,
    _family,
    _flower,
    _flowerlet,
    _loop_gap,
    _net_curve,
    _oval,
    _skin,
    _starlet,
    _unit,
)
from artists import outline as _outline
from painting import (
    BLU,
    BRN,
    CC,
    GRN,
    HOT,
    INK,
    LIL,
    ORA,
    PNK,
    RED,
    TUR,
    VIO,
    W,
    WHT,
    YEL,
    bauble,
    boot,
    cake,
    cat,
    cow,
    curve,
    donut,
    duck,
    face,
    fish,
    formula,
    mug,
    mushroom,
    pickles,
    poly,
    sausage,
    telly,
    upright,
    varenyk,
)


def _heart(n, R):
    t = 2 * np.pi * np.arange(n) / n
    y = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
    return R / 16 * np.column_stack([16 * np.sin(t) ** 3, y + 2])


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


def _gift(p, q, u, c, r):
    X = upright(q, u, r)
    poly(p, [X(-0.8, 0.6), X(0.8, 0.6), X(0.8, -0.8), X(-0.8, -0.8)], r * 0.3, c, 4)
    p.line(X(0, 0.6), X(0, -0.8), r * 0.22, YEL, n=4, dry=0.05)
    for m in (-1, 1):
        p.stroke([X(0, 0.6), X(m * 0.45, 1.1), X(m * 0.6, 0.7), X(0, 0.6)], r * 0.16, YEL, dry=0.05)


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
