"""Scenes for one person only, painted with the house brush."""

from __future__ import annotations

import numpy as np
from functools import lru_cache

from .base import FLESH, Scene, _apple_bob, _body, _flowerlet, _net_curve, _skin, _starlet, _unit
from .formulas import FORMULAS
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
    cat,
    col,
    cow,
    curve,
    donut,
    duck,
    face,
    fish,
    formula,
    head,
    mug,
    mushroom,
    pickles,
    poly,
    sausage,
    telly,
    upright,
    varenyk,
)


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


def _ticket(p, q, u, c, r):
    """A scrap of paper with scribbles."""
    X = upright(q, u, r)
    poly(p, [X(-0.7, 0.9), X(0.75, 0.8), X(0.7, -0.95), X(-0.75, -0.85)], r * 0.3, WHT, 4)
    for y in (0.45, 0.1, -0.25, -0.6):
        x = np.linspace(-0.45, 0.45, 7)
        p.stroke(X(x, y + 0.06 * (-1) ** np.arange(7)), r * 0.09, INK, dry=0.05)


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
