"""Scenes for Sundays, painted with the house brush."""

from __future__ import annotations

import numpy as np

from .base import FLESH, Scene, _family, _flower, _flowerlet, _loop_gap, _net_curve, _skin
from artists import outline as _outline, head_of
from painting import (
    BLU,
    BRN,
    GRN,
    INK,
    ORA,
    PNK,
    RED,
    W,
    WHT,
    YEL,
    boot,
    cat,
    col,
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
    varenyk,
)
from portraits import CHARACTER, LOOKS, portrait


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
    snore, skin, size = 0.16 + 0.14 * np.sin(2.1 * t), FLESH, 1.0
    if st.person in CHARACTER:
        head = head_of(st, c, r, rot)
        portrait(p, c, r, rot, snore, 0j, t, st.person, False)
        x, size, skin = CHARACTER[st.person].get("eye_x", 0.31), 0.62, col(LOOKS[st.person]["skin"])
        eyes = [head(-x, 0.10), head(x, 0.10)]
    else:
        face(p, c, r, rot, snore, 3, 0j, t)
        eyes = [c + r * (sx * 0.36 + 0.29j) * np.exp(1j * rot) for sx in (-1, 1)]
    for q in eyes:  # closed eyelids
        p.blob(q, 0.31 * size * r, skin, w=0.18 * size * r)
        p.stroke(
            q + 0.27 * size * r * np.exp(1j * (rot + np.linspace(np.pi * 1.08, np.pi * 1.92, 9))),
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
