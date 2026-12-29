"""The first of his Mythologies is about wrestling, where every gesture means what it says. Tonight the Author,
masked and enormous, against the Reader, who has a book to finish. The Author is dead, he
counts to three, and under the mask it is Barthes himself. A letterpress fight bill."""

import numpy as np

from artists import Flat, Sheet, bobs, loop, noise, oval, _COLS, _ROWS, _byte
from painting import W, col, curve
from portraits import portrait
from scenes.base import Scene
from scenes.techniques import _sway

INK, PAPER, RED, BLUE = col("#16141c"), col("#fbf0d2"), col("#dd2b2b"), col("#1d57a6")
YELLOW, PINK, SKIN, GOLD = col("#ffd21f"), col("#f0417a"), col("#f2b48c"), col("#f5b820")
NX = 13
PAF, BOUM, OFF, DINNER = 4.95, 7.4, 10.9, 12.0
BACK = 170, 910  # the posts behind
FRONT = 40, 1040


def motion(rng):
    s, k = Scene(g=1.2, d=0.012, half=5.4), rng.uniform(0.9, 1.1)
    s.rope = []
    for j in range(3):
        row = []
        for i in range(NX):
            x = (BACK[0] + (BACK[1] - BACK[0]) * i / (NX - 1)) / 100 - 5.4
            q = s.node((x, -0.95 + 0.85 * j), 0.1, 0.12)
            if i in (0, NX - 1):
                s.drive[q] = ((0, 0), (1, 1), (0, 0))
            else:
                s.vel[q] = (rng.normal(0, 0.5), rng.normal(0, 1.3))
            if i:
                s.edge(row[-1], q, 26 * k, "hide")
            row.append(q)
        s.rope.append(row)
    for i, x in enumerate((-4.6, 4.6)):  # the lamps over the ring
        top = s.node((x, 5.5), 0.1)
        s.drive[top] = _sway(rng, 0.12, 0.03, 0.4, 0.7)
        s.pendulum(top, 0.62, rng.uniform(0.5, 0.9) * rng.choice((-1, 1)), (0.12, 0.3), 0)
    return s


def ground(st):
    x, y = _COLS / W, 1 - _ROWS / W
    v = np.clip(y + 0.10 * np.sin(5 * x), 0, 1)[..., None]  # two inks in one duct
    a, b, c = YELLOW, col("#ff8a1f"), PINK
    im = np.where(v > 0.55, b + (a - b) * (v - 0.55) / 0.45, c + (b - c) * v / 0.55)
    z = _COLS - 540 + 1j * (W - _ROWS - 560)
    ray = np.sin(np.angle(z) * 16) > 0
    im = np.where(ray[..., None], im * 0.5 + 0.5 * YELLOW, im)
    p = 15  # a coarse screen of dots, growing to the edges
    u, w = (_COLS + _ROWS) / p, (_COLS - _ROWS) / p
    d = np.hypot(u % 1 - 0.5, w % 1 - 0.5)
    size = np.clip((abs(z) / 760) ** 2 * 0.52, 0, 0.5)
    im = np.where((d < size)[..., None], im * 0.35 + 0.65 * RED, im)
    sh = Sheet(_byte(im))
    sh.fill([0, W, W + 26j, 26j], INK)
    sh.fill([1j * 896, W + 1j * 896, W + 1j * W, 1j * W], INK)
    sh.fill([1j * 884, W + 1j * 884, W + 1j * 890, 1j * 890], INK)
    return sh.image


def _ease(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def _mat(x, t):
    """How far the floor gives at ``x``."""
    u = t - BOUM
    y = 0.0 * x
    if u > 0:
        wave = np.exp(-1.7 * u) * np.cos(11 * u)
        y = y - 95 * wave * np.exp(-(((x - 390) / 260.0) ** 2))
    y = y - 9 * np.exp(-(((x - 660) / 80.0) ** 2))
    return y


def _limb(sh, a, b, l, bend, w, c):
    """Two bones from ``a`` to ``b``."""
    d = b - a
    r = min(abs(d), 1.98 * l)
    e = d / (abs(d) + 1e-6)
    b = a + r * e
    m = a + r * e / 2 + 1j * e * bend * np.sqrt(max(0, l * l - r * r / 4))
    z = np.array([a, m, b])
    return (lambda: sh.line(z, w + 9, INK), lambda: sh.line(z, w, c)), b


def _body(sh, hip, rot, s, hands, feet, kind, bend=(1, -1), t=0):
    """A wrestler in his own frame; returns the frame and where the head goes."""
    e = s * np.exp(1j * rot)
    X = lambda z: hip + e * z
    big = kind == "author"
    skin = SKIN if not big else col("#e79a6e")
    boot, trunk = (GOLD, INK) if big else (RED, BLUE)
    parts, ends = [], []
    for m, foot in zip((-1, 1), feet):
        p, q = _limb(sh, X(26 * m), X(foot), 76 * s, -m * 0.8, (44 if big else 25) * s, skin)
        parts.append(p)
        ends.append((q, 1))
    arms = []
    for m, hand, k in zip((-1, 1), hands, bend):
        p, q = _limb(
            sh, X((74 if big else 44) * m + 132j), X(hand), 74 * s, k, (42 if big else 20) * s, skin
        )
        arms.append((p, q))
    for p in parts:
        p[0]()
    for p in parts:
        p[1]()
    for q, _ in ends:
        sh.dot(q, (31 if big else 21) * s, boot, 1, 0.75, 0, INK, 6)
    w = 100 if big else 47
    chest = loop(
        [
            X(-44 - 10j),
            X(-0.62 * w + 70j),
            X(-w + 140j),
            X(-30 + 172j),
            X(30 + 172j),
            X(w + 140j),
            X(0.62 * w + 70j),
            X(44 - 10j),
        ],
        60,
    )
    sh.fill(chest, skin, 1, INK, 7)
    if big:
        for m in (-1, 1):
            sh.line(
                X(38 * m + 104j)
                + e * 34 * np.exp(1j * np.linspace(np.pi + 0.3, 2 * np.pi - 0.3, 12)),
                5,
                INK,
            )
        sh.line([X(-60 + 150j), X(46 - 2j)], 26 * s, GOLD)
        sh.line([X(60 + 150j), X(-46 - 2j)], 26 * s, GOLD)
        sh.dot(X(76j), 25 * s, RED, 1, 1, 0, INK, 5)
        sh.text("A", X(63j), 36 * s, PAPER, 1, rot, "poster")
    else:
        for k in range(4):
            sh.line([X(-18 + 1j * (70 + 18 * k)), X(18 + 1j * (70 + 18 * k))], 3, INK)
    sh.fill(
        [X(-52 + 24j), X(52 + 24j), X(46 - 26j), X(6 - 18j), X(-6 - 18j), X(-46 - 26j)],
        trunk,
        1,
        INK,
        6,
    )
    sh.line([X(-50 + 22j), X(50 + 22j)], 13 * s, GOLD)
    for p, q in arms:
        p[0]()
        p[1]()
        sh.dot(q, (27 if big else 15) * s, skin, 1, 1, 0, INK, 6)
    return X, [q for _, q in arms]


def _mask(sh, X, r, t, dazed, rot):
    """The Author: a crown, a mask, and a mouth that is always open."""
    z = loop(
        [
            X(v)
            for v in (
                -0.95 + 0.1j,
                -0.8 + 0.8j,
                1.0j,
                0.8 + 0.8j,
                0.95 + 0.1j,
                0.62 - 0.8j,
                -1.02j,
                -0.62 - 0.8j,
            )
        ],
        50,
    )
    sh.fill(z, INK, 1, GOLD, 0.09 * r)
    for m in (-1, 1):
        flame = [
            X(m * v.real + 1j * v.imag)
            for v in (
                0.12 + 0.05j,
                0.2 + 0.52j,
                0.55 + 0.45j,
                0.86 + 0.68j,
                0.78 + 0.1j,
                0.45 - 0.14j,
            )
        ]
        sh.fill(flame, RED, 1, GOLD, 0.05 * r)
        q = X(0.42 * m + 0.17j)
        if dazed:
            v = np.linspace(0, 5 * np.pi, 40)
            sh.dot(q, 0.25 * r, PAPER)
            sh.line(q + 0.045 * r * v / np.pi * np.exp(1j * (v + 6 * t)), 0.05 * r, INK)
        else:
            sh.fill(oval(q, 0.23 * r, 0.16 * r, rot + 0.35 * m), PAPER)
            sh.dot(q + 0.05 * r, 0.09 * r, INK)
            sh.line(
                [q - 0.26 * r * m * np.exp(1j * rot) * 0.9 + 0.30j * r * 1, q + 0.0 + 0.10j * r],
                0.0,
                INK,
            )
    gape = 0.16 + 0.12 * abs(np.sin(8 * t))
    sh.fill(
        [X(0.42 * np.cos(a) + 1j * (-0.46 + gape * np.sin(a))) for a in np.linspace(0, 6.2, 26)],
        PAPER,
        1,
        RED,
        0.08 * r,
    )
    sh.line([X(-0.36 - 0.46j), X(0.36 - 0.46j)], 0.05 * r, INK)
    crown = [
        X(v)
        for v in (
            -0.62 + 0.86j,
            -0.8 + 1.5j,
            -0.36 + 1.2j,
            1.62j,
            0.36 + 1.2j,
            0.8 + 1.5j,
            0.62 + 0.86j,
        )
    ]
    sh.fill(crown, GOLD, 1, INK, 0.08 * r)
    for v in (-0.8 + 1.5j, 1.62j, 0.8 + 1.5j):
        sh.dot(X(v), 0.1 * r, RED, 1, 1, 0, INK, 0.04 * r)


def _tone(v):
    v = np.clip(v, 0, 1)
    g = float(np.dot(v, (0.35, 0.5, 0.15)))
    if g < 0.28:
        return INK
    if v[0] - v[2] > 0.10:
        return (RED * 0.8, col("#dd8a5e"), SKIN, col("#fcd9b2"))[
            int(np.clip((g - 0.28) / 0.15, 0, 3))
        ]
    return (BLUE * 0.8, col("#8fa0b8"), col("#d6d2c4"), PAPER)[
        int(np.clip((g - 0.28) / 0.18, 0, 3))
    ]


def _reader_head(sh, X, t, up):
    sh.fill(
        loop(
            [
                X(v)
                for v in (
                    -0.8 + 0.1j,
                    -0.62 + 0.8j,
                    0.95j,
                    0.62 + 0.8j,
                    0.8 + 0.1j,
                    0.5 - 0.75j,
                    -0.95j,
                    -0.5 - 0.75j,
                )
            ],
            44,
        ),
        SKIN,
        1,
        INK,
        6,
    )
    hair = [
        X(v)
        for v in (
            -0.85 + 0.2j,
            -0.95 + 0.9j,
            -0.5 + 1.25j,
            0.1 + 1.12j,
            0.6 + 1.3j,
            0.95 + 0.8j,
            0.8 + 0.3j,
            0.4 + 0.68j,
            -0.3 + 0.62j,
        )
    ]
    sh.fill(loop(hair, 50), RED * 0.75, 1, INK, 6)
    for m in (-1, 1):
        q = X(0.38 * m + 0.08j)
        sh.dot(q, 14, PAPER, 1, 1, 0, INK, 5)
        sh.dot(q + (-3 + 6j if up else -5 - 5j), 5, INK)
    sh.line([X(-0.1 + 0.1j), X(0.1 + 0.1j)], 5, INK)
    sh.line([X(-0.2 - 0.52j), X(0.22 - 0.5j)], 5, INK)
    sh.line([X(-0.08 - 0.1j), X(-0.2 - 0.28j), X(0 - 0.28j)], 4, INK)


def _book(sh, q, rot, s, flip):
    e = s * np.exp(1j * rot)
    X = lambda z: q + e * z
    sh.fill([X(v) for v in (-62 - 44j, 62 - 44j, 62 + 44j, -62 + 44j)], BLUE, 1, INK, 6)
    for m in (-1, 1):
        sh.fill(
            X(m * np.array([2 - 36j * m, 54 - 38j * m, 54 + 40j * m, 2 + 34j * m])),
            PAPER,
            1,
            INK,
            3,
        )
        for k in range(5):
            y = 24 - 12 * k
            sh.line([X(12 * m + 1j * y), X(46 * m + 1j * y)], 4, INK, 0.7)
    if 0 < flip < 1:
        a = np.exp(1j * np.pi * flip)
        w = 54 * a.real
        sh.fill(
            [X(-36j), X(w - 36j + 20j * a.imag), X(w + 40j + 24j * a.imag), X(34j)],
            col("#fffaf0"),
            1,
            INK,
            4,
        )


def _star(sh, q, r, n, c, edge, turn=0.0, seed=1):
    k = np.random.default_rng(seed).uniform(0.85, 1.15, 2 * n)
    a = np.exp(1j * (np.arange(2 * n) * np.pi / n + turn))
    sh.fill(q + r * a * np.where(np.arange(2 * n) % 2, 0.66, 1.0) * k, c, 1, edge, 9)


def _bang(sh, q, word, size, age, life):
    if not 0 <= age < life:
        return
    pop = 1 + 0.6 * np.exp(-9 * age) * np.cos(20 * age)
    out = 1 - np.clip((age - life + 0.15) / 0.15, 0, 1)
    size = size * pop * out + 1
    _star(sh, q, size * (0.30 * len(word) + 0.75), 11, RED, INK, 0.1 * np.sin(9 * age))
    _star(sh, q, size * (0.26 * len(word) + 0.58), 11, YELLOW, INK, 0.1 * np.sin(9 * age))
    for d, c in ((5 - 6j, INK), (0, PAPER)):
        sh.text(word, q - 0.37j * size + d, size, INK if c is INK else RED, 1, 0.07, "poster")


def _author(t):
    """hip, turn, hands, feet of the Author."""
    stand = [-58 - 138j, 58 - 138j]
    floor = 300 + 138
    if t < 2.4:
        b = abs(np.sin(2 * np.pi * t / 1.2))
        x = 300 + 30 * np.sin(2.6 * t)
        hands = (
            [-118 + 1j * (190 + 34 * b), 118 + 1j * (190 + 34 * b)]
            if t % 2.4 < 1.3
            else [-60 + 30j + 20 * b, 60 + 30j - 20 * b]
        )
        return x + 1j * (floor + 14 * b), 0.05 * np.sin(5 * t), hands, stand
    run = [90j * 0 + z for z in stand]
    s = np.sin(22 * t)
    run = [-50 * s - 118j + 24j * max(0, s), 50 * s - 118j + 24j * max(0, -s)]
    reach = [-70 + 215j, 90 + 205j]
    if t < 3.05:
        v = (t - 2.4) / 0.65
        x = 300 + 690 * _ease(v) if v < 1 else 990
        y = floor + 330 * np.exp(-(((x - 660) / 190) ** 2))
        return x + 1j * y, -0.25 - 0.95 * np.exp(-(((x - 660) / 170) ** 2)), reach, run
    if t < 3.55:
        v = (t - 3.05) / 0.5
        return (
            990 + 60 * np.sin(np.pi * v) + 1j * floor,
            0.35 - 0.2 * v,
            [-110 + 180j, 90 + 190j],
            [-70 - 128j, 20 - 138j],
        )
    if t < 4.1:
        v = (t - 3.55) / 0.55
        x = 990 - 890 * _ease(v)
        y = floor + 330 * np.exp(-(((x - 660) / 190) ** 2))
        return (
            x + 1j * y,
            0.25 + 0.95 * np.exp(-(((x - 660) / 170) ** 2)),
            [-90 + 205j, 70 + 215j],
            run,
        )
    if t < 4.6:
        v = (t - 4.1) / 0.5
        return (
            100 - 66 * np.sin(np.pi * v) + 1j * floor,
            -0.35 + 0.2 * v,
            [-90 + 190j, 110 + 180j],
            [-20 - 138j, 70 - 128j],
        )
    if t < PAF:
        v = (t - 4.6) / (PAF - 4.6)
        return 100 + 395 * v**1.3 + 1j * (floor + 10 * abs(s)), -0.4 * v, reach, run
    wild = [-90 + 1j * (150 + 90 * np.sin(17 * t)), 90 + 1j * (150 + 90 * np.cos(17 * t))]
    kick = [-70 - 90j + 40 * np.sin(15 * t), 70 - 90j + 40 * np.cos(15 * t)]
    if t < BOUM:
        v = t - PAF
        if v < 1.2:
            return 495 - 90 * v + 1j * (floor + 900 * v), 7.5 * v, wild, kick
        u = BOUM - t
        return 390 + 1j * (380 + 1700 * u), np.pi / 2 + 3 * u, wild, kick
    return 390 + 352j, np.pi / 2, [-128 + 90j, 128 + 150j], [-64 - 125j, 40 - 138j]


def _crowd(sh, t, heat):
    r = np.random.default_rng(8)
    for row, y0, c in ((0, 92, BLUE * 0.75), (1, 38, INK)):
        for k in range(12):
            x = -20 + 98 * k + 49 * row + r.uniform(-12, 12)
            f, p = r.uniform(5, 8), r.uniform(0, 6)
            y = y0 + r.uniform(-10, 12) + (4 + 26 * heat) * abs(np.sin(f * t + p))
            sh.fill([x - 46 - 40j, x - 40 + 1j * (y - 22), x + 40 + 1j * (y - 22), x + 46 - 40j], c)
            sh.dot(x + 1j * (y + 14), 31, c)
            kind = int(r.integers(5))
            if kind == 0:
                sh.fill(
                    [
                        x - 30 + 1j * (y + 30),
                        x + 30 + 1j * (y + 30),
                        x + 20 + 1j * (y + 62),
                        x - 20 + 1j * (y + 62),
                    ],
                    c,
                )
                sh.line([x - 42 + 1j * (y + 30), x + 42 + 1j * (y + 30)], 9, c)
            elif kind == 1:
                sh.dot(x + 1j * (y + 50), 16, c)
            elif kind == 2:
                for m in (-1, 1):
                    sh.fill(
                        [
                            x + 28 * m + 1j * (y + 16),
                            x + 26 * m + 1j * (y + 58),
                            x + 4 * m + 1j * (y + 40),
                        ],
                        c,
                    )
            if heat > 0.2 and r.random() < 0.75:
                for m in (-1, 1):
                    h = x + 50 * m + 12 * np.sin(1.3 * f * t + p + m) + 1j * (y + 40 + 44 * heat)
                    sh.line([x + 36 * m + 1j * (y - 26), h], 15, c)
                    sh.dot(h, 13, c)
            else:
                r.random()


def paint(sh, st, f, t):
    s = st.s
    boom = t - BOUM
    quake = 13 * np.exp(-3 * boom) * np.sin(50 * boom) if boom > 0 else 0.0
    dead = t > OFF
    word = "L'AUTEUR EST MORT" if dead else "CATCH !"
    pop = 1 + 0.35 * np.exp(-7 * (t - OFF)) if dead else 1 + 0.03 * np.sin(6 * t)
    size = (92 if dead else 148) * pop
    for d, c in ((7 - 8j, RED), (0, YELLOW)):
        sh.text(word, 540 + 988j - 0.37j * size + d, size, c, 1, 0, "poster")
    # the ring
    x = np.linspace(BACK[0], BACK[1], 40)
    far = x + 1j * (334 + quake + 0.8 * _mat(x, t))
    x = np.linspace(FRONT[0], FRONT[1], 40)
    near = x + 1j * (236 + quake + _mat(x, t))
    sh.fill(np.concatenate([near, [1040 + 90j, 40 + 90j]]), RED, 1, INK, 7)
    sh.fill(np.concatenate([far, near[::-1]]), PAPER, 1, INK, 8)
    for v in (0.2, 0.42, 0.68):
        sh.line(far + (near - far) * v, 3, BLUE, 0.55)
    for k in range(3, 40, 4):
        sh.line([far[k], near[k]], 3, BLUE, 0.55)
    words = "MYTHOLOGIES"
    for k, letter in enumerate(words):
        q = 540 + 74 * (k - 5)
        sh.text(letter, q + 1j * (172 + quake + _mat(q, t)), 62, PAPER, 1, 0, "poster")
    hip, turn, hands, feet = _author(t)
    ropes = st.Z(st.node[np.array(s.rope), f])
    hang = st.Z(st.node[np.array(s.rope)].mean(-1)) - st.Z(st.node[np.array(s.rope), 0])
    ropes = ropes - 0.85j * hang.imag  # tighter than their weight would have it
    for j in range(3):  # behind, and at the two sides, where he is caught
        z = curve(ropes[j] + 1j * quake * np.sin(np.linspace(0, np.pi, NX)), 50)
        sh.line(z, 15, INK)
        sh.line(z, 8, (RED, PAPER, BLUE)[j])
    push = {}
    if 3.05 <= t < 3.55 or 0 <= t - 3.55 < 0.7:
        push[1] = (
            max(0, hip.real - 940)
            if t < 3.55
            else 26 * np.exp(-5 * (t - 3.55)) * np.cos(28 * (t - 3.55))
        )
    if 4.1 <= t < 4.6 or 0 <= t - 4.6 < 0.7:
        push[0] = (
            max(0, 140 - hip.real)
            if t < 4.6
            else 26 * np.exp(-5 * (t - 4.6)) * np.cos(28 * (t - 4.6))
        )
    side = []
    for m in (0, 1):
        d = 1 if m else -1
        for x, y, h in ((BACK[m], 326, 330), (FRONT[m], 230, 390)):
            q = x + 1j * (y + quake)
            side.append((q, h))
        for j in range(3):
            a = BACK[m] + 1j * (445 + 85 * j + quake)
            b = FRONT[m] + 1j * (378 + 97 * j + quake)
            c = (a + b) / 2 + d * push.get(m, 0) * 1.1 - 4j
            z = np.concatenate([np.linspace(a, c, 10), np.linspace(c, b, 10)])
            sh.line(z, 16, INK)
            sh.line(z, 9, (RED, PAPER, BLUE)[j])
    for q, h in side:
        sh.line([q, q + 1j * h], 27, INK, 1, "butt")
        sh.line([q, q + 1j * h], 15, YELLOW, 1, "butt")
        sh.dot(q + 1j * h, 19, RED, 1, 1, 0, INK, 6)
    for joints, up, _ in bobs(st, f):  # lamps
        q = joints[2]
        X = lambda a, b, q=q, up=up: q + 40 * up * (b - 1j * a)
        sh.fill([X(-0.8, -0.6), X(0.8, -0.6), X(5.0, -7.5), X(-5.0, -7.5)], PAPER, 0.28)
        sh.line(joints, 7, INK)
        sh.dot(joints[1], 13, GOLD, 1, 1, 0, INK, 5)
        sh.dot(X(0, -0.62), 24, PAPER, 1, 1, 0, INK, 5)
        sh.fill([X(-1.3, -0.6), X(1.3, -0.6), X(0.5, 0.7), X(-0.5, 0.7)], BLUE, 1, INK, 6)
    if dead:
        r_ = np.random.default_rng(3)
        for k in range(34):  # letters from the gallery
            x, w, p = r_.uniform(20, 1060), r_.uniform(130, 240), r_.uniform(0, 900)
            v = w * (t - OFF) - p * 0.55
            if v > 0:
                y = 900 - v % 900
                sh.text(
                    "SZABCRTMOEL"[k % 11],
                    x + 24 * np.sin(3 * t + k) + 1j * y,
                    44,
                    (RED, BLUE, INK, PAPER)[k % 4],
                    1,
                    2.5 * t * (-1) ** k + k,
                    "poster",
                )
    # his cape has had enough already
    if t < 3.2:
        u = max(0, t - 1.5)
        c = hip + 150j + (330 * u + 420j * u * u)
        e = np.exp(2.4j * u)
        v = np.linspace(-1, 1, 14)
        low = np.array(
            [(115 * a) - 1j * (245 + 16 * np.sin(5 * a + 9 * t)) + 26 * np.sin(6 * t) for a in v]
        )
        cape = c + e * np.concatenate([[-70 + 20j, 70 + 20j], low[::-1]])
        sh.fill(cape, RED, 1, INK, 7)
        for k in (3, 7, 10):
            sh.line([c + e * (v[k] * 60 + 10j), c + e * low[k]], 5, INK)
    if 6.2 < t < BOUM:  # something is coming down
        r = 40 + 150 * (t - 6.2) / 1.2
        sh.fill(oval(390 + 286j, r, 0.17 * r), INK, 0.75)
    heat = 0.25 + 0.75 * max(
        np.exp(-0.8 * abs(t - PAF)), np.exp(-0.7 * boom) if boom > 0 else 0, float(dead)
    )
    # the Reader
    hop = 0.0
    if boom > 0:
        v = boom
        hop = max(0.0, 520 * v - 900 * v * v / 2 * 1.25)
    won = dead
    y0 = 300 + 0.68 * 138 + _mat(660.0, t) * (hop == 0) + hop + quake
    duck = np.exp(-(((t - 2.78) / 0.16) ** 2)) + np.exp(-(((t - 3.8) / 0.16) ** 2))
    q = 660 + 1j * (y0 - 62 * duck)
    foot = [-34 - 138j + 62j * duck / 0.68, 34 - 138j + 62j * duck / 0.68]
    if hop > 4:
        foot = [-60 - 110j, 60 - 104j]
    lift = _ease((t - 4.62) / 0.22) * (1 - _ease((t - 5.5) / 0.4))
    b = -96 + 62j + (-26 + 88j) * lift
    bk = q + 0.68 * (b + 24) + 0.68j * 14
    flips = max(
        (
            np.clip((t - a) / 0.45, 0, 1)
            for a in (1.3, 6.3, 9.4, 13.2)
            if t - a > 0 and t - a < 0.45
        ),
        default=0,
    )
    arm = [b - 40 + 1j * -10, b + 44 - 14j]
    if won:
        arm[1] = 128 + 246j + 14j * np.sin(9 * t)
        b = -100 + 96j
        bk = q + 0.68 * (b + 20)
        arm[0] = b - 10 - 18j
    X, _ = _body(sh, q, 0.06 * np.sin(2 * t), 0.68, arm, foot, "reader", (-1, 1), t)
    h = X(4 + 232j)
    nod = 0.12 * np.sin(2 * t)
    _reader_head(sh, lambda z: h + 48 * np.exp(1j * nod) * z, t, won and t % 3 > 2)
    shake = 9 * np.sin(60 * t) * (0 < t - PAF < 0.3)
    _book(sh, bk + shake, 0.12 + 0.1 * np.sin(2 * t) - 0.5 * lift * 0, 0.78 + 0.35 * lift, flips)
    # the referee, all stripes
    if BOUM + 0.9 < t:
        u = t - BOUM - 0.9
        x = 1180 - 330 * _ease(u / 0.5)
        beat = abs(np.sin(np.pi * (t - 8.55) / 0.75)) if t < OFF else 0.3
        c = x + 1j * (300 + 80 + 26 * beat)
        raised = won
        hands_r = [-96 + 1j * (30 + 170 * beat), 70 + 40j]
        if raised:
            hands_r = [-150 + 235j, 70 + 1j * (60 + 20 * np.sin(8 * t))]
        X, _ = _body(
            sh,
            c,
            0.05 * np.sin(8 * t),
            0.62,
            hands_r,
            [-40 - 130j, 40 - 130j],
            "referee",
            (-1, 1),
            t,
        )
        sh.fill(
            [X(-52 + 24j), X(-50 + 150j), X(-24 + 170j), X(24 + 170j), X(50 + 150j), X(52 + 24j)],
            PAPER,
            1,
            INK,
            6,
        )
        for k in range(-2, 3):
            sh.line([X(19 * k + 28j), X(17 * k + 158j)], 8, INK)
        h = X(218j)
        sh.dot(h, 38, SKIN, 1, 1, 0, INK, 6)
        sh.fill([X(-26 + 172j), X(26 + 150j), X(26 + 172j), X(-26 + 150j)], RED, 1, INK, 4)
        for m in (-1, 1):
            sh.dot(h + 13 * m - 4 + 8j, 5, INK)
            sh.tape(
                curve([h - 2 - 9j, h + 18 * m - 14j, h + 36 * m + 2j], 10),
                np.linspace(13, 3, 10),
                INK,
            )
        sh.fill(oval(h + 32j, 34, 14), INK)
    # the Author
    lying = t >= BOUM
    if lying:
        hip = hip + 1j * (_mat(390.0, t) + quake + 70 * abs(np.sin(9 * boom)) * np.exp(-3.0 * boom))
        gasp = np.exp(-1.2 * boom)
        hands = [
            -128 + 1j * (90 + 60 * gasp * np.sin(22 * t)),
            128 + 1j * (150 + 50 * gasp * np.cos(20 * t)),
        ]
        if t > DINNER - 0.6:
            v = _ease((t - DINNER + 0.6) / 0.6)
            turn = np.pi / 2 * (1 - v) + 0.05 * v * np.sin(3 * t)
            hip = hip - 70 * v + 1j * 10 * v
            bite = 0.5 + 0.5 * np.sin(4.5 * t)
            hands = [-118 + 40j + 4j * np.sin(3 * t), (60 + 60j) + (-34 + 128j) * bite]
            feet = [-20 - 60j - 110 * v, 90 - 70j + 60 * v]
    X, grip = _body(
        sh, hip, turn, 1.0, hands, feet, "author", (-1, 1) if t > DINNER - 0.6 else (1, -1), t
    )
    r = 74
    head = X(1j * (172 + 0.86 * r))
    e = np.exp(1j * turn)
    if t < OFF:
        _mask(sh, lambda z: head + r * e * z, r, t, t > PAF, turn)
    else:
        v = t - OFF
        big = r * (1.42 + 0.5 * np.exp(-6 * v) * np.sin(16 * v))
        head = X(1j * (172 + 0.80 * big))
        gap = 0.13 + 0.12 * abs(np.sin(9 * t)) * (t > DINNER)
        portrait(
            Flat(sh, _tone, 1.2),
            head,
            big * 0.86,
            turn + 0.05 * np.sin(2 * t),
            gap,
            1 + 0.2j,
            t,
            "barthes",
            False,
        )
        up = head + 100j + 1j * (620 * v - 180 * v * v) - 130 * v  # the mask goes up for good
        if v < 1.6:
            a = np.exp(1j * (turn + 5 * v))
            _mask(sh, lambda z: up + r * a * z, r, t, False, turn + 5 * v)
        if t > DINNER - 0.3:  # steak and chips are another of his myths
            q = grip[0] + 6 + 14j
            for k in range(7):
                a = q + (-27 + 9 * k) + 28j
                sh.line([a, a + 6 * (k - 3) + 1j * (38 + 9 * (k % 3))], 14, INK)
                sh.line([a, a + 6 * (k - 3) + 1j * (38 + 9 * (k % 3))], 8, YELLOW)
            sh.fill([q - 38 + 34j, q + 38 + 34j, q + 15 - 46j, q - 15 - 46j], PAPER, 1, INK, 6)
            for k in (-1, 0, 1):
                sh.line([q + 20 * k + 32j, q + 9 * k - 42j], 6, RED)
            q = grip[1]
            sh.line([q, q - 16 + 40j], 14, INK)
            sh.line([q, q - 16 + 40j], 8, YELLOW)
    if PAF < t < OFF and (t < 6.1 or t > BOUM + 0.2):  # little stars, and what he used to know
        for k in range(5):
            a = 7 * t + 1.257 * k
            q = head + 100j * e.conjugate().real + 88 * np.cos(a) + 30j * np.sin(a) + 40j
            _star(sh, q, 18, 5, YELLOW, INK, a)
    if 2.4 < t < PAF:  # speed
        d = -1 if 3.55 < t < 4.1 else 1
        if not 3.05 < t < 3.55 and not 4.1 < t < 4.6:
            for k in range(5):
                q = hip - d * (130 + 22 * (k % 2)) + 1j * (-80 + 62 * k)
                sh.line([q, q - d * 120], 9, INK)
    _bang(sh, 480 + 690j, "PAF !", 104, t - PAF, 0.95)
    _bang(sh, 540 + 660j, "BOUM !", 120, boom, 0.95)
    for k in range(3):
        _bang(sh, 540 + 700j, str(k + 1) + (" !" if k == 2 else ""), 150, t - 8.55 - 0.75 * k, 0.7)
    _crowd(sh, t, float(np.clip(heat, 0, 1)))


def finish():
    """Big wooden letters never take the ink evenly."""
    worn = np.clip(0.80 + 0.30 * noise(51, 0.9) + 0.28 * noise(52, 7), 0, 1).astype(np.float32)
    worn = (0.87 + 0.13 * worn)[..., None]
    sheet = np.float32([0.985, 0.965, 0.90])

    def press(im):
        return _byte(sheet - (1 - im.astype(np.float32) / 255) * worn * sheet)

    return press
