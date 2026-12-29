"""Philosophy took the mind for a mirror of nature. He taps the mirror once; now every piece has its own word
for the same tree, and all that is left to do is to talk. Memphis design, all squiggles and laminate, from
the years of his book."""

import numpy as np

from artists import SNOW, Sheet, bobs, helix, loop, oval, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit, _tilt

INK, PINK, MINT, YEL = col("#17161c"), col("#ff8fb1"), col("#7fd6c2"), col("#ffd23f")
CORAL, BLUE, LILAC, CREAM = col("#ff5a4d"), col("#2f62d9"), col("#b79df0"), col("#fff6e3")
LEAF = col("#23a06b")
HIT = 3.0  # when he taps
SPOT = 700 + 735j
CORNERS = [
    410 + 455j, 640 + 455j, 860 + 455j, 1010 + 455j, 1010 + 760j,
    1010 + 1010j, 760 + 1010j, 540 + 1010j, 410 + 1010j, 410 + 720j,
]  # fmt: skip
SHARDS = [np.array(p) for p in ([SPOT, a, b] for a, b in zip(CORNERS, CORNERS[1:] + CORNERS[:1]))]
WORDS = ("TIMBER", "HOME", "SHADE", "CO₂", "POEM", "$ 400", "GOD", "LUNCH", "LADDER", "TREE")
FACES = (YEL, MINT, LILAC, CREAM, PINK, YEL, BLUE, MINT, CREAM, CORAL)


def motion(rng):
    s, k = Scene(g=5.0, d=0.005, half=5.4), rng.uniform(0.9, 1.1)
    s.shards = []
    for p in SHARDS:
        c = p.mean()
        q = s.node((c.real / 100 - 5.4, c.imag / 100 - 5.4), 0.3, 0.6)
        _home(s, q, 3.2)
        s.vel[q] = tuple(rng.uniform(0.7, 1.3, 2) * rng.choice((-1, 1), 2))
        s.shards.append(q)
    for a, b in zip(s.shards, s.shards[1:] + s.shards[:1]):
        s.edge(a, b, 5 * k, "shard")
    s.hero = s.node((-0.55, -2.55), 0.4, 2.0)
    _home(s, s.hero, 15)
    s.vel[s.hero] = (rng.uniform(0.8, 1.2) * rng.choice((-1, 1)), 0.8)
    for x in (-4.15, -2.5):
        top = s.node((x, 5.1), 0.1)
        s.drive[top] = _sway(rng, 0.10, 0.03, 0.4, 0.7)
        s.pendulum(top, 0.62, rng.uniform(0.45, 0.65) * rng.choice((-1, 1)), (0.12, 0.28), 0)
    return s


def ground(st):
    sh = Sheet(_byte(np.ones((W, W, 3)) * PINK))
    r = np.random.default_rng(5)
    for k in range(120):  # the famous laminate
        q = 28 + 90 * (k % 12) + 40 * (k // 12 % 2) + 1j * (345 + 74 * (k // 12))
        e = np.exp(1j * r.uniform(0, 2 * np.pi))
        x = np.linspace(-1, 1, 14)
        if k % 3 == 0:
            sh.line(q + e * (17 * x + 6j * np.sin(2 * np.pi * x)), 5, INK)
        elif k % 3 == 1:
            sh.dot(q, 6, CREAM)
        else:
            sh.line([q - 10 * e, q + 10 * e], 5, BLUE)
    sh.fill([0, W, W + 315j, 315j], MINT)
    for k in range(9):
        for j in range(3):
            if (k + j) % 2:
                a = [k * 120 + 1j * 105 * j, (k + 1) * 120 + 1j * 105 * j]
                sh.fill([a[0], a[1], a[1] + 105j, a[0] + 105j], CREAM)
    sh.line([315j, W + 315j], 9, INK)
    return sh.image


def _tree(sh, q, size, t):
    """What is really there, if one may say so."""
    P = lambda x, y: q + size * (x + 1j * y)
    sw = 0.05 * np.sin(1.7 * t)
    sh.fill([P(-0.09, 0), P(0.09, 0), P(0.06 + sw, 0.9), P(-0.06 + sw, 0.9)], CORAL, 1, INK, 5)
    for x, y, r, c in (
        (-0.26, 0.85, 0.27, LEAF),
        (0.27, 0.92, 0.26, LEAF),
        (0.0, 1.22, 0.33, LEAF),
    ):
        z = P(x + sw * (1 + y), y)
        sh.dot(z, r * size, c, 1, 1, 0, INK, 6)
        for k in range(5):
            e = 0.55 * r * size * np.exp(2.4j * k + 0.3j)
            sh.line([z + e, z + 1.35 * e], 5, YEL)
    for x, y in ((-0.3, 0.75), (0.2, 1.3), (0.36, 0.86)):
        sh.dot(P(x + sw * (1 + y), y), 0.055 * size, CORAL, 1, 1, 0, INK, 4)


def _icon(sh, k, q, r, t):
    """The same tree in ten vocabularies."""
    P = lambda x, y: q + r * (x + 1j * y)
    if k == 0:  # timber
        for j in range(3):
            y = -0.55 + 0.45 * j
            sh.fill([P(-0.9, y), P(0.9, y), P(0.9, y + 0.36), P(-0.9, y + 0.36)], CORAL, 1, INK, 4)
            sh.line([P(-0.6, y + 0.18), P(0.5, y + 0.2)], 3, INK)
    elif k == 1:  # home
        sh.fill(
            [P(-0.6, -0.7), P(0.6, -0.7), P(0.6, 0.3), P(0, 0.9), P(-0.6, 0.3)], CORAL, 1, INK, 5
        )
        sh.dot(P(0, 0), 0.27 * r, INK)
        pop = 0.24 * max(0, np.sin(4 * t))
        sh.dot(P(0.1 + pop, 0), 0.2 * r, YEL, 1, 1, 0, INK, 3)
        sh.fill([P(0.27 + pop, 0.08), P(0.5 + pop, 0), P(0.27 + pop, -0.08)], INK)
    elif k == 2:  # shade
        sh.fill(oval(P(0, -0.6), 0.9 * r, 0.22 * r), INK)
        sh.fill([P(-0.35, -0.55), P(0.35, -0.55), P(0.1, 0.1), P(-0.1, 0.1)], CORAL, 1, INK, 4)
        sh.dot(P(0, 0.35), 0.33 * r, YEL, 1, 1, 0, INK, 4)
        for m in (-1, 1):
            sh.fill(oval(P(0.14 * m, 0.4), 0.13 * r, 0.09 * r), INK)
    elif k == 3:  # a formula
        for x, c in ((-0.55, CORAL), (0.55, CORAL), (0, INK)):
            sh.line([P(0, 0), P(x, 0)], 9, INK)
            sh.dot(P(x, 0.06 * np.sin(5 * t + 4 * x)), 0.32 * r, c, 1, 1, 0, INK, 4)
    elif k == 4:  # a poem
        sh.fill([P(-0.6, -0.8), P(0.6, -0.8), P(0.6, 0.8), P(-0.6, 0.8)], SNOW, 1, INK, 4)
        for j in range(4):
            x = np.linspace(-0.42, (0.4, 0.15, 0.34, -0.05)[j], 20)
            sh.line(P(x, 0.5 - 0.32 * j + 0.05 * np.sin(24 * x + 3 * t)), 4, BLUE)
    elif k == 5:  # money
        for j in range(4):
            sh.dot(
                P(0.07 * np.sin(j + 2 * t), -0.6 + 0.3 * j), 0.6 * r, YEL * 0.94, 1, 0.42, 0, INK, 4
            )
        sh.text("$", P(0, 0.12), 0.5 * r, INK, 1, 0, "poster")
    elif k == 6:  # somebody lives in it
        for j in range(12):
            e = np.exp(1j * (np.pi / 6 * j + 0.5 * t))
            sh.line([q + 0.72 * r * e, q + 0.98 * r * e], 6, YEL)
        sh.fill([P(-0.62, -0.45), P(0.62, -0.45), P(0, 0.65)], YEL, 1, INK, 4)
        sh.dot(q, 0.2 * r, SNOW, 1, 0.7, 0, INK, 3)
        sh.dot(q + 0.05 * r * np.sin(2 * t), 0.08 * r, INK)
    elif k == 7:  # lunch
        sh.fill(
            loop(
                [
                    P(-0.75, -0.1),
                    P(-0.2, 0.45),
                    P(0.5, 0.35),
                    P(0.8, -0.05),
                    P(0.3, -0.45),
                    P(-0.4, -0.45),
                ],
                40,
            ),
            YEL,
            1,
            INK,
            5,
        )
        for j in range(3):
            sh.line([P(-0.4 + 0.35 * j, -0.38), P(-0.45 + 0.35 * j, 0.33)], 5, INK)
        sh.dot(P(0.62, 0.05), 5, INK)
    elif k == 8:  # a ladder
        for m in (-1, 1):
            sh.line([P(0.34 * m, -0.85), P(0.24 * m, 0.85)], 9, CORAL)
        for j in range(5):
            sh.line([P(-0.31, -0.6 + 0.3 * j), P(0.31, -0.6 + 0.3 * j)], 7, INK)
    else:
        _tree(sh, P(0, -0.85), 1.05 * r, t)


def paint(sh, st, f, t):
    s = st.s
    since = t - HIT
    loose = 0.0 if since < 0 else 1 - np.exp(-1.6 * since)
    # the frame: a snake and a ladder of colours, nobody asked why
    a, b = 380 + 425j, 1040 + 1040j
    box = lambda d: [
        a + d + 1j * d,
        b.real - d + 1j * (a.imag + d),
        b - d - 1j * d,
        a.real + d + 1j * (b.imag - d),
    ]
    sh.fill([z + 14 - 14j for z in box(0)], INK)
    sh.fill(box(0), YEL, 1, INK, 7)
    for k in range(22):
        u = k / 22
        for y in (a.imag + 13, b.imag - 13):
            q = a.real + 16 + 640 * u + 1j * y
            sh.fill([q, q + 14, q + 14 + 14j - 7j, q - 7j], (BLUE, CORAL)[k % 2])
    sh.fill(box(28), INK)
    if since < 0:  # it is so sure of itself
        glass = [410 + 455j, 1010 + 455j, 1010 + 1010j, 410 + 1010j]
        sh.fill(glass, col("#cfeaf5"))
        _tree(sh, 700 + 490j, 300, t)
        for x in (450, 505, 900):
            sh.line([x + 830j, x + 90 + 975j], 13, SNOW, 0.85)
    else:
        pos = []
        for k, (p, n) in enumerate(zip(SHARDS, s.shards)):
            c = p.mean()
            out = (c - SPOT) / abs(c - SPOT)
            jump = 20 * np.exp(-3 * since) * np.sin(24 * since)
            move = (
                loose * (0.42 * (st.Z(st.node[n, f]) - st.Z(st.node[n, 0])) + 9 * out) + jump * out
            )
            e = np.exp(1j * loose * 0.08 * np.sin(1.3 * t + 2.1 * k))
            pos.append(c + move)
            z = c + move + 0.93 * (p - c) * e
            sh.fill(z, FACES[k], 1, SNOW, 6)
            sh.line([*z, z[0]], 3, INK)
        for k in range(len(pos)):  # the pieces keep in touch
            p, q = pos[k], pos[(k + 1) % len(pos)]
            d = (q - p) / abs(q - p)
            m = 0.5 * (p + q) + 30 * (0.5 * (p + q) - SPOT) / abs(0.5 * (p + q) - SPOT)
            z = helix(m - 26 * d, m + 26 * d, 4, 10)
            sh.line(z, 7, INK)
            sh.line(z, 3, SNOW)
        for k, q in enumerate(pos):
            c = SHARDS[k].mean()
            q = q + 0.12 * (c - SPOT)
            grow = np.clip((since - 0.25 - 0.12 * k) / 0.3, 0, 1)
            if grow > 0:
                _icon(sh, k, q, 60 * grow * (1 + 0.05 * np.sin(5 * t + k)), t)
        if since < 0.35:
            n = 26
            e = np.exp(2j * np.pi * np.arange(n) / n)
            sh.fill(
                SPOT + 190 * np.sin(np.pi * since / 0.35) * np.where(np.arange(n) % 2, 0.55, 1) * e,
                SNOW,
                1,
                INK,
                6,
            )
    # the tree itself, in its pot, which says nothing
    pot = 195 + 300j
    _tree(sh, pot + 66j, 285, t)
    sh.fill([pot - 82 + 85j, pot + 82 + 85j, pot + 55 - 40j, pot - 55 - 40j], BLUE, 1, INK, 7)
    x = np.linspace(-62, 62, 60)
    sh.line(pot + x + 1j * (28 + 13 * np.sin(x / 7)), 8, YEL)
    # he
    c = st.Z(st.node[s.hero, f])
    tap = np.clip(1 - abs(t - HIT) / 0.45, 0, 1)
    look = 0.75 + 1j if t < HIT + 4 else (1 + 0.8j if int(t / 1.6) % 2 else -1 + 0.5j)
    _sit(sh, st, c, 128, _tilt(st, s.hero, f), t, look, True, None, 1.2)
    sho = c + 176 - 250j
    hand = (
        c + 232 - 95j + tap * (SPOT - 26 - 46j - (c + 232 - 95j)) + 5j * np.sin(3 * t) * (1 - tap)
    )
    sleeve = curve([sho, 0.5 * (sho + hand) + 46 * (1 - tap), hand - 6j], 14)
    sh.line(sleeve, 52, INK)
    sh.line(sleeve, 40, col("#6a7a62"))
    sh.dot(hand, 25, col("#eab796"), 1, 1, 0, INK, 5)
    sh.line([hand + 4 + 10j, hand + 26 + 46j], 21, INK)  # one finger is enough
    sh.line([hand + 4 + 10j, hand + 26 + 46j], 12, col("#eab796"))
    # the conversation of mankind
    if since > 1.3:
        n = int((since - 1.3) / 1.02) % 10
        u = ((since - 1.3) / 1.02) % 1
        size = np.clip(u / 0.12, 0, 1)
        q = 905 + 262j
        to = pos[n]
        if size > 0.2:
            e = 1j * (to - q) / abs(to - q)
            tip = q + (to - q) * (1 - 58 / abs(to - q))
            for grow, ink in ((6, INK), (0, SNOW)):
                sh.fill(
                    [q + (24 + grow) * e, tip + grow * (to - q) / abs(to - q), q - (24 + grow) * e],
                    ink,
                )
                sh.fill(oval(q, (138 + grow) * size, (60 + grow) * size), ink)
            sh.text(WORDS[n], q - 19j * size, 52 * size, INK if n % 2 else BLUE, 1, 0, "poster")
    elif since < 0:
        q = 905 + 262j
        sh.fill([q + 20 + 40j, q - 60 + 190j, q - 50 + 30j], SNOW, 1, INK, 6)
        sh.fill(oval(q, 142, 62), SNOW, 1, INK, 6)
        sh.fill([q + 14 + 38j, q - 54 + 172j, q - 44 + 34j], SNOW)
        sh.text("THE TRUTH", q - 17j, 47, CORAL, 1, 0, "poster")
    for joints, up, k in bobs(st, f):  # wild orchids, his other love
        sh.line(joints, 6, INK)
        q = joints[-1]
        X = lambda x, y: q + 40 * up * (y - 1j * x)
        turn = np.angle(up) - np.pi / 2
        for a in (0.5 * np.pi, 1.17 * np.pi, 1.83 * np.pi):
            sh.fill(oval(q + 27 * np.exp(1j * (a + turn)), 25, 12, a + turn), LILAC, 1, INK, 4)
        for m in (-1, 1):
            sh.fill(oval(X(0.7 * m, 0.25), 24, 18, turn + 0.4 * m), (CREAM, YEL)[k], 1, INK, 4)
        sh.fill(
            loop([X(-0.35, 0), X(0.35, 0), X(0.5, -0.7), X(0, -0.95), X(-0.5, -0.7)], 30),
            CORAL,
            1,
            INK,
            4,
        )
        sh.dot(X(0, -0.05), 7, YEL, 1, 1, 0, INK, 3)
