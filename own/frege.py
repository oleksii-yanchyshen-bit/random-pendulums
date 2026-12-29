"""The evening star and the morning star are two names, and it took a discovery to learn that both are
Venus: that was his example of 1892. She swings behind the Sun and comes out as somebody
else; the owl loves one, the cock the other. After Alphonse Mucha, hair and all."""

import numpy as np

from artists import Sheet, loop, noise, oval, zigzag, _byte
from painting import W, col, curve
from scenes.base import Scene
from thinkers import _sit, _tilt

LINE, CREAM, OCHRE, OLIVE = col("#33211b"), col("#f7e8c6"), col("#d9a441"), col("#7c8450")
ROSE, WINE, TEAL, GOLD = col("#e39a86"), col("#8e3b46"), col("#3f7f86"), col("#f2c75c")
DUSK, DAWN = [col(c) for c in ("#2d2f56", "#413f70", "#5b5188", "#7c659a")], [
    col(c) for c in ("#e58f78", "#f0ac86", "#f7c79a", "#fbdfb4")
]
PERIOD = 5.0  # there and back
SEEN = 8.25  # the Sun steps aside
WIDE, HIGH, LOW = 3.55, 0.62, 2.35
LOCKS, KNOTS = 12, 9


def motion(rng):
    s, k = Scene(g=5.0, d=0.03, half=5.4), rng.uniform(0.9, 1.1)
    w = 1 / PERIOD
    s.lock = []
    for i in range(LOCKS):
        m = -1 if i % 2 else 1
        x = m * (0.10 + 0.055 * (i // 2))
        y = LOW + 0.42 - 0.07 * (i // 2)
        root = s.node((x - WIDE, y + HIGH), 0.1)
        s.drive[root] = ((WIDE, HIGH / 2), (w, 2 * w), (-np.pi / 2, np.pi / 2))
        row = [root]
        for j in range(1, KNOTS):
            step = 0.31 + 0.015 * (i // 2)
            p = s.pts[row[-1]] + step * np.array([m * (0.55 if j < 4 else 0.25), -0.7])
            n = s.node(p, 0.1, 0.05)
            s.vel[n] = tuple(rng.normal(0, 0.5, 2))
            s.edge(row[-1], n, 40 * k, "hide")
            if j > 1:
                s.edge(row[-2], n, 5 * k, "hide")
            row.append(n)
        s.lock.append(row)
    s.star = []
    for side in (-1, 1):  # his own signs, written with stars
        for x, y in ((4.5, 4.35), (3.5, 4.35), (3.5, 3.45), (2.55, 3.45), (4.5, 2.5), (4.5, 3.45)):
            n = s.node((side * x, y - 0.35), 0.1, 0.3)
            for a in (0, np.pi / 2):
                for b in (-1, 1):
                    e = 6 * b * np.array([np.cos(a), np.sin(a)])
                    post = s.node(s.pts[n] + e, 0.1)
                    s.drive[post] = ((0, 0), (1, 1), (0, 0))
                    s.edge(post, n, 2.4, "hide")
            s.vel[n] = tuple(rng.normal(0, 0.55, 2))
            s.star.append(n)
        q = s.star[-6:]
        for a, b in ((0, 1), (1, 2), (2, 3), (0, 5), (5, 4), (5, 2)):
            s.edge(q[a], q[b], 9 * k, "loop")
    s.hero = s.node((0, -3.0), 0.3, 1.2)
    for a in np.arange(4) * np.pi / 2:
        post = s.node(s.pts[s.hero] + 6 * np.array([np.cos(a), np.sin(a)]), 0.1)
        s.drive[post] = ((0, 0), (1, 1), (0, 0))
        s.edge(post, s.hero, 12, "hide")
    s.vel[s.hero] = (rng.uniform(0.8, 1.1) * rng.choice((-1, 1)), 0.5)
    for i, x in enumerate((-4.75, 4.75)):  # seed heads hanging from the frame
        top = s.node((x, 0.9), 0.1)
        s.drive[top] = ((0.07, 0.03), (0.45 + 0.08 * i, 0.6), (0, 1))
        s.pendulum(top, 0.42, rng.uniform(0.6, 1.0) * rng.choice((-1, 1)), (0.12, 0.2), 0)
    return s


def _shape(sh, z, c, w=5):
    sh.fill(z, c, 1, LINE, w)


def ground(st):
    sh = Sheet(_byte(np.ones((W, W, 3)) * CREAM))
    r = np.random.default_rng(6)
    for side, tones in ((-1, DUSK), (1, DAWN)):
        half = 540 if side > 0 else 0
        box = [half, half + 540, half + 540 + 1j * W, half + 1j * W]
        sh.fill(box, tones[0])
        for k in range(1, 4):  # bands of cloud, each with curling ends
            y = 880 - 185 * k
            x = np.linspace(half, half + 540, 60)
            top = y + 34 * np.sin(x / 62 + 2.1 * k) + 18 * np.sin(x / 27 + k)
            sh.fill(np.concatenate([x + 1j * top, [half + 540, half]]), tones[k])
            sh.line(x + 1j * top, 5, LINE)
            sh.line(x + 1j * (top - 14), 3, CREAM, 0.5)
    for k in range(26):
        q = r.uniform(80, 500) + 1j * r.uniform(480, 1010)
        sh.dot(q, r.uniform(2, 4.5), CREAM, 0.8)
    q = 150 + 560j  # the crescent
    a = np.linspace(0.6, 2 * np.pi - 0.6, 40)
    moon = np.concatenate(
        [q + 62 * np.exp(1j * a), (q + 25 + 44 * np.exp(1j * a * 0.93 + 0.2j))[::-1]]
    )
    _shape(sh, moon, GOLD)
    before = sh.image
    for k in range(9):  # hills with roofs under the dawn, poplars under the dusk
        x = 590 + 58 * k
        h = 150 + 26 * np.sin(1.7 * k)
        _shape(
            sh,
            [x, x + 52, x + 52 + 1j * (200 + h), x + 1j * (200 + h)],
            (ROSE, CREAM, OCHRE)[k % 3],
            4,
        )
        _shape(
            sh, [x - 5 + 1j * (200 + h), x + 57 + 1j * (200 + h), x + 26 + 1j * (250 + h)], WINE, 4
        )
        x = 40 + 56 * k
        z = x + 1j * (180 + h)
        sh.line([x, z], 8, LINE)
        _shape(
            sh, oval(z + 40j, 22, 110 + 20 * np.sin(k)), col("#2f4a4d") if k % 2 else TEAL * 0.8, 4
        )
    st.sky = sh.image
    st.low = np.any(st.sky != before, -1)
    _frame(sh)
    st.front = np.any(sh.image != st.sky, -1)
    st.whole = sh.image
    return st.sky


def _frame(sh):
    """Ochre border, mosaic, and lilies climbing up both sides."""
    for a, b in ((0, 34), (W - 34, W)):
        sh.fill([a, b, b + 1j * W, a + 1j * W], OCHRE)
        sh.fill([1j * a, W + 1j * a, W + 1j * b, 1j * b], OCHRE)
    for k in range(32):
        q = 17 + 33.7 * k
        for z in (q + 17j, q + 1j * (W - 17), 17 + 1j * q, W - 17 + 1j * q):
            sh.dot(z, 10, (WINE, TEAL, CREAM)[k % 3], 1, 1, 0, LINE, 3)
    e = 36
    sh.line(
        [
            e + 1j * e,
            W - e + 1j * e,
            W - e + 1j * (W - e),
            e + 1j * (W - e),
            e + 1j * e,
            W - e + 1j * e,
        ],
        7,
        LINE,
    )
    for m in (-1, 1):
        X = lambda x, y: 540 + m * (500 - x) + 1j * y
        stem = curve([X(10, 40), X(34, 230), X(4, 400), X(34, 560), X(8, 700)], 60)
        sh.line(stem, 13, LINE)
        sh.line(stem, 6, OLIVE)
        for k, (i, s) in enumerate(((10, 1), (22, 0), (33, 1), (45, 0), (54, 1))):
            q = stem[i]
            tip = q + m * (-1 if s else 0.35) * 74 + 46j
            leaf = np.concatenate(
                [
                    curve([q, q + 0.3 * (tip - q) + 26j, tip], 14),
                    curve([tip, q + 0.6 * (tip - q) - 20j, q], 14),
                ]
            )
            _shape(sh, leaf, OLIVE, 4)
            sh.line([q, tip], 2.5, LINE)
        for i, big in ((0, 0.9), (30, 0.8), (59, 1.0)):
            q = stem[i] + (0 if i else 30j)
            for a in (-1.0, 1.0, -0.5, 0.5, 0.0):
                tip = q + 70 * big * np.exp(1j * (np.pi / 2 - m * 0.35 + a))
                side = 0.32j * (tip - q)
                p = np.concatenate(
                    [
                        curve([q, (q + tip) / 2 + side, tip], 12),
                        curve([tip, (q + tip) / 2 - side, q], 12),
                    ]
                )
                _shape(sh, p, CREAM if m > 0 else col("#c9bfe0"), 4)
            sh.dot(q + 8j, 10, GOLD, 1, 1, 0, LINE, 3)


def _tone(v):
    v = np.clip(v, 0, 1)
    g = float(np.dot(v, (0.35, 0.5, 0.15)))
    if g < 0.25:
        return LINE
    warm = v[0] - v[2]
    if warm > 0.12:
        return (WINE, ROSE, col("#f0bf9c"), col("#fadcb8"))[int(np.clip((g - 0.25) / 0.16, 0, 3))]
    return (col("#6d6a72"), col("#a9a39c"), col("#d8ceb8"), CREAM)[
        int(np.clip((g - 0.25) / 0.18, 0, 3))
    ]


def _venus(sh, q, a, hair, morning, t, glad):
    """``q`` is the middle of her face, ``a`` how the swing leans."""
    e = np.exp(1j * a)
    X = lambda x, y: q + e * (x + 1j * y)
    skin = col("#fbe3c4") if morning else col("#e9d9dc")
    gown = (ROSE, CREAM, col("#fbd9a6")) if morning else (TEAL, col("#8fb4bd"), col("#5a6fa8"))
    lock = (GOLD, OCHRE) if morning else (col("#5a3550"), col("#8a4d62"))
    # the hair: whiplash lines, outlined once as a whole
    for w, tone in ((30, 0), (19, 1)):
        for i, z in enumerate(hair):
            v = np.linspace(0, 1, len(z))
            d = np.gradient(z)
            d /= abs(d) + 1e-6
            m = -1 if i % 2 else 1
            z = z + 1j * d * 24 * v**1.5 * np.sin(9 * v + 2.2 * t + 0.6 * i) * m
            sh.tape(z, w * (1 - 0.72 * v) + (2 if tone else 0), lock[i % 4 // 2] if tone else LINE)
    for m in (-1, 1):  # the ropes, wound with flowers
        rope = np.linspace(X(92 * m, -40), X(70 * m, 640), 30)
        sh.line(rope, 9, LINE)
        sh.line(rope, 4, GOLD)
        for k in range(3, 30, 5):
            sh.dot(rope[k], 10, ROSE if morning else col("#b9a6dc"), 1, 1, 0, LINE, 3)
    flow = lambda x, y, k: X(x + (15 * np.sin(2.5 * t + k) - 60 * a) * (-y - 60) / 240, y)
    robe = [
        flow(x, y, 0.01 * y)
        for x, y in ((-34, -62), (-50, -120), (-60, -185), (-84, -270), (-118, -345))
    ]
    edge = [flow(x, -345 - 16 * np.cos(x / 14), x / 40) for x in np.linspace(-118, 118, 26)]
    right = [
        flow(x, y, 0.01 * y)
        for x, y in ((118, -345), (84, -270), (60, -185), (50, -120), (34, -62))
    ]
    body = np.concatenate([curve(robe, 22), edge, curve(right, 22)])
    _shape(sh, body, gown[0], 9)
    for k in range(-3, 4):  # folds
        z = curve([X(7 * k, -128), flow(15 * k, -215, k), flow(29 * k + 8, -330, k / 2)], 20)
        sh.tape(z, np.linspace(3, 15, 20), gown[1 + k % 2])
        sh.line(z, 2.5, LINE)
    for m in (-1, 1):  # feet
        sh.dot(flow(26 * m, -362, 1), 14, skin, 1, 0.6, 0, LINE, 4)
    seat = np.linspace(X(-104, -178), X(104, -178), 20)
    sag = seat - 26j * e * (1 - np.linspace(-1, 1, 20) ** 2)
    sh.line(sag, 21, LINE)
    sh.line(sag, 12, OCHRE)
    _shape(sh, [X(-30, -58), X(30, -58), X(34, -104), X(0, -120), X(-34, -104)], gown[2], 4)
    sh.line(curve([X(-46, -128), X(0, -140), X(46, -128)], 16), 13, LINE)
    sh.line(curve([X(-46, -128), X(0, -140), X(46, -128)], 16), 6, GOLD)
    for m in (-1, 1):  # arms up to the ropes
        z = curve([X(26 * m, -66), X(74 * m, -84), X(88 * m, 0)], 18)
        sh.line(z, 24, LINE)
        sh.line(z, 15, skin)
        sh.dot(X(88 * m, 6), 13, skin, 1, 1, 0, LINE, 4)
    sh.line([X(0, -40), X(0, -66)], 25, LINE)
    sh.line([X(0, -36), X(0, -68)], 16, skin)
    face = loop(
        [X(-37, 10), X(-30, -26), X(0, -48), X(30, -26), X(37, 10), X(24, 40), X(-24, 40)], 40
    )
    _shape(sh, face, skin, 5)
    for k, i in enumerate((-1, 1)):  # hair over the brow
        z = curve([X(0, 44), X(26 * i, 34), X(41 * i, 4), X(45 * i, -26)], 20)
        sh.tape(z, np.linspace(24, 12, 20), LINE)
        sh.tape(z, np.linspace(15, 5, 20), lock[k])
    for m in (-1, 1):
        b = np.linspace(np.pi + 0.3, 2 * np.pi - 0.3, 9)
        if glad:
            b = b - np.pi
        sh.line(X(16 * m, 2) + e * 9 * np.exp(1j * b), 4, LINE)
        sh.dot(X(23 * m, -13), 8, ROSE, 0.6)
    sh.line([X(1, 2), X(4, -10), X(-1, -12)], 2.5, LINE)
    b = np.linspace(np.pi + 0.4, 2 * np.pi - 0.4, 10)
    sh.line(X(0, -19) + e * (12 if glad else 8) * np.exp(1j * b), 4.5, WINE)
    p = X(0, 66)  # and what she is
    ray = e * np.exp(1j * (np.arange(16) * np.pi / 8 + 0.4 * t))
    sh.fill(p + ray * np.where(np.arange(16) % 2, 15, 40 + 5 * np.sin(6 * t)), GOLD, 1, LINE, 4)
    sh.dot(p, 11, CREAM)


def _sun(sh, q, t, wink):
    n = 20
    a = np.arange(2 * n) * np.pi / n + 0.12 * t
    for r1, r2, c in ((196, 246, WINE), (190, 226, GOLD)):
        _shape(
            sh,
            q + np.exp(1j * a) * np.where(np.arange(2 * n) % 2, r1, r2 + 5 * np.sin(5 * t)),
            c,
            5,
        )
    sh.dot(q, 184, OCHRE, 1, 1, 0, LINE, 6)
    for k in range(30):  # mosaic
        b = np.array([k, k + 0.82]) * 2 * np.pi / 30 - 0.05 * t
        z = [
            q + 176 * np.exp(1j * b[0]),
            q + 176 * np.exp(1j * b[1]),
            q + 150 * np.exp(1j * b[1]),
            q + 150 * np.exp(1j * b[0]),
        ]
        sh.fill(z, (CREAM, TEAL, ROSE)[k % 3])
    sh.dot(q, 142, GOLD, 1, 1, 0, LINE, 6)
    for m in (-1, 1):
        z = q + 50 * m + 22j
        b = np.linspace(0.25, np.pi - 0.25, 14)
        sh.line(z + 30 + 34j - 30 + 33 * np.exp(1j * b) - 18j, 6, LINE)
        if m == wink:
            sh.line(z + 24 * np.exp(-1j * b), 7, LINE)
        else:
            sh.fill(oval(z, 29, 18), CREAM, 1, LINE, 5)
            sh.dot(z + 10 * np.sin(1.2566 * t - 1.57), 11, LINE)
        sh.dot(q + 88 * m - 30j, 24, ROSE)
    sh.line(curve([q - 4 + 24j, q + 14 - 22j, q - 10 - 28j], 14), 6, LINE)
    b = np.linspace(np.pi + 0.35, 2 * np.pi - 0.35, 20)
    sh.line(q - 34j + 58 * np.cos(b) + 40j * np.sin(b), 8, WINE)


def _owl(sh, q, awake, shock, t):
    bob = 7 * np.sin(5 * t) * awake + 40 * abs(np.sin(9 * t)) * shock
    q = q + 1j * bob
    _shape(
        sh,
        loop(
            [q - 62 + 10j, q - 50 + 92j, q + 50 + 92j, q + 62 + 10j, q + 34 - 72j, q - 34 - 72j], 50
        ),
        col("#a07a52"),
        7,
    )
    for j in range(3):
        for i in range(4 - j % 2):
            z = q + (i - 1.5 + 0.5 * (j % 2)) * 24 + 1j * (4 - 24 * j)
            b = np.linspace(np.pi, 2 * np.pi, 9)
            sh.fill(z + 12 * np.exp(1j * b), CREAM, 1, LINE, 3)
    for m in (-1, 1):
        w = 0.5 * np.sin(14 * t) * (awake + 2 * shock)
        z = q + 60 * m + 30j
        tip = z + 74 * np.exp(1j * (-np.pi / 2 + m * (0.25 + abs(w))))
        _shape(
            sh,
            np.concatenate([curve([z, (z + tip) / 2 + 20 * m, tip], 10), [z - 16 * m - 10j]]),
            col("#7c5a3c"),
            5,
        )
        _shape(sh, [q + 30 * m + 88j, q + 58 * m + 122j, q + 56 * m + 70j], col("#a07a52"), 5)
        z = q + 27 * m + 52j
        sh.dot(z, 27, CREAM, 1, 1, 0, LINE, 5)
        if awake or shock:
            sh.dot(z + 4j, 12 + 6 * shock, LINE)
            sh.dot(z + 5 + 9j, 4, CREAM)
        else:
            b = np.linspace(np.pi, 2 * np.pi, 9)
            sh.line(z + 16 * np.exp(1j * b), 5, LINE)
    sh.fill([q - 9 + 38j, q + 9 + 38j, q + 20j], OCHRE, 1, LINE, 4)
    cap = curve([q - 46 + 86j, q - 4 + 150j, q + 60 + 128j + 10j * np.sin(5 * t)], 16)
    _shape(sh, np.concatenate([cap, [q + 46 + 90j, q + 0.5j + 98j]]), WINE, 5)
    sh.dot(cap[-1], 12, CREAM, 1, 1, 0, LINE, 4)


def _cock(sh, q, awake, shock, t):
    q = q + 40j * abs(np.sin(9 * t + 1)) * shock
    e = np.exp(1j * (0.18 * np.sin(6 * t) * awake - (0 if awake or shock else 0.25)))
    X = lambda x, y: q + e * (x + 1j * y)
    for k in range(5):
        z = curve(
            [X(40, -10), X(86 + 6 * k, 60 - 14 * k), X(112, 20 - 26 * k + 7 * np.sin(5 * t + k))],
            16,
        )
        sh.tape(z, np.linspace(32, 12, 16), LINE)
        sh.tape(z, np.linspace(22, 4, 16), (TEAL, WINE, OCHRE)[k % 3])
    for m in (-10, 18):
        sh.line([X(m, -50), q + m - 84j, q + m - 20 - 88j], 7, LINE)
    _shape(
        sh,
        loop([X(-52, 6), X(-20, -58), X(40, -46), X(62, 4), X(10, 30), X(-22, 84), X(-66, 84)], 60),
        CREAM,
        7,
    )
    for k in range(4):
        sh.line(curve([X(-54 + 13 * k, 62), X(-48 + 12 * k, 34), X(-52 + 14 * k, 8)], 9), 6, OCHRE)
    _shape(sh, loop([X(2, 2), X(44, 6), X(30, -30), X(4, -26)], 24), ROSE, 5)
    h = X(-46, 92)
    for k in range(3):
        sh.dot(h + e * (-20 + 20 * k + 1j * (31 + 5 * (k == 1))), 14, WINE, 1, 1, 0, LINE, 4)
    sh.dot(h, 29, CREAM, 1, 1, 0, LINE, 5)
    gape = 13 * (np.sin(11 * t) > 0) * awake + 13 * shock
    sh.fill([h - 24 + 9j, h - 62 + 1j * (4 + gape), h - 26 - 1j], OCHRE, 1, LINE, 4)
    sh.fill([h - 25 - 1j, h - 54 - 1j * (4 + gape), h - 22 - 11j], OCHRE, 1, LINE, 4)
    sh.fill(oval(h - 18 - 27j, 9, 15), WINE, 1, LINE, 3)
    if awake or shock:
        sh.dot(h - 7 + 7j, 7 + 5 * shock, LINE)
        sh.dot(h - 9 + 10j, 2.5, CREAM)
    else:
        sh.line([h - 15 + 5j, h + 1 + 5j], 5, LINE)
    if not awake and not shock:
        return
    return h - 60


def _heart(sh, q, r, c):
    a = np.linspace(0, 2 * np.pi, 26)
    x = 16 * np.sin(a) ** 3
    y = 13 * np.cos(a) - 5 * np.cos(2 * a) - 2 * np.cos(3 * a) - np.cos(4 * a)
    sh.fill(q + r * (x + 1j * y) / 16, c, 1, LINE, 3)


def _ribbon(sh, q, words, w, t, c, size=33):
    x = np.linspace(-w, w, 40)
    y = 8 * np.sin(x / 48 + 2.4 * t)
    z = q + x + 1j * y
    for m in (-1, 1):
        k = q + m * w + 1j * (y[-1] if m > 0 else y[0])
        _shape(
            sh,
            [
                k - 24 * m + 10j,
                k + 34 * m + 12j,
                k + 18 * m - 12j,
                k + 34 * m - 36j,
                k - 24 * m - 36j,
            ],
            c * 0.75,
            4,
        )
    _shape(sh, np.concatenate([z + 25j, (z - 25j)[::-1]]), c, 5)
    n = len(words)
    for i, letter in enumerate(words):
        if letter == " ":
            continue
        p = (i - (n - 1) / 2) * min(1.2 * size, 2 * (w - 18) / n)
        yy = 8 * np.sin(p / 48 + 2.4 * t)
        sh.text(
            letter,
            q + p + 1j * (yy - 0.36 * size),
            size,
            LINE,
            1,
            0.16 * np.cos(p / 48 + 2.4 * t),
            "poster",
        )


def paint(sh, st, f, t):
    s = st.s
    head = st.Z(st.node[s.lock[0][0], f]) - 10 - 42j
    lean = -0.55 * (head.real - 540) / 540
    hair = [curve(st.Z(st.node[np.array(row), f]), 34) for row in s.lock]
    P = st.Z(st.node[np.array(s.star), f])
    for h in (0, 6):
        for a, b in ((0, 1), (1, 2), (2, 3), (0, 5), (5, 4), (5, 2)):
            sh.line(zigzag(P[h + a], P[h + b], 7, 7), 3.5, CREAM if h == 0 else WINE)
    for k, q in enumerate(P):
        a = np.exp(1j * (np.arange(10) * np.pi / 5 + 0.5 * np.sin(2 * t + k)))
        r = 17 + 4 * np.sin(4 * t + 1.7 * k)
        sh.fill(
            q + a * np.where(np.arange(10) % 2, 0.45 * r, r), GOLD if k < 6 else CREAM, 1, LINE, 3
        )
    out = np.clip((t - SEEN) / 0.45, 0, 1)
    out = 1 - np.exp(-5 * out) * np.cos(8 * out) if out < 1 else 1.0
    known = t > SEEN
    if known:  # both names, one lady
        rays = 540 + 640j
        for k in range(18):
            a = 2 * np.pi * k / 18 + 0.25 * t
            sh.fill(
                [rays, rays + 620 * np.exp(1j * a), rays + 620 * np.exp(1j * (a + 0.17))],
                GOLD,
                0.45 * out,
            )
        sh.im[st.low, :3] = st.sky[st.low]
        other = Sheet(sh.image)
        _venus(sh, head, lean, hair, False, t, True)
        _venus(other, head, lean, hair, True, t, True)
        y, x = np.mgrid[0:W, 0:W]
        right = ((x + 1j * (W - y) - head) * np.exp(-1j * lean)).real > 0
        sh.im[right] = other.im[right]
    else:
        _venus(sh, head, lean, hair, head.real > 540, t, False)
    sun = 540 + 690j + 1j * 560 * out + 6j * np.sin(3 * t)
    if out < 1:
        _sun(sh, sun, t, 1 if 6.2 < t < 7.4 else 0)
    sh.im[st.front, :3] = st.whole[st.front]
    for joints, up, _ in ((st.Z(st.J[n][:, f]), -st.unit(n, f), n) for n in st.pend):
        sh.line(joints, 6, LINE)
        sh.dot(joints[1], 13, ROSE, 1, 1, 0, LINE, 4)
        q = joints[2]
        _shape(sh, loop([q + 26 * up, q + 24j * up, q - 30 * up, q - 24j * up], 26), OLIVE, 5)
        for k in (-1, 0, 1):
            sh.line([q - 28 * up, q - up * (44 - 6 * abs(k)) + 12j * k * up], 5, LINE)
    # the man at the bottom, and the two in love
    left, right = head.real < 430, head.real > 650
    shock = np.clip((t - SEEN) / 0.2, 0, 1) * np.clip((SEEN + 1.8 - t) / 0.3, 0, 1)
    _owl(sh, 205 + 165j, float(left or t > SEEN + 1.8), shock, t)
    beak = _cock(sh, 872 + 170j, float(right or t > SEEN + 1.8), shock, t)
    for k in range(4):
        v = (0.55 * t + 0.25 * k) % 1
        for on, q, c in ((left, 205 + 300j, col("#b9a6dc")), (right, 830 + 310j, ROSE)):
            if on or t > SEEN + 1.8:
                _heart(sh, q + 34 * np.sin(5 * v + k) + 200j * v, 24 * np.sin(np.pi * v) + 2, c)
    if not known and not left:
        for k in range(3):
            v = (0.4 * t + k / 3) % 1
            sh.text("z", 265 + 40 * v + 1j * (240 + 90 * v), 26 + 22 * v, CREAM, 1 - v, 0, "poster")
    if beak is not None and right and not known:
        sh.line([726 + 385j, 962 + 385j], 58, LINE)
        sh.line([726 + 385j, 962 + 385j], 47, CREAM)
        sh.text("KIKERIKI!", 844 + 369j, 42, WINE, 1, 0.05 * np.sin(12 * t), "poster")
    c = st.Z(st.node[s.hero, f])
    look = head - c
    halo = c + 10j
    sh.dot(halo, 205, OCHRE, 1, 1, 0, LINE, 7)
    for k in range(24):
        a = 2 * np.pi * k / 24 + 0.1 * t
        sh.dot(halo + 184 * np.exp(1j * a), 13, (TEAL, WINE, CREAM)[k % 3], 1, 1, 0, LINE, 3)
    sh.dot(halo, 164, CREAM, 1, 1, 0, LINE, 6)
    rot = _tilt(st, s.hero, f) - 0.0003 * look.real + 0.1 * shock * np.sin(24 * t)
    _sit(sh, st, c, 122, rot, t, look / abs(look), True, _tone, 1.3)
    if known:
        pop = 1 + 0.8 * np.exp(-7 * (t - SEEN - 0.15)) if t > SEEN + 0.15 else 0.01
        q = 540 + 78j
        _ribbon(sh, q, "a=b", 135 * min(pop, 1.25), t, CREAM, 52)
    on = lambda k: GOLD if known or k else col("#b7a98a")
    _ribbon(sh, 235 + 990j, "ABENDSTERN", 168, t, on(left))
    _ribbon(sh, 845 + 990j, "MORGENSTERN", 176, t + 1, on(right))


def finish():
    grain = (1 + 0.035 * noise(31, 0.8) + 0.03 * noise(32, 12)).astype(np.float32)[..., None]
    return lambda im: _byte(im.astype(np.float32) / 255 * grain * np.float32([1.0, 0.985, 0.94]))
