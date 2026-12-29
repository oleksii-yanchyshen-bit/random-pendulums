"""Peel an orange and you see how a flat skin makes a round thing. He asked that of his students, a fashion
designer asked it of his, and in 2010 the eight geometries walked in Paris. Fashion sketches on pattern
paper."""

import numpy as np

from artists import SNOW, Sheet, bobs, helix, loop, noise, oval, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _sit, _tilt

INK, PAPER, ORANGE = col("#23222b"), col("#efe3c8"), col("#f08a1d")
CLOTH = [
    col(c)
    for c in (
        "#e8523f",
        "#2f7fb0",
        "#e3a324",
        "#3f9b77",
        "#8d5bb0",
        "#e2719a",
        "#2c3e6b",
        "#c4d14a",
    )
]
NAMES = ("S³", "E³", "H³", "S²×R", "H²×R", "SL₂", "Nil", "Sol")
STEP = 268.0


def motion(rng):
    s, k = Scene(g=5.0, d=0.006, half=5.4), rng.uniform(0.9, 1.1)
    s.hero = s.node((-2.4, -2.05), 0.4, 2.0)
    _home(s, s.hero, 15)
    s.vel[s.hero] = (rng.uniform(0.7, 1.1) * rng.choice((-1, 1)), 0.8)
    s.peel = [
        s.node((0.55 + 0.42 * i, -3.0 + 0.5 * np.sin(np.pi * i / 8)), 0.1, 0.14) for i in range(9)
    ]
    for i, q in enumerate(s.peel):
        if i in (0, 8):
            s.drive[q] = ((0.05, 0.05), (0.7, 0.9), (0, i))
        else:
            _home(s, q, 1.5)
            s.vel[q] = (rng.normal(0, 0.4), rng.uniform(1.2, 2.0) * np.sin(2 * np.pi * i / 8))
    for a, b in zip(s.peel, s.peel[1:]):
        s.edge(a, b, 22 * k, "peel")
    s.walk = [s.node((-4.6 + 1.02 * i, -0.4), 0.1, 0.25) for i in range(10)]  # the boards give way
    for i, q in enumerate(s.walk):
        if i in (0, 9):
            s.drive[q] = ((0, 0), (1, 1), (0, 0))
        else:
            _home(s, q, 4)
            s.vel[q] = (0, rng.uniform(1.0, 1.6) * np.sin(2 * np.pi * i / 9))
    for a, b in zip(s.walk, s.walk[1:]):
        s.edge(a, b, 40 * k, "board")
    for x in (-3.9, 4.0):
        top = s.node((x, 5.15), 0.1)
        s.drive[top] = _sway(rng, 0.10, 0.03, 0.4, 0.7)
        s.pendulum(top, 0.42, rng.uniform(0.7, 1.0) * rng.choice((-1, 1)), (0.12, 0.28), 0)
    return s


def _dash(sh, z, on=14, w=3, c=INK, a=1.0):
    d = np.append(0, np.cumsum(abs(np.diff(z))))
    n = max(2, int(d[-1] / on))
    u = np.linspace(0, d[-1], n)
    p = np.interp(u, d, z.real) + 1j * np.interp(u, d, z.imag)
    for i in range(0, n - 1, 2):
        sh.line([p[i], p[i + 1]], w, c, a)


def ground(st):
    sh = Sheet(_byte(PAPER * (1 + 0.018 * noise(5, 0.8) + 0.022 * noise(6, 30))[..., None]))
    pale = [col(c) for c in ("#c96f5e", "#6f9bb8", "#7fae95", "#b79bc4")]
    r = np.random.default_rng(12)
    for k in range(13):  # a sheet of sewing patterns, everything over everything
        q = r.uniform(80, 1000) + 1j * r.uniform(80, 1000)
        a, b, e = r.uniform(130, 320), r.uniform(110, 260), np.exp(1j * r.uniform(0, 6))
        z = loop(
            [
                q + e * p
                for p in (
                    a + 0j,
                    0.6 * a + 0.8j * b,
                    -0.2 * a + 0.55j * b,
                    -a + 0.7j * b,
                    -0.8 * a - 0.5j * b,
                    0.3 * a - b * 1j,
                )
            ],
            120,
        )
        _dash(sh, z, (16, 9, 24)[k % 3], 3, pale[k % 4], 0.62)
        _dash(sh, q + 1.06 * (z - q), 5000, 1.5, pale[k % 4], 0.5)
        sh.text(str(k + 1), q, 32, pale[k % 4], 0.8, 0, "DejaVu Serif")
    for x in range(0, W, 27):  # a tape measure
        sh.line([x + 0j, x + 1j * (24 if x % 135 else 38)], 2.5, INK)
        if x % 135 == 0 and x:
            sh.text(str(x // 27), x + 14 + 24j, 18, INK)
    return sh.image


def _dress(sh, kind, P, t, ph):
    """What a body wears in each of the eight geometries; P(x, y) is measured from the waist."""
    c = CLOTH[kind]
    dark = c * 0.62
    sw = 9 * np.sin(6.2 * t + ph)
    top = [P(-26, 78), P(26, 78), P(20, 0), P(-20, 0)]
    if kind == 0:  # closed and round
        z = np.array(
            [
                P(82 * np.cos(a) + 0.4 * sw, -42 + 82 * np.sin(a))
                for a in np.linspace(0, 2 * np.pi, 50, endpoint=False)
            ]
        )
        sh.fill(z + 6 - 5j, c)
        sh.line(np.append(z, z[:2]), 4, INK)
        for k in (0.35, 0.72):
            for a in (0, np.pi / 2):
                e = np.linspace(0, 2 * np.pi, 40)
                x, y = (
                    (82 * k * np.cos(e), 82 * np.sin(e))
                    if a == 0
                    else (82 * np.cos(e), 82 * k * np.sin(e))
                )
                sh.line([P(u + 0.4 * sw, v - 42) for u, v in zip(x, y)], 2.5, dark)
    elif kind == 1:  # flat, whatever she does
        sh.fill([P(-62, 4), P(62, 4), P(62, -128), P(-62, -128)], c, 1, INK, 4)
        for k in range(1, 5):
            sh.line([P(-62 + 24.8 * k, 4), P(-62 + 24.8 * k, -128)], 3, SNOW)
            sh.line([P(-62, 4 - 26.4 * k), P(62, 4 - 26.4 * k)], 3, SNOW)
    elif kind in (2, 4):  # too much cloth at every hem
        for j in range(4, -1, -1):
            u = np.linspace(-1, 1, 160)
            wide = (30 + 27 * j) if kind == 2 else 34 + 7 * j
            amp = (3 + 5.5 * j) if kind == 2 else 3 + 3.6 * j
            y = (
                -10
                - 26 * j
                + amp * np.sin((4 + (4 if kind == 2 else 2) * j) * np.pi * u + 5 * t + j)
            )
            hem = [
                P(
                    wide * a
                    + 0.5 * amp * np.cos((4 + (4 if kind == 2 else 2) * j) * np.pi * a + 5 * t + j)
                    + 0.2 * j * sw,
                    b,
                )
                for a, b in zip(u, y)
            ]
            sh.fill(
                [
                    P(-20 - 0.7 * wide * 0.5, 6 - 22 * j),
                    P(20 + 0.7 * wide * 0.5, 6 - 22 * j),
                    *hem[::-1],
                ],
                c if j % 2 == 0 else c * 0.7 + 0.3,
                1,
                INK,
                2.6,
            )
    elif kind == 3:  # a tube of spheres
        for j in range(5, -1, -1):
            sh.fill(
                np.array(
                    [
                        P(47 * np.cos(a) + 0.12 * j * sw, -8 - 26 * j + 20 * np.sin(a))
                        for a in np.linspace(0, 2 * np.pi, 30, endpoint=False)
                    ]
                ),
                c if j % 2 else SNOW,
                1,
                INK,
                4,
            )
    elif kind == 5:  # it goes round and does not close
        for j in range(26, -1, -1):
            a = 0.62 * j + 1.2 * t
            q = P((24 + 2.4 * j) * np.cos(a) + 0.02 * j * sw, 2 - 5.2 * j + 6 * np.sin(a))
            sh.fill(oval(q, 25, 11, 0.5 * np.sin(a)), c if np.sin(a) < 0.2 else dark, 1, INK, 2.5)
    elif kind == 6:  # every step shifts the next one
        for j in range(5):
            x = 13 * j * np.sin(3.1 * t + ph)
            sh.fill(
                [
                    P(-48 + x, 4 - 26 * j),
                    P(48 + x, 4 - 26 * j),
                    P(48 + x + 13, -22 - 26 * j),
                    P(-48 + x + 13, -22 - 26 * j),
                ],
                c if j % 2 else c * 0.55 + 0.45,
                1,
                INK,
                3.5,
            )
    else:  # one way it stretches, the other way it shrinks
        e = np.exp(0.55 * np.sin(3.1 * t + ph))
        for j in range(4):
            q = [
                P(-46 * e, 4 - 70 / e * j / 2),
                P(46 * e, 4 - 70 / e * j / 2),
                P(46 * e, 4 - 70 / e * (j + 1) / 2),
                P(-46 * e, 4 - 70 / e * (j + 1) / 2),
            ]
            sh.fill(q, c if j % 2 else dark, 1, INK, 3.5)
        for j in range(1, 5):
            sh.line([P((-46 + 18.4 * j) * e, 4), P((-46 + 18.4 * j) * e, 4 - 140 / e)], 2.5, INK)
    sh.fill([z + 5 - 4j for z in top], c)
    sh.line([*top, top[0], top[1]], 4, INK)


def _model(sh, kind, x, floor, t):
    """Nine heads tall, as fashion wants it."""
    ph = 1.3 * kind
    step = 6.2 * t + ph
    q = x + 1j * (floor + 246 + 7 * abs(np.sin(step)))
    sway = 0.05 * np.sin(step)
    P = lambda a, b: q + (a + 1j * b) * np.exp(1j * sway)
    skin = (col("#f1c6a2"), col("#8a5a3c"), col("#d79f73"), col("#5f3d2b"))[kind % 4]
    for m in (1, -1):  # long legs, one before the other
        a = 0.30 * np.sin(step + (m > 0) * np.pi)
        hip = P(11 * m, -20)
        knee = hip + 112 * np.exp(1j * (-np.pi / 2 + a))
        foot = knee + 110 * np.exp(
            1j * (-np.pi / 2 + a - 0.35 * max(0, np.cos(step + (m > 0) * np.pi)))
        )
        z = curve([hip, knee, foot], 20)
        sh.tape(z, np.linspace(25, 13, 20), INK)
        sh.tape(z, np.linspace(17, 7, 20), skin)
        sh.fill(
            [
                foot + 6j,
                foot + 26 - 11j,
                foot + 26 - 15j,
                foot + 4 - 5j,
                foot - 5 - 16j,
                foot - 8 + 4j,
            ],
            INK,
        )
    _dress(sh, kind, P, t, ph)
    for m in (-1, 1):
        sho = P(25 * m, 74)
        hand = (
            P(46 * m + 16 * np.sin(step + (m > 0) * np.pi), -4)
            if (kind + (m > 0)) % 3
            else P(24 * m, 4)
        )
        elbow = P(56 * m, 34)
        z = curve([sho, elbow, hand], 14)
        sh.tape(z, np.linspace(17, 11, 14), INK)
        sh.tape(z, np.linspace(10, 5, 14), skin)
    sh.line([P(0, 78), P(0, 108)], 15, INK)
    sh.line([P(0, 78), P(0, 108)], 8, skin)
    h = P(0, 134)
    hair = (INK, col("#a23b22"), col("#d9b25a"), INK)[(kind * 3) % 4]
    if kind % 3 == 0:
        sh.dot(h + 4 + 34j, 18, hair)
    elif kind % 3 == 1:
        sh.fill(
            loop([h - 27 - 26j, h - 30 + 14j, h + 28j, h + 28 + 14j, h + 26 - 28j, h - 14j], 40),
            hair,
        )
    sh.fill(oval(h, 20, 29, -0.08), skin, 1, INK, 4)
    sh.fill(
        np.concatenate(
            [h + 22 * np.exp(1j * np.linspace(-0.1, np.pi + 0.2, 16)) * 1.05 + 6j, [h - 8 + 12j]]
        ),
        hair,
    )
    sh.line([h + 2 - 1j, h + 12 - 1j], 4, INK)  # they never smile
    sh.line([h + 2 - 15j, h + 11 - 15j], 5, CLOTH[0])


def paint(sh, st, f, t):
    s = st.s
    boards = st.Z(st.node[s.walk, f])
    y0 = 440
    floor = lambda x: float(np.interp(x, boards.real, boards.imag)) - 500 + y0
    x = np.linspace(-20, W + 20, 90)
    for joints, up, k in bobs(st, f):  # spotlights
        q = joints[-1]
        d = -up
        n = 1j * d
        sh.fill(
            [q + 24 * n, q + 900 * d + 170 * n, q + 900 * d - 170 * n, q - 24 * n],
            col("#fff4b8"),
            0.42,
        )
        sh.line(joints, 6, INK)
        sh.fill(
            [q - 32 * d + 17 * n, q + 22 * d + 34 * n, q + 22 * d - 34 * n, q - 32 * d - 17 * n],
            CLOTH[6],
            1,
            INK,
            5,
        )
        sh.fill(
            [q + 22 * d + 34 * n, q + 32 * d + 25 * n, q + 32 * d - 25 * n, q + 22 * d - 34 * n],
            col("#fff4b8"),
            1,
            INK,
            4,
        )
    z = np.array([a + 1j * floor(a) for a in x])
    sh.fill([*(z + 6j), *(z - 34j)[::-1]], SNOW, 1, INK, 5)
    for k in range(9):
        q = 60 + 120 * k
        a = q + 1j * (floor(q) - 34)
        c = helix(a, a.real + 338j, 3, 13)
        sh.line(c, 8, INK)
        sh.line(c, 3.5, SNOW)
    _dash(sh, z - 14j, 13, 3, CLOTH[0])
    span = 8 * STEP
    for kind in range(8):  # the show never ends
        q = (150 + 143 * t - STEP * kind + 480) % span - 240
        if -190 < q < W + 190:
            _model(sh, kind, q, floor(min(max(q, 0), W)), t)
            tag = q + 1j * (floor(min(max(q, 0), W)) + 455)
            sh.fill(oval(tag, 58, 27), SNOW, 1, INK, 4)
            sh.text(
                NAMES[kind],
                tag - 12j,
                35 if len(NAMES[kind]) < 4 else 30,
                CLOTH[kind] * 0.85,
                1,
                0,
                "DejaVu Serif",
            )
    sh.fill([0, W, W + 334j, 334j], PAPER, 0.55)
    # front row
    c = st.Z(st.node[s.hero, f]) + 0j
    _sit(
        sh,
        st,
        c,
        122,
        _tilt(st, s.hero, f) + 0.10,
        t,
        0.35 + 1j if (t % 5) < 3.4 else 1 - 0.9j,
        True,
        None,
        1.1,
    )
    peel = st.Z(st.node[s.peel, f])
    fruit = peel[0] - 18 - 6j
    a = -2.6 * t
    r = 70
    sh.fill(oval(fruit + 5 - 4j, r, r), col("#ffd9a0"))
    e = np.linspace(0.25 * np.pi, 1.55 * np.pi, 40) + 0.10 * np.sin(2.6 * t)
    sh.fill(fruit + r * np.exp(1j * e), ORANGE)
    sh.ring(fruit, r, 4, INK)
    for k in range(9):
        q = 2 * np.pi * k / 9 + 0.25 * a
        sh.line([fruit + 8 * np.exp(1j * q), fruit + 60 * np.exp(1j * q)], 3, col("#e6a45a"))
    z = curve(peel, 200)  # the peel is a ribbon that curls
    u = np.linspace(0, 1, 200)
    turn = 13 * np.pi * u - 5 * t
    n = 1j * np.gradient(z) / abs(np.gradient(z))
    grow = 26 + 20 * u
    one, two = z + n * grow * np.sin(turn), z + n * grow * np.sin(turn) + 27 * np.gradient(z) / abs(
        np.gradient(z)
    )
    order = np.argsort(np.cos(turn[:-2:2]))
    for j in order:  # what lies behind first
        i = 2 * j
        side = np.cos(turn[i]) > 0
        sh.fill([one[i], two[i], two[i + 2], one[i + 2]], ORANGE if side else col("#ffe6bd"))
        for edge in (one, two):
            sh.line(edge[i : i + 3], 4, INK)
    # the end of the peel is already half a dress on a dummy
    end = z[-1]
    stand = end + 92 - 30j
    sh.line([stand - 60j, stand.real + 52j], 9, INK)
    sh.line([stand.real - 52 + 46j, stand.real + 52 + 46j], 9, INK)
    body = [
        stand + v
        for v in (
            -34 + 74j,
            34 + 74j,
            40 + 20j,
            24 - 16j,
            40 - 66j,
            -40 - 66j,
            -24 - 16j,
            -40 + 20j,
        )
    ]
    sh.fill(loop(body, 60), SNOW, 1, INK, 5)
    sh.line([stand + 74j, stand + 100j], 13, INK)
    for j in range(7):
        y = stand + 1j * (58 - 19 * j)
        w = 37 - 9 * np.sin(np.pi * j / 6)
        v = np.linspace(-1, 1, 14)
        sh.line(y + w * v + 1j * (7 * v * v - 7 + 7 * v * np.sin(1.5 * t)), 14, INK)
        sh.line(y + w * v + 1j * (7 * v * v - 7 + 7 * v * np.sin(1.5 * t)), 8, ORANGE)
    palm = fruit - 48 - 42j
    sh.line(curve([c + 120 - 250j, palm - 40 - 26j, palm], 12), 44, INK)
    sh.line(curve([c + 120 - 250j, palm - 40 - 26j, palm], 12), 34, col("#3f7a5a"))
    for j in range(4):
        q = fruit + 74 * np.exp(1j * (np.pi * 1.02 + 0.24 * j))
        sh.line([palm + 4j * j, q, q + 24 * np.exp(1j * (0.6 * j - 0.5))], 20, INK)
        sh.line([palm + 4j * j, q, q + 24 * np.exp(1j * (0.6 * j - 0.5))], 13, col("#efb796"))
