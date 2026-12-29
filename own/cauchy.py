"""He sent the Academy so many papers that its journal had to forbid anything longer than four pages. He writes with all
his hands, the academicians go under, and somebody's memoir goes under with them; they say it was Abel's.
Then comes the rule, and he obeys it: here is page one of four. A lithograph in crayon, coloured by
hand, after Daumier, who was drawing the great men of Paris in those very years."""

import numpy as np

from artists import Sheet, bobs, helix, loop, noise, oval, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from thinkers import _tilt

BLACK, PAPER, WHITE = col("#1f1c1b"), col("#efe6d0"), col("#fffdf6")
SKIN, BLUSH, LEAF, WOOD, BUFF, WALL = (
    col(c) for c in ("#f6d9bd", "#e9977f", "#7da36b", "#c99a63", "#ecd08a", "#efe8d4")
)
RULE, HUGE = 8.6, 10.5  # the placard goes up; the first of the four pages comes down
DESK = 395 + 590j
SEATS = (  # where they sit, how big a head, and which one of them it is
    (640, 505, 50, 0),
    (775, 520, 47, 3),
    (900, 505, 50, 1),
    (1015, 525, 44, 4),
    (560, 372, 58, 5),
    (705, 360, 60, 2),
    (855, 370, 58, 4),
    (990, 358, 60, 0),
    (105, 330, 60, 3),
    (250, 300, 58, 1),
)
SIGNS = ("∮", "∂", "∑", "ε", "δ", "∫", "≤", "∞")


def motion(rng):
    s, k = Scene(g=3.0, d=0.006, half=5.4), rng.uniform(0.9, 1.1)
    s.neck = []
    for x, y, r, _ in SEATS:  # heads upon springs, as in a toy
        foot = s.node((x / 100 - 5.4, y / 100 - 6.4), 0.1)
        s.drive[foot] = ((0, 0), (1, 1), (0, 0))
        q = s.node((x / 100 - 5.4, y / 100 - 5.4), 0.2, 0.5)
        s.edge(foot, q, 14 * k, "neck")
        _home(s, q, 2.4)
        s.vel[q] = (rng.uniform(0.9, 1.6) * rng.choice((-1, 1)), rng.uniform(-0.5, 0.5))
        s.neck.append(q)
    s.hero = s.node((-1.9, 2.15), 0.4, 1.6)
    _home(s, s.hero, 14)
    s.vel[s.hero] = (rng.uniform(1.3, 1.8) * rng.choice((-1, 1)), 0.9)
    top = s.node((2.6, 5.7), 0.1)  # the lamp of the hall
    s.drive[top] = _sway(rng, 0.14, 0.05, 0.4, 0.6)
    s.pendulum(top, 1.25, rng.uniform(0.5, 0.8) * rng.choice((-1, 1)), (0.2, 0.3), 0)
    return s


def _scrib(sh, a, b, n, w=5, c=BLACK, dark=0.55, seed=0):
    """Shade: strokes of the crayon from the curve ``a`` over to the curve ``b``."""
    a, b = np.asarray(a, complex), np.asarray(b, complex)
    u = np.linspace(0, 1, n)
    x = np.linspace(0, 1, len(a))
    p = np.interp(u, x, a.real) + 1j * np.interp(u, x, a.imag)
    y = np.linspace(0, 1, len(b))
    q = np.interp(u, y, b.real) + 1j * np.interp(u, y, b.imag)
    for k in range(n):
        m = 0.16 * np.sin(7.3 * k + seed)
        sh.line([p[k] + m * (q[k] - p[k]) * 0.4, q[k] - m * (q[k] - p[k])], w, c, dark)


def _papers(st, n):
    """When every sheet is thrown, from where, how it flies, and where it lands."""
    r = np.random.default_rng(17)
    u = (np.arange(n) + 0.5) / n
    st.when = 0.4 + (RULE - 0.7) * u**0.62  # faster and faster
    st.to = r.uniform(40, 1050, n)
    st.lift = r.uniform(130, 460, n)
    st.air = r.uniform(0.75, 1.25, n)
    st.turn = r.uniform(-1, 1, (n, 2))
    st.size = r.uniform(30, 40, n)
    st.sign = r.integers(0, len(SIGNS), n)


def ground(st):
    _papers(st, 340)
    im = np.ones((W, W, 3)) * WHITE
    sh = Sheet(_byte(im))
    sh.fill([0, W, W + 1080j, 1080j], WALL)
    for k in range(4):  # niches with the great dead
        x = 90 + 300 * k
        z = np.concatenate(
            [
                [x - 74 + 640j],
                x + 74 * np.exp(1j * np.linspace(np.pi, 0, 24)) + 890j,
                [x + 74 + 640j],
            ]
        )
        sh.fill(z, WALL * 0.62, 1, BLACK, 5)
        _scrib(
            sh, [x - 70 + 660j, x - 70 + 890j], [x - 6 + 640j, x + 2 + 955j], 24, 4, BLACK, 0.35, k
        )
        sh.fill(
            loop([x - 48 + 642j, x - 40 + 730j, x + 0 + 762j, x + 40 + 730j, x + 48 + 642j], 40),
            WHITE * 0.95,
            1,
            BLACK,
            5,
        )
        sh.fill(
            loop(
                [
                    x - 34 + 800j,
                    x - 30 + 850j,
                    x + 0 + 872j,
                    x + 30 + 850j,
                    x + 34 + 800j,
                    x + 14 + 752j,
                    x - 14 + 752j,
                ],
                40,
            ),
            WHITE * 0.95,
            1,
            BLACK,
            5,
        )
        sh.line([x - 18 + 815j, x - 6 + 815j], 4, BLACK), sh.line(
            [x + 8 + 815j, x + 20 + 815j], 4, BLACK
        )
        sh.line([x + 0 + 815j, x + 7 + 790j, x - 2 + 788j], 4, BLACK), sh.line(
            [x - 10 + 772j, x + 12 + 774j], 4, BLACK
        )
    for x in (240, 540, 840):
        sh.fill(
            [x - 30 + 600j, x + 30 + 600j, x + 26 + 1010j, x - 26 + 1010j], WALL * 1.10, 1, BLACK, 5
        )
        for k in range(4):
            sh.line([x - 18 + 12 * k + 610j, x - 16 + 11 * k + 1000j], 3, BLACK, 0.5)
        sh.fill(
            [x - 44 + 1008j, x + 44 + 1008j, x + 50 + 1042j, x - 50 + 1042j],
            WALL * 1.10,
            1,
            BLACK,
            5,
        )
    sh.fill([0 + 1040j, W + 1040j, W + 1090j, 0 + 1090j], WALL * 0.8, 1, BLACK, 5)
    _scrib(sh, [0 + 1080j, W + 1080j], [-30 + 965j, W - 30 + 965j], 150, 4, BLACK, 0.20)
    return sh.image


def _member(sh, st, q, foot, r, kind, t, k, awe):
    """One of the Immortals: an enormous head, not much else."""
    e = r * np.exp(1j * (0.05 * np.sin(2 * t + k) - 0.16 * (1 - awe) * (1 if k % 2 else -1)))
    P = lambda *v: [q + e * complex(*p) for p in v]
    body = [
        foot - 1.25 * r - 60j,
        foot - 1.15 * r + 40j,
        foot - 0.4 * r + 72j,
        foot + 0.4 * r + 72j,
        foot + 1.15 * r + 40j,
        foot + 1.25 * r - 60j,
    ]
    sh.fill(loop(body, 50), BLACK * 1.9 + 0.12, 1, BLACK, 6)
    for m in (-1, 1):  # the green palms of the coat
        for j in range(5):
            a = foot + m * (0.30 + 0.10 * j) * r + 1j * (60 - 24 * j)
            sh.line([a, a + m * 15 + 9j], 6, LEAF), sh.line([a, a + m * 15 - 9j], 6, LEAF)
    z = helix(foot + 62j, q - 0.7j * r, 4, 15)
    sh.line(z, 12, BLACK), sh.line(z, 6, WHITE)
    sh.fill(
        loop([foot - 34 + 72j, foot + 66j, foot + 34 + 72j, foot + 24 + 48j, foot - 24 + 48j], 24),
        WHITE,
        1,
        BLACK,
        5,
    )
    wide = (0.92, 0.70, 1.02, 0.80, 0.74, 0.96)[kind]
    tall = (0.95, 1.25, 0.90, 1.05, 1.30, 0.98)[kind]
    jaw = (1.0, 0.55, 1.15, 0.72, 0.62, 0.95)[kind]
    white = WHITE if kind in (0, 1, 3, 5) else BLACK * 3
    if kind in (1, 3):  # what is left of the hair goes sideways
        for m in (-1, 1):
            for j in range(4):
                a = P((0.8 * wide * m, 0.35 - 0.18 * j))[0]
                b = a + e * complex(0.62 * m, 0.42 - 0.22 * j + 0.10 * np.sin(6 * t + j)) * (
                    1 + 0.4 * awe
                )
                sh.line([a, b], 19, BLACK), sh.line([a, b], 10, white)
    face = P(
        (0, tall),
        (0.75 * wide, 0.75 * tall),
        (wide, 0.1),
        (0.85 * jaw, -0.62),
        (0.4 * jaw, -1.0),
        (-0.4 * jaw, -1.0),
        (-0.85 * jaw, -0.62),
        (-wide, 0.1),
        (-0.75 * wide, 0.75 * tall),
    )
    sh.fill(loop(face, 50), SKIN, 1, BLACK, 6)
    sh.dot(P((-0.45 * wide, -0.28))[0], 0.24 * r, BLUSH, 0.7), sh.dot(
        P((0.5 * wide, -0.28))[0], 0.24 * r, BLUSH, 0.7
    )
    _scrib(
        sh,
        P((0.95 * wide, 0.35), (0.86 * jaw, -0.55), (0.45 * jaw, -0.95)),
        P((0.55 * wide, 0.15), (0.45 * jaw, -0.50), (0.10, -0.80)),
        9,
        4,
        BLACK,
        0.5,
        k,
    )
    if kind in (0, 5):  # a wig from before the revolution
        for m in (-1, 1):
            for j in range(4):
                o = P(((0.98 * wide - 0.02 * j) * m, 0.62 - 0.40 * j))[0]
                sh.dot(o, 0.27 * r, WHITE, 1, 1, 0, BLACK, 5)
                sh.line(o + 0.16 * r * np.exp(1j * np.linspace(0.5, 4.5, 10)), 3, BLACK)
        sh.fill(
            loop(
                P(
                    (-0.95 * wide, 0.65),
                    (-0.6, 1.25),
                    (0, 1.42),
                    (0.6, 1.25),
                    (0.95 * wide, 0.65),
                    (0, 0.80),
                ),
                40,
            ),
            WHITE,
            1,
            BLACK,
            5,
        )
    elif kind == 2:  # combed over
        for j in range(6):
            z = curve(
                P((-0.95, 0.35 + 0.08 * j), (-0.1, 0.98 + 0.05 * j), (0.80, 0.55 + 0.06 * j)), 10
            )
            sh.line(z, 6, BLACK)
    elif kind == 4:  # a romantic
        z = P(
            (-0.80, 0.3),
            (-1.05, 1.0),
            (-0.5, 1.75),
            (0.35, 1.70),
            (1.0, 1.25),
            (0.78, 0.45),
            (0.35, 1.0),
            (-0.45, 0.92),
        )
        sh.fill(loop(z, 40), BLACK * 2.6, 1, BLACK, 5)
    for m in (-1, 1):
        o = P((0.34 * wide * m, 0.18))[0]
        if awe > 0.4:
            sh.dot(o, 0.23 * r, WHITE, 1, 1, 0, BLACK, 5)
            sh.dot(o + 0.09 * r * np.exp(1j * (2.4 + 0.8 * np.sin(5 * t + k))), 0.075 * r, BLACK)
        else:  # fast asleep
            sh.line(
                o + 0.20 * e * np.exp(1j * np.linspace(np.pi + 0.3, 2 * np.pi - 0.3, 9)), 6, BLACK
            )
        sh.line(
            P(
                ((0.34 * wide - 0.2) * m, 0.50 + 0.22 * awe),
                ((0.34 * wide + 0.22) * m, 0.46 + 0.10 * awe),
            ),
            8,
            BLACK if kind in (2, 4) else BLACK * 2.5,
        )
        if kind == 5:
            sh.ring(o, 0.30 * r, 5, BLACK)
    size = (1.0, 1.5, 1.15, 1.35, 1.0, 1.25)[kind]
    nose = P(
        (-0.09, 0.20),
        (0.10, 0.20),
        (0.24 * size, -0.22 * size),
        (0.10, -0.36 * size),
        (-0.16 * size, -0.30 * size),
        (-0.13, -0.05),
    )
    sh.fill(loop(nose, 30), SKIN * 0.6 + BLUSH * 0.4, 1, BLACK, 5)
    y = -0.62 if size < 1.4 else -0.72
    if awe > 0.4:
        sh.fill(oval(P((0, y))[0], 0.20 * r, (0.10 + 0.12 * abs(np.sin(6 * t + k))) * r), BLACK)
    else:
        sh.line(curve(P((-0.26, y - 0.05), (0, y + 0.02), (0.26, y - 0.05)), 8), 6, BLACK)
        v = (0.45 * t + 0.29 * k) % 1  # he snores
        sh.ring(q + e * (0.30 - 0.45j) + (20 + 45 * v) * (1 + 1.2j), 5 + 13 * v, 4, WHITE, 1 - v)


def _leaflet(sh, q, a, r, tip, sign, k):
    """A sheet of paper in the air: it turns over as it falls."""
    e = np.exp(1j * a)
    x = r * max(0.25, abs(tip))
    z = q + e * np.array([-x - 1.3j * r, x - 1.2j * r, x * 0.92 + 1.3j * r, -x * 1.05 + 1.2j * r])
    sh.fill(z, WHITE if k % 5 else BUFF, 1, BLACK, 4)
    if abs(tip) > 0.55:
        sh.text(SIGNS[sign], q + e * 0.10j * r, 0.95 * r, BLACK, 0.9, a, "DejaVu Sans")
        for j in range(3):
            sh.line(
                [
                    q + e * complex(-0.62 * x, -0.45 * r - 0.25 * r * j),
                    q + e * complex((0.6 - 0.3 * (j == 2)) * x, -0.45 * r - 0.25 * r * j),
                ],
                3,
                BLACK,
                0.7,
            )


def _cauchy(sh, c, r, turn, t, look, hands, pose, glee):
    """A long face over a high collar, and as many arms as are needed."""
    e = r * np.exp(1j * turn)
    P = lambda *v: [c + e * complex(*p) for p in v]
    coat = P(
        (-0.45, -0.95),
        (0.45, -0.95),
        (1.05, -1.25),
        (1.12, -2.3),
        (0.8, -3.0),
        (-0.8, -3.0),
        (-1.12, -2.3),
        (-1.05, -1.25),
    )
    for m in (-1, 1):  # tails of the coat fly behind him
        z = P(
            (0.7 * m, -2.0),
            (1.5 * m, -1.7 + 0.25 * np.sin(7 * t + m)),
            (2.0 * m, -2.3 + 0.35 * np.sin(7 * t + m + 1)),
            (0.9 * m, -2.9),
        )
        sh.fill(loop(z, 30), BLACK * 1.5, 1, BLACK, 6)
    sh.fill(loop(coat, 60), BLACK * 2.0, 1, BLACK, 7)
    sh.fill(
        loop(P((-0.30, -1.0), (0.30, -1.0), (0.40, -2.0), (0, -2.6), (-0.40, -2.0)), 40),
        BUFF,
        1,
        BLACK,
        6,
    )
    for k in range(4):
        sh.dot(P((0.02, -1.55 - 0.25 * k))[0], 6, BLACK)
    for m in (-1, 1):
        sh.fill(
            P((0.12 * m, -1.15), (0.60 * m, -1.05), (0.62 * m, -1.75), (0.28 * m, -2.3)),
            BLACK * 1.4,
            1,
            BLACK,
            5,
        )
    # the hands behind the hands
    for k in range(hands):
        m = 1 if k % 2 else -1
        v = 11 * t * pose + 2.4 * k
        hand = P(
            ((1.35 + 0.10 * k) * m + 0.28 * np.cos(v), -1.55 + 0.17 * k + 0.30 * np.sin(1.7 * v))
        )[0]
        elbow = P(((1.55 + 0.12 * k) * m, -2.15 + 0.22 * k))[0]
        z = curve([P((0.80 * m, -1.35))[0], elbow, hand], 12)
        sh.tape(z, np.linspace(58, 38, 12), BLACK), sh.tape(z, np.linspace(44, 26, 12), BLACK * 2.0)
        sh.line([z[-1], z[-1] + 0.10 * (z[-1] - z[-3])], 30, WHITE)
        sh.dot(hand, 19, SKIN, 1, 1, 0, BLACK, 5)
        d = np.exp(1j * (np.pi / 2 - 0.5 * m + 0.35 * np.sin(1.3 * v)))
        quill = hand + d * np.array([-34, 20 + 13j, 74 + 15j, 104, 70 - 8j, 20 - 5j])
        sh.fill(quill, WHITE, 1, BLACK, 4), sh.line([hand - 34 * d, hand + 96 * d], 3, BLACK)
    # collar, up to the ears, and the cravat
    for m in (-1, 1):
        sh.fill(
            P((0, -1.18), (0.60 * m, -0.42), (0.74 * m, -0.98), (0.40 * m, -1.30)),
            WHITE,
            1,
            BLACK,
            6,
        )
    sh.fill(
        loop(
            P((-0.52, -0.98), (0, -1.12), (0.52, -0.98), (0.46, -1.24), (0, -1.36), (-0.46, -1.24)),
            30,
        ),
        BLACK * 1.2,
        1,
        BLACK,
        5,
    )
    for m in (-1, 1):
        sh.fill(
            loop(P((0.02 * m, -1.22), (0.40 * m, -1.08), (0.46 * m, -1.45)), 20),
            BLACK * 1.2,
            1,
            BLACK,
            5,
        )
    # hair at the sides, brushed forward as was the fashion
    for m in (-1, 1):
        for k in range(6):
            z = curve(
                P(
                    (0.62 * m, 0.95 - 0.13 * k),
                    ((0.92 + 0.05 * (k % 2)) * m, 0.70 - 0.17 * k),
                    ((0.74 + 0.06 * np.sin(4 * t + k)) * m, 0.34 - 0.17 * k),
                ),
                10,
            )
            sh.tape(z, np.linspace(30, 12, 10), BLACK), sh.tape(
                z, np.linspace(17, 3, 10), WOOD * 0.62
            )
    face = P(
        (0, 1.32),
        (0.52, 1.20),
        (0.76, 0.72),
        (0.70, 0.05),
        (0.60, -0.55),
        (0.30, -1.04),
        (0, -1.14),
        (-0.30, -1.04),
        (-0.60, -0.55),
        (-0.70, 0.05),
        (-0.76, 0.72),
        (-0.52, 1.20),
    )
    sh.fill(loop(face, 70), SKIN, 1, BLACK, 7)
    _scrib(
        sh,
        P((0.70, 0.95), (0.69, 0.0), (0.58, -0.55), (0.25, -1.02)),
        P((0.50, 0.85), (0.44, 0.0), (0.26, -0.52), (-0.02, -0.85)),
        21,
        5,
        BLACK,
        0.48,
    )
    for k in range(6):  # a few hairs over the great skull
        z = curve(
            P(
                (-0.60 + 0.05 * k, 1.05 + 0.02 * k),
                (-0.15 + 0.07 * k, 1.40 + 0.03 * np.sin(5 * t + k)),
                (0.42 + 0.05 * k, 1.10 - 0.06 * k),
            ),
            12,
        )
        sh.tape(z, np.linspace(17, 6, 12), BLACK), sh.tape(z, np.linspace(9, 2, 12), WOOD * 0.62)
    for k in range(3):
        sh.line(
            curve(
                P(
                    (-0.36 + 0.03 * k, 0.66 + 0.12 * k),
                    (0, 0.72 + 0.12 * k + 0.02 * glee),
                    (0.36 - 0.03 * k, 0.66 + 0.12 * k),
                ),
                10,
            ),
            4,
            BLACK,
            0.6,
        )
    for m in (-1, 1):
        sh.dot(P((0.42 * m, -0.24))[0], 0.17 * r, BLUSH, 0.75)
        o = P((0.31 * m, 0.22))[0]
        x = np.linspace(-1, 1, 14)
        z = np.concatenate(
            [o + 0.24 * e * (x + 0.62j * (1 - x**2)), o + 0.24 * e * (x[::-1] - 0.55j * (1 - x**2))]
        )
        sh.fill(z, WHITE, 1, BLACK, 5)
        sh.dot(o + 0.08 * r * look, 0.105 * r, col("#4a6a88"), 1, 1, 0, BLACK, 4), sh.dot(
            o + 0.08 * r * look, 0.045 * r, BLACK
        )
        sh.line(curve(P((0.10 * m, 0.02), (0.32 * m, -0.05), (0.52 * m, 0.05)), 8), 4, BLACK, 0.8)
        z = curve(
            P(
                (0.08 * m, 0.42 + 0.06 * glee),
                (0.32 * m, 0.56 + 0.10 * glee),
                (0.60 * m, 0.42 + 0.08 * glee),
            ),
            10,
        )
        sh.tape(z, np.linspace(17, 7, 10), BLACK)
        sh.line(curve(P((0.20 * m, -0.34), (0.40 * m, -0.52), (0.36 * m, -0.78)), 8), 5, BLACK, 0.8)
    nose = P(
        (-0.08, 0.30),
        (0.09, 0.30),
        (0.13, -0.05),
        (0.27, -0.33),
        (0.07, -0.48),
        (-0.17, -0.40),
        (-0.13, -0.10),
    )
    sh.fill(loop(nose, 36), SKIN * 0.72 + BLUSH * 0.28, 1, BLACK, 5)
    _scrib(sh, P((0.11, 0.2), (0.22, -0.33)), P((0.01, 0.2), (0.05, -0.38)), 7, 4, BLACK, 0.45)
    wide = 0.24 + 0.08 * glee
    if glee > 0.5:
        sh.fill(
            loop(P((-wide, -0.64), (0, -0.70), (wide, -0.64), (0.16, -0.86), (-0.16, -0.86)), 30),
            BLACK,
        )
        sh.fill(
            P((-0.19, -0.675), (0, -0.70), (0.19, -0.675), (0.16, -0.75), (-0.16, -0.75)), WHITE
        )
    else:
        sh.line(
            curve(P((-wide, -0.70), (-0.05, -0.68), (0, -0.70), (0.05, -0.68), (wide, -0.68)), 12),
            7,
            BLACK,
        )
        sh.line(P((-0.11, -0.79), (0.12, -0.79)), 5, BLACK, 0.6)


def _flying(st, i, t, level):
    """Sheet number ``i``: where it is, and whether it is still in the air."""
    u = (t - st.when[i]) / st.air[i]
    side = 1 if st.to[i] > 395 else -1
    a = DESK + side * 185 + 95j
    b = st.to[i] + 1j * (level(st.to[i]) + 8)
    q = (
        a
        + (b - a) * u
        + 1j * (4 * st.lift[i] * u * (1 - u))
        + (34 * np.sin(7 * u + i) + 70 * side) * u * (1 - u) * 4
    )
    return u, q


def paint(sh, st, f, t):
    s = st.s
    done = int(np.searchsorted(st.when, t))
    fill = float(np.clip((t - 1.2) / (RULE - 1.2), 0, 1))
    awake = float(np.clip((t - 3.0) / 0.5, 0, 1))

    def level(x):
        """The surface of the paper."""
        x = np.asarray(x, float)
        return (
            90
            + 330 * fill**1.35
            + (16 + 26 * fill) * np.sin(x / 97 + 1.3)
            + 13 * np.sin(x / 41 + 2.2 * t * (t < RULE))
            + 60 * fill * np.exp(-(((x - 380) / 150) ** 2))
        )

    for joints, up, _ in bobs(st, f):  # the lamp, too, has caught the general mood
        sh.line(joints, 7, BLACK)
        q = joints[-1]
        sh.dot(q - 20 * up, 74, BUFF, 0.5)
        sh.line(oval(q, 74, 20, np.angle(up) - np.pi / 2, True), 11, BLACK), sh.line(
            oval(q, 74, 20, np.angle(up) - np.pi / 2, True), 5, BUFF
        )
        for k in range(5):
            c = q + (np.cos(k * 1.256) * 70) * (up / 1j) + up * (12 + 17 * np.sin(k * 1.256))
            sh.line([c, c + 26 * up], 12, BLACK), sh.line([c, c + 26 * up], 6, WHITE)
            sh.fill(
                loop([c + 28 * up - 7, c + 56 * up + 5 * np.sin(9 * t + k), c + 28 * up + 7], 14),
                BUFF,
                1,
                BLACK,
                3,
            )
    order = sorted(range(len(SEATS)), key=lambda i: -SEATS[i][1])
    for i in order:
        x, y, r, kind = SEATS[i]
        row = 0 if y > 450 else 1
        foot = x + 1j * (y - 105)
        q = st.Z(st.node[s.neck[i], f])
        sink = level(x) - (y + 0.55 * r)  # they climb, as long as they can
        if sink > 0:
            q += 1j * min(sink, 70) + 3 * np.sin(13 * t + i)
        _member(sh, st, q, foot, r, kind, t, i, awake)
        if i in (3, 7):
            top = 420 if row == 0 else 262
            x0 = 505 if row == 0 else 455
            sh.fill(
                [x0 + 1j * (top - 60), W + 10 + 1j * (top - 60), W + 10 + 1j * top, x0 + 1j * top],
                WOOD,
                1,
                BLACK,
                7,
            )
            _scrib(
                sh,
                [x0 + 1j * (top - 34), W + 1j * (top - 34)],
                [x0 + 1j * (top - 58), W + 1j * (top - 58)],
                60,
                4,
                BLACK,
                0.4,
                row,
            )
    # the tribune with the speaker
    h = st.Z(st.node[s.hero, f])
    writing = t < RULE
    hands = 2 + 2 * int(np.clip((t - 1.8) / 1.3, 0, 3)) if writing else 2
    pose = 1.0 if writing or t > HUGE + 1.6 else 0.12
    glee = float(np.clip((t - HUGE + 0.5) * 3, 0, 1)) if t > RULE else 0.35 * awake
    h += (5 * np.sin(23 * t) + 6j * abs(np.sin(11 * t))) * (0.4 + fill) * (pose == 1.0)
    look = (
        0.8 * np.exp(1j * (-1.2 + 0.7 * np.sin(4 * t)))
        if writing
        else (0.9 * np.exp(0.15j) if t < HUGE - 0.3 else 0.8 * np.exp(-0.7j))
    )
    _cauchy(
        sh,
        h + 62j,
        122,
        _tilt(st, s.hero, f) + 0.05 * np.sin(7 * t) * pose,
        t,
        look,
        hands,
        pose,
        glee,
    )
    box = np.array([225 + 0j, 555 + 0j, 580 + 470j, 200 + 470j])
    sh.fill(box, WOOD, 1, BLACK, 8)
    sh.fill([180 + 462j, 600 + 462j, 618 + 505j, 162 + 505j], WOOD * 1.12, 1, BLACK, 8)
    for x in (250, 400):
        sh.line([x + 40j, x + 125 + 40j, x + 130 + 420j, x - 5 + 420j, x + 40j], 6, BLACK)
        _scrib(
            sh,
            [x + 122 + 60j, x + 126 + 410j],
            [x + 62 + 50j, x + 74 + 400j],
            26,
            5,
            BLACK,
            0.42,
            x,
        )
    for k in range(7):  # what he has yet to say
        sh.fill(
            np.array([-62 - 8j, 62 - 8j, 60 + 8j, -60 + 8j])
            + 505
            + 5 * np.sin(k * 2.1)
            + 1j * (516 + 11 * k),
            WHITE,
            1,
            BLACK,
            4,
        )
    # paper upon paper
    x = np.linspace(-20, W + 20, 90)
    y = level(x)
    if t > 1.0:
        sh.fill(np.concatenate([x + 1j * y, [W + 20 - 20j, -20 - 20j]]), WHITE, 1, BLACK, 6)
        r = np.random.default_rng(4)
        for k in range(150):  # corners that stick out of the heap
            px, depth, a = r.uniform(0, W), r.uniform(0, 1), r.uniform(-0.6, 0.6)
            top = float(level(px))
            q = px + 1j * (top - 12 - depth * 420)
            if q.imag > -20:
                z = q + 34 * np.exp(1j * a) * np.array(
                    [-1.1 - 0.7j, 1.1 - 0.7j, 1.1 + 0.7j, -1.1 + 0.7j]
                )
                sh.fill(z, WHITE if k % 6 else BUFF, 1, BLACK, 3.5)
                if k % 3 == 0:
                    sh.text(SIGNS[k % 8], q - 9j, 30, BLACK, 0.8, a, "DejaVu Sans")
                else:
                    for j in range(3):
                        sh.line(
                            q
                            + np.exp(1j * a)
                            * (np.array([-26, 24 - 9 * (j == 2)]) + 1j * (12 - 11 * j)),
                            2.6,
                            BLACK,
                            0.6,
                        )
    for i in range(max(0, done - 90), done):
        u, q = _flying(st, i, t, level)
        if u < 1:
            _leaflet(
                sh,
                q,
                st.turn[i, 0] + 5 * st.turn[i, 1] * u,
                st.size[i] * (0.55 + 0.45 * min(1, 3 * u)),
                np.cos(6 * u * st.turn[i, 0] + 0.4 * i),
                st.sign[i],
                i,
            )
    if 5.6 < t < 9.4:  # a memoir from Norway
        u = np.clip((t - 5.6) / 0.4, 0, 1) - np.clip((t - 8.5) / 0.9, 0, 1)
        q = 672 + 14 * np.sin(9 * t) + 1j * (float(level(672)) - 60 + 165 * u)
        sh.line([q - 150j, q - 20j], 50, BLACK), sh.line([q - 150j, q - 20j], 36, col("#54708f"))
        sh.dot(q, 25, SKIN, 1, 1, 0, BLACK, 5)
        z = (
            q
            + 62j
            + 6
            + np.exp(0.12j * np.sin(9 * t)) * np.array([-76 - 46j, 76 - 46j, 76 + 46j, -76 + 46j])
        )
        sh.fill(z, BUFF, 1, BLACK, 6)
        sh.text("ABEL", q + 62j + 6, 40, BLACK, 1, 0.12 * np.sin(9 * t), "DejaVu Sans")
        sh.line([q - 46 + 44j, q + 58 + 44j], 4, BLACK), sh.line(
            [q - 46 + 32j, q + 40 + 32j], 4, BLACK
        )
        for m in range(3):
            sh.line([q - 18 + 14 * m + 14j, q - 15 + 14 * m + 30j], 11, BLACK), sh.line(
                [q - 18 + 14 * m + 14j, q - 15 + 14 * m + 30j], 6, SKIN
            )
    if t > RULE:  # the rule
        u = min(1.0, (t - RULE) / 0.3)
        down = float(np.clip((t - HUGE - 0.35) / 0.4, 0, 1))
        q = 845 + 1j * (300 + 410 * u - 520 * down) + 5 * np.sin(11 * t)
        sh.line([q - 420j, q], 26, BLACK), sh.line([q - 420j, q], 14, WOOD)
        z = q + np.exp(1j * (0.05 * np.sin(5 * t) - 0.5 * down)) * np.array(
            [-190 - 82j, 190 - 82j, 190 + 82j, -190 + 82j]
        )
        sh.fill(z, WHITE, 1, BLACK, 11)
        turn = 0.05 * np.sin(5 * t) - 0.5 * down
        sh.text("MAXIMUM", q + 24j, 52, BLACK, 1, turn, "DejaVu Sans")
        sh.text("4 PAGES", q - 52j, 68, col("#b93a2b"), 1, turn, "DejaVu Serif")
    if t > HUGE:  # very well: one of four
        u = float(np.clip((t - HUGE) / 1.5, 0, 1))
        u = u * u * (3 - 2 * u)
        x = np.linspace(-30, W + 30, 80)
        bumps = np.zeros(80)
        for i, (px, py, r, _) in enumerate(SEATS):  # there is still life underneath
            bumps += 30 * np.exp(-(((x - px) / 38) ** 2)) * (0.5 + 0.5 * np.sin(6.5 * t + 1.9 * i))
        top = 478 + 1.5 * bumps + 12 * np.sin(x / 80 + 4 * t)
        x1 = 330 + (W + 60 - 330) * u
        x0 = 330 - 380 * u
        on = (x >= x0) & (x <= x1)
        if on.sum() > 3:
            xx, yy = x[on], top[on]
            low = 478 - 505 * u
            sh.fill(
                np.concatenate([xx + 1j * yy, [xx[-1] + 1j * low, xx[0] + 1j * low]]),
                WHITE,
                1,
                BLACK,
                9,
            )
            for j in range(13):  # small print
                y = 400 - 31 * j
                if y > low + 14:
                    row = xx[(xx > 24) & (xx < W - 24)]
                    if len(row) > 2:
                        sway = 0.45 * np.interp(row, x, bumps) * (1 - j / 13)
                        z = row + 1j * (y + sway + 3 * np.sin(row / 7 + j))
                        for a in range(j % 3, len(z) - 5, 6):
                            sh.line(z[a : a + 5], 5, BLACK, 0.8)
            if u > 0.75:
                g = min(1.0, (t - HUGE - 1.1) * 3)
                sh.fill(oval(540 + 205j, 330 * g, 128 * g, 0, False, 60), WHITE)
                sh.text("∮", 330 + 158j, 150 * g + 1, BLACK, 1, 0.05 * np.sin(5 * t), "DejaVu Sans")
                sh.text(
                    "Page 1 / 4",
                    600 + 172j,
                    82 * g + 1,
                    BLACK,
                    1,
                    0.02 * np.sin(4 * t),
                    "DejaVu Serif",
                )
            for m in (0, -1):  # it is still unrolling
                if u < 1:
                    q = xx[m] + 1j * (yy[m] - 6)
                    sh.dot(q, 34, WHITE, 1, 1, 0, BLACK, 7), sh.line(
                        q
                        + 3.2
                        * np.linspace(0, 9, 30)
                        * np.exp(1j * (np.linspace(0, 9, 30) - 9 * t)),
                        4,
                        BLACK,
                    )
        h2 = st.Z(st.node[s.hero, f])
        for m in (-1, 1):  # he holds it by the edge
            sh.dot(h2 + m * 92 - 232j + 6j * np.sin(9 * t + m), 25, SKIN, 1, 1, 0, BLACK, 6)


def finish():
    grain = noise(31, 0.75).astype(np.float32)
    grain = np.clip(0.5 + 0.21 * grain, 0.02, 0.98)
    tooth = (0.5 + 0.10 * noise(32, 2.2)).astype(np.float32) - 0.5
    stain = (1 + 0.035 * noise(33, 60, 6)).astype(np.float32)[..., None]

    def done(im):
        v = im.astype(np.float32) / 255
        light = v.max(-1)
        tint = v / np.maximum(light, 0.02)[..., None]
        dark = np.clip(1.02 - light, 0, 1) ** 0.9
        ink = np.clip((dark + tooth - grain) * 3.2 + 0.5, 0, 1)
        ink *= np.clip(dark * 9, 0, 1) * 0.95
        wash = np.where(light[..., None] > 0.45, tint, 1) * PAPER.astype(np.float32) * stain
        return _byte(wash + (BLACK.astype(np.float32) - wash) * ink[..., None])

    return done
