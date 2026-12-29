"""He sows theories from a flying carpet. Most of them look sound and fall into the swamp, where something opens its
jaws; only a few land upon an island and strike root, since only those can live with gravity.
The carpet is a net of springs. Gold and lapis, after the Persian miniature."""

import numpy as np

from artists import Sheet, bobs, loop, noise, oval, _byte
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home
from thinkers import _tilt

INK, GOLD, IVORY = col("#1c1a24"), col("#dcaa3c"), col("#fbf1da")
LAPIS, SWAMP, LEAF, ROSE, RUST = (
    col(c) for c in ("#1f3f9a", "#1f6e63", "#79b35a", "#ec86a0", "#c33f2c")
)
SKIN, GREY = col("#f0bf92"), col("#8b7a70")
HAIR = (
    (-0.86, 0.52, 0.17),
    (0.86, 0.52, 0.17),
    (-0.80, 0.82, 0.21),
    (0.82, 0.82, 0.21),
    (-0.60, 1.04, 0.19),
    (0.66, 1.03, 0.20),
    (-0.30, 1.14, 0.16),
    (0.40, 1.16, 0.22),
    (0.08, 1.17, 0.19),
)
NX, NY = 9, 4
JAWS = (285 + 415j, 560 + 158j, 905 + 330j)
ISLES = ((180 + 170j, 128, 74), (880 + 122j, 128, 58), (560 + 345j, 104, 50))
# when it falls, what it is, whether it can live with gravity, and where it comes down
SEEDS = (
    (0.8, "φ⁴", False, 0),
    (2.6, "SO(32)", True, 0),
    (4.6, "Λ > 0", False, 1),
    (6.4, "E8 × E8", True, 1),
    (8.4, "U(1)⁴⁹⁶", False, 2),
    (10.4, "N = 8", False, 0),
    (12.0, "F", True, 2),
)
FALL = 1.15


def motion(rng):
    s, k = Scene(g=2.0, d=0.010, half=5.4), rng.uniform(0.9, 1.1)
    s.rug = [
        [
            s.node(
                (
                    -3.0 + 6.0 * i / (NX - 1) + 0.5 * (j / (NY - 1) - 0.5),
                    -0.15 + 1.9 * j / (NY - 1),
                ),
                0.1,
                0.25,
            )
            for i in range(NX)
        ]
        for j in range(NY)
    ]
    for j in range(NY):
        for i in range(NX):
            q = s.rug[j][i]
            _home(s, q, 1.5 if 0 < i < NX - 1 else 0.8)
            s.vel[q] = (0.0, 1.5 * np.sin(1.1 * i + 0.6 * j) + rng.normal(0, 0.2))
            if i:
                s.edge(s.rug[j][i - 1], q, 34 * k, "rug")
            if j:
                s.edge(s.rug[j - 1][i], q, 34 * k, "rug")
    for x, a in ((-3.95, 1), (3.95, -1)):  # lanterns
        top = s.node((x, 4.75), 0.1)
        s.drive[top] = ((0, 0), (1, 1), (0, 0))
        s.pendulum(top, 0.62, a * rng.uniform(0.7, 1.1), (0.12, 0.26), 0)
    return s


def _cloud(sh, q, s, c, m=1):
    """The curling cloud of the miniatures."""
    for x, y, r in (
        (0, 0, 0.62),
        (0.75, 0.12, 0.45),
        (-0.7, 0.05, 0.42),
        (1.35, -0.05, 0.28),
        (-1.3, -0.08, 0.25),
    ):
        sh.dot(q + s * complex(m * x, y), r * s + 5, INK)
    for x, y, r in (
        (0, 0, 0.62),
        (0.75, 0.12, 0.45),
        (-0.7, 0.05, 0.42),
        (1.35, -0.05, 0.28),
        (-1.3, -0.08, 0.25),
    ):
        sh.dot(q + s * complex(m * x, y), r * s, c)
        v = np.linspace(0, 6.2, 26)
        sh.line(q + s * complex(m * x, y) + r * s * 0.12 * v * np.exp(1j * m * v), 4, INK, 0.8)


def _border(sh):
    """A frame of gold with a creeper."""
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
        c = np.array([27 + 27j, 1053 + 27j, 1053 + 1053j, 27 + 1053j])
        sh.line([c[a], c[b]], 58, INK), sh.line([c[a], c[b]], 48, LAPIS)
        d = (c[b] - c[a]) / abs(c[b] - c[a])
        x = np.linspace(0, 1026, 260)
        sh.line(c[a] + d * (x + 1j * 11 * np.sin(x * 2 * np.pi / 114)), 4, GOLD)
        for k in range(18):
            q = c[a] + d * (57 * k + 28.5)
            for v in range(5):
                sh.dot(q + 9 * np.exp(1j * (2 * np.pi * v / 5)), 6.2, (ROSE, IVORY, RUST)[k % 3])
            sh.dot(q, 4.5, GOLD)
        o = np.array([-1, 1]) * 27j
        for v in o:
            sh.line([c[a] + d * v, c[b] + d * v], 5, GOLD)


def ground(st):
    im = np.broadcast_to(GOLD, (W, W, 3)) * (0.98 + 0.05 * noise(3, 0.8, 26))[..., None]
    sh = Sheet(_byte(im))
    for q, s, m in (
        (330 + 985j, 50, 1),
        (700 + 965j, 58, -1),
        (985 + 760j, 48, -1),
        (92 + 770j, 44, 1),
    ):
        _cloud(sh, q, s, IVORY, m)
    # rocks at the horizon, pink and violet and blue
    for x, h, w, c in (
        (130, 215, 190, "#c58fc0"),
        (390, 150, 190, "#8fb3d9"),
        (690, 170, 200, "#ec9fa8"),
        (960, 230, 210, "#9d8fd0"),
    ):
        z = [
            x - w + 530j,
            x - 0.8 * w + (530 + 0.45 * h) * 1j,
            x - 0.45 * w + (530 + 0.55 * h) * 1j,
            x - 0.25 * w + (530 + 0.95 * h) * 1j,
            x + 0.1 * w + (530 + h) * 1j,
            x + 0.35 * w + (530 + 0.66 * h) * 1j,
            x + 0.75 * w + (530 + 0.5 * h) * 1j,
            x + w + 530j,
        ]
        sh.fill(loop(z, 80), col(c), 1, INK, 6)
        for k in range(1, 4):
            sh.line(
                curve(
                    [
                        x
                        + 0.1 * w
                        + (v - 0.1 * w) * (1 - 0.2 * k)
                        + 1j * (530 + (np.imag(p) - 530) * (1 - 0.24 * k))
                        for v, p in ((np.real(p) - x, p) for p in z[1:-1])
                    ],
                    40,
                ),
                4,
                IVORY,
                0.7,
            )
    sh.fill([0, W, W + 540j, 540j], SWAMP)
    return sh.image


def _path(t):
    """Where the carpet is: it wanders over the swamp."""
    return 95 * np.sin(0.62 * t) + 1j * (56 + 26 * np.sin(1.24 * t))


def _tree(sh, q, h, t, grow=1.0):
    """A cypress with blossom round it."""
    h = h * grow
    a = 0.06 * np.sin(1.8 * t + q.real)
    e = h * np.exp(1j * a)
    P = lambda *v: [q + e * complex(*p) for p in v]
    sh.line(P((0, 0), (0, 0.3)), 9, INK)
    sh.fill(
        loop(P((0, 0.12), (0.17, 0.32), (0.14, 0.65), (0, 1.08), (-0.14, 0.65), (-0.17, 0.32)), 40),
        LEAF * 0.55,
        1,
        INK,
        5,
    )
    for k in range(4):
        sh.line(P((-0.08, 0.36 + 0.13 * k), (0, 0.30 + 0.13 * k), (0.08, 0.36 + 0.13 * k)), 4, LEAF)


def _palace(sh, q, s, t, grow, words):
    """What has grown up: a pavilion with the theory over its door."""
    b = 1 + 0.25 * np.exp(-3 * grow) * np.sin(14 * grow)
    g = min(1.0, grow * 2.2)
    P = lambda *v: [q + s * complex(p[0], p[1] * g * b) for p in v]
    sh.fill(P((-0.62, 0), (0.62, 0), (0.62, 0.85), (-0.62, 0.85)), IVORY, 1, INK, 5)
    sh.fill(
        loop(P((-0.5, 0.85), (-0.58, 1.2), (0, 1.85), (0.58, 1.2), (0.5, 0.85), (0, 0.84)), 40),
        LAPIS,
        1,
        INK,
        5,
    )
    sh.dot(P((0, 1.92))[0], 7, GOLD, 1, 1, 0, INK, 3)
    sh.fill(
        loop(P((-0.2, 0), (-0.22, 0.38), (0, 0.6), (0.22, 0.38), (0.2, 0)), 24), RUST, 1, INK, 4
    )
    if g == 1:
        half = 0.125 * s * len(words) * 0.8 + 16
        o = q + 1j * s * 2.3 + 4j * np.sin(3 * t)
        sh.fill(
            o
            + np.array(
                [-half - 19j, half - 19j, half + 13 + 0j, half + 19j, -half + 19j, -half - 13 + 0j]
            ),
            GOLD,
            1,
            INK,
            5,
        )
        sh.text(words, o - 9j, 27, INK, 1, 0, "DejaVu Serif")


def _dragon(sh, q, gape, m, t, full):
    """He lives in the swamp, and is always hungry."""
    c = LEAF
    for k in (3, 2, 1):  # the coils behind him
        o = q + (-m * 62 * k - 10 * m) + 1j * (-16 + 7 * np.sin(2.5 * t + k))
        r = 40 - 5 * k + (16 * full if k == 1 else 0)
        z = o + r * np.exp(1j * np.linspace(0, np.pi, 24)) * np.array([1.0])
        sh.fill(np.append(z, [o - r - 14j, o + r - 14j]), c, 1, INK, 6)
        for v in range(3):
            d = np.exp(1j * (0.8 + 0.75 * v))
            sh.fill(o + d * (r + np.array([-3 - 9j, 17 + 0j, -3 + 9j])), RUST, 1, INK, 3)
    up = 26 + 10 * np.sin(2.5 * t)
    h = q + 1j * (24 + up)
    neck = curve([q - 34j, q - 14 * m + 6j, h - 16 * m], 14)
    sh.tape(neck, np.linspace(66, 52, 14), INK), sh.tape(neck, np.linspace(54, 41, 14), c)
    J = lambda a, *v: [h + 62 * np.exp(1j * m * a) * complex(m * p[0], p[1]) for p in v]
    tilt = 0.15 + 0.5 * gape
    sh.fill(oval(q - 38j, 46, 13), SWAMP, 1, INK, 4)
    sh.fill(
        J(-0.45 * gape, (-0.3, 0), (1.3, 0)) + J(tilt + 0.45 * gape, (1.3, 0.15), (-0.3, 0.2)),
        RUST * 0.7,
    )
    sh.fill(
        loop(
            J(
                -0.45 * gape,
                (-0.6, 0.0),
                (0.5, 0.0),
                (1.5, 0.06),
                (1.62, -0.14),
                (0.8, -0.38),
                (-0.4, -0.5),
            ),
            34,
        ),
        c,
        1,
        INK,
        6,
    )
    top = J(
        tilt + 0.45 * gape,
        (-0.6, -0.1),
        (-0.55, 0.62),
        (0.15, 0.72),
        (0.75, 0.36),
        (1.4, 0.52),
        (1.72, 0.32),
        (1.6, 0.0),
        (0.5, 0.0),
    )
    sh.fill(loop(top, 44), c, 1, INK, 6)
    for k in range(4):
        sh.fill(
            J(
                tilt + 0.45 * gape,
                (0.55 + 0.26 * k, 0.03),
                (0.75 + 0.26 * k, 0.03),
                (0.65 + 0.26 * k, -0.17),
            ),
            IVORY,
            1,
            INK,
            2,
        )
    e = J(tilt + 0.45 * gape, (0.12, 0.42))[0]
    sh.dot(e, 13, IVORY, 1, 1, 0, INK, 4), sh.dot(e + 4 * np.exp(1.7j), 6, INK)
    for k in range(2):  # horns and whiskers
        z = curve(
            J(tilt, (-0.35 - 0.12 * k, 0.55), (-0.9, 0.95 + 0.2 * k), (-1.25, 0.75 + 0.35 * k)), 10
        )
        sh.tape(z, np.linspace(17, 4, 10), INK), sh.tape(z, np.linspace(9, 2, 10), GOLD)
    z = curve(J(tilt + 0.45 * gape, (1.6, 0.35), (2.1, 0.7), (2.2, 0.3 + 0.3 * np.sin(5 * t))), 12)
    sh.line(z, 5, RUST)


def _seed(sh, q, words, a, t):
    """A theory: small, round, with two legs, and quite sure of itself."""
    w = 30 + 7.6 * len(words)
    e = np.exp(1j * a)
    for m in (-1, 1):
        k = 10 * np.sin(16 * t + m)
        sh.line(
            [
                q + e * (0.4 * w * m - 24j),
                q + e * (0.4 * w * m + k - 48j),
                q + e * (0.4 * w * m + k + 11 - 48j),
            ],
            6,
            INK,
        )
        sh.line([q + e * (w * m), q + e * ((w + 20) * m + 22j)], 6, INK)
    sh.fill(oval(q, w, 34, a, False, 50), IVORY, 1, INK, 6)
    sh.fill(q + e * (np.array([-20 + 32j, 20 + 32j, 0 + 58j])), RUST, 1, INK, 4)
    sh.text(words, q - 11j, 31, INK, 1, a, "DejaVu Serif")


def _vafa(sh, c, r, turn, t, look, throw, side):
    """He is of one brush with his dragons: a flat colour, a thick line, round eyes and good teeth."""
    e = r * np.exp(1j * turn)
    P = lambda *v: [c + e * complex(*p) for p in v]
    robe = P(
        (-0.42, -0.72),
        (0.42, -0.72),
        (1.12, -1.02),
        (1.32, -1.72),
        (1.95, -2.02),
        (1.55, -2.42),
        (0, -2.30),
        (-1.55, -2.42),
        (-1.95, -2.02),
        (-1.32, -1.72),
        (-1.12, -1.02),
    )
    sh.fill(loop(robe, 90), IVORY, 1, INK, 7)
    for x in (-0.75, -0.42, 0.42, 0.75):  # his checked shirt, cut as a caftan
        sh.line(curve(P((x, -0.98), (1.12 * x, -1.4), (1.22 * x, -1.84)), 10), 5, LAPIS, 0.8)
    for y in (-1.12, -1.38, -1.64):
        for m in (-1, 1):
            sh.line(
                curve(P((0.17 * m, y - 0.03), (0.6 * m, y + 0.03), (1.05 * m, y)), 10),
                5,
                LAPIS,
                0.8,
            )
    sh.fill(P((-0.13, -0.8), (0.13, -0.8), (0.16, -1.86), (-0.16, -1.86)), RUST, 1, INK, 5)
    for k in range(4):
        sh.dot(P((0, -0.98 - 0.25 * k))[0], 8, GOLD, 1, 1, 0, INK, 3)
    sh.fill(
        loop(
            P((-1.22, -1.78), (0, -1.90), (1.22, -1.78), (1.26, -1.98), (0, -2.10), (-1.26, -1.98))
        ),
        LEAF,
        1,
        INK,
        6,
    )
    for m in (-1, 1):  # legs tucked under, slippers with a curl
        z = curve(P((1.75 * m, -2.02), (0.9 * m, -2.26), (-0.15 * m, -2.36)), 14)
        sh.tape(z, np.linspace(50, 34, 14), INK), sh.tape(z, np.linspace(38, 22, 14), RUST)
        toe = P((-0.15 * m, -2.32), (-0.55 * m, -2.30), (-0.62 * m, -2.02), (-0.44 * m, -2.10))
        sh.fill(loop(toe + P((-0.1 * m, -2.48)), 24), GOLD, 1, INK, 5)
    for m in (-1, 1):  # the arm that sows is on the side of the island in question
        k = throw if m == side else 0.0
        rest = 0.12 * np.sin(2.1 * t + m)
        z = curve(
            P(
                (0.98 * m, -1.12),
                ((1.45 + 0.2 * k) * m, -1.45 + 0.5 * k),
                ((1.35 + 0.95 * k) * m, -1.72 + rest + 0.8 * k),
            ),
            14,
        )
        sh.tape(z, np.linspace(48, 58, 14), INK), sh.tape(z, np.linspace(36, 46, 14), IVORY)
        sh.line([z[-1] - 0.18j * e, z[-1] + 0.18j * e], 9, LAPIS)
        sh.dot(z[-1] + 0.14 * m * e, 19, SKIN, 1, 1, 0, INK, 5)
    sh.fill(
        P((-0.30, -0.5), (0.30, -0.5), (0.34, -0.86), (0, -1.06), (-0.34, -0.86)), SKIN, 1, INK, 6
    )
    for m in (-1, 1):
        sh.fill(
            P((0.02 * m, -1.02), (0.36 * m, -0.68), (0.62 * m, -0.92), (0.30 * m, -1.20)),
            IVORY,
            1,
            INK,
            5,
        )
    # the head: broad, and a little too large, as with the dragons
    for m in (-1, 1):
        sh.fill(
            loop(P((0.80 * m, 0.22), (1.06 * m, 0.25), (1.02 * m, -0.16), (0.78 * m, -0.22)), 20),
            SKIN,
            1,
            INK,
            6,
        )
    skull = P(
        (0, 1.10),
        (0.62, 0.98),
        (0.88, 0.45),
        (0.86, -0.15),
        (0.66, -0.62),
        (0.28, -0.90),
        (-0.28, -0.90),
        (-0.66, -0.62),
        (-0.86, -0.15),
        (-0.88, 0.45),
        (-0.62, 0.98),
    )
    sh.fill(loop(skull, 70), SKIN, 1, INK, 7)
    for m in (-1, 1):
        sh.dot(P((0.58 * m, -0.24))[0], 0.15 * r, ROSE, 0.75)
    # his hair is a bank of the same curling cloud, parted at one side
    for ink in (True, False):
        for k, (x, y, w) in enumerate(HAIR):
            sh.dot(P((x, y))[0], w * r + (6 if ink else 0), INK if ink else GREY)
    for k, (x, y, w) in enumerate(HAIR):
        v = np.linspace(0, 5.6, 22)
        way = 1 if x > -0.3 else -1
        sh.line(
            P((x, y))[0] + e * w * 0.14 * v * np.exp(1j * way * (v + 0.3 * np.sin(2 * t + k))),
            4,
            INK,
            0.85,
        )
    gape = 0.10 + 0.55 * throw + 0.06 * (1 + np.sin(4 * t))
    mouth = P(
        (-0.44, -0.40),
        (0, -0.50),
        (0.44, -0.40),
        (0.34, -0.50 - 0.5 * gape),
        (0, -0.56 - 0.62 * gape),
        (-0.34, -0.50 - 0.5 * gape),
    )
    sh.fill(loop(mouth, 40), RUST * 0.7, 1, INK, 6)
    for k in range(5):  # as good as theirs, only not so sharp
        x = -0.27 + 0.135 * k
        y = -0.48 + 0.55 * (x * x)
        sh.fill(
            P((x - 0.06, y), (x + 0.06, y), (x + 0.055, y - 0.11), (x - 0.055, y - 0.11)),
            IVORY,
            1,
            INK,
            3,
        )
    for m in (-1, 1):
        sh.line(curve(P((0.50 * m, -0.24), (0.58 * m, -0.40), (0.50 * m, -0.56)), 8), 5, INK)
        o = P((0.36 * m, 0.20))[0]
        sh.dot(o, 0.245 * r, IVORY, 1, 1, 0, INK, 5)
        blink = t % 3.7 < 0.12
        if blink:
            sh.line([o - 0.2 * e, o + 0.2 * e], 6, INK)
        else:
            sh.dot(o + 0.10 * r * look, 0.115 * r, INK), sh.dot(
                o + 0.10 * r * look + 3 + 4j, 3.5, IVORY
            )
        sh.ring(o, 0.30 * r, 9, INK), sh.ring(o, 0.30 * r, 4, GOLD)
        sh.line(P((0.66 * m, 0.24), (0.88 * m, 0.28)), 6, INK)
        lift = 0.10 * throw
        z = curve(P((0.10 * m, 0.55 + lift), (0.36 * m, 0.66 + lift), (0.66 * m, 0.53 + lift)), 12)
        sh.tape(z, np.linspace(15, 7, 12), GREY * 0.55)
    sh.line(P((-0.06, 0.24), (0.06, 0.24)), 6, INK)
    nose = P(
        (-0.05, 0.20),
        (0.02, 0.02),
        (0.24, -0.12),
        (0.20, -0.27),
        (0, -0.30),
        (-0.20, -0.24),
        (-0.16, -0.05),
    )
    sh.fill(loop(nose, 34), SKIN * 0.95, 1, INK, 6)
    for x in (-0.07, 0.09):
        sh.dot(P((x, -0.20))[0], 4.5, INK)


def paint(sh, st, f, t):
    s = st.s
    for j in range(13):  # the swamp, scale upon scale
        y = 520 - 42 * j
        for i in range(-1, 14):
            q = (
                84 * i
                + 42 * (j % 2)
                + 7 * np.sin(1.3 * t + 0.9 * j)
                + 1j * (y + 5 * np.sin(1.7 * t + 0.7 * i + j))
            )
            shade = 0.86 + 0.07 * ((i * 7 + j * 3) % 4)
            z = q + 42 * np.exp(1j * np.linspace(np.pi, 0, 14))
            sh.fill(np.append(z, [q + 42 - 42j, q - 42 - 42j]), SWAMP * shade)
            sh.line(z, 4, INK, 0.75)
            sh.line(q + 27 * np.exp(1j * np.linspace(np.pi, 0, 12)), 3, LEAF, 0.55)
    drift = _path(t)
    rug = np.array([[st.Z(st.node[q, f]) for q in row] for row in s.rug])
    shadow = np.concatenate([rug[0], rug[-1][::-1]]) + drift
    sh.fill(oval(shadow.mean().real + 40 + 235j, 270, 46), INK, 0.28)
    grown = [[] for _ in ISLES]
    gape, full = np.zeros(3), np.zeros(3)
    flying = []
    for when, words, good, k in SEEDS:
        u = (t - when) / FALL
        start = 540 + 610j + _path(when) + (120 if k else -120)
        goal = (
            (ISLES[k][0] + 20j) if good else (JAWS[k] + 66j + (62 if JAWS[k].real < 540 else -62))
        )
        if 0 <= u < 1:
            q = start + (goal - start) * u + 1j * 260 * u * (1 - u)
            flying.append((q, words, 0.5 * np.sin(9 * t) if u < 0.85 else 0))
        if good and u >= 1:
            grown[k].append((words, t - when - FALL))
        if not good:
            gape[k] = max(gape[k], np.clip(u * 1.7, 0, 1) if u < 1 else np.exp(-9 * (u - 1)))
            if u >= 1:
                full[k] = max(full[k], np.exp(-0.7 * (t - when - FALL)))
    for k, (q, a, b) in enumerate(ISLES):
        z = q + (1 + 0.05 * np.sin(7 * np.linspace(0, 2 * np.pi, 70))) * (
            a * np.cos(np.linspace(0, 2 * np.pi, 70))
            + 1j * b * np.sin(np.linspace(0, 2 * np.pi, 70))
        )
        sh.fill(z - 14j, col("#a5682f"), 1, INK, 6)
        sh.fill(z, LEAF, 1, INK, 6)
        for v in range(9):
            o = q + 0.75 * a * np.cos(2.4 * v) + 1j * 0.62 * b * np.sin(2.4 * v)
            sh.line([o, o + 15j], 4, LEAF * 0.5), sh.dot(o + 18j, 7, (ROSE, IVORY, RUST)[v % 3])
        _tree(sh, q - 0.66 * a + 6j, 112, t), _tree(sh, q + 0.70 * a - 2j, 90, t)
        for words, age in grown[k]:
            _palace(sh, q - 4j, 60, t, age, words)
    order = np.argsort([-q.imag for q in JAWS])
    for k in order:
        _dragon(sh, JAWS[k], float(gape[k]), 1 if JAWS[k].real < 540 else -1, t + k, float(full[k]))
    for when, words, good, k in SEEDS:
        since = t - when - FALL
        if not good and 0 < since < 1.1:
            q = JAWS[k] + (0 if k == 1 else 0) + (150 + 30 * since) * 1j
            sh.text("GULP", q + 4 - 4j, 54, INK, 1, 0.12), sh.text("GULP", q, 54, GOLD, 1, 0.12)
            for v in range(3):
                sh.ring(q + (-40 + 40 * v) - 60j + 40j * since, 9 + 4 * v, 4, IVORY)
    # the carpet, and he on it
    g = rug + drift
    for i in range(NX - 1):
        for j in range(NY - 1):
            z = np.array([g[j, i], g[j, i + 1], g[j + 1, i + 1], g[j + 1, i]])
            rim = i in (0, NX - 2) or j in (0, NY - 2)
            sh.fill(z, LAPIS if rim else RUST, 1, LAPIS if rim else RUST, 3)
            m = z.mean()
            sh.fill(m + (np.roll(z, 1) + z - 2 * m) / 2 * 0.80, GOLD if rim else ROSE, 1, INK, 3)
            sh.fill(m + (np.roll(z, 1) + z - 2 * m) / 2 * 0.40, RUST if rim else LAPIS)
    ring = np.concatenate([g[0], g[1:, -1], g[-1][::-1][1:], g[1:-1, 0][::-1]])
    sh.line(np.append(ring, ring[0]), 13, INK), sh.line(np.append(ring, ring[0]), 6, GOLD)
    for col_, m in ((0, -1), (-1, 1)):
        edge = np.interp(
            np.linspace(0, NY - 1, 9), np.arange(NY), g[:, col_].real
        ) + 1j * np.interp(np.linspace(0, NY - 1, 9), np.arange(NY), g[:, col_].imag)
        for k, q in enumerate(edge):
            sh.line(
                curve(
                    [
                        q,
                        q + 17 * m + 3j * np.sin(5 * t + k),
                        q + (32 + 5j * np.sin(5 * t + k + 1)) * m,
                    ],
                    6,
                ),
                5,
                IVORY,
            )

    c = g[1:3, 3:6].mean() + 158j
    sh.dot(c + 30j, 176, INK), sh.dot(
        c + 30j, 169, GOLD * 1.05
    )  # a halo of flames, as in the books
    for k in range(18):
        d = np.exp(1j * (np.pi * k / 9 + 0.12 * np.sin(2 * t)))
        q = c + 30j + 172 * d
        sh.fill(
            loop(
                [q + 17j * d, q + (38 + 10 * np.sin(6 * t + 2 * k)) * d + 5j * d, q - 17j * d], 16
            ),
            GOLD,
            1,
            INK,
            4,
        )
    look = next((q - c for q, _, _ in flying), None)
    look = (
        look / (abs(look) + 60) if look is not None else 0.6 * np.exp(1j * (-0.9 + 0.5 * np.sin(t)))
    )
    throw = max((np.exp(-(((t - when - 0.05) / 0.22) ** 2)) for when, _, _, _ in SEEDS), default=0)
    side = next((1 if k else -1 for when, _, _, k in SEEDS if t < when + 0.6), 1)
    turn = _tilt(st, s.rug[2][4], f, 0.04) + 0.05 * np.sin(1.24 * t)
    _vafa(sh, c + 12j, 104, turn, t, look, float(throw), side)
    for q, words, a in flying:
        _seed(sh, q, words, a, t)
    _border(sh)
    for joints, up, _ in bobs(st, f):
        q = joints[-1]
        sh.line(joints, 6, INK)
        e = up * 34
        sh.dot(q, 62, IVORY, 0.22 + 0.05 * np.sin(9 * t))
        sh.fill(
            [
                q + e * p
                for p in (
                    0.9 + 0.3j,
                    0.5 + 0.9j,
                    -0.6 + 0.8j,
                    -1.1 + 0j,
                    -0.6 - 0.8j,
                    0.5 - 0.9j,
                    0.9 - 0.3j,
                )
            ],
            ROSE,
            1,
            INK,
            5,
        )
        for v in (-0.4, 0.4):
            sh.line([q + e * (0.6 + v * 1j), q + e * (-0.7 + v * 1j)], 4, GOLD)


def finish():
    k = (1 + 0.025 * noise(6, 0.8) + 0.02 * noise(7, 40)).astype(np.float32)[..., None]
    return lambda im: _byte(im.astype(np.float32) / 255 * k)
