"""Before the mobiles Calder had a circus: figures of wire and cork, which he set going on the floor of his Paris studio, with a whistle in his
mouth, before Miro and Mondrian. Here the circus has moved on to a mobile. Every bar hangs on the one above, rigid
rods all the way down, and each acrobat who lands on a leaf upsets the whole tree. One black wire, three colours and white paper.
"""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

WIRE, PAPER, RED = col("#17161a"), col("#f7f2e6"), col("#dd2a1f")
YELLOW, BLUE, SKIN = col("#f4bd1c"), col("#1f4fa8"), col("#f2c7a4")
HUES = (RED, YELLOW, BLUE, WIRE)


def motion(rng):
    s = Scene(g=8.0, d=0.01, half=5.4)
    top = s.node((0, 5.4), 0.1)
    s.drive[top] = _sway(rng, 0.05, 0.02, 0.4, 0.8)
    s.pendulum(top, 0.4, rng.uniform(0.5, 1.0), (0.1, 0.1), 0)
    q = s.node((0, 6.6), 0.1)
    s.edge(top, q, 20, "hide")
    s.seed = int(rng.integers(1 << 30))
    return s


def _tree(dice):
    """Hooks, bars and leaves: rods (i, j, length), weights, and what to draw."""
    z, m, rods, bars, leaves, strings = [540 + 1120j], [0.0], [], [], [], []

    def grow(depth):
        """The plan of a branch: a leaf, or a pair of branches; with its weight."""
        if depth and dice.random() < (1.0 if depth > 1 else 0.7):
            a, b = grow(depth - 1), grow(depth - 1)
            return (a, b, a[2] + b[2] + 1.8)
        return (None, None, 1.6)

    def bar(up, x, y, half, drop, plan):
        """A bar below node up, hooked where it is in balance, a little above its middle."""
        h = len(z)
        left = plan[1][2] / (plan[0][2] + plan[1][2])
        a, b = x - 2 * half * left, x + 2 * half * (1 - left)
        z.extend([x + 1j * y, a + 1j * (y - 26), b + 1j * (y - 26)])
        m.extend([0.6, 0.6, 0.6])
        rods.extend([(up, h), (h, h + 1), (h, h + 2), (h + 1, h + 2)])
        strings.append((up, h)), bars.append((h, h + 1, h + 2))
        for part, e in ((plan[0], h + 1), (plan[1], h + 2)):
            if part[0]:
                bar(e, z[e].real, z[e].imag - drop, half * 0.52, drop * 0.9, part)
            else:
                k = len(z)
                z.append(z[e] - 1j * dice.uniform(46, 90))
                m.append(1.0)
                rods.append((e, k)), strings.append((e, k)), leaves.append(k)

    bar(0, 540.0, 1030.0, 222.0, 100.0, grow(4))
    rods = np.array(rods)
    z = np.array(z)
    return z, np.array(m), rods, abs(z[rods[:, 0]] - z[rods[:, 1]]), bars, leaves, strings


def ground(st):
    T, dice = st.T, np.random.default_rng(st.s.seed)
    z, m, rods, long, st.bars, st.leaves, st.strings = _tree(dice)
    n = len(z)
    i, j = rods.T
    w = np.where(m > 0, 1 / np.maximum(m, 1e-9), 0)
    share = np.bincount(i, minlength=n) + np.bincount(j, minlength=n)
    old = z - (dice.normal(0, 2.2, n) + 0.0j) * (m > 0)
    st.z = np.zeros((T, n), complex)
    # those who jump: when, from which side, for which leaf
    L = np.array(st.leaves)
    st.size = dice.uniform(22, 32, len(L))
    st.hue = dice.permutation(len(L)) % 4
    st.jump = []
    when = 1.2
    while when < 13.4:
        st.jump.append([when, 1.05, int(dice.integers(0, len(L))), len(st.jump) % 2])
        when += dice.uniform(0.55, 1.0)
    sub, h = 6, 1 / 144
    for f in range(T):
        t = f / 24
        st.z[f] = z
        for a, long_, k, _ in st.jump:
            if a + long_ <= t < a + long_ + 1 / 24 - 1e-9:
                old[L[k]] = old[L[k]] - (dice.uniform(-2.2, 2.2) - 3.2j)
        for _ in range(sub):
            new = z + (z - old) * 0.9994 - 640j * h * h * (m > 0)
            old = z
            z = new
            for _ in range(26):
                e = z[j] - z[i]
                d = np.maximum(abs(e), 1e-6)
                c = e / d * (d - long) / np.maximum(w[i] + w[j], 1e-9)
                fix = np.zeros(n, complex)
                np.add.at(fix, i, c * w[i])
                np.add.at(fix, j, -c * w[j])
                z = z + 1.7 * fix / share
    t = np.arange(T)[:, None] / 24
    st.kind = dice.permutation(len(L)) % 5
    hang = st.z[:, L] - 1j * st.size
    st.man = dangle(
        hang, dice.uniform(-0.8, 0.8, (2, len(L))), (34, 42), 0.0, g=9.0, drag=0.04, px=55
    )
    root = np.linspace(-78, 78, 15) + 0j
    st.hair = dangle(
        np.repeat(root[None], T, 0),
        np.pi - np.linspace(-1.2, 1.2, 15) + dice.normal(0, 0.3, (2, 15)),
        (24, 20),
        0.0,
        g=-5.0,
        drag=0.2,
        px=50,
        extra=6 * np.sin(3 * t + np.arange(15)),
    )
    sh = Sheet(_byte(np.ones((W, W, 3)) * PAPER))
    sh.fill(oval(540 + 40j, 500, 128), YELLOW), sh.line(
        oval(540 + 40j, 500, 128, 0, True), 5, WIRE
    )  # the ring
    for k in range(26):
        a = np.pi * k / 25
        q = 540 + 40j + 500 * np.cos(a) + 128j * np.sin(a)
        sh.line([q, q + 24j], 4, WIRE)
    a = np.linspace(0, np.pi, 60)
    sh.line(540 + 64j + 500 * np.cos(a) + 128j * np.sin(a), 9, RED)
    return sh.image


def _bent(sh, z, w=5.0, c=WIRE):
    sh.line(z, w, c), sh.line(np.asarray(z) + 1.3j, w * 0.25, PAPER, 0.5)


def _head(sh, q, r, w):
    """A face in one piece of wire: round, with the nose in the same line."""
    a = np.linspace(-0.4, 5.6, 26)
    _bent(sh, q + r * np.exp(1j * a), 4)
    _bent(
        sh,
        [q + w * r * 1.0 + 0.3j * r, q + w * r * 1.5 - 0.1j * r, q + w * r * 0.95 - 0.25j * r],
        3.5,
    )
    sh.dot(q + 0.35 * w * r + 0.2j * r, 2.4, WIRE), sh.line(
        curve(
            [q - 0.1 * r - 0.4j * r, q + 0.3 * w * r - 0.55j * r, q + 0.7 * w * r - 0.35j * r], 6
        ),
        2.5,
        RED,
    )


class _Bigger:
    """Draws the little figures larger, round a point that stays."""

    def __init__(self, sh, o, s=1.5):
        self.sh, self.o, self.s = sh, o, s

    def line(self, z, *a, **k):
        self.sh.line(self.o + self.s * (np.asarray(z) - self.o), *a, **k)

    def dot(self, q, r, *a, **k):
        self.sh.dot(self.o + self.s * (q - self.o), self.s * r, *a, **k)


def _performer(sh, st, f, t, k):
    """Everyone hangs from a leaf in a different way."""
    a, b, c = st.man[:, f, k]
    sh, a = _Bigger(sh, b), b + (a - b) / 1.5
    kind = st.kind[k]
    d = (c - b) / max(abs(c - b), 1e-6)
    n = 1j * d
    if kind == 4:  # a fish of wire, with a bit of glass in it
        _bent(sh, [a, b], 3)
        z = loop(
            [b, b + 16 * d + 15 * n, b + 46 * d + 4 * n, b + 46 * d - 4 * n, b + 16 * d - 15 * n],
            26,
        )
        sh.line(np.append(z, z[0]), 4, WIRE), _bent(
            sh, [b + 46 * d, b + 60 * d + 11 * n, b + 60 * d - 11 * n, b + 46 * d], 4
        ), sh.dot(b + 15 * d, 6, HUES[st.hue[k] - 1])
        return
    swing = 9 * np.sin(5 * t + k)
    if kind in (0, 1):  # by the hands, or by the knees
        s = 1 if kind == 0 else -1
        _bent(sh, curve([a - 7, b - 8 * n, b + 12 * d], 10), 4), _bent(
            sh, curve([a + 7, b + 8 * n, b + 12 * d], 10), 4
        )
        z = b + 12 * d
        _bent(sh, curve([z, z + 18 * d + 4 * n, z + 34 * d], 10), 6, HUES[(st.hue[k] + 1) % 3])
        e = z + 34 * d
        for m in (-1, 1):
            _bent(
                sh,
                curve(
                    [e, e + 14 * d + m * (9 + swing) * n, e + 31 * d + m * (5 + 0.6 * swing) * n],
                    10,
                ),
                4,
            )
        _head(sh, (b + 2 * d) if s > 0 else (e + 30 * d), 9.5, 1)
    elif kind == 2:  # on a trapeze
        _bent(sh, [a, b - 15 * n], 3), _bent(sh, [a, b + 15 * n], 3), _bent(
            sh, [b - 19 * n, b + 19 * n], 5, RED
        )
        _bent(sh, curve([b, b - 15 * d + 3 * n, b - 27 * d], 8), 6, BLUE), _head(
            sh, b - 37 * d, 9, -1
        )
        for m in (-1, 1):
            _bent(
                sh,
                curve(
                    [b + 4 * m * n, b + 16 * d + (12 + swing) * m * n, b + 31 * d + 5 * m * n], 8
                ),
                4,
            )
    else:  # a monkey by its tail
        _bent(sh, curve([a, a + 0.5 * (b - a) + 8 * n, b], 12), 4)
        _bent(sh, oval(b + 15 * d, 15, 10, np.angle(d), True), 4), _head(sh, b + 36 * d, 9, 1)
        for m in (-1, 1):
            _bent(
                sh,
                curve([b + 22 * d, b + 30 * d + m * 17 * n, b + (44 + swing) * d + m * 21 * n], 8),
                4,
            )


def _jumper(sh, st, f, t, i):
    a, long, k, side = st.jump[i]
    u = (t - a) / long
    if not 0 <= u <= 1:
        return
    g = st.leaves[k]
    p = (170 if side else 910) + 150j
    q = st.z[min(int((a + long) * 24), st.T - 1), g]
    z = p + (q - p) * u + 4j * 130 * u * (1 - u)
    d = 1j * np.exp((-1 if side else 1) * 2j * np.pi * u * 1.5)
    sh = _Bigger(sh, z, 1.35)
    _bent(sh, curve([z - 16 * d, z, z + 16 * d], 6), 7, HUES[i % 3]), _head(
        sh, z + 27 * d, 9.5, 1 if side else -1
    )
    for m in (-1, 1):
        _bent(
            sh, curve([z + 13 * d, z + 22 * d + 15j * m * d, z + 40 * d + 13j * m * d], 8), 4
        ), _bent(sh, curve([z - 16 * d, z - 28 * d + 10j * m * d, z - 42 * d + 5j * m * d], 8), 4)


def _calder(sh, st, f, t):
    """A big heavy man: thick white hair, small eyes, a jowly square face, a red flannel shirt; pliers and a whistle."""
    q = 540 + 196j + 3j * np.sin(1.8 * t)
    P = lambda *v: np.array([q + x + 1j * y for x, y in v])
    shirt = loop(
        P((-250, -230), (-226, -110), (-104, -66), (104, -66), (226, -110), (250, -230)), 50
    )
    sh.fill(shirt, RED), sh.line(np.append(shirt, shirt[0]), 7, WIRE)
    for i in range(-5, 6):
        sh.line(
            curve(P((21 * i, -72 - 0.7 * abs(i)), (34 * i, -150), (42 * i, -230)), 8), 5, WIRE, 0.8
        )
    for i in range(3):
        y = -112 - 44 * i
        sh.line(
            curve(P((-212 - 12 * i, y - 8), (0, y - 16), (212 + 12 * i, y - 8)), 14), 5, WIRE, 0.8
        )
    sh.fill(P((-36, -64), (36, -64), (0, -124)), SKIN), sh.fill(
        P((-34, -62), (-74, -72), (-44, -122), (0, -124)), PAPER, 1, WIRE, 5
    ), sh.fill(P((34, -62), (74, -72), (44, -122), (0, -124)), PAPER, 1, WIRE, 5)
    c = q + 26j
    H = lambda *v: np.array([c + x + 1j * y for x, y in v])
    for s in (-1, 1):
        z = loop(H((84 * s, 14), (104 * s, 24), (100 * s, -22), (82 * s, -30)), 20)
        sh.fill(z, SKIN, 1, WIRE, 5)
    sh.fill(
        loop(
            H(
                (-84, 52),
                (-88, -26),
                (-70, -76),
                (-30, -98),
                (30, -98),
                (70, -76),
                (88, -26),
                (84, 52),
                (44, 82),
                (-44, 82),
            ),
            70,
        ),
        SKIN,
        1,
        WIRE,
        7,
    )
    for k in range(15):
        z = curve(st.hair[:, f, k] + c + 70j + 24j * np.sqrt(1 - ((k - 7) / 7.6) ** 2), 12)
        sh.tape(z, np.linspace(40, 10, 12), WIRE), sh.tape(z, np.linspace(30, 4, 12), PAPER)
    look = st.z[f, st.leaves[st.jump[min(int(t / 0.85), len(st.jump) - 1)][2]]] - c
    look = look / abs(look)
    blow = max(
        [1 - (t - j[0] + 0.2) / 0.5 for j in st.jump if 0 <= t - j[0] + 0.2 < 0.5], default=0
    )
    for s in (-1, 1):
        e = c + 33 * s + 17j
        sh.fill(oval(e, 14, 9), PAPER, 1, WIRE, 4), sh.dot(
            e + 6 * look.real + 4j * look.imag, 5.5, WIRE
        )
        sh.tape(
            curve([e - 23 + 19j, e + 28j + 5j * blow, e + 23 + 18j], 10),
            13 * np.sin(np.linspace(0.6, 2.6, 10)),
            WIRE,
        ), sh.tape(
            curve([e - 19 + 20j, e + 28j + 5j * blow, e + 19 + 19j], 10),
            8 * np.sin(np.linspace(0.6, 2.6, 10)),
            PAPER,
        )
        sh.line(curve([e - 14 - 15j, e - 20j, e + 14 - 14j], 8), 3, WIRE)
        sh.fill(oval(c + 56 * s - 34j, 17 + 9 * blow, 14 + 7 * blow), RED, 0.28)
        sh.line(curve(H((27 * s, -18), (48 * s, -46), (38 * s, -72)), 10), 4, WIRE)
    sh.line(curve(H((-6, 14), (-21, -20), (-8, -30), (10, -29), (21, -19)), 18), 5.5, WIRE)
    sh.line([c - 54j, c - 24 - 62j], 13, WIRE), sh.line([c - 54j, c - 24 - 62j], 7, YELLOW), sh.dot(
        c - 28 - 62j, 9, YELLOW, 1, 1, 0, WIRE, 4
    )
    for i in range(3) if blow > 0 else ():
        d = np.exp(1j * (3.3 + 0.35 * (i - 1)))
        sh.line([c - 28 - 62j + 18 * d, c - 28 - 62j + (18 + 30 * blow) * d], 4, WIRE)
    for s in (-1, 1):  # his hands work the springboards
        push = 20 * max(
            [1 - (t - j[0]) / 0.25 for j in st.jump if 0 <= t - j[0] < 0.25 and (j[3] == (s < 0))],
            default=0,
        )
        h = 540 + 318 * s + 1j * (112 - push)
        z = curve([q + 206 * s - 130j, q + 262 * s - 160j, h], 12)
        sh.line(z, 66, WIRE), sh.line(z, 54, RED), sh.line(z[-3:], 50, PAPER), sh.dot(
            h + 12 * s, 29, SKIN, 1, 0.8, 0, WIRE, 5
        )
        for i in range(3):
            sh.line(
                [h + s * 24 + (8 - 11 * i) * 1j, h + s * 40 + (4 - 10 * i) * 1j], 13, WIRE
            ), sh.line([h + s * 24 + (8 - 11 * i) * 1j, h + s * 40 + (4 - 10 * i) * 1j], 7, SKIN)
        a = 540 + 340 * s + 100j
        sh.line([a - push * 1j, a + 62 * s + 1j * (112 - 100 + push)], 11, WIRE), sh.fill(
            [a + 26 * s - 34j, a + 14 * s - 60j, a + 40 * s - 60j], BLUE, 1, WIRE, 4
        )


def paint(sh, st, f, t):
    z = st.z[f]
    for a, b in st.strings:
        sh.line([z[a], z[b]], 2.6, WIRE)
    for h, a, b in st.bars:
        n = 1j * (z[b] - z[a]) / abs(z[b] - z[a])
        up = z[h] - 0.5 * (z[a] + z[b])
        _bent(
            sh,
            curve(
                [
                    z[a],
                    z[a] + 0.4 * (z[h] - z[a]) + 0.10 * up,
                    z[h],
                    z[b] + 0.4 * (z[h] - z[b]) + 0.10 * up,
                    z[b],
                ],
                24,
            ),
            6,
        )
        for e in (z[a], z[b], z[h]):
            sh.ring(e + 3 * n, 5, 3, WIRE)
    for k, g in enumerate(st.leaves):
        a = np.angle(st.man[1, f, k] - st.man[0, f, k]) + np.pi / 2
        r = st.size[k]
        q = z[g] - 0.5j * r
        sh.fill(
            loop(
                [
                    q + r * p * np.exp(0.7j * a)
                    for p in (
                        -1.25 - 0.1j,
                        -0.5 + 0.62j,
                        0.7 + 0.5j,
                        1.3 + 0.0j,
                        0.5 - 0.6j,
                        -0.6 - 0.5j,
                    )
                ],
                30,
            ),
            HUES[st.hue[k]],
            1,
            WIRE,
            4,
        )
        _performer(sh, st, f, t, k)
    _calder(sh, st, f, t)
    for i in range(len(st.jump)):
        _jumper(sh, st, f, t, i)


def finish():
    n = (1 + 0.02 * noise(8, 0.9) + 0.012 * noise(9, 30)).astype(np.float32)[..., None]
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * n, 0, 1))
