"""What Belinsky, Khalatnikov and Lifshitz found at the beginning of the world: the universe does not shrink evenly but in turns, long one way and
flat the other, and then the axes change places, without end and without any order. Near the beginning it is a ball on a
billiard table with three round walls, and that billiard is played here. In the box, painted as at Petrykivka, hang a hundred flowers
and birds, double pendulums that feel every blow; he sits in the middle, and is not in the least surprised.
"""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

WHITE, BLACK, RED, DEEP = col("#fbf8ef"), col("#141214"), col("#d3202b"), col("#8f1420")
GREEN, LEAF, YELLOW, ORANGE = col("#1f7a3c"), col("#6bb043"), col("#f6c51f"), col("#ef7d1a")
BLUE, SKY, PINK, SKIN = col("#23479b"), col("#5fa3dc"), col("#ee6f8f"), col("#f3c8a0")
HALF = 440.0
N = 108


def motion(rng):
    s = Scene(g=8.0, d=0.01, half=5.4)
    top = s.node((0, 5.4), 0.1)
    s.drive[top] = _sway(rng, 0.05, 0.02, 0.4, 0.8)
    s.pendulum(top, 0.4, rng.uniform(0.5, 1.0), (0.1, 0.1), 0)
    q = s.node((0, 6.6), 0.1)
    s.edge(top, q, 20, "hide")
    s.seed = int(rng.integers(1 << 30))
    return s


def _billiard(T, dice):
    """A point between three round walls; its place says how long each axis is."""
    walls = 2.35 * np.exp(1j * (np.pi / 3 + 2 * np.pi / 3 * np.arange(3)))
    p, v = 0.1 + 0.05j, 1.15 * np.exp(1j * dice.uniform(0, 6.28))
    out, blow = np.zeros(T, complex), np.zeros(T)
    for f in range(T):
        out[f] = p
        for _ in range(20):
            p = p + v / 480
            d = p - walls
            k = int(np.argmin(abs(d)))
            n = d[k] / abs(d[k])
            if abs(d[k]) < 1.72 and (v * np.conj(n)).real < 0:
                v = v - 2 * (v * np.conj(n)).real * n
                blow[f] = 1
        if abs(p) > 1.0 and (v * np.conj(p)).real > 0:  # the corners are too deep for a short film
            v = -v * np.exp(1j * dice.uniform(-0.5, 0.5))
            blow[f] = 1
    return out, blow


class Box:
    """Draws on the sheet, after the universe has been at the coordinates."""

    def __init__(self, sh, kx, ky):
        self.sh, self.kx, self.ky = sh, kx, ky
        self.s = np.sqrt(kx * ky)

    def at(self, z):
        z = np.asarray(z, complex)
        return 540 + 540j + self.kx * z.real + 1j * self.ky * z.imag

    def fill(self, z, c, a=1.0, edge=None, width=0):
        (
            self.sh.fill(self.at(z), c, a, edge, width * self.s)
            if edge is not None
            else self.sh.fill(self.at(z), c, a)
        )

    def line(self, z, w, c, a=1.0):
        self.sh.line(self.at(z), max(w * self.s, 1.0), c, a)

    def tape(self, z, w, c, a=1.0):
        z, w = np.asarray(z, complex), np.asarray(w, float)
        n = 1j * np.gradient(z)
        n = n / np.maximum(abs(n), 1e-9)
        self.fill(np.concatenate([z + 0.5 * w * n, (z - 0.5 * w * n)[::-1]]), c, a)

    def dot(self, z, r, c, a=1.0):
        self.fill(z + r * np.exp(2j * np.pi * np.arange(14) / 14), c, a)


def ground(st):
    T, dice = st.T, np.random.default_rng(st.s.seed)
    p, st.blow = _billiard(T, dice)
    a = np.array([(p * np.conj(np.exp(2j * np.pi * k / 3 + 0.5236j))).real for k in range(3)])
    st.kx, st.ky = 0.93 * np.exp(0.50 * a[0]), 0.93 * np.exp(0.50 * a[1])
    st.kx, st.ky = np.minimum(st.kx, 1.16), np.minimum(st.ky, 1.16)
    st.deep = a[2]
    ax, ay = (np.gradient(np.gradient(k)) * 576 for k in (st.kx, st.ky))
    n = N // 3
    side = np.concatenate(
        [
            np.linspace(-410, 410, n) + 1j * HALF,
            -HALF + 1j * np.linspace(-400, 400, n // 2),
            HALF + 1j * np.linspace(-400, 400, n - n // 2),
            np.linspace(-410, 410, n) - 1j * HALF,
        ]
    )
    st.root = side
    st.out = np.concatenate(
        [np.full(n, 0), np.full(n // 2, 1), np.full(n - n // 2, 2), np.full(n, 3)]
    )
    # gravity in each wall's garden points away from the wall
    st.vine = np.zeros((3, T, N), complex)
    for s, r in enumerate((1, 1j, -1j, -1)):
        w = np.where(st.out == s)[0]
        long = dice.uniform(0.75, 1.25)
        b = np.stack([dice.uniform(-1.6, 1.6, len(w)), dice.uniform(-2.2, 2.2, len(w))])
        push = (ax if s in (0, 3) else ay)[:, None] * 1.3 * np.sign(
            np.sin(np.arange(len(w)) + 1)
        ) + 5 * np.sin(2.1 * np.arange(T)[:, None] / 24 + w)
        z = dangle(
            np.zeros((T, len(w)), complex),
            b,
            (88 * long, 74 * long),
            dice.uniform(-3, 3, b.shape),
            g=7.0,
            drag=0.03,
            px=120,
            extra=np.clip(push, -60, 60),
        )
        st.vine[:, :, w] = side[w] + r * z
    st.kind = dice.permutation(N)
    im = np.ones((W, W, 3)) * BLACK
    sh = Sheet(_byte(im))
    for _ in range(420):  # outside there is nothing yet, only a scatter of seed
        q = dice.uniform(0, W) + 1j * dice.uniform(0, W)
        sh.dot(
            q,
            dice.uniform(1.5, 4),
            (YELLOW, RED, SKY, LEAF)[int(dice.integers(4))],
            dice.uniform(0.3, 0.9),
        )
    return sh.image


def _comma(b, z, d, long, w, c, tip=None):
    """The first thing they teach: a seed, pressed and drawn out."""
    x = np.linspace(0, 1, 11)
    p = z + d * long * x * np.exp(0.35j * x)
    b.tape(p, w * np.sqrt(x + 0.02) * (1 - x) ** 0.6 * 1.9, c)
    if tip is not None:
        b.tape(p[2:9] + 0.12j * w * d, 0.4 * w * np.sin(np.linspace(0.3, 2.9, 7)), tip)


def _flower(b, z, d, r, kind, t):
    a, c = (
        (RED, ORANGE),
        (BLUE, SKY),
        (YELLOW, WHITE),
        (PINK, WHITE),
        (ORANGE, YELLOW),
        (DEEP, PINK),
    )[kind % 6]
    n = (9, 7, 12, 8)[kind % 4]
    for i in range(n):
        e = d * np.exp(2j * np.pi * i / n + 0.2j * np.sin(2 * t + kind))
        _comma(b, z + 0.16 * r * e, e, r, 0.46 * r, a, c)
    b.dot(z, 0.30 * r, YELLOW if a is not YELLOW else RED), b.dot(z, 0.16 * r, GREEN)
    for i in range(7):
        b.dot(z + 0.42 * r * d * np.exp(2j * np.pi * i / 7), 0.055 * r, WHITE)


def _bird(b, z, d, r, kind, t):
    f = 0.5 * np.sin(8 * t + kind)
    for i in range(6):
        _comma(
            b,
            z - 0.4 * r * d,
            -d * np.exp(1j * (0.24 * (i - 2.5) + 0.2 * f)),
            1.7 * r,
            0.30 * r,
            (RED, BLUE, GREEN, ORANGE, YELLOW, PINK)[(i + kind) % 6],
            WHITE,
        )
    b.fill(
        loop([z - 0.7 * r * d, z + 0.5j * r * d, z + 0.75 * r * d, z - 0.42j * r * d], 24),
        (RED, BLUE)[kind % 2],
    )
    for i in range(4):
        _comma(
            b,
            z + 0.1 * r * d,
            -d * np.exp(1j * (-0.5 + 0.28 * i + f)),
            0.95 * r,
            0.26 * r,
            (YELLOW, SKY, ORANGE, WHITE)[i],
        )
    h = z + 0.85 * r * d + 0.25j * r * d
    b.dot(h, 0.32 * r, (RED, BLUE)[kind % 2]), b.dot(h + 0.05j * r * d, 0.12 * r, WHITE), b.dot(
        h + 0.05j * r * d, 0.06 * r, BLACK
    )
    b.fill(
        [h + 0.26 * r * d + 0.1j * r * d, h + 0.66 * r * d, h + 0.26 * r * d - 0.1j * r * d], YELLOW
    )
    for i in (-1, 0, 1):
        _comma(b, h + 0.24j * r * d, 1j * d * np.exp(0.4j * i), 0.4 * r, 0.14 * r, ORANGE)


def _him(b, t, look):
    q = -10j
    P = lambda *v: np.array([q + x + 1j * y for x, y in v])
    b.fill(
        loop(P((-170, -190), (-150, -96), (-60, -62), (60, -62), (150, -96), (170, -190)), 50),
        BLUE * 0.45,
    )
    for m in (-1, 1):  # even the suit is in flower
        for i in range(5):
            _comma(
                b,
                q + 64 * m - (92 + 18 * i) * 1j,
                np.exp(1j * (np.pi / 2 - m * (1.1 - 0.12 * i))),
                62,
                17,
                (SKY, LEAF)[i % 2],
            )
    b.fill(P((-34, -60), (34, -60), (0, -170)), WHITE), b.fill(
        P((-9, -68), (9, -68), (13, -150), (0, -172), (-13, -150)), RED
    )
    for i in range(4):
        b.dot(q - (84 + 21 * i) * 1j, 4, YELLOW)
    for m in (-1, 1):
        b.fill(oval(q + 86 * m + 14j, 15, 26), SKIN * 0.94)
        for i in range(6):  # what hair there is grows at the sides
            _comma(
                b,
                q + (74 + 1.0 * i) * m + (24 + 9 * i) * 1j,
                np.exp(1j * (np.pi / 2 + m * (-0.15 + 0.11 * i))),
                34,
                17,
                BLACK,
            )
    b.fill(
        loop(
            P(
                (-80, 60),
                (-80, -4),
                (-60, -52),
                (0, -80),
                (60, -52),
                (80, -4),
                (80, 60),
                (52, 128),
                (0, 148),
                (-52, 128),
            ),
            70,
        ),
        SKIN,
    )
    for m in (-1, 1):
        b.dot(q + 48 * m - 14j, 17, PINK, 0.45)
        w = curve(P((10 * m, 40), (36 * m, 53), (66 * m, 36)), 14)
        b.tape(w, 15 * np.sin(np.linspace(0.5, 2.9, 14)) + 3, BLACK)
        z = q + 37 * m + 22j
        b.fill(oval(z, 19, 11), WHITE), b.dot(z + 6 * look, 8.5, BLACK), b.dot(
            z + 6 * look + 2 + 3j, 2.6, WHITE
        )
        b.line(curve([z - 20 + 1j, z - 4 + 12j, z + 20 + 1j], 10), 4, BLACK), b.line(
            curve([z - 15 - 12j, z - 17j, z + 15 - 12j], 8), 3, SKIN * 0.66
        )
        b.line(curve(P((25 * m, -10), (42 * m, -28), (38 * m, -46)), 10), 4, SKIN * 0.66)
    b.tape(curve(P((-2, 30), (9, 4), (18, -10), (0, -16)), 14), np.linspace(3, 7, 14), SKIN * 0.66)
    b.tape(
        curve(P((-30, -38), (0, -34), (32, -36)), 12),
        9 * np.sin(np.linspace(0.3, 2.9, 12)) + 1,
        RED,
    )
    for y, w in ((84, 40), (98, 32)):
        b.line(curve(P((-w, y), (0, y + 5), (w, y)), 10), 2.6, SKIN * 0.72)
    b.tape(
        curve(P((-34, 128), (-10, 137), (16, 137)), 10),
        6 * np.sin(np.linspace(0.2, 2.9, 10)),
        WHITE,
        0.7,
    )
    # a book, in which he goes on writing
    b.fill(
        P((-120, -196), (0, -176), (120, -196), (120, -250), (0, -230), (-120, -250)),
        WHITE,
        1,
        BLACK,
        4,
    ), b.line(P((0, -176), (0, -230)), 4, BLACK)
    for i in range(3):
        b.line(P((-104, -204 - 13 * i), (-14, -190 - 13 * i)), 2.4, BLUE), b.line(
            P((104, -204 - 13 * i), (14, -190 - 13 * i)), 2.4, BLUE
        )
    h = q + 50 + 34 * np.sin(4 * t) - (196 + 4 * np.sin(23 * t)) * 1j
    b.line([h, h + 22 + 34j], 7, RED), b.dot(h + 14 + 16j, 14, SKIN)


def paint(sh, st, f, t):
    b = Box(sh, st.kx[f], st.ky[f])
    H = HALF + 22
    b.fill(H * np.array([-1 - 1j, 1 - 1j, 1 + 1j, -1 + 1j]), RED), b.fill(
        (H - 12) * np.array([-1 - 1j, 1 - 1j, 1 + 1j, -1 + 1j]), YELLOW
    )
    b.fill((H - 17) * np.array([-1 - 1j, 1 - 1j, 1 + 1j, -1 + 1j]), WHITE)
    for r in range(4):  # a wreath behind him
        for i in range(12):
            a = np.exp(2j * np.pi * (i / 12 + r / 48) + 0.12j * t * (-1) ** r)
            _comma(
                b,
                (205 + 14 * r) * a,
                a * np.exp(1j * (0.9 - 0.6 * r)),
                62,
                22,
                (GREEN, LEAF, GREEN, YELLOW)[r],
            )
    for k in range(N):
        z = curve(st.vine[:, f, k], 14)
        b.tape(z, np.linspace(9, 4, 14), GREEN)
        for i, s in ((4, 1), (8, -1), (11, 1)):
            d = z[i + 1] - z[i]
            d = d / max(abs(d), 1e-6)
            _comma(b, z[i], d * np.exp(1.0j * s), 36, 14, LEAF if i % 2 else GREEN)
        d = z[-1] - z[-3]
        d = d / max(abs(d), 1e-6)
        kind = int(st.kind[k])
        if kind % 6 == 0:
            _bird(b, z[-1] + 10 * d, d if abs(d.real) > 0.2 else 1.0, 34, kind // 6, t)
        else:
            _flower(b, z[-1] + 8 * d, d, 30 + 5 * (kind % 5), kind, t)
    look = st.vine[2, f, int(np.argmin(abs(st.vine[2, f] - 60j)))] - 12j
    _him(b, t, look / abs(look))


def finish():
    n = (1 + 0.03 * noise(8, 0.9) + 0.02 * noise(9, 5)).astype(np.float32)[..., None]
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * n, 0, 1))
