"""When he wanted a rest he set spiders to fight, they say, and laughed aloud. Two gentlemen in ruffs fence for
one fly; but there is a single web under everybody, and who shakes the other shakes himself. They
see the point, and write it down: God, or Nature. A Dutch flower piece, dark behind."""

import numpy as np

from artists import Flat, Sheet, loop, noise, oval, _COLS, _ROWS, _byte
from painting import W, col, curve
from portraits import portrait
from scenes.base import Scene
from scenes.techniques import _home
from thinkers import _tilt

NIGHT, SILK, LEAF, MOSS = col("#15120f"), col("#efe9d6"), col("#3f6b45"), col("#24402f")
RED, CREAM, PINK, GOLD = col("#c23a2c"), col("#f8ecd0"), col("#eb9c98"), col("#e9ad3a")
BLUE, PLUM, ORANGE = col("#4d78b0"), col("#5c2c4c"), col("#e5732c")
HUB, SPOKES, RINGS, R = 540 + 640j, 14, 8, 372.0
LAND, MEET, FIGHT, BEE, WRITE = 1.5, 3.2, 4.4, 8.6, 10.8


def motion(rng):
    s, k = Scene(g=0.5, d=0.010, half=5.4), rng.uniform(0.9, 1.1)
    s.web = []
    hub = s.node(((HUB.real - 540) / 100, (HUB.imag - 540) / 100), 0.1, 0.12)
    s.hub = hub
    turn = rng.uniform(0, 2 * np.pi)
    for j in range(1, RINGS + 1):
        row = []
        for i in range(SPOKES):
            a = 2 * np.pi * (i + 0.5) / SPOKES
            r = R * (j / RINGS) * (1 + 0.05 * np.sin(5 * a) * j / RINGS) / 100
            q = s.node(s.pts[hub] + r * np.array([np.cos(a), np.sin(a)]), 0.1, 0.05 + 0.012 * j)
            if j == RINGS:  # tied to the stems, which sway
                s.drive[q] = (
                    (0.07, 0.07),
                    (rng.uniform(0.2, 0.5), rng.uniform(0.2, 0.5)),
                    rng.uniform(0, 6, 2),
                )
            else:
                u = 0.9 * np.cos(2 * a + turn) * np.sin(np.pi * j / RINGS)
                s.vel[q] = (u * np.cos(a) + rng.normal(0, 0.2), u * np.sin(a) + rng.normal(0, 0.2))
            s.edge(s.web[-1][i] if s.web else hub, q, 30 * k, "loop")
            if i:
                s.edge(row[-1], q, 13 * k, "loop")
            row.append(q)
        s.edge(row[-1], row[0], 13 * k, "loop")
        s.web.append(row)
    s.hero = s.node((-0.1, -3.55), 0.3, 1.2)
    _home(s, s.hero, 12)
    s.vel[s.hero] = (rng.uniform(0.8, 1.1) * rng.choice((-1, 1)), 0.5)
    for x, y in ((-4.7, 5.5), (4.75, 5.5)):  # cherries
        top = s.node((x, y), 0.1)
        s.drive[top] = ((0.08, 0.03), (0.45, 0.6), (0, x))
        s.pendulum(top, 0.62, rng.uniform(0.6, 1.0) * rng.choice((-1, 1)), (0.17, 0.24), 0)
    return s


def ground(st):
    z = np.hypot(_COLS - 540, W - _ROWS - 640) / 760
    v = np.clip(1 - z, 0, 1)[..., None]
    v = np.floor(v * 7) / 7  # flat steps of light
    im = NIGHT + (col("#4a3a22") - NIGHT) * v * 0.95
    sh = Sheet(_byte(im))
    sh.fill([0, W, W + 66j, 66j], col("#5a4632"))
    sh.fill([66j, W + 66j, W + 76j, 76j], col("#8a6d49"))
    return sh.image


def _petals(sh, q, r, c, n, rows, turn, edge=None):
    """A full flower, from the outer petals in."""
    c = np.asarray(c)
    for k in range(rows):
        s = 1 - k / rows
        tone = c * (0.80 + 0.20 * (1 - s)) + (CREAM - c) * 0.45 * (1 - s)
        for i in range(n - k):
            a = turn + 2 * np.pi * i / (n - k) + 0.5 * k
            p = q + 0.52 * r * s * np.exp(1j * a)
            sh.fill(oval(p, 0.52 * r * s, 0.40 * r * s, a), tone, 1, tone * 0.6, 2.5)


def _tulip(sh, q, r, a, c, open_=0.0):
    """Striped, of the kind people lost houses over."""
    e = np.exp(1j * a)
    X = lambda x, y: q + r * e * (x + 1j * y)
    for x, w in ((-0.42 - 0.2 * open_, 0.40), (0.42 + 0.2 * open_, 0.40), (0.0, 0.5)):
        z = loop([X(0.3 * x, -0.7), X(x - w, 0.0), X(x * 1.25, 1.0), X(x + w, 0.0)], 36)
        sh.fill(z, CREAM if x == 0 else CREAM * 0.86, 1, c * 0.55, 3)
        for k in (-0.55, -0.15, 0.25, 0.6):  # the flames
            tip = X(x * 1.18 + 0.32 * k * w, 0.82 - 0.35 * abs(k))
            root = X(0.4 * x + 0.9 * k * w, -0.45)
            z = curve([root, (root + tip) / 2 + 0.05 * r * np.sin(9 * k), tip], 10)
            sh.tape(z, r * np.linspace(0.17, 0.02, 10), c)


def _leaf(sh, a, b, bend, c, w=0.26):
    d = b - a
    m = (a + b) / 2 + 1j * d * bend
    up, low = m + 1j * d * w, m - 1j * d * w
    sh.fill(np.concatenate([curve([a, up, b], 16), curve([b, low, a], 16)]), c, 1, c * 0.55, 3)
    mid = curve([a, m, b], 16)
    sh.line(mid, 3, c * 1.45)
    for k in (4, 7, 10):
        for s in (-1, 1):
            sh.line([mid[k], mid[k] + d * (0.12 + 0.30j * s * w / 0.26 * 0.7)], 2, c * 1.35)


FLOWERS = (  # kind, place, size, colour, phase
    ("rose", 118 + 905j, 118, PINK, 0.3),
    ("tulip", 262 + 1000j, 82, RED, 0.35),
    ("daisy", 70 + 745j, 62, CREAM, 0.9),
    ("rose", 978 + 900j, 124, RED * 0.95, 1.7),
    ("tulip", 822 + 1004j, 84, PLUM, -0.3),
    ("daisy", 1016 + 730j, 66, GOLD, 2.0),
    ("iris", 60 + 560j, 78, BLUE, 1.1),
    ("iris", 1024 + 548j, 80, PLUM * 1.3, 0.2),
    ("daisy", 545 + 1050j, 58, ORANGE, 0.5),
    ("rose", 92 + 330j, 126, ORANGE, 2.2),
    ("tulip", 246 + 268j, 92, RED, 0.6),
    ("rose", 992 + 330j, 122, CREAM * 0.97, 0.8),
    ("tulip", 846 + 262j, 94, PLUM, -0.55),
    ("daisy", 176 + 172j, 72, BLUE * 1.2, 1.4),
    ("daisy", 918 + 168j, 72, PINK, 2.8),
)


def _garden(sh, t, front, gust):
    for i, (kind, q, r, c, p) in enumerate(FLOWERS):
        if (q.imag < 420) != front:
            continue
        out = (q - HUB) / abs(q - HUB)
        sway = (7 + 22 * gust) * np.sin(1.6 * t + 2.1 * p) * 1j * out
        for k in range(4):
            a = 1.6 * (k - 1.5) / 1.5 + 0.06 * np.sin(1.3 * t + k + p)
            tip = q + sway * 0.6 + out * np.exp(1j * (a + np.pi * (k % 2) * 0.9)) * r * 1.65
            _leaf(
                sh,
                q + sway * 0.6,
                tip,
                0.10 * (-1) ** k,
                (LEAF, MOSS, LEAF * 0.8, col("#5f7d3c") * 0.8)[(k + i) % 4],
            )
        q, a = q + sway, p + 0.10 * np.sin(1.4 * t + 3 * p) + 0.3 * gust * np.sin(9 * t + p)
        if kind == "rose":
            _petals(sh, q, r, c, 9, 5, a)
            v = np.linspace(0, 9, 30)
            sh.line(q + 0.018 * r * v * np.exp(1j * (v + a)), 3, c * 0.5)
        elif kind == "daisy":
            _petals(sh, q, r, c, 13, 2, a)
            sh.dot(q, 0.32 * r, GOLD if c is not GOLD else NIGHT * 2, 1, 1, 0, NIGHT, 3)
            for k in range(12):
                sh.dot(q + 0.2 * r * np.exp(2j * np.pi * k / 12 + 1j * a), 0.035 * r, RED)
        elif kind == "iris":
            for k in range(6):
                b = a + k * np.pi / 3
                z = q + r * np.exp(1j * b) * np.array(
                    [0, 0.45 + 0.32j, 1.05 + 0.18j, 0.92 - 0.02j, 1.05 - 0.22j, 0.45 - 0.32j]
                )
                sh.fill(loop(z, 30), c * (1.15 if k % 2 else 0.8), 1, c * 0.45, 3)
                sh.tape([q, q + 0.7 * r * np.exp(1j * b)], np.array([0.16, 0.03]) * r, GOLD)
        else:
            _tulip(
                sh, q, r, p * 0.8 + 0.10 * np.sin(1.4 * t + p), c, 0.4 + 0.3 * np.sin(1.1 * t + p)
            )


def _snail(sh, x, t):
    q = x + 92j
    sh.tape(
        curve([q - 62 - 8j, q - 10 - 10j, q + 44 - 6j, q + 62 + 20j], 20),
        np.linspace(8, 24, 20),
        col("#c9a57a"),
    )
    for m in (0, 1):
        z = [q + 60 + 26j, q + 66 + 12 * m + 1j * (54 + 4 * np.sin(3 * t + m))]
        sh.line(z, 5, col("#c9a57a"))
        sh.dot(z[1], 5, CREAM)
    sh.dot(q - 6 + 26j, 36, ORANGE, 1, 1, 0, NIGHT, 4)
    v = np.linspace(0, 5 * np.pi, 60)
    sh.line(q - 6 + 26j + 2.0 * v * np.exp(1j * (v + 0.6)), 5, PLUM)


def _butterfly(sh, q, t, c):
    w = 0.35 + 0.65 * abs(np.sin(7 * t))
    for m in (-1, 1):
        sh.fill(
            q + w * m * oval(28, 30, 20, 0.5).real + 1j * oval(28 + 20j, 30, 22, 0.5).imag,
            c,
            1,
            NIGHT,
            4,
        )
        sh.fill(
            q + w * m * oval(20, 20, 14).real + 1j * oval(20 - 20j, 20, 15).imag, CREAM, 1, NIGHT, 4
        )
        sh.dot(q + w * m * 30 + 22j, 7, NIGHT)
    sh.line([q - 26j, q + 24j], 9, NIGHT)


def _web(st, f, t, blows):
    """The nodes as they hang now: rings x spokes, the hub in front; ``blows`` = (place, push)."""
    s = st.s
    P = st.Z(st.node[np.array(s.web), f])
    P = np.vstack([np.full(SPOKES, st.Z(st.node[s.hub, f])), P])
    hold = (1 - (np.arange(RINGS + 1) / RINGS) ** 4)[:, None]
    for q, push, wide in blows:
        P = P + hold * push * np.exp(-(abs(P - q) ** 2) / (2 * wide**2))
    return P


def _on(P, a, r):
    """The place on the web at the angle ``a``, at ``r`` of the way out."""
    i = (a / (2 * np.pi) * SPOKES - 0.5) % SPOKES
    j = np.clip(r, 0, 0.999) * RINGS
    i0, j0 = int(i), int(j)
    u, v = i - i0, j - j0
    i1 = (i0 + 1) % SPOKES
    return (P[j0, i0] * (1 - u) + P[j0, i1] * u) * (1 - v) + (
        P[j0 + 1, i0] * (1 - u) + P[j0 + 1, i1] * u
    ) * v


class _Big:
    """Draws on ``sheet`` as if everything round ``q`` were ``k`` times bigger."""

    def __init__(self, sheet, q, k):
        self.sh, self.q, self.k = sheet, q, k

    def _at(self, z):
        return self.q + self.k * (np.asarray(z, complex) - self.q)

    def fill(self, z, c, a=1.0, edge=None, w=0.0):
        self.sh.fill(self._at(z), c, a, edge, self.k * w)

    def line(self, z, w, c, a=1.0):
        self.sh.line(self._at(z), self.k * w, c, a)

    def tape(self, z, w, c, a=1.0):
        self.sh.tape(self._at(z), self.k * np.asarray(w), c, a)

    def dot(self, z, r, c, a=1.0, sq=1.0, rot=0.0, edge=None, w=0.0):
        self.sh.dot(complex(self._at(z)), self.k * r, c, a, sq, rot, edge, self.k * w)


def _spider(sh, q, face, t, c, hat, lunge, dance, sword, scared, seed):
    """``face`` is the side he looks to, +1 for the right."""
    X = lambda x, y: q + face * x + 1j * y
    for k in range(8):  # eight legs, in stockings
        m = -1 if k < 4 else 1
        n = k % 4
        step = 9 * np.sin(12 * t + 1.6 * k + seed) * (0.3 + dance)
        foot = X(m * (62 + 22 * n) + 14 * lunge, 44 - 38 * n + step)
        knee = X(m * (40 + 15 * n), 62 - 12 * n + 0.5 * step)
        z = curve([X(m * 14, 4 - 5 * n), knee, foot], 12)
        sh.line(z, 10, NIGHT)
        sh.line(z, 5, c * 1.25)
        sh.dot(foot, 6, CREAM)
    sh.fill(oval(X(-16, -26), 50, 44, 0.3 * face), c, 1, NIGHT, 6)
    for k in range(3):
        sh.line(
            curve(
                [
                    X(-52 + 18 * k, -14 - 12 * k),
                    X(-30 + 16 * k, -30 - 8 * k),
                    X(-14 + 16 * k, -18 - 20 * k),
                ],
                9,
            ),
            5,
            c * 1.6,
        )
    h = X(20 + 12 * lunge, 26)
    for k in range(16):  # the ruff, starched
        a = 2 * np.pi * k / 16
        sh.dot(h - 14j + 40 * np.cos(a) + 15j * np.sin(a), 11, CREAM, 1, 1, 0, NIGHT, 2.5)
    sh.fill(oval(h - 14j, 38, 13), CREAM)
    sh.dot(h + 12j, 32, c, 1, 1, 0, NIGHT, 5)
    for m in (-1, 1):
        z = h + 12 * m + 5 * face + 18j
        sh.dot(z, 12 + 4 * scared, CREAM, 1, 1, 0, NIGHT, 3)
        sh.dot(z + 4 * face * (1 - scared), 5, NIGHT)
        sh.dot(h + 23 * m + 31j, 5, CREAM, 1, 1, 0, NIGHT, 2)
        if sword and not scared:
            sh.line([z - 12 * m + 8j, z + 11 * m + 17j], 5, NIGHT)
    for m in (-1, 1):  # moustache of a musketeer
        sh.tape(
            curve([h + 3 * face + 1j, h + 3 * face + 17 * m - 5j, h + 3 * face + 32 * m + 9j], 9),
            np.linspace(9, 2, 9),
            NIGHT,
        )
    if scared:
        sh.dot(h + 3 * face - 9j, 6, RED)
    if hat is not None:
        z = h + 38j + 1j * hat * 60
        e = np.exp(1j * (0.12 * np.sin(5 * t + seed) + hat * 2.0) * face)
        Y = lambda x, y: z + e * (face * x + 1j * y)
        sh.fill(oval(z, 52, 11, float(np.angle(e))), NIGHT, 1, GOLD, 3)
        sh.fill([Y(-26, 2), Y(26, 2), Y(20, 36), Y(-20, 36)], NIGHT, 1, GOLD, 3)
        f_ = curve([Y(-22, 10), Y(-44, 44), Y(-84, 46 + 8 * np.sin(6 * t)), Y(-98, 20)], 18)
        sh.tape(f_, np.array(16 * np.sin(np.linspace(0.3, 3.0, 18)) + 3), RED if seed else BLUE)
    if sword:
        hand = X(58 + 34 * lunge, 6)
        tip = X(150 + 70 * lunge, 22 + 34 * np.sin(13 * t + 2 * seed) * (1 - 0.6 * lunge))
        sh.line([X(24, 8), X(42 + 16 * lunge, 24), hand], 10, NIGHT)
        sh.line([X(24, 8), X(42 + 16 * lunge, 24), hand], 5, c * 1.25)
        sh.line([hand, tip], 8, NIGHT)
        sh.line([hand, tip], 4, SILK)
        sh.dot(hand, 11, GOLD, 1, 1, 0, NIGHT, 3)


def _fly(sh, q, t, free, crown):
    w = 0.5 + 0.5 * abs(np.sin(26 * t)) if free else 0.75
    for m in (-1, 1):
        sh.fill(oval(q + m * 26 + 14j * w, 32, 14, m * 0.6 * w), SILK, 0.85, NIGHT, 3)
        for k in range(3):
            z = q + m * 12 - 8j
            sh.line([z, z + m * 20 - 1j * (4 + 12 * k) + 5 * np.sin(18 * t + k)], 4, NIGHT)
    sh.fill(oval(q - 6j, 17, 26), col("#3f5f66"), 1, NIGHT, 4)
    for m in (-1, 1):
        sh.dot(q + 12 * m + 20j, 14, RED, 1, 1, 0, NIGHT, 3)
        sh.dot(q + 12 * m + 24j, 4, CREAM)
    if crown:
        sh.fill(
            [
                q - 16 + 34j,
                q - 20 + 58j,
                q - 8 + 46j,
                q + 62j,
                q + 8 + 46j,
                q + 20 + 58j,
                q + 16 + 34j,
            ],
            GOLD,
            1,
            NIGHT,
            3,
        )


def _bee(sh, q, t, face):
    w = np.sin(40 * t)
    for m in (0, 1):
        sh.fill(
            oval(q - face * (6 + 30 * m) + 62j, 30, 52 + 8 * w, face * (0.35 + 0.4 * m)),
            SILK,
            0.85,
            NIGHT,
            4,
        )
    body = oval(q, 82, 60)
    sh.fill(body, GOLD, 1, NIGHT, 7)
    for k in (-34, 2, 36):
        h = 60 * np.sqrt(1 - (k / 82) ** 2)
        sh.line([q + k + 1j * h * 0.92, q + k - 1j * h * 0.92], 19, NIGHT, 1, "butt")
    h = q + 82 * face + 6j
    sh.dot(h, 38, NIGHT)
    for m in (-1, 1):
        sh.dot(h + 13 * m + 7 * face + 8j, 11, CREAM)
        sh.dot(h + 13 * m + 10 * face + 6j, 5, NIGHT)
        sh.line(
            curve([h + 10 * m + 32j, h + 16 * m + 54j, h + 32 * m + 14 * face + 60j], 8), 5, NIGHT
        )
    sh.line(
        h + 4 * face - 8j + 14 * np.exp(1j * np.linspace(np.pi + 0.4, 2 * np.pi - 0.4, 9)), 4, CREAM
    )


def _tone(v):
    v = np.clip(v, 0, 1)
    g = float(np.dot(v, (0.35, 0.5, 0.15)))
    if g < 0.24:
        return NIGHT * 1.3
    if v[0] - v[2] > 0.08:
        return (col("#7d3b2a"), col("#c57d55"), col("#edb688"), col("#fbdcb0"))[
            int(np.clip((g - 0.24) / 0.16, 0, 3))
        ]
    return (col("#4a4440"), col("#9b9184"), col("#d9cfb8"), CREAM)[
        int(np.clip((g - 0.24) / 0.18, 0, 3))
    ]


def _laugh(sh, c, rot, t):
    """Eyes shut, mouth wide open, as nobody ever painted him."""
    e = np.exp(1j * rot)
    X = lambda x, y: c + e * (x + 1j * y)
    dark = NIGHT * 1.3
    for x, w in ((-27, 25), (49, 24)):
        sh.fill(oval(X(x, 30), w + 6, 24, rot), col("#edb688"))
        a = np.linspace(0.25, np.pi - 0.25, 14)
        sh.line(X(x, 20) + e * (w * np.cos(a) + 21j * np.sin(a)), 8, dark)
        for k in (-1, 0, 1):
            m = -1 if x < 0 else 1
            sh.line([X(x + m * (w + 1), 24 + 5 * k), X(x + m * (w + 11), 25 + 11 * k)], 3.5, dark)
    wide = 0.62 + 0.38 * abs(np.sin(9.5 * t))
    a = np.linspace(np.pi, 2 * np.pi, 24)
    mouth = X(15, -64) + e * (41 * np.cos(a) + 46j * wide * np.sin(a))
    sh.fill(mouth, col("#5a1518"), 1, dark, 5)
    sh.fill(X(15, -64) + e * (33 * np.cos(a) + 13j * np.sin(a)), CREAM)
    sh.fill(oval(X(15, -64 - 36 * wide), 20, 9 * wide, rot), RED)


def _ease(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


WORDS = ("DEUS", "SIVE", "NATURA")


def paint(sh, st, f, t):
    s = st.s
    hit = lambda t0, rate, w: np.exp(-rate * (t - t0)) * np.cos(w * (t - t0)) if t > t0 else 0.0
    blows = [(HUB - 30j, -62j * hit(LAND, 1.5, 13), 95)]
    clash = [FIGHT + 0.65 * k for k in range(6)]
    for k, t0 in enumerate(clash):
        m = 1 if k % 2 else -1
        for x in (-1, 1):
            blows.append((HUB + 165 * x + 20j, (46 * m + 26j * x) * hit(t0, 3.0, 17), 120))
    blows.append((HUB - 20j, -175j * hit(BEE, 1.35, 9.5), 210))
    gust = float(np.exp(-1.2 * (t - BEE)) if t > BEE else 0.0)
    P = _web(st, f, t, blows)
    _garden(sh, t, False, gust)
    # silk
    for w, c, a in ((5.0, NIGHT, 0.6), (2.6, SILK, 0.95)):
        for i in range(SPOKES):
            end = P[-1, i] + (P[-1, i] - P[-2, i]) * 3
            sh.line(np.append(curve(P[:, i], 34), end), w, c, a)
        for j in range(1, RINGS + 1):
            for i in range(SPOKES):  # every thread sags a little to the middle
                p, q = P[j, i], P[j, (i + 1) % SPOKES]
                m = (p + q) / 2 + 0.10 * (P[0, 0] - (p + q) / 2) * 0.55
                sh.line(curve([p, m, q], 7), w * 0.85, c, a)
    r = np.random.default_rng(4)
    for k in range(30):  # dew: lenses, each with the window in it
        j, i = int(r.integers(2, RINGS + 1)), int(r.integers(SPOKES))
        q, z = P[j, i], r.uniform(6, 12)
        sh.dot(q, z, col("#a9c4c4"), 0.9, 1, 0, NIGHT, 2)
        sh.dot(q + z * (0.25 - 0.3j), 0.5 * z, CREAM, 0.7)
        sh.dot(q + z * (-0.3 + 0.35j), 0.25 * z, CREAM)
    if t > WRITE:  # they write it down
        n = (t - WRITE) / 0.13
        k = 0
        for row, word in enumerate(WORDS):
            for i, letter in enumerate(word):
                if k < n:
                    size = 92
                    q = HUB + (i - (len(word) - 1) / 2) * 76 + 1j * (150 - 108 * row)
                    near = np.argmin(abs(P - q))
                    d = P.ravel()[near] - _rest(st).ravel()[near]
                    pop = 1 + 0.6 * np.exp(-0.9 * (n - k))
                    q = q + 0.8 * d - 0.37j * size
                    for v, c in ((3 - 4j, NIGHT), (0, SILK)):
                        sh.text(letter, q + v, size * pop, c, 1, 0.05 * np.sin(3 * t + k), "poster")
                k += 1
    # what goes on upon it
    fly = _on(P, -np.pi / 2, 0.16)
    if t < LAND:
        v = t / LAND
        fly = (
            120
            + 330j
            + (HUB - 60j - 120 - 330j) * v
            + 190j * np.sin(np.pi * v)
            + 26 * np.sin(13 * t)
        )
    elif t > BEE + 0.9:  # it is let go in all that noise
        v = t - BEE - 0.9
        goal = 540 + 330 * np.sin(1.7 * v) + 1j * (955 + 45 * np.sin(3.9 * v))
        fly = fly + (goal - fly) * _ease(v / 1.2)
    walk = _ease((t - 1.9) / (MEET - 1.9))
    up = _ease((t - WRITE + 0.8) / 0.8)
    both = []
    for m in (-1, 1):
        a = np.pi / 2 - m * (0.75 + 0.70 * walk)
        far = 0.95 - 0.36 * walk
        q = _on(P, a, far)
        lunge = 0.0
        if FIGHT - 0.2 < t < BEE:
            u = (t - FIGHT + 0.1) / 0.65
            turn = int(np.floor(u)) % 2 == (m > 0)
            lunge = np.sin(np.pi * (u % 1)) ** 2 * (1 if turn else -0.35)
            q = q - m * 46 * lunge + 12j * abs(np.sin(11 * t))
        if t > BEE:  # up they go, both of them
            v = t - BEE
            air = max(0.0, 780 * v - 1150 * v * v)
            q = q + 1j * air
        if up:
            goal = HUB + m * (318 + 16 * np.sin(4 * t)) + 1j * (-262 + 26 * abs(np.sin(6 * t)))
            near = np.argmin(abs(P - goal))
            goal = goal + P.ravel()[near] - _rest(st).ravel()[near]
            q = q + (goal - q) * up
        both.append((m, q, lunge))
    _fly(sh, fly, t, t < LAND or t > BEE + 0.9, t > WRITE)
    for m, q, lunge in both:
        scared = BEE < t < BEE + 1.6
        fight = MEET < t < BEE
        v = t - BEE
        if MEET - 0.1 < t < FIGHT - 0.35:  # first the bow
            hat = 0.9 * np.sin(np.pi * (t - MEET + 0.1) / (FIGHT - MEET - 0.25))
        else:
            hat = 0.0 if t < BEE else max(0.0, 5.2 * v - 4.6 * v * v)
        c = PLUM * 1.25 if m < 0 else col("#7a5a26")
        busy = 1.0 if t < MEET or t > WRITE - 0.8 else 0.35
        swap = t > BEE + 0.6  # and the hats come down on the wrong heads
        _spider(
            _Big(sh, q, 1.38),
            q,
            -m,
            t,
            c,
            hat,
            max(0, lunge),
            busy,
            fight,
            scared,
            int((m > 0) != swap),
        )
    for t0 in clash:
        u = t - t0
        if 0 <= u < 0.22:
            q = (both[0][1] + both[1][1]) / 2 + 44j
            a = np.exp(1j * (np.arange(16) * np.pi / 8 + 3 * u))
            sh.fill(q + a * np.where(np.arange(16) % 2, 22, 66 * (1 + u)), GOLD, 1, NIGHT, 4)
    if MEET < t < FIGHT - 0.2:
        for m, q, _ in both:
            z = q + m * 40 + 200j
            sh.fill([z - 18 - 22j, z + 10 - 24j, q + 118j], CREAM)
            sh.fill(oval(z, 82, 36), CREAM, 1, NIGHT, 5)
            sh.text("MEA!", z - 17j, 48, NIGHT, 1, 0, "poster")
    if BEE - 0.75 < t < BEE + 3.2:
        v = t - BEE
        if v < 0:
            q = HUB + 30j + (-900 * v) * 1 + 700j * v * v - 60j * v
        elif v < 0.75:
            q = _on(P, 1.0, 0.03) + 34j
        else:
            q = _on(P, 1.0, 0.03) + 34j - 300 * (v - 0.75) + 330j * (v - 0.75) + 24j * np.sin(9 * v)
        _bee(sh, q, t, -1)
    _snail(sh, 235 + 9 * t, t)
    # below: he, and the flowers in front
    c = st.Z(st.node[s.hero, f])
    joy = max(np.clip((t - FIGHT) / 0.6, 0, 1) * np.clip((BEE + 2.6 - t) / 0.6, 0, 1), 0.0)
    c = c + 1j * (15 * abs(np.sin(9.5 * t)) * joy + 6)
    if t < FIGHT:
        look = fly - c
    elif t < WRITE:
        look = both[int(t / 0.65) % 2][1] - c
    else:
        look = HUB + 200 * np.sin(2 * t) - c
    look = look / abs(look)
    rot = _tilt(st, s.hero, f) + 0.13 * joy * np.sin(9.5 * t)
    gap = 0.13 + 0.07 * np.sin(4 * t) + joy * (0.12 + 0.30 * abs(np.sin(9.5 * t)))
    portrait(Flat(sh, _tone, 1.1), c, 128, rot, gap, look, t, st.person or "spinoza", True)
    if joy > 0.35:
        _laugh(sh, c, rot, t)
    _garden(sh, t, True, gust)
    for k in range(3):  # he cannot help it
        for m in (-1, 1):
            v = (1.1 * t + k / 3 + 0.17 * (m > 0)) % 1
            if joy > 0.3:
                q = c + m * (170 + 60 * v) + 1j * (120 + 190 * v)
                size = 44 + 30 * np.sin(np.pi * v)
                for d, col_ in ((3 - 3j, NIGHT), (0, CREAM)):
                    sh.text("HA", q + d, size, col_, min(1, 3 * (1 - v)), -0.3 * m * v, "poster")
    # the glass he ground himself
    if t > LAND:
        g = c + 165 + 18 * np.sin(1.4 * t) + 1j * (-6 + 12 * np.sin(1.9 * t))
        sh.line([g + 44 - 48j, g + 84 - 104j], 18, NIGHT)
        sh.line([g + 44 - 48j, g + 84 - 104j], 10, GOLD)
        what = fly if t < FIGHT else both[int(t / 1.3) % 2][1] + 46j
        _look_through(sh, g, 66, what, 1.25)
    _butterfly(sh, 925 + 640j + 60 * np.sin(0.8 * t) + 60j * np.sin(1.3 * t), t, ORANGE)
    for n in st.pend:
        z, up = st.Z(st.J[n][:, f]), -st.unit(n, f)
        sh.line(z, 5, LEAF)
        _leaf(sh, z[0], z[0] + (110 if z[0].real < 540 else -110) - 20j, 0.1, LEAF)
        for q, r1 in ((z[1], 25), (z[2], 34)):
            sh.dot(q, r1, RED, 1, 1, 0, PLUM * 0.6, 4)
            sh.dot(q + r1 * (-0.35 + 0.35j), 0.22 * r1, CREAM)


def _rest(st):
    s = st.s
    P = np.array([[s.pts[n] @ (1, 1j) for n in row] for row in s.web])
    return np.vstack([np.full(SPOKES, s.pts[s.hub] @ (1, 1j)), P]) * 100 + 540 + 540j


def _look_through(sh, g, r, what, k):
    """What is at ``what``, made ``k`` times bigger, in a round glass at ``g``."""
    seen = sh.im[..., :3].copy()
    n = int(r)
    y, x = np.mgrid[-n : n + 1, -n : n + 1]
    inside = x * x + y * y <= r * r
    X = np.clip(what.real + x / k, 0, W - 1).astype(int)
    Y = np.clip(W - what.imag + y / k, 0, W - 1).astype(int)
    gx, gy = np.clip(int(g.real) + x, 0, W - 1), np.clip(int(W - g.imag) + y, 0, W - 1)
    sh.im[gy[inside], gx[inside], :3] = seen[Y[inside], X[inside]]
    sh.ring(g, r, 17, NIGHT)
    sh.ring(g, r, 9, GOLD)
    sh.line(g + 0.76 * r * np.exp(1j * np.linspace(2.0, 2.9, 12)), 6, CREAM, 0.8)


def finish():
    linen = (1 + 0.03 * noise(61, 0.9) + 0.025 * noise(62, 5)).astype(np.float32)[..., None]
    old = np.float32([1.0, 0.975, 0.90])  # varnish
    return lambda im: _byte(im.astype(np.float32) / 255 * linen * old)
