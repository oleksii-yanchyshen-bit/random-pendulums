"""What falls into a black hole is not lost: the hole keeps the account on its skin, one small square for
every scrap of news. It eats a Dutch landscape, faster and faster, and then the professor who explains it;
then it evaporates and everything comes back, though not quite in the old order. A picture book for very
young physicists, and he is drawn like the cow."""

import numpy as np

from artists import bobs, helix, loop, oval
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home, _sway
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path
from matplotlib.textpath import TextPath

BLACK, WHITE = col("#111111"), col("#ffffff")
RED, YELLOW, BLUE, GREEN, ORANGE = (
    col(c) for c in ("#e5331f", "#ffd21f", "#1f6fc0", "#259a4b", "#f58220")
)
PAGES = [YELLOW, BLUE, RED, GREEN]
EAT = (1.0, 1.75, 2.45, 3.1, 3.7, 4.25, 4.75, 5.2)  # when the k-th thing goes in, faster and faster
HIM = 6.0  # and then the professor
OUT = (9.6, 9.95, 10.3, 10.6, 10.9, 11.2, 11.5, 11.8)  # and when something comes back
BACK = 12.5
HOME = 455 + 390j
LINE = 11
FONT = FontProperties(family="DejaVu Sans", weight="bold")


def motion(rng):
    s = Scene(g=9.0, d=0.006, half=5.4)
    s.hole = s.node((0, 0), 0.4, 1.4)
    _home(s, s.hole, 7)
    s.vel[s.hole] = (rng.uniform(1.8, 2.6) * rng.choice((-1, 1)), 2.2)
    s.line = []
    for k, x in enumerate(np.linspace(-4.55, 4.55, 8)):
        top = s.node((x, 5.6), 0.1)
        s.drive[top] = _sway(rng, 0.12, 0.10, 0.6, 1.1)
        y = 4.75 if k % 2 else 3.7
        q = s.node((x, y), 0.1, 0.35)
        s.edge(top, q, 30, "coil")
        for m in (-1, 1):  # keep it below its own hook
            w = s.node((x + 5 * m, y), 0.1)
            s.drive[w] = ((0, 0), (1, 1), (0, 0))
            s.edge(w, q, 7, "hide")
        s.vel[q] = (rng.uniform(-1.5, 1.5), rng.uniform(1.5, 2.6) * rng.choice((-1, 1)))
        s.pendulum(
            q,
            0.55,
            rng.uniform(1.3, 2.6) * rng.choice((-1, 1)),
            (0.14, 0.24),
            rng.uniform(-5, 5),
        )
        s.line.append(q)
    for a, b in zip(s.line, s.line[1:]):  # whoever moves, moves his neighbours
        s.edge(a, b, 5, "between")
    return s


def ground(st):
    return np.full((W, W, 3), 255, np.uint8)


def _shape(sh, z, c, w=LINE):
    sh.fill(z, c, 1, BLACK, w)


def _wheel(sh, q, r, a, c=WHITE, w=9):
    sh.dot(q, r, c, edge=BLACK, w=w)
    for k in range(3):
        d = (r - 4) * np.exp(1j * (a + k * np.pi / 3))
        sh.line([q - d, q + d], 4, BLACK)


def _cow(sh, X, k, t, wheels=False):
    P = lambda *v: [X(*p) for p in v]
    if wheels:
        for x in (-46, 46):
            _wheel(sh, X(x, -52), 27 * k, -5 * t, YELLOW, 8 * k)
    else:
        for x in (-58, -34, 34, 58):
            _shape(sh, P((x - 9, -20), (x + 9, -20), (x + 9, -76), (x - 9, -76)), WHITE, 7 * k)
    sh.line(curve(P((-78, 22), (-104, 10), (-98, -34)), 12), 7 * k, BLACK)
    _shape(
        sh,
        loop(
            P((-80, 0), (-60, 40), (0, 44), (58, 40), (78, 0), (56, -34), (0, -38), (-58, -34)), 50
        ),
        WHITE,
        LINE * k,
    )
    for z in (
        P((-52, 26), (-20, 32), (-14, 4), (-44, -8)),
        P((14, 6), (42, 14), (46, -18), (18, -24)),
    ):
        sh.fill(loop(z, 26), BLACK)
    for m in (-1, 1):
        _shape(
            sh, loop(P((84 + 14 * m, 74), (84 + 22 * m, 96), (84 + 30 * m, 74)), 14), YELLOW, 5 * k
        )
        _shape(sh, oval(X(84 + 38 * m, 62), 16 * k, 9 * k), WHITE, 6 * k)
    _shape(
        sh,
        loop(P((52, 56), (84, 84), (116, 56), (108, 14), (84, 4), (60, 14)), 40),
        WHITE,
        LINE * k,
    )
    _shape(sh, oval(X(84, 20), 27 * k, 17 * k), col("#f7a8a8"), 7 * k)
    for m in (-1, 1):
        sh.dot(X(84 + 13 * m, 54), 5.5 * k, BLACK)
        sh.dot(X(84 + 9 * m, 20), 3.5 * k, BLACK)


def _bike(sh, X, k, t, clogs=False):
    P = lambda *v: [X(*p) for p in v]
    for x in (-58, 58):
        if clogs:
            _clog(sh, lambda u, v: X(x + 0.62 * u, -26 + 0.62 * v), 0.62 * k, t)
        else:
            _wheel(sh, X(x, -30), 42 * k, -4 * t, WHITE, 9 * k)
    for z in (
        P((-58, -30), (-22, 34), (40, 34), (4, -30), (-58, -30)),
        P((-22, 34), (4, -30)),
        P((58, -30), (36, 58)),
    ):
        sh.line(z, 19 * k, BLACK)
        sh.line(z, 8 * k, RED)
    sh.line(curve(P((16, 72), (38, 60), (62, 66)), 14), 11 * k, BLACK)
    sh.line(P((-22, 34), (-27, 52)), 10 * k, BLACK)
    sh.fill(oval(X(-28, 56), 24 * k, 9 * k), BLACK)


def _bloom(sh, X, k, c):
    P = lambda *v: [X(*p) for p in v]
    _shape(
        sh,
        loop(
            P((0, 10), (-36, 24), (-38, 84), (-16, 62), (0, 92), (16, 62), (38, 84), (36, 24)), 60
        ),
        c,
        LINE * k,
    )


def _tulip(sh, X, k, t, head="bloom"):
    P = lambda *v: [X(*p) for p in v]
    stem = curve(P((0, 16), (4, -30), (0, -88)), 14)
    sh.line(stem, 20 * k, BLACK)
    sh.line(stem, 8 * k, GREEN)
    for m in (-1, 1):
        _shape(sh, loop(P((0, -84), (24 * m, -50), (48 * m, -8), (42 * m, -58)), 30), GREEN, 8 * k)
    if head == "bloom":
        _bloom(sh, X, k, RED)
    elif head == "clog":
        _clog(sh, lambda u, v: X(u * 0.95, 40 + v * 0.95), 0.95 * k, t)
    else:  # it thinks it is a cow
        _bloom(sh, X, k, RED)
        for m in (-1, 1):
            sh.dot(X(13 * m, 46), 5.5 * k, BLACK)
        _shape(sh, oval(X(0, 24), 24 * k, 14 * k), col("#f7a8a8"), 7 * k)
        for m in (-1, 1):
            sh.dot(X(8 * m, 24), 3.5 * k, BLACK)
            _shape(sh, loop(P((30 * m, 88), (40 * m, 112), (50 * m, 86)), 14), YELLOW, 6 * k)


def _clog(sh, X, k, t):
    P = lambda *v: [X(*p) for p in v]
    z = P(
        (-66, 30),
        (-70, -16),
        (-50, -34),
        (20, -34),
        (56, -20),
        (80, 18),
        (50, 12),
        (28, 26),
        (4, 32),
    )
    _shape(sh, loop(z, 70), YELLOW, LINE * k)
    sh.fill(loop(P((-62, 24), (-34, 34), (2, 28), (-10, 12), (-48, 10)), 30), BLACK)
    for x in (24, 40):
        sh.line(P((x, 4), (x + 8, -10)), 6 * k, RED)


def _fish(sh, X, k, t, legs=False):
    P = lambda *v: [X(*p) for p in v]
    if legs:
        for x in (-20, 22):
            sh.line(P((x, -20), (x + 14 * np.sin(9 * t + x), -78)), 9 * k, BLACK)
            _clog(sh, lambda u, v: X(x + 10 + 0.4 * u, -84 + 0.4 * v), 0.45 * k, t)
    _shape(sh, P((-48, 0), (-96, 38), (-84, 0), (-96, -38)), RED, LINE * k)
    _shape(
        sh,
        loop(P((-58, 0), (-10, 36), (50, 28), (84, 0), (50, -28), (-10, -36)), 50),
        WHITE,
        LINE * k,
    )
    sh.fill(loop(P((-48, 6), (-8, 34), (46, 26), (14, 6)), 30), BLUE)
    sh.dot(X(56, 6), 6 * k, BLACK)
    sh.line(P((30, 18), (22, 0), (30, -18)), 6 * k, BLACK)


def _duck(sh, X, k, t, spots=False):
    P = lambda *v: [X(*p) for p in v]
    for x in (-14, 12):
        sh.line(P((x, -26), (x, -62), (x + 18, -62)), 8 * k, BLACK)
    _shape(
        sh,
        loop(P((-88, 26), (-50, 14), (0, 22), (52, 8), (40, -34), (-20, -40), (-66, -22)), 50),
        WHITE,
        LINE * k,
    )
    _shape(
        sh, loop(P((26, 10), (30, 62), (58, 78), (80, 56), (66, 28), (56, 0)), 40), WHITE, LINE * k
    )
    _shape(sh, P((76, 62), (116, 50), (76, 42)), ORANGE, 8 * k)
    sh.dot(X(60, 58), 6 * k, BLACK)
    if spots:
        sh.fill(loop(P((-40, 8), (-14, 12), (-12, -14), (-38, -18)), 24), BLACK)
        sh.fill(loop(P((6, 4), (26, 2), (22, -18), (6, -20)), 24), BLACK)
        for x in (44, 66):
            _shape(sh, P((x - 9, 82), (x + (x - 55) * 0.8, 112), (x + 9, 82)), YELLOW, 6 * k)
    else:
        sh.line(curve(P((-44, 0), (-14, -16), (20, -4)), 14), 7 * k, BLACK)


def _mill(sh, X, k, t, fish=False):
    P = lambda *v: [X(*p) for p in v]
    _shape(sh, P((-46, -84), (46, -84), (26, 34), (-26, 34)), RED, LINE * k)
    _shape(sh, loop(P((-32, 32), (0, 66), (32, 32), (0, 28)), 26), BLACK, 4 * k)
    _shape(sh, P((-14, -84), (14, -84), (14, -42), (-14, -42)), GREEN, 7 * k)
    for j in range(4):
        e = np.exp(1j * (3.4 * t + j * np.pi / 2))
        Y = lambda u, v: X(*(lambda w: (w.real, w.imag + 38))(e * complex(u, v)))
        if fish:
            _fish(sh, lambda u, v: Y(62 + 0.55 * u, 0.55 * v), 0.55 * k, t)
        else:
            sh.line([Y(0, 0), Y(96, 0)], 8 * k, BLACK)
            _shape(sh, [Y(24, 0), Y(96, 0), Y(96, 24), Y(24, 24)], WHITE, 7 * k)
    sh.dot(X(0, 38), 9 * k, YELLOW, edge=BLACK, w=6 * k)


def _cheese(sh, X, k, t, flies=False):
    P = lambda *v: [X(*p) for p in v]
    if flies:
        for m in (-1, 1):
            f = 26 * np.sin(17 * t)
            _shape(
                sh,
                loop(P((40 * m, 10), (84 * m, 60 + f), (118 * m, 30 + f), (70 * m, -4)), 30),
                WHITE,
                8 * k,
            )
    _shape(
        sh,
        [X(62 * np.cos(a), 58 * np.sin(a)) for a in np.linspace(0.5, 5.8, 40)] + [X(0, 0)],
        YELLOW,
        LINE * k,
    )
    for x, y, r in ((-28, 22, 10), (-10, -30, 8), (14, 34, 7), (-38, -10, 6)):
        sh.dot(X(x, y), r * k, ORANGE, edge=BLACK, w=5 * k)
    if flies:
        sh.dot(X(-8, 8), 6 * k, BLACK)
        sh.dot(X(-34, 6), 6 * k, BLACK)


BEFORE = (_cow, _bike, _tulip, _clog, _mill, _duck, _fish, _cheese)
AFTER = (
    lambda sh, X, k, t: _cow(sh, X, k, t, True),
    lambda sh, X, k, t: _bike(sh, X, k, t, True),
    lambda sh, X, k, t: _tulip(sh, X, k, t, "cow"),
    lambda sh, X, k, t: _tulip(sh, X, k, t, "clog"),
    lambda sh, X, k, t: _mill(sh, X, k, t, True),
    lambda sh, X, k, t: _duck(sh, X, k, t, True),
    lambda sh, X, k, t: _fish(sh, X, k, t, True),
    lambda sh, X, k, t: _cheese(sh, X, k, t, True),
)
LOW = (62, 78, 62, 40, 60, 60, 40, 62)


def _ease(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def _size(t):
    """(radius, how many squares): the area goes as the number of squares."""
    meals = (*EAT, HIM)
    ate = sum(_ease((t - e - 0.1) / 0.25) for e in meals)
    ate -= sum(_ease((t - o) / 0.3) for o in (*OUT, BACK))
    n = 9 + 3 * ate
    wob = sum(np.exp(-5 * (t - e - 0.1)) * np.sin(17 * (t - e - 0.1)) for e in meals if t > e + 0.1)
    return 6.6 * n * (1 + 0.10 * wob) + 34, n


def _glasses(sh, X, k):
    for m in (-1, 1):
        z = loop(
            [X(m * 31 - 23, 26), X(m * 31 + 23, 26), X(m * 31 + 22, -12), X(m * 31 - 22, -12)], 40
        )
        sh.line([*z, z[0]], 9 * k, BLACK)
    sh.line([X(-9, 10), X(9, 10)], 9 * k, BLACK)


def _whiskers(sh, X, k, wag=0.0):
    z = [(0, -22), (28, -27), (56, -50), (30, -50), (0, -40), (-30, -50), (-56, -50), (-28, -27)]
    _shape(sh, loop([X(x, y + wag * abs(x) / 9) for x, y in z], 50), col("#d9d9d9"), 8 * k)


def _party(sh, X, k):
    P = lambda *v: [X(*p) for p in v]
    _shape(sh, P((-44, 0), (44, 0), (6, 112)), RED, LINE * k)
    sh.line(P((-31, 32), (33, 32)), 13 * k, YELLOW)
    sh.line(P((-17, 66), (20, 66)), 11 * k, WHITE)
    sh.dot(X(6, 114), 15 * k, YELLOW, edge=BLACK, w=8 * k)


def _professor(sh, X, k, look, t, mouth, body=True, mixed=False):
    """He is drawn like the cow: egg, dots, and a line where it is needed."""
    P = lambda *v: [X(*p) for p in v]
    grey, skin = col("#d9d9d9"), col("#ffd9bd")
    if body:
        _shape(
            sh,
            loop(
                P(
                    (-150, -250),
                    (-128, -140),
                    (-40, -108),
                    (40, -108),
                    (128, -140),
                    (150, -250),
                    (0, -270),
                ),
                60,
            ),
            BLUE,
            LINE * k,
        )
        _shape(sh, P((-34, -112), (34, -112), (0, -168)), WHITE, 8 * k)
        _shape(sh, P((-10, -138), (10, -138), (13, -212), (-13, -212)), RED, 7 * k)
    for m in (-1, 1):
        _shape(sh, oval(X(84 * m, 0), 17 * k, 25 * k), skin, 9 * k)
    _shape(
        sh,
        loop(
            P(
                (-80, 30),
                (-62, 98),
                (0, 122),
                (62, 98),
                (80, 30),
                (70, -46),
                (34, -108),
                (0, -118),
                (-34, -108),
                (-70, -46),
            ),
            80,
        ),
        skin,
        LINE * k,
    )
    # hair combed to one side
    _shape(
        sh,
        loop(
            P(
                (-86, 14),
                (-94, 70),
                (-62, 124),
                (4, 142),
                (66, 122),
                (94, 66),
                (84, 14),
                (72, 58),
                (40, 92),
                (-16, 84),
                (-58, 66),
                (-70, 40),
            ),
            90,
        ),
        grey,
        LINE * k,
    )
    sh.line(curve(P((-40, 82), (4, 112), (52, 104)), 16), 6 * k, BLACK)
    for m in (-1, 1):
        sh.dot(X(31 * m, 8) + 7 * k * look, 7.5 * k, BLACK, 1, 0.12 if t % 3.1 < 0.12 else 1.2)
        sh.line(P((31 * m - 20, 42), (31 * m + 20, 42 + 3 * m)), 8 * k, BLACK)
    _glasses(sh, X, k)
    sh.line(curve(P((-2, 2), (-13, -16), (3, -18)), 10), 6 * k, BLACK)
    if mouth > 0.05:
        _shape(sh, oval(X(0, -62), 17 * k, (6 + 20 * mouth) * k), RED, 8 * k)
    else:
        sh.line(curve(P((-20, -62), (0, -72), (20, -62)), 10), 8 * k, BLACK)
    if mixed:  # somebody else's nose, somebody else's horns
        _shape(sh, oval(X(0, -30), 33 * k, 21 * k), col("#f7a8a8"), 8 * k)
        for m in (-1, 1):
            sh.dot(X(12 * m, -30), 4.5 * k, BLACK)
            _shape(sh, loop(P((40 * m, 118), (62 * m, 176), (78 * m, 100)), 20), YELLOW, 8 * k)
    else:
        _whiskers(sh, X, k, 8 * mouth * np.sin(20 * t))


def paint(sh, st, f, t):
    s = st.s
    flips = np.array([*EAT, HIM, 7.8, *OUT[::2], BACK]) + 0.12
    page = int(np.searchsorted(flips, t)) % 4  # somebody turns the pages far too fast
    sh.fill([0, W, W + W * 1j, W * 1j], PAGES[page])
    drift = st.Z(st.node[s.hole, f]) - st.Z(st.node[s.hole, 0])
    r, n = _size(t)
    full = _ease((t - HIM - 0.4) / 0.4) * (1 - _ease((t - OUT[0]) / 0.2))
    # the ground bends towards the hole
    c = HOME + 0.9 * drift + 1j * 40 * full
    B = list(bobs(st, f))
    spots = [z[-1] for z, _, _ in B]
    prof = 868 + 330j + 1j * 14 * abs(np.sin(5 * t)) + 8 * np.sin(3.1 * t)
    gulp = spit = 0.0
    for k, e in enumerate((*EAT, HIM)):
        near = _ease((t - e + 0.42) / 0.36) * (1 - _ease((t - e - 0.12) / 0.34))
        aim = (spots[k] if k < 8 else prof) - (0.55 * r + 60) * (1j if k < 8 else 1)
        c = c + near * (aim - c)
        gulp = max(gulp, _ease((t - e + 0.3) / 0.2) * (1 - _ease((t - e - 0.14) / 0.1)))
    for o in (*OUT, BACK):
        spit = max(spit, np.exp(-(((t - o - 0.05) / 0.13) ** 2)))
    c = c + 16 * full * (np.sin(37 * t) + 1j * np.sin(31 * t))
    c = complex(np.clip(c.real, 0.8 * r, W - 0.8 * r), max(c.imag, 130 + 0.9 * r))
    x = np.linspace(-20, W + 20, 90)
    y = (
        330
        + 22 * np.sin(x / 90 + 5 * t) * (1 + full)
        - 190 * np.exp(-(((x - c.real) / (1.2 * r)) ** 2)) * np.exp(-max(0, c.imag - 330 - r) / 160)
    )
    land = x + 1j * y
    low = PAGES[(page + 3) % 4] if page != 1 else GREEN
    sh.fill([-20, *land, W + 20], low)
    sh.line(land, LINE, BLACK)

    def pull(z):  # everything leans towards it
        d = c - z
        return z + d * min(0.45, 0.30 * (1.5 * r / (abs(d) + 1)) ** 2) * (t < OUT[0])

    # crumbs of news on their spiral way in, and later out again
    for k in range(34):
        u = (0.55 * t + 0.618 * k) % 1
        way = 1 - u if t < HIM + 0.6 else u
        if full > 0.6:
            continue
        a = 2.4 * k + 7 * (1 - way) ** 2
        z = c + (r + 30 + 520 * way) * np.exp(1j * a)
        e = 11 * np.exp(1j * (3 * t + k))
        _shape(
            sh, [z + e * p for p in (1, 1j, -1, -1j)], (WHITE, RED, YELLOW, BLUE, GREEN)[k % 5], 5
        )
    # hooks, springs and strings
    for (a, b), look in zip(s.edges, s.look):
        if look in ("coil", "between"):
            a, b = st.Z(st.node[a, f]), pull(st.Z(st.node[b, f]))
            a = a if look == "coil" else pull(a)
            sh.line(
                helix(a, b, 5 if look == "coil" else 6, 17 if look == "coil" else 9),
                9 if look == "coil" else 5,
                BLACK,
            )
    for joints, _, _ in B:
        z = [pull(q) for q in joints]
        sh.line(z, 8, BLACK)
        sh.dot(z[0], 12, YELLOW, edge=BLACK, w=6)
        sh.dot(z[1], 11, RED, edge=BLACK, w=6)
    # the professor explains it, until it concerns himself
    look = (c - prof) / (abs(c - prof) + 1)
    gone, back = (t - HIM + 0.1) / 0.3, (t - BACK) / 0.5
    if gone < 1:
        u = max(0, gone) ** 2
        q, size, e = prof + (c - prof) * u, 1 - 0.8 * u, np.exp(1j * (0.10 * np.sin(4 * t) - 5 * u))
        fear = _ease((t - EAT[-2]) / 0.5)
        _professor(
            sh,
            lambda x, y: q + size * e * complex(x, y),
            size,
            look,
            t,
            max(fear, 0.5 * abs(np.sin(8 * t)) * (fear == 0)),
        )
    m = int(round(n))
    ring = c + (r + 13) * np.exp(1j * (np.linspace(0, 2 * np.pi, m, endpoint=False) + 0.6 * t))
    side = np.pi * (r + 13) / m * 0.94
    for k, z in enumerate(ring):
        d = (z - c) / abs(z - c) * np.exp(0.10j * np.sin(9 * t + 2 * k))
        hop = 5 * np.sin(11 * t + 2.1 * k)
        box = [
            z + d * (hop + x + 1j * y)
            for x, y in ((-14, -side), (14, -side), (14, side), (-14, side))
        ]
        _shape(sh, box, (WHITE, RED, YELLOW, BLUE, GREEN)[(k * 7) % 5], 6)
    sh.fill(oval(c, r, r), BLACK)
    if full > 0.1:  # now it knows what he knew, and how one looks then
        k = r / 100 * full
        X = lambda x, y: c + k * np.exp(0.12j * np.sin(9 * t)) * complex(x, y + 6)
        for v in (-1, 1):
            z = loop(
                [X(v * 31 - 23, 26), X(v * 31 + 23, 26), X(v * 31 + 22, -12), X(v * 31 - 22, -12)],
                40,
            )
            sh.fill(z, WHITE)
            for g in (1, -1):
                sh.line([X(31 * v - 10, 7 - 10 * g), X(31 * v + 10, 7 + 10 * g)], 6 * k, BLACK)
        sh.line([X(-9, 10), X(9, 10)], 8 * k, WHITE)
        _whiskers(sh, X, k, 9 * np.sin(23 * t))
        x = np.linspace(-1, 1, 30)
        sh.line([X(26 * v, -64 + 5 * np.sin(10 * v + 13 * t)) for v in x], 6 * k, WHITE)
        _party(sh, lambda x, y: X(x, y + 92), 0.9 * k)
    else:
        for v in (-1, 1):
            q = c + r * (0.34 * v + 0.30j)
            sh.dot(q, 0.15 * r, WHITE)
            sh.dot(q + 0.06 * r * np.exp(1j * (5 * t + v)), 0.07 * r, BLACK)
        wide = max(gulp, spit)
        if wide > 0.1:
            q = c + 1j * r * (-0.22 + 0.16 * gulp)
            sh.dot(q, 0.40 * r * wide, PAGES[page], 1, 0.9)  # one sees the page through it
        else:
            sh.line(c + 0.38 * r * np.exp(1j * np.linspace(3.7, 5.7, 20)) - 0.02j * r, 8, WHITE)
    # what hangs there: at first a landscape, later something like it
    for joints, d, k in B:
        z = pull(joints[-1])
        gone, back1 = (t - EAT[k] + 0.12) / 0.26, (t - OUT[k]) / 0.55
        long = 0.0
        if back1 > 0:
            u = _ease(back1)
            q, size, draw = c + (z - c) * u + 260j * u * (1 - u), 0.15 + 0.85 * u, AFTER[k]
            spin = 9.4 * (1 - u)
        elif gone < 1:
            u = max(0, gone) ** 2
            q, size, draw = z + (c - z) * u, 1 - 0.8 * u, BEFORE[k]
            spin, long = 0.0, 3.4 * u * (1 - u) + 0.35 * min(1, (r / (abs(c - z) + 1)) ** 2)
        else:
            continue
        e = -1j * d * np.exp(1j * spin)
        k0 = 0.92 * size
        dip = LOW[k] if back1 <= 0 or k != 3 else 92
        g = (c - q) / (abs(c - q) + 1e-6)

        def X(x, y, q=q, k0=k0, e=e, dip=dip, g=g, long=long):
            w = k0 * e * complex(x, y - dip)
            along = (w * g.conjugate()).real
            return q + w + g * along * long  # what falls in gets longer

        draw(sh, X, k0, t)
    if back > 0:
        u = _ease(back)
        q, size = c + (prof - c) * u + 300j * u * (1 - u), 0.2 + 0.8 * u
        e = np.exp(1j * (0.10 * np.sin(4 * t) + 12.5 * (1 - u)))
        X = lambda x, y: q + size * e * complex(x, y)
        _professor(sh, X, size, look, t, 0.0, True, True)
        _party(sh, lambda x, y: X(x + 4, y + 132), size)
    elif gone < 1 and t < HIM:
        size = 1.0
        e = np.exp(1j * 0.10 * np.sin(4 * t))
        _party(sh, lambda x, y: prof + e * complex(x + 4, y + 132 + 10 * abs(np.sin(5 * t))), 1.0)
    words = ""
    if any(e - 0.1 < t < e + 0.45 for e in EAT):
        words = "hap!"
    if HIM - 0.2 < t < 7.3:
        words = "HAP!"
    elif 7.3 < t < OUT[0]:
        words = "oef. oef. oef."[: 5 + 5 * int((t - 7.3) / 0.7)]
    elif OUT[0] <= t < BACK + 0.3:
        words = "boe? tring? kwak?"[: 5 + 6 * int((t - OUT[0]) / 0.9)]
    elif t >= BACK + 0.3:
        words = "nothing is lost."
    sh.fill([0, W, W + 118j, 118j], WHITE)
    sh.line([118j, W + 118j], LINE, BLACK)
    if words:
        p = TextPath((0, 0), words, size=68, prop=FONT)
        jig = 6 * np.sin(23 * t) * (t < BACK)
        v = p.vertices + (W / 2 - p.vertices[:, 0].max() / 2, 36 + jig)
        sh._draw(Path(v, p.codes), BLACK, None, 0, 1)
