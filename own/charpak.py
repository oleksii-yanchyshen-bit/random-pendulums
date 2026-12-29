"""Charpak, born in Dubrovytsia in Volhynia, strung thousands of thin wires side by side, so that a particle tells by the wires it touches where it
has been. Here the chamber is a lyre. Zeus throws the particles, a magnet bends their way, and every string that is
crossed really vibrates, with the overtones of the place where it was struck; below hang the weights that keep the
wires taut, double pendulums, one for each. A black-figure vase, which he would have liked to play as a record.
"""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

CLAY, BLACK, WHITE, WINE = col("#cf6f35"), col("#17110f"), col("#f1e2c6"), col("#7c2a22")
N = 58
LEFT, RIGHT, LOW, HIGH = 330.0, 794.0, 372.0, 872.0
MODES = 7


def motion(rng):
    s = Scene(g=8.0, d=0.01, half=5.4)
    top = s.node((0, 5.4), 0.1)
    s.drive[top] = _sway(rng, 0.05, 0.02, 0.4, 0.8)
    s.pendulum(top, 0.4, rng.uniform(0.5, 1.0), (0.1, 0.1), 0)
    q = s.node((0, 6.6), 0.1)
    s.edge(top, q, 20, "hide")
    s.seed = int(rng.integers(1 << 30))
    return s


def ground(st):
    T, dice = st.T, np.random.default_rng(st.s.seed)
    st.x = np.linspace(LEFT, RIGHT, N)
    st.long = HIGH - LOW
    # throws: each is a small shower of curved tracks
    st.throw = []
    when = 1.0
    while when < 14.2:
        st.throw.append(when)
        when += dice.uniform(0.75, 1.35) if when < 9 else dice.uniform(0.35, 0.7)
    st.track = []
    for w in st.throw:
        for _ in range(int(dice.integers(2, 6))):
            a = dice.uniform(-0.55, 0.35)
            bend = dice.choice([-1, 1]) * dice.uniform(0.0004, 0.0036)
            s = np.linspace(0, 900, 90)
            z = 196 + 800j + np.cumsum(np.exp(1j * (a + bend * s))) * (s[1] - s[0])
            st.track.append((w + 0.12, z, dice.uniform(1500, 2600)))
    # each wire: overtones that ring and die, and pull at the neighbours
    n = np.arange(1, MODES + 1)
    q, v = np.zeros((MODES, N)), np.zeros((MODES, N))
    base = np.linspace(13, 21, N)  # drawn slowly enough to be seen
    om = n[:, None] * base[None]
    hits = []
    for w, z, speed in st.track:
        d = np.abs(np.r_[0, np.cumsum(np.abs(np.diff(z)))])
        for k in range(N):
            c = np.where((z.real[:-1] - st.x[k]) * (z.real[1:] - st.x[k]) <= 0)[0]
            for i in c[:2]:
                if LOW < z[i].imag < HIGH:
                    hits.append(
                        (w + d[i] / speed, k, (z[i].imag - LOW) / st.long, dice.choice([-1, 1]))
                    )
    hits.sort()
    st.hits = hits
    st.q = np.zeros((T, MODES, N))
    pull = np.zeros((T, N))
    j, sub, h = 0, 10, 1 / 240
    for f in range(T):
        st.q[f] = q
        for i in range(sub):
            t = f / 24 + i * h
            while j < len(hits) and hits[j][0] <= t:
                _, k, s, sign = hits[j]
                v[:, k] += sign * 190 * np.sin(np.pi * n * s) / n**0.4
                pull[f, k] += 1
                j += 1
            p = np.pad(q, ((0, 0), (1, 1)), mode="edge")
            v = v + h * (
                -om * om * q + 16 * (p[:, 2:] - 2 * q + p[:, :-2]) - (0.9 + 0.5 * n[:, None]) * v
            )
            q = q + h * v
    st.s = np.linspace(0, 1, 34)
    st.wave = np.sin(np.pi * n[:, None] * st.s)
    t = np.arange(T)[:, None] / 24
    kick = (
        26
        * np.sin(2 * np.pi * np.arange(N) * 0.618)
        * np.minimum(pull + np.roll(pull, 1, 0) + np.roll(pull, 2, 0), 2)
    )
    st.bob = dangle(
        np.repeat((st.x + 1j * (LOW - 14))[None], T, 0),
        dice.uniform(-0.25, 0.25, (2, N)),
        (26, 24),
        0.0,
        g=9.0,
        drag=0.03,
        px=50,
        extra=kick,
    )
    st.owl = dice.permutation(5)
    im = np.ones((W, W, 3)) * CLAY * (1 + 0.05 * noise(3, 100) + 0.035 * noise(4, 12))[..., None]
    y, x = np.mgrid[0:W, 0:W] / W
    im = im * (1.06 - 0.42 * (abs(x - 0.46) ** 2.4) * 2)[..., None]
    sh = Sheet(_byte(np.clip(im, 0, 1)))
    for y0, up in ((1000, 1), (92, -1)):  # a meander above and below, tongues beyond it
        sh.fill([1j * (y0 - 8), W + 1j * (y0 - 8), W + 1j * (y0 + 58), 1j * (y0 + 58)], BLACK)
        for k in range(-1, 19):
            p = 60 * k + 1j * y0
            sh.line(
                p + np.array([2 + 4j, 2 + 46j, 48 + 46j, 48 + 16j, 20 + 16j, 20 + 30j, 34 + 30j]),
                6,
                CLAY,
                cap="butt",
            ), sh.line(p + np.array([2 + 4j, 62 + 4j]), 6, CLAY)
    for k in range(37):
        sh.fill(
            loop(
                [
                    30 * k + 3 + 0j,
                    30 * k + 27,
                    30 * k + 25 + 52j,
                    30 * k + 15 + 70j,
                    30 * k + 5 + 52j,
                ],
                24,
            ),
            BLACK if k % 2 else WINE,
        )
    sh.line([0 + 196j, W + 196j], 9, BLACK), sh.line([0 + 182j, W + 182j], 3, BLACK)
    return sh.image


def _cut(sh, z, w=3.0, c=CLAY):
    """A line scratched through the black glaze."""
    sh.line(z, w, c)


def _zeus(sh, st, f, t):
    u = max([1 - (t - w) / 0.45 for w in st.throw if 0 <= t - w < 0.45], default=0)
    back = max([1 - (w - t) / 0.4 for w in st.throw if 0 < w - t < 0.4], default=0)
    q = 128 + 400j
    P = lambda *v: np.array([q + x + 1j * y for x, y in v])
    a = 20 * u - 10 * back
    for s, x in ((-1, -52), (1, 66)):
        z = curve(P((8 * s, 16), (x * 0.9, -76), (x - 14, -188)), 14)
        sh.tape(
            z, np.interp(np.linspace(0, 1, 14), [0, 0.35, 0.5, 0.7, 1], [62, 48, 34, 38, 17]), BLACK
        ), sh.fill(P((x - 26, -204), (x + 30, -204), (x + 24, -194), (x - 8, -182)), BLACK)
        _cut(sh, curve(P((x * 0.9 - 9, -72), (x * 0.9, -84), (x * 0.9 + 10, -73)), 6))
    sh.fill(
        loop(
            P(
                (-44, 10),
                (-52, 100),
                (-36 + a, 196),
                (44 + a, 200),
                (54, 100),
                (46, 6),
                (30, -52),
                (-34, -50),
            ),
            44,
        ),
        BLACK,
    )
    for i in range(6):  # folds of his chiton, red between white dots
        sh.fill(
            P((-32 + 12 * i, 40), (-25 + 12 * i, 40), (-30 + 14 * i, -46), (-40 + 14 * i, -46)),
            WINE if i % 2 else BLACK,
        ), _cut(sh, P((-32 + 12 * i, 40), (-40 + 14 * i, -46)), 2.4)
    _cut(sh, curve(P((-46, 46), (0, 38), (50, 46)), 10), 4, WHITE)
    for i in range(7):
        sh.dot(P((-30 + 11 * i + 0.4 * a, 150 - 12 * i))[0], 3.4, WHITE)
    h = P((20 + a, 248))[0]
    H = lambda *v: np.array([h + x + 1j * y for x, y in v])
    sh.fill(
        loop(
            H(
                (-30, -20),
                (-34, 20),
                (-10, 40),
                (18, 36),
                (28, 14),
                (44, 0),
                (30, -6),
                (32, -18),
                (10, -40),
            ),
            50,
        ),
        BLACK,
    )
    sh.fill(loop(H((-2, -14), (32, -16), (44, -58), (18, -46)), 24), BLACK), sh.fill(
        loop(H((-34, 22), (-46, -10), (-52, -62), (-32, -70), (-22, -20)), 24), BLACK
    )
    for i in range(5):
        _cut(sh, curve(H((-42 + 4 * i, -4), (-46 + 5 * i, -34), (-46 + 5 * i, -62)), 8), 2.2)
        _cut(sh, curve(H((4 + 6 * i, -18), (12 + 6 * i, -34), (20 + 5 * i, -46)), 6), 2.2)
    sh.fill(oval(h + 13 + 10j, 9, 5), CLAY), sh.dot(h + 15 + 10j, 3.4, BLACK), _cut(
        sh, H((2, 21), (28, 20)), 3
    ), _cut(sh, H((20, -14), (32, -15)), 2.6)
    for i in range(7):
        sh.fill(
            loop(H((-32 + 9 * i, 25 + 1.5 * i), (-36 + 9 * i, 40 + i), (-24 + 9 * i, 33 + i)), 10),
            WINE,
        )
    # the arm with the thunderbolt
    g = np.exp(1j * (2.5 - 2.3 * max(u, 0) + 0.35 * back))
    e = P((-24 + a, 180))[0]
    m = e + 78 * g
    hand = m + 72 * g * np.exp(-1j * (0.9 - 1.0 * u))
    sh.tape(curve([e, m, hand], 14), np.linspace(44, 20, 14), BLACK), sh.dot(hand, 14, BLACK)
    d = np.exp(1j * (0.25 - 0.5 * u))
    if u < 0.75:
        for s in (-1, 1):
            for c in (-0.4, 0, 0.4):
                z = hand + s * d * np.array(
                    [4, 26 * np.exp(1j * c), 44 * np.exp(0.6j * c), 66 * np.exp(0.2j * c)]
                )
                sh.line(z, 9, BLACK), sh.line(z, 3.5, WHITE)
    sh.tape(
        curve([P((36 + a, 176))[0], P((92 + a, 142))[0], P((136, 176))[0]], 12),
        np.linspace(38, 17, 12),
        BLACK,
    ), sh.dot(P((140, 180))[0], 12, BLACK)


def _charpak(sh, st, f, t):
    """A broad face, white hair combed back from a high forehead, deep folds, a cord tie with a silver clasp, and here a wreath."""
    q = 930 + 432j
    P = lambda *v: np.array([q + x + 1j * y for x, y in v])
    sh.fill(P((-60, -96), (120, -96), (120, -110), (-60, -110)), BLACK)  # his stool
    for x in (-46, 104):
        sh.line(P((x, -108), (x + (10 if x > 0 else -10), -234)), 13, BLACK)
    sh.fill(
        loop(
            P(
                (-70, -204),
                (-96, -90),
                (-124, -40),
                (-40, -8),
                (-46, 70),
                (-26, 152),
                (60, 158),
                (108, 90),
                (122, -40),
                (112, -104),
                (20, -110),
                (-24, -206),
            ),
            80,
        ),
        BLACK,
    )
    for i in range(7):
        z = curve(P((-28 + 20 * i, 128 - 5 * i), (-34 + 20 * i, 40), (-34 + 22 * i, -84)), 14)
        _cut(sh, z, 2.6)
        if i % 2:
            sh.tape(z[2:] + 9, np.linspace(6, 13, 12), WINE)
    for i in range(6):
        _cut(
            sh,
            curve(P((-112 + 8 * i, -46 - 2 * i), (-88 + 6 * i, -110), (-64 + 6 * i, -196)), 10),
            2.6,
        )
    for i in range(8):
        sh.dot(P((-66 + 5.5 * i, -200))[0], 2.8, WHITE)
    sh.fill(P((-86, -206), (-16, -206), (-18, -192), (-60, -184)), BLACK)
    h = P((4, 232 + 3 * np.sin(1.6 * t)))[0]
    H = lambda *v: np.array([h + x + 1j * y for x, y in v])
    sh.fill(H((-34, -50), (44, -50), (50, -92), (-30, -92)), BLACK)
    # three quarters to the left; his face is left in white, like the faces of women and gods
    sh.fill(loop(H((62, 30), (74, 38), (72, -8), (58, -20)), 18), WHITE, 1, BLACK, 4)
    sh.fill(
        loop(
            H(
                (-58, 44),
                (-66, 8),
                (-62, -34),
                (-36, -72),
                (0, -84),
                (38, -70),
                (62, -30),
                (66, 30),
                (44, 74),
                (-26, 78),
            ),
            60,
        ),
        WHITE,
        1,
        BLACK,
        5,
    )
    sh.fill(
        loop(
            H(
                (-54, 52),
                (-46, 86),
                (-4, 108),
                (48, 98),
                (84, 60),
                (86, 4),
                (74, -34),
                (64, -6),
                (66, 26),
                (48, 44),
                (18, 66),
                (-24, 62),
            ),
            60,
        ),
        WHITE,
        1,
        BLACK,
        5,
    )
    for i in range(6):
        sh.line(
            curve(
                H(
                    (-40 + 13 * i, 68 - 2 * i),
                    (-10 + 14 * i, 90 - 7 * i),
                    (44 + 7 * i, 74 - 17 * i),
                ),
                12,
            ),
            2.8,
            BLACK,
        )
    for i in range(8):  # laurel
        a = 2.75 - 0.36 * i
        c = h + 8 + 24j + 72 * np.cos(a) + 60j * np.sin(a)
        d = np.exp(1j * (a - 1.1))
        sh.fill(
            loop([c, c + 13 * d + 6j * d, c + 28 * d, c + 13 * d - 6j * d], 14), WINE, 1, BLACK, 2.5
        )
    near = max([1 - (t - x[0]) / 0.6 for x in st.hits if 0 <= t - x[0] < 0.6], default=0)
    for x in (-36, 14):
        e = h + x + 14j
        if near > 0.05:  # he plays with his eyes shut
            sh.line(curve([e - 14 + 2j, e - 4j, e + 14 + 2j], 8), 4.5, BLACK)
        else:
            sh.fill(oval(e, 13, 7), CLAY, 1, BLACK, 3), sh.dot(e - 4, 5, BLACK)
        sh.tape(
            curve([e - 18 + 17j, e + 25j + 4j * near, e + 19 + 16j], 10),
            8 * np.sin(np.linspace(0.6, 2.6, 10)),
            BLACK,
        )
        sh.line(curve([e - 11 - 13j, e - 17j, e + 12 - 12j], 8), 2.4, BLACK)
    sh.line(curve(H((-20, 14), (-38, -14), (-32, -26), (-14, -26)), 14), 4.5, BLACK)
    for x0, x1 in ((-46, -54), (10, 28)):
        sh.line(curve(H((x0, -20), (x1, -40), (x1 + 3, -56)), 10), 3.4, BLACK)
    sh.line(curve(H((-38, -47), (-16, -55 - 3 * near), (10, -45 + 5 * near)), 10), 4.5, WINE)
    sh.line(curve(H((-22, -88), (4, -112), (32, -90)), 10), 5, WHITE), sh.dot(
        h + 4 - 116j, 10, WHITE, 1, 1, 0, BLACK, 3
    ), sh.line(H((0, -124), (-6, -164)), 4, WHITE), sh.line(H((8, -124), (14, -164)), 4, WHITE)
    # his fingers on the nearest strings
    for s, y in ((0, 70), (1, -4)):
        w = 12 * np.sin(5.3 * t + 2 * s)
        g = 806 - 10 * s + 1j * (520 + 110 * s + w)
        sh.tape(
            curve([P((-10, 112 - 30 * s))[0], P((-92, 40 + 10 * s))[0], g + 34], 12),
            np.linspace(46, 22, 12),
            BLACK,
        )
        _cut(sh, curve([P((-16, 112 - 30 * s))[0], P((-90, 42 + 10 * s))[0], g + 40], 12)[3:], 2.2)
        for i in range(4):
            sh.line(
                curve(
                    [
                        g + 34 + (8 - 6 * i) * 1j,
                        g + 12 + (16 - 11 * i) * 1j,
                        g - 4 + (9 - 12 * i) * 1j,
                    ],
                    6,
                ),
                7,
                BLACK,
            ), sh.line(
                curve(
                    [
                        g + 34 + (8 - 6 * i) * 1j,
                        g + 12 + (16 - 11 * i) * 1j,
                        g - 4 + (9 - 12 * i) * 1j,
                    ],
                    6,
                ),
                3.5,
                WHITE,
            )


def _owl(sh, q, t, k):
    b = 5 * abs(np.sin(3.1 * t + k))
    q = q + 1j * b
    sh.fill(
        loop([q - 24, q - 30 + 34j, q - 20 + 66j, q + 20 + 66j, q + 30 + 34j, q + 24, q - 8j], 34),
        BLACK,
    )
    turn = 5 * np.sin(1.2 * t + 2 * k)
    for m in (-1, 1):
        sh.dot(q + 11 * m + turn + 50j, 9.5, WHITE), sh.dot(
            q + 11 * m + turn + 50j, 4, BLACK
        ), sh.fill([q + 10 * m + 64j, q + 24 * m + 62j, q + 22 * m + 78j], BLACK)
    sh.fill([q - 4 + turn + 44j, q + 4 + turn + 44j, q + turn + 34j], WINE)
    for i in range(3):
        for j in range(3):
            sh.dot(q - 11 + 11 * j + (27 - 11 * i) * 1j, 2.4, CLAY)
    for m in (-1, 1):
        sh.line([q + 9 * m - 4j, q + 9 * m - 15j - 1j * b], 5, BLACK)


def paint(sh, st, f, t):
    _zeus(sh, st, f, t)
    # the frame: a lyre with horns
    for s, x in ((-1, LEFT - 26), (1, RIGHT + 26)):
        sh.tape(
            curve(
                [
                    x + 1j * (LOW - 24),
                    x + 20 * s + 640j,
                    x + 1j * (HIGH + 14),
                    x + 34 * s + 1j * (HIGH + 74),
                ],
                24,
            ),
            np.linspace(30, 15, 24),
            BLACK,
        )
        sh.ring(x + 14 * s + 1j * (HIGH + 74), 17, 9, BLACK)
    sh.fill(
        [
            LEFT - 60 + 1j * (HIGH + 6),
            RIGHT + 60 + 1j * (HIGH + 6),
            RIGHT + 60 + 1j * (HIGH + 28),
            LEFT - 60 + 1j * (HIGH + 28),
        ],
        BLACK,
    )
    sh.fill(
        [
            LEFT - 46 + 1j * (LOW - 24),
            RIGHT + 46 + 1j * (LOW - 24),
            RIGHT + 46 + 1j * (LOW + 2),
            LEFT - 46 + 1j * (LOW + 2),
        ],
        BLACK,
    )
    for k in range(24):
        sh.dot(LEFT + 20.2 * k + 1j * (HIGH + 17), 4, WHITE), sh.dot(
            LEFT + 20.2 * k + 1j * (LOW - 11), 3.4, CLAY
        )
    y = LOW + st.long * st.s
    amp = st.q[f].T @ st.wave
    loud = np.sqrt((st.q[f] ** 2).sum(0))
    for k in range(N):
        sh.line(
            st.x[k] + amp[k] + 1j * y,
            2.4 + min(0.22 * loud[k], 3.0),
            WHITE if loud[k] > 1.6 else BLACK,
        )
    for w, z, speed in st.track:  # tracks: a bead on every wire they have touched
        u = t - w
        if 0 < u < 1.5:
            n = int(np.clip(u * speed / 10.1, 1, 90))
            y = z[max(0, n - 26) : n + 1]
            y = y[(y.real < RIGHT + 20) & (y.imag > LOW - 10) & (y.imag < HIGH)]
            if u < 0.55 and len(y) > 1:
                sh.line(y, 6, BLACK), sh.line(y, 3, WHITE)
    for when, k, s, _ in st.hits:
        u = t - when
        if 0 < u < 1.4:
            sh.dot(
                st.x[k] + 1j * (LOW + st.long * s),
                6.5 * (1 - u / 1.4) + 1.5,
                WINE,
                1,
                1,
                0,
                WHITE,
                1.6,
            )
    for k in range(N):
        a, b, c = st.bob[:, f, k]
        sh.line([a, b, c], 2.6, BLACK), sh.dot(b, 4, BLACK), sh.fill(
            loop([c + 5j, c + 7 - 8j, c - 17j, c - 7 - 8j], 14), BLACK if k % 2 else WINE
        )
    _charpak(sh, st, f, t)
    for k in range(5):
        _owl(sh, 330 + 108 * k + 206j, t, k)


def finish():
    n = (1 + 0.035 * noise(8, 0.9) + 0.03 * noise(9, 9)).astype(np.float32)[..., None]
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * n, 0, 1))
