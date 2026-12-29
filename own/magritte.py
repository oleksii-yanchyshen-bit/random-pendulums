"""It rains gentlemen in bowler hats, quietly, each on a thread, with legs for a double pendulum. One of them stands close to us with
an apple before his face; the apple is a pendulum too, and whenever it swings aside one could see what he looks like.
One sees a bird, the sky, another apple. Smooth oil, as he painted it."""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

SKY, PALE, CLOUD = col("#6f9cc4"), col("#c3d8e6"), col("#f7f5ef")
COAT, DARK, SHIRT, TIE = col("#2b2d33"), col("#121317"), col("#ece9e0"), col("#8c1f22")
SKIN, APPLE, STEM = col("#d8a883"), col("#6fa53a"), col("#4a3420")
WALL, ROOF = col("#b9a58c"), col("#8a4b3a")
N = 34
HEAD = 540 + 470j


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
    t = np.arange(T)[:, None] / 24
    st.size = np.repeat([0.50, 0.68, 0.92], (14, 12, 8))
    x = np.concatenate(
        [np.linspace(30, 1050, 14), np.linspace(-10, 1090, 12), np.linspace(20, 1060, 8)]
    )
    x = x + dice.uniform(-26, 26, N)
    rest = np.concatenate(
        [dice.uniform(560, 1010, 14), dice.uniform(430, 990, 12), dice.uniform(330, 960, 8)]
    )
    rest = np.where((abs(x - 540) < 230) & (rest < 780), rest + 260, rest)
    late = dice.uniform(-0.6, 2.4, N)
    u = np.maximum(t - late, 0)  # they come down on springs
    y = rest + 900 * np.exp(-1.3 * u) * np.cos(3.1 * u)
    gust = 1 + 1.4 * np.exp(-(((t - 6.5) / 1.6) ** 2)) + 1.8 * np.exp(-(((t - 11) / 1.5) ** 2))
    lean = 0.17 * gust * np.sin(1.9 * t + x / 260 + 0.3 * dice.normal(size=N))
    st.lean = lean
    long = 340 * st.size
    st.hat = x + 1j * (y + long) - 1j * long * np.exp(1j * lean)
    st.top = x + 1j * (y + long + 900)
    e = np.exp(1j * lean)
    s = st.size
    hook = np.concatenate(
        [st.hat + e * s * r for r in (-15 - 150j, 15 - 150j, -34 - 72j, 34 - 72j, -58j * 0 - 26j)],
        1,
    )
    m = hook.shape[1]
    b = np.stack([dice.uniform(-1, 1, m), dice.uniform(-1.4, 1.4, m)])
    st.limb = np.zeros((3, T, m), complex)
    for size in np.unique(s):  # everybody has legs to his measure
        w = np.tile(s, 5) == size
        st.limb[:, :, w] = dangle(
            hook[:, w],
            b[:, w],
            (40 * size, 38 * size),
            dice.uniform(-2, 2, (2, w.sum())),
            g=9.0,
            drag=0.05,
            px=80 * size,
        )
    # the great apple, on a double pendulum from the brim
    a = np.array([[0.25], [0.3]]) * dice.choice((-1, 1))
    push = np.where(t > 1.0, 4.3 * np.sin(np.sqrt(9.0 / 1.75) * t * 1.04), 0)
    top = np.full((T, 1), HEAD + 260j)
    st.apple = dangle(top, a, (100, 160), 0.0, g=9.0, drag=0.10, px=150, extra=push)[:, :, 0]
    # what is behind it changes only while nobody can see
    off = abs(st.apple[2] - HEAD - 0j)
    st.what = np.zeros(T, int)
    seen, now = False, 0
    for f in range(T):
        if off[f] > 175:
            seen = True
        elif off[f] < 60 and seen:
            now, seen = now + 1, False
        st.what[f] = now
    v = np.linspace(0, 1, W)[:, None, None]
    im = np.ones((W, W, 3)) * (SKY * (1 - v) + PALE * v)
    c = np.clip((noise(11, 70, 34) - 0.45) * 0.9, 0, 1)[..., None] ** 0.8
    lit = np.clip(0.88 + 0.10 * noise(12, 22), 0.7, 1.0)[..., None]
    im = im * (1 - c) + CLOUD * lit * c
    sh = Sheet(_byte(im))
    for k in range(9):  # a street
        x0, high = -20 + 128 * k, 190 + 34 * ((k * 5) % 4)
        sh.fill(
            [x0, x0 + 128, x0 + 128 + 1j * high, x0 + 1j * high], WALL * (0.86 + 0.07 * (k % 3))
        )
        sh.fill(
            [
                x0 - 6 + 1j * high,
                x0 + 134 + 1j * high,
                x0 + 110 + 1j * (high + 52),
                x0 + 18 + 1j * (high + 52),
            ],
            ROOF * (0.8 + 0.1 * (k % 3)),
        )
        for i in range(3):
            for r in range(int(high // 66)):
                q = x0 + 26 + 38 * i + 1j * (high - 52 - 66 * r)
                sh.fill(
                    [q - 9 - 16j, q + 9 - 16j, q + 9 + 16j, q - 9 + 16j],
                    col("#4a5566"),
                    1,
                    SHIRT,
                    3,
                )
    return sh.image


def _fruit(sh, q, r, rot=0.0):
    e = np.exp(1j * rot)
    a = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    dent = 1 - 0.15 * np.exp(-(((a - np.pi / 2) / 0.30) ** 2))
    dent -= 0.05 * np.exp(-(((a - 1.5 * np.pi) / 0.25) ** 2))
    z = q + r * e * dent * ((1.0 + 0.05 * np.sin(a)) * np.cos(a) + 0.95j * np.sin(a))
    sh.volume(z, APPLE, 0.9, col("#1f3d12"), col("#d9ec9a"))
    sh.tape(
        curve(q + r * e * np.array([0.74j, 0.05 + 1.0j, 0.18 + 1.22j]), 10),
        np.linspace(0.07, 0.11, 10) * r,
        STEM,
    )
    sh.fill(
        loop(q + r * e * np.array([0.10 + 1.02j, 0.42 + 1.26j, 0.86 + 1.18j, 0.50 + 0.98j]), 20),
        APPLE * 0.75,
    )


def _man(sh, st, f, k):
    q, e, s = st.hat[f, k], np.exp(1j * st.lean[f, k]), st.size[k]
    j = st.limb[:, f]
    fade = (0.42, 0.22, 0.0)[(s > 0.6) * 1 + (s > 0.8) * 1]
    C = lambda c: c + (PALE - c) * fade
    P = lambda *v: q + e * s * np.array([x + 1j * y for x, y in v])
    sh.line([st.top[f, k], q + 20j * s * e], 1.6, C(DARK), 0.7)
    for i in (0, 1):
        z = curve(j[:, i * N + k], 10)
        sh.line(z, 25 * s, C(COAT))
        d = 1 if i else -1
        sh.fill(
            loop(
                [
                    z[-1] - 9 * s,
                    z[-1] + 9j * s,
                    z[-1] + 22 * d * s - 4j * s,
                    z[-1] + 20 * d * s - 11j * s,
                    z[-1] - 9j * s,
                ],
                16,
            ),
            C(DARK),
        )
    for i in (2, 3):
        z = curve(j[:, i * N + k], 10)
        sh.line(z, 21 * s, C(COAT * 0.9)), sh.dot(z[-1], 9 * s, C(SKIN))
    sh.fill(
        loop(
            P(
                (-38, -66),
                (0, -54),
                (38, -66),
                (42, -120),
                (48, -172),
                (0, -176),
                (-48, -172),
                (-42, -120),
            ),
            40,
        ),
        C(COAT),
    )
    sh.fill(P((-11, -58), (11, -58), (0, -98)), C(SHIRT)), sh.fill(
        P((-4, -62), (4, -62), (3, -92), (-3, -92)), C(TIE)
    )
    sh.line(P((0, -100), (0, -172)), 2.5 * s, C(DARK))
    sh.fill(oval(P((0, -28))[0], 21 * s, 27 * s, st.lean[f, k]), C(SKIN))
    sh.fill(loop(P((-22, -10), (-22, 12), (0, 24), (22, 12), (22, -10), (0, -6)), 30), C(DARK))
    sh.fill(oval(P((0, -10))[0], 34 * s, 7 * s, st.lean[f, k]), C(DARK))
    z = j[1, 4 * N + k]
    sh.dot(0.5 * (z + P((0, -34))[0]), 13 * s, C(APPLE), 1, 0.95), sh.dot(
        0.5 * (z + P((0, -34))[0]) + (-4 + 5j) * s, 4 * s, C(col("#cfe58a"))
    )


def _behind(sh, st, f, t):
    """What can be seen in the place of a face."""
    what = st.what[f]
    q = HEAD
    P = lambda *v: [q + x + 1j * y for x, y in v]
    oval_ = loop(
        P(
            (-116, 60),
            (-108, -50),
            (-66, -132),
            (0, -160),
            (66, -132),
            (108, -50),
            (116, 60),
            (0, 110),
        ),
        70,
    )
    for m in (-1, 1):
        sh.volume(
            loop(
                P((112 * m, 34), (134 * m, 40), (136 * m, -8), (118 * m, -42), (106 * m, -30)), 30
            ),
            SKIN,
            0.6,
        )
    if what % 4 == 0 and what:
        what = 4
    if what in (0, 3, 4) or what > 4:  # Magritte himself: heavy lids, a long straight mouth
        sh.volume(oval_, SKIN, 0.55, SKIN * 0.42, col("#f2cfae"))
        sleepy = 0.5 + 0.5 * np.sin(1.1 * t)
        for m in (-1, 1):
            z = q + 46 * m + 22j
            sh.glow(oval(z, 32, 21), SKIN * 0.62, 7, 0.8)
            sh.fill(oval(z, 24, 13), col("#f3eee4")), sh.dot(
                z + 7 * np.sin(1.7 * t), 10, col("#3a4a58")
            ), sh.dot(z + 7 * np.sin(1.7 * t), 5, DARK)
            lid = 5 + 9 * sleepy
            sh.fill(
                loop(
                    [
                        z - 27 + 2j,
                        z - 14 + 17j,
                        z + 14 + 17j,
                        z + 27 + 2j,
                        z + 14 + (15 - lid) * 1j,
                        z - 14 + (15 - lid) * 1j,
                    ],
                    24,
                ),
                SKIN * 0.88,
            )
            sh.tape(
                curve([z - 32 + 25j, z + 33j, z + 32 + 25j], 14),
                9 * np.sin(np.linspace(0.4, 2.8, 14)) + 3,
                col("#5a4a40"),
            )
            sh.line(curve([z - 22 - 22j, z - 30j, z + 22 - 21j], 10), 4, SKIN * 0.66)
            sh.line(
                curve([q + 26 * m - 40j, q + 52 * m - 64j, q + 54 * m - 100j], 10), 5, SKIN * 0.62
            )
        sh.volume(
            loop(
                P(
                    (-10, 24),
                    (10, 24),
                    (16, -30),
                    (27, -44),
                    (12, -56),
                    (-12, -56),
                    (-27, -44),
                    (-16, -30),
                ),
                30,
            ),
            SKIN * 1.04,
            0.8,
            SKIN * 0.55,
            col("#f7d8ba"),
        )
        sh.line(curve(P((-42, -88), (-10, -84), (12, -87), (42, -86)), 12), 7, col("#8c4a40"))
        sh.line(curve(P((-24, -104), (0, -110), (24, -104)), 10), 4, SKIN * 0.66)
    elif what == 1:  # the sky goes on
        sh.fill(oval_, PALE)
        for x, y, r in (
            (-50, 30, 34),
            (-14, 46, 42),
            (30, 34, 34),
            (-20, -70, 26),
            (16, -62, 34),
            (50, -76, 24),
        ):
            sh.glow(oval(q + x + 1j * y + 6 * np.sin(0.8 * t), 1.5 * r, 0.7 * r), CLOUD, 7)
    else:  # an apple with a smaller apple before it, naturally
        sh.fill(oval_, COAT * 1.25)
        flap = 26 * np.sin(8 * t)  # and a dove
        sh.volume(
            loop(
                P((-60, -36), (-10, -10), (40, 4), (74, 22), (54, -20), (10, -56), (-40, -58)), 40
            ),
            CLOUD,
            0.8,
            col("#8a98a8"),
        )
        for m in (0, 1):
            sh.volume(
                loop(
                    P(
                        (-12, -20),
                        (-40 + 24 * m, 40 + flap),
                        (-64 + 40 * m, 84 + 1.4 * flap),
                        (0 + 30 * m, 40 + flap),
                        (26, -4),
                    ),
                    30,
                ),
                CLOUD * (0.92 + 0.08 * m),
                0.6,
                col("#8a98a8"),
            )
        sh.dot(q + 58 + 14j, 4, DARK), sh.fill(P((72, 24), (92, 16), (74, 14)), col("#e0a040"))


def paint(sh, st, f, t):
    for k in range(N):
        _man(sh, st, f, k)
    q = HEAD + 2j * np.sin(1.2 * t)
    P = lambda *v: [q + x + 1j * y for x, y in v]
    sh.volume(
        loop(
            P(
                (-420, -480),
                (-350, -290),
                (-190, -214),
                (-70, -170),
                (70, -170),
                (190, -214),
                (350, -290),
                (420, -480),
                (0, -560),
            ),
            90,
        ),
        COAT,
        0.7,
        DARK,
        col("#6a6f7a"),
    )
    sh.fill(P((-78, -164), (78, -164), (0, -400)), SHIRT)
    sh.volume(
        P((-20, -176), (20, -176), (28, -214), (22, -400), (0, -430), (-22, -400), (-28, -214)),
        TIE,
        0.6,
    )
    for m in (-1, 1):
        sh.volume(
            P((70 * m, -156), (150 * m, -200), (104 * m, -300), (10 * m, -440), (0, -430)),
            COAT * 1.12,
            0.5,
            DARK,
            col("#6a6f7a"),
        )
        sh.fill(P((18 * m, -178), (80 * m, -146), (92 * m, -206)), CLOUD)
    sh.volume(P((-54, -110), (54, -110), (62, -178), (0, -196), (-62, -178)), SKIN * 0.8, 0.5)
    _behind(sh, st, f, t)
    hat = loop(
        P((-128, 74), (-132, 150), (-96, 222), (0, 250), (96, 222), (132, 150), (128, 74), (0, 58)),
        80,
    )
    sh.volume(hat, COAT, 0.8, DARK, col("#7a7f8a"))
    sh.fill(loop(P((-130, 78), (0, 60), (130, 78), (130, 108), (0, 92), (-130, 108)), 50), DARK)
    sh.volume(
        loop(
            P(
                (-206, 86),
                (-150, 60),
                (0, 40),
                (150, 60),
                (206, 86),
                (150, 86),
                (0, 70),
                (-150, 86),
            ),
            80,
        ),
        COAT * 1.1,
        0.7,
        DARK,
        col("#7a7f8a"),
    )
    a, b, c = st.apple[:, f]
    sh.line(curve([a - 190j, 0.5 * (a + b) - 60j, c + 118j], 14), 3, DARK)
    sh.glow(oval(c + 14 - 18j, 104, 98), DARK, 16, 0.35)
    _fruit(sh, c, 118, np.angle(1j * (b - c) / 1j) - np.pi / 2)


def finish():
    y, x = np.mgrid[0:W, 0:W]
    weave = (
        1 + 0.012 * np.sin(x * np.pi / 2) + 0.012 * np.sin(y * np.pi / 2) + 0.012 * noise(3, 1.0)
    ).astype(np.float32)[..., None]
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * weave, 0, 1))
