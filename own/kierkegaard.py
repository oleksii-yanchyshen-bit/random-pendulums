"""Kierkegaard signed his books with a dozen other names, each of whom believed something else, and begged his readers
not to take them for him. So here they hang: Danish jumping jacks of cut paper, a dozen authors with one
face, and every arm and leg is a double pendulum. He himself is pulled by a string like the rest, until it
is cut. All reason says that he falls now. He does not, and goes on dancing."""

import numpy as np

from artists import loop, noise, oval, _byte
from oscillators import dangle, hang, swarm
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

GROUND, SHADOW = col("#f3d6b3"), col("#8d5b46")
INK, SKIN, WHITE = col("#1b2340"), col("#fbe3cc"), col("#fdf8ec")
RED, BLUE, GREEN, GOLD, PINK, TEAL = (
    col(c) for c in ("#d92f2b", "#1f58b0", "#2b8a4b", "#f2b41e", "#ea7f9b", "#1d9a9a")
)
CUT = 6.6
SPOTS = [x + 1j * y for y in (1030, 690, 350) for x in (105, 300, 780, 975)] + [540 + 270j]
SMALL, BIG = 0.60, 1.30


def motion(rng):
    s = Scene(g=8.0, d=0.01, half=5.4)
    top = s.node((0, 5.4), 0.1)
    s.drive[top] = _sway(rng, 0.05, 0.02, 0.4, 0.8)
    s.pendulum(top, 0.4, rng.uniform(0.5, 1.0), (0.1, 0.1), 0)
    q = s.node((0, 6.6), 0.1)
    s.edge(top, q, 20, "hide")
    s.seed = int(rng.integers(1 << 30))
    return s


JOINTS = (
    (-44, 34),
    (44, 34),
    (-24, -62),
    (24, -62),
)  # shoulders and hips, from the middle of the coat


def ground(st):
    T, dice = st.T, np.random.default_rng(st.s.seed)
    n = len(SPOTS)
    size = np.full(n + 1, SMALL)
    size[-1] = BIG
    hooks = np.array([*SPOTS, 540 + 1130j])
    rope = np.array([62.0] * n + [395.0])
    top = np.repeat(hooks[None], T, 0)
    tug = np.zeros((T, n + 1), complex)  # somebody pulls the string
    for k in range(n + 1):
        t = dice.uniform(0.2, 1.4)
        while t < 15:
            i = int(24 * t)
            tug[i : i + 3, k] += (dice.uniform(16, 30) * 1j + dice.uniform(-14, 14)) * (
                1 if k < n else 0.8
            )
            t += dice.uniform(1.2, 2.3)
    a = np.stack([dice.uniform(-0.5, 0.5, n + 1), dice.uniform(-0.4, 0.4, n + 1)])
    body = np.zeros((T, 2, n + 1))
    push = dice.uniform(-1.5, 1.5, (2, n + 1))
    for i in (slice(0, n), slice(n, n + 1)):  # the string, and the coat that turns under it
        l = (rope[i][0] / 100, 1.1 * size[i][0])
        body[:, :, i] = swarm(T, a[:, i], push[:, i], l, 9.0, 0.30, 1.0, 0.4 * tug[:, i])
    neck, mid = hang(top, body, rope, 110 * size)
    turn = np.exp(1j * body[:, 1])
    if T > int(24 * CUT):  # his string is cut: a short fall, and then nothing holds him
        c = int(24 * CUT)
        u = np.arange(T - c) / 24
        drop = -190 * (1 - np.exp(-3 * u) * np.cos(5 * u)) + 150 * (1 - np.exp(-0.5 * u))
        float_ = 60 * np.sin(1.3 * u) * (1 - np.exp(-u)) + 1j * (drop + 26 * np.sin(2.1 * u))
        spin = (
            body[c, 1, -1]
            + 0.5 * np.sin(1.1 * u)
            + 2
            * np.pi
            * np.clip((u - 2.6) / 1.6, 0, 1) ** 2
            * (3 - 2 * np.clip((u - 2.6) / 1.6, 0, 1))
        )
        turn[c:, -1] = np.exp(1j * spin)
        mid[c:, -1] = mid[c, -1] + float_
        neck[c:, -1] = mid[c:, -1] + 1j * 110 * BIG * turn[c:, -1]
    st.neck, st.mid, st.turn, st.size, st.hooks = neck, mid, turn, size, hooks
    root = np.concatenate([mid + size * turn * (x + 1j * y) for x, y in JOINTS], 1)
    m = n + 1
    every = np.tile(size, 4)
    b = np.stack([dice.uniform(-2.4, 2.4, 4 * m), dice.uniform(-2.8, 2.8, 4 * m)])
    v = dice.uniform(-5, 5, (2, 4 * m))
    j = np.zeros((3, T, 4 * m), complex)
    for wide in (SMALL, BIG):
        i = np.arange(4 * m)[every == wide]
        j[:, :, i] = dangle(
            root[:, i], b[:, i], (62 * wide, 58 * wide), v[:, i], g=7.0, drag=0.05,
            px=100 * max(wide, 0.6), extra=np.tile(tug, 4)[:, i], steps=14,
        )  # fmt: skip
    st.limbs = [j[:, :, np.arange(4) * m + k] for k in range(m)]
    im = np.ones((W, W, 3)) * GROUND * (1 + 0.018 * noise(3, 1.2) + 0.012 * noise(4, 8))[..., None]
    st.grain = (1 + 0.03 * noise(6, 0.9)).astype(np.float32)[..., None]
    from artists import Sheet

    sh = Sheet(_byte(im))
    for y in (
        1046,
        696,
        346,
    ):  # shelves the strings hang from; hearts and stars cut out of the edge
        for a, b in ((-10, 385), (695, W + 10)):
            x = np.arange(a, b + 1, 36)
            z = [
                a + 1j * (y + 46),
                *[v + 1j * (y - (14 if i % 2 else 0)) for i, v in enumerate(x)],
                b + 1j * (y + 46),
            ]
            _paper(sh, z, INK)
            for i, v in enumerate(x[:-1]):
                sh.dot(v + 18 + 1j * (y + 24), 6, GROUND)
    return sh.image


def _paper(sh, z, c, lift=7):
    z = np.asarray(z, complex)
    sh.fill(z + lift * (0.7 - 1j), SHADOW, 0.5)
    sh.fill(z, c)


def _pin(sh, q, k):
    sh.dot(q, 9 * k + 3, GOLD, 1, 1, 0, SHADOW, 2)


def _head(sh, q, e, who, t, stare):
    """The drawing by his cousin: a storm of hair, side whiskers, wide eyes, a long nose, a high collar."""
    k = abs(e)
    P = lambda *v: [q + e * (x + 1j * y) for x, y in v]
    c = lambda *v: loop(P(*v), 70)
    hair = (col("#7a4a24"), INK)[who % 2] if who < 13 else col("#7a4a24")
    # collar up to the ears
    for m in (-1, 1):
        _paper(sh, P((4 * m, -8), (58 * m, 40), (66 * m, 0), (40 * m, -26)), WHITE, 4 * k)
    _paper(
        sh,
        c((-40, 92), (-44, 50), (-30, 18), (0, 2), (30, 18), (44, 50), (40, 92), (0, 118)),
        SKIN,
        5 * k,
    )
    wave = 5 * np.sin(2.4 * t + who)
    _paper(
        sh,
        c(
            (-46, 62),
            (-64, 84),
            (-60, 112),
            (-76, 128),
            (-44, 146),
            (-22 + wave, 172),
            (8, 158),
            (36 + wave, 176),
            (52, 146),
            (74, 134),
            (60, 108),
            (66, 84),
            (46, 62),
            (42, 92),
            (14, 104),
            (-10, 98),
            (-38, 100),
        ),
        hair,
        5 * k,
    )
    for a in (-1, 0, 1):  # cuts of the scissors in the hair
        sh.fill(
            c((-30 + 28 * a, 118), (-20 + 30 * a, 144), (6 + 30 * a, 150), (-12 + 30 * a, 134)),
            GROUND,
        )
    for m in (-1, 1):
        sh.fill(P((44 * m, 66), (47 * m, 34), (33 * m, 22), (36 * m, 58)), hair)
        z = P((19 * m, 66))[0]
        sh.fill(oval(z, 14 * k, (12 + 3 * stare) * k, np.angle(e)), WHITE)
        sh.dot(z + 4 * k * np.exp(1j * (1.7 * t + who)) * (1 - stare), 7 * k, INK)
        sh.fill(c((8 * m, 84), (22 * m, 92), (35 * m, 82), (21 * m, 86)), hair)
    sh.fill(P((-3, 66), (4, 66), (11, 38), (-7, 38)), col("#eaa987"))
    sh.fill(c((-13, 27), (0, 31), (13, 27), (0, 19 - 7 * stare)), RED)
    hats = who % 7 if who < 13 else 0
    if hats == 0:  # his own tall hat
        _paper(sh, P((-62, 128), (62, 128), (62, 140), (-62, 140)), INK, 4 * k)
        _paper(sh, P((-42, 138), (42, 138), (50, 226), (-50, 226)), INK, 4 * k)
        sh.fill(P((-43, 146), (43, 146), (45, 162), (-45, 162)), RED)
    elif hats == 1:  # John of the Silence, a monk
        _paper(
            sh,
            c(
                (-66, 40),
                (-72, 120),
                (0, 196),
                (72, 120),
                (66, 40),
                (50, 104),
                (0, 134),
                (-50, 104),
            ),
            col("#6e4a2f"),
            4 * k,
        )
    elif hats == 2:  # a judge
        for m in (-1, 1):
            for y in (110, 80, 50):
                _paper(sh, oval(P((56 * m, y))[0], 21 * k, 17 * k), WHITE, 3 * k)
        _paper(
            sh, c((-52, 108), (-30, 158), (0, 166), (30, 158), (52, 108), (0, 122)), WHITE, 3 * k
        )
    elif hats == 3:  # the hermit who won
        _paper(
            sh,
            P((-48, 128), (-58, 190), (-26, 158), (0, 200), (26, 158), (58, 190), (48, 128)),
            GOLD,
            4 * k,
        )
    elif hats == 4:  # a fool
        for m in (-1, 1):
            tip = P((92 * m, 150 + 14 * np.sin(5 * t + who + m)))[0]
            _paper(
                sh,
                loop([*P((0, 128), (50 * m, 124)), tip, P((30 * m, 182))[0]], 40),
                RED if m > 0 else GREEN,
                4 * k,
            )
            sh.dot(tip, 12 * k, GOLD)
    elif hats == 5:  # a sleeper
        tip = P((86 + 12 * np.sin(4 * t), 96))[0]
        _paper(
            sh, loop([*P((-50, 124), (-20, 190), (50, 184)), tip, P((50, 126))[0]], 50), BLUE, 4 * k
        )
        sh.dot(tip, 15 * k, WHITE)
    else:  # the bookbinder
        for m in (-1, 1):
            sh.line(oval(P((19 * m, 66))[0], 19 * k, 19 * k, 0, True), 5 * k, INK)
        sh.line(P((-2, 66), (2, 66)), 5 * k, INK)


COATS = (RED, BLUE, GREEN, GOLD, TEAL, PINK, INK, BLUE, RED, TEAL, GOLD, GREEN, PINK, RED)


def _jack(sh, st, f, t, k):
    size, w = st.size[k], st.turn[f, k]
    e = size * w
    mid, neck = st.mid[f, k], st.neck[f, k]
    coat = COATS[k]
    trousers = COATS[(k + 3) % 13] if k < 13 else INK
    P = lambda *v: [mid + e * (x + 1j * y) for x, y in v]
    j = st.limbs[k][:, f]
    for i in (2, 3, 0, 1):
        a, b, c = j[:, i]
        c1 = trousers if i > 1 else coat
        for p, q, wide, shade in ((b, c, 15, WHITE if i < 2 else trousers), (a, b, 18, c1)):
            d = (q - p) / max(abs(q - p), 1e-6)
            r = wide * size
            z = [
                p + 1j * d * r - 0.6 * r * d,
                q + 0.75j * d * r + 0.5 * r * d,
                q - 0.75j * d * r + 0.5 * r * d,
                p - 1j * d * r - 0.6 * r * d,
            ]
            _paper(sh, loop(z, 30), shade, 5 * size)
        d = (c - b) / max(abs(c - b), 1e-6)
        if i > 1:  # shoes
            m = 1 if i == 3 else -1
            n = -1j * d * m
            _paper(
                sh,
                loop(
                    [
                        c - 14 * size * n,
                        c + 44 * size * n,
                        c + 40 * size * n + 20 * size * d,
                        c - 14 * size * n + 22 * size * d,
                    ],
                    30,
                ),
                INK if trousers is not INK else RED,
                4 * size,
            )
        else:  # hands
            _paper(sh, oval(c + 12 * size * d, 17 * size, 14 * size, np.angle(d)), SKIN, 4 * size)
        _pin(sh, b, size)
    _paper(
        sh,
        loop(
            P(
                (-52, 48),
                (0, 60),
                (52, 48),
                (44, -10),
                (58, -78),
                (18, -92),
                (0, -66),
                (-18, -92),
                (-58, -78),
                (-44, -10),
            ),
            90,
        ),
        coat,
        7 * size,
    )
    for y in (30, 6, -18, -42):  # snipped with the paper folded
        for m in (-1, 1):
            sh.fill(P((9 * m, y), (24 * m, y + 9), (32 * m, y), (24 * m, y - 9)), GROUND)
    for i in range(4):
        _pin(sh, j[0, i], size)
    stare = (
        1.0 if k < 13 and CUT < t < CUT + 4.5 else (0.8 if k == 13 and CUT < t < CUT + 1.6 else 0.0)
    )
    _head(sh, mid + e * 66j, e * (1.12 if k < 13 else 1.0), k, t, stare)
    return neck


def paint(sh, st, f, t):
    big = len(SPOTS)
    for k in range(big):
        q = st.hooks[k]
        sh.line([q, st.mid[f, k] + st.size[k] * 60j * st.turn[f, k]], 4, INK)
        _jack(sh, st, f, t, k)
    if t < CUT:
        sh.line([st.hooks[big], st.mid[f, big] + BIG * 200j * st.turn[f, big]], 7, INK)
    else:
        c = int(24 * CUT)
        u = t - CUT
        end = st.mid[c, big] + BIG * 330j * st.turn[c, big]
        w = np.linspace(0, 1, 24)
        sh.line(
            st.hooks[big]
            + (end - st.hooks[big]) * w * (0.75 + 0.2 * np.exp(-u))
            + 34 * np.sin(5 * w - 7 * u) * w * np.exp(-0.25 * u),
            7,
            INK,
        )
        q = st.mid[f, big] + BIG * 215j * st.turn[f, big]
        sh.line(q + 80 * w * 1j * st.turn[f, big] + 22 * np.sin(6 * w - 8 * t) * w, 7, INK)
    if CUT - 1.3 < t < CUT + 1.0:  # the scissors
        u = (t - CUT + 1.3) / 1.3
        way = min(1, u) if u < 1.15 else 1 - (u - 1.15) * 2.4
        q = st.hooks[big] - 170j + 40 + 520 * (1 - way)
        gape = 0.5 * abs(np.cos(3.5 * np.pi * min(u, 1.0))) * (t < CUT)
        for m in (-1, 1):
            d = np.exp(1j * (np.pi + m * gape))
            _paper(sh, [q - 8j * d, q + 150 * d, q + 14j * d], TEAL, 5)
            z = q - 96 * np.exp(1j * (np.pi + m * (gape + 0.25)))
            sh.line([q, z], 17, RED)
            sh.line(oval(z - 34 * np.exp(1j * (np.pi + m * 0.4)), 34, 25, 0, True), 15, RED)
        _pin(sh, q, 1)
    _jack(sh, st, f, t, big)


def finish():
    fibre = (1 + 0.035 * noise(6, 0.9)).astype(np.float32)[..., None]
    return lambda im: _byte(im.astype(np.float32) / 255 * fibre)
