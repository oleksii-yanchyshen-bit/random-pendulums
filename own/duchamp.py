"""Duchamp's figure going down a staircase was laughed at in New York in 1913: "an explosion in a shingle factory". Here it goes down again,
made of thirty jointed slats, and since its arms and legs are double pendulums, no two descents are alike; every
moment stays in the air for a while, as it does in the picture. He, who had given up painting for chess, waits
below for his partner. In the browns of that canvas."""

import numpy as np

from artists import Sheet, curve, loop, noise, _byte
from oscillators import dangle
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

DARK, BROWN, OCHRE = col("#1c130d"), col("#5a3a20"), col("#b07a3a")
SAND, CREAM, GREEN = col("#d9a860"), col("#f2dcae"), col("#3a4030")
STEPS = 9
TOP, LOW = 60 + 930j, 700 + 250j
TRAIL = 15


def motion(rng):
    s = Scene(g=8.0, d=0.01, half=5.4)
    top = s.node((0, 5.4), 0.1)
    s.drive[top] = _sway(rng, 0.05, 0.02, 0.4, 0.8)
    s.pendulum(top, 0.4, rng.uniform(0.5, 1.0), (0.1, 0.1), 0)
    q = s.node((0, 6.6), 0.1)
    s.edge(top, q, 20, "hide")
    s.seed = int(rng.integers(1 << 30))
    return s


def _tread(k):
    return TOP + (LOW - TOP) * k / STEPS


def ground(st):
    T, dice = st.T, np.random.default_rng(st.s.seed)
    t = np.arange(T) / 24
    st.who = []
    for start in (-2.6, 0.9, 4.3, 7.6, 10.8):  # one after another; each trips somewhere
        u = (t - start) / 0.50
        k = np.clip(np.floor(u), -1, STEPS + 5)
        w = np.clip(u - k, 0, 1)
        w = w * w * (3 - 2 * w)
        at = lambda k: np.where(k < STEPS, _tread(k), _tread(STEPS) + 74 * (k - STEPS) + 0j)
        hip = at(k) + (at(k + 1) - at(k)) * w + 152j + 1j * 26 * np.sin(np.pi * w)
        trip = start + dice.uniform(1.6, 3.4)
        fall = np.exp(-(((t - trip) / 0.35) ** 2))
        hip = hip - 34j * fall
        lean = -0.10 + 0.55 * fall * dice.choice([-1, 1]) + 0.10 * np.sin(2 * np.pi * u / 2)
        up = 1j * np.exp(1j * lean)
        neck = hip + 118 * up
        hook = np.stack([hip - 13, hip + 13, neck - 8, neck + 8], 1)
        n = np.arange(4)
        step = 17 * np.sin(np.pi * u[:, None] + np.pi * (n % 2) + np.pi * (n > 1))
        b = dice.uniform(-0.7, 0.7, (2, 4))
        limb = np.concatenate(
            [
                dangle(
                    hook[:, :2],
                    b[:, :2],
                    (80, 74),
                    dice.normal(0, 2, (2, 2)),
                    g=9.0,
                    drag=0.35,
                    px=85,
                    extra=step[:, :2],
                ),
                dangle(
                    hook[:, 2:],
                    b[:, 2:] * 3,
                    (62, 58),
                    dice.normal(0, 6, (2, 2)),
                    g=8.0,
                    drag=0.02,
                    px=70,
                    extra=step[:, 2:],
                ),
            ],
            2,
        )
        st.who.append((hip, up, neck, limb))
    im = np.ones((W, W, 3)) * BROWN
    im = im * (1 + 0.10 * noise(3, 70) + 0.08 * noise(4, 14))[..., None]
    sh = Sheet(_byte(np.clip(im, 0, 1)))
    for i in range(90):  # facets of the air
        q = dice.uniform(0, W) + 1j * dice.uniform(0, W)
        d = dice.uniform(60, 190) * np.exp(1j * dice.choice([0.55, 2.2, 1.45]))
        e = dice.uniform(24, 70) * 1j * d / abs(d)
        sh.fill([q, q + d, q + d + e, q + 0.3 * d + e], (DARK, OCHRE, GREEN)[i % 3], 0.13)
    for k in range(STEPS + 1):
        a, b = _tread(k), _tread(k + 1) if k < STEPS else W + 40 + 1j * LOW.imag
        w = b.real - a.real if k < STEPS else W
        sh.fill(
            [a - 30, a + w, a + w - 1j * a.imag, a - 30 - 1j * a.imag],
            DARK * (1 + 0.10 * (k % 2)),
            0.92,
        )
        sh.fill([a - 30, a + w, a + w - 13j, a - 30 - 13j], OCHRE), sh.line(
            [a - 30, a + w], 4, CREAM, 0.8
        )
        sh.line([a - 30 - 13j, a - 30 - 90j], 4, OCHRE, 0.8)
    for k in range(0, STEPS + 1):  # the banister behind
        a = _tread(k)
        sh.line([a + 20, a + 20 + 120j], 7, OCHRE, 0.55)
    sh.line([_tread(0) + 20 + 120j, _tread(STEPS) + 20 + 120j], 13, OCHRE, 0.6)
    return sh.image


def _slat(sh, a, b, w0, w1, c, alpha):
    """A shingle: two planes, one in light, one in shade."""
    d = b - a
    n = 1j * d / max(abs(d), 1e-6)
    m = 0.5 * (a + b)
    sh.fill([a + 0.5 * w0 * n, m + 0.62 * w0 * n, b + 0.5 * w1 * n, b, a], c, alpha)
    sh.fill([a, b, b - 0.5 * w1 * n, m - 0.62 * w0 * n, a - 0.5 * w0 * n], c * 0.52, alpha)
    sh.line([a + 0.5 * w0 * n, m + 0.62 * w0 * n, b + 0.5 * w1 * n], 2.6, DARK, alpha), sh.line(
        [a - 0.5 * w0 * n, m - 0.62 * w0 * n, b - 0.5 * w1 * n], 2.6, DARK, alpha
    )


def _figure(sh, who, f, alpha, now):
    hip, up, neck, limb = who
    if not -80 < hip[f].real < W + 120:
        return
    q, u, n = hip[f], up[f], neck[f]
    r = u / 1j
    c = CREAM if now else SAND * alpha + OCHRE * (1 - alpha)
    for k in (0, 2):
        a, b, e = limb[:, f, k]
        _slat(sh, a, b, 34, 24, c * 0.8, alpha), _slat(sh, b, e, 24, 11, c * 0.8, alpha)
    _slat(sh, q - 6 * u, q + 62 * u, 62, 34, c, alpha), _slat(
        sh, q + 50 * u, n + 4 * u, 34, 62, c, alpha
    )
    for i in range(4):
        z = q + (28 + 24 * i) * u
        sh.line(curve([z - 20 * r, z + 7 * u, z + 20 * r], 8), 2.5, DARK, 0.7 * alpha)
    for k in (1, 3):
        a, b, e = limb[:, f, k]
        _slat(sh, a, b, 38, 26, c, alpha), _slat(sh, b, e, 26, 12, c, alpha), sh.dot(
            b, 7, DARK, alpha
        ), sh.dot(a, 6, DARK, alpha)
        if k == 1:
            sh.fill([e - 7, e + 32, e + 24 + 12j, e - 5 + 13j], c, alpha, DARK, 2.5)
    h = n + 36 * u
    sh.fill(
        [
            h - 17 * r - 22 * u,
            h + 9 * r - 24 * u,
            h + 23 * r - 3 * u,
            h + 16 * r + 24 * u,
            h - 9 * r + 28 * u,
            h - 24 * r + 8 * u,
        ],
        c,
        alpha,
        DARK,
        2.6,
    )
    sh.fill(
        [h + 9 * r - 24 * u, h + 23 * r - 3 * u, h + 16 * r + 24 * u, h + 3 * r + 2 * u],
        c * 0.5,
        alpha,
    )


def _piece(sh, q, kind, c, s=1.0):
    P = lambda *v: np.array([q + s * (x + 1j * y) for x, y in v])
    tall = (30, 40, 46, 52)[kind]
    sh.fill(
        loop(P((-12, 0), (12, 0), (5, 12), (4, tall - 12), (-4, tall - 12), (-5, 12)), 24),
        c,
        1,
        DARK,
        2.6,
    )
    if kind == 0:
        sh.dot(P((0, tall - 6))[0], 7.5 * s, c, 1, 1, 0, DARK, 2.6)
    elif kind == 1:
        sh.fill(
            P(
                (-9, tall - 12),
                (9, tall - 12),
                (9, tall + 2),
                (3, tall + 2),
                (3, tall - 3),
                (-3, tall - 3),
                (-3, tall + 2),
                (-9, tall + 2),
            ),
            c,
            1,
            DARK,
            2.6,
        )
    elif kind == 2:
        sh.fill(
            P(
                (-8, tall - 14),
                (7, tall - 14),
                (5, tall - 2),
                (13, tall - 6),
                (9, tall + 8),
                (-2, tall + 12),
                (-10, tall),
            ),
            c,
            1,
            DARK,
            2.6,
        )
    else:
        sh.fill(
            P((-9, tall - 12), (9, tall - 12), (12, tall + 4), (-12, tall + 4)), c, 1, DARK, 2.6
        ), sh.line(P((0, tall + 4), (0, tall + 18)), 4, DARK), sh.line(
            P((-6, tall + 12), (6, tall + 12)), 4, DARK
        )


def _duchamp(sh, st, f, t):
    """In profile, as he liked to be taken: hair combed flat back, a high forehead, a long sharp nose, thin lips; a pipe."""
    q = 890 + 268j + 2j * np.sin(1.4 * t)
    P = lambda *v: np.array([q + x + 1j * y for x, y in v])
    sh.fill(
        P((-116, -270), (-86, -130), (-30, -76), (58, -66), (150, -112), (210, -270)),
        DARK,
        1,
        CREAM,
        3,
    )
    sh.fill(
        P((-30, -76), (-86, -130), (-54, -190), (6, -110)), GREEN * 1.5, 1, CREAM, 2.5
    ), sh.fill(P((58, -66), (6, -110), (70, -210), (150, -112)), GREEN, 1, CREAM, 2.5)
    sh.fill(P((-34, -70), (44, -60), (6, -112)), CREAM), sh.fill(
        P((-20, -20), (48, -20), (48, -72), (4, -100), (-28, -74)), OCHRE
    )
    face = P(
        (-56, 98),
        (-66, 70),
        (-68, 50),
        (-62, 42),
        (-104, 2),
        (-98, -8),
        (-70, -10),
        (-77, -26),
        (-71, -32),
        (-78, -42),
        (-68, -64),
        (-44, -76),
        (6, -58),
        (50, -18),
        (62, 40),
        (40, 100),
        (-10, 122),
    )
    sh.fill(face, SAND, 1, DARK, 4)
    sh.fill(
        P((-10, -64), (6, -58), (50, -18), (62, 40), (20, 30), (-4, -20)), BROWN, 0.85
    ), sh.fill(
        P((-62, 42), (-104, 2), (-98, -8), (-70, -10), (-52, 8), (-48, 36)), CREAM, 0.9
    ), sh.fill(
        P((-68, -64), (-44, -76), (-6, -62), (-30, -44)), OCHRE
    )
    hair = P(
        (-52, 92),
        (-60, 104),
        (-34, 134),
        (18, 142),
        (66, 118),
        (86, 66),
        (78, 12),
        (58, -14),
        (54, 18),
        (40, 26),
        (36, 58),
        (0, 90),
    )
    sh.fill(hair, DARK, 1, CREAM, 2.5)
    for i in range(6):
        sh.line(
            curve(
                P((-48 + 9 * i, 98 - 3 * i), (0 + 8 * i, 118 - 8 * i), (62 + 2 * i, 92 - 14 * i)),
                12,
            ),
            2.4,
            OCHRE,
            0.8,
        )
    sh.fill(loop(P((26, 34), (46, 38), (50, 8), (34, -8), (24, 8)), 24), SAND, 1, DARK, 3), sh.line(
        curve(P((32, 26), (42, 22), (36, 6)), 8), 3, BROWN
    )
    up = 5 * (np.sin(0.8 * t) > 0.2)
    e = P((-43, 36))[0]
    sh.fill([e - 16 + 1j, e + 3 + 9j, e + 18, e + 2 - 6j], CREAM, 1, DARK, 3), sh.dot(
        e - 6 + 1j + 0.6j * up, 5, DARK
    ), sh.fill(P((-70, 53), (-46, 64 + up), (-18, 55), (-46, 57 + up)), DARK)
    sh.line(P((-73, -29), (-44, -30)), 3.5, DARK), sh.line(
        curve(P((-40, 0), (-30, -20), (-38, -40)), 8), 3.5, BROWN
    )
    # the pipe, and what comes out of it
    m = P((-72, -30))[0]
    sh.line([m, m - 50 - 13j], 8, DARK), sh.fill(
        m - 50 - 13j + np.array([-24 + 24j, 6 + 26j, 4 - 8j, -18 - 8j]), BROWN, 1, DARK, 4
    )
    for i in range(7):
        r = (0.35 * t + i / 7) % 1
        z = m - 60 + 14j + 170j * r + 26 * np.sin(5 * r + 2 * t + i)
        sh.fill(
            z + (8 + 24 * r) * np.array([-1, 0.3 + 0.8j, 1 - 0.2j, -0.2 - 0.8j]),
            CREAM,
            0.34 * (1 - r),
        )
    # the board, in perspective, on a small table
    b = 640 + 92j
    B = lambda x, y: b + (x - 4) * 33 + (y - 4) * 13 + (y - 4) * 17j
    sh.fill([B(-0.5, -0.6), B(8.5, -0.6), B(8.5, 8.5), B(-0.5, 8.5)], OCHRE, 1, DARK, 5), sh.fill(
        [B(-0.5, -0.6), B(8.5, -0.6), B(8.5, -0.6) - 18j, B(-0.5, -0.6) - 18j], BROWN, 1, DARK, 4
    )
    for i in range(8):
        for j in range(8):
            sh.fill(
                [B(i, j), B(i + 1, j), B(i + 1, j + 1), B(i, j + 1)],
                DARK if (i + j) % 2 == 0 else CREAM,
            )
    shake = max((np.exp(-3 * (t - s)) for s in (1.9, 5.4, 8.8, 12.1) if t >= s), default=0)
    g = np.random.default_rng(6)
    men = sorted(
        ((int(g.integers(0, 8)), k % 8, k % 4, k % 2) for k in range(18)), key=lambda p: -p[1]
    )
    for k, (i, j, kind, side) in enumerate(men):
        _piece(
            sh,
            B(i + 0.5, j + 0.5) + 1j * 30 * shake * abs(np.sin(17 * t + k)),
            kind,
            CREAM if side else BROWN,
            0.86,
        )
    lift = 0.5 - 0.5 * np.cos(1.15 * t)
    h = B(6.4, 3.2) + 30j + 60j * lift - 30 * lift
    z = curve([P((60, -160))[0], P((-10, -206))[0], h + 46 - 8j], 12)
    sh.tape(z, np.linspace(66, 44, 12), DARK), sh.line(z - 20j, 2.5, CREAM, 0.7), sh.fill(
        [h + 58 + 18j, h + 34 + 16j, h + 34 - 18j, h + 58 - 22j], CREAM
    )
    _piece(sh, h - 8 - 34j, 2, CREAM, 0.95)
    for i in range(3):
        sh.fill(
            [
                h + 40 + (12 - 11 * i) * 1j,
                h - 10 + (10 - 9 * i) * 1j,
                h - 10 + (3 - 9 * i) * 1j,
                h + 40 + (1 - 11 * i) * 1j,
            ],
            SAND,
            1,
            DARK,
            2.5,
        )


def paint(sh, st, f, t):
    for m in range(TRAIL, 0, -1):
        g = f - 3 * m
        if g >= 0:
            for who in st.who:
                _figure(sh, who, g, 0.16 + 0.62 * (1 - m / TRAIL), False)
    for who in st.who:
        _figure(sh, who, f, 1.0, True)
    for who in st.who:  # the arcs and dots by which he marked a swing
        for k, c in ((1, CREAM), (3, SAND)):
            z = who[3][2, max(0, f - 22) : f + 1, k]
            for i in range(0, len(z), 2):
                sh.dot(z[i], 3, c, 0.85)
    _duchamp(sh, st, f, t)


def finish():
    n = (1 + 0.05 * noise(8, 0.9) + 0.05 * noise(9, 5) + 0.03 * noise(10, 60)).astype(np.float32)[
        ..., None
    ]
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * n, 0, 1))
