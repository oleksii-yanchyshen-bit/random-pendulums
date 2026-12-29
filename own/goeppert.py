"""Imagine a room full of waltzing couples, she told her daughter: they go round the room in circles, one
within another, and each turns about itself as well; and it is easier to turn the way one goes. When
a circle is full, the number is magic. A ballroom of the thirties, seen from the chandelier."""

import numpy as np

from artists import loop, oval, _byte, _COLS, _ROWS
from oscillators import FPS, network
from painting import W, col, curve
from scenes.base import Scene
from scenes.techniques import _home

NIGHT, GOLD, CREAM, JADE = col("#10131f"), col("#e2b04a"), col("#fbeed2"), col("#1f9d8a")
CORAL, WINE, PINK, INK = col("#f0593e"), col("#7b1736"), col("#f7a8b8"), col("#0a0b12")
MID = 540 + 540j
RINGS = ((203, 1), (258, 3), (316, 6), (374, 4), (434, 11), (497, 16))  # radius, couples
FULL = (0.05, 0.17, 0.33, 0.47, 0.66, 0.86)  # when each circle is full, as a part of the film
MAGIC = (2, 8, 20, 28, 50, 82)
PEARLS = 23


def motion(rng):
    s = Scene(g=5.0, d=0.004, half=5.4)
    s.seed = int(rng.integers(1_000_000))
    s.hero = s.node((0, 0.1), 0.3, 1.6)
    _home(s, s.hero, 16)
    s.vel[s.hero] = (rng.uniform(0.4, 0.6) * rng.choice((-1, 1)), 0.4)
    return s


def ground(st):
    r = np.random.default_rng(st.s.seed)
    long = max((st.T - 1) / FPS, 1.0)
    ring = np.repeat(np.arange(6), [n for _, n in RINGS])
    n = len(ring)
    start = np.zeros(n)
    for k in range(6):
        a = FULL[k - 1] + 0.015 if k else 0.0
        who = np.flatnonzero(ring == k)
        start[who] = np.linspace(a, max(FULL[k] - 0.035, a), len(who))
    st.ring, st.start = ring, start * long
    st.full = np.array(FULL) * long
    # two masses and a spring make a couple
    corner = np.array([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j])[np.arange(n) % 4]
    c = corner * (478 + 0j) + r.normal(0, 40, n) + 1j * r.normal(0, 40, n)
    ph = r.uniform(0, 6.28, n)
    q = np.stack([c - 19 * np.exp(1j * ph), c + 19 * np.exp(1j * ph)])
    v = r.normal(0, 60, (2, n)) + 1j * r.normal(0, 60, (2, n))
    R = np.array([RINGS[k][0] for k in ring], float)
    way = np.where(ring % 2, -1.0, 1.0)
    speed = np.array([330, 300, 270, 260, 250, 240.0])[ring]
    spin = np.where(np.arange(n) % 4 == 3, -1, 1) * way * r.uniform(5.0, 7.5, n)
    st.easy = spin * way > 0  # it is easier to turn the way one goes
    st.pair = np.zeros((st.T, 2, n), complex)
    sub = 10
    h = 1 / FPS / sub
    own = np.eye(n, dtype=bool)
    for f in range(st.T):
        st.pair[f] = q
        for i in range(sub):
            t = (f + i / sub) / FPS
            c, d = q.mean(0), q[1] - q[0]
            vc, vd = v.mean(0), v[1] - v[0]
            e, far = d / (abs(d) + 1e-6), abs(d)
            pull = -420 * (far - 40) * e - 5 * (vd * e.conjugate()).real * e
            pull = pull + 1j * e * 13 * (spin * 40 - (vd * (1j * e).conjugate()).real)
            on = t >= st.start
            u = c / (abs(c) + 1e-6)
            calm = np.clip((t - st.full[ring]) / 0.5, 0, 1)
            wild = 1 - calm
            F = on * (-(26 + 34 * calm) * (abs(c) - R) * u + 4 * (speed * way * 1j * u - vc))
            F = F + on * wild * 620 * (
                np.sin(5.1 * t + 3 * ph) * u + 0.8 * np.sin(6.7 * t + 5 * ph) * 1j * u
            )
            gate = np.clip(585 - abs(c), 0, 120)  # those who wait, wait in the corners
            F = F + ~on * (
                22 * gate * u
                - 3 * (c - 478 * corner)
                - 1.2 * vc
                + 420 * np.exp(1j * (2.2 * t + 4 * ph)) * np.sin(1.7 * t + ph)
            )
            g = c[:, None] - c[None]
            a = np.where(own, 1e6, abs(g))
            same = (ring[:, None] == ring[None]) & on[:, None] & on[None]
            F = F + (g / a * 2600 * np.clip(1 - a / 74, 0, 1)).sum(1)
            F = F + (
                g
                / a
                * same
                * 420
                * np.clip(
                    1 - a / (4.6 * R / np.maximum(1, np.array([m for _, m in RINGS])[ring]) + 40),
                    0,
                    1,
                )
            ).sum(1)
            F = (
                F
                + 30 * (np.clip(-522 - c.real, 0, 99) - np.clip(c.real - 522, 0, 99))
                + 30j * (np.clip(-522 - c.imag, 0, 99) - np.clip(c.imag - 522, 0, 99))
            )
            v = v + h * np.stack([F - pull, F + pull])
            q = q + h * v
    st.pair += MID
    st.dress = r.integers(0, 4, n)
    # a string of pearls round her neck
    x = np.linspace(-1, 1, PEARLS)
    z = 46 * x - 1j * (82 + 74 * (1 - x * x))
    away = st.Z(st.node[st.s.hero])
    acc = np.gradient(np.gradient(away), axis=0) * FPS**2 if st.T > 2 else 0 * away
    gust = (
        lambda t, q, v: -2600j
        - 1.0 * acc[min(int(t * FPS), st.T - 1)]
        + 700 * np.sin(3.1 * t + 1.2 * x) * (np.sin(0.9 * t) + 0.5)
    )
    st.pearl = network(
        st.T,
        z,
        [(i, i + 1) for i in range(PEARLS - 1)],
        5200.0,
        8.0,
        1.0,
        0.0,
        0.0,
        0.5,
        (0, PEARLS - 1),
        gust,
        24,
    )
    d = np.hypot(_COLS - 540, _ROWS - 539).astype(np.float32)
    st.d, st.a = d, np.arctan2(539 - _ROWS, _COLS - 540).astype(np.float32)
    return np.zeros((W, W, 3), np.uint8)


def _floor(sh, st, t):
    """Rays, and a parquet of rings; a full one is lit."""
    glow = max((np.exp(-(t - a) / 0.35) for a in st.full if t >= a), default=0.0)
    ray = np.sin(24 * st.a + 0.5 * np.sin(0.7 * t) + 1.2 * t * (glow > 0.02)) > 0
    im = (
        np.where(ray[..., None], col("#1b2440"), NIGHT) * (1 - glow)
        + np.where(ray[..., None], GOLD, WINE) * glow
    )
    for k, (r, _) in enumerate(RINGS):
        on = np.clip((t - st.full[k]) / 0.25, 0, 1)
        band = np.clip(27 - abs(st.d - r), 0, 1)[..., None]
        fan = np.sin(st.a * (18 + 6 * k) + (2 * (k % 2) - 1) * 0.5 * t) > 0
        dull = np.where(fan[..., None], col("#232c4c"), col("#1a213a"))
        lit = np.where(fan[..., None], (JADE, WINE)[k % 2], (JADE, WINE)[k % 2] * 0.72)
        im = im * (1 - band) + (dull * (1 - on) + lit * on) * band
    sh.im[..., :3] = _byte(im)
    for k, (r, _) in enumerate(RINGS):
        sh.ring(MID, r + 28.5, 3, GOLD)
        on = t >= st.full[k]
        n = int(r / 7)
        for i in range(n):  # bulbs, as over a theatre
            b = 2 * np.pi * i / n
            lamp = CREAM if on and (i + int(9 * t)) % 3 else GOLD * (0.9 if on else 0.42)
            sh.dot(MID + (r + 28.5) * np.exp(1j * b), 4.4, lamp)


def _couple(sh, a, b, dress, t, proud, i):
    """From above: he is a pair of shoulders, she is a wheel of silk."""
    d = b - a
    e = d / (abs(d) + 1e-6)
    turn = np.angle(e)
    s = np.linspace(0, 2 * np.pi, 49)[:-1]
    wide = 31 + 3 * proud
    z = (
        b
        + 4 * e
        + wide
        * (1 + 0.10 * np.sin(8 * s) + 0.10 * np.sin(2 * s + 5 * t + i))
        * np.exp(1j * (s + 1.4 * turn))
    )
    c = (CORAL, PINK, CREAM, GOLD)[dress]
    sh.fill(z, c, 1, INK, 4)
    for k in range(0, 48, 6):
        sh.line(
            [b + 4 * e + 0.35 * (z[k] - b - 4 * e), b + 4 * e + 0.86 * (z[k] - b - 4 * e)],
            3,
            c * 0.62,
        )
    for m in (-1, 1):
        sh.line([a + 13j * m * e, a + e * (0.5 * abs(d) + 17j * m), b + 10j * m * e], 6, INK)
        sh.line([b + 9j * m * e, a + e * (0.55 * abs(d) + 15j * m)], 3.5, CREAM)
    sh.fill(oval(a, 11, 22, turn), INK, 1, CREAM, 2.5)
    sh.dot(a + 2 * e, 9, col("#5b3420"), 1, 1, 0, INK, 2)
    sh.fill(oval(b, 8, 14, turn), CREAM, 1, INK, 2.5)
    sh.dot(b, 9, (INK, GOLD, col("#7a2d18"))[i % 3], 1, 1, 0, INK, 2)


def _maria(sh, st, c, f, t, look, glad):
    """As on the posters of the time: planes, waves of hair and one long eyebrow."""
    X = lambda x, y: c + x + 1j * y
    G = lambda *p, n=50: loop([X(*q) for q in p], n)
    L = lambda *p, n=18: curve([X(*q) for q in p], n)
    skin, shade, hair = col("#f8d3ac"), col("#e59a72"), col("#5a2a1a")
    sh.fill(
        G(
            (-22, -60),
            (24, -60),
            (34, -112),
            (92, -138),
            (118, -180),
            (-118, -180),
            (-92, -138),
            (-32, -112),
        ),
        skin,
    )
    sh.fill([X(10, -60), X(26, -60), X(36, -112), X(94, -138), X(60, -170), X(14, -118)], shade)
    sh.fill(
        [
            X(-124, -170),
            X(-88, -136),
            X(-40, -150),
            X(0, -172),
            X(40, -150),
            X(88, -136),
            X(124, -170),
            X(124, -230),
            X(-124, -230),
        ],
        JADE,
        1,
        INK,
        4,
    )
    # hair behind
    sh.fill(
        G(
            (-66, 96),
            (0, 122),
            (66, 96),
            (98, 40),
            (92, -26),
            (64, -62),
            (-64, -62),
            (-92, -26),
            (-98, 40),
        ),
        hair,
        1,
        INK,
        5,
    )
    sh.fill(
        G(
            (0, 82),
            (46, 70),
            (62, 20),
            (56, -30),
            (30, -72),
            (0, -88),
            (-30, -72),
            (-56, -30),
            (-62, 20),
            (-46, 70),
        ),
        skin,
        1,
        INK,
        4,
    )
    sh.fill([X(20, 60), X(60, 20), X(55, -30), X(30, -71), X(4, -87), X(30, -34), X(36, 10)], shade)
    # waves
    for m in (-1, 1):
        sh.fill(
            G(
                (-8 * m, 108),
                (40 * m, 104),
                (86 * m, 66),
                (98 * m, 14),
                (84 * m, -40),
                (62 * m, -40),
                (70 * m, -8),
                (52 * m, 20),
                (58 * m, 44),
                (30 * m, 62),
                (6 * m, 80),
                n=70,
            ),
            hair,
            1,
            INK,
            4,
        )
        for k in range(4):
            o = 9 * k
            sh.line(
                L(
                    (4 * m, 103 - o),
                    ((38 + o * 0.2) * m, 92 - o),
                    ((66 - 0.1 * o) * m, 60 - 0.7 * o),
                    ((80 - 0.4 * o) * m, 22),
                    ((78 - 0.8 * o) * m, -22 - 0.2 * o),
                    n=26,
                ),
                3,
                GOLD,
            )
        sh.line(L((10 * m, 27), (30 * m, 38 + 5 * glad), (54 * m, 26)), 4.5, hair)
        q = X(29 * m, 9)
        if t % 2.8 < 0.13:
            sh.line([q - 14, q + 14], 4, INK)
        else:
            sh.fill(curve([q - 15, q + 8j, q + 15, q - 6j, q - 15], 30), CREAM)
            sh.dot(q + 5 * look.real + 3j * look.imag, 6.2, col("#3f6f9a"))
            sh.dot(q + 5 * look.real + 3j * look.imag, 3, INK)
            sh.line(curve([q - 16, q + 9j, q + 17 * 1 + 1j], 14), 4, INK)
        sh.line(L((14 * m, -44), (34 * m, -36 + 6 * glad), (39 * m, -50), n=10), 2.5, shade * 0.8)
    sh.line(L((7, 24), (5, 0), (12, -17), (3, -22), (-8, -18)), 3.5, shade * 0.62)
    o = 4 + 7 * glad
    sh.fill(
        L((-22, -42 + 4 * glad), (-7, -37), (0, -40), (7, -37), (22, -42 + 4 * glad), n=20).tolist()
        + L((22, -42 + 4 * glad), (0, -46 - o), (-22, -42 + 4 * glad), n=14).tolist(),
        CORAL,
        1,
        INK,
        2,
    )
    if glad > 0.4:
        sh.fill(
            L((-13, -43), (0, -41), (13, -43), n=8).tolist()
            + L((13, -43), (0, -48), (-13, -43), n=8).tolist(),
            CREAM,
        )
    z = c + st.pearl[f]
    for q in z:
        sh.dot(q, 6.4, CREAM, 1, 1, 0, INK, 2.5)
    for m in (-1, 1):
        sh.dot(X(61 * m, -26) + 3 * np.sin(5 * t), 7, CREAM, 1, 1, 0, INK, 2.5)


def paint(sh, st, f, t):
    _floor(sh, st, t)
    pair = st.pair[f]
    glad = max((np.clip(1.4 - (t - a), 0, 1) for a in st.full if t >= a), default=0.0)
    n = pair.shape[1]
    # a full circle holds hands: springs from couple to couple
    for k in range(1, 6):
        u = np.clip((t - st.full[k]) / 0.4, 0, 1)
        if u <= 0:
            continue
        c = pair[:, st.ring == k].mean(0)
        c = c[np.argsort(np.angle(c - MID))]
        for i in range(len(c)):
            a, b = c[i] - MID, c[(i + 1) % len(c)] - MID
            turn = np.angle(b / a) % (2 * np.pi)
            s = np.linspace(0, 1, 60)
            r = (
                abs(a)
                + (abs(b) - abs(a)) * s
                + 8 * np.sin(2 * np.pi * s * max(3, int(abs(a) * turn / 17)))
            )
            z = MID + r * a / abs(a) * np.exp(1j * turn * s)
            sh.line(z[: max(2, int(60 * u))], 4, GOLD)
    for i in range(n):
        _couple(sh, pair[0, i], pair[1, i], st.dress[i], t, float(t >= st.full[st.ring[i]]), i)
    # she, in the middle of it
    on = st.start <= t
    count = 2 * int(on.sum())
    last = int(np.argmax(np.where(on, st.start, -1)))
    c = st.Z(st.node[st.s.hero, f])
    sh.dot(MID, 172, GOLD, 1, 1, 0, INK, 6)
    sh.dot(MID, 160, col("#16324a"), 1, 1, 0, INK, 4)
    for i in range(20):
        e = np.exp(1j * (2 * np.pi * i / 20 - 0.25 * t))
        sh.fill([MID, MID + 158 * e, MID + 158 * e * np.exp(0.157j)], col("#23506b"))
    d = pair[:, last].mean() - c
    keep = sh.image.copy()
    _maria(sh, st, 0.5 * c + 0.5 * MID + 14j, f, t, d / (abs(d) + 1e-9), glad)
    out = np.clip((st.d - 160) / 1.5, 0, 1)[..., None]
    y = slice(300, 820)
    sh.im[y, y, :3] = (sh.im[y, y, :3] * (1 - out[y, y]) + keep[y, y] * out[y, y]).astype(np.uint8)
    magic = count in MAGIC and t >= st.full[MAGIC.index(count)]
    q = MID - 158j
    k = 1 + (0.35 * glad if magic else 0)
    w, g = 62 * k, 30 * k
    sh.fill(
        [
            q - w - 14 * k,
            q - w + 1j * g,
            q + w + 1j * g,
            q + w + 14 * k,
            q + w - 1j * g,
            q - w - 1j * g,
        ],
        GOLD if magic else NIGHT,
        1,
        INK if magic else GOLD,
        5,
    )
    sh.text(str(count), q - 17j * k, 50 * k, INK if magic else GOLD, 1, 0, "poster")
