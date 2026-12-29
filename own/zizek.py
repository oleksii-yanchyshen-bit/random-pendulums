"""A shopping channel on tape: coffee without milk and coffee without cream. They are the
same cup, they even swing alike, and yet what is missing makes them two."""

import numpy as np

from artists import K, SNOW, Sheet, bobs, helix, loop, oval, springs, _COLS, _ROWS, _byte
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _home
from thinkers import _sit, _tilt

MAG, CYAN, YEL, BLUE, BROWN = (
    col(c) for c in ("#e2208c", "#28d0e0", "#ffe62a", "#2430b8", "#4a2a18")
)
TAPE = "   …AND SO ON, AND SO ON…   0-800-BIG-OTHER   …AND SO ON, AND SO ON…   OPERATORS ARE STANDING BY   …SNIFF…"


def motion(rng):
    s = Scene(g=4.0, d=0.006, half=5.4)
    v, a, w = (
        (rng.uniform(0.4, 0.8), rng.uniform(2.0, 2.8)),
        rng.uniform(0.5, 0.9),
        rng.uniform(0.3, 0.8),
    )
    s.cups = []
    for x in (-3.25, 3.05):  # one experiment, done twice
        top, q = s.node((x, 5.0), 0.1), s.node((x, 1.6), 0.4, 1.0)
        s.drive[top] = ((0.10, 0.16), (0.45, 0.62), (0, 0))
        s.edge(top, q, 16, "coil")
        s.vel[q] = v
        s.pendulum(q, 0.85, a, (0.14, 0.22), w)
        s.cups.append(q)
    s.hero = s.node((0, -1.35), 0.4, 2.0)
    _home(s, s.hero, 26)
    s.vel[s.hero] = (rng.uniform(1.4, 2.0), 0.8)
    for x in (-4.3, 4.3):
        q = s.node((x, -2.4), 0.3, 0.6)
        _home(s, q, 12)
        s.vel[q] = rng.normal(0, 2.2, 2)
    s.stars = [s.hero + 5, s.hero + 10]
    return s


def ground(st):
    x, y = _COLS / W, 1 - _ROWS / W
    v = (0.5 + 0.5 * np.sin(5 * x + 3 * y))[..., None]
    im = (BLUE * v + MAG * (1 - v)) * (0.55 + 0.5 * y)[..., None]
    sh = Sheet(_byte(im))
    V = 540 + 430j
    for i in range(-14, 14):  # a floor in perspective
        for j in range(8):
            y0, y1 = 330 * 0.74**j, 330 * 0.74 ** (j + 1)
            if (i + j) % 2:
                q = lambda i, h: V.real + i * 1.35 * h + 1j * (330 - h)
                sh.fill([q(i, y0), q(i + 1, y0), q(i + 1, y1), q(i, y1)], CYAN, 0.55)
    sh.fill([W * 1j, W + W * 1j, W + 1000j, 1000j], YEL)
    return sh.image


def _cup(sh, q, rot, r, t):
    X = lambda x, y: q + r * np.exp(1j * rot) * (x + 1j * y)
    P = lambda *v: np.array([X(x, y) for x, y in v])
    sh.line(X(1.05, 0.0) + r * 0.42 * np.exp(1j * (np.linspace(-1.7, 1.7, 20) + rot)), 0.2 * r, K)
    sh.line(
        X(1.05, 0.0) + r * 0.42 * np.exp(1j * (np.linspace(-1.7, 1.7, 20) + rot)), 0.12 * r, SNOW
    )
    sh.fill(
        loop(
            P(
                (-1.1, 0.7),
                (-1.0, -0.2),
                (-0.6, -0.85),
                (0, -0.95),
                (0.6, -0.85),
                (1.0, -0.2),
                (1.1, 0.7),
                (0, 0.62),
            ),
            60,
        ),
        SNOW,
        1,
        K,
        6,
    )
    sh.fill(oval(X(0, 0.7), 1.1 * r, 0.3 * r, rot), SNOW, 1, K, 6)
    sh.fill(oval(X(0, 0.67), 0.95 * r, 0.22 * r, rot), BROWN)
    for m in (-0.4, 0, 0.4):
        y = np.linspace(0.9, 2.0, 14)
        sh.line([X(m + 0.12 * np.sin(5 * v - 5 * t + 4 * m), v) for v in y], 7, SNOW, 0.45)


def _shout(sh, s, q, size, c, rot=0.0, edge=K):
    for a in np.arange(8) * np.pi / 4:
        sh.text(s, q + 5 * np.exp(1j * a), size, edge, 1, rot, "poster")
    sh.text(s, q, size, c, 1, rot, "poster")


def paint(sh, st, f, t):
    s = st.s
    for k in range(18):  # rays behind the bargain
        a = k * np.pi / 9 + 0.25 * t
        q = 540 + 400j
        sh.fill([q, q + 1100 * np.exp(1j * a), q + 1100 * np.exp(1j * (a + 0.17))], YEL, 0.16)
    for a, b, u in springs(st, f, "coil"):
        sh.line(helix(a, b + 55j, 9, 20), 11, K)
        sh.line(helix(a, b + 55j, 9, 20), 6, col("#e8eef8"))
    links = list(bobs(st, f))
    for q, word, (joints, up, k) in zip(s.cups, ("MILK", "CREAM"), links):
        z = st.Z(st.node[q, f])
        sh.line(joints, 7, K)
        sh.line(joints, 3, YEL)
        _cup(sh, z, 0.15 * np.sin(2 * t), 92, t)
        e = joints[-1]
        rot = 0.4 * np.sin(np.angle(up) - np.pi / 2)  # it can always be read
        d = np.exp(1j * rot)
        tag = e + d * np.array([-118 - 52j, 118 - 52j, 118 + 52j, -118 + 52j])
        sh.fill(tag, YEL, 1, K, 6)
        sh.text("WITHOUT", e + 10j * d, 32, K, 1, rot, "poster")
        sh.text(word, e - 40j * d, 48, MAG * 0.9, 1, rot, "poster")
    for i, q in enumerate(s.stars):
        z = st.Z(st.node[q, f])
        n = np.arange(32)
        sh.fill(
            z + np.where(n % 2, 84, 112) * np.exp(1j * (n * np.pi / 16 + 0.5 * t)),
            (MAG, YEL)[i],
            1,
            K,
            6,
        )
        _shout(sh, ("-50%", "2 = 1")[i], z - 18j, 54, (SNOW, MAG)[i], 0.12)
    c = st.Z(st.node[s.hero, f])
    c += 5 * np.sin(40 * t) * (np.sin(1.6 * t) > 0.93)  # sniff
    _sit(
        sh,
        st,
        c,
        158,
        _tilt(st, s.hero, f, 0.08) + 0.05 * np.sin(3 * t),
        2.2 * t,
        st.look(st.node[s.hero, f], f),
    )
    _shout(
        sh,
        "COFFEE!",
        540 + 1j * (900 + 9 * np.sin(5 * t)),
        130 + 7 * np.sin(5 * t),
        YEL if int(3 * t) % 4 else CYAN,
        0.04 * np.sin(2 * t),
        MAG * 0.45,
    )
    sh.fill([0j, W, W + 84j, 84j], YEL)
    sh.fill([84j, W + 84j, W + 92j, 92j], K)
    sh.text(TAPE * 2, 1500 - 210 * t + 24j, 50, K, 1, 0, "poster")


def finish():
    line = (0.90 + 0.10 * np.cos(np.pi * _ROWS / 2))[..., None].astype(np.float32)
    speck = [
        np.random.default_rng(i).normal(0, 0.035, (W, W, 1)).astype(np.float32) for i in range(3)
    ]

    def go(im):
        v = im.astype(np.float32) / 255
        g = int(im[540:560:4, ::90].sum()) % 997  # so that each picture has its own tape noise
        soft = (v + np.roll(v, 2, 1) + np.roll(v, 4, 1) + np.roll(v, 6, 1)) / 4
        lum = v.mean(-1, keepdims=True)
        v = 0.55 * lum + soft - 0.55 * soft.mean(-1, keepdims=True)  # colour lags behind
        v[..., 0] = np.roll(v[..., 0], 5, 1)
        v[..., 2] = np.roll(v[..., 2], -4, 1)
        y = 150 + g % 760
        for i in range(26):
            v[y + i] = np.roll(v[y + i], int(16 * np.sin(np.pi * i / 26)), 0) + 0.10 * (i % 5 == 0)
        v[-14:] = np.roll(v[-14:], 40, 1) * 0.7
        return _byte(v * line * 1.06 + speck[g % 3])

    return go
