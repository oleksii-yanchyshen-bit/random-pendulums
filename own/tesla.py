"""Tesla said that a pocket oscillator of his, screwed to a beam, had once set a whole quarter of New York shaking. In old age he fed the pigeons of
the city and loved one of them. Here he turns the little machine up on a roof: the skyscrapers are double pendulums stood on
their feet and coupled through the ground, and two hundred pigeons cannot find a roof that keeps still.
In the manner of the Sunday pages of Winsor McCay."""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte

from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

INK, CREAM = col("#2b1d22"), col("#f8ecd0")
WALLS = [
    col(c) for c in ("#d98a5c", "#c9b27a", "#8fa3a0", "#b8707a", "#e0b46a", "#7f8fb0", "#a8a86a")
]
LIT, VIOLET = col("#ffe27a"), col("#8a6ad0")
SKIN = col("#f3cba6")
B = 13
P_ = 150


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
    order = dice.permutation(B)
    st.x = np.linspace(20, 1060, B) + dice.normal(0, 10, B)
    st.tall = np.interp(abs(st.x - 540), [0, 190, 380, 560], [330, 470, 640, 560]) * dice.uniform(
        0.85, 1.12, B
    )
    st.wide = dice.uniform(84, 118, B)
    st.back = np.arange(B) % 2 == 0
    st.tall = np.where(st.back, st.tall * 1.22, st.tall * 0.85)
    st.hue = order % len(WALLS)
    # three hinged storeys each, on springs, shaken from below
    M = 3
    a, v = np.zeros((M, B)), dice.normal(0, 0.05, (M, B))
    own = np.array([1.0, 1.35, 1.8])[:, None] * dice.uniform(3.6, 5.6, B)
    st.a = np.zeros((T, M, B))
    sub, h = 20, 1 / 480
    for f in range(T):
        st.a[f] = a
        for i in range(sub):
            t = f / 24 + i * h
            power = np.interp(t, [1.0, 9.5, 12.2, 12.8, 15], [0, 1, 1, 0, 0])
            w = np.interp(t, [0, 12], [2.5, 6.5])
            low = np.pad(a, ((1, 0), (0, 0)))[:-1]
            side = np.pad(a[0], 1, mode="edge")
            acc = -(own**2) * (a - 0.75 * low) - 0.22 * v - 14 * a**3
            acc[:-1] += 5.0 * (a[1:] - a[:-1])
            acc[0] += 4.0 * (side[2:] - 2 * a[0] + side[:-2]) + 3.4 * power * np.sin(
                w * t + 0.8 * np.arange(B)
            )
            acc[1] += 1.6 * power * np.sin(2.7 * t + 1.7 * np.arange(B))
            v = v + h * acc
            a = a + h * v
    st.a = np.clip(st.a, -0.62, 0.62)
    st.roof = np.array([_shape(st, f)[-1] for f in range(T)])
    st.slope = st.a[:, -1]
    # the pigeons
    home = dice.integers(0, B, P_)
    seat = dice.uniform(-0.42, 0.42, P_)
    z = st.roof[0, home] + seat * st.wide[home]
    v = np.zeros(P_, complex)
    fly = np.zeros(P_)
    st.p, st.pv, st.fly = np.zeros((T, P_), complex), np.zeros((T, P_), complex), np.zeros((T, P_))
    speed = np.gradient(st.roof, axis=0) * 24
    nerve = dice.uniform(60, 210, P_)
    for f in range(T):
        st.p[f], st.pv[f], st.fly[f] = z, v, fly
        rest = st.roof[f, home] + seat * st.wide[home] * np.exp(-1j * st.slope[f, home])
        scared = (fly <= 0) & (abs(speed[f, home]) > nerve)
        fly = np.where(scared, dice.uniform(1.0, 2.4, P_), fly)
        v = np.where(scared, dice.normal(0, 150, P_) + 1j * dice.uniform(180, 380, P_), v)
        new = scared & (dice.random(P_) < 0.8)
        home = np.where(new, dice.integers(0, B, P_), home)
        for _ in range(4):
            goal = np.where(
                fly > 0.7,
                z.real
                + 250 * np.cos(f / 24 + np.arange(P_))
                + 1j * np.clip(z.imag + 40, 620, 1040),
                rest,
            )
            v = (
                v
                + (
                    np.where(
                        fly > 0,
                        6 * (goal - z)
                        - 1.6 * v
                        + 420 * (dice.normal(size=P_) + 1j * dice.normal(size=P_)),
                        0,
                    )
                )
                / 96
            )
            z = np.where(fly > 0, z + v / 96, rest)
        fly = np.where(fly > 0, fly - 1 / 24, 0)
        land = (fly <= 0) & (abs(z - rest) > 24)
        fly = np.where(land, 0.35, fly)
    t = np.arange(T)[:, None] / 24
    y = np.mgrid[0:W, 0:W][0] / W
    stops = np.array([col(c) for c in ("#4f7f9c", "#8fb0a8", "#eed79c", "#eaa766")])
    u = np.clip(y * 3.2, 0, 3)
    im = np.stack([np.interp(u, [0, 1, 2, 3], stops[:, i]) for i in range(3)], -1)
    sh = Sheet(_byte(im))
    sh.dot(820 + 860j, 80, CREAM, 0.95)
    for x, y0, s in ((180, 930, 1.0), (520, 990, 0.8), (980, 960, 0.9), (640, 800, 0.6)):
        for m in range(5):
            sh.dot(
                x + s * (46 * m - 92) + 1j * (y0 + s * 14 * np.sin(2.1 * m)),
                s * (34 + 9 * np.sin(1.7 * m)),
                CREAM,
                1,
                0.8,
                0,
                INK,
                2.5,
            )
        sh.fill(
            loop(
                [
                    x - 120 * s + 1j * (y0 - 16 * s),
                    x + 120 * s + 1j * (y0 - 16 * s),
                    x + 90 * s + 1j * (y0 + 14 * s),
                    x - 90 * s + 1j * (y0 + 14 * s),
                ],
                24,
            ),
            CREAM,
        )
    return sh.image


def _shape(st, f):
    """Middle line of every tower: the foot, two hinges and the roof."""
    z = st.x + 120j
    out = [z]
    for m in range(3):
        z = z + st.tall / 3 * 1j * np.exp(-1j * st.a[f, m])
        out.append(z)
    return np.array(out)


def _tower(sh, st, f, t, k, mid):
    z = curve(mid[:, k], 25)
    d = np.gradient(z)
    n = -1j * d / np.abs(d)
    w = 0.5 * st.wide[k]
    c = WALLS[st.hue[k]] * (0.80 if st.back[k] else 1.0)
    sh.fill(np.r_[z - w * n, (z + w * n)[::-1]], c, 1, INK, 5)
    sh.fill(np.r_[z + 0.45 * w * n, (z + w * n)[::-1]], c * 0.72)
    g = (k * 37) % 11
    for i in range(2, 24, 2):
        for j in range(4):
            x = -0.74 + 0.49 * j
            on = (i * 5 + j * 3 + g + int(t * 1.5 + i)) % 7 < 2
            p, q = z[i] + x * w * n[i], z[i + 1] + x * w * n[i + 1] if i < 24 else z[i]
            e = 0.13 * w * n[i]
            sh.fill([p - e, p + e, q + e, q - e], LIT if on else INK * 1.4, 0.95)
    top, u, r = z[-1], d[-1] / abs(d[-1]), n[-1]
    sh.fill(
        [
            top - (w + 7) * r - 10 * u,
            top + (w + 7) * r - 10 * u,
            top + (w + 7) * r + 5 * u,
            top - (w + 7) * r + 5 * u,
        ],
        CREAM,
        1,
        INK,
        4,
    )
    if st.back[k]:  # a water tank, or a spire
        if k % 4 == 0:
            sh.fill(
                [top - 0.5 * w * r + 5 * u, top + 0.5 * w * r + 5 * u, top + 90 * u], c, 1, INK, 4
            )
        else:
            sh.fill(
                top
                + np.array([-20 * r + 18 * u, 20 * r + 18 * u, 20 * r + 50 * u, -20 * r + 50 * u]),
                WALLS[0] * 0.7,
                1,
                INK,
                4,
            ), sh.fill(top + np.array([-24 * r + 50 * u, 24 * r + 50 * u, 68 * u]), INK)


def _pigeon(sh, q, v, fly, t, k, white=False):
    c = CREAM if white else (col("#8a93a6"), col("#a9a3ad"), col("#6f7d92"))[k % 3]
    s = 1.25 if white else 0.82
    w = 1 if (v.real if fly > 0 else np.sin(k * 5.0)) >= 0 else -1
    P = lambda *p: np.array([q + s * (w * x + 1j * y) for x, y in p])
    if fly > 0:
        b = 20 * np.sin(24 * t + k)
        sh.fill(P((-4, 6), (-15, 8 + b), (7, 8 + 0.6 * b), (8, 5)), c * 0.8, 1, INK, 2)
        sh.fill(
            loop(P((-22, -3), (-4, -6), (12, 0), (16, 8), (4, 8), (-10, 4)), 18), c, 1, INK, 2.2
        )
        sh.fill(P((-4, 5), (-12, 7 + b), (10, 9 + b), (8, 3)), c, 1, INK, 2)
        h = P((17, 9))[0]
    else:
        nod = 3 * np.sin(5 * t + k)
        sh.line(P((0, 0), (0, 7)), 2.4, INK)
        sh.fill(loop(P((-17, 4), (-4, 4), (8, 9), (8, 19), (-2, 16)), 18), c, 1, INK, 2.2)
        h = P((9 + nod, 22))[0]
    sh.dot(h, 5.6 * s, c, 1, 1, 0, INK, 2), sh.line(
        [h + 5 * s * w, h + s * (11 * w - 1.5j)], 3, SKIN * 0.7
    ), sh.dot(h + 1.5 * s * w + 1j, 1.4 * s, INK)


def _tesla(sh, st, f, t):
    """Slim, black hair parted in the middle and combed flat, a narrow moustache, a high stiff collar, light eyes."""
    a = np.interp(t, [1, 9.5, 12.4, 12.9], [0.15, 1, 1, 0])
    j = 4 * a * np.sin(41 * t)
    q = 540 + 292j + j
    P = lambda *v: np.array([q + x + 1j * y for x, y in v])
    sh.fill([0, W, W + 118j, 118j], WALLS[0] * 0.62, 1, INK, 6)  # the roof he stands on
    for i in range(28):
        for r in range(3):
            x = 40 * i + 20 * (r % 2)
            sh.line([x + 1j * (8 + 34 * r), x + 1j * (40 + 34 * r)], 2.5, INK, 0.7)
        if i < 3:
            sh.line([1j * (6 + 36 * i), W + 1j * (6 + 36 * i)], 2.5, INK, 0.7)
    sh.fill([118j, W + 118j, W + 134j, 134j], CREAM, 1, INK, 5)
    # the machine, on a tripod: a cylinder with a piston
    m = 806 + 134j + 1.6 * j
    for s in (-1, 1):
        sh.line([m + 70j, m + 48 * s], 10, INK), sh.line([m + 70j, m + 48 * s], 4, WALLS[4])
    pump = 26 * a * np.sin(41 * t)
    sh.line([m + 100j, m + 1j * (176 + pump)], 16, INK), sh.line(
        [m + 100j, m + 1j * (176 + pump)], 8, CREAM
    ), sh.fill(
        m + 1j * (176 + pump) + np.array([-34, 34, 34 + 18j, -34 + 18j]), WALLS[3], 1, INK, 5
    )
    sh.fill(
        m + np.array([-42 + 62j, 42 + 62j, 42 + 122j, -42 + 122j]), WALLS[4], 1, INK, 6
    ), sh.dot(m + 92j, 21, CREAM, 1, 1, 0, INK, 5)
    n = np.exp(1j * (np.pi * 1.2 - 1.45 * np.pi * a + 0.1 * np.sin(33 * t) * a))
    sh.line([m + 92j, m + 92j + 17 * n], 4, WALLS[3])
    for i in range(3):
        r = (t * 1.6 + i / 3) % 1
        if a > 0.2:
            sh.line(
                curve([m + 62 + 60 * r + 50j, m + 84 + 60 * r + 92j, m + 62 + 60 * r + 134j], 12),
                6 * a * (1 - r),
                INK,
            ), sh.line(
                curve([m - 62 - 60 * r + 50j, m - 84 - 60 * r + 92j, m - 62 - 60 * r + 134j], 12),
                6 * a * (1 - r),
                INK,
            )
    # the frock coat
    sh.fill(
        loop(
            P(
                (-96, -166),
                (-104, -90),
                (-84, -34),
                (-30, -16),
                (30, -16),
                (84, -34),
                (104, -90),
                (96, -166),
            ),
            50,
        ),
        INK,
        1,
        CREAM,
        4,
    )
    sh.fill(P((-24, -14), (24, -14), (0, -96)), CREAM), sh.fill(
        P((-9, -22), (9, -22), (7, -80), (0, -92), (-7, -80)), WALLS[3]
    )
    for s in (-1, 1):
        sh.fill(
            P((22 * s, -8), (56 * s, -24), (38 * s, -74), (4 * s, -108)), INK * 1.9, 1, CREAM, 2.5
        )
    z = curve([P((78, -46))[0], P((150, -108))[0], m - 40 + 100j], 14)
    sh.line(z, 44, CREAM), sh.line(z, 38, INK), sh.line(z[-3:], 34, CREAM), sh.dot(
        z[-1] + 12, 16, SKIN, 1, 1, 0, INK, 4
    )
    hand = P((-168, 22 + 3 * np.sin(2 * t)))[0]  # the other hand is for the white pigeon
    z = curve([P((-78, -46))[0], P((-150, -72))[0], hand], 14)
    sh.line(z, 44, CREAM), sh.line(z, 38, INK), sh.line(z[-3:], 34, CREAM)
    sh.fill(
        loop([hand - 34 + 8j, hand + 12 + 8j, hand + 16 - 9j, hand - 20 - 9j], 20), SKIN, 1, INK, 4
    )
    _pigeon(sh, hand - 12 + 10j, 1 + 0j, 0, t, 3, True)
    sh.fill(P((-27, 6), (27, 6), (27, -20), (0, -30), (-27, -20)), CREAM, 1, INK, 4)
    h = q + 64j
    H = lambda *v: np.array([h + x + 1j * y for x, y in v])
    for s in (-1, 1):
        sh.fill(
            loop(H((49 * s, 8), (63 * s, 16), (60 * s, -18), (48 * s, -22)), 18), SKIN, 1, INK, 4
        )
    sh.fill(
        loop(
            H(
                (-50, 34),
                (-50, -10),
                (-36, -46),
                (-12, -70),
                (12, -70),
                (36, -46),
                (50, -10),
                (50, 34),
                (28, 64),
                (-28, 64),
            ),
            60,
        ),
        SKIN,
        1,
        INK,
        5,
    )
    sh.fill(
        loop(H((50, 30), (50, -10), (36, -46), (12, -70), (26, -40), (36, -4)), 30), SKIN * 0.84
    )
    for s in (-1, 1):
        lift = 14 * a * abs(np.sin(17 * t + s))
        sh.fill(
            loop(
                H(
                    (0, 58),
                    (4 * s, 80 + 0.5 * lift),
                    (34 * s, 78 + lift),
                    (58 * s, 46 + 0.6 * lift),
                    (55 * s, 10),
                    (46 * s, 26),
                    (30 * s, 48),
                ),
                40,
            ),
            INK,
        )
        for i in range(2):
            sh.line(
                curve(H((8 * s, 66 - 6 * i), (32 * s, 62 - 8 * i), (49 * s, 38 - 8 * i)), 10),
                2.4,
                CREAM,
                0.7,
            )
        e = h + 20 * s + 4j
        sh.fill(oval(e, 11, 7), CREAM, 1, INK, 3), sh.dot(
            e + (3 if a > 0.9 else 0) + 0.5j, 5, col("#5b7f9a")
        ), sh.dot(e + (3 if a > 0.9 else 0) + 0.5j, 2.4, INK)
        sh.tape(
            curve([e - 14 + 13j, e + 19j, e + 15 + 13j], 10),
            7 * np.sin(np.linspace(0.6, 2.6, 10)),
            INK,
        )
        sh.tape(curve(H((0, -31), (14 * s, -34), (27 * s, -42)), 10), np.linspace(11, 3, 10), INK)
    sh.line(curve(H((-3, 6), (-9, -18), (0, -23), (8, -20)), 12), 4, INK), sh.line(
        curve(H((-11, -48), (0, -46 - 5 * a), (13, -46)), 8), 4, WALLS[3]
    )


def paint(sh, st, f, t):
    mid = _shape(st, f)
    for k in np.argsort(~st.back, kind="stable"):
        _tower(sh, st, f, t, int(k), mid)
    for k in range(P_):
        _pigeon(sh, st.p[f, k], st.pv[f, k], st.fly[f, k], t, k)
    _tesla(sh, st, f, t)


def finish():
    y, x = np.mgrid[0:W, 0:W]
    n = 1 + 0.02 * noise(8, 0.9) + 0.03 * noise(9, 40) + 0.02 * np.sin(x * 1.9) * np.sin(y * 1.9)
    n = n.astype(np.float32)[..., None] * np.array([1.0, 0.98, 0.93], np.float32)
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * n, 0, 1))
