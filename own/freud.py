"""Freud's consulting room, cut through like a doll's house. Upstairs a patient lies on the couch and says that nothing is the matter;
under the floor there are two hundred things that want to come up, each on a double pendulum turned the wrong way, so that
they rise as others fall. They knock at the hatch, the knocks go through the springs of the couch, and at last
they are let in, and sit down politely. Hatched with a pen, as Edward Gorey did."""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle, network
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

PAPER, INK, GREY, DARK = col("#e9e2cf"), col("#1b1917"), col("#8d8677"), col("#37332e")
OCHRE, WINE, BONE = col("#b9893f"), col("#7a2f33"), col("#f4efe0")
FLOOR = 560.0
HATCH = 690.0
OPEN = 9.4
N, OUT = 96, 13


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
    st.size = dice.uniform(0.75, 1.25, N)
    x = dice.uniform(30, 1050, N)
    y = np.sort(dice.uniform(-30, 330, N))[::-1]
    root = np.repeat((x + 1j * y)[None], T, 0)
    calm = 1 - 0.55 * np.clip((t - OPEN - 0.5) / 2, 0, 1)
    knock = np.clip(np.sin(2 * np.pi * (0.55 * t + 0.10 * t**1.25)), 0, 1) ** 3
    st.knock = knock[:, 0] * (t[:, 0] < OPEN)
    push = calm * (4.0 * np.sin(2.3 * t + x / 120) + 9 * knock * np.sign(HATCH - x))
    a = np.stack([np.pi + dice.normal(0, 0.5, N), np.pi + dice.normal(0, 0.7, N)])
    # gravity points upwards for whatever has been pushed down
    st.it = np.zeros((3, T, N), complex)
    for s in (0, 1):
        w = np.arange(s, N, 2)
        long = (108, 96) if s else (86, 78)
        z = dangle(
            np.conj(root[:, w]),
            a[:, w] + np.pi,
            long,
            dice.uniform(-2, 2, (2, len(w))),
            g=8.0,
            drag=0.05,
            px=130,
            extra=push[:, w],
        )
        st.it[:, :, w] = np.conj(z)
    ceil = FLOOR - 62
    st.it.imag = np.where(
        st.it.imag > ceil, 2 * ceil - st.it.imag, st.it.imag
    )  # as far as the ceiling
    st.kind = dice.permutation(N) % 8
    # everything upstairs stands on springs
    home = np.array([700 + 640j, 250 + 640j, HATCH + 1j * FLOOR])
    beat = 5200 * st.knock

    def force(s, z, v):
        f = min(int(s * 24), T - 1)
        return 260 * (home - z) + np.array([0.95j, 0.45j, 1.3j]) * beat[f] * (1 + 0.5 * (s > 5))

    st.up = network(T, home, [(0, 1)], 0.0, None, 1.0, 0 * home, 0.0, 3.5, force=force, steps=16)
    st.up.imag = np.maximum(st.up.imag, home.imag)
    st.lift = np.clip((st.up[:, 2].imag - FLOOR) / 26, 0, 1)
    st.lift = np.where(t[:, 0] > OPEN, 1 + np.clip((t[:, 0] - OPEN) / 0.4, 0, 1), st.lift)
    hook = np.stack([540 + 1080j + 0 * t[:, 0], 60 + 985j + 0 * t[:, 0]], 1)
    st.lamp = dangle(
        hook,
        np.array([[0.2, 0.1], [0.1, 0.2]]),
        (86, 40),
        0.0,
        g=9.0,
        drag=0.08,
        px=130,
        extra=1.5 * np.sin(2 * t) + 22 * st.knock[:, None],
    )
    st.leg = dangle(
        st.up[:, [0, 0]] + np.array([[196 + 34j, 206 + 20j]]),
        np.array([[1.2, 1.4], [0.4, 0.7]]),
        (52, 46),
        0.0,
        g=9.0,
        drag=0.06,
        px=70,
        extra=40 * st.knock[:, None],
    )
    st.when = OPEN + 0.25 + 0.20 * np.arange(OUT)
    st.where = np.array(
        [60, 130, 470, 560, 640, 740, 830, 910, 980, 1035, 410, 860, 520.0]
    ) + 1j * (FLOOR + 10)
    st.where[9:] += 0j
    st.where[[5, 6, 4]] = [700 + 756j, 800 + 742j, 1000 + 700j]
    st.tail = dangle(
        np.repeat(st.where[None], T, 0) + 40j,
        dice.uniform(-1, 1, (2, OUT)),
        (30, 28),
        0.0,
        g=8.0,
        drag=0.04,
        px=60,
        extra=6 * np.sin(4 * t + np.arange(OUT)),
    )
    sh = Sheet(_byte(np.ones((W, W, 3)) * PAPER))
    ink = lambda z, w=2.0, a=0.8: sh.line(np.asarray(z), w, INK, a)
    for k in range(36):  # wallpaper: stripes of hatching and a small urn
        x0 = 30 * k + 15
        for i in range(17):
            if k % 2:
                ink(
                    [x0 - 11 + 1j * (FLOOR + 30 * i), x0 + 11 + 1j * (FLOOR + 30 * i + 24)],
                    1.8,
                    0.5,
                )
            elif i % 3 == k // 2 % 3:
                q = x0 + 1j * (FLOOR + 30 * i + 20)
                ink(curve([q - 7, q - 4 + 9j, q + 4 + 9j, q + 7], 8), 2.2), ink(
                    [q, q - 9j], 2.2
                ), sh.dot(q + 14j, 3, INK, 0.8)
    for x0, y0, w, h in (
        (380, 900, 62, 80),
        (900, 905, 96, 66),
        (190, 940, 58, 46),
    ):  # pictures, somewhat aslant
        r = np.exp(0.06j * np.sin(x0))
        q = x0 + 1j * y0
        z = q + r * np.array([-w - 1j * h, w - 1j * h, w + 1j * h, -w + 1j * h])
        sh.fill(z, DARK, 1, INK, 5), sh.fill(q + (z - q) * 0.80, PAPER, 1, INK, 3)
        for i in range(-3, 4):
            ink(
                [q + r * (0.7 * w * i / 3 - 0.6j * h), q + r * (0.4 * w * i / 3 + 0.5j * h)],
                2.4,
                0.8,
            )
        sh.dot(q + 0.15j * h, 0.3 * h, INK), sh.dot(q + 0.2j * h - 5, 4, PAPER), sh.dot(
            q + 0.2j * h + 7, 4, PAPER
        )
    sh.fill([0, W, W + 1j * (FLOOR - 52), 1j * (FLOOR - 52)], DARK)
    for k in range(230):  # the dark below
        q = dice.uniform(0, W) + 1j * dice.uniform(0, FLOOR - 60)
        sh.line([q, q + 60 * np.exp(0.8j)], 2.4, INK, 0.9)
    sh.fill(
        [0 + 1j * (FLOOR - 52), W + 1j * (FLOOR - 52), W + 1j * FLOOR, 1j * FLOOR], PAPER, 1, INK, 5
    )
    for k in range(60):
        ink([18 * k + 1j * (FLOOR - 50), 18 * k + 16 + 1j * (FLOOR - 4)], 2, 0.8)
    return sh.image


def _hatch(sh, z, step=9, slope=0.9, w=2.0, a=0.75, seed=0):
    """Pen strokes inside a convex shape."""
    z = np.asarray(z, complex)
    d = np.exp(1j * slope)
    p = z / d
    y = np.arange(p.imag.min() + step / 2, p.imag.max(), step)
    q = np.roll(p, -1)
    for v in y:
        s = (p.imag - v) * (q.imag - v) < 0
        if s.sum() >= 2:
            c = p[s] + (q[s] - p[s]) * ((v - p[s].imag) / (q[s].imag - p[s].imag))[:]
            r = np.sort(c.real)
            sh.line(np.array([r[0] + 2 + 1j * v, r[-1] - 2 + 1j * v]) * d, w, INK, a)


def _thing(sh, h, d, kind, s, t, k, body=True):
    """What it is one would rather not say."""
    n = 1j * d
    P = lambda *v: [h + s * (d * y - n * x) for x, y in v]
    blink = np.sin(1.7 * t + 2.1 * k) < -0.93
    c = (BONE, PAPER, GREY)[k % 3]
    if kind == 0:  # a rabbit with teeth
        for m in (-1, 1):
            sh.fill(loop(P((4 * m, 16), (7 * m, 52), (17 * m, 54), (17 * m, 14)), 20), c, 1, INK, 3)
        shape = P((-22, 0), (-14, 21), (14, 21), (22, 0), (12, -20), (-12, -20))
    elif kind == 1:  # one great eye
        shape = P((-26, 0), (0, 24), (26, 0), (0, -24))
    elif kind == 2:  # somebody's top hat, inhabited
        shape = P((-20, -18), (-19, 12), (19, 12), (20, -18), (0, -24))
        sh.fill(P((-19, 10), (19, 10), (17, 48), (-17, 48)), INK), sh.fill(
            P((-32, 7), (32, 7), (32, 13), (-32, 13)), INK
        )
    elif kind == 3:  # a bird with an umbrella for a beak
        shape = P((-18, -14), (-20, 12), (0, 24), (18, 12), (16, -14), (0, -20))
        sh.fill(P((14, 8), (60, -4), (14, -8)), OCHRE, 1, INK, 3)
    elif kind == 4:  # a mask on a stick
        shape = P((-22, 20), (22, 20), (24, -4), (0, -28), (-24, -4))
    elif kind == 5:  # a sheep in the clothes of a wolf
        shape = P((-20, 10), (-10, 20), (10, 20), (20, 10), (12, -26), (-12, -26))
        for m in (-1, 1):
            sh.fill(P((10 * m, 16), (24 * m, 40), (24 * m, 8)), DARK, 1, INK, 3)
    elif kind == 6:  # a fish which breathes air
        shape = P((-28, 0), (-10, 18), (18, 10), (28, 0), (18, -10), (-10, -18))
        sh.fill(P((-24, 0), (-46, 18), (-46, -18)), c, 1, INK, 3)
    else:  # an aunt
        shape = P((-19, 6), (0, 22), (19, 6), (14, -22), (-14, -22))
        sh.fill(
            loop(P((-26, 4), (-22, 30), (0, 38), (22, 30), (26, 4), (0, 16)), 24), DARK, 1, INK, 3
        ), sh.dot(P((0, 42))[0], 10 * s, DARK, 1, 1, 0, INK, 3)
    z = loop(shape, 30)
    sh.fill(z, c, 1, INK, 3.5)
    _hatch(sh, np.concatenate([z[len(z) // 2 :], z[:1]]), 6, 0.7, 1.6)
    if kind == 1:
        sh.dot(P((0, 0))[0], 13 * s, OCHRE, 1, 1, 0, INK, 3), sh.dot(
            P((4 * np.sin(2 * t + k), 3))[0], 6 * s, INK
        )
        return
    for m in (-1, 1):
        q = P((8 * m, 4))[0]
        if blink:
            sh.line([q - 5 * s, q + 5 * s], 2.6, INK)
        else:
            sh.dot(q, 5.5 * s, BONE, 1, 1, 0, INK, 2.4), sh.dot(
                q + 2 * np.exp(1j * (t + k)), 2.4 * s, INK
            )
    if kind in (0, 5):
        sh.fill(P((-6, -8), (6, -8), (5, -17), (-5, -17)), BONE, 1, INK, 2.2), sh.line(
            P((0, -8), (0, -17)), 2, INK
        )
    elif kind != 3:
        sh.line(curve(P((-8, -10), (0, -14 + 3 * np.sin(3 * t + k)), (8, -10)), 8), 2.8, WINE)


def _freud(sh, st, f, t):
    q = st.up[f, 1]
    P = lambda *v: [q + x + 1j * y for x, y in v]
    # the armchair
    back = loop(P((-150, -70), (-160, 130), (-110, 190), (60, 190), (110, 130), (100, -70)), 60)
    sh.fill(back, WINE, 1, INK, 6), _hatch(sh, back, 10, 1.1, 2.2)
    sh.fill(
        loop(P((-92, -40), (-100, 70), (-60, 122), (50, 122), (84, 70), (84, -40)), 60),
        GREY,
        1,
        INK,
        5,
    )
    _hatch(sh, P((-92, -40), (-96, 70), (-56, 116), (-12, 116), (-20, -40)), 8, 1.0, 2.2), _hatch(
        sh, P((20, -40), (12, 100), (50, 116), (80, 70), (84, -40)), 8, 2.0, 2.2
    )
    sh.fill(P((-26, 120), (30, 120), (4, 30)), BONE, 1, INK, 4), sh.fill(
        P((-6, 112), (12, 112), (9, 40), (2, 32), (-3, 40)), INK
    )
    sh.line(curve(P((-34, 22), (0, 4), (40, 20)), 12), 4, OCHRE)
    for a, b in (((40, -20), (150, -36)), ((10, -34), (120, -52))):
        z = P(a, b, (b[0] + 8, -78))
        sh.line(z, 40, INK), sh.line(z, 31, GREY), sh.fill(
            loop([z[2] - 12, z[2] + 14j, z[2] + 48 - 4j, z[2] - 10j], 20), INK
        )
    # he writes it all down
    w = 7 * np.sin(17 * t) * (np.sin(2.1 * t) > -0.4)
    sh.fill(P((66, 18), (142, 40), (160, -6), (84, -28)), BONE, 1, INK, 4)
    for i in range(4):
        sh.line(P((80 + 5 * i, 14 - 9 * i), (134 + 5 * i, 30 - 9 * i)), 2, INK)
    arm = P((68, 84), (104, 30), (110 + w, 18))
    sh.line(arm, 34, INK), sh.line(arm, 26, GREY), sh.dot(
        arm[-1], 14, BONE, 1, 1, 0, INK, 4
    ), sh.line([arm[-1] - 8, arm[-1] + 20 + 36j], 5, INK)
    nod = 5 * np.sin(1.5 * t)
    h = q + 182j + nod * 1j
    H = lambda *v: [h + x + 1j * y for x, y in v]
    for m in (-1, 1):
        sh.fill(oval(h + 58 * m, 11, 18), BONE, 1, INK, 4)
    sh.fill(
        loop(
            H(
                (-56, 44),
                (-58, -10),
                (-44, -44),
                (0, -60),
                (44, -44),
                (58, -10),
                (56, 44),
                (28, 82),
                (-28, 82),
            ),
            60,
        ),
        BONE,
        1,
        INK,
        5,
    )
    for m in (-1, 1):  # white hair at the sides only
        for i in range(6):
            sh.line(
                curve(
                    H((52 * m, 8 + 9 * i), (62 * m, 16 + 9 * i), (55 * m - 2 * i * m, 27 + 8 * i)),
                    6,
                ),
                3,
                INK,
            )
    _hatch(sh, H((30, 70), (54, 40), (57, -8), (40, -8)), 6, 0.9, 1.6)
    beard = loop(
        H(
            (-48, -8),
            (-22, -20),
            (0, -16),
            (22, -20),
            (48, -8),
            (42, -58),
            (18, -92),
            (0, -98),
            (-18, -92),
            (-42, -58),
        ),
        60,
    )
    sh.fill(beard, BONE, 1, INK, 4)
    for i in range(-7, 8):
        for r in (0, 1):
            sh.line(
                curve(
                    H(
                        (5.4 * i, -30 - 26 * r),
                        (5.0 * i + 2, -42 - 24 * r),
                        (4.0 * i, -54 - 24 * r),
                    ),
                    6,
                ),
                2.2,
                INK,
                0.8,
            )
    for m in (-1, 1):
        sh.line(curve(H((8 * m, 28), (26 * m, 36), (46 * m, 24)), 8), 6, INK)
        z = h + 26 * m + 11j
        sh.ring(z, 17, 4, INK), sh.dot(z + 7 * np.exp(1j * (-0.15 + 0.5 * np.sin(0.9 * t))), 5, INK)
        sh.tape(
            curve(H((0, -16), (22 * m, -18), (44 * m, -28)), 12), np.linspace(17, 4, 12), BONE
        ), sh.line(curve(H((3 * m, -9), (24 * m, -10), (46 * m, -27)), 12), 3, INK)
    sh.line(H((-9, 12), (9, 12)), 4, INK), sh.line(
        curve(H((1, 8), (12, -10), (-3, -13)), 8), 4, INK
    )
    for i in range(3):
        sh.line(curve(H((-22, 52 + 8 * i), (0, 55 + 8 * i), (22, 52 + 8 * i)), 8), 2, INK, 0.7)
    c = H((16, -30), (58, -40))
    sh.line(c, 15, INK), sh.line(c, 9, col("#7b4a28")), sh.dot(c[1], 6, col("#d8542c"))
    u = np.linspace(0, 1, 40)
    sh.line(c[1] + 150j * u + (6 + 26 * u) * np.sin(9 * u - 3 * t) + 10 * u, 3, INK, 0.7)


def _patient(sh, st, f, t):
    q = st.up[f, 0]
    P = lambda *v: [q + x + 1j * y for x, y in v]
    for x in (-190, 200):
        sh.fill(P((x - 9, -30), (x + 9, -30), (x + 5, -80), (x - 5, -80)), INK)
    seat = P((-226, 8), (236, 8), (236, -36), (-226, -36))
    sh.fill(seat, OCHRE, 1, INK, 6)
    for i in range(23):  # a carpet lies on it
        x = -216 + 20 * i
        sh.fill(
            P((x, -14), (x + 9, 0), (x + 18, -14), (x + 9, -28)), WINE if i % 2 else BONE, 1, INK, 2
        ), sh.line(P((x + 4, -36), (x + 4, -52)), 2.4, INK)
    sh.fill(loop(P((-226, 6), (-240, 100), (-206, 112), (-120, 10)), 40), OCHRE, 1, INK, 6), _hatch(
        sh, P((-222, 10), (-232, 92), (-206, 102), (-132, 12)), 9, 0.5, 2.2
    )
    sh.fill(loop(P((-210, 60), (-196, 104), (-120, 74), (-130, 34)), 30), BONE, 1, INK, 4)
    body = loop(P((-120, 14), (-116, 66), (-40, 76), (80, 58), (206, 46), (212, 14)), 60)
    sh.fill(body, DARK, 1, INK, 5)
    for i in range(16):
        sh.line(P((-100 + 19 * i, 18), (-88 + 19 * i, 56 - i)), 2, PAPER, 0.5)
    for i in (0, 1):
        z = curve(st.leg[:, f, i], 12)
        sh.line(z, 27, INK), sh.line(z, 19, DARK), sh.fill(
            loop([z[-1] - 12, z[-1] + 13j, z[-1] + 38, z[-1] - 12j], 18), INK, 1, PAPER, 2
        )
    up = 30 * st.lift[f]
    hands = P((-20, 70), (30, 84 + 0.4 * up), (0, 82))
    sh.line(hands, 24, INK), sh.line(hands, 17, DARK), sh.dot(hands[2], 12, BONE, 1, 1, 0, INK, 4)
    h = q - 158 + 92j
    late = t > OPEN
    H = lambda *v: [h + (x + 1j * y) * np.exp(0.5j) for x, y in v]
    sh.fill(
        loop(H((-38, 20), (-34, -24), (0, -44), (34, -24), (38, 20), (0, 44)), 40), BONE, 1, INK, 5
    )
    for i in range(9):
        sh.line(
            curve(
                H((-34 + 8 * i, 24), (-30 + 8 * i, 44), (-22 + 9 * i, 52 + 4 * np.sin(3 * t + i))),
                8,
            ),
            4,
            INK,
        )
    for m in (-1, 1):
        z = H((14 * m, 4))[0]
        sh.dot(z, 11 if late else 8, PAPER, 1, 1, 0, INK, 3.5), sh.dot(
            z + (-4j if st.lift[f] > 0.3 else 3j), 3.6, INK
        )
        sh.line(H((14 * m - 8, 18 + 5 * late), (14 * m + 8, 18 + 5 * late)), 3.5, INK)
    sh.line(H((0, 0), (5, -12), (-3, -13)), 3.5, INK)
    talk = 3 + 6 * abs(np.sin(9 * t)) * (np.sin(1.3 * t) > -0.3)
    sh.fill(oval(H((0, -26))[0], 9, 11 if late and t < OPEN + 2 else talk), WINE, 1, INK, 3)


def paint(sh, st, f, t):
    bulb = st.lamp[:, f, 0]
    sh.line(bulb, 4, INK)
    d = np.exp(1j * np.angle(1j * (bulb[2] - bulb[1])))
    sh.fill(
        [bulb[2] - 60 * d, bulb[2] + 60 * d, bulb[1] + 16 * d, bulb[1] - 16 * d], OCHRE, 1, INK, 5
    )
    for i in range(-4, 5):
        sh.line([bulb[1] + 3 * i * d, bulb[2] + 12.5 * i * d], 2.2, INK), sh.line(
            [bulb[2] + 13 * i * d, bulb[2] + 13 * i * d + 1.0 * (bulb[2] - bulb[1]) * 0.35],
            2.4,
            INK,
        )
    # below
    for k in range(N):
        a, b, c = st.it[:, f, k]
        z = curve([a, b, c], 16)
        s = st.size[k]
        sh.tape(z, np.linspace(17, 11, 16) * s, INK), sh.tape(
            z, np.linspace(11, 6, 16) * s, (GREY, PAPER)[k % 2]
        )
        for i in range(2, 15, 2):
            n = 1j * (z[i + 1] - z[i]) / max(abs(z[i + 1] - z[i]), 1e-6)
            sh.line([z[i] - 5 * s * n, z[i] + 5 * s * n], 2, INK)
        d = c - b
        _thing(sh, c, d / max(abs(d), 1e-6), int(st.kind[k]), s, t, k)
    # the hatch
    lift = st.lift[f]
    a = 0.5 * min(lift, 1) + 1.35 * max(lift - 1, 0)
    if a > 0.02:
        sh.fill(
            [
                HATCH - 66 + 1j * (FLOOR - 54),
                HATCH + 66 + 1j * (FLOOR - 54),
                HATCH + 66 + 1j * (FLOOR + 2),
                HATCH - 66 + 1j * (FLOOR + 2),
            ],
            INK,
        )
        for i in range(3):
            z = HATCH - 40 + 40 * i + 1j * (FLOOR - 28 + 12 * np.sin(9 * t + i))
            for m in (-1, 1):
                sh.dot(z + 7 * m, 5, BONE), sh.dot(z + 7 * m, 2, INK)
    hinge = HATCH - 66 + 1j * (FLOOR + 3)
    e = np.exp(1j * a)
    sh.fill([hinge, hinge + 132 * e, hinge + 132 * e + 12j * e, hinge + 12j * e], OCHRE, 1, INK, 5)
    _patient(sh, st, f, t)
    _freud(sh, st, f, t)
    for k in range(OUT):  # they come in, one at a time, and take a seat
        u = (t - st.when[k]) / 0.75
        if u > 0:
            u = min(u, 1)
            s = u * u * (3 - 2 * u)
            q = (
                HATCH
                + 1j * FLOOR
                + (st.where[k] - HATCH - 1j * FLOOR) * s
                + 220j * np.sin(np.pi * s)
            )
            hop = 6j * abs(np.sin(5 * t + k)) if u == 1 else 0
            tail = st.tail[:, f, k] - st.where[k] + q
            sh.line(curve(tail, 10), 9, INK), sh.line(curve(tail, 10), 4, GREY)
            for m in (-1, 1):
                sh.line([q + 9 * m + 22j, q + 13 * m], 7, INK)
            _thing(sh, q + 44j + hop, 1j * np.exp(0.12j * np.sin(3 * t + k)), k % 8, 1.25, t, k + 3)


def finish():
    n = (1 + 0.03 * noise(8, 0.9) + 0.05 * noise(9, 30)).astype(np.float32)[..., None]
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * n, 0, 1))
