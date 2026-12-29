"""Tinguely built machines which did nothing, with great effort, and one that took itself to pieces in the garden of a museum. Here sixteen wheels
on belts drive thirty double pendulums with whatever was found at the scrap yard. It shakes harder and harder,
since the frame is a net of springs, flies apart, and is put together again before the smoke has gone.
Ink, blots and crayon, as he drew them in his letters."""

import numpy as np

from artists import Sheet, curve, loop, noise, oval, _byte
from oscillators import dangle, network
from painting import W, col
from scenes.base import Scene
from scenes.techniques import _sway

PAPER, INK, RED, BLUE = col("#f8f4e8"), col("#17161a"), col("#dd3a26"), col("#2a62b0")
YELLOW, GREEN, PINK, RUST = col("#f3c022"), col("#3c9a58"), col("#ee8fa6"), col("#9b5a34")
SKIN, STEEL = col("#efc4a2"), col("#a9b0b4")
WHEELS = 16
ARMS = 30
BANG, BACK, WHOLE = 8.4, 11.2, 13.0
FLOOR = 96.0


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
    t = np.arange(T) / 24
    home = np.array(
        [
            430 + 300j,
            640 + 270j,
            860 + 300j,
            520 + 455j,
            735 + 440j,
            940 + 480j,
            400 + 590j,
            620 + 610j,
            830 + 620j,
            505 + 745j,
            715 + 770j,
            930 + 770j,
            610 + 905j,
            810 + 915j,
            420 + 860j,
            975 + 930j,
        ]
    )
    st.r = np.array([88, 60, 74, 62, 78, 52, 56, 80, 58, 66, 54, 70, 56, 62, 48, 44.0])
    st.home = home
    d = abs(home[:, None] - home[None])
    edges = [(a, b) for a in range(WHEELS) for b in range(a + 1, WHEELS) if d[a, b] < 235]
    st.edges = edges
    ph = dice.uniform(0, 6.28, WHEELS)

    def force(s, z, v):
        rage = 500 + 6200 * np.clip((s - 1.5) / (BANG - 1.5), 0, 1) ** 2
        rage = rage if s < BANG else 500
        return 55 * (home - z) + rage * np.exp(1j * ((7 + np.arange(WHEELS) % 5) * s + ph))

    st.z = network(T, home, edges, 60.0, None, 1.0, 0 * home, 0.0, 1.4, force=force, steps=20)
    speed = 1.2 + 6.5 * np.clip(t / BANG, 0, 1) ** 1.5
    speed = np.where(t < BANG, speed, np.where(t < WHOLE, 9 * np.exp(-0.5 * (t - BANG)), 2.4))
    st.turn = (
        np.cumsum(speed)[:, None] / 24 * np.where(np.arange(WHEELS) % 2, 1, -1) * 60 / st.r + ph
    )
    # after the bang each part is on its own, then it is fetched back
    fly = np.where(t[:, None] > BANG, 1.0, 0.0) * (t[:, None] < WHOLE)
    f0 = min(int(BANG * 24), T - 1)
    z, v = st.z[f0].copy(), (st.z[f0] - 660 - 420j) * dice.uniform(
        1.2, 2.6, WHEELS
    ) + 1j * dice.uniform(300, 760, WHEELS)
    for f in range(f0, T):
        if t[f] < BACK:
            for _ in range(4):
                v = v - 1100j / 96
                z = z + v / 96
                low = z.imag < FLOOR + st.r
                v = np.where(low & (v.imag < 0), 0.86 * v.real - 0.55j * v.imag, v)
                z = np.where(low, z.real + 1j * (FLOOR + st.r), z)
                out = (z.real < 60) & (v.real < 0) | (z.real > 1020) & (v.real > 0)
                v = np.where(out, -0.8 * v.real + 1j * v.imag, v)
            st.z[f] = z
            lie = z.copy()
        elif t[f] < WHOLE:
            u = np.clip(
                (t[f] - BACK) / (WHOLE - BACK) * 1.5 - 0.5 * np.arange(WHEELS) / WHEELS, 0, 1
            )
            u = u * u * (3 - 2 * u)
            st.z[f] = lie + (st.z[f] - lie) * u + 1j * 150 * np.sin(np.pi * u)
    st.fly = fly[:, 0]
    who = np.arange(ARMS) % WHEELS
    rim = dice.uniform(0, 6.28, ARMS)
    st.who = who
    st.pin = st.z[:, who] + 0.72 * st.r[who] * np.exp(1j * (st.turn[:, who] + rim))
    b = np.stack([dice.uniform(-2, 2, ARMS), dice.uniform(-2.5, 2.5, ARMS)])
    st.arm = dangle(st.pin, b, (62, 58), dice.uniform(-3, 3, b.shape), g=9.0, drag=0.06, px=110)
    st.thing = dice.permutation(ARMS) % 10
    st.puff = [
        (
            dice.uniform(0, 1.0),
            dice.uniform(330, 1000) + 1j * dice.uniform(150, 640),
            dice.uniform(40, 95),
            dice.uniform(0, 6),
        )
        for _ in range(34)
    ]
    im = np.ones((W, W, 3)) * PAPER
    sh = Sheet(_byte(im))
    for k in range(26):  # blots
        q = dice.uniform(20, 1060) + 1j * dice.uniform(20, 1060)
        r = dice.uniform(3, 13)
        c = (INK, RED, BLUE, YELLOW)[k % 4]
        sh.dot(q, r, c, 0.9)
        for i in range(5):
            sh.dot(
                q + r * dice.uniform(1.3, 3.2) * np.exp(1j * dice.uniform(0, 6.28)),
                r * 0.25,
                c,
                0.9,
            )
    st.wob = np.random.default_rng(3).normal(0, 1, (400, 2)) @ np.array([1, 1j])
    return sh.image


def _scrawl(sh, z, w, c=INK, amp=2.4, k=0, twice=True):
    """A line that is never drawn once."""
    z = np.asarray(z, complex)
    n = len(z)
    wob = np.random.default_rng(1000 + k).normal(0, amp, (2, n, 2)) @ np.array([1, 1j])
    sh.line(z + wob[0], w, c)
    if twice:
        sh.line(z + wob[1], 0.6 * w, c)


def _wheel(sh, st, f, k):
    q, r, a = st.z[f, k], st.r[k], np.exp(1j * st.turn[f, k])
    u = np.linspace(0, 2 * np.pi, 26)
    tint = (YELLOW, RED, BLUE, PINK, GREEN, STEEL)[k % 6]
    if k % 3 == 0:
        sh.fill(q + 5 - 4j + 0.86 * r * a * np.exp(1j * u) * (1 + 0.05 * np.sin(5 * u)), tint, 0.85)
    _scrawl(sh, q + r * a * np.exp(1j * u), 7, INK, 1.6, k)
    if k % 3 == 1:
        _scrawl(sh, q + 0.78 * r * a * np.exp(1j * u), 9, tint, 1.6, k + 50, False)
    if k % 4 == 2:  # teeth
        for i in range(12):
            d = a * np.exp(1j * np.pi * i / 6)
            sh.line([q + r * d, q + (r + 13) * d], 9, INK)
    for i in range(3 + k % 4):
        d = a * np.exp(2j * np.pi * i / (3 + k % 4))
        _scrawl(sh, [q + 6 * d, q + 0.5 * r * d, q + r * d], 5, INK, 1.3, 100 + 9 * k + i)
    sh.dot(q, 11, INK), sh.dot(q, 4, PAPER)


def _found(sh, kind, a, b, c, t):
    d = (c - b) / max(abs(c - b), 1e-6)
    P = lambda *v: [c + d * (x + 1j * y) for x, y in v]
    if kind == 0:  # a feather
        sh.fill(
            loop(P((-6, 0), (18, 15), (52, 9), (70, 0), (50, -11), (18, -13)), 30), PINK, 1, INK, 3
        ), sh.line(P((-8, 0), (70, 0)), 3, INK)
    elif kind == 1:  # a saucepan
        sh.fill(P((0, -26), (44, -26), (44, 26), (0, 26)), STEEL, 1, INK, 5), sh.line(
            P((22, 26), (22, 68)), 9, INK
        )
    elif kind == 2:  # a funnel
        sh.fill(P((-4, -5), (22, -5), (54, -32), (54, 32), (22, 5), (-4, 5)), YELLOW, 1, INK, 5)
    elif kind == 3:  # the hammer
        sh.line(P((-4, 0), (40, 0)), 11, RUST), sh.fill(
            P((36, -30), (60, -30), (60, 26), (36, 26)), INK
        )
    elif kind == 4:  # a child's horse
        sh.fill(
            loop(
                P(
                    (0, -30),
                    (4, 26),
                    (18, 38),
                    (30, 26),
                    (24, 6),
                    (52, 10),
                    (52, -2),
                    (26, -12),
                    (54, -24),
                    (52, -34),
                    (14, -34),
                ),
                40,
            ),
            RED,
            1,
            INK,
            4,
        ), sh.dot(P((8, 27))[0], 4, PAPER)
    elif kind == 5:  # a glove
        sh.fill(loop(P((0, -14), (0, 14), (26, 20), (26, -18)), 20), BLUE, 1, INK, 4)
        for i in range(4):
            sh.line(
                P((24, -14 + 9 * i), (48 + 5 * np.sin(9 * t + i), -18 + 12 * i)), 11, INK
            ), sh.line(P((22, -14 + 9 * i), (46 + 5 * np.sin(9 * t + i), -18 + 12 * i)), 6, BLUE)
    elif kind == 6:  # an umbrella that has seen better days
        for i in range(5):
            sh.line(P((4, 0), (50 - 3 * abs(i - 2), 22 * (i - 2))), 4, INK)
        sh.fill(P((4, 0), (44, -44), (48, -22), (50, 0)), GREEN, 0.9)
    elif kind == 7:  # a bell
        sh.fill(
            loop(P((0, -7), (0, 7), (24, 18), (42, 28), (42, -28), (24, -18)), 26),
            YELLOW,
            1,
            INK,
            5,
        ), sh.dot(P((46, 6 * np.sin(12 * t)))[0], 7, INK)
    elif kind == 8:  # a boot
        sh.fill(P((0, -16), (0, 14), (46, 14), (62, 44), (74, 40), (74, -16)), RUST, 1, INK, 5)
    else:  # a light bulb
        sh.dot(P((30, 0))[0], 24, YELLOW, 0.95, 1, 0, INK, 5), sh.fill(
            P((-2, -10), (10, -10), (10, 10), (-2, 10)), INK
        )


def _him(sh, st, f, t):
    jolt = (abs(st.z[f, 0] - st.home[0]) * 0.1 if not st.fly[f] else 6) * np.sin(31 * t)
    q = 178 + 330j + 1j * jolt
    P = lambda *v: [q + x + 1j * y for x, y in v]
    for m in (-1, 1):
        _scrawl(
            sh, P((32 * m, -80), (40 * m, -170), (36 * m, -226)), 38, INK, 1, 300 + m, False
        ), sh.line(P((36 * m, -230), (36 * m + 34, -234)), 24, INK)
    body = loop(P((-84, 46), (-60, 72), (60, 72), (84, 46), (88, -110), (-88, -110)), 40)
    sh.fill(body + 6 - 5j, BLUE), _scrawl(sh, np.append(body, body[0]), 5, INK, 1.4, 310)
    _scrawl(sh, P((0, 60), (3, -20), (0, -108)), 4, INK, 1, 311), sh.fill(
        P((-22, 72), (22, 72), (0, 24)), PAPER, 1, INK, 4
    )
    for x in (-52, 40):
        _scrawl(
            sh,
            P((x - 16, -30), (x + 18, -30), (x + 16, -64), (x - 14, -64), (x - 16, -30)),
            4,
            INK,
            1.2,
            int(320 + x),
        )
    # an arm with a spanner beats time on the wheel; it can only help
    s = np.sin(6.5 * t) if not st.fly[f] else 0.9
    hand = q + 176 + (40 + 62 * s) * 1j
    a = [q + 72 + 40j, q + 134 + 4j + 14j * s, hand]
    sh.line(a, 36, INK), sh.line(a, 28, BLUE), sh.dot(hand, 19, SKIN, 1, 1, 0, INK, 5)
    d = np.exp(1j * (0.5 + 0.7 * s))
    sh.line([hand - 14 * d, hand + 68 * d], 14, INK), sh.ring(hand + 80 * d, 17, 11, INK)
    up = q - 140 + (150 if st.fly[f] else 10 + 12 * np.sin(3 * t)) * 1j
    a = [q - 72 + 40j, q - 122 + 20j, up]
    sh.line(a, 36, INK), sh.line(a, 28, BLUE), sh.dot(up, 19, SKIN, 1, 1, 0, INK, 5)
    h = q + 152j
    H = lambda *v: [h + x + 1j * y for x, y in v]
    face = loop(
        H((-62, 34), (-64, -16), (-46, -62), (0, -80), (46, -62), (64, -16), (62, 34), (0, 86)), 50
    )
    sh.fill(face + 4 - 3j, SKIN), _scrawl(sh, np.append(face, face[0]), 5, INK, 1.2, 330)
    for m in (-1, 1):
        e = oval(h + 68 * m - 4j, 11, 19)
        sh.fill(e, SKIN), sh.line(e, 5, INK)
    sh.fill(
        loop(
            H(
                (-66, 22),
                (-70, 60),
                (-34, 96),
                (30, 98),
                (70, 62),
                (66, 22),
                (52, 56),
                (30, 72),
                (0, 62),
                (-30, 72),
                (-52, 56),
            ),
            60,
        ),
        INK,
    )
    wild = 1.0 if t > BANG - 1.5 else 0.0
    for m in (-1, 1):
        _scrawl(
            sh,
            H((10 * m, 30 + 8 * wild), (28 * m, 38 + 8 * wild), (48 * m, 28 + 6 * wild)),
            9,
            INK,
            1,
            340 + m,
        )
        z = h + 27 * m + 8j
        r = 12 + 5 * wild
        sh.dot(z, r, PAPER, 1, 1, 0, INK, 4)
        look = st.z[f, 7] - z
        sh.dot(z + 5 * look / abs(look), 5.5, INK)
        for i in range(5):  # a moustache like a yard brush
            _scrawl(
                sh,
                H((5 * m, -26), (9 * m * i * 0.9 + 12 * m, -42 - 3 * (i % 2))),
                9,
                INK,
                1.5,
                350 + 9 * i + m,
            )
    _scrawl(sh, curve(H((-2, 8), (-13, -18), (9, -22)), 8), 5, INK, 0.7, 345)
    if wild:
        sh.fill(loop(H((-20, -48), (20, -48), (12, -66), (-12, -66)), 20), RED, 1, INK, 4)
    else:
        sh.line(H((-14, -53), (16, -51)), 5, RED)


def paint(sh, st, f, t):
    _scrawl(sh, np.linspace(0, W, 24) + 1j * FLOOR, 7, INK, 3, 1)
    for i in range(12):
        _scrawl(
            sh,
            [60 + 90 * i + 1j * (FLOOR - 16), 20 + 90 * i + 1j * (FLOOR - 74)],
            3,
            INK,
            4,
            20 + i,
        )
    whole = not st.fly[f]
    if whole:
        for k, (a, b) in enumerate(st.edges):  # the frame, and belts
            p, q = st.z[f, a], st.z[f, b]
            if k % 3 == 0:
                n = 1j * (q - p) / abs(q - p)
                for m in (-1, 1):
                    _scrawl(
                        sh,
                        [
                            p + m * st.r[a] * n,
                            0.5 * (p + q)
                            + 0.5 * m * (st.r[a] + st.r[b]) * n
                            + 5 * np.sin(20 * t) * n,
                            q + m * st.r[b] * n,
                        ],
                        4,
                        INK,
                        1,
                        400 + k,
                        False,
                    )
            else:
                _scrawl(sh, [p, q], 10, (INK, RUST, STEEL)[k % 3], 1.5, 400 + k, k % 2 == 0)
        for x in (430, 640, 860):
            _scrawl(
                sh, [st.z[f, (430, 640, 860).index(x)], x - 40 + 1j * FLOOR], 11, INK, 1, x
            ), _scrawl(
                sh, [st.z[f, (430, 640, 860).index(x)], x + 44 + 1j * FLOOR], 11, INK, 1, x + 1
            )
    for k in range(WHEELS):
        _wheel(sh, st, f, k)
    for k in range(ARMS):
        a, b, c = st.arm[:, f, k]
        sh.line([a, b, c], 6, INK), sh.dot(a, 7, RED, 1, 1, 0, INK, 3), sh.dot(
            b, 6, PAPER, 1, 1, 0, INK, 3
        )
        _found(sh, int(st.thing[k]), a, b, c, t)
    _him(sh, st, f, t)
    for late, q, r, ph in st.puff:
        u = (t - BANG - 0.35 * late) / 2.6
        if 0 < u < 1:
            z = q + 190j * u + 60 * (q - 660 - 380j) / abs(q - 660 - 380j) * u
            R = r * (0.5 + 1.3 * u**0.5)
            a = np.linspace(0, 6.283, 30)
            z = z + R * np.exp(1j * a) * (1 + 0.13 * np.sin(6 * a + ph))
            sh.fill(z, PAPER, 1 - u), sh.line(z, 5, INK, 1 - u)
    if 0 <= t - BANG < 0.25:
        a = np.linspace(0, 6.283, 29)
        sh.fill(
            660 + 420j + np.where(np.arange(29) % 2, 420, 190) * np.exp(1j * a), YELLOW, 1, INK, 9
        )
        sh.fill(
            660 + 420j + np.where(np.arange(29) % 2, 250, 120) * np.exp(1j * (a + 0.1)),
            RED,
            1,
            INK,
            6,
        )


def finish():
    n = (1 + 0.025 * noise(8, 0.9) + 0.02 * noise(9, 16)).astype(np.float32)[..., None]
    return lambda im: _byte(np.clip(im.astype(np.float32) / 255 * n, 0, 1))
